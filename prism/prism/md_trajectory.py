"""Verify that MD observations cover the recorded production interval."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .fep_execution import check_integration, mdp_fields


def _settings(text: str) -> dict[str, str]:
    """Require consistent settings across appended GROMACS checkpoint segments."""
    values = {}
    for key, value in re.findall(
        r"(?mi)^[ \t]*(dt|nsteps|init[-_]step|tinit|nstxout[-_]compressed|nstxtcout|compressed[-_]x[-_]precision)[ \t]*=[ \t]*(\S+)", text
    ):
        key = key.lower().replace("_", "-").replace("nstxtcout", "nstxout-compressed")
        if key in values and float(values[key]) != float(value):
            raise ValueError(f"Changed MD setting after restart: {key}")
        values[key] = value
    return values


def _matches_schedule(
    times: Sequence[float], *, start: int, steps: int, dt: float, stride: int, tinit: float,
) -> bool:
    """Compare scheduled compressed frames, allowing an explicitly saved final frame."""
    first = -(-start // stride) * stride
    last = start + steps
    indices = range(first, last + 1, stride)
    extra = last % stride != 0 and len(times) == len(indices) + 1
    if len(times) != len(indices) + int(extra):
        return False
    for i, value in enumerate(times):
        step = last if i == len(indices) else indices[i]
        if not math.isclose(tinit + dt * step, value, abs_tol=1.0e-4, rel_tol=2.0e-7):
            return False
    return True


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_stage_chain(root: Path) -> list[dict[str, Any]]:
    """Verify the hardened driver's stage records, including inputs to grompp after each restart."""
    if not any((root / f"{stage}.stage-{kind}").exists()
               for stage in ("nvt", "npt", "npt_hold", "npt_taper", "npt_release", "md")
               for kind in ("inputs", "outputs")):
        return []
    root = root.resolve()
    checked: dict[Path, str] = {}

    def verify(name: str, required: set[str], header: str | None = None) -> set[str]:
        lines = (root / name).read_text(encoding="utf-8").splitlines()
        if header is not None and (not lines or lines.pop(0) != header):
            raise ValueError(f"Wrong stage or seed in {name}")
        entries = set()
        for line in lines:
            match = re.fullmatch(r"([a-f0-9]{64})  (.+)", line)
            if not match:
                raise ValueError(f"Malformed file digest in {name}")
            key = match[2]
            relative = Path(key)
            path = (root / relative).resolve()
            if relative.is_absolute() or not (
                path.parent == root
                or (path.is_relative_to(root.parent) and path.suffix == ".itp"
                    and re.fullmatch(r"\.\./(?:[^/]+\.amb2gmx|Ligand_Forcefield/[^/]+\.amb2gmx_\d+)/[^/]+\.itp", key))
            ):
                raise ValueError(f"Unexpected stage file in {name}")
            if path not in checked:
                checked[path] = _file_digest(path)
            if checked[path] != match[1]:
                raise ValueError(f"Changed {key} in {name}")
            entries.add(key)
        if not required <= entries:
            raise ValueError(f"Missing stage file in {name}: {sorted(required - entries)}")
        return entries

    line = (root / "md.inputs").read_text(encoding="utf-8").splitlines()[0]
    flags = re.fullmatch(r"seed=(\d*) taper=([01])", line)
    if not flags:
        raise ValueError("Invalid MD production receipt")
    production = verify("md.inputs", {"topol.top", "md.mdp", "md.tpr"}, line)
    verify("em.inputs", {"topol.top", "em.gro", "em.log", "em.tpr"})
    stages = [("nvt", 1)] if "nvt.mdp" in production else []
    if flags[2] == "1":
        stages.extend([("npt_hold", 2), ("npt_taper", 3), ("npt_release", 4)])
    elif "npt.mdp" in production:
        stages.append(("npt", 2))
    stages.append(("md", 5))
    previous = "em"
    report = []
    for stage, offset in stages:
        inputs = {f"{stage}.{ext}" for ext in ("tpr", "mdp", "effective.mdp")}
        inputs.update({"topol.top", f"{previous}.gro"})
        if previous != "em":
            inputs.add(f"{previous}.cpt")
        if flags[1]:
            inputs.add(f"{stage}.seeded.mdp")
        if stage.startswith("npt_"):
            inputs.add(f"{stage}.processed.top")
        verify(f"{stage}.stage-inputs", inputs, f"stage={stage} {line}")
        settings = mdp_fields(root / f"{stage}.effective.mdp")
        outputs = {f"{stage}.{ext}" for ext in ("log", "gro", "cpt", "edr")}
        if int(settings.get("nstxout-compressed", 0)) > 0:
            outputs.add(f"{stage}.xtc")
        verify(f"{stage}.stage-outputs", outputs)
        text = (root / f"{stage}.log").read_text(encoding="utf-8", errors="replace")
        actual = _settings(text)
        if not {"nsteps", "dt"} <= actual.keys() or not re.search(r"(?m)^\s*Step\s+Time\s*$", text):
            raise ValueError(f"Incomplete {stage} integration log")
        for key in actual.keys() & settings.keys():
            if not math.isclose(float(settings[key]), float(actual[key]), abs_tol=1.0e-10):
                raise ValueError(f"Changed {stage} parameter {key}")
        seeds = {int(value) for value in re.findall(r"(?mi)^\s*ld[-_]seed\s*=\s*(-?\d+)", text)}
        if flags[1] and seeds != {int(flags[1]) + offset}:
            raise ValueError(f"Changed {stage} seed")
        n = int(actual["nsteps"])
        dt = float(actual["dt"])
        check_integration(text, n + int(actual.get("init-step", 0)), dt,
                          tinit=float(actual.get("tinit", 0)), allow_restraints=stage != "md")
        report.append(dict(stage=stage, duration_ps=n * dt, seeds=sorted(seeds),
                           tpr_sha256=checked[(root / f"{stage}.tpr").resolve()]))
        previous = stage
    return report


def _compare_endpoint(universe: Any, gro: Path, precision: float) -> dict[str, Any]:
    """Allow GRO and XTC rounding, including different lattice images of the same atoms."""
    import numpy as np
    from MDAnalysis.coordinates.GRO import GROReader
    from MDAnalysis.lib.distances import minimize_vectors

    final = universe.trajectory[-1]
    result: dict[str, Any] = dict(passed=False, gro_sha256=hashlib.sha256(gro.read_bytes()).hexdigest())
    with GROReader(str(gro)) as reader:
        snapshot = reader.ts
        if final.n_atoms != snapshot.n_atoms:
            return {**result, "reason": "atom_count"}
        with gro.open(encoding="utf-8", errors="replace") as handle:
            handle.readline()
            handle.readline()
            for name, residue in zip(universe.atoms.names, universe.atoms.resnames):
                line = handle.readline()
                if (line[10:15].strip(), line[5:10].strip()) != (name[:5], residue[:5]):
                    return {**result, "reason": "atom_identity"}
        if final.dimensions is None or snapshot.dimensions is None or not np.allclose(
            final.triclinic_dimensions, snapshot.triclinic_dimensions, rtol=0, atol=0.001,
        ):
            return {**result, "reason": "box"}
        delta = final.positions.astype(float) - snapshot.positions
        if not np.isfinite(delta).all():
            return {**result, "reason": "nonfinite_coordinates"}
        delta = minimize_vectors(delta, final.dimensions)
        maximum = float(np.linalg.norm(delta, axis=1).max())
        # GRO coordinates have a half-step of 0.005 A. XTC precision is per nm.
        limit = math.sqrt(3) * (0.005 + 5 / precision) + 0.001
        result.update(max_distance_A=maximum, tolerance_A=limit, passed=maximum <= limit)
        return result


def audit_md_trajectory(
    root: Path, *, backend: str, times: Sequence[float], frames: int, xtc: Path | None,
    universe: Any = None,
) -> dict[str, Any]:
    """Keep standalone trajectories separate from setup snapshots and incomplete native runs."""
    errors: list[str] = []
    report: dict[str, Any] = {
        "errors": errors, "source": "standalone", "frames": frames, "time_unit": "ps",
        "rmsd_unit": "angstrom", "reference": "first_production_frame", "alignment": "protein_N_CA_C",
    }
    if backend in {"pure_python_stage_snapshots_gro", "pure_python_single_gro"}:
        report.update(source="snapshots", reference="first_available_snapshot")
        errors.append("NO_PRODUCTION_TRAJECTORY")
    if xtc is not None and backend.startswith("pure_python_"):
        errors.append("UNREAD_PRODUCTION_XTC")
    if frames < 2:
        errors.append("INSUFFICIENT_TRAJECTORY_FRAMES")
    finite = all(map(math.isfinite, times))
    if not finite:
        errors.append("NONFINITE_FRAME_TIME")
    elif times:
        report.update(first_ps=times[0], last_ps=times[-1])
        if len(times) != frames or (len(set(times)) > 1 and any(a >= b for a, b in zip(times, times[1:]))):
            errors.append("INVALID_FRAME_TIMELINE")

    log = root / "md.log"
    effective = root / "md.effective.mdp"
    native = effective.exists() or (root / "md.tpr").exists() or (root / "md.inputs").exists()
    try:
        text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        stages = verify_stage_chain(root)
        if stages:
            report["verified_stages"] = stages
        settings = _settings(text)
        if native or settings or "GROMACS version:" in text:
            report["source"] = "native"
            report["log_sha256"] = hashlib.sha256(log.read_bytes()).hexdigest()
            dt = float(settings["dt"])
            n = int(settings["nsteps"])
            tinit = float(settings.get("tinit", 0))
            start = int(settings.get("init-step", 0))
            if not (n > 0 and start >= 0 and math.isfinite(dt) and dt > 0 and math.isfinite(tinit)):
                raise ValueError("Invalid MD time settings")
            if not re.search(r"(?m)^[ \t]*Step[ \t]+Time[ \t]*$", text):
                raise ValueError("Missing MD integration history")
            check_integration(text, n + start, dt, tinit=tinit)
            report.update(start_step=start, nsteps=n, dt_ps=dt, duration_ps=n * dt)
            for path in (effective, root / "md.mdp"):
                if path.is_file():
                    params = mdp_fields(path)
                    for name in settings.keys() & params.keys():
                        if not math.isclose(float(params[name]), float(settings[name]), abs_tol=1e-10):
                            raise ValueError(f"Executed {name} disagrees with {path.name}")
            if xtc is not None or "nstxout-compressed" in settings:
                stride = int(settings["nstxout-compressed"])
                report["stride_steps"] = stride
                if stride > 0 and xtc is None:
                    errors.append("MISSING_PRODUCTION_XTC")
                elif xtc is not None and (
                    stride <= 0 or not finite or len(times) != frames
                    or not _matches_schedule(times, start=start, steps=n, dt=dt, stride=stride, tinit=tinit)
                ):
                    errors.append("INCOMPLETE_PRODUCTION_XTC")
                elif (
                    xtc is not None and xtc.name == "md.xtc" and universe is not None
                    and (root / "md.gro").is_file()
                    and math.isclose(times[-1], tinit + (start + n) * dt, abs_tol=1.0e-4, rel_tol=2.0e-7)
                ):
                    precision = float(settings.get("compressed-x-precision", 1000))
                    if not math.isfinite(precision) or precision <= 0:
                        raise ValueError("Invalid XTC precision")
                    endpoint = _compare_endpoint(universe, root / "md.gro", precision)
                    report["terminal_snapshot"] = endpoint
                    if not endpoint["passed"]:
                        errors.append("MD_ENDPOINT_MISMATCH")
    except (ValueError, OSError, KeyError, OverflowError, EOFError, IndexError) as exc:
        errors.append("INVALID_MD_PRODUCTION_RECORD")
        report["detail"] = str(exc)
    report["passed"] = not errors
    return report
