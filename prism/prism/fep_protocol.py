"""Audit the executed GROMACS protocol before accepting a closed FEP network."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from prism.fep_execution import (
    active_soft_core, check_controls, check_integration, check_relaxation, log_matches_plan, log_vectors,
    mdp_fields, mdp_vectors, validate_seed_plan,
)
from prism.fep_settings import check_charge_path, printed_lambdas
from prism.fep_trajectory import audit_trajectory
from prism.forcefield_snapshot import local_forcefields
from prism.gromacs_topology import ordered_interactions


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _execution(log: Path, index: int, count: int) -> tuple[dict, tuple, int]:
    text = _read(log)
    fields = dict(re.findall(r"(?m)^[ \t]*([\w-]+)[ \t]*=[ \t]*(\S+)", text))
    if "Finished mdrun" not in text:
        raise ValueError("unfinished production")
    if int(fields["init-lambda-state"]) != index or int(fields["n-lambdas"]) != count:
        raise ValueError("window identity or count mismatch")
    temp = re.search(r"(?m)^[ \t]*ref-t:[ \t]*(.+)", text)
    if not temp:
        raise ValueError("missing temperature")
    settings = {key: float(fields[key]) for key in ("dt", "rvdw", "rvdw-switch", "rcoulomb", "sc-alpha")}
    settings["softcore"] = {k: fields[k] for k in (
        "sc-function", "sc-coul", "sc-power", "sc-r-power", "sc-sigma", "sc-gapsys-scale-linpoint-lj",
        "sc-gapsys-scale-linpoint-q", "sc-gapsys-sigma-lj",
    )}
    settings.update(temperature_K=[float(v) for v in temp[1].split()], vdw=fields["vdw-modifier"],
                    electrostatics=fields["coulombtype"], duration_ps=round(settings["dt"] * int(fields["nsteps"]), 6))
    if (not all(math.isfinite(v) and v > 0 for v in (*settings["temperature_K"], settings["duration_ps"], settings["dt"]))
            or not all(math.isfinite(settings[key]) for key in ("rvdw", "rvdw-switch", "rcoulomb", "sc-alpha"))):
        raise ValueError("nonfinite production controls")
    settings["temperature_K"] = sorted(set(settings["temperature_K"]))
    if len(settings["temperature_K"]) != 1:
        raise ValueError("Mixed production temperatures")
    check_integration(text, int(fields["nsteps"]), settings["dt"])
    active_soft_core(fields)
    return settings, log_vectors(text, count), int(fields["nstdhdl"])


def _zinc_thiols(receptor: str, initial: Path) -> list[int]:
    """Flag an explicit thiol proton on a PDB LINK donor for chemical review."""
    links = set()
    for line in receptor.splitlines():
        if not line.startswith("LINK  "):
            continue
        ends = [(line[12:16].strip(), line[17:20].strip(), line[22:26]),
                (line[42:46].strip(), line[47:50].strip(), line[52:56])]
        for a, b in (ends, ends[::-1]):
            if a[:2] == ("SG", "CYS") and b[0].upper() == "ZN":
                links.add(int(a[2]))
    if not links:
        return []
    found = set()
    counts = {}
    with initial.open() as stream:
        next(stream)
        for _ in range(int(next(stream))):
            line = next(stream)
            if line[10:15].strip() == "SG" and int(line[:5]) in links:
                counts[int(line[:5])] = counts.get(int(line[:5]), 0) + 1
            if line[5:10].strip() == "CYS" and line[10:15].strip() in {"HG", "HG1"} and int(line[:5]) in links:
                found.add(int(line[:5]))
    if any(counts.get(site) != 1 for site in links):
        raise ValueError("Unresolved or ambiguous zinc donor residue indices")
    return sorted(found)


def _parameter_rows(path: Path, section: str):
    active = False
    for line in _read(path).splitlines():
        row = line.partition(";")[0].strip()
        if row.startswith("["):
            active = row.strip("[] ").strip() == section
        elif active and row and not row.startswith("#"):
            yield row.split()


def endpoint_parameters(root: Path) -> dict[str, str]:
    """Compare charges, masses, LJ and bonded terms in original ligand order."""
    hybrid = root / "common/hybrid"
    lj = {r[0]: tuple(map(float, r[-2:])) for r in
          _parameter_rows(hybrid / "atomtypes_hybrid.itp", "atomtypes")}
    atoms = {"a": {}, "b": {}}
    indices = {"a": {}, "b": {}}
    source = {}
    active = False
    for line in _read(hybrid / "hybrid.itp").splitlines():
        if match := re.match(r"\s*;\s*source_([ab])_index:\s*(\d+)", line):
            source[match[1]] = int(match[2])
            continue
        row = line.partition(";")[0].strip()
        if row.startswith("["):
            active = row.strip("[] ").strip() == "atoms"
        elif active and row and not row.startswith("#"):
            parts = row.split()
            for side, values in atoms.items():
                kind, charge = parts[8:10] if side == "b" and len(parts) >= 11 else (parts[1], parts[6])
                if kind.upper().startswith("DUM"):
                    continue
                idx = source.get(side)
                if idx is None or idx in values:
                    raise ValueError("Ambiguous endpoint atom map")
                atom_id = int(parts[0])
                if atom_id in indices[side]:
                    raise ValueError("Duplicate hybrid atom index")
                indices[side][atom_id] = idx
                if len(parts) not in (8, 11):
                    raise ValueError("Explicit endpoint masses are required")
                mass = float(parts[10] if side == "b" and len(parts) == 11 else parts[7])
                if mass <= 0 or (len(parts) == 11 and abs(float(parts[7]) - float(parts[10])) > 1e-5):
                    raise ValueError("Invalid or non-invariant hybrid mass")
                params = (float(charge), mass, *lj[kind])
                if not all(math.isfinite(p) for p in params):
                    raise ValueError("Nonfinite endpoint parameters")
                values[idx] = tuple(0.0 if x == 0 else x for x in params)
            source.clear()
    if any(not v or sorted(v) != list(range(1, len(v) + 1)) for v in atoms.values()):
        raise ValueError("Incomplete endpoint atom map")
    terms = {"a": [], "b": []}
    for name, size, width in (("bonds", 2, 2), ("constraints", 2, 1), ("pairs", 2, 0),
                              ("angles", 3, 2), ("dihedrals", 4, 3)):
        for row in _parameter_rows(hybrid / "hybrid.itp", name):
            ids = list(map(int, row[:size]))
            function = int(row[size])
            params = tuple(map(float, row[size + 1:]))
            if not all(map(math.isfinite, params)):
                raise ValueError("Nonfinite bonded parameters")
            for side, mapping in indices.items():
                if not all(i in mapping for i in ids):
                    continue
                order = tuple(mapping[i] for i in ids)
                values = params
                if width and len(values) == 2 * width:
                    values = values[:width] if side == "a" else values[width:]
                if name in {"bonds", "angles", "dihedrals"} and len(values) >= 2 and values[1] == 0:
                    continue
                values = tuple(x if x else 0.0 for x in values)
                terms[side].append((name, min(order, order[::-1]), function, values))
    return {side: _sha(json.dumps([sorted(v.items()), sorted(terms[side])]).encode()) for side, v in atoms.items()}


def linked_zinc_thiols(root: Path, *, repeat: int = 1) -> list[int]:
    return _zinc_thiols(_read(root / "common/protein/receptor.pdb"), root / f"bound/repeat{repeat}/input/conf.gro")


def plan_fingerprint(root: Path) -> str:
    """Bind the production MDPs and topology inputs before any concurrent leg is started."""
    files = []
    for pattern in ("common/hybrid/*.itp", "*/repeat*/mdps/*.mdp", "*/repeat*/*.itp",
                    "*/repeat*/topol.top", "*/repeat*/coion_metadata.json",
                    "*/repeat*/zinc_site.json", "*/repeat*/input/conf.gro", "*/repeat*/mdps/lambda_schedule.json"):
        files.extend(root.glob(pattern))
    if not files:
        raise ValueError("No FEP plan files")
    entries = [(str(f.relative_to(root)), _sha(f.read_bytes())) for f in sorted(files)]
    for top in sorted(root.glob("*/repeat*/topol.top")):
        for name, digest in local_forcefields(top.parent).items():
            entries.append((str(top.parent.relative_to(root) / name), digest))
    return _sha(json.dumps(entries).encode())


def changed_polar_hydrogens(itp: Path) -> list[int]:
    """Screen retained O/N hydrogens with a charge or atom-type perturbation.

    A changed type can enter the free-energy kernel even with identical charges.
    Keep appearing and disappearing sites out of the retained-atom veto. There
    is no fully interacting hydrogen at both endpoints for such a site.
    """
    atoms = {int(r[0]): r for r in _parameter_rows(itp, "atoms")}
    sites = set()
    for bond in (*_parameter_rows(itp, "bonds"), *_parameter_rows(itp, "constraints")):
        a, b = map(int, bond[:2])
        for h, partner in ((a, b), (b, a)):
            row = atoms[h]
            if (len(row) >= 11 and row[4].upper().lstrip("0123456789").startswith("H")
                    and atoms[partner][4].upper().lstrip("0123456789").startswith(("O", "N"))
                    and not any(row[k].upper().startswith("DUM") for k in (1, 8))
                    and (row[1] != row[8] or float(row[6]) != float(row[9]))):
                sites.add(h)
    return sorted(sites)


def polar_water_contact(snapshot: Path, sites: list[int], cutoff_A: float = 1.1) -> dict | None:
    """Screen one native final frame for a severe H-H overlap, in angstroms.

    This is a review trigger. A clean snapshot cannot exclude transient contacts.
    Scan only the relevant ligand and solvent atoms. A reduced GROMACS cell
    has zero a.z and b.z, so the periodic z distance is a strict lower bound.
    """
    from prism.physics_readout import _gro_box_angstrom, _pbc_dist_sq

    lines = snapshot.read_bytes().splitlines()
    n = int(lines[1])
    if n + 3 != len(lines):
        raise ValueError("Expected a single complete production GRO")
    dimensions = list(map(float, lines[-1].split()))
    if len(dimensions) not in (3, 9) or not all(map(math.isfinite, dimensions)):
        raise ValueError("Invalid solvent box")
    box = _gro_box_angstrom(dimensions)
    if not box:
        raise ValueError("Missing periodic solvent box")

    def xyz(line):
        pt = tuple(10 * float(line[i:i+8]) for i in (20, 28, 36))
        if not all(map(math.isfinite, pt)):
            raise ValueError("Nonfinite contact coordinates")
        return pt

    if not math.isfinite(cutoff_A) or cutoff_A <= 0:
        raise ValueError("Invalid H-H distance cutoff")
    ligand = {}
    for site in sites:
        if not 1 <= site <= n:
            raise ValueError("Invalid polar hydrogen index")
        row = lines[1 + site]
        if row[5:10].strip() not in {b"LIG", b"HYB", b"LIG_1"} or not row[10:15].strip().upper().lstrip(b"0123456789").startswith(b"H"):
            raise ValueError("Unexpected hybrid order in production snapshot")
        ligand[site] = xyz(row)
    best, hit = cutoff_A ** 2, None
    water_present = False
    for idx, row in enumerate(lines[2:-1], 1):
        if row[5:10].strip() not in {b"SOL", b"WAT", b"HOH"}:
            continue
        if not row[10:15].strip().upper().lstrip(b"0123456789").startswith(b"H"):
            continue
        water_present = True
        z = 10 * float(row[36:44])
        for i, pt in ligand.items():
            if abs(math.remainder(z - pt[2], box[2])) >= cutoff_A:
                continue
            d2 = _pbc_dist_sq(pt, xyz(row), box)
            if d2 < best:
                best = d2
                hit = {"ligand_index": i, "water_index": idx, "distance_A": round(math.sqrt(d2), 4)}
    if sites and not water_present:
        raise ValueError("No explicit water hydrogens in the FEP snapshot")
    return hit


def _production_xvg(window: Path, index: int, settings: dict, schedule: tuple, stride: int) -> str:
    """Bind the exact foreign-state work series to the executed window."""
    from prism.physics_readout import _find_window_xvg, _parse_dhdl_xvg_stdlib

    path = _find_window_xvg(window)
    if path is None:
        raise ValueError(f"Missing work series in {window}")
    parsed = _parse_dhdl_xvg_stdlib(path, temp_k=settings["temperature_K"][0])
    fields = dict(schedule)
    targets = list(zip(*(fields[k] for k in ("mass", "coul", "vdw", "bonded")), strict=True))
    columns = parsed["delta_h_cols"]
    labels = [c[2] for c in columns]
    if (parsed["subtitle_state"] != index or len(labels) != len(targets) or len(set(labels)) != len(labels)
            or any(label != expected and label not in printed_lambdas(expected, ".4f")
                   for label, expected in zip(labels, targets))):
        raise ValueError(f"Wrong work state or schedule in {path}")
    step = settings["dt"] * stride
    rows = parsed["rows"]
    if step <= 0 or len(rows) != 1 + math.floor(settings["duration_ps"] / step + 1e-7):
        raise ValueError(f"Incomplete work time coverage in {path}")
    for i, row in enumerate(rows):
        if (not all(map(math.isfinite, row)) or abs(row[0] - i * step) > 0.0001
                or abs(row[columns[index][0]]) > 1e-5):
            raise ValueError(f"Invalid work series, time or diagonal in {path}")
    return _sha(path.read_bytes())


def audit_run_protocol(root: str | Path, *, repeat: int = 1) -> dict[str, Any]:
    """Compare production logs, generated MDPs, the bound topology and input receptor."""
    root = Path(root)
    if (root / "GMX_PROLIG_FEP").is_dir():
        root = root / "GMX_PROLIG_FEP"
    errors, legs = [], {}
    result = {"passed": False, "errors": errors, "legs": legs}
    bound = root / "bound" / f"repeat{repeat}"
    try:
        top = _read(bound / "topol.top")
        ff = re.search(r'(?m)^#include\s+["<](?:[^"\n]*/)?([^/"\n]+\.ff)/forcefield.itp', top)
        if not ff:
            raise ValueError("unknown protein force field")
        section = re.split(r"(?im)^\s*\[\s*molecules\s*\]", top)[-1]
        components = re.findall(r"(?m)^[ \t]*([\w.-]+)[ \t]+(\d+)", section)
        if not components or not any(key == "HYB" for key, _ in components):
            raise ValueError("missing hybrid topology")
        receptor = _read(root / "common/protein/receptor.pdb")
        if not receptor.strip():
            raise ValueError("missing receptor")
        # Hash the receptor input, excluding water and generator timestamps.
        protein = [line[:66] for line in receptor.splitlines() if line.startswith(("ATOM  ", "HETATM", "LINK  "))
                   and line[17:20].strip() not in {"HOH", "WAT", "SOL"}]
        if not protein:
            raise ValueError("no receptor coordinates")
        result["receptor_sha256"] = _sha("\n".join(protein).encode())
        result["protein_ff"] = ff[1]
        result["local_forcefields"] = local_forcefields(bound)
        solvent = root / "unbound" / f"repeat{repeat}"
        if result["local_forcefields"] != local_forcefields(solvent):
            errors.append("LEG_FORCE_FIELD_MISMATCH")
        result["cofactors"] = sorted([key, int(n)] for key, n in components
                                      if key.startswith("LIG_") or key in {"COF", "ADP", "ATP", "FAD", "NAD"})
        from prism.terminal_caps import attached_caps, validate_caps
        from prism.zinc import validate_zinc_model, zinc_snapshot

        try:
            result["terminal_caps"] = validate_caps(attached_caps(receptor), bound)
        except (ValueError, OSError, TypeError, KeyError, IndexError) as exc:
            result["terminal_cap_error"] = str(exc)
            errors.append("UNVERIFIED_TERMINAL_CAPS")

        result["linked_zinc_thiols"] = _zinc_thiols(receptor, bound / "input/conf.gro")
        try:
            result["zinc_model"] = validate_zinc_model(receptor, bound)
            if result["zinc_model"]:
                result["zinc_initial"] = zinc_snapshot(bound / "input/conf.gro", result["zinc_model"])
                if not result["zinc_initial"]["intact"]:
                    errors.append("INVALID_INITIAL_ZINC_SITE")
        except (ValueError, OSError, TypeError, KeyError, IndexError) as exc:
            result["zinc_error"] = str(exc)
            errors.append("UNVERIFIED_ZINC_MODEL")
        if result["linked_zinc_thiols"]:
            errors.append("PROTONATED_ZINC_DONOR")
        result["cofactor_topology"] = [
            _sha(ordered_interactions(_read(p)).encode()) for p in sorted(bound.glob("cofactor_[0-9]*.itp"))
        ]
        cofactor_types = bound / "cofactor_atomtypes.itp"
        if cofactor_types.is_file():
            result["cofactor_atomtypes"] = _sha(cofactor_types.read_bytes())
        manifest = root.parent / "edge_inputs.json"
        plan_path = root.parent / "production_plan.json"
        if manifest.is_file() and not plan_path.is_file():
            errors.append("MISSING_PRODUCTION_PLAN")
        plan = {}
        if plan_path.is_file():
            plan = json.loads(_read(plan_path))
            if plan["sha256"] != plan_fingerprint(root):
                errors.append("PRODUCTION_PLAN_CHANGED")
            if "seeds" in plan:
                try:
                    validate_seed_plan(root, plan["seeds"])
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    errors.append("INVALID_SEED_PLAN")
                    result["seed_error"] = str(exc)
        if manifest.is_file():
            inputs = json.loads(_read(manifest))
            result["requested"] = {k: inputs.get(k) for k in ("lff", "charge_strategy", "crystal_water")}
            expected = len(inputs["cofactor_sha256"]) if "cofactor_sha256" in inputs else int(bool(inputs["sha256"][-1]))
            if expected != sum(n for _, n in result["cofactors"]) or expected != len(result["cofactor_topology"]):
                errors.append("COFACTOR_MISMATCH")
        from prism.fep_ions import validate_coions

        try:
            result["coions"] = validate_coions(root, repeat)
        except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError) as exc:
            errors.append("UNVERIFIED_COION")
            result["coion_error"] = str(exc)
        result["endpoints"] = endpoint_parameters(root)
        result["endpoint_schema"] = "ordered-parameters-with-masses/2"
        polar = changed_polar_hydrogens(root / "common/hybrid/hybrid.itp")
        result["changed_polar_hydrogens"] = polar
        result["polar_water_contacts"] = []
        work = {}
        trajectories = []
        result["trajectories"] = trajectories
        schedules = set()
        production_seeds = set()
        scaffold = root / "fep_scaffold.json"
        for name in ("bound", "unbound"):
            d = root / name / f"repeat{repeat}"
            metadata = [json.loads(_read(p)) for p in (scaffold, d / "mdps/lambda_schedule.json") if p.is_file()]
            if plan.get("patch"):
                metadata.append(plan["patch"])
            logs = sorted(d.glob("window_*/prod.log"))
            indices = [int(f.parent.name.split("_")[-1]) for f in logs]
            if len(logs) < 2 or sorted(indices) != list(range(len(logs))):
                raise ValueError(f"Incomplete {name} production")
            planned = {int(p.stem.split("_")[-1]) for p in (d / "mdps").glob("prod_*.mdp")}
            if set(indices) != planned:
                errors.append(f"{name.upper()}_WINDOW_PLAN_MISMATCH")
            protocols, strides = {}, set()
            for log, index in zip(logs, indices):
                settings, observed, stride = _execution(log, index, len(logs))
                schedule = observed
                mdp = d / "mdps" / f"prod_{index:02d}.mdp"
                if mdp.is_file():
                    raw = mdp_fields(mdp)
                    schedule = mdp_vectors(raw)
                    if not log_matches_plan(observed, schedule):
                        errors.append(f"{name.upper()}_SCHEDULE_MISMATCH")
                    if schedule not in schedules:
                        vectors = dict(schedule)
                        check_charge_path(root / "common/hybrid/hybrid.itp", vectors["coul"], vectors["vdw"])
                    try:
                        check_relaxation(log.parent, index, raw, schedule, metadata)
                    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
                        errors.append(f"{name.upper()}_WINDOW_SETTINGS_MISMATCH")
                        result.setdefault("window_errors", []).append(
                            {"leg": name, "index": index, "reason": str(exc)}
                        )
                try:
                    work[f"{name}/{index}"] = _production_xvg(log.parent, index, settings, schedule, stride)
                except (OSError, ValueError, IndexError) as exc:
                    errors.append(f"{name.upper()}_INVALID_WORK_SERIES")
                    result.setdefault("work_errors", []).append(str(exc))
                if name == "bound" and result.get("zinc_model"):
                    coordination = zinc_snapshot(log.with_name("prod.gro"), result["zinc_model"])
                    result.setdefault("zinc_final", []).append(dict(coordination, window=index))
                    if not coordination["intact"]:
                        errors.append("ZINC_COORDINATION_OUTLIER")
                if polar:
                    hit = polar_water_contact(log.with_name("prod.gro"), polar)
                    if hit:
                        result["polar_water_contacts"].append(dict(hit, leg=name, window=index))
                        errors.append("POLAR_WATER_HH_OVERLAP")
                schedules.add(schedule)
                strides.add(stride)
                if mdp.is_file():
                    if int(raw.get("nstxout-compressed", 0)) > 0:
                        try:
                            frames = audit_trajectory(
                                log.parent, raw, polar, result.get("zinc_model") if name == "bound" else None,
                            )
                        except (OSError, ValueError, IndexError, RuntimeError, EOFError) as exc:
                            errors.append(f"{name.upper()}_INVALID_TRAJECTORY")
                            result.setdefault("trajectory_errors", []).append(
                                {"leg": name, "index": index, "reason": str(exc)}
                            )
                        else:
                            trajectories.append(dict(frames, leg=name, window=index))
                            if frames.get("polar_overlap_count"):
                                errors.append("POLAR_WATER_HH_OVERLAP")
                                result["polar_water_contacts"].append(
                                    dict(frames["closest_overlap"], leg=name, window=index, source="xtc")
                                )
                            if frames.get("zinc", {}).get("invalid_frames"):
                                errors.append("ZINC_COORDINATION_OUTLIER")
                    controls, issues, seed = check_controls(log, raw)
                    settings["controls"] = controls
                    if issues:
                        errors.append(f"{name.upper()}_MDP_LOG_MISMATCH")
                        result.setdefault("control_mismatches", []).append(
                            {"leg": name, "index": index, "fields": issues}
                        )
                    if seed is not None:
                        if seed in production_seeds:
                            errors.append("DUPLICATE_PRODUCTION_SEED")
                        production_seeds.add(seed)
                    if (float(raw["dt"]) != settings["dt"] or int(raw["nstdhdl"]) != stride
                            or raw.get("sc-function", "beutler").strip() != settings["softcore"]["sc-function"]
                            or round(int(raw["nsteps"]) * settings["dt"], 6) != settings["duration_ps"]
                            or int(raw["init-lambda-state"]) != index):
                        errors.append(f"{name.upper()}_MDP_LOG_MISMATCH")
                else:
                    errors.append(f"{name.upper()}_WINDOW_PLAN_MISMATCH")
                token = json.dumps(settings, sort_keys=True)
                protocols.setdefault(token, []).append(index)
            legs[name] = {"windows": len(logs), "stride_steps": sorted(strides),
                          "settings": [dict(json.loads(k), indices=v) for k, v in protocols.items()]}
            if any(row["dt"] > 0.002 for row in legs[name]["settings"]):
                from prism.hmr import audit_solute

                try:
                    patch = plan.get("patch", {})
                    if patch.get("hmr_enabled") is False:
                        raise ValueError("Long step requested with HMR disabled")
                    target = float(patch.get("h_mass_amu", 3.024))
                    report = audit_solute(root, d, target)
                    result.setdefault("hmr", {})[name] = {"h_mass_amu": target, "solute_hydrogens": report}
                    if any(row.get("controls", {}).get("constraints") not in {
                        "h-bonds", "all-bonds", "h-angles", "all-angles",
                    } for row in legs[name]["settings"]):
                        raise ValueError("Missing constraints for a long step")
                except (ValueError, OSError, TypeError) as exc:
                    errors.append(f"{name.upper()}_UNVERIFIED_HMR")
                    result.setdefault("hmr_errors", {})[name] = str(exc)
            if len(protocols) != 1 or len(strides) != 1:
                errors.append(f"{name.upper()}_MIXED_PROTOCOLS")
        if len(schedules) != 1:
            errors.append("INCONSISTENT_LAMBDA_SCHEDULE")
        result["work_sha256"] = _sha(json.dumps(work, sort_keys=True).encode())
        result["sampled_frames"] = sum(t["frames"] for t in trajectories)
        if len({t["sha256"] for t in trajectories}) != len(trajectories):
            errors.append("DUPLICATE_PRODUCTION_TRAJECTORY")
        result["trajectory_sha256"] = _sha(json.dumps(
            [(t["leg"], t["window"], t["sha256"]) for t in trajectories], sort_keys=True,
        ).encode()) if trajectories else None
        result["schedule_sha256"] = _sha(repr(sorted(schedules)).encode())
        if production_seeds:
            result["production_seeds"] = sorted(production_seeds)
        first, second = (legs[side]["settings"][0] for side in ("bound", "unbound"))
        if (any(first.get(k) != second.get(k) for k in set(first) | set(second) if k != "indices")
                or legs["bound"]["stride_steps"] != legs["unbound"]["stride_steps"]):
            errors.append("LEG_PROTOCOL_MISMATCH")
        signature = {k: result.get(k) for k in (
            "protein_ff", "local_forcefields", "terminal_caps", "receptor_sha256", "cofactors", "requested",
            "cofactor_topology", "cofactor_atomtypes", "zinc_model",
        )}
        for leg in legs:
            signature[leg] = [{k: v for k, v in s.items() if k != "indices"} for s in legs[leg]["settings"]]
            signature[f"{leg}_stride"] = legs[leg]["stride_steps"]
            signature[f"{leg}_h_mass"] = result.get("hmr", {}).get(leg, {}).get("h_mass_amu")
        result["protocol_sha256"] = _sha(json.dumps(signature, sort_keys=True).encode())
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, StopIteration, OverflowError) as exc:
        errors.append("UNVERIFIED_RUN_PROTOCOL")
        result["detail"] = str(exc)
    result["errors"] = sorted(set(errors))
    result["passed"] = not errors
    return result


def cycle_protocol_errors(edges) -> list[str]:
    """Only comparable, audited edges can support a closed-cycle decision."""
    if not isinstance(edges, (list, tuple)) or not edges:
        return ["UNVERIFIED_RUN_PROTOCOL"]
    identities = set()
    nodes = {}
    reasons = set()
    for row in edges:
        audit = row.get("run_protocol") if isinstance(row, dict) else None
        if not isinstance(audit, dict):
            reasons.add("UNVERIFIED_RUN_PROTOCOL")
            continue
        if audit.get("passed") is not True or audit.get("errors") != []:
            reasons.add("UNVERIFIED_RUN_PROTOCOL")
        key = audit.get("protocol_sha256")
        if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key):
            reasons.add("UNVERIFIED_RUN_PROTOCOL")
        else:
            identities.add(key)
        for side, name in (("a", "from_id"), ("b", "to_id")):
            node = row.get(name)
            endpoints = audit.get("endpoints")
            digest = endpoints.get(side) if isinstance(endpoints, dict) else None
            if not isinstance(node, str) or not node or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                reasons.add("UNVERIFIED_ENDPOINT_PARAMETERS")
            elif nodes.setdefault(node, digest) != digest:
                reasons.add("INCONSISTENT_ENDPOINT_PARAMETERS")
    if len(identities) > 1:
        reasons.add("MIXED_CYCLE_PROTOCOLS")
    return sorted(reasons)
