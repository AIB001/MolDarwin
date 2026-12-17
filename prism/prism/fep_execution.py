"""Bind PRISM FEP production inputs to the effective settings and integration log."""

from __future__ import annotations

import math
import re
from pathlib import Path


def _key(key: str) -> str:
    label = key.lower().replace("_", "-")
    return {"vdwtype": "vdw-type", "nstxtcout": "nstxout-compressed"}.get(label, label)


def mdp_fields(path: Path) -> dict[str, str]:
    """Reject duplicate definitions, including the legacy underscore aliases."""
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, eq, value = line.partition(";")[0].partition("=")
        if eq:
            key = _key(name.strip())
            if key in values:
                raise ValueError(f"Duplicate {key} in {path}")
            values[key] = value.strip()
    return values


def check_integration(
    text: str, nsteps: int, dt: float, *, tinit: float = 0.0, allow_restraints: bool = False,
) -> None:
    """GROMACS can write a normal footer after interruption or an mdrun step cap."""
    failed = re.search(
        r"LINCS WARNING|SETTLE failed|water molecules? .*can(?:not|'t) be settled|"
        r"Fatal error|Segmentation fault|non-finite (?:force|energy)|"
        r"Pressure scaling more than 1%|(?:^|\s)-nsteps(?:\s|=)",
        text, re.I | re.M,
    )
    if not failed and not allow_restraints:
        failed = re.search(r"\bPosition Rest\.|\bPos\. Rest\.", text, re.I)
    if failed:
        raise ValueError(f"Invalid production log marker {failed[0].strip()!r}")
    headers = list(re.finditer(r"(?m)^[ \t]*Step[ \t]+Time[ \t]*$", text))
    if not headers:
        if re.search(r"(?m)^[ \t]*(?:GROMACS version:|Input Parameters:|Command line:)", text):
            raise ValueError("Missing production step history")
        return
    end = re.match(r"\s*(\d+)\s+(\S+)", text[headers[-1].end():])
    if not end or int(end[1]) != nsteps or not math.isclose(float(end[2]), tinit + dt * nsteps, abs_tol=0.001):
        raise ValueError("Incomplete production step or time coverage")
    if "Finished mdrun" not in text[headers[-1].end():]:
        raise ValueError("Unfinished production after restart")


_NUMERIC = (
    "mass-repartition-factor", "rcoulomb", "rcoulomb-switch", "rvdw", "rvdw-switch",
    "epsilon-r", "sc-alpha", "sc-power", "sc-r-power", "sc-sigma",
    "sc-gapsys-scale-linpoint-lj", "sc-gapsys-scale-linpoint-q", "sc-gapsys-sigma-lj",
    "lincs-order", "lincs-iter", "pme-order", "fourierspacing", "tau-p",
    "delta-lambda", "calc-lambda-neighbors", "tinit", "init-step", "nstcalcenergy",
)
_ENUMS = (
    "integrator", "cutoff-scheme", "pbc", "coulombtype", "coulomb-modifier", "vdw-type",
    "vdw-modifier", "dispcorr", "tcoupl", "pcoupl", "pcoupltype", "constraint-algorithm",
    "continuation", "free-energy", "sc-function", "sc-coul",
)


def _normalize(value: str) -> str:
    name = value.strip().lower().replace("_", "-")
    return {"yes": "true", "no": "false", "potential-shift-verlet": "potential-shift"}.get(name, name)


def _numbers(value: str) -> tuple[float, ...]:
    numbers = tuple(float(x.strip()) for x in value.replace(",", " ").split())
    if not numbers or not all(map(math.isfinite, numbers)):
        raise ValueError(f"Non-finite production parameter {value}")
    return numbers


def _same(left, right) -> bool:
    return len(left) == len(right) and all(
        math.isclose(a, b, rel_tol=5e-6, abs_tol=1e-10) for a, b in zip(left, right)
    )


def _matrix(text: str, key: str) -> list[float]:
    rows = re.findall(rf"(?im)^[ \t]*{key}\[\s*(\d)\s*\]\s*=\s*\{{([^}}]+)\}}", text)
    if not rows:
        return []
    if [i for i, _ in rows] != ["0", "1", "2"]:
        raise ValueError(f"Invalid {key} matrix")
    arr = [_numbers(row) for _, row in rows]
    if any(len(row) != 3 for row in arr):
        raise ValueError(f"Invalid {key} dimensions")
    return [arr[0][0], arr[1][1], arr[2][2], arr[0][1], arr[0][2], arr[1][2]]


def check_controls(log: Path, planned: dict[str, str]) -> tuple[dict, list[str], int | None]:
    """Compare resolved controls to requested settings with GROMACS display precision."""
    text = log.read_text(encoding="utf-8", errors="replace")
    actual = {_key(k): v for k, v in re.findall(r"(?m)^[ \t]*([\w-]+)[ \t]*=[ \t]*(\S+)", text)}
    effective = log.with_name("prod.effective.mdp")
    resolved = mdp_fields(effective) if effective.is_file() else {}
    settings: dict = {}
    issues: list[str] = []
    for key in _NUMERIC + _ENUMS:
        if key not in actual:
            if key in planned:
                issues.append(key)
            continue
        if key in _NUMERIC:
            number, = _numbers(actual[key])
            settings[key] = number
            if any(key in src and not _same((number,), _numbers(src[key])) for src in (planned, resolved)):
                issues.append(key)
        else:
            settings[key] = _normalize(actual[key])
            if any(key in src and settings[key] != _normalize(src[key]) for src in (planned, resolved)):
                issues.append(key)
    for key in ("ref-t", "tau-t"):
        vector = re.search(rf"(?im)^[ \t]*{key}:[ \t]*(.+)", text)
        if not vector:
            if key in planned:
                issues.append(key)
            continue
        values = _numbers(vector[1])
        settings[key] = sorted(set(values))
        if any(key in src and not _same(values, _numbers(src[key])) for src in (planned, resolved)):
            issues.append(key)
    if settings.get("pcoupl") not in (None, "false"):
        for key in ("ref-p", "compressibility"):
            vector = _matrix(text, key)
            if vector:
                settings[key] = vector
            for src in (planned, resolved):
                if key not in src:
                    continue
                values = _numbers(src[key])
                if len(values) == 1:
                    values = (*values, *values, *values, 0, 0, 0)
                elif len(values) == 2:
                    values = (values[0], values[0], values[1], 0, 0, 0)
                if not _same(vector, values):
                    issues.append(key)
    for key in ("constraints", "gen-vel"):
        control = resolved.get(key, planned.get(key))
        if control is not None:
            settings[key] = _normalize(control)
            if key in planned and _normalize(planned[key]) != settings[key]:
                issues.append(key)
    for key in ("dt", "nsteps", "nstdhdl", "init-lambda-state", "nstxout-compressed"):
        if key in planned and any(
            key not in src or not _same(_numbers(planned[key]), _numbers(src[key]))
            for src in (actual, resolved) if src
        ):
            issues.append(key)
    # Endpoint-only output is intentional for some protocols. Validate the
    # individual window against its input without requiring a uniform stride.
    key = "nstxout-compressed"
    if key in actual and int(actual[key]) != int(planned.get(key, 0)):
        issues.append(key)
    if int(planned.get(key, 0)) > 0:
        key = "compressed-x-precision"
        requested = _numbers(planned.get(key, "1000"))
        if len(requested) != 1 or requested[0] <= 0 or any(
            key not in src or not _same(requested, _numbers(src[key])) for src in (actual, resolved) if src
        ):
            issues.append(key)
    for src in (planned, resolved):
        if re.search(r"(?:^|\s)-D\w*POSRES", src.get("define", ""), re.I):
            issues.append("position-restraints")
        if _normalize(src.get("gen-vel", "no")) == "true":
            issues.append("production-velocity-redraw")
    for key, expected in (("delta-lambda", 0), ("tinit", 0), ("init-step", 0),
                          ("calc-lambda-neighbors", -1), ("free-energy", "true")):
        if key in settings and settings[key] != expected:
            issues.append(key)
    seed = int(actual["ld-seed"]) if "ld-seed" in actual else None
    for src in (planned, resolved):
        if "ld-seed" in src and int(src["ld-seed"]) != -1 and int(src["ld-seed"]) != seed:
            issues.append("ld-seed")
    return settings, sorted(set(issues)), seed


def validate_seed_plan(root: Path, seeds: dict) -> None:
    """Require unique explicit seeds for every declared stochastic stage."""
    if not isinstance(seeds, dict) or not seeds:
        raise ValueError("Missing FEP seed declarations")
    seen: set[int] = set()
    declared: set[str] = set()
    for filename, fields in seeds.items():
        parts = Path(filename).parts
        if len(parts) < 4:
            raise ValueError(f"Invalid seed declaration {filename}")
        leg, rep, folder, name = parts[-4:]
        if (leg not in ("bound", "unbound") or not re.fullmatch(r"repeat[1-9]\d*", rep)
                or folder != "mdps" or not re.fullmatch(r"(?:nvt|npt|npt_short_\d+|prod_\d+)\.mdp", name)):
            raise ValueError(f"Unrecognized seeded stage {filename}")
        mdp = root / leg / rep / folder / name
        rel = mdp.relative_to(root).as_posix()
        if rel in declared:
            raise ValueError(f"Duplicate FEP stage {rel}")
        declared.add(rel)
        controls = mdp_fields(mdp)
        required = {"ld-seed"}
        if _normalize(controls.get("gen-vel", "no")) == "true":
            required.add("gen-seed")
        if not isinstance(fields, dict) or set(fields) != required:
            raise ValueError(f"Missing or unexpected FEP seed in {rel}")
        for field, value in fields.items():
            if (type(value) is not int or value in seen or value <= 0 or value >= 2**31
                    or int(controls[field]) != value):
                raise ValueError(f"Invalid, duplicate or mismatched {field} in {rel}")
            seen.add(value)
    expected = {
        p.relative_to(root).as_posix() for leg in ("bound", "unbound")
        for p in (root / leg).glob("repeat*/mdps/*.mdp")
        if re.fullmatch(r"(?:nvt|npt|npt_short_\d+|prod_\d+)\.mdp", p.name)
    }
    if declared != expected:
        raise ValueError("Incomplete FEP seed declarations")


_COMPONENTS = ("mass", "coul", "vdw", "bonded")


def mdp_vectors(fields: dict) -> tuple:
    """Keep the numerical schedule as requested, before log and legend rounding."""
    from prism.fep_settings import validate_lambdas

    rows = tuple((k, _numbers(fields[f"{k}-lambdas"])) for k in sorted(_COMPONENTS))
    validate_lambdas(*(v for _, v in rows))
    return rows


def log_vectors(text: str, count: int) -> tuple:
    from prism.fep_settings import validate_lambdas

    values = {}
    for key, line in re.findall(
        r"(?m)^[ \t]*(mass|coul|vdw|bonded)-lambdas[ \t]*=[ \t]*([0-9eE.+ \t-]+)$", text,
    ):
        numbers = _numbers(line)
        if len(numbers) != count or numbers != values.setdefault(key, numbers):
            raise ValueError("Inconsistent or incomplete executed lambda schedule")
    if len(values) != len(_COMPONENTS):
        raise ValueError("Missing executed lambda schedule")
    validate_lambdas(*values.values(), check_labels=False)
    return tuple(sorted(values.items()))


def log_matches_plan(observed: tuple, requested: tuple) -> bool:
    """GROMACS logs print six significant digits. The effective MDP keeps full precision."""
    from prism.fep_settings import printed_lambdas

    return len(observed) == len(requested) and all(
        ka == kb and (actual == planned or actual in printed_lambdas(planned, ".6g"))
        for (ka, actual), (kb, planned) in zip(observed, requested)
    )


def active_soft_core(fields: dict) -> dict:
    """Only active controls have physical meaning. GROMACS prints defaults for the other family."""
    function = _normalize(fields.get("sc-function", "beutler"))
    result = {"sc-function": function}
    if function == "beutler":
        keys = ("sc-alpha", "sc-sigma", "sc-power")
        if "sc-coul" in fields:
            result["sc-coul"] = _normalize(fields["sc-coul"])
        if "sc-r-power" in fields and _numbers(fields["sc-r-power"]) != (6.0,):
            raise ValueError("Unsupported soft-core radial power")
    elif function == "gapsys":
        keys = ("sc-gapsys-scale-linpoint-lj", "sc-gapsys-scale-linpoint-q", "sc-gapsys-sigma-lj")
    else:
        raise ValueError("Unknown soft-core function")
    for key in keys:
        number, = _numbers(fields[key])
        if number <= 0 or (key == "sc-power" and number not in (1, 2)):
            raise ValueError(f"Invalid {key}")
        result[key] = number
    return result


def _requested_stage(stage: str, fields: dict, index: int, schedule: tuple, soft: dict):
    if (int(fields["init-lambda-state"]) != index or _normalize(fields["free-energy"]) != "true"
            or mdp_vectors(fields) != schedule or active_soft_core(fields) != soft):
        raise ValueError(f"Inconsistent {stage} lambda or soft-core settings")
    if (float(fields.get("delta-lambda", "0")) != 0 or float(fields.get("init-lambda", "-1")) != -1
            or int(fields.get("nstdhdl", 0)) != 0):
        raise ValueError(f"Unexpected {stage} state controls")


def check_relaxation(
    window: Path, index: int, raw: dict, schedule: tuple, metadata: list[dict],
) -> None:
    """Verify all native relaxation stages against production before accepting an edge."""
    soft = active_soft_core(raw)
    count = len(schedule[0][1])
    for info in metadata:
        if not isinstance(info, dict):
            raise ValueError("Invalid FEP metadata")
        if ("soft_core_mdp" in info and active_soft_core(info["soft_core_mdp"]) != soft
                or any(info.get(key, soft["sc-function"]) != soft["sc-function"]
                       for key in ("soft_core_function", "softcore"))
                or any(info.get(key, count) != count for key in ("n_windows", "lambda_windows"))):
            raise ValueError("Mismatched FEP settings in metadata")
        if "coul_lambdas" in info:
            declared = mdp_vectors({k.replace("_", "-"): v for k, v in info.items()})
            if declared != schedule:
                raise ValueError("Mismatched FEP schedule in metadata")
        if info.get("strategy", info.get("lambda_strategy")) == "coupled" and len({v for _, v in schedule}) != 1:
            raise ValueError("Inconsistent coupled lambda schedule")
    effective = window / "prod.effective.mdp"
    if effective.is_file() and mdp_vectors(mdp_fields(effective)) != schedule:
        raise ValueError("Effective production lambda schedule differs from the requested schedule")
    mdps = window.parent / "mdps"
    stages = ("em_short", "npt_short")
    if not metadata and not any(
        (mdps / f"{stage}_{index:02d}.mdp").exists() or (window / f"{stage}.log").exists() for stage in stages
    ):
        return
    for stage in stages:
        plan = mdp_fields(mdps / f"{stage}_{index:02d}.mdp")
        _requested_stage(stage, plan, index, schedule, soft)
        resolved = window / f"{stage}.effective.mdp"
        if resolved.is_file():
            _requested_stage(stage, mdp_fields(resolved), index, schedule, soft)
        text = (window / f"{stage}.log").read_text(encoding="utf-8", errors="replace")
        actual = {_key(k): v for k, v in re.findall(r"(?m)^[ \t]*([\w-]+)[ \t]*=[ \t]*(\S+)", text)}
        if ("Finished mdrun" not in text or int(actual["init-lambda-state"]) != index
                or int(actual["n-lambdas"]) != count or not log_matches_plan(log_vectors(text, count), schedule)
                or _normalize(actual["free-energy"]) != "true" or float(actual["delta-lambda"]) != 0
                or float(actual["init-lambda"]) != -1):
            raise ValueError(f"Inconsistent {stage} execution")
        executed = active_soft_core(actual)
        for key, value in soft.items():
            if (executed[key] != value if isinstance(value, str) else not _same((executed[key],), (value,))):
                raise ValueError(f"Mismatched {stage} {key}")
        if stage == "npt_short":
            if (_normalize(plan["pcoupl"]) != "false" or _normalize(actual["pcoupl"]) != "false"
                    or _normalize(actual["integrator"]) != "md" or not _same(_numbers(actual["dt"]), _numbers(plan["dt"]))
                    or int(actual["nsteps"]) != int(plan["nsteps"])
                    or int(plan.get("ld-seed", -1)) not in (-1, int(actual["ld-seed"]))):
                raise ValueError("Inconsistent fixed-volume relaxation")
            check_integration(text, int(plan["nsteps"]), float(plan["dt"]), allow_restraints=True)
        else:
            if not re.search(r"converged to (?:Fmax|machine precision)", text):
                raise ValueError("Per-window minimization did not converge")

