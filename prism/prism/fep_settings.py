"""Shared FEP window and soft-core settings for native and hardware-adjusted builds."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import re
import struct


def positive(value, name: str) -> float:
    """Parse numerical YAML values without accepting booleans or nonfinite numbers."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Expected a positive finite {name}") from exc
    if isinstance(value, bool) or not math.isfinite(number) or number <= 0:
        raise ValueError(f"Expected a positive finite {name}")
    return number


def integer(value, name: str, minimum: int = 1) -> int:
    number = positive(value, name)
    if not number.is_integer() or number < minimum:
        raise ValueError(f"Expected integral {name} >= {minimum}")
    return int(number)


def steps(time_ps: float, dt: float, name: str, *, allow_zero: bool = False) -> int:
    if allow_zero and not isinstance(time_ps, bool) and time_ps == 0:
        return 0
    n = positive(time_ps, name) / positive(dt, "time step")
    if not math.isfinite(n) or n < 0.5 or not math.isclose(n, round(n), abs_tol=1e-7, rel_tol=0):
        raise ValueError(f"{name} must be a whole number of time steps")
    return round(n)


def section(config: Mapping, key: str) -> dict:
    """Accept both a standalone fep.yaml and PRISM's merged configuration."""
    outer = config.get("fep", {})
    if not isinstance(outer, Mapping):
        raise ValueError("Expected a mapping for fep")
    result = {}
    for data in (outer.get(key, {}), config.get(key, {})):
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected a mapping for {key}")
        for name, value in data.items():
            if name in result and result[name] != value:
                raise ValueError(f"Conflicting values for {key}.{name}")
            result[name] = value
    return result


@dataclass(frozen=True)
class SoftCore:
    """GROMACS controls. The Gapsys charge scale is in nm/e², both sigmas in nm."""

    function: str
    fields: tuple[tuple[str, str], ...]

    @classmethod
    def from_config(cls, config, *, function=None, alpha=None, sigma=None, gapsys_scale_q=None):
        spec = section(config, "soft_core")
        legacy = config.get("fep", {})
        for key in ("alpha", "sigma", "function", "gapsys_scale_q", "gapsys_scale_lj", "gapsys_sigma_lj"):
            old = "soft_core_" + key
            if old in legacy:
                if key in spec and spec[key] != legacy[old]:
                    raise ValueError(f"Conflicting values for {old}")
                spec[key] = legacy[old]
        for name, value in (("function", function), ("alpha", alpha), ("sigma", sigma),
                            ("gapsys_scale_q", gapsys_scale_q)):
            if value is not None:
                spec[name] = value
        fn = str(spec.pop("function", "beutler")).lower()
        if fn == "beutler":
            values = {"sc-alpha": positive(spec.pop("alpha", 0.5), "alpha"),
                      "sc-sigma": positive(spec.pop("sigma", 0.3), "sigma"),
                      "sc-power": 1, "sc-coul": "yes"}
        elif fn == "gapsys":
            values = {
                "sc-gapsys-scale-linpoint-lj": positive(spec.pop("gapsys_scale_lj", 0.85), "gapsys_scale_lj"),
                "sc-gapsys-scale-linpoint-q": positive(spec.pop("gapsys_scale_q", 0.3), "gapsys_scale_q"),
                "sc-gapsys-sigma-lj": positive(spec.pop("gapsys_sigma_lj", 0.3), "gapsys_sigma_lj"),
            }
        else:
            raise ValueError(f"Unsupported soft-core function {fn!r}")
        if spec:
            raise ValueError(f"Unexpected soft_core keys for {fn}: {sorted(spec)}")
        fields = tuple((k, v if isinstance(v, str) else format(v, ".12g")) for k, v in values.items())
        return cls(fn, (("sc-function", fn), *fields))

    def metadata(self) -> dict:
        fields = dict(self.fields)
        return {
            "soft_core_function": self.function, "soft_core_mdp": fields,
            "soft_core_alpha": float(fields["sc-alpha"]) if self.function == "beutler" else None,
            "soft_core_sigma": float(fields["sc-sigma"]) if self.function == "beutler" else None,
        }

    def render(self) -> str:
        return "\n".join(f"{k} = {v}" for k, v in self.fields)

    def replace(self, text: str) -> str:
        """Do not leave any parameters from a previous soft-core function active."""
        pattern = re.compile(
            r"(?im)^[ \t]*sc[-_](?:alpha|sigma|power|r[-_]power|coul|function|gapsys[-_][\w-]+)"
            r"[ \t]*=.*(?:\n|$)"
        )
        match = pattern.search(text)
        if not match:
            return text.rstrip() + "\n" + self.render() + "\n"
        return text[:match.start()] + self.render() + "\n" + pattern.sub("", text[match.end():])


def soft_core_for_patch(root: Path, function=None, gapsys_scale_q=None) -> SoftCore:
    """Carry configured production controls into every window, including relaxation."""
    from prism.fep_execution import mdp_fields

    plans = set()
    for path in root.glob("*/repeat*/mdps/prod_*.mdp"):
        fields = mdp_fields(path)
        current = fields.get("sc-function", "beutler").lower()
        target = function if function is not None else current
        config = {"function": target}
        if current == target:
            names = ({"alpha": "sc-alpha", "sigma": "sc-sigma"} if current == "beutler" else {
                "gapsys_scale_lj": "sc-gapsys-scale-linpoint-lj", "gapsys_scale_q": "sc-gapsys-scale-linpoint-q",
                "gapsys_sigma_lj": "sc-gapsys-sigma-lj",
            })
            config.update({k: fields[v] for k, v in names.items() if v in fields})
        plans.add(SoftCore.from_config({"soft_core": config}, gapsys_scale_q=gapsys_scale_q))
    if len(plans) > 1:
        raise ValueError("Inconsistent soft-core parameters in production windows")
    if plans:
        return plans.pop()
    return SoftCore.from_config({}, function=function, gapsys_scale_q=gapsys_scale_q)


def window_options(config, *, strategy=None, distribution=None, windows=None, default_windows=32,
                   coul_windows=None, vdw_windows=None, quadratic_exponent=None, custom_coul=None, custom_vdw=None):
    """Resolve explicit arguments first, then lambda.*, then legacy settings."""
    params = section(config, "lambda")
    legacy = config.get("fep", {})

    def option(name, given, default=None):
        old = "lambda_windows" if name == "windows" else name
        return given if given is not None else params.get(name, legacy.get(old, default))

    path = option("strategy", strategy, "coupled")
    if path not in {"coupled", "decoupled", "custom"}:
        raise ValueError(f"Unknown lambda strategy {path!r}")
    dist = option("distribution", distribution, "nonlinear")
    if dist not in {"linear", "nonlinear", "quadratic", "scurve", "cosine", "blended_scurve", "blended"}:
        raise ValueError(f"Unknown lambda distribution {dist!r}")
    exp = positive(option("quadratic_exponent", quadratic_exponent, 2.0), "quadratic exponent")
    if exp < 1:
        raise ValueError("quadratic_exponent must be >= 1.0")
    n = option("windows", windows)
    c = option("custom_coul_lambdas", custom_coul)
    v = option("custom_vdw_lambdas", custom_vdw)
    if path == "custom":
        if not isinstance(c, (list, tuple)) or not isinstance(v, (list, tuple)) or len(c) != len(v):
            raise ValueError("Expected equal-length custom Coulomb and VDW arrays")
        n = len(c) if n is None else n
        if n != len(c):
            raise ValueError("Custom lambda count differs from windows")
    elif c is not None or v is not None:
        raise ValueError("Custom lambda arrays require the custom strategy")
    nc = integer(option("coul_windows", coul_windows, 12), "coul_windows")
    nv = integer(option("vdw_windows", vdw_windows, 20), "vdw_windows")
    if n is None and path == "decoupled" and (nc, nv) != (12, 20):
        n = nc + nv
    n = integer(default_windows if n is None else n, "lambda windows", 3 if path == "decoupled" else 2)
    if path == "decoupled" and nc + nv != n:
        nc = max(2, min(n - 1, n * nc // (nc + nv)))
        nv = n - nc
    if path == "decoupled" and nc < 2:
        raise ValueError("At least two Coulomb windows are required for a staged path")
    return dict(strategy=path, distribution=dist, quadratic_exponent=exp, total_windows=n,
                coul_windows=nc, vdw_windows=nv, custom_coul=c, custom_vdw=v)


def cosine_grid(n: int, name: str) -> list[float]:
    """The historical hardware scurve is a pure cosine. The blend has its own explicit name."""
    if name not in {"scurve", "cosine", "blended_scurve", "blended", "linear"}:
        raise ValueError(f"Unsupported schedule mode {name!r}")
    blend = 1.0 if name == "linear" else 0.35 if name in {"blended_scurve", "blended"} else 0.0
    raw = []
    n = integer(n, "lambda windows", 2)
    for i in range(n):
        x = i / (n - 1)
        raw.append(blend * x + (1 - blend) * (0.5 * (1 - math.cos(math.pi * i / (n - 1)))))
    raw[0], raw[-1] = 0.0, 1.0
    return raw


def printed_lambdas(values, fmt: str):
    """Return GROMACS labels for both double and single precision builds."""
    values = tuple(values)
    single = struct.unpack(f"!{len(values)}f", struct.pack(f"!{len(values)}f", *values))
    return {tuple(float(format(x, fmt)) for x in seq) for seq in (values, single)}


def validate_lambdas(*vectors, check_labels=True):
    """Check the serialized path, including precision available to mixed-precision GROMACS."""
    series = [tuple(float(x) for x in seq) for seq in vectors]
    if not series or len(series[0]) < 2 or len(set(map(len, series))) != 1:
        raise ValueError("Lambda arrays must have equal length with at least two windows")
    for v in series:
        if v[0] != 0 or v[-1] != 1 or not all(a <= b for a, b in zip(v, v[1:])):
            raise ValueError("Each lambda component must increase from zero to one")
    states = {struct.pack(f"!{len(row)}f", *row) for row in zip(*series)}
    if len(states) != len(series[0]):
        raise ValueError("Duplicate lambda state at GROMACS precision")
    if check_labels:
        # DHDL target legends use four decimals, independently of MDP precision.
        labels = set()
        for row in zip(*series):
            here = printed_lambdas(row, ".4f")
            if here & labels:
                raise ValueError("Duplicate lambda state in GROMACS XVG legends")
            labels.update(here)


def check_charge_path(itp: Path | None, coul, vdw):
    """Disallow a fully charged appearing atom without a Lennard-Jones environment."""
    from prism.gromacs_topology import records

    if itp is None or not itp.is_file():
        return
    exposed_b = any(q == 1 and v == 0 for q, v in zip(coul, vdw))
    exposed_a = any(q == 0 and v == 1 for q, v in zip(coul, vdw))
    if not exposed_a and not exposed_b:
        return
    for _, name, row in records(itp):
        if name != "atoms" or len(row) != 11:
            continue
        if ((exposed_b and row[1].upper().startswith("DUM") and float(row[9]) != 0)
                or (exposed_a and row[8].upper().startswith("DUM") and float(row[6]) != 0)):
            raise ValueError("Unshielded charged dummy endpoint. Use coupled lambdas for this hybrid.")


def configure_builder(config, *, windows=None, strategy=None, distribution=None, softcore=None, gapsys_scale_q=None,
                      distance_cutoff=None, charge_cutoff=None, charge_strategy=None, charge_reception=None,
                      recharge_hydrogen=None):
    """Use explicit build arguments in preference to settings from the YAML files."""
    from prism.fep.common.config import DEFAULT_MAPPING_PARAMS

    plan = window_options(config, windows=windows, strategy=strategy, distribution=distribution, default_windows=11)
    mapping = {**DEFAULT_MAPPING_PARAMS, **section(config, "mapping")}
    for k, v in (("dist_cutoff", distance_cutoff), ("charge_cutoff", charge_cutoff), ("charge_common", charge_strategy),
                 ("charge_reception", charge_reception), ("recharge_hydrogen", recharge_hydrogen)):
        if v is not None:
            mapping[k] = v
    spec = section(config, "soft_core")
    if softcore is not None:
        spec["function"] = softcore
    if gapsys_scale_q is not None:
        spec["gapsys_scale_q"] = gapsys_scale_q
    fep = config.setdefault("fep", {})
    for name in ("function", "gapsys_scale_q"):
        if name in spec and "soft_core_" + name in fep:
            fep["soft_core_" + name] = spec[name]
    for name, value in (("mapping", mapping), ("soft_core", spec)):
        config[name] = fep[name] = value
    SoftCore.from_config(config)
    return plan, mapping



def merge_builder_settings(config: dict, user: Mapping, standalone: Mapping, overrides=None) -> None:
    """Resolve FEP-specific values without inheriting the single-trajectory MD duration."""
    from prism.fep.common.config import DEFAULT_SIMULATION_PARAMS

    if not all(isinstance(x, Mapping) for x in (user, standalone, config.get("fep", {}))):
        raise ValueError("Expected YAML mappings for PRISM and FEP settings")
    nested = standalone.get("fep", {})
    if not isinstance(nested, Mapping) or set(nested).intersection(standalone):
        raise ValueError("Ambiguous or invalid nested FEP config")
    inputs = (config.get("fep", {}), {**{k: v for k, v in standalone.items() if k != "fep"}, **nested},
              overrides if overrides is not None else {})
    sections = {"simulation", "electrostatics", "vdw", "output", "execution", "mapping",
                "soft_core", "lambda", "constraints", "nvt", "npt", "md", "protein_preparation"}
    sim = config.setdefault("simulation", {})
    if not isinstance(sim, dict) or not isinstance(user.get("simulation", {}), Mapping):
        raise ValueError("Expected a mapping for simulation")
    if "production_time_ns" not in user.get("simulation", {}):
        sim["production_time_ns"] = DEFAULT_SIMULATION_PARAMS["production_time_ns"]
    fep = {}
    for source in inputs:
        if not isinstance(source, Mapping):
            raise ValueError("Expected a mapping of FEP overrides")
        for key, value in source.items():
            if key in sections:
                if not isinstance(value, Mapping) or not isinstance(config.get(key, {}), Mapping):
                    raise ValueError(f"Expected a mapping for {key}")
                if key == "protein_preparation":
                    from .preparation_options import normalize

                    value = normalize(value)
                fep[key] = config[key] = {**config.get(key, {}), **value}
            elif key == "replicas":
                fep[key] = config[key] = value
            elif key in ("production_time_ns", "per_window_npt_time_ps"):
                if key in source.get("simulation", {}) and source["simulation"][key] != value:
                    raise ValueError(f"Conflicting FEP {key}")
                config["simulation"][key] = value
            else:
                fep[key] = value
    config["fep"] = fep



def require_unstarted(root: Path) -> None:
    """Protect compiled inputs, completed runs and resumable checkpoints from in-place edits."""
    for pattern in ("**/window_*/*.tpr", "**/window_*/*.cpt", "**/window_*/prod.log", "**/window_*/prod.xvg",
                    "**/window_*/dhdl.xvg"):
        if next(root.glob(pattern), None) is not None:
            raise ValueError("Production exists or a window was compiled. Resume the frozen plan or prepare a new FEP directory.")


def coupled_string(values) -> str:
    """Keep a full-precision requested path when it differs from the four-decimal labels."""
    values = tuple(float(v) for v in values)
    validate_lambdas(values)
    fmt = ".4f" if all(float(format(v, ".4f")) == v for v in values) else ".12g"
    text = " ".join(format(v, fmt) for v in values)
    validate_lambdas(text.split())
    return text


def set_mdp_key(text: str, key: str, value: str) -> str:
    canonical = key.replace("_", "-").replace("-", "[-_]")
    if canonical == "vdwtype":
        canonical = r"vdw[-_]?type"
    elif key == "nstxout-compressed":
        canonical = rf"(?:{canonical}|nstxtcout)"
    pat = re.compile(rf"(?im)^([ \t]*{canonical}[ \t]*=[ \t]*).*$")
    updated, count = pat.subn(lambda match: match[1] + value, text)
    if count > 1:
        raise ValueError(f"Duplicate MDP key {key}")
    return updated if count else text.rstrip() + f"\n{key} = {value}\n"


def resize_windows(root: Path, n: int) -> tuple[dict, set]:
    """Plan edits for uncompiled parameter files only. Never resize simulation outputs."""
    from prism.fep_execution import mdp_fields

    edits, obsolete = {}, set()
    for directory in sorted({p.parent for p in root.rglob("prod_00.mdp")}):
        for prefix in ("em_short", "npt_short", "prod"):
            first = directory / f"{prefix}_00.mdp"
            if not first.exists():
                continue
            base = first.read_text(encoding="utf-8")
            keys = mdp_fields(first)
            for i in range(n):
                path = directory / f"{prefix}_{i:02d}.mdp"
                if not path.is_file():
                    if any(int(keys.get(k, -1)) >= 0 for k in ("gen-seed", "ld-seed")):
                        raise ValueError("Resize the schedule before assigning explicit random seeds")
                    edits[path] = set_mdp_key(base, "init-lambda-state", str(i))
            for old in directory.glob(f"{prefix}_*.mdp"):
                idx = old.stem[len(prefix) + 1:]
                if not idx.isdecimal() or old.name != f"{prefix}_{int(idx):02d}.mdp":
                    raise ValueError(f"Ambiguous window file {old}")
                if int(idx) >= n:
                    obsolete.add(old)
    return edits, obsolete


def update_schedule_metadata(root, lam_str, distribution, **extra):
    """Synchronize both scaffold and leg-level descriptions of a coupled path."""
    import json

    def update(path, **values):
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            data.update(values)
            path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    n = len(lam_str.split())
    update(root / "fep_scaffold.json", lambda_windows=n, lambda_strategy="coupled",
           lambda_distribution=distribution, **extra)
    for path in root.rglob("mdps/lambda_schedule.json"):
        update(path, n_windows=n, strategy="coupled", distribution=distribution,
               mass_lambdas=lam_str, coul_lambdas=lam_str, vdw_lambdas=lam_str,
               bonded_lambdas=lam_str, fep_lambdas=lam_str, **extra)



def maintain_cadence(original: str, patched: str, *, preserve_trajectory: bool = False) -> str:
    """Keep physical logging intervals and enforce a compatible GROMACS energy stride."""
    def field(text, key):
        pattern = key.replace("-", "[-_]")
        found = re.search(rf"(?im)^[ \t]*{pattern}[ \t]*=[ \t]*([^;\s]+)", text)
        return found[1] if found else None

    old = field(original, "dt")
    new = field(patched, "dt")
    if old and new and float(new) != float(old):
        for key in ("nstenergy", "nstlog", "nstxout-compressed"):
            if key == "nstxout-compressed" and not preserve_trajectory:
                continue
            value = field(original, key)
            if value and int(value) > 0:
                interval = steps(int(value) * float(old), float(new), key)
                patched = set_mdp_key(patched, key, str(interval))
    stride = field(patched, "nstcalcenergy")
    if stride and int(stride) <= 0:
        raise ValueError("FEP requires a positive energy evaluation stride")
    current = int(stride or 100)
    divisors = [int(field(patched, key) or 0) for key in ("nstdhdl", "nstenergy", "nstlog")]
    common = math.gcd(current, *divisors)
    if common != current:
        patched = set_mdp_key(patched, "nstcalcenergy", str(common))
    return patched

