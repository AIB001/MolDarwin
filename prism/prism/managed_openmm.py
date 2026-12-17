"""Prepare and supervise an OpenMM run on a previously built PRISM system."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path


def prepare(gmx_dir: Path, params: dict, output: Path) -> dict:
    from .physics_readout import validate_gro_integrity
    from .sim import model, openmmsim

    if not isinstance(params, dict):
        raise ValueError("OpenMM parameters must be an object")
    options = dict(params)
    signature = inspect.signature(openmmsim.OpenMMSimulator.run)
    unknown = set(options) - (set(signature.parameters) - {"self", "kwargs"})
    if unknown:
        raise ValueError(f"Unsupported OpenMM options: {sorted(unknown)}")
    for name, value in options.items():
        default = signature.parameters[name].default
        if isinstance(default, bool) and type(value) is not bool:
            raise ValueError(f"{name} must be a boolean")
        if name in {"hydrogen_mass_amu", "restraint_fc"} and (
            type(value) not in (int, float) or not math.isfinite(value) or value <= 0
        ):
            raise ValueError(f"Invalid {name}")
    if "num_threads" in options and (type(options["num_threads"]) is not int or options["num_threads"] < 1):
        raise ValueError("num_threads must be a positive integer")
    if options.get("device_index", 0) != 0:
        raise ValueError("Use device_index 0 within the assigned GPU lease")
    for key, choices in {
        "platform": ("CPU", "CUDA", "auto"),
        "precision": ("single", "mixed", "double"),
        "ensemble": ("nvt", "npt", "npt-membrane"),
        "integrator": ("langevin-middle", "langevin", "nose-hoover"),
        "restraints": ("none", "heavy", "protein", "backbone"),
    }.items():
        if key in options and options[key] not in choices:
            raise ValueError(f"Invalid {key}, choose from {choices}")
    stages = options.setdefault("stages", ["em", "nvt", "npt", "prod"])
    if (
        not isinstance(stages, list)
        or not stages
        or any(stage not in ("em", "nvt", "npt", "prod", "anneal") for stage in stages)
        or len(set(stages)) != len(stages)
    ):
        raise ValueError("Specify distinct supported OpenMM stages")
    for key in ("plumed", "ml_potential", "gmx_data_dir"):
        if key in options and (not isinstance(options[key], str) or not options[key].strip()):
            raise ValueError(f"{key} must be a nonempty string")
    for key in ("plumed", "gmx_data_dir"):
        if key in options:
            path = Path(options[key]).expanduser().resolve()
            if not (path.is_file() if key == "plumed" else path.is_dir()):
                raise FileNotFoundError(path)
            options[key] = str(path)
    if not openmmsim.OPENMM_AVAILABLE:
        raise ImportError("OpenMM is unavailable")
    if "plumed" in options and not openmmsim.PLUMED_AVAILABLE:
        raise ImportError("PLUMED requested but openmm-plumed is unavailable")
    if "ml_potential" in options and not openmmsim.OPENMMML_AVAILABLE:
        raise ImportError("ML potential requested but openmm-ml is unavailable")
    root = gmx_dir.expanduser().resolve()
    system = model(str(root))
    gro = validate_gro_integrity(root / "solv_ions.gro")
    if not gro["valid"]:
        raise ValueError(f"Invalid prepared system: {gro['errors']}")
    for stage in stages:
        key = "md" if stage in ("prod", "anneal") else stage
        path = Path(system.system_files[key + "_mdp"])
        if not path.is_file():
            raise FileNotFoundError(path)
    return {"gmx_dir": str(root), "params": options, "output": str(output.expanduser().resolve())}


def execute(spec: dict) -> dict:
    """Called by the isolated worker after resource allocation."""
    from .sim import model

    root = Path(spec["gmx_dir"])
    params = spec["params"]
    previous = {
        path.resolve(): (path.stat().st_mtime_ns, path.stat().st_size)
        for path in root.glob("*_openmm.*") if path.is_file()
    }
    outputs = model(str(root)).run(engine="openmm", **params)
    if not isinstance(outputs, dict) or set(outputs) != set(params["stages"]):
        raise RuntimeError("OpenMM did not return all requested stages")
    for stage, files in outputs.items():
        if not files or any(not Path(path).is_file() or not Path(path).stat().st_size for path in files.values()):
            raise RuntimeError(f"OpenMM stage {stage} returned missing or empty files")
        for value in files.values():
            path = Path(value).resolve()
            if previous.get(path) == (path.stat().st_mtime_ns, path.stat().st_size):
                raise RuntimeError(f"OpenMM returned an unchanged file from a previous run: {path}")
    result = {"engine": "openmm", "outputs": outputs, "params": params}
    Path(spec["output"]).write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    return result
