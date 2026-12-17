"""Explicit JSON bindings for native analysis functions and local inventories."""

from __future__ import annotations

import inspect
import json
from dataclasses import asdict, is_dataclass
from importlib import import_module
from pathlib import Path
from typing import Any


def inline_safe(args: tuple[str, ...]) -> bool:
    """Only precomputed graph inputs are independent of files and worker state."""
    if len(args) not in (3, 4) or args[:2] != ("fep-graph", "--params") or args[3:] not in ((), ("--json",)):
        return False
    try:
        data = json.loads(args[2])
    except (ValueError, RecursionError):
        return False
    return (
        isinstance(data, dict)
        and isinstance(data.get("pairwise_scores"), list)
        and bool(data["pairwise_scores"])
        and isinstance(data.get("ligands"), list)
        and len(data["ligands"]) <= 32
        and all(isinstance(x, str) for x in data["ligands"])
    )


def _json_value(value):
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _json_value(asdict(value))
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if type(value).__module__.startswith("numpy"):
        return _json_value(value.tolist())
    return value


def _weights(*, models=None, verify=False, generation_config=None):
    from .generation import weights
    from .generation.registry import expand_models, model_ids, model_inventory
    from .generation.runner import load_generation_config

    if models is not None and (not isinstance(models, list) or not models):
        raise ValueError("Provide a nonempty model list")
    if type(verify) is not bool:
        raise ValueError("verify must be a boolean")
    selected = expand_models(models) if models else model_ids()
    inventory = model_inventory(load_generation_config(Path(generation_config) if generation_config else None))
    return {
        "models": {model: inventory[model] for model in selected},
        "managed_files": [
            {"model": spec.model, "artifact": spec.name, "path": str(spec.path), "status": status}
            for spec, status in weights.artifact_report(selected, verify=verify)
        ],
        "verify": verify,
    }


def _forcefields():
    from .forcefield import get_generator_info
    from .forcefield.registry import iter_forcefield_specs
    from .utils.environment import GromacsEnvironment

    try:
        proteins = GromacsEnvironment().list_force_fields()
        error = None
    except Exception as exc:
        proteins, error = [], str(exc)
    return {
        "protein_forcefields": proteins,
        "protein_probe_error": error,
        "ligand_specs": {spec.key: asdict(spec) for spec in iter_forcefield_specs()},
        "generators": get_generator_info(),
    }


def _pmf(*, pmf_dir, action, **options):
    from .pmf import PMFAnalyzer

    if action not in {
        "analyze_smd",
        "validate_umbrella_windows",
        "check_histogram_overlap",
        "analyze_pmf_profile",
        "analyze_convergence",
        "generate_report",
    }:
        raise ValueError("Unsupported PMF analysis action")
    analyzer = PMFAnalyzer(pmf_dir, verbose=False)
    value = getattr(analyzer, action)(**options)
    return value if isinstance(value, dict) else {"report_path": value}


def _namd(*, fepout_file, cache_dir):
    from .analysis import AnalysisConfig
    from .analysis.calc import NAMDFEPAnalyzer

    return NAMDFEPAnalyzer(AnalysisConfig(cache_dir=cache_dir)).parse_fepout_summary(fepout_file)


def _trajectory(*, topology_file, trajectory_file, output_dir, **options):
    from .analysis import analyze_and_visualize

    result = analyze_and_visualize(topology_file, trajectory_file, output_dir=output_dir, **options)
    if isinstance(result, tuple):
        hbonds, contacts, distances = result
        return {"hbond_frequencies": hbonds, "contact_proportions": contacts, "distance_stats": distances}
    return result


ADAPTERS = {
    "forcefields": _forcefields,
    "weights": _weights,
    "namd_analysis": _namd,
    "pmf_analysis": _pmf,
    "trajectory_analysis": _trajectory,
}


def invoke(task: str, params: dict[str, Any], spec: dict) -> dict[str, Any]:
    """Dispatch only catalog entries and named methods. Clients cannot supply import paths."""
    args = dict(params)
    if task in ADAPTERS:
        fn = ADAPTERS[task]
    elif task == "physics_audit":
        action = args.pop("action", None)
        if action not in spec["features"]:
            raise ValueError("Choose an advertised physics audit action")
        fn = getattr(import_module(".physics_readout", __package__), action)
    else:
        module, name = spec["entry"].rsplit(".", 1)
        api = import_module("." + module.removeprefix("prism."), __package__)
        fn = getattr(api, name)
        if task == "abfe" and isinstance(args.get("boresch_spec"), dict):
            args["boresch_spec"] = api.BoreschRestraintSpec(**args["boresch_spec"])
    bound = inspect.signature(fn).bind(**args)
    result = fn(*bound.args, **bound.kwargs)
    if not isinstance(result, dict):
        raise TypeError(f"Unexpected native return type for {task}")
    return _json_value(result)
