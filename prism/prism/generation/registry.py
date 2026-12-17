"""Registry for the supported generation model identifiers."""

import shutil
from typing import Any, Dict, Iterable, List, Mapping, Type

from .adapters import (
    DiffSBDDAdapter,
    FLOWRAdapter,
    MolCRAFTAdapter,
    Pocket2MolAdapter,
    PocketXMolAdapter,
    TargetDiffAdapter,
)
from .adapters.base import ModelAdapter
from .errors import ConfigurationError


def _register(*adapters: Type[ModelAdapter]) -> Dict[str, Type[ModelAdapter]]:
    registered = {}
    for adapter in adapters:
        key = adapter.model_id
        if not key or key in registered:
            raise ConfigurationError(f"Empty or duplicate generation model id: {key!r}")
        registered[key] = adapter
    return registered


ADAPTER_TYPES = _register(
    Pocket2MolAdapter, TargetDiffAdapter, MolCRAFTAdapter, FLOWRAdapter, PocketXMolAdapter, DiffSBDDAdapter
)


def model_ids() -> List[str]:
    return list(ADAPTER_TYPES)


def model_capabilities() -> Dict[str, Dict[str, Any]]:
    """Return stable, configuration-independent CLI capability metadata."""
    return {
        model: {
            "generation_mode": adapter_type.generation_mode,
            "supports_cpu": adapter_type.supports_cpu,
            "requires_reference_ligand": adapter_type.requires_reference_ligand,
            "accepted_reference_ligand_suffixes": sorted(
                adapter_type.accepted_reference_ligand_suffixes
            ),
            "accepted_pocket_kinds": sorted(adapter_type.accepted_pocket_kinds),
        }
        for model, adapter_type in ADAPTER_TYPES.items()
    }


def expand_models(values: Iterable[str]) -> List[str]:
    requested = list(values)
    if "all" in requested:
        if len(requested) != 1:
            raise ConfigurationError("'all' cannot be combined with individual model names")
        return model_ids()
    unknown = sorted(set(requested) - set(ADAPTER_TYPES))
    if unknown:
        raise ConfigurationError(
            "Unknown generation model(s): " + ", ".join(unknown) + ". Available: " + ", ".join(model_ids())
        )
    return list(dict.fromkeys(requested))


def build_adapters(config: Mapping[str, Any], models: Iterable[str]) -> Dict[str, ModelAdapter]:
    model_configs = config.get("models", {})
    if not isinstance(model_configs, dict):
        raise ConfigurationError("Generation config 'models' must be a YAML mapping")
    result = {}
    for model in models:
        if model not in ADAPTER_TYPES:
            raise ConfigurationError(f"Unknown generation model: {model}")
        model_config = model_configs.get(model, {})
        if not isinstance(model_config, dict):
            raise ConfigurationError(f"Configuration for model '{model}' must be a YAML mapping")
        result[model] = ADAPTER_TYPES[model](model_config)
    return result


def model_inventory(config: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Describe registry, configuration and local files without starting model environments."""
    from . import weights

    inventory = model_capabilities()
    adapters = build_adapters(config, model_ids())
    managed = {spec.model: spec for spec in weights.model_specs()}
    if set(managed) != set(adapters):
        mismatch = sorted(set(managed).symmetric_difference(adapters))
        raise ConfigurationError("Model registry and weights manifest disagree: " + ", ".join(mismatch))
    for model, adapter in adapters.items():
        cfg = adapter.config
        backend = cfg.get("backend")
        launcher = {"docker": "docker", "conda": "conda"}.get(backend)
        slurm = cfg.get("slurm")
        if backend == "slurm" and isinstance(slurm, dict):
            launcher = slurm.get("executable", "srun")
        inventory[model].update(
            enabled=cfg.get("enabled") is True,
            backend=backend,
            supports_cpu=adapter.supports_cpu and backend != "slurm",
            launcher_present=bool(isinstance(launcher, str) and shutil.which(launcher)),
            configured_artifacts_missing=[name for name, _ in weights.configured_gaps(model, cfg)],
            managed_artifacts={
                name: weights.artifact_status(spec) for name, spec in managed[model].artifacts.items()
            },
        )
    return inventory
