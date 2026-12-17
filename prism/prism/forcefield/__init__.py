"""Resolve PRISM ligand generators lazily, independently of utility exports."""

from importlib import import_module
from shutil import which

from .registry import get_forcefield_spec, iter_forcefield_specs


_EXPORTS = {
    "ForceFieldGeneratorBase": ".base",
    **{spec.generator_class_name: "." + spec.generator_module for spec in iter_forcefield_specs()},
    "SwissParamForceFieldGenerator": ".swissparam",
    "HybridForceFieldGenerator": ".swissparam",
    "HybridMMFFMATCHForceFieldGenerator": ".swissparam",
    "AmberToCharmmConverter": ".converters",
    "GaussianRESPWorkflow": "..gaussian",
    "RESPChargeReplacer": "..gaussian",
    "replace_itp_charges": "..gaussian",
}


def __getattr__(name):
    """Preserve named and wildcard imports without probing engines at package import."""
    if name == "__all__":
        unavailable = get_import_errors()
        return [key for key in _EXPORTS if key not in unavailable]
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_EXPORTS[name], __name__), name)


def get_generator_class(name):
    """Resolve the exact class used for a builder request, including aliases."""
    spec = get_forcefield_spec(name)
    try:
        return __getattr__(spec.generator_class_name)
    except (ImportError, OSError, AttributeError) as exc:
        raise ImportError(f"Cannot load {spec.display_name} generator: {exc}") from exc


def get_import_errors():
    """Return optional export failures without depending on prior lookup order."""
    errors = {}
    for name in _EXPORTS:
        try:
            __getattr__(name)
        except (ImportError, OSError, AttributeError) as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    return errors


def _unavailable_reason(spec):
    try:
        get_generator_class(spec.key)
    except ImportError as exc:
        return str(exc)
    missing = [tool for tool in spec.required_executables if not which(tool)]
    if missing:
        return "Missing executables: " + ", ".join(missing)
    return None


def list_available_generators():
    """List distinct generator classes with local dependencies for new builds.

    This checks local imports and command availability. External services and
    ligand-specific input files are checked only when a build is requested.
    """
    return [spec.generator_class_name for spec in iter_forcefield_specs() if not _unavailable_reason(spec)]


def get_generator_info():
    """Describe locally available generators and report missing prerequisites."""
    descriptions = {
        "gaff": "GAFF force field using AmberTools",
        "gaff2": "GAFF2 force field using AmberTools",
        "openff": "OpenFF force field",
        "cgenff": "CGenFF converter for downloaded parameters",
        "charmm-gui": "CHARMM-GUI output converter",
        "rtf": "RTF and PRM force field converter",
        "opls": "OPLS-AA force field using LigParGen",
        "mmff": "MMFF-based force field using SwissParam",
        "match": "MATCH force field using SwissParam",
        "hybrid": "Both MMFF-based and MATCH using SwissParam",
    }
    info = {}
    unavailable = {}
    for spec in iter_forcefield_specs():
        reason = _unavailable_reason(spec)
        if reason:
            unavailable[spec.generator_class_name] = reason
            continue
        info[spec.display_name] = {
            "key": spec.key,
            "class": spec.generator_class_name,
            "aliases": list(spec.aliases),
            "description": descriptions[spec.key],
            "output_dir": spec.generator_output_subdir,
            "builder_output_dir": spec.primary_output_subdir,
            "dependencies": list(spec.dependencies),
            "requires_external": spec.requires_external,
            "requires_parameter_files": spec.requires_parameter_files,
            "external_server": spec.external_server,
        }
    if unavailable:
        info["_unavailable"] = unavailable
    return info
