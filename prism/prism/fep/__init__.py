#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PRISM-FEP Module

Free Energy Perturbation (FEP) module for relative binding free energy calculations
between structurally similar ligands using GROMACS.

This module implements:
- Distance-based atom mapping for hybrid topology construction
- Single-topology GROMACS format output (typeB/chargeB encoding)
- FEP simulation setup and analysis tools
"""

from importlib import import_module

__version__ = "0.1.0"

# Keep graph planning independent of trajectory analysis and system builders.
_EXPORTS = {
    "Atom": ".core",
    "AtomMapping": ".core",
    "DistanceAtomMapper": ".core",
    "HybridAtom": ".core",
    "HybridTopologyBuilder": ".core",
    "LigandTopologyInput": ".core",
    "build_mass_dict_from_atoms": ".core",
    "get_atomic_mass": ".core",
    "ITPBuilder": ".gromacs.itp_builder",
    "FEP_PROD_MDP": ".gromacs.mdp_templates",
    "write_fep_mdps": ".gromacs.mdp_templates",
    "FEPScaffoldBuilder": ".modeling",
    "XVGParser": ".analysis",
    "FEstimator": ".analysis",
    "read_ligand_from_prism": ".common.io",
    "read_mol2_atoms": ".common.io",
    "read_rtf_for_fep": ".common.io",
    "FEPConfig": ".common.config",
    "read_fep_config": ".common.config",
    "write_fep_config": ".common.config",
    "FEPSystemNamer": ".common.naming",
    "generate_fep_system_name": ".common.naming",
    "validate_fep_system_name": ".common.naming",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
