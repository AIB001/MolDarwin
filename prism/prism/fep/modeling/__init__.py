#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PRISM-FEP modeling module.

For backward compatibility, all classes are re-exported from the core module.
"""

from importlib import import_module

# Keep graph planning independent of trajectory analysis and system builders.
_EXPORTS = {
    "FEPScaffoldBuilder": ".core",
    "FEPScaffoldLayout": ".core",
    "generate_3d_bridge_molecule": ".graph_planner",
    "plan_optimal_perturbation_graph": ".graph_planner",
    "reconcile_bridge_split_edges": ".graph_planner",
    "build_hrex_mpirun_command": ".hrex",
    "detect_gmx_mpi_capabilities": ".hrex",
    "parse_hrex_exchange_log": ".hrex",
    "parse_hrex_exchange_log_text": ".hrex",
    "HybridBuildResult": ".hybrid_service",
    "HybridBuildService": ".hybrid_service",
    "LigandOnlySystemBuilder": ".ligand_system_service",
    "LigandOnlySystemResult": ".ligand_system_service",
    "BoreschRestraintSpec": ".selectivity_abfe",
    "analyze_dual_target_selectivity_network": ".selectivity_abfe",
    "compute_abfe_binding_free_energy": ".selectivity_abfe",
    "compute_boresch_analytical_correction": ".selectivity_abfe",
    "compute_boresch_numerical_correction": ".selectivity_abfe",
    "compute_selectivity_edge_dddg": ".selectivity_abfe",
    "generate_abfe_lambda_schedule": ".selectivity_abfe",
    "render_boresch_intermolecular_itp": ".selectivity_abfe",
    "select_boresch_anchors": ".selectivity_abfe",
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
