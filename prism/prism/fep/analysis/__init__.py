#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PRISM-FEP Analysis Module

Analysis tools for FEP results including XVG parsing, free energy estimators,
and comprehensive HTML report generation.

Main Components:
--------------
- FEPAnalyzer: Main analyzer class for complete FEP workflow
- FEPMultiEstimatorAnalyzer: Multi-estimator analysis with comparison
- HTMLReportGenerator: Generate publication-ready HTML reports
- MultiEstimatorReportGenerator: Tabbed reports for multiple estimators

Usage:
------
    from prism.fep.analysis import FEPAnalyzer

    analyzer = FEPAnalyzer(
        bound_dir='fep_project/bound',
        unbound_dir='fep_project/unbound',
        temperature=310.0,
        estimator='MBAR'
    )

    results = analyzer.analyze()
    report_path = analyzer.generate_html_report('report.html')

Command Line:
-------------
    prism --fep-analyze \\
        --bound-dir fep_project/bound \\
        --unbound-dir fep_project/unbound \\
        --output report.html \\
        --estimator MBAR

Dependencies:
------------
- alchemlyb: Free energy analysis library
- pandas, numpy: Data manipulation
- plotly: Interactive plotting (for HTML reports)

Install:
    pip install alchemlyb pandas numpy plotly

Author: PRISM Team
"""

from importlib import import_module

# Native model clients should not pay for plotting, trajectory parsing or MBAR.
# Keep public exports and compatibility modules discoverable under their old names.
_MODULES = {
    "cli": ".cli",
    "convergence": ".core.convergence",
    "estimators": ".core.estimators",
    "hydration": ".hydration",
    "mlmm_reweighting": ".mlmm_reweighting",
    "plots": ".plots",
    "profiles": ".core.profiles",
    "xvg_parser": ".core.xvg_parser",
}
_EXPORTS = {
    ".core": ("FEResults", "MultiEstimatorResults"),
    ".api": (
        "FEPAnalyzer",
        "FEPMultiEstimatorAnalyzer",
        "HTMLReportGenerator",
        "MultiBackendReportGenerator",
        "MultiEstimatorReportGenerator",
        "FEstimator",
        "XVGParser",
        "find_xvg_file",
        "parse_leg_data",
    ),
    ".hydration": ("analyze_fep_edge_hydration", "analyze_pocket_water_hydration"),
    ".mlmm_reweighting": (
        "CallableMLIPBackend",
        "MLIPPotentialBackend",
        "SnapshotGeometry",
        "apply_mlmm_rbfe_correction",
        "compute_bar_endstate_correction",
        "compute_zwanzig_endstate_correction",
        "get_mlip_backend",
        "list_mlip_backends",
        "register_mlip_backend",
        "reweight_snapshots_with_backend",
    ),
}
_ATTRIBUTES = {name: module for module, names in _EXPORTS.items() for name in names}
__all__ = [*_MODULES, *_ATTRIBUTES]


def __getattr__(name: str):
    if name in _MODULES:
        value = import_module(_MODULES[name], __name__)
    elif name in _ATTRIBUTES:
        value = getattr(import_module(_ATTRIBUTES[name], __name__), name)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
