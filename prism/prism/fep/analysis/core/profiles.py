#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Lambda-profile helpers for FEP analysis.
"""

from typing import Any, Dict, Optional

from prism.energy_units import matrix_scale


def extract_lambda_data(fitted_model: Any, estimator_name: str) -> Optional[Dict[str, Any]]:
    """Extract lambda-dependent profile data from a fitted estimator."""
    if fitted_model is None:
        return None

    lambda_data: Dict[str, Any] = {
        "energy_unit": "kcal/mol",
        "lambdas": [],
        "dhdl": [],
        "cumulative_dg": [],
        "state_dg": [],
        "overlap_matrix": None,  # Only for MBAR
    }

    delta_f = getattr(fitted_model, "delta_f_", None)
    dhdl = getattr(fitted_model, "dhdl", None) if estimator_name == "TI" else None
    if delta_f is None and dhdl is None:
        return None
    # Coupled schedules can be highly nonuniform. For staged changes a single
    # scalar lambda is ambiguous, so retain state vectors and plot by index.
    states = delta_f.columns if delta_f is not None else dhdl.index
    coordinates = [list(map(float, state)) if isinstance(state, tuple) else [float(state)] for state in states]
    coupled = all(len(set(row)) == 1 for row in coordinates)
    lambda_data["lambda_coordinates"] = coordinates
    lambda_data["axis_label"] = "λ" if coupled else "λ state index"
    lambda_data["lambdas"] = [row[0] for row in coordinates] if coupled else list(range(len(coordinates)))
    if delta_f is not None:
        scale = matrix_scale(delta_f)
        cumulative = [float(v) * scale for v in delta_f.iloc[0].values]
        lambda_data["cumulative_dg"] = cumulative
        lambda_data["state_dg"] = [0.0] + [b - a for a, b in zip(cumulative, cumulative[1:])]
    if dhdl is not None:
        scale = matrix_scale(dhdl, reference=delta_f)
        if coupled:
            lambda_data["dhdl"] = [float(v) * scale for v in dhdl.sum(axis=1).values]
        else:
            lambda_data["dhdl_components"] = {
                str(column): [float(v) * scale for v in dhdl[column]] for column in dhdl.columns
            }
    overlap = getattr(fitted_model, "overlap_matrix", None)
    if overlap is not None:
        lambda_data["overlap_matrix"] = overlap.tolist()

    if not lambda_data["lambdas"]:
        return None

    return lambda_data


def build_lambda_profiles(fitted_bound: Any, fitted_unbound: Any, estimator_name: str) -> Dict[str, Any]:
    """Build bound/unbound lambda profiles for one or more repeats."""
    estimator = estimator_name.upper()

    if isinstance(fitted_bound, list):
        bound_profiles = [extract_lambda_data(fitted, estimator) for fitted in fitted_bound]
    else:
        bound_profiles = extract_lambda_data(fitted_bound, estimator)

    if isinstance(fitted_unbound, list):
        unbound_profiles = [extract_lambda_data(fitted, estimator) for fitted in fitted_unbound]
    else:
        unbound_profiles = extract_lambda_data(fitted_unbound, estimator)

    return {"bound": bound_profiles, "unbound": unbound_profiles}
