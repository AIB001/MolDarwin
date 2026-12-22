#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Lambda-profile helpers for FEP analysis.
"""

from typing import Any, Dict, Optional

from .units import energy_metadata, fitted_frames


def extract_lambda_data(fitted_model: Any, estimator_name: str) -> Optional[Dict[str, Any]]:
    """Extract profiles in kcal/mol without modifying the fitted frames."""
    if fitted_model is None:
        return None

    delta_f = getattr(fitted_model, "delta_f_", None)
    dhdl_df = getattr(fitted_model, "dhdl", None) if estimator_name.upper() == "TI" else None
    if delta_f is None and dhdl_df is None:
        return None
    units = energy_metadata(fitted_frames(fitted_model))

    lambda_data: Dict[str, Any] = {
        "lambdas": [],
        "dhdl": [],
        "cumulative_dg": [],
        "cumulative_dg_error": [],
        "state_dg": [],
        "overlap_matrix": None,  # Only for MBAR
    }

    if delta_f is not None:
        lambda_data["cumulative_dg"] = [units.to_kcal(v) for v in delta_f.iloc[0]]
        errors = getattr(fitted_model, "d_delta_f_", None)
        lambda_data["cumulative_dg_error"] = (
            [units.error_kcal(v) for v in errors.iloc[0]] if errors is not None else [None] * delta_f.shape[1]
        )

    if dhdl_df is not None:
        n_states = len(dhdl_df)
        lambda_data["lambdas"] = list(range(n_states))
        lambda_data["dhdl"] = [units.to_kcal(v) for v in dhdl_df.sum(axis=1, skipna=False)]
    else:
        n_states = delta_f.shape[0]
        if n_states > 1:
            lambda_data["lambdas"] = [float(i) / (n_states - 1) for i in range(n_states)]
        else:
            lambda_data["lambdas"] = [0.0]

        lambda_data["state_dg"] = lambda_data["cumulative_dg"].copy()

        # Extract overlap matrix for MBAR
        overlap_matrix = getattr(fitted_model, "overlap_matrix", None)
        if overlap_matrix is not None:
            lambda_data["overlap_matrix"] = overlap_matrix.tolist()

    if not lambda_data["lambdas"]:
        return None

    return lambda_data


def build_lambda_profiles(fitted_bound: Any, fitted_unbound: Any, estimator_name: str) -> Dict[str, Any]:
    """Build bound/unbound lambda profiles for one or more repeats."""
    estimator = estimator_name.upper()
    frames = [
        frame
        for leg in (fitted_bound, fitted_unbound)
        for model in (leg if isinstance(leg, list) else [leg])
        for frame in fitted_frames(model)
    ]
    if frames:
        energy_metadata(frames)

    if isinstance(fitted_bound, list):
        bound_profiles = [extract_lambda_data(fitted, estimator) for fitted in fitted_bound]
    else:
        bound_profiles = extract_lambda_data(fitted_bound, estimator)

    if isinstance(fitted_unbound, list):
        unbound_profiles = [extract_lambda_data(fitted, estimator) for fitted in fitted_unbound]
    else:
        unbound_profiles = extract_lambda_data(fitted_unbound, estimator)

    return {"bound": bound_profiles, "unbound": unbound_profiles}
