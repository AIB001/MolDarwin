"""One interpretation of candidate evidence for PRISM handoffs and Physics RSI."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from md_harness.mmpbsa import score_feedback, verified_score
from md_harness.verifier._pillar_cards import DEFAULT_CONTRACT_CARDS

FEP_HYSTERESIS_LIMIT_KCAL_MOL = 1.5
MIN_PHASE_SPACE_OVERLAP = 0.03
KINETIC_TRAP_RMSD_ANGSTROM = 0.8
KINETIC_TRAP_CONTACT_OCCUPANCY = 0.30
POSE_UNBINDING_RMSD_ANGSTROM = 3.5
UNFAVORABLE_FEP_DDG_KCAL_MOL = 1.5
UNFAVORABLE_FEP_DG_KCAL_MOL = 0.0

FAVORABLE_DDG = -0.5
POSE_RMSD_LIMIT = 2.5
MIN_POSE_OCCUPANCY = 0.80
NEGATIVE_POSE = {"KINETIC_TRAP_RISK", "POSE_UNBINDING_RMSD"}
PRISM_METRIC_MAP: dict[str, tuple[str, tuple[str, ...], str | None]] = {
    "ddg_kcal_mol": (
        "fep_ddg_kcal_mol",
        ("ddg_err_kcal_mol", "ddg_err", "ddg_std", "ddg_sem", "uncertainty", "err", "std"),
        "kcal/mol",
    ),
    "ddg": (
        "fep_ddg_kcal_mol",
        ("ddg_err", "ddg_std", "ddg_sem", "uncertainty", "err", "std"),
        "kcal/mol",
    ),
    "delta_delta_g": (
        "fep_ddg_kcal_mol",
        ("delta_delta_g_err", "uncertainty", "err", "std"),
        "kcal/mol",
    ),
    "dg_kcal_mol": (
        "fep_dg_kcal_mol",
        ("dg_err_kcal_mol", "dg_err", "dg_std", "uncertainty", "err"),
        "kcal/mol",
    ),
    "dg": ("fep_dg_kcal_mol", ("dg_err", "dg_std", "uncertainty", "err"), "kcal/mol"),
    "dg_complex_kcal_mol": ("fep_dg_complex_kcal_mol", ("dg_complex_err",), "kcal/mol"),
    "dg_solvent_kcal_mol": ("fep_dg_solvent_kcal_mol", ("dg_solvent_err",), "kcal/mol"),
    "hysteresis_kcal_mol": ("fep_hysteresis_kcal_mol", (), "kcal/mol"),
    "pmf_reference_bins": ("pmf_reference_bins", (), "count"),
    "pmf_well_depth_kcal_mol": ("pmf_well_depth_kcal_mol", (), "kcal/mol"),
    "pmf_barrier_kcal_mol": ("pmf_barrier_kcal_mol", (), "kcal/mol"),
    "pmf_span_kcal_mol": ("pmf_span_kcal_mol", (), "kcal/mol"),
    "pmf_min_overlap": ("pmf_min_overlap", (), "fraction"),
    "pmf_bins": ("pmf_bins", (), "count"),
    "pmf_windows": ("pmf_windows", (), "count"),
    "rest2_replicas": ("rest2_replicas", (), "count"),
    "rest2_exchange_events": ("rest2_exchange_events", (), "count"),
    "rest2_accepted_swaps": ("rest2_accepted_swaps", (), "count"),
    "delta_g_bind_kcal_mol": ("mmpbsa_kcal_mol", ("delta_g_bind_std",), "kcal/mol"),
    "mmpbsa_kcal_mol": ("mmpbsa_kcal_mol", ("mmpbsa_err", "mmpbsa_std", "uncertainty"), "kcal/mol"),
    "mmgbsa_kcal_mol": ("mmgbsa_kcal_mol", ("mmgbsa_err", "mmgbsa_std", "uncertainty"), "kcal/mol"),
    "ligand_rmsd_angstrom": (
        "md_ligand_rmsd_angstrom",
        ("ligand_rmsd_std", "rmsd_std"),
        "angstrom",
    ),
    "rmsd_angstrom": ("md_ligand_rmsd_angstrom", ("rmsd_std",), "angstrom"),
    "ligand_rmsd_nm": ("md_ligand_rmsd_nm", ("ligand_rmsd_nm_std", "rmsd_nm_std"), "nm"),
    "rmsd_nm": ("md_ligand_rmsd_nm", ("rmsd_nm_std",), "nm"),
    "protein_rmsd_angstrom": ("md_protein_rmsd_angstrom", ("protein_rmsd_std",), "angstrom"),
    "contact_occupancy": ("md_contact_occupancy", ("contact_occupancy_std",), "fraction"),
    "hbond_occupancy": ("md_hbond_occupancy", ("hbond_occupancy_std",), "fraction"),
    "min_distance_angstrom": ("md_min_distance_angstrom", (), "angstrom"),
    "simulation_ns": ("md_simulation_ns", (), "ns"),
}

# A summary may already use the normalized endpoint names.
for _name, _errors, _unit in list(PRISM_METRIC_MAP.values()):
    PRISM_METRIC_MAP.setdefault(_name, (_name, _errors, _unit))
PRISM_METRIC_MAP["phase_space_overlap"] = ("phase_space_overlap", (), "fraction")
PRISM_METRIC_MAP["min_phase_space_overlap"] = ("phase_space_overlap", (), "fraction")

PRISM_METRIC_MAP["hysteresis"] = PRISM_METRIC_MAP["hysteresis_kcal_mol"]
for _alias in (
    "lambda_overlap",
    "phase_overlap",
    "prism_phase_space_overlap",
    "fep_phase_space_overlap",
):
    PRISM_METRIC_MAP[_alias] = PRISM_METRIC_MAP["phase_space_overlap"]


# Evidence admission uses the pillar's stricter charge-conservation contract.
_MAX_CHARGE_CHANGE = next(
    n["threshold"]
    for n in DEFAULT_CONTRACT_CARDS["prism_fep"]["nodes"]
    if n["metric"] == "abs_net_charge_change"
)


def topology_rejections(metadata: Mapping[str, Any]) -> set[str]:
    reasons = set()
    if metadata.get("topology_l0_passed") is False:
        reasons.add("TOPOLOGY_L0_FAILED")
    audit = metadata.get("topology_l0_audit")
    physics = metadata.get("physics_l0_plus_audit")

    def check_delta(delta: Any) -> None:
        if type(delta) not in (int, float) or not math.isfinite(delta):
            reasons.add("TOPOLOGY_INVALID_AUDIT")
        elif abs(delta) > _MAX_CHARGE_CHANGE:
            reasons.add(f"TOPOLOGY_NET_CHARGE_DRIFT:{delta:.3f}")

    if isinstance(physics, Mapping):
        complexity = physics.get("complexity")
        if isinstance(complexity, Mapping) and "delta_q" in complexity:
            check_delta(complexity["delta_q"])

    # A legacy co-ion receipt cannot prove absolute system charges, even with zero drift.
    for source in (metadata, audit, physics):
        if source is None:
            continue
        if not isinstance(source, Mapping):
            reasons.add("TOPOLOGY_INVALID_AUDIT")
            continue
        if (
            source.get("coion_applied", False) is not False
            or source.get("requires_coion", False) is not False
            or source.get("coion_metadata") is not None
            or source.get("coion_name") is not None
        ):
            reasons.add("TOPOLOGY_UNSUPPORTED_COION")
        for key in ("net_charge_change", "ligand_delta_q"):
            if key in source:
                check_delta(source[key])
        if "charge_audit" in source:
            charge = source["charge_audit"]
            if not isinstance(charge, Mapping):
                reasons.add("TOPOLOGY_INVALID_AUDIT")
                continue
            legs = charge.get("legs")
            if (
                charge.get("passed") is not True
                or charge.get("protocol") != "charge_preserving_only"
                or charge.get("flags") != []
                or not isinstance(legs, Mapping)
                or any(
                    not isinstance(legs.get(name), Mapping)
                    or legs[name].get("status") != "not_required"
                    or legs[name].get("artifacts") != []
                    or legs[name].get("error") is not None
                    or legs[name].get("metadata") is not None
                    for name in ("bound", "unbound")
                )
            ):
                reasons.add("TOPOLOGY_CHARGE_AUDIT_FAILED")
            check_delta(charge.get("ligand_delta_q"))

    if not isinstance(audit, Mapping):
        return reasons
    for key, code in (
        ("dummy_bridge_count", "DUMMY_BRIDGE"),
        ("teleported_real_bond_count", "TELEPORTED_BOND"),
        ("zero_length_vanishing_bond_count", "ZERO_LENGTH_VANISHING_BOND"),
    ):
        count = audit.get(key, 0)
        if type(count) is not int or count < 0:
            reasons.add("TOPOLOGY_INVALID_AUDIT")
        elif count:
            reasons.add(f"TOPOLOGY_{code}:{count}")
    if "q_state_a" in audit or "q_state_b" in audit:
        qa, qb = audit.get("q_state_a"), audit.get("q_state_b")
        if any(type(q) not in (int, float) or not math.isfinite(q) for q in (qa, qb)):
            reasons.add("TOPOLOGY_INVALID_AUDIT")
        else:
            check_delta(qb - qa)
    if audit.get("passed", True) is not True:
        reasons.add("TOPOLOGY_L0_FAILED")
    return reasons


def evidence_item(
    endpoint: str,
    value: float,
    source: str,
    metadata: Mapping[str, Any],
    measured: bool,
) -> dict[str, Any]:
    """Retain the source and uncertainty of the individual observation."""
    item = {
        "endpoint": endpoint,
        "value": value,
        "source": source,
        "evidence_class": "measured_here" if measured else "predicted_model",
    }
    for key in (
        "summary_sha256",
        "artifact_sha256",
        "result_type",
        "unit",
        "uncertainty",
        "converged",
        "row_index",
    ):
        if metadata.get(key) is not None:
            item[key] = metadata[key]
    if endpoint == "mmpbsa_kcal_mol":
        score = verified_score(metadata, value)
        if score is not None:
            item["mmpbsa_score_input"] = score
    return item


def measured_rows(observations: Sequence[dict[str, Any]]) -> list[dict[str, float]]:
    """Pair measurements within one source artifact and original record only."""
    grouped: dict[tuple, dict[str, float]] = {}
    for item in observations:
        if item["evidence_class"] != "measured_here":
            continue
        group = (
            item["source"],
            str(item.get("summary_sha256") or item.get("artifact_sha256") or ""),
            str(item.get("row_index", "")),
        )
        metrics = grouped.setdefault(group, {})
        key, value = item["endpoint"], item["value"]
        if key == "md_ligand_rmsd_nm":
            key, value = "md_ligand_rmsd_angstrom", value * 10
        metrics[key] = value
        if key in ("fep_ddg_kcal_mol", "fep_dg_kcal_mol"):
            error = item.get("uncertainty")
            if type(error) in (float, int) and math.isfinite(error) and error > 0:
                metrics[f"lower_{key}"] = value - error
                if key == "fep_ddg_kcal_mol":
                    metrics["upper_ddg"] = value + error
        if item.get("converged") is True:
            metrics["converged"] = True
    return list(grouped.values())


def candidate_feedback(
    parent_id: str,
    observations: Sequence[dict[str, Any]],
    negative_codes: Sequence[str],
    *,
    rejected: Sequence[str] = (),
) -> dict[str, Any]:
    """Require positive evidence and never join MD metrics from different source rows."""
    eligible = [m for m in observations if m["evidence_class"] == "measured_here"]
    codes = set(negative_codes)
    support: set[str] = set()
    adverse: set[str] = set()
    for metrics in measured_rows(eligible):
        # Legacy summaries can carry both sampling diagnostics instead of an explicit flag.
        sampled = (
            metrics.get("phase_space_overlap", 0) >= MIN_PHASE_SPACE_OVERLAP
            and abs(metrics.get("fep_hysteresis_kcal_mol", math.inf))
            <= FEP_HYSTERESIS_LIMIT_KCAL_MOL
        )
        if metrics.get("converged") or sampled:
            if metrics.get("upper_ddg", 0) <= FAVORABLE_DDG:
                support.add("FAVORABLE_FEP_DDG")
            if metrics.get("lower_fep_ddg_kcal_mol", 0) > UNFAVORABLE_FEP_DDG_KCAL_MOL:
                adverse.add("UNFAVORABLE_FEP_DDG")
            if metrics.get("lower_fep_dg_kcal_mol", 0) > UNFAVORABLE_FEP_DG_KCAL_MOL:
                adverse.add("UNFAVORABLE_FEP_DG")
        if metrics.get("converged"):
            rmsd = metrics.get("md_ligand_rmsd_angstrom")
            if rmsd is not None and rmsd > POSE_UNBINDING_RMSD_ANGSTROM:
                adverse.add("POSE_UNBINDING_RMSD")
            if (
                rmsd is not None
                and rmsd < KINETIC_TRAP_RMSD_ANGSTROM
                and metrics.get("md_contact_occupancy", 1) < KINETIC_TRAP_CONTACT_OCCUPANCY
            ):
                adverse.add("KINETIC_TRAP_RISK")
        if (
            metrics.get("converged")
            and 0 <= metrics.get("md_ligand_rmsd_angstrom", math.inf) <= POSE_RMSD_LIMIT
            and MIN_POSE_OCCUPANCY <= metrics.get("md_contact_occupancy", 0) <= 1
            and metrics.get("md_protein_rmsd_angstrom", 0) <= 3.0
        ):
            support.add("STABLE_MD_POSE")

    conflict = ("FAVORABLE_FEP_DDG" in support and "UNFAVORABLE_FEP_DDG" in codes) or (
        "STABLE_MD_POSE" in support and bool(codes & NEGATIVE_POSE)
    )
    if rejected or not eligible:
        direction = "review"
        codes = {"DIAGNOSTIC_ONLY", *rejected}
    elif conflict:
        direction = "review"
        codes = {"CONFLICTING_EVIDENCE", *codes, *support}
    elif codes and not (adverse & codes):
        # A large point estimate with unresolved uncertainty is insufficient for a veto.
        direction = "review"
        codes.add("INCONCLUSIVE")
    elif codes:
        direction = "negative"
    elif support:
        direction = "positive"
        codes = support
    else:
        direction = "review"
        codes = {"INCONCLUSIVE"}
    score_inputs = []
    if direction != "negative" and not conflict and not (set(rejected) - {"DIAGNOSTIC_DOWNGRADED"}):
        score_inputs = [o["mmpbsa_score_input"] for o in observations if "mmpbsa_score_input" in o]
        if score_inputs and not eligible:
            codes = {"MMPBSA_SCORE_ONLY"}
    return {
        "parent_id": parent_id,
        **({"mmpbsa_observations": score_inputs} if score_inputs else {}),
        "direction": direction,
        "codes": sorted(codes),
        "evidence": list(eligible if direction != "review" else observations),
    }


def feedback_fields(
    rows: Sequence[dict[str, Any]], *, survivors: set[str] | None = None
) -> dict[str, Any]:
    """Export a stable, replayable handoff tied to a single campaign."""
    return {
        **score_feedback(rows, survivors=survivors),
        "candidate_feedback": list(rows),
        "positive_parent_ids": [r["parent_id"] for r in rows if r["direction"] == "positive"],
        "review_parent_ids": [r["parent_id"] for r in rows if r["direction"] == "review"],
    }
