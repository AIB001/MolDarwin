"""Translate PRISM and single-campaign Physics RSI feedback to active MolCat stages."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from molcat.config.mmpbsa import parse_mmpbsa_scores
from molcat.errors import ConfigError

FEEDBACK_REPORT_SCHEMAS = (
    "md-bridge-prism-to-cat/1",
    "md-multilevel-physics-rsi/1",
    "md-dmta-campaign/1",
)

# Older PRISM reports may retire a provenance marker shared by an entire library.
_STATE_PLACEHOLDERS = frozenset(
    {
        "unspecified_explicit_h",
        "inherited_from_standardizer",
        "prism_molecules_h",
        "unspecified",
        "default",
        "unknown",
        "none",
    }
)


def _invalid(message: str) -> ConfigError:
    return ConfigError(message, code="INTENT_PRISM_FEEDBACK_INVALID")


def _read(
    source: Mapping[str, Any] | str | Path,
) -> tuple[Mapping[str, Any], set[str] | None, set[str] | None]:
    raw: Any = source
    campaign_priority: set[str] | None = None
    survivors: set[str] | None = None
    if isinstance(source, (str, Path)):
        try:
            raw = json.loads(Path(source).expanduser().read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise _invalid(f"unable to load PRISM feedback: {error}") from error
    if not isinstance(raw, Mapping):
        raise _invalid("expected successful PRISM feedback")
    if "dmta_feedback" in raw:
        schema = raw.get("schema", "md-bridge-prism-to-cat/1")
        if schema not in FEEDBACK_REPORT_SCHEMAS:
            raise _invalid("unsupported PRISM, campaign or Physics RSI feedback schema")
        if schema == "md-multilevel-physics-rsi/1" and raw["dmta_feedback"] is None:
            raise _invalid("provide the dedicated single-campaign Physics RSI feedback output")
        if raw.get("ok", True) is not True:
            raise _invalid("expected successful PRISM, campaign or Physics RSI feedback")
        if schema == "md-dmta-campaign/1":
            # A positive observation may have failed a later campaign veto.
            if "survivor_ids" in raw:
                survivors = campaign_priority = set(_strings(raw, "survivor_ids"))
            review = raw.get("round2_retriage")
            if isinstance(review, Mapping) and "priority_review_ids" in review:
                reviewed = set(_strings(review, "priority_review_ids"))
                campaign_priority = (
                    reviewed if campaign_priority is None else campaign_priority & reviewed
                )
        raw = raw["dmta_feedback"]
    if (
        not isinstance(raw, Mapping)
        or raw.get("ok", True) is not True
        or raw.get("schema", "md-dmta-feedback/1") != "md-dmta-feedback/1"
        or not isinstance(raw.get("molcat_veto_gates"), Mapping)
    ):
        raise _invalid("expected md-dmta-feedback/1 with molcat_veto_gates")
    return raw, campaign_priority, survivors


def _strings(data: Mapping[str, Any], key: str) -> list[str]:
    value = data.get(key, [])
    if not isinstance(value, list) or not all(isinstance(s, str) and s.strip() for s in value):
        raise _invalid(f"{key} must be a list of non-empty strings")
    return list(dict.fromkeys(value))


def _has_evidence(row: Mapping[str, Any]) -> bool:
    """The producer classifies the result. Require its underlying observation and source."""
    evidence = row.get("evidence")
    return isinstance(evidence, list) and any(
        isinstance(item, Mapping)
        and item.get("evidence_class", "measured_here") == "measured_here"
        and item.get("diagnostic_only") is not True
        and item.get("converged", True) is True
        and isinstance(item.get("endpoint"), str)
        and item["endpoint"].strip()
        and isinstance(item.get("source"), str)
        and item["source"].strip()
        and type(item.get("value")) in (float, int)
        and math.isfinite(item["value"])
        for item in evidence
    )


def _positive_ids(
    feedback: Mapping[str, Any], exclusions: list[str], skipped: list[dict[str, Any]]
) -> list[str]:
    """Only explicit positives can affect ties. A veto or conflicting direction wins."""
    requested = set(_strings(feedback, "positive_parent_ids"))
    if not requested:
        return []
    blocked = set(exclusions)
    rows = feedback.get("candidate_feedback", [])
    if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
        raise _invalid("candidate_feedback must be a list of candidate records")
    supported: set[str] = set()
    for row in rows:
        parent_id = row.get("parent_id")
        if not isinstance(parent_id, str) or not parent_id.strip():
            raise _invalid("candidate_feedback requires a parent_id")
        if parent_id not in requested:
            continue
        if row.get("direction") != "positive":
            blocked.add(parent_id)
        elif _has_evidence(row):
            supported.add(parent_id)
    blocked.update(requested - supported)
    if requested & blocked:
        skipped.append(
            {
                "target": "positive_parent_ids",
                "reason": "excluded, conflicting or missing positive evidence",
                "parent_ids": sorted(requested & blocked),
            }
        )
    return sorted(requested - blocked)


def _mmpbsa_scores(
    feedback: Mapping[str, Any],
    excluded: list[str],
    survivors: set[str] | None,
    skipped: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    raw = feedback.get("mmpbsa_scores", [])
    if not isinstance(raw, list) or not all(isinstance(row, Mapping) for row in raw):
        raise _invalid("mmpbsa_scores must be an array of score records")
    try:
        rows = parse_mmpbsa_scores(raw)
    except ValueError as exc:
        raise _invalid(f"invalid mmpbsa_scores: {exc}") from exc
    blocked = set(excluded)
    if rows:
        candidates = feedback.get("candidate_feedback", [])
        if not isinstance(candidates, list) or not all(isinstance(r, Mapping) for r in candidates):
            raise _invalid("candidate_feedback must be a list of candidate records")
        blocked.update(
            r["parent_id"]
            for r in candidates
            if r.get("direction") == "negative" and isinstance(r.get("parent_id"), str)
        )
    withheld = {
        row.parent_id
        for row in rows
        if row.parent_id in blocked or (survivors is not None and row.parent_id not in survivors)
    }
    if withheld:
        skipped.append(
            {
                "target": "mmpbsa_scores",
                "reason": "excluded by veto or campaign review",
                "parent_ids": sorted(withheld),
            }
        )
    return [row.model_dump(mode="json") for row in rows if row.parent_id not in withheld]


def apply_prism_feedback(
    source: Mapping[str, Any] | str | Path,
    tiers: Sequence[dict[str, Any]],
    finalize: Mapping[str, Any],
    manual: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Apply supported feedback once and explain every omitted request.

    Bridge expressions are data, not general-purpose configuration commands.
    Only the explicitly supported fields may alter a cascade.
    """
    feedback, campaign_priority, survivors = _read(source)
    veto = feedback["molcat_veto_gates"]
    count = feedback.get("falsified_count", 0)
    if type(count) is not int or count < 0:
        raise _invalid("falsified_count must be a nonnegative integer")
    parents = _strings(veto, "excluded_parent_ids")
    retired = _strings(veto, "retired_protonation_state_ids")
    applied: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    positives = _positive_ids(feedback, parents, skipped)
    scores = _mmpbsa_scores(feedback, parents, survivors, skipped)
    if campaign_priority is not None and (withheld := set(positives) - campaign_priority):
        skipped.append(
            {
                "target": "positive_parent_ids",
                "reason": "not eligible for priority after campaign review",
                "parent_ids": sorted(withheld),
            }
        )
        positives = [pid for pid in positives if pid in campaign_priority]
    explicit = {(item["target"], item["path"]) for item in manual}
    criteria = [
        c
        for tier in tiers
        if tier.get("enabled", True)
        for c in tier["criteria"]
        if c.get("enabled", True)
    ]

    def skip(target: str, reason: str) -> None:
        skipped.append({"target": target, "reason": reason})

    placeholders = {s for s in retired if s.strip().lower() in _STATE_PLACEHOLDERS}
    if placeholders:
        skip(
            "retired_protonation_state_ids",
            f"placeholder labels are not explicit state IDs: {', '.join(sorted(placeholders))}",
        )
        retired = [s for s in retired if s not in placeholders]

    def set_value(
        target: str, path: str, settings: dict[str, Any], value: Any, *, ceiling: bool = False
    ) -> None:
        key = path.split(".")[-1]
        if (target, path) in explicit:
            skip(f"{target}.{path}", "explicit --set takes precedence")
            return
        current = settings.get(key)
        if ceiling and current is not None and current < value:
            skip(f"{target}.{path}", "the current limit is already stricter")
            return
        settings[key] = value
        applied.append({"target": target, "path": path, "value": value, "source": "prism_feedback"})

    unsupported = {
        "max_pose_rmsd_angstrom": "MD trajectory drift cannot set a redocking RMSD cutoff",
        "min_contact_occupancy": "contact occupancy requires a trajectory",
        "retired_pose_clusters": "MolCat parent and handoff records have no pose cluster",
        "conserved_contact_residues": "contact annotations are for downstream review",
        "water_bridge_residues": "water bridge annotations are for downstream review",
    }
    known = {
        "max_strain_kcal_mol",
        "excluded_parent_ids",
        "retired_protonation_state_ids",
        "require_explicit_3d_h",
        "cascade_overrides",
    }
    for key in veto:
        if key in unsupported and veto[key] not in (None, []):
            skip(key, unsupported[key])
        elif key not in known and key not in unsupported:
            skip(key, "unsupported PRISM gate")

    # Older bridges emitted both structured values and dotted expressions.
    # Combine ceilings conservatively, including partially populated lists.
    limits: list[float] = []
    caps: list[int] = []
    strain = veto.get("max_strain_kcal_mol")
    if strain is not None:
        if type(strain) not in (float, int) or not math.isfinite(strain) or strain < 0:
            raise _invalid("max_strain_kcal_mol must be finite and nonnegative")
        limits.append(strain)
    expressions = _strings(veto, "cascade_overrides")
    for expression in expressions:
        name, sep, raw = expression.partition("=")
        name = name.strip().replace(".gate.settings.", ".gate.")
        if not sep or not raw.strip():
            skip(expression, "invalid feedback expression")
            continue
        if name.startswith("redock_rmsd."):
            skip(expression, unsupported["max_pose_rmsd_angstrom"])
        elif name.startswith("docking_interactions."):
            skip(expression, unsupported["min_contact_occupancy"])
        elif name in {
            "pose_strain.maximum",
            "pose_strain.gate.maximum",
            "docking_strain_energy.gate.maximum",
        }:
            try:
                limit = float(raw)
            except ValueError as error:
                raise _invalid(f"invalid strain limit in {expression!r}") from error
            if not math.isfinite(limit) or limit < 0:
                raise _invalid(f"invalid strain limit in {expression!r}")
            limits.append(limit)
        elif name == "finalize.shortlist_select.max_per_scaffold":
            try:
                cap = int(raw)
            except ValueError as error:
                raise _invalid(f"invalid scaffold cap in {expression!r}") from error
            if cap < 1:
                raise _invalid(f"invalid scaffold cap in {expression!r}")
            caps.append(cap)
        else:
            skip(expression, "unsupported PRISM override")

    if positives or scores or caps or (count and not expressions):
        step = next(
            (s for s in finalize["steps"] if s["id"] == "shortlist_select" and s["enabled"]),
            None,
        )
        if step is None:
            skip("finalize.shortlist_select", "shortlist selection is inactive")
        else:
            if scores:
                set_value("finalize.shortlist_select", "mmpbsa_scores", step["settings"], scores)
            if positives:
                set_value(
                    "finalize.shortlist_select",
                    "priority_parent_ids",
                    step["settings"],
                    positives,
                )
            if caps or (count and not expressions):
                set_value(
                    "finalize.shortlist_select",
                    "max_per_scaffold",
                    step["settings"],
                    min(caps) if caps else 8,
                    ceiling=True,
                )

    if limits:
        pose = next((c for c in criteria if c["criterion"] == "pose_strain"), None)
        if not pose or not pose.get("gate"):
            skip("pose_strain", "the pose strain gate is inactive")
        else:
            settings = pose["gate"]["settings"]
            if (
                settings.get("metric_id") != "pose_strain"
                or settings.get("expected_units") != "KCAL_PER_MOL"
            ):
                skip("pose_strain", "the active metric does not measure pose strain in kcal/mol")
            else:
                set_value(pose["id"], "gate.maximum", settings, min(limits), ceiling=True)

    if parents:
        gate = next(
            (c for c in criteria if c["backend"] == "chemistry.rdkit_hard_gate@0.1.0"), None
        )
        if gate is None:
            skip("excluded_parent_ids", "the parent hard gate is inactive")
        else:
            set_value(gate["id"], "settings.excluded_parent_ids", gate["settings"], sorted(parents))

    handoffs = [c for c in criteria if c["criterion"] == "md_system_handoff" and c.get("gate")]
    if retired and not handoffs:
        skip("retired_protonation_state_ids", "no MD handoff gate carries protonation states")
    require_h = veto.get("require_explicit_3d_h", False)
    if type(require_h) is not bool:
        raise _invalid("require_explicit_3d_h must be a boolean")
    if require_h and not handoffs:
        skip("require_explicit_3d_h", "no MD handoff gate is active, verify at cat-to-prism")
    for handoff in handoffs:
        gate_settings = handoff["gate"]["settings"]
        if require_h:
            set_value(handoff["id"], "gate.allowed_hydrogens", gate_settings, ["EXPLICIT_ALL"])
        if not retired:
            continue
        # Both built-in producers copy one configured state label into every row.
        state = handoff["settings"].get("protonation_state_id")
        target = f"{handoff['id']}.gate.retired_protonation_state_ids"
        if not isinstance(state, str) or state.strip().lower() in _STATE_PLACEHOLDERS:
            skip(target, "the active MD handoff declares no explicit protonation state")
        elif state not in retired:
            skip(target, "the declared MD handoff state is not among the retired states")
        else:
            set_value(handoff["id"], "gate.retired_protonation_state_ids", gate_settings, [state])
    return {
        "schema": feedback.get("schema"),
        "falsified_count": count,
        "excluded_parent_ids": parents,
        "positive_parent_ids": positives,
        **({"mmpbsa_scores": scores} if "mmpbsa_scores" in feedback else {}),
        "retired_protonation_state_ids": retired,
        "retired_pose_clusters": _strings(veto, "retired_pose_clusters"),
        "validated_survivor_ids": _strings(feedback, "validated_survivor_ids"),
        "validated_fep_winners": _strings(feedback, "validated_fep_winners"),
        "conserved_contact_residues": _strings(veto, "conserved_contact_residues"),
        "water_bridge_residues": _strings(veto, "water_bridge_residues"),
        "applied_overrides": applied,
        "unapplied_overrides": skipped,
    }
