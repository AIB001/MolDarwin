"""Intent-driven screening cascade synthesis for MolCat.

Builds validated :class:`~molcat.cascade.models.CascadeConfig` policies from a
medicinal-chemistry screening preset plus explicit dotted threshold overrides
and criterion toggles.  Every generated cascade is validated through
:func:`~molcat.cascade.lower.lower_cascade` and
:class:`~molcat.pipeline.PipelineCompiler` before returning, and optional
backends that are missing on the host are reported explicitly rather than
silently assumed to have run.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from molcat.assets import asset_spec, asset_status
from molcat.cascade.availability import option_availability
from molcat.cascade.catalog import CRITERIA_BY_ID
from molcat.cascade.defaults import (
    DEFAULT_TARGET_COUNT,
    build_criterion,
    default_cascade,
)
from molcat.cascade.lower import lower_cascade
from molcat.cascade.models import CascadeConfig
from molcat.errors import ConfigError, MolCatError
from molcat.pipeline import PipelineCompiler
from molcat.plugins.registry import PluginRegistry, create_builtin_registry

DOCKING_TIER_IDS: tuple[str, ...] = (
    "t8_ligand_conformers",
    "t9_docking",
    "t9_redock",
    "t10_docking_metrics",
)

DOCKING_DEPENDENT_TIER_IDS: tuple[str, ...] = (
    "t9_redock",
    "t10_docking_metrics",
)


@dataclass(frozen=True, slots=True)
class IntentPresetSpec:
    """Declarative medicinal-chemistry policy profile layered on default_cascade()."""

    name: str
    description: str
    criterion_settings: Mapping[str, Mapping[str, Any]]
    criterion_gates: Mapping[str, Mapping[str, Any]]
    finalize_step_settings: Mapping[str, Mapping[str, Any]]
    add_rd_filters: bool = False
    rd_filters_settings: Mapping[str, Any] = field(default_factory=dict)
    recommended_optional_backends: tuple[str, ...] = ()


INTENT_PRESETS: dict[str, IntentPresetSpec] = {
    "balanced": IntentPresetSpec(
        name="balanced",
        description=(
            "Balanced cost-ordered triage using MolCat's calibrated starter thresholds "
            "(chemistry, broad physchem envelope, Ro5/QED, reactive alerts, SA score, "
            "and optional docking/post-docking metrics)."
        ),
        criterion_settings={},
        criterion_gates={},
        finalize_step_settings={},
        add_rd_filters=False,
        rd_filters_settings={},
        recommended_optional_backends=(
            "synthesis_scscore",
            "admet_herg_ai",
            "structure_qc_chembl",
        ),
    ),
    "oral-admet": IntentPresetSpec(
        name="oral-admet",
        description=(
            "Strict oral bioavailability and ADMET developability cascade: tightened "
            "MW/cLogP/TPSA/HBD/RotB/charge bounds, higher QED floor (0.55), PAINS + "
            "rd_filters reactive-alert rejection, stricter SA/SCScore tractability, "
            "and tighter hERG gates when ADMET predictors are installed."
        ),
        criterion_settings={
            "physchem_window": {
                "mw_min": 180.0,
                "mw_max": 500.0,
                "clogp_min": -1.0,
                "clogp_max": 4.5,
                "tpsa_max": 130.0,
                "hbd_max": 4,
                "hba_max": 9,
                "rotatable_bonds_max": 9,
                "absolute_formal_charge_max": 1,
            },
            "ring_topology": {
                "max_rings": 4,
                "max_fused_rings": 2,
                "max_fused_ring_total": 4,
                "max_ring_system_size": 14,
            },
            "aromatic_ring_count": {
                "maximum": 3,
            },
            "druglike_ro5_qed": {
                "maximum_rule_of_five_violations": 0,
                "minimum_qed": 0.55,
                "failure_action": "reject",
            },
            "alerts_rdkit": {
                "nih_action": "reject",
                "brenk_action": "warn",
                "pains_action": "reject",
                "zinc_action": "ignore",
            },
        },
        criterion_gates={
            "synthesis_sa_score": {"maximum": 4.0},
            "synthesis_scscore": {"maximum": 3.8},
            "admet_herg_ai": {"maximum": 0.80},
            "admet_herg_openadmet": {"maximum": 6.0},
        },
        finalize_step_settings={
            "shortlist_select": {"max_per_scaffold": 15},
        },
        add_rd_filters=True,
        rd_filters_settings={
            "glaxo_action": "reject",
            "bms_action": "reject",
            "pains_action": "reject",
            "dundee_action": "warn",
            "surechembl_action": "warn",
            "inpharmatica_action": "warn",
            "lint_action": "warn",
            "mlsmr_action": "warn",
        },
        recommended_optional_backends=(
            "alerts_rd_filters",
            "admet_herg_ai",
            "admet_herg_openadmet",
            "druglike_oral_consensus",
            "synthesis_scscore",
        ),
    ),
    "cns": IntentPresetSpec(
        name="cns",
        description=(
            "Blood-brain barrier (BBB) and CNS MPO triage cascade: low MW (<=450), "
            "narrow lipophilicity (cLogP 1.0-4.0), tight TPSA (<=90 A^2), HBD <=3, "
            "high QED (>=0.60), strict alerts + rd_filters, and tight SA/hERG gates."
        ),
        criterion_settings={
            "physchem_window": {
                "mw_min": 180.0,
                "mw_max": 450.0,
                "clogp_min": 1.0,
                "clogp_max": 4.0,
                "tpsa_max": 90.0,
                "hbd_max": 3,
                "hba_max": 7,
                "rotatable_bonds_max": 8,
                "absolute_formal_charge_max": 1,
            },
            "ring_topology": {
                "max_rings": 4,
                "max_fused_rings": 2,
                "max_fused_ring_total": 3,
                "max_ring_system_size": 14,
            },
            "aromatic_ring_count": {
                "maximum": 3,
            },
            "druglike_ro5_qed": {
                "maximum_rule_of_five_violations": 0,
                "minimum_qed": 0.60,
                "failure_action": "reject",
            },
            "alerts_rdkit": {
                "nih_action": "reject",
                "brenk_action": "warn",
                "pains_action": "reject",
                "zinc_action": "ignore",
            },
        },
        criterion_gates={
            "synthesis_sa_score": {"maximum": 4.0},
            "synthesis_scscore": {"maximum": 3.8},
            "admet_herg_ai": {"maximum": 0.80},
            "admet_herg_openadmet": {"maximum": 6.0},
        },
        finalize_step_settings={
            "shortlist_select": {"max_per_scaffold": 15},
        },
        add_rd_filters=True,
        rd_filters_settings={
            "glaxo_action": "reject",
            "bms_action": "reject",
            "pains_action": "reject",
            "dundee_action": "warn",
            "surechembl_action": "warn",
            "inpharmatica_action": "warn",
            "lint_action": "warn",
            "mlsmr_action": "warn",
        },
        recommended_optional_backends=(
            "alerts_rd_filters",
            "admet_herg_ai",
            "admet_herg_openadmet",
            "synthesis_scscore",
        ),
    ),
    "affinity-first": IntentPresetSpec(
        name="affinity-first",
        description=(
            "Potency-first and beyond-Ro5 tolerant cascade (PPI, allosteric, or "
            "larger chemotypes): widened physchem/ring envelopes, soft-warn Ro5/QED, "
            "permissive SA ceiling, and tighter docking/strain thresholds."
        ),
        criterion_settings={
            "physchem_window": {
                "mw_min": 150.0,
                "mw_max": 750.0,
                "clogp_min": -3.0,
                "clogp_max": 6.5,
                "tpsa_max": 200.0,
                "hbd_max": 6,
                "hba_max": 12,
                "rotatable_bonds_max": 15,
                "absolute_formal_charge_max": 2,
            },
            "ring_topology": {
                "max_rings": 6,
                "max_fused_rings": 4,
                "max_fused_ring_total": 6,
                "max_ring_system_size": 22,
            },
            "aromatic_ring_count": {
                "maximum": 5,
            },
            "druglike_ro5_qed": {
                "maximum_rule_of_five_violations": 2,
                "minimum_qed": 0.20,
                "failure_action": "warn",
            },
            "alerts_rdkit": {
                "nih_action": "reject",
                "brenk_action": "warn",
                "pains_action": "warn",
                "zinc_action": "ignore",
            },
        },
        criterion_gates={
            "synthesis_sa_score": {"maximum": 6.0},
            "synthesis_scscore": {"maximum": 4.5},
            "docking_score": {"maximum": -9.0},
            "docking_score_2": {"minimum": 45.0},
            "pose_strain": {"maximum": 7.0},
            "size_normalized_docking_score": {"minimum": 0.25},
        },
        finalize_step_settings={
            "shortlist_select": {"max_per_scaffold": 25},
        },
        add_rd_filters=False,
        rd_filters_settings={},
        recommended_optional_backends=(
            "docking_cnn_rescore",
            "binding_affinity",
        ),
    ),
    "synth-first": IntentPresetSpec(
        name="synth-first",
        description=(
            "Rapid-make synthesizability and scaffold-breadth cascade: strict SA "
            "ceiling (<=3.5), simple ring systems, PAINS + NIH rejection, clean "
            "oral physchem window, and capped analogues per scaffold (<=10)."
        ),
        criterion_settings={
            "physchem_window": {
                "mw_min": 160.0,
                "mw_max": 550.0,
                "clogp_min": -2.0,
                "clogp_max": 5.0,
                "tpsa_max": 150.0,
                "hbd_max": 5,
                "hba_max": 10,
                "rotatable_bonds_max": 10,
                "absolute_formal_charge_max": 1,
            },
            "ring_topology": {
                "max_rings": 4,
                "max_fused_rings": 2,
                "max_fused_ring_total": 3,
                "max_ring_system_size": 14,
            },
            "aromatic_ring_count": {
                "maximum": 3,
            },
            "druglike_ro5_qed": {
                "maximum_rule_of_five_violations": 0,
                "minimum_qed": 0.45,
                "failure_action": "reject",
            },
            "alerts_rdkit": {
                "nih_action": "reject",
                "brenk_action": "warn",
                "pains_action": "reject",
                "zinc_action": "ignore",
            },
        },
        criterion_gates={
            "synthesis_sa_score": {"maximum": 3.5},
            "synthesis_scscore": {"maximum": 3.4},
        },
        finalize_step_settings={
            "shortlist_select": {"max_per_scaffold": 10},
        },
        add_rd_filters=False,
        rd_filters_settings={},
        recommended_optional_backends=(
            "synthesis_scscore",
            "retrosynthesis_routes",
        ),
    ),
}

#: Metadata for optional backends so missing capabilities are reported honestly.
_OPTIONAL_BACKEND_CATALOG: dict[str, dict[str, str]] = {
    "alerts_rd_filters": {
        "criterion": "structural_alerts",
        "option_id": "rd_filters",
        "hint": "Run 'molcat assets fetch rd_filters' to verify or provision the Walters/ChEMBL alert table.",
    },
    "synthesis_scscore": {
        "criterion": "synthesizability",
        "option_id": "scscore",
        "hint": "Run 'molcat assets fetch scscore' to download reaction-trained SCScore weights.",
    },
    "admet_herg_ai": {
        "criterion": "admet_endpoint",
        "option_id": "admet_ai_v2",
        "hint": "Install pinned 'admet-ai' into the MolCat environment for neural ADMET/hERG prediction.",
    },
    "admet_herg_openadmet": {
        "criterion": "admet_endpoint",
        "option_id": "openadmet",
        "hint": "Provision OpenADMET via 'bash envs/bootstrap.sh openadmet' and configure MOLCAT_OPENADMET_*.",
    },
    "druglike_oral_consensus": {
        "criterion": "drug_likeness",
        "option_id": "medchem_rules",
        "hint": "Install optional package 'medchem' to enable multi-rule oral-absorption consensus.",
    },
    "alerts_lilly_demerits": {
        "criterion": "structural_alerts",
        "option_id": "lilly_medchem",
        "hint": "Install optional 'medchem' and LillyMol executables for graded demerit alerts.",
    },
    "retrosynthesis_routes": {
        "criterion": "retrosynthesis_routes",
        "option_id": "aizynthfinder",
        "hint": "Provision AiZynthFinder in an isolated environment and configure executable/config_path.",
    },
    "structure_qc_chembl": {
        "criterion": "structure_validity",
        "option_id": "chembl_structure_pipeline",
        "hint": "Install 'chembl-structure-pipeline' to enable IUPAC InChI second-toolkit QC.",
    },
    "docking_cnn_rescore": {
        "criterion": "docking_cnn_rescore",
        "option_id": "gnina",
        "hint": "GNINA is GPL-2.0 copyleft; pass '--allow-copyleft' at screen time and verify binary availability.",
    },
    "binding_affinity": {
        "criterion": "binding_affinity",
        "option_id": "boltz2_affinity",
        "hint": "Provision Boltz-2 and supply a target FASTA file to enable co-folded affinity rescoring.",
    },
}

_ENABLE_ALIASES: dict[str, str] = {
    "rd_filters": "alerts_rd_filters",
    "alerts_rd_filters": "alerts_rd_filters",
    "scscore": "synthesis_scscore",
    "synthesis_scscore": "synthesis_scscore",
    "admet_ai": "admet_herg_ai",
    "admet_ai_v2": "admet_herg_ai",
    "admet_herg_ai": "admet_herg_ai",
    "openadmet": "admet_herg_openadmet",
    "admet_herg_openadmet": "admet_herg_openadmet",
    "medchem_rules": "druglike_oral_consensus",
    "druglike_oral_consensus": "druglike_oral_consensus",
    "lilly_medchem": "alerts_lilly_demerits",
    "alerts_lilly_demerits": "alerts_lilly_demerits",
    "aizynthfinder": "retrosynthesis_routes",
    "retrosynthesis_routes": "retrosynthesis_routes",
    "chembl_structure_pipeline": "structure_qc_chembl",
    "structure_qc_chembl": "structure_qc_chembl",
    "gnina": "docking_cnn_rescore",
    "docking_cnn_rescore": "docking_cnn_rescore",
    "boltz2": "binding_affinity",
    "binding_affinity": "binding_affinity",
}

_GATE_HINT_KEYS = frozenset(
    {
        "maximum",
        "minimum",
        "endpoint_id",
        "metric_id",
        "expected_units",
        "expected_direction",
        "expected_score_kind",
        "on_unscorable",
    }
)


def _rd_filters_asset_ready() -> bool:
    try:
        return bool(asset_status(asset_spec("rd_filters")).ready)
    except (KeyError, OSError):
        return False


def _build_rd_filters_criterion(
    registry: PluginRegistry,
    *,
    settings: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not _rd_filters_asset_ready():
        return None
    spec = CRITERIA_BY_ID.get("structural_alerts")
    if spec is None:
        return None
    option = next((item for item in spec.options if item.id == "rd_filters"), None)
    if option is None or not option_availability(option, registry).runnable:
        return None
    criterion = build_criterion(
        spec,
        option,
        criterion_id="alerts_rd_filters",
        label="Screening alerts · rd_filters (Walters/ChEMBL)",
        settings=dict(settings) if settings else None,
        registry=registry,
    )
    return criterion.model_dump(mode="json")


def _set_nested(mapping: dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    cursor = mapping
    for part in keys[:-1]:
        nested = cursor.get(part)
        if not isinstance(nested, dict):
            nested = {}
            cursor[part] = nested
        cursor = nested
    cursor[keys[-1]] = value


def parse_override_value(raw: str) -> Any:
    """Parse a CLI ``--set`` scalar value into bool, None, int, float, or str."""

    text = raw.strip()
    lower = text.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in {"null", "none"}:
        return None
    try:
        if text and not any(ch in text for ch in (".", "e", "E")):
            return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def parse_override_expression(expr: str) -> tuple[str, str, Any]:
    """Parse ``TARGET.KEY=VALUE`` into ``(target, key_path, typed_value)``."""

    if "=" not in expr:
        raise ConfigError(
            f"invalid --set override {expr!r}: expected TARGET.KEY=VALUE",
            code="INTENT_OVERRIDE_SYNTAX",
            hint="Use dotted syntax such as druglike_ro5_qed.minimum_qed=0.60 or synthesis_sa_score.maximum=3.5.",
        )
    lhs, raw_value = expr.split("=", 1)
    lhs = lhs.strip()
    if "." not in lhs:
        raise ConfigError(
            f"invalid --set target {lhs!r}: expected TARGET.KEY",
            code="INTENT_OVERRIDE_SYNTAX",
            hint="Prefix the parameter with a criterion id, tier id, or 'finalize' (e.g., physchem_window.mw_max=500).",
        )
    target, key_path = lhs.split(".", 1)
    target = target.strip()
    key_path = key_path.strip()
    if not target or not key_path:
        raise ConfigError(
            f"invalid --set expression {expr!r}: target and key must be non-empty",
            code="INTENT_OVERRIDE_SYNTAX",
        )
    return target, key_path, parse_override_value(raw_value)


def _find_criterion(
    tiers: list[dict[str, Any]],
    identifier: str,
    *,
    allow_slot_fallback: bool = True,
) -> dict[str, Any] | None:
    for tier in tiers:
        for criterion in tier.get("criteria", []):
            if criterion.get("id") == identifier:
                return criterion
    if not allow_slot_fallback:
        return None
    # Fallback: unique match on canonical criterion slot name (e.g. synthesizability)
    slot_matches = [
        criterion
        for tier in tiers
        for criterion in tier.get("criteria", [])
        if criterion.get("criterion") == identifier
    ]
    if len(slot_matches) == 1:
        return slot_matches[0]
    if len(slot_matches) > 1:
        ids = ", ".join(str(item.get("id")) for item in slot_matches)
        raise ConfigError(
            f"ambiguous criterion slot {identifier!r}; matches multiple active criteria: {ids}",
            code="INTENT_OVERRIDE_AMBIGUOUS",
            hint=f"Specify the concrete criterion id instead (one of: {ids}).",
        )
    return None


def _all_active_criterion_ids(tiers: Sequence[Mapping[str, Any]]) -> set[str]:
    return {
        str(criterion.get("id"))
        for tier in tiers
        for criterion in tier.get("criteria", [])
        if criterion.get("enabled", True) is not False
    }


def _apply_criterion_override(
    criterion: dict[str, Any],
    key_path: str,
    value: Any,
) -> str:
    """Apply an override onto ``settings`` or ``gate.settings`` and return the resolved path."""

    gate = criterion.get("gate")
    if key_path.startswith("gate."):
        if not isinstance(gate, dict):
            raise ConfigError(
                f"criterion {criterion.get('id')!r} has no threshold gate to accept {key_path!r}",
                code="INTENT_OVERRIDE_NO_GATE",
            )
        gate_key = key_path[len("gate.") :]
        _set_nested(gate.setdefault("settings", {}), gate_key, value)
        return f"gate.{gate_key}"

    if key_path.startswith("settings."):
        settings_key = key_path[len("settings.") :]
        _set_nested(criterion.setdefault("settings", {}), settings_key, value)
        return f"settings.{settings_key}"

    settings = criterion.setdefault("settings", {})
    top_key = key_path.split(".", 1)[0]
    if isinstance(gate, dict):
        gate_settings = gate.setdefault("settings", {})
        if top_key in gate_settings or (top_key in _GATE_HINT_KEYS and top_key not in settings):
            _set_nested(gate_settings, key_path, value)
            return f"gate.{key_path}"

    _set_nested(settings, key_path, value)
    return f"settings.{key_path}"


def _inject_rd_filters_into_alerts(
    tiers: list[dict[str, Any]],
    registry: PluginRegistry,
    *,
    settings: Mapping[str, Any] | None = None,
) -> bool:
    for tier in tiers:
        if tier.get("id") == "t4_alerts":
            existing_ids = {item.get("id") for item in tier.get("criteria", [])}
            if "alerts_rd_filters" in existing_ids:
                return True
            built = _build_rd_filters_criterion(registry, settings=settings)
            if built is None:
                return False
            tier.setdefault("criteria", []).append(built)
            return True
    return False


def _strip_tiers(tiers: list[dict[str, Any]], tier_ids: set[str]) -> list[dict[str, Any]]:
    return [tier for tier in tiers if tier.get("id") not in tier_ids]


def _disable_target(tiers: list[dict[str, Any]], target_id: str) -> list[dict[str, Any]]:
    tier_ids = {str(tier.get("id")) for tier in tiers}
    if target_id in tier_ids:
        to_remove = {target_id}
        if target_id == "t9_docking":
            to_remove.update(DOCKING_DEPENDENT_TIER_IDS)
        return _strip_tiers(tiers, to_remove)

    matched = False
    updated: list[dict[str, Any]] = []
    removed_docking_source = False
    for tier in tiers:
        criteria = list(tier.get("criteria", []))
        kept = [
            item
            for item in criteria
            if item.get("id") != target_id and item.get("criterion") != target_id
        ]
        if len(kept) != len(criteria):
            matched = True
            if tier.get("id") == "t9_docking" and any(
                item.get("id") == "docking_score" for item in criteria if item not in kept
            ):
                removed_docking_source = True
        if kept:
            new_tier = dict(tier)
            new_tier["criteria"] = kept
            updated.append(new_tier)
    if not matched:
        valid = sorted(tier_ids | _all_active_criterion_ids(tiers))
        raise ConfigError(
            f"cannot disable unknown tier or criterion {target_id!r}",
            code="INTENT_UNKNOWN_TARGET",
            hint=f"Active tiers/criteria: {', '.join(valid)}",
        )
    if removed_docking_source:
        updated = _strip_tiers(updated, set(DOCKING_DEPENDENT_TIER_IDS))
    return updated


def _report_optional_backend_status(
    backend_id: str,
    active_ids: set[str],
    registry: PluginRegistry,
) -> dict[str, str] | None:
    if backend_id in active_ids:
        return None
    meta = _OPTIONAL_BACKEND_CATALOG.get(backend_id)
    if meta is None:
        return None
    spec = CRITERIA_BY_ID.get(meta["criterion"])
    option = (
        next((item for item in spec.options if item.id == meta["option_id"]), None)
        if spec is not None
        else None
    )
    reason = "backend package or asset not provisioned on this host"
    if backend_id == "alerts_rd_filters" and not _rd_filters_asset_ready():
        reason = "vendored asset 'rd_filters' is not ready"
    elif backend_id == "synthesis_scscore":
        try:
            ready = asset_status(asset_spec("scscore")).ready
        except (KeyError, OSError):
            ready = False
        reason = (
            "vendored asset 'scscore' is not fetched"
            if not ready
            else "scscore backend disabled"
        )
    elif option is not None:
        avail = option_availability(option, registry)
        if not avail.runnable and avail.missing_packages:
            reason = f"missing Python packages: {', '.join(avail.missing_packages)}"
        elif not avail.runnable and avail.missing_assets:
            reason = f"missing vendored assets: {', '.join(avail.missing_assets)}"
        elif not avail.runnable and avail.reason:
            reason = str(avail.reason)
    return {
        "id": backend_id,
        "criterion": meta["criterion"],
        "option_id": meta["option_id"],
        "reason": reason,
        "hint": meta["hint"],
    }


def _summarize_cascade(
    cascade: CascadeConfig,
    *,
    preset: str,
    applied_overrides: Sequence[dict[str, Any]],
    unavailable_optional: Sequence[dict[str, str]],
) -> dict[str, Any]:
    tiers_summary: list[dict[str, Any]] = []
    for tier in cascade.tiers:
        criteria_rows: list[dict[str, Any]] = []
        for criterion in tier.criteria:
            settings_clean = {
                k: v for k, v in criterion.settings.items() if k != "schema_version"
            }
            gate_clean = (
                {k: v for k, v in criterion.gate.settings.items() if k != "schema_version"}
                if criterion.gate is not None
                else None
            )
            criteria_rows.append(
                {
                    "id": criterion.id,
                    "criterion": criterion.criterion,
                    "backend": criterion.backend,
                    "enabled": criterion.enabled,
                    "settings": settings_clean,
                    "gate": gate_clean,
                }
            )
        tiers_summary.append(
            {
                "id": tier.id,
                "title": tier.title,
                "mode": str(tier.mode),
                "criteria": criteria_rows,
            }
        )
    active_tier_ids = {tier.id for tier in cascade.tiers}
    return {
        "preset": preset,
        "name": cascade.name,
        "description": cascade.description,
        "docking_enabled": "t9_docking" in active_tier_ids,
        "tier_count": len(cascade.tiers),
        "criterion_count": sum(len(tier.criteria) for tier in cascade.tiers),
        "target_count": cascade.finalize.target_count,
        "active_tiers": tiers_summary,
        "applied_overrides": list(applied_overrides),
        "unavailable_optional_backends": list(unavailable_optional),
    }


def build_intent_cascade(
    *,
    preset: str = "balanced",
    overrides: Sequence[str] = (),
    enable: Sequence[str] = (),
    disable: Sequence[str] = (),
    include_docking: bool = True,
    include_redock: bool = True,
    target_count: int | None = None,
    name: str | None = None,
    prism_feedback: Mapping[str, Any] | str | Path | None = None,
    registry: PluginRegistry | None = None,
) -> tuple[CascadeConfig, dict[str, Any]]:
    """Build and compile-verify a MolCat cascade tailored to screening intent.

    Parameters
    ----------
    preset:
        One of ``balanced``, ``oral-admet``, ``cns``, ``affinity-first``,
        or ``synth-first``.
    overrides:
        Dotted ``TARGET.KEY=VALUE`` overrides applied after preset defaults.
    enable:
        Optional backend or criterion IDs explicitly requested by the caller.
        Fails closed with :class:`~molcat.errors.ConfigError` if a requested
        optional backend is not available on this host.
    disable:
        Tier IDs or criterion IDs to remove cleanly from the cascade.
    include_docking:
        When ``False``, strips 3D conformer, docking, redock, and post-docking
        metric tiers so the cascade runs as a fast 2D triage funnel without a
        receptor structure.
    include_redock:
        Passed through to :func:`default_cascade` when docking is enabled.
    target_count:
        Optional shortlist size cap written to ``finalize.target_count``.
    name:
        Optional cascade name override (defaults to ``molcat_<preset>``).
    registry:
        Optional plugin registry (defaults to :func:`create_builtin_registry`).
    """

    if preset not in INTENT_PRESETS:
        raise ConfigError(
            f"unknown screening preset {preset!r}",
            code="INTENT_PRESET_UNKNOWN",
            hint=f"Choose one of: {', '.join(sorted(INTENT_PRESETS))}",
        )

    active_registry = registry or create_builtin_registry()
    spec = INTENT_PRESETS[preset]

    base = default_cascade(
        registry=active_registry,
        target_count=DEFAULT_TARGET_COUNT if target_count is None else target_count,
        include_redock=include_redock if include_docking else False,
    )
    payload = copy.deepcopy(base.model_dump(mode="json"))
    tiers: list[dict[str, Any]] = list(payload["tiers"])

    if not include_docking:
        tiers = _strip_tiers(tiers, set(DOCKING_TIER_IDS))

    # Add vendored rd_filters when recommended by the preset and ready on disk
    if spec.add_rd_filters:
        _inject_rd_filters_into_alerts(
            tiers,
            active_registry,
            settings=spec.rd_filters_settings,
        )

    # Apply preset parameter tightenings/relaxations onto present criteria (exact id only)
    for criterion_id, setting_updates in spec.criterion_settings.items():
        criterion = _find_criterion(tiers, criterion_id, allow_slot_fallback=False)
        if criterion is None:
            continue
        for key_path, val in setting_updates.items():
            _set_nested(criterion.setdefault("settings", {}), key_path, val)

    for criterion_id, gate_updates in spec.criterion_gates.items():
        criterion = _find_criterion(tiers, criterion_id, allow_slot_fallback=False)
        if criterion is None or not isinstance(criterion.get("gate"), dict):
            continue
        gate_settings = criterion["gate"].setdefault("settings", {})
        for key_path, val in gate_updates.items():
            _set_nested(gate_settings, key_path, val)

    for step_id, step_updates in spec.finalize_step_settings.items():
        for step in payload.get("finalize", {}).get("steps", []):
            if step.get("id") == step_id:
                for key_path, val in step_updates.items():
                    _set_nested(step.setdefault("settings", {}), key_path, val)

    # Explicit --enable handling (fail-closed when requested backend is unavailable)
    for raw_enable in enable:
        canonical = _ENABLE_ALIASES.get(raw_enable.strip(), raw_enable.strip())
        active_ids = _all_active_criterion_ids(tiers)
        if canonical in active_ids:
            continue
        if canonical == "alerts_rd_filters":
            added = _inject_rd_filters_into_alerts(
                tiers,
                active_registry,
                settings=spec.rd_filters_settings if spec.add_rd_filters else None,
            )
            if not added:
                meta = _OPTIONAL_BACKEND_CATALOG["alerts_rd_filters"]
                raise ConfigError(
                    "requested backend 'alerts_rd_filters' is not ready on this host",
                    code="INTENT_BACKEND_UNAVAILABLE",
                    hint=meta["hint"],
                    context={"backend": canonical},
                )
            continue
        meta = _OPTIONAL_BACKEND_CATALOG.get(canonical)
        if meta is not None:
            status = _report_optional_backend_status(canonical, active_ids, active_registry)
            raise ConfigError(
                f"requested optional backend {raw_enable!r} ({canonical}) is unavailable: "
                f"{status['reason'] if status else 'not provisioned'}",
                code="INTENT_BACKEND_UNAVAILABLE",
                hint=meta["hint"],
                context={"backend": canonical, "requested": raw_enable},
            )
        raise ConfigError(
            f"unknown backend or criterion to enable: {raw_enable!r}",
            code="INTENT_UNKNOWN_TARGET",
            hint=f"Known optional backends: {', '.join(sorted(_OPTIONAL_BACKEND_CATALOG))}",
        )

    # Explicit --disable handling
    for raw_disable in disable:
        tiers = _disable_target(tiers, raw_disable.strip())

    if not tiers:
        raise ConfigError(
            "cascade has no remaining screening tiers after applying --disable/--no-docking",
            code="INTENT_EMPTY_CASCADE",
        )

    # Optional PRISM physics feedback ingestion (accepts md-bridge-prism-to-cat/1 or md-dmta-feedback/1)
    prism_feedback_meta: dict[str, Any] | None = None
    applied_prism_overrides: list[dict[str, Any]] = []
    if prism_feedback is not None:
        raw_fb: Mapping[str, Any]
        if isinstance(prism_feedback, (str, Path)):
            fb_path = Path(prism_feedback).expanduser()
            try:
                raw_fb = json.loads(fb_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ConfigError(
                    f"unable to load PRISM feedback JSON from {fb_path}: {exc}",
                    code="INTENT_PRISM_FEEDBACK_INVALID",
                ) from exc
        else:
            raw_fb = prism_feedback
        dmta_fb = raw_fb.get("dmta_feedback") if isinstance(raw_fb.get("dmta_feedback"), Mapping) else raw_fb
        veto = dmta_fb.get("molcat_veto_gates") if isinstance(dmta_fb.get("molcat_veto_gates"), Mapping) else {}
        fb_exprs: list[str] = list(veto.get("cascade_overrides") or [])
        # Also synthesize finalize/gate overrides directly from numeric veto thresholds when present
        if not fb_exprs:
            if dmta_fb.get("falsified_count", 0) and int(dmta_fb["falsified_count"]) > 0:
                fb_exprs.append("finalize.shortlist_select.max_per_scaffold=8")
            if veto.get("max_strain_kcal_mol") is not None and float(veto["max_strain_kcal_mol"]) < 8.0:
                fb_exprs.append(f"docking_strain_energy.gate.settings.maximum={float(veto['max_strain_kcal_mol'])}")
            if veto.get("max_pose_rmsd_angstrom") is not None and float(veto["max_pose_rmsd_angstrom"]) < 3.5:
                fb_exprs.append(f"redock_rmsd.gate.settings.maximum={float(veto['max_pose_rmsd_angstrom'])}")
            if veto.get("min_contact_occupancy") is not None and float(veto["min_contact_occupancy"]) > 0.30:
                fb_exprs.append(f"docking_interactions.gate.settings.minimum={float(veto['min_contact_occupancy'])}")

        for expr in fb_exprs:
            try:
                target, key_path, value = parse_override_expression(expr)
            except ConfigError:
                continue
            if target == "finalize" and "." in key_path:
                step_id, step_key = key_path.split(".", 1)
                step_obj = next(
                    (item for item in payload.get("finalize", {}).get("steps", []) if item.get("id") == step_id),
                    None,
                )
                if step_obj is not None:
                    _set_nested(step_obj.setdefault("settings", {}), step_key, value)
                    applied_prism_overrides.append(
                        {"target": f"finalize.{step_id}", "path": step_key, "value": value, "source": "prism_feedback"}
                    )
                continue
            criterion = _find_criterion(tiers, target)
            if criterion is not None:
                try:
                    resolved = _apply_criterion_override(criterion, key_path, value)
                    applied_prism_overrides.append(
                        {"target": str(criterion.get("id")), "path": resolved, "value": value, "source": "prism_feedback"}
                    )
                except ConfigError:
                    # Skip criteria whose gate schema differs in 2D-only / custom cascades
                    pass

        prism_feedback_meta = {
            "schema": dmta_fb.get("schema"),
            "falsified_count": int(dmta_fb.get("falsified_count") or 0),
            "excluded_parent_ids": list(veto.get("excluded_parent_ids") or []),
            "validated_survivor_ids": list(dmta_fb.get("validated_survivor_ids") or []),
            "validated_fep_winners": list(dmta_fb.get("validated_fep_winners") or []),
            "conserved_contact_residues": list(veto.get("conserved_contact_residues") or []),
            "water_bridge_residues": list(veto.get("water_bridge_residues") or []),
            "applied_overrides": applied_prism_overrides,
        }

    # Explicit --set overrides (applied after PRISM feedback so explicit caller intent wins)
    applied_overrides: list[dict[str, Any]] = list(applied_prism_overrides)
    for expr in overrides:
        target, key_path, value = parse_override_expression(expr)
        if target == "finalize":
            if key_path == "target_count":
                payload["finalize"]["target_count"] = value
                applied_overrides.append(
                    {"target": "finalize", "path": "target_count", "value": value}
                )
            elif "." in key_path:
                step_id, step_key = key_path.split(".", 1)
                step_obj = next(
                    (
                        item
                        for item in payload.get("finalize", {}).get("steps", [])
                        if item.get("id") == step_id
                    ),
                    None,
                )
                if step_obj is None:
                    raise ConfigError(
                        f"unknown finalize step {step_id!r} in --set {expr!r}",
                        code="INTENT_UNKNOWN_TARGET",
                    )
                _set_nested(step_obj.setdefault("settings", {}), step_key, value)
                applied_overrides.append(
                    {"target": f"finalize.{step_id}", "path": step_key, "value": value}
                )
            else:
                raise ConfigError(
                    f"unsupported finalize key {key_path!r} in --set {expr!r}",
                    code="INTENT_UNKNOWN_TARGET",
                    hint="Use finalize.target_count=<N> or finalize.<step_id>.<key>=<value>.",
                )
            continue

        tier_match = next((tier for tier in tiers if tier.get("id") == target), None)
        if tier_match is not None and key_path == "mode":
            tier_match["mode"] = value
            applied_overrides.append({"target": target, "path": "mode", "value": value})
            continue

        criterion = _find_criterion(tiers, target)
        if criterion is None:
            valid = sorted(_all_active_criterion_ids(tiers))
            raise ConfigError(
                f"cannot apply --set {expr!r}: criterion {target!r} is not active in this cascade",
                code="INTENT_UNKNOWN_TARGET",
                hint=f"Active criterion ids: {', '.join(valid)}",
            )
        resolved = _apply_criterion_override(criterion, key_path, value)
        applied_overrides.append(
            {"target": str(criterion.get("id")), "path": resolved, "value": value}
        )

    active_ids = _all_active_criterion_ids(tiers)
    unavailable_optional: list[dict[str, str]] = []
    for opt_id in spec.recommended_optional_backends:
        if not include_docking and opt_id in {"docking_cnn_rescore", "binding_affinity"}:
            continue
        status = _report_optional_backend_status(opt_id, active_ids, active_registry)
        if status is not None:
            unavailable_optional.append(status)

    payload["tiers"] = tiers
    payload["name"] = name.strip() if name and name.strip() else f"molcat_{preset.replace('-', '_')}"
    payload["description"] = spec.description
    metadata = dict(payload.get("metadata") or {})
    metadata["created_by"] = "molcat init-cascade"
    metadata["intent_preset"] = preset
    metadata["intent_overrides"] = applied_overrides
    metadata["unavailable_optional_backends"] = unavailable_optional
    if prism_feedback_meta is not None:
        metadata["prism_feedback"] = prism_feedback_meta
    payload["metadata"] = metadata

    try:
        cascade = CascadeConfig.model_validate(payload)
    except ValidationError as error:
        raise ConfigError(
            f"intent cascade failed schema validation: {error}",
            code="INTENT_SCHEMA_INVALID",
            context={"preset": preset, "error_count": error.error_count()},
        ) from error

    try:
        lowered = lower_cascade(
            cascade,
            registry=active_registry,
            allow_missing_library=True,
            allow_missing_target=True,
        )
        PipelineCompiler(registry=active_registry).compile(lowered.pipeline)
    except MolCatError as error:
        raise ConfigError(
            f"intent cascade failed compilation: {error.message}",
            code="INTENT_COMPILE_INVALID",
            hint=error.hint,
            context={"preset": preset, "inner_code": error.code},
        ) from error

    summary = _summarize_cascade(
        cascade,
        preset=preset,
        applied_overrides=applied_overrides,
        unavailable_optional=unavailable_optional,
    )
    if prism_feedback_meta is not None:
        summary["prism_feedback"] = prism_feedback_meta
    return cascade, summary


__all__ = [
    "DOCKING_DEPENDENT_TIER_IDS",
    "DOCKING_TIER_IDS",
    "INTENT_PRESETS",
    "IntentPresetSpec",
    "build_intent_cascade",
    "parse_override_expression",
    "parse_override_value",
]
