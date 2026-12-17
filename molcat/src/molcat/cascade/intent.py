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
from typing import Any, cast

from pydantic import ValidationError

from molcat.assets import asset_spec, asset_status, preflight_assets
from molcat.backends import Availability, ProbePolicy, create_backend_registry
from molcat.backends.preflight import preflight_backends, preflight_engine_paths
from molcat.backends.registry import probe_backend
from molcat.cascade.availability import option_availability
from molcat.cascade.catalog import CRITERIA_BY_ID, STAGE_GROUPS, BackendOption, CriterionSpec
from molcat.cascade.defaults import (
    DEFAULT_TARGET_COUNT,
    build_criterion,
    default_cascade,
)
from molcat.cascade.feedback import FEEDBACK_REPORT_SCHEMAS, apply_prism_feedback
from molcat.cascade.lower import lower_cascade
from molcat.cascade.models import CascadeConfig
from molcat.contracts import DOCKING_SCORE_V1
from molcat.errors import ConfigError, MolCatError
from molcat.pipeline import CompiledStage, PipelineCompiler
from molcat.plugins.registry import PluginRegistry, create_builtin_registry

DOCKING_TIER_IDS: tuple[str, ...] = (
    "t8_ligand_conformers",
    "t9_docking",
    "t9_redock",
    "t10_docking_metrics",
    "t11_docking_rescore",
    "t11_specificity",
    "t14_md_handoff",
)

DOCKING_DEPENDENT_TIER_IDS: tuple[str, ...] = (
    "t9_redock",
    "t10_docking_metrics",
    "t11_docking_rescore",
    "t11_specificity",
    "t14_md_handoff",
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
        "hint": "Run 'molcat assets fetch rd_filters' to provision the alert table.",
    },
    "synthesis_scscore": {
        "criterion": "synthesizability",
        "option_id": "scscore",
        "hint": "Run 'molcat assets fetch scscore' to download reaction-trained SCScore weights.",
    },
    "admet_herg_ai": {
        "criterion": "admet_endpoint",
        "option_id": "admet_ai_v2",
        "hint": "Install pinned 'admet-ai' in the MolCat environment for hERG prediction.",
    },
    "admet_herg_openadmet": {
        "criterion": "admet_endpoint",
        "option_id": "openadmet",
        "hint": "Run 'bash envs/bootstrap.sh openadmet' and configure MOLCAT_OPENADMET_*.",
    },
    "druglike_oral_consensus": {
        "criterion": "drug_likeness",
        "option_id": "medchem_rules",
        "hint": "Install 'medchem' to enable multi-rule oral-absorption consensus.",
    },
    "alerts_medchem": {
        "criterion": "structural_alerts",
        "option_id": "medchem_common_alerts",
        "hint": "Install the medchem package to enable its structural alerts.",
    },
    "aromatic_ring_count": {
        "criterion": "physchem_window",
        "option_id": "mordred_descriptor_window",
        "hint": "Install mordredcommunity to enable the optional descriptor window.",
    },
    "alerts_lilly_demerits": {
        "criterion": "structural_alerts",
        "option_id": "lilly_medchem",
        "hint": "Install optional 'medchem' and LillyMol executables for graded demerit alerts.",
    },
    "retrosynthesis_routes": {
        "criterion": "retrosynthesis_routes",
        "option_id": "aizynthfinder",
        "hint": "Provide an isolated AiZynthFinder executable and config_path.",
    },
    "structure_qc_chembl": {
        "criterion": "structure_validity",
        "option_id": "chembl_structure_pipeline",
        "hint": "Install 'chembl-structure-pipeline' to enable IUPAC InChI second-toolkit QC.",
    },
    "docking_cnn_rescore": {
        "criterion": "docking_cnn_rescore",
        "option_id": "gnina",
        "hint": "GNINA requires copyleft opt-in and a valid executable.",
    },
    "binding_affinity": {
        "criterion": "binding_affinity",
        "option_id": "boltz2_affinity",
        "hint": "Provision Boltz-2 and supply a target FASTA file.",
    },
}

# The catalogue owns plugin refs, prerequisites, settings and gates. Only stable
# intent IDs and placement within the starter cascade are policy decisions here.
_ENABLE_ALIASES = {
    **{meta["option_id"]: key for key, meta in _OPTIONAL_BACKEND_CATALOG.items()},
    "admet_ai": "admet_herg_ai",
    "boltz2": "binding_affinity",
}

# Insertion order is the execution order. More specific keys take precedence
# over the catalogue stage. Keep independent rules and project models outside
# the hERG "any" join, and route search outside the cheaper SA/SCScore join.
_TIER_BY_KEY = {
    "chemistry": "t1_chemistry",
    "physchem": "t2_physchem",
    "drug_likeness": "t3_druglike",
    "alerts": "t4_alerts",
    "synthesis": "t5_synthesis",
    "similarity": "t5_similarity",
    "admet_rules": "t6_admet_rules",
    "admet_ai_v2": "t6_admet",
    "openadmet": "t6_admet",
    "admet": "t6_project_prediction",
    "custom": "t6_custom",
    "chembl_structure_pipeline": "t7_structure_qc",
    "ligand_prep": "t8_ligand_conformers",
    "docking": "t9_docking",
    "redock_consistency": "t9_redock",
    "docking_metrics": "t10_docking_metrics",
    "docking_rescore": "t11_docking_rescore",
    "specificity": "t11_specificity",
    "affinity": "t12_affinity",
    "retrosynthesis_routes": "t13_retrosynthesis",
    "md_handoff": "t14_md_handoff",
}
_TIER_ORDER = {tier: i for i, tier in enumerate(_TIER_BY_KEY.values())}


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
    """Parse a CLI ``--set`` scalar, structured JSON or quoted string."""

    text = raw.strip()
    if text.startswith(("[", "{", '"')):
        try:
            return json.loads(text)
        except (json.JSONDecodeError, RecursionError) as error:
            raise ConfigError(
                f"invalid --set JSON value: {error}",
                code="INTENT_OVERRIDE_SYNTAX",
            ) from error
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
            hint="Use a dotted path such as druglike_ro5_qed.minimum_qed=0.60.",
        )
    lhs, raw_value = expr.split("=", 1)
    lhs = lhs.strip()
    if "." not in lhs:
        raise ConfigError(
            f"invalid --set target {lhs!r}: expected TARGET.KEY",
            code="INTENT_OVERRIDE_SYNTAX",
            hint="Prefix the parameter with a criterion ID, tier ID, or 'finalize'.",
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
                return cast(dict[str, Any], criterion)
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
        return cast(dict[str, Any], slot_matches[0])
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

    if key_path.startswith("evidence_from."):
        contract_id = key_path.removeprefix("evidence_from.")
        criterion.setdefault("evidence_from", {})[contract_id] = value
        return key_path

    gate = criterion.get("gate")
    if key_path.startswith("gate."):
        if not isinstance(gate, dict):
            raise ConfigError(
                f"criterion {criterion.get('id')!r} has no threshold gate to accept {key_path!r}",
                code="INTENT_OVERRIDE_NO_GATE",
            )
        gate_key = key_path.removeprefix("gate.").removeprefix("settings.")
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


def _resolve_option(
    name: str, tiers: list[dict[str, Any]]
) -> tuple[CriterionSpec, BackendOption, str]:
    """Resolve an existing ID, intent alias, catalogue option or criterion slot."""

    canonical = _ENABLE_ALIASES.get(name, name)
    existing = _find_criterion(tiers, canonical, allow_slot_fallback=False)
    if existing is not None:
        spec = CRITERIA_BY_ID[str(existing["criterion"])]
        option = next(item for item in spec.options if item.plugin_ref == existing["backend"])
        return spec, option, canonical

    meta = _OPTIONAL_BACKEND_CATALOG.get(canonical)
    key = meta["option_id"] if meta else name
    matches = [
        (spec, option)
        for spec in CRITERIA_BY_ID.values()
        for option in spec.options
        if key in (option.id, option.plugin_ref)
        or (key == spec.id and option == spec.default_option)
    ]
    if len(matches) != 1:
        if matches:
            raise ConfigError(
                f"ambiguous --enable {name!r}, specify a catalogue option",
                code="INTENT_ENABLE_AMBIGUOUS",
                hint=", ".join(item.id for _, item in matches),
            )
        raise ConfigError(
            f"unknown backend or criterion to enable: {name!r}",
            code="INTENT_UNKNOWN_TARGET",
            hint="Specify an active criterion ID, a catalogue criterion or a backend option ID.",
        )
    spec, option = matches[0]
    # The same plugin can implement several questions (e.g., medchem rules).
    # Match both fields so an existing oral rule never absorbs an ADMET request.
    for tier in tiers:
        for item in tier["criteria"]:
            if item["criterion"] == spec.id and item["backend"] == option.plugin_ref:
                return spec, option, str(item["id"])
    default_id = spec.id if option == spec.default_option else option.id
    return spec, option, _ENABLE_ALIASES.get(option.id, default_id)


def _tier_id(spec: CriterionSpec, option: BackendOption) -> str:
    tier_id = next(
        (_TIER_BY_KEY[key] for key in (option.id, spec.id, spec.stage) if key in _TIER_BY_KEY),
        None,
    )
    if tier_id is None:
        raise ConfigError(
            f"no tier placement for catalogue stage {spec.stage!r}",
            code="INTENT_UNKNOWN_TARGET",
        )
    return tier_id


def intent_capabilities(registry: PluginRegistry) -> dict[str, Any]:
    """Distinguish catalogue bindings, selection prerequisites and local backend probes."""
    backends = {}
    by_plugin: dict[str, list[str]] = {}
    versions: dict[str, str | None] = {}
    for backend in create_backend_registry().specs():
        ref = backend.plugin_ref
        status = probe_backend(backend, policy=ProbePolicy(run_version_commands=False), versions=versions)
        backends[backend.id] = {
            "plugin_ref": ref,
            "adapter_registered": ref is not None and ref in registry,
            "local_status": status.availability.value,
            "reason": status.reason,
        }
        if ref is not None:
            by_plugin.setdefault(ref, []).append(backend.id)

    options: dict[str, dict[str, Any]] = {}
    for spec in CRITERIA_BY_ID.values():
        for option in spec.options:
            registered = (
                option.plugin_ref is not None
                and option.plugin_ref in registry
                and (option.gate_plugin is None or option.gate_plugin in registry)
            )
            availability = option_availability(option, registry)
            ids = by_plugin.get(option.plugin_ref, []) if option.plugin_ref else []
            options[option.id] = {
                "backend_ids": ids,
                "local_backend_status": {key: backends[key]["local_status"] for key in ids},
                "unset_paths_or_settings": sorted(
                    name for name, value in option.defaults.items() if value == ""
                ),
                "requires_model_trust": "allow_unsafe_model_deserialization" in option.defaults,
                "selection_checks_passed": availability.runnable,
                "selection_reason": availability.reason,
                "criterion": spec.id,
                "tier": _tier_id(spec, option),
                "label": option.label,
                "enable": option.id if registered else None,
                "adapter_registered": registered,
                "plugin_ref": option.plugin_ref,
                "gate_plugin": option.gate_plugin,
                "requires": list(option.requires),
                "requires_assets": list(option.requires_assets),
                "requires_license_optin": option.requires_license_optin,
                "default_endpoints": [
                    endpoint["endpoint_id"] for endpoint in option.defaults.get("endpoints", [])
                ],
                "default_gate_endpoint": option.gate_defaults.get("endpoint_id"),
            }
    return {
        "schema": "molcat.capabilities/v1",
        "scope": (
            "Selection checks cover adapter registration, packages, assets and default license policy. "
            "CLI probes check PATH. Use plan_screen with the actual configuration to validate executable "
            "paths, model identity, gate endpoints and device selection before execution."
        ),
        "counts": {
            "registered_plugins": len(registry.entries()),
            "criteria": len(CRITERIA_BY_ID),
            "catalogue_options": len(options),
            "registered_options": sum(o["adapter_registered"] for o in options.values()),
        },
        "presets": list(INTENT_PRESETS),
        "options": options,
        "backends": backends,
        "aliases": dict(_ENABLE_ALIASES),
        "alias_options": {alias: _resolve_option(alias, [])[1].id for alias in _ENABLE_ALIASES},
        "feedback": {
            "flag": "--prism-feedback",
            "schemas": [*FEEDBACK_REPORT_SCHEMAS, "md-dmta-feedback/1"],
            "positive": "shortlist tie-break among survivors",
            "negative": "registered parent exclusion at the hard gate",
            "mmpbsa_scores": "lower kcal/mol first in scored slots of the same priority and round",
        },
        "scope": (
            "Registration and offline probes under the default license policy. Selection checks cover "
            "packages and assets. Backend probes check platform, modules or commands. Validate the "
            "configured pipeline and inspect its module report for execution evidence."
        ),
    }


def _enable_criterion(
    tiers: list[dict[str, Any]],
    name: str,
    registry: PluginRegistry,
    *,
    include_docking: bool,
    include_redock: bool,
    allow_copyleft: bool = False,
    settings: Mapping[str, Any] | None = None,
) -> str:
    """Insert a native criterion before applying preset values and user overrides."""

    spec, option, criterion_id = _resolve_option(name, tiers)
    tier_id = _tier_id(spec, option)
    if (not include_docking and tier_id in DOCKING_TIER_IDS) or (
        not include_redock and tier_id == "t9_redock"
    ):
        raise ConfigError(
            f"cannot enable {name!r} when its tier {tier_id!r} is disabled",
            code="INTENT_ENABLE_CONFLICT",
        )
    availability = option_availability(option, registry, allow_copyleft=allow_copyleft)
    if not availability.runnable:
        raise ConfigError(
            f"requested backend {name!r} is unavailable: {availability.reason}",
            code="INTENT_BACKEND_UNAVAILABLE",
            hint=_OPTIONAL_BACKEND_CATALOG.get(criterion_id, {}).get("hint"),
            context={"backend": criterion_id, "requested": name},
        )
    if criterion_id in _all_active_criterion_ids(tiers):
        return criterion_id

    evidence_from: dict[str, str] = {}
    if spec.stage in {"docking_metrics", "specificity"}:
        # These metrics operate on a Uni-Dock score, never on an arbitrary
        # engine with the same contract and incompatible score units.
        source = next(
            (
                c
                for tier in tiers
                for c in tier["criteria"]
                if c["backend"].startswith("docking.unidock@")
            ),
            None,
        )
        if source is None:
            raise ConfigError(
                f"cannot enable {name!r} without a Uni-Dock source",
                code="INTENT_ENABLE_CONFLICT",
            )
        evidence_from[DOCKING_SCORE_V1.id] = source["id"]

    criterion = build_criterion(
        spec,
        option,
        criterion_id=criterion_id,
        settings=dict(settings or {}),
        registry=registry,
        evidence_from=evidence_from,
    ).model_dump(mode="json")
    tier = next((item for item in tiers if item["id"] == tier_id), None)
    if tier is None:
        group = next(group for group in STAGE_GROUPS if group.id == spec.stage)
        # Only the two hERG predictors belong in the starter's "any" join.
        mode = "all" if spec.stage == "admet" else group.default_mode
        tier = {"id": tier_id, "title": spec.label, "mode": mode, "criteria": []}
        index = next(
            (
                i
                for i, item in enumerate(tiers)
                if _TIER_ORDER.get(item["id"], len(_TIER_ORDER)) > _TIER_ORDER[tier_id]
            ),
            len(tiers),
        )
        tiers.insert(index, tier)
    tier["criteria"].append(criterion)
    if tier_id in {"t5_synthesis", "t6_admet"}:
        tier["mode"] = "any" if len(tier["criteria"]) > 1 else "all"
        # The old note describes the original set of arms.
        tier.pop("note", None)
    return criterion_id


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
    reason = "not selected by the starter cascade, request explicitly with --enable"
    if backend_id == "synthesis_scscore":
        try:
            ready = asset_status(asset_spec("scscore")).ready
        except (KeyError, OSError):
            ready = False
        reason = (
            "vendored asset 'scscore' is not fetched" if not ready else "scscore backend disabled"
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
            settings_clean = {k: v for k, v in criterion.settings.items() if k != "schema_version"}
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
        "intent_enabled": cascade.metadata["intent_enabled"],
        "intent_disabled": cascade.metadata["intent_disabled"],
        "intent_omitted": cascade.metadata["intent_omitted"],
        "applied_overrides": list(applied_overrides),
        "unavailable_optional_backends": list(unavailable_optional),
    }


def preflight_models(stages: Sequence[CompiledStage], *, require_gate: bool = True) -> None:
    """Check bundle identity and gate compatibility without loading any model."""

    from molcat.plugins.builtin.chemprop_model import inspect_chemprop_bundle
    from molcat.plugins.builtin.custom_model import inspect_model_bundle

    inspectors = {
        "prediction.custom_model": inspect_model_bundle,
        "prediction.custom_affinity_bundle": inspect_model_bundle,
        "prediction.chemprop_checkpoint": inspect_chemprop_bundle,
    }
    by_id = {stage.stage_id: stage for stage in stages}
    for stage in stages:
        config = stage.config
        plugin_id = stage.plugin_key.partition("@")[0]
        if plugin_id == "synthesis.syntheseus" and not Path(str(config["model_dir"])).is_dir():
            raise ConfigError("Missing local Syntheseus checkpoint directory", code="SYNTHESIS_MODEL_MISSING")
        inspect = inspectors.get(plugin_id)
        if inspect is not None:
            bundle = inspect(
                str(config["bundle_dir"]),
                maximum_files=cast(int, config["max_bundle_files"]),
                maximum_bytes=cast(int, config["max_bundle_bytes"]),
            )
            if bundle["bundle_sha256"] != config["expected_bundle_sha256"]:
                raise ConfigError(
                    f"{stage.stage_id!r} bundle does not match expected_bundle_sha256",
                    code="INTENT_MODEL_DIGEST_MISMATCH",
                )
            gate = by_id.get(f"{stage.stage_id}__gate")
            if (gate is None and require_gate) or (
                gate is not None and gate.config.get("endpoint_id") != bundle["endpoint_id"]
            ):
                raise ConfigError(
                    f"{stage.stage_id!r} gate endpoint_id does not match its model manifest",
                    code="INTENT_MODEL_ENDPOINT_MISMATCH",
                )
        if config.get("allow_unsafe_model_deserialization") is False:
            raise ConfigError(
                f"{stage.stage_id!r} requires explicit model trust",
                code="INTENT_MODEL_TRUST_REQUIRED",
            )


def build_intent_cascade(
    *,
    preset: str = "balanced",
    overrides: Sequence[str] = (),
    enable: Sequence[str] = (),
    disable: Sequence[str] = (),
    include_docking: bool = True,
    include_redock: bool = True,
    allow_copyleft: bool = False,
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
        Active criterion IDs, catalogue option/criterion IDs, unambiguous
        plugin references or intent aliases. Inserts missing criteria before
        applying overrides. An explicit request also checks the resolved
        resources of the selected stages on this host. Missing dependencies
        raise :class:`~molcat.errors.ConfigError`.
    disable:
        Tier IDs or criterion IDs to remove cleanly from the cascade.
    include_docking:
        When ``False``, strips 3D conformer, docking, redock, and post-docking
        metric tiers so the cascade runs as a fast 2D triage funnel without a
        receptor structure.
    include_redock:
        Passed through to :func:`default_cascade` when docking is enabled.
    allow_copyleft:
        Applies only to this preflight. Executing a plan requires separate permission.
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

    omitted: dict[str, str] = {}
    if not include_docking:
        before = _all_active_criterion_ids(tiers)
        tiers = _strip_tiers(tiers, set(DOCKING_TIER_IDS))
        omitted.update(dict.fromkeys(before - _all_active_criterion_ids(tiers), "--no-docking"))
    elif not include_redock:
        omitted["redock_consistency"] = "--no-redock"

    if include_docking and "docking_score" not in _all_active_criterion_ids(tiers):
        _, option, _ = _resolve_option("unidock", [])
        reason = option_availability(option, active_registry, allow_copyleft=allow_copyleft).reason
        if reason:
            omitted["docking_score"] = reason
            for key in ("redock_consistency", "pose_strain", "size_normalized_docking_score"):
                omitted.setdefault(key, f"Missing Uni-Dock pose evidence. {reason}")

    # Recommendations may be unavailable. An explicit request is mandatory,
    # even when the same backend was already selected by default.
    if spec.add_rd_filters:
        try:
            _enable_criterion(
                tiers,
                "rd_filters",
                active_registry,
                include_docking=include_docking,
                include_redock=include_redock,
                settings=spec.rd_filters_settings,
            )
        except ConfigError as error:
            if error.code != "INTENT_BACKEND_UNAVAILABLE":
                raise

    def request_order(name: str) -> tuple[int, str, str]:
        criterion_spec, option, _ = _resolve_option(name, tiers)
        return _TIER_ORDER[_tier_id(criterion_spec, option)], option.id, name

    # Resolve producers before their consumers regardless of CLI argument order.
    requested = {
        name: _enable_criterion(
            tiers,
            name,
            active_registry,
            include_docking=include_docking,
            include_redock=include_redock,
            allow_copyleft=allow_copyleft,
        )
        for name in sorted({item.strip() for item in enable}, key=request_order)
    }
    enabled_ids = set(requested.values())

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

    # Explicit --disable handling
    disabled_ids: set[str] = set()
    for raw_disable in disable:
        key = raw_disable.strip()
        before = _all_active_criterion_ids(tiers)
        tiers = _disable_target(tiers, requested.get(key, _ENABLE_ALIASES.get(key, key)))
        disabled_ids.update(before - _all_active_criterion_ids(tiers))
    conflicts = enabled_ids & disabled_ids
    if conflicts:
        raise ConfigError(
            f"explicitly enabled criteria removed by --disable: {', '.join(sorted(conflicts))}",
            code="INTENT_ENABLE_CONFLICT",
        )

    if not tiers:
        raise ConfigError(
            "cascade has no remaining screening tiers after applying --disable/--no-docking",
            code="INTENT_EMPTY_CASCADE",
        )

    # Resolve caller choices first so feedback cannot overwrite them.
    applied_overrides: list[dict[str, Any]] = []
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
                step_key = step_key.removeprefix("settings.")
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

        criterion = _find_criterion(
            tiers, requested.get(target, _ENABLE_ALIASES.get(target, target))
        )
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

    unavailable_optional: list[dict[str, str]] = []
    # medchem supplies the catalogue but installs none of the Lilly executables.
    # Report this optional omission. A user-selected module must instead fail.
    lilly = "alerts_lilly_demerits"
    if lilly in _all_active_criterion_ids(tiers) and lilly not in enabled_ids:
        probe = probe_backend(create_backend_registry().get("lilly.medchem"))
        if probe.availability in {Availability.UNAVAILABLE, Availability.BLOCKED}:
            if any(item["target"] == lilly for item in applied_overrides):
                raise ConfigError(probe.reason, code="INTENT_BACKEND_UNAVAILABLE")
            unavailable_optional.append(
                {"id": lilly, **_OPTIONAL_BACKEND_CATALOG[lilly], "reason": probe.reason}
            )
            tiers = _disable_target(tiers, lilly)

    active_ids = _all_active_criterion_ids(tiers)
    # Include the conditional starter arms even for presets that do not
    # recommend them explicitly. A missing model must be visible to reviewers.
    optional_starters = (
        "aromatic_ring_count",
        "druglike_oral_consensus",
        "alerts_medchem",
        "alerts_lilly_demerits",
        "synthesis_scscore",
        "admet_herg_ai",
        "admet_herg_openadmet",
        "structure_qc_chembl",
    )
    already_reported = {item["id"] for item in unavailable_optional}
    for opt_id in dict.fromkeys((*spec.recommended_optional_backends, *optional_starters)):
        if not include_docking and opt_id in {"docking_cnn_rescore", "binding_affinity"}:
            continue
        if opt_id in disabled_ids or opt_id in already_reported:
            continue
        status = _report_optional_backend_status(opt_id, active_ids, active_registry)
        if status is not None:
            unavailable_optional.append(status)

    prism_feedback_meta = None
    if prism_feedback is not None:
        prism_feedback_meta = apply_prism_feedback(
            prism_feedback, tiers, payload["finalize"], applied_overrides
        )
        for item in prism_feedback_meta["unapplied_overrides"]:
            if item["target"] in omitted:
                item["reason"] = omitted[item["target"]]
        applied_overrides.extend(prism_feedback_meta["applied_overrides"])

    payload["tiers"] = tiers
    payload["name"] = (
        name.strip() if name and name.strip() else f"molcat_{preset.replace('-', '_')}"
    )
    payload["description"] = spec.description
    metadata = dict(payload.get("metadata") or {})
    metadata["created_by"] = "molcat init-cascade"
    metadata["intent_preset"] = preset
    metadata["intent_overrides"] = applied_overrides
    metadata["intent_enabled"] = sorted(enabled_ids)
    metadata["intent_disabled"] = sorted(disabled_ids)
    metadata["intent_omitted"] = dict(sorted(omitted.items()))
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

    for tier in cascade.tiers:
        if tier.id != "t6_admet" or tier.mode != "any" or len(tier.active_criteria) < 2:
            continue
        endpoints = {
            str(c.gate.settings.get("endpoint_id"))
            for c in tier.active_criteria
            if c.gate is not None
        }
        if endpoints != {"herg_blocking", "herg_pic50"}:
            raise ConfigError(
                "the hERG any join cannot combine unrelated ADMET endpoints",
                code="INTENT_ENABLE_CONFLICT",
                hint="Use --set t6_admet.mode=all for independent criteria.",
            )

    try:
        lowered = lower_cascade(
            cascade,
            registry=active_registry,
            allow_missing_library=True,
            allow_missing_target=True,
        )
        compiled = PipelineCompiler(registry=active_registry).compile(lowered.pipeline)
    except MolCatError as error:
        raise ConfigError(
            f"intent cascade failed compilation: {error.message}",
            code="INTENT_COMPILE_INVALID",
            hint=error.hint,
            context={"preset": preset, "inner_code": error.code},
        ) from error

    if enabled_ids:
        # Installation paths are resolved by the native compiler *after* --set.
        # A portable preset can target another host, but explicit --enable
        # means these particular modules must be available on this one.
        selected = {o.stage_id for o in lowered.origins if o.criterion_id in enabled_ids}
        stages = [stage for stage in compiled.stages if stage.stage_id in selected]
        try:
            preflight_engine_paths(stages, registry=active_registry)
            preflight_assets(stages)
            preflight_backends(stages, policy=ProbePolicy(allow_copyleft=allow_copyleft))
            preflight_models(stages)
        except MolCatError as error:
            raise ConfigError(
                f"requested backend unavailable: {error.message}",
                code="INTENT_BACKEND_UNAVAILABLE",
                hint=error.hint,
                context={"inner_code": error.code, "requested": [*sorted(enabled_ids)]},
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
