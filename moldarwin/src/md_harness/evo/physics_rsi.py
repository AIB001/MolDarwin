"""Multi-Level Physics-Grounded RSI Engine (L0 -> L1 -> L2 -> L3) & Autonomous Meta-Optimizer.

Implements orthogonal timescale separation (tau_L0 << tau_L1 < tau_L2 << tau_L3) coupling
PRISM explicit-solvent MD/alchemical FEP ground truth back into MolDarwin's evolution loops:

  - L0 (`collect_physics_feedback_bundle`): Epistemic provenance & thermodynamic convergence
    gate over WorkspaceLedger + DMTA campaign/handoff artifacts. Quarantines unbacked,
    non-converged, or failed-control-gate runs so noisy physics never pollutes L1/L2/L3.
  - L1 (`distill_prism_to_physics_wiki`, `synthesize_autonomous_playbook_deltas`):
    Cross-instance support gate (`min_support >= 2`, deferring singletons) distilling recurring
    physical falsifications into `physics_wiki.json`, plus autonomous `Skill-Infinity` / `EvoSkill`
    delta synthesis self-verified via `VerMem` and `SIM` `casebook.jsonl`.
  - L2 (`calibrate_uncertainty_router_from_physics`, `export_physics_ucb_tool_rewards`):
    Conformal standardized-residual calibration of MolCat's 3-Zone uncertainty router (detecting
    collapsed Spearman rank correlation and inflating `empirical_sigma_floor`) and physically
    verified UCB1 reward records for `SciToolAgent-Evo` (`recommend_scientific_tools`).
  - L3 (`evolve_critic_from_physics`): `PRISM -> RuHarness` co-evolution of upstream `VETO_GATE`
    predicates from Docking-PASS / PRISM-FAIL escapes with dynamic `tn_prism_*` / `tp_prism_*`
    `Gandalf` anchor expansion under two-sided calibration (`FPR <= 0.05`, `TPR >= 0.80`).

Pure Python 3.10+ stdlib only.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from statistics import NormalDist, median
from typing import Any

from md_harness.evo.pareto import load_archive
from md_harness.evo.playbook import (
    DomainPlaybook,
    apply_delta_ops,
    compile_playbook_to_pack,
    load_playbook,
    render_skill_from_playbook,
    verify_playbook_delta,
)
from md_harness.evo.sop_compiler import SCIENTIFIC_TOOL_ONTOLOGY
from md_harness.evo.wiki import (
    PHYSICS_WIKI_SCHEMA,
    PhysicsWikiEntry,
    load_physics_wiki,
    save_physics_wiki,
)
from md_harness.host.profiles import find_repo_root
from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir
from md_harness.mmpbsa import score_input
from md_harness.physics_feedback import (
    FEP_HYSTERESIS_LIMIT_KCAL_MOL as FEP_HYSTERESIS_MAX_KCAL_MOL,
)
from md_harness.physics_feedback import (
    KINETIC_TRAP_CONTACT_OCCUPANCY as KINETIC_TRAP_OCCUPANCY,
)
from md_harness.physics_feedback import (
    KINETIC_TRAP_RMSD_ANGSTROM as KINETIC_TRAP_RMSD_A,
)
from md_harness.physics_feedback import (
    MIN_PHASE_SPACE_OVERLAP,
    PRISM_METRIC_MAP,
    UNFAVORABLE_FEP_DDG_KCAL_MOL,
    UNFAVORABLE_FEP_DG_KCAL_MOL,
    candidate_feedback,
    evidence_item,
    feedback_fields,
    measured_rows,
    topology_rejections,
)
from md_harness.physics_feedback import (
    POSE_UNBINDING_RMSD_ANGSTROM as POSE_UNBINDING_RMSD_A,
)
from md_harness.rsi.casebook import query_casebook
from md_harness.verifier.gandalf import (
    DEFAULT_GANDALF_ANCHORS,
    build_default_scientific_gsr_graph,
    evaluate_gandalf_anchors,
    evolve_rubric_ruharness,
)
from md_harness.verifier.gsr import compile_gsr_graph, evaluate_gsr_graph

PHYSICS_FEEDBACK_BUNDLE_SCHEMA = "md-physics-feedback-bundle/1"
ROUTER_CALIBRATION_SCHEMA = "md-router-calibration/1"
AUTONOMOUS_DELTA_SCHEMA = "md-evo-autonomous-delta/1"
CRITIC_EVOLUTION_SCHEMA = "md-physics-critic-evolution/1"
MULTILEVEL_PHYSICS_RSI_SCHEMA = "md-multilevel-physics-rsi/1"

FEP_CYCLE_CLOSURE_MAX_KCAL_MOL = 2.5
STRAIN_CEILING_KCAL_MOL = 4.5

_GUARD_TERM_PAIRS: tuple[tuple[str, str], ...] = (
    ("/tmp/", "task_description.txt"),
    ("smdd-", "admet"),
    ("smdd-", "boltz"),
    ("lead-", "rounds"),
    ("next_", "assay"),
)

_PRISM_ENDPOINT_PREFIXES: tuple[str, ...] = (
    "fep_",
    "md_",
    "pmf_",
    "rest2_",
    "mmpbsa_",
    "mmgbsa_",
    "prism_",
)
_ALL_PRISM_ERR_KEYS = frozenset(
    key for _, errors, _ in PRISM_METRIC_MAP.values() for key in errors
)
_UPSTREAM_METRIC_ALIASES: dict[str, str] = {
    "molecular_weight": "mw",
    "molwt": "mw",
    "logp": "clogp",
    "strain_energy_kcal_mol": "strain_kcal_mol",
    "strain": "strain_kcal_mol",
    "conformational_strain": "strain_kcal_mol",
}
_PLACEHOLDER_PREMISES: frozenset[str] = frozenset(
    {"", "unspecified_explicit_h", "unspecified", "default", "unknown", "none", "prism_molecules_h"}
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _slugify(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", str(raw or "").strip().lower()).strip("_")
    return cleaned[:40] or "item"


def _to_finite_float(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    if isinstance(raw, str) and raw.strip():
        try:
            val = float(raw.strip())
        except ValueError:
            return None
        return val if math.isfinite(val) else None
    return None


def _is_falsey_convergence(raw: Any) -> bool:
    if raw is False:
        return True
    if isinstance(raw, str):
        return raw.strip().lower() in {"false", "0", "no", "failed", "diverged", "not_converged"}
    return False


def _control_gate_failed(payload: Any) -> bool:
    if not isinstance(payload, Mapping):
        return False
    cg = payload.get("control_gate")
    if cg is False:
        return True
    if isinstance(cg, Mapping):
        if cg.get("passed_gate") is False or cg.get("passed") is False or cg.get("ok") is False:
            return True
    return False


def _default_forbidden_terms(extra: Sequence[str] = ()) -> list[str]:
    base = ["".join(pair) for pair in _GUARD_TERM_PAIRS]
    base.extend(str(t).strip() for t in extra if str(t).strip())
    return list(dict.fromkeys(base))


def _build_tool_alias_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for tool_id, spec in SCIENTIFIC_TOOL_ONTOLOGY["tools"].items():
        mapping[tool_id.lower()] = tool_id
        mapping[f"{spec['pillar']}:{tool_id}".lower()] = tool_id
        for alias in spec.get("aliases") or ():
            mapping[str(alias).strip().lower()] = tool_id
    return mapping


_ONTOLOGY_TOOL_ALIASES = _build_tool_alias_map()


def _resolve_tool_id(raw_name: str) -> str | None:
    text = str(raw_name or "").strip().lower()
    if not text:
        return None
    if text in _ONTOLOGY_TOOL_ALIASES:
        return _ONTOLOGY_TOOL_ALIASES[text]
    parts = text.split()
    if len(parts) >= 2 and f"{parts[0]} {parts[1]}" in _ONTOLOGY_TOOL_ALIASES:
        return _ONTOLOGY_TOOL_ALIASES[f"{parts[0]} {parts[1]}"]
    if parts and parts[0] in _ONTOLOGY_TOOL_ALIASES:
        return _ONTOLOGY_TOOL_ALIASES[parts[0]]
    if text.startswith("molcat"):
        return "gpu-dock"
    return None


def _is_prism_endpoint(endpoint: str, source: str = "") -> bool:
    ep = endpoint.strip().lower()
    src = source.strip().lower()
    if src.startswith("prism"):
        return True
    if ep.startswith(_PRISM_ENDPOINT_PREFIXES):
        return True
    return ep in PRISM_METRIC_MAP


def _canonical_prism_endpoint(endpoint: str) -> str:
    ep = endpoint.strip()
    low = ep.lower()
    if low in PRISM_METRIC_MAP:
        return PRISM_METRIC_MAP[low][0]
    return low


def _canonical_upstream_endpoint(endpoint: str) -> str:
    ep = endpoint.strip()
    low = ep.lower()
    return _UPSTREAM_METRIC_ALIASES.get(low, low)


# ---------------------------------------------------------------------------
# 1. L0 Ground-Truth Epistemic Ingestion & Convergence Gate
# ---------------------------------------------------------------------------


def _new_candidate_accumulator(campaign_id: str, candidate_id: str) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "campaign_id": campaign_id,
        "upstream_predicted": {},
        "upstream_flags": {},
        "prism_measured": {},
        "prism_diagnostic": {},
        "observations": [],
        "premise_scope": {},
        "falsification_codes": set(),
        "producer_tools": [],
        "has_prism_observation": False,
        "has_provenance_backed_measured": False,
        "has_unbacked_measured": False,
        "has_diagnostic_downgrade": False,
        "control_gate_failed": False,
        "explicit_non_converged": False,
        "pose_hypothesis_falsified": False,
        "retired_protonation_state": False,
        "retired_pose_cluster": False,
        "hysteresis_values": [],
        "overlap_values": [],
        "cycle_closure_values": [],
        "topology_l0_reasons": set(),
    }


def _add_producer_tool(acc: dict[str, Any], raw_tool: Any) -> None:
    if raw_tool is None:
        return
    if isinstance(raw_tool, (list, tuple, set)):
        for item in raw_tool:
            _add_producer_tool(acc, item)
        return
    tok = str(raw_tool).strip()
    if not tok:
        return
    resolved = _resolve_tool_id(tok)
    target = resolved or tok
    if target not in acc["producer_tools"]:
        acc["producer_tools"].append(target)


def _record_upstream_value(
    acc: dict[str, Any],
    key: str,
    raw_val: Any,
    *,
    uncertainty: float | None = None,
    source: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> None:
    low = key.strip().lower()
    if low in {"pains_alert", "assay_context_conflict"} and isinstance(raw_val, bool):
        acc["upstream_flags"][low] = raw_val
        return
    if low in {"protonation_state_id", "pose_cluster", "receptor_id"} and isinstance(raw_val, str):
        if raw_val.strip():
            acc["premise_scope"].setdefault(low, raw_val.strip())
        return
    if low in {"producer_tools", "tool", "tool_id", "producer_tool"}:
        _add_producer_tool(acc, raw_val)
        return

    num = _to_finite_float(raw_val)
    if num is None:
        return

    canon = _canonical_upstream_endpoint(key)
    acc["upstream_predicted"][canon] = num
    if canon != low and low in {"docking_score", "score", "strain_energy_kcal_mol"}:
        acc["upstream_predicted"][low] = num

    if uncertainty is not None and math.isfinite(uncertainty) and uncertainty >= 0.0:
        acc["upstream_predicted"][f"{canon}_uncertainty"] = float(uncertainty)
        if canon in {"score", "docking_score", "affinity"}:
            acc["upstream_predicted"].setdefault("uncertainty", float(uncertainty))

    meta = metadata or {}
    for tk in ("tool", "tool_id", "producer_tool", "producer_tools"):
        if meta.get(tk) is not None:
            _add_producer_tool(acc, meta[tk])

    src_low = source.strip().lower()
    if src_low.startswith("molcat") and canon in {"score", "docking_score", "affinity"}:
        _add_producer_tool(acc, "gpu-dock")
    elif canon in {"contact_recall", "interaction_jaccard"}:
        _add_producer_tool(acc, "md-complex")
    elif canon in {"pharmacophore_score", "pharmacophore_match"}:
        _add_producer_tool(acc, "pharmacophore-screen")


def _record_prism_value(
    acc: dict[str, Any],
    endpoint: str,
    raw_val: Any,
    *,
    is_measured_here: bool,
    provenance_ok: bool,
    diagnostic_only: bool,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    acc["has_prism_observation"] = True
    meta = metadata or {}
    canon = _canonical_prism_endpoint(endpoint)
    num = _to_finite_float(raw_val)
    if num is None:
        return
    if canon == "md_ligand_rmsd_nm":
        canon = "md_ligand_rmsd_angstrom"
        num *= 10.0
    source = str(meta.get("observation_source") or f"prism:{acc['campaign_id']}")
    diagnostic_only = (
        diagnostic_only
        or meta.get("diagnostic_only") is True
        or canon.startswith(("mmpbsa_", "mmgbsa_", "pmf_", "rest2_"))
        or meta.get("result_type") in ("prism_pmf", "prism_rest2", "prism_mmpbsa")
        or meta.get("quality_passed") is False
        or meta.get("convergence_unreported") is True
    )
    rejected_topology = topology_rejections(meta)
    rejected_topology.update(
        str(w) for w in meta.get("convergence_warnings") or () if str(w).startswith("TOPOLOGY_")
    )
    if rejected_topology:
        acc["topology_l0_reasons"].update(rejected_topology)
        diagnostic_only = True
    verified = is_measured_here and provenance_ok and not diagnostic_only
    observation = evidence_item(canon, num, source, meta, verified)
    if not provenance_ok or acc["control_gate_failed"]:
        observation.pop("mmpbsa_score_input", None)
    acc["observations"].append(observation)
    if diagnostic_only or not is_measured_here:
        # Diagnostics describe this run. They must not poison an independent valid repeat.
        acc["has_diagnostic_downgrade"] = True
        acc["prism_diagnostic"][canon] = num
        if _control_gate_failed(meta) or meta.get("control_gate_passed") is False:
            acc["diagnostic_control_failed"] = True
        return
    if _control_gate_failed(meta) or meta.get("control_gate_passed") is False:
        acc["control_gate_failed"] = True
    if _is_falsey_convergence(meta.get("converged")):
        acc["explicit_non_converged"] = True

    for warn in meta.get("convergence_warnings") or ():
        w_str = str(warn)
        if w_str.startswith("fep_hysteresis_kcal_mol="):
            acc["explicit_non_converged"] = True
        elif w_str.startswith("phase_space_overlap="):
            acc["explicit_non_converged"] = True
        elif w_str == "converged=false":
            acc["explicit_non_converged"] = True
        elif w_str.startswith("KINETIC_TRAP_RISK"):
            acc["falsification_codes"].add("KINETIC_TRAP_RISK")

    if meta.get("kinetic_trap_risk") is True:
        acc["falsification_codes"].add("KINETIC_TRAP_RISK")

    for h_key in ("fep_hysteresis_kcal_mol", "hysteresis_kcal_mol", "hysteresis"):
        h_val = _to_finite_float(meta.get(h_key))
        if h_val is not None:
            acc["hysteresis_values"].append(abs(h_val))
    for o_key in ("phase_space_overlap", "lambda_overlap", "phase_overlap"):
        raw_ov = meta.get(o_key)
        if isinstance(raw_ov, (list, tuple)):
            ov_nums = [v for v in (_to_finite_float(x) for x in raw_ov) if v is not None]
            if ov_nums:
                acc["overlap_values"].append(min(ov_nums))
        else:
            o_val = _to_finite_float(raw_ov)
            if o_val is not None:
                acc["overlap_values"].append(o_val)

    for c_key in ("cycle_closure_error_kcal_mol", "max_cycle_closure_abs_kcal_mol"):
        c_val = _to_finite_float(meta.get(c_key))
        if c_val is not None:
            acc["cycle_closure_values"].append(abs(c_val))

    for tested_k, scope_k in (
        ("tested_protonation_state_id", "protonation_state_id"),
        ("tested_pose_cluster", "pose_cluster"),
    ):
        if isinstance(meta.get(tested_k), str) and str(meta[tested_k]).strip():
            acc["premise_scope"].setdefault(scope_k, str(meta[tested_k]).strip())

    if canon == "fep_hysteresis_kcal_mol":
        acc["hysteresis_values"].append(abs(num))
    elif canon == "phase_space_overlap":
        acc["overlap_values"].append(num)

    if not provenance_ok:
        acc["has_unbacked_measured"] = True
        acc["prism_diagnostic"][canon] = num
        return
    acc["has_provenance_backed_measured"] = True
    acc["prism_measured"][canon] = num
    unc = _to_finite_float(meta.get("uncertainty"))
    if unc is not None and unc >= 0.0:
        acc["prism_measured"][f"{canon}_uncertainty"] = unc
        if canon == "fep_ddg_kcal_mol":
            acc["prism_measured"]["fep_ddg_uncertainty"] = unc


def _ingest_ledger_into_accumulators(
    ledger_root: Path,
    campaign_id: str,
    accumulators: dict[tuple[str, str], dict[str, Any]],
    *,
    campaign_control_failed: bool = False,
) -> set[str]:
    ledger = WorkspaceLedger(ledger_root)
    campaign_ids: set[str] = set()
    artifacts = ledger.list_artifacts()
    known_shas = {art.sha256.strip().lower() for art in artifacts if art.sha256}
    artifact_producers_by_pid: dict[str, list[str]] = defaultdict(list)
    for art in artifacts:
        if art.parent_id and art.producer:
            artifact_producers_by_pid[art.parent_id].append(art.producer)

    retired_prots: set[str] = set()
    retired_clusters: set[str] = set()
    for ret in ledger.list_retirements():
        if ret.premise_key == "protonation_state_id":
            retired_prots.add(str(ret.premise_value))
        elif ret.premise_key == "pose_cluster":
            retired_clusters.add(str(ret.premise_value))

    event_control_failed = campaign_control_failed
    for event in ledger.list_events():
        payload = event.payload
        if event.kind == "prism_review_rejected":
            cid = payload["campaign_id"]
            campaign_ids.add(cid)
            for pid in payload["parent_ids"]:
                acc = accumulators.setdefault((cid, pid), _new_candidate_accumulator(cid, pid))
                acc["has_prism_observation"] = True
                acc.setdefault("review_rejections", set()).update(payload["required"])
        elif _control_gate_failed(payload) or (
            event.kind == "control_gate" and payload.get("passed_gate") is False
        ):
            event_control_failed = True

    for meas in ledger.list_measurements(view="all"):
        campaign_ids.add(campaign_id)
        pid = meas.parent_id
        key = (campaign_id, pid)
        acc = accumulators.setdefault(key, _new_candidate_accumulator(campaign_id, pid))
        if event_control_failed:
            acc["control_gate_failed"] = True

        for sk, sv in (meas.premise_scope or {}).items():
            if sv is not None and str(sv).strip():
                acc["premise_scope"].setdefault(str(sk), str(sv).strip())

        for prod in artifact_producers_by_pid.get(pid, ()):
            if prod != "prism":
                _add_producer_tool(acc, prod)

        meta = {**(meas.metadata or {}), "observation_source": meas.source}
        diag_only = bool(meta.get("diagnostic_only"))
        is_prism = diag_only or _is_prism_endpoint(meas.endpoint, meas.source)

        if is_prism:
            prov_sha = str(
                meta.get("artifact_sha256")
                or meta.get("evidence_sha256")
                or meta.get("summary_sha256")
                or ""
            ).strip().lower()
            prov_ok = bool(prov_sha and prov_sha in known_shas)
            _record_prism_value(
                acc,
                meas.endpoint,
                meas.value,
                is_measured_here=(meas.evidence_class == "measured_here"),
                provenance_ok=prov_ok,
                diagnostic_only=diag_only,
                metadata=meta,
            )
        else:
            _record_upstream_value(
                acc,
                meas.endpoint,
                meas.value,
                uncertainty=_to_finite_float(meta.get("uncertainty")),
                source=meas.source,
                metadata=meta,
            )

    for (cid, pid), acc in list(accumulators.items()):
        if cid != campaign_id:
            continue
        hyp = ledger.get_hypothesis(f"hyp_pose_{pid}")
        if hyp is not None and hyp.status == "falsified":
            acc["pose_hypothesis_falsified"] = True
        prot = str(acc["premise_scope"].get("protonation_state_id") or "")
        if prot and prot in retired_prots:
            acc["retired_protonation_state"] = True
        cluster = str(acc["premise_scope"].get("pose_cluster") or "")
        if cluster and cluster in retired_clusters:
            acc["retired_pose_cluster"] = True
    return campaign_ids or {campaign_id}


def _ingest_cat_to_prism_payload(
    payload: Mapping[str, Any],
    campaign_id: str,
    accumulators: dict[tuple[str, str], dict[str, Any]],
) -> None:
    from md_harness.bridges.cat_to_prism import _NON_MEASUREMENT_PROP_KEYS

    for rec in payload.get("accepted") or []:
        if not isinstance(rec, Mapping):
            continue
        pid = str(rec.get("parent_id") or rec.get("candidate_id") or "").strip()
        if not pid:
            continue
        acc = accumulators.setdefault(
            (campaign_id, pid), _new_candidate_accumulator(campaign_id, pid)
        )
        if rec.get("protonation_state_id"):
            acc["premise_scope"].setdefault(
                "protonation_state_id", str(rec["protonation_state_id"])
            )
        if rec.get("receptor_id"):
            acc["premise_scope"].setdefault("receptor_id", str(rec["receptor_id"]))
        props = rec.get("properties") if isinstance(rec.get("properties"), Mapping) else {}
        unc = _to_finite_float(props.get("uncertainty"))
        for pk, pv in props.items():
            if str(pk).strip().lower() in _NON_MEASUREMENT_PROP_KEYS:
                continue
            _record_upstream_value(
                acc,
                str(pk),
                pv,
                uncertainty=unc if str(pk).lower() in {"score", "docking_score"} else None,
                source="molcat",
            )


def _ingest_prism_payload(
    payload: Mapping[str, Any],
    campaign_id: str,
    accumulators: dict[tuple[str, str], dict[str, Any]],
    *,
    require_artifact_sha: bool = False,
    summary_sha256: str | None = None,
    control_failed_override: bool = False,
) -> None:
    from md_harness.bridges.prism_to_cat import _evaluate_convergence_gate

    ctrl_failed = control_failed_override or _control_gate_failed(payload)
    if payload.get("ok") is False:
        raise ValueError(f"Unsuccessful PRISM handoff for {campaign_id}")
    if payload.get("schema") == "md-prism-summary/1" and "results" in payload and payload.get("records") != payload["results"]:
        raise ValueError("Conflicting PRISM result aliases")
    digest = summary_sha256 or hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    report_source = f"prism:{digest[:12]}"
    inherited = dict(payload)
    if isinstance(payload.get("metadata"), Mapping):
        inherited.update(payload["metadata"])

    # 1. Standard md-bridge-prism-to-cat/1 measurements list
    if isinstance(payload.get("measurements"), list):
        for m in payload["measurements"]:
            if not isinstance(m, Mapping):
                continue
            pid = str(m.get("parent_id") or m.get("candidate_id") or "").strip()
            if not pid:
                continue
            acc = accumulators.setdefault(
                (campaign_id, pid), _new_candidate_accumulator(campaign_id, pid)
            )
            if ctrl_failed:
                acc["control_gate_failed"] = True
            scope = m.get("premise_scope") if isinstance(m.get("premise_scope"), Mapping) else {}
            for sk, sv in scope.items():
                if sv is not None and str(sv).strip():
                    acc["premise_scope"].setdefault(str(sk), str(sv).strip())
            meta = m.get("metadata") if isinstance(m.get("metadata"), Mapping) else {}
            if m.get("convergence_warnings") and "convergence_warnings" not in meta:
                meta = {**dict(meta), "convergence_warnings": list(m["convergence_warnings"])}
            meta = {**meta, "observation_source": m.get("source") or report_source}
            diag_only = _evaluate_convergence_gate(m, inherited)["downgrade"]
            is_meas = str(m.get("evidence_class") or "measured_here") == "measured_here"
            prov_ok = (
                bool(meta.get("artifact_sha256") or meta.get("summary_sha256"))
                if require_artifact_sha
                else True
            )
            _record_prism_value(
                acc,
                str(m.get("endpoint") or ""),
                m.get("value"),
                is_measured_here=is_meas,
                provenance_ok=prov_ok,
                diagnostic_only=diag_only,
                metadata=meta,
            )
    else:
        # 2. Raw PRISM summary JSON with results/records/candidates/ligands/edges
        for container_k in ("records", "results", "candidates", "ligands", "edges", "simulations"):
            rows = payload.get(container_k)
            if not isinstance(rows, list):
                continue
            for idx, row in enumerate(rows):
                if not isinstance(row, Mapping):
                    continue
                pid = str(
                    row.get("parent_id")
                    or row.get("candidate_id")
                    or row.get("ligand_id")
                    or ""
                ).strip()
                if not pid:
                    continue
                acc = accumulators.setdefault(
                    (campaign_id, pid), _new_candidate_accumulator(campaign_id, pid)
                )
                if ctrl_failed:
                    acc["control_gate_failed"] = True
                gate = _evaluate_convergence_gate(row, inherited)
                diagnostic = gate["downgrade"] or _control_gate_failed(row)
                for sk in ("protonation_state_id", "pose_cluster", "receptor_id"):
                    if row.get(sk):
                        acc["premise_scope"].setdefault(sk, str(row[sk]).strip())
                if isinstance(row.get("upstream_predicted"), Mapping):
                    for uk, uv in row["upstream_predicted"].items():
                        _record_upstream_value(acc, str(uk), uv)
                if row.get("producer_tools"):
                    _add_producer_tool(acc, row["producer_tools"])
                row_meta = dict(row.get("metadata") or {}) if isinstance(row.get("metadata"), Mapping) else {}
                row_meta.pop("mmpbsa_score_input", None)
                score = score_input(row, inherited, gate["warnings"], digest)
                if score is not None:
                    row_meta["mmpbsa_score_input"] = score
                row_meta.update(
                    observation_source=report_source, row_index=idx,
                    convergence_warnings=gate["warnings"], kinetic_trap_risk=gate["kinetic_trap"],
                )
                for key in ("converged", "method", "result_type", "control_gate_passed"):
                    for source in (row, row.get("metrics"), inherited):
                        if isinstance(source, Mapping) and source.get(key) is not None:
                            row_meta.setdefault(key, source[key])
                            break
                if "control_gate_passed=false" in gate["warnings"]:
                    row_meta["control_gate_passed"] = False
                for gk in (
                    "method", "quality_passed", "control_gate_passed", "result_type",
                    "fep_hysteresis_kcal_mol",
                    "hysteresis_kcal_mol",
                    "phase_space_overlap",
                    "converged",
                    "topology_l0_passed",
                    "topology_l0_audit",
                    "cycle_closure_error_kcal_mol",
                    "max_cycle_closure_abs_kcal_mol",
                ):
                    if gk in row:
                        row_meta.setdefault(gk, row[gk])
                if "cycle_closure_error_kcal_mol" in payload and "cycle_closure_error_kcal_mol" not in row_meta:
                    row_meta["cycle_closure_error_kcal_mol"] = payload["cycle_closure_error_kcal_mol"]
                metrics_src = {**row, **(row.get("prism_measured") or {}), **(row.get("metrics") or {})}
                if "endpoint" in row and "value" in row:
                    metrics_src[str(row["endpoint"])] = row["value"]
                for mk, mv in metrics_src.items():
                    mk_s = str(mk)
                    if mk_s in {
                        "parent_id",
                        "endpoint",
                        "value",
                        "candidate_id",
                        "ligand_id",
                        "converged",
                        "metadata",
                        "metrics",
                        "upstream_predicted",
                        "prism_measured",
                        "producer_tools",
                        "control_gate",
                        "protonation_state_id",
                        "pose_cluster",
                        "receptor_id",
                    }:
                        continue
                    if mk_s.lower() in _ALL_PRISM_ERR_KEYS:
                        continue
                    if _is_prism_endpoint(mk_s):
                        call_meta = dict(row_meta)
                        for ek in PRISM_METRIC_MAP.get(mk_s.lower(), ("", (), None))[1]:
                            err_num = _to_finite_float(metrics_src.get(ek, row.get(ek)))
                            if err_num is not None:
                                call_meta["uncertainty"] = err_num
                                break
                        _record_prism_value(
                            acc,
                            mk_s,
                            mv,
                            is_measured_here=True,
                            provenance_ok=True,
                            diagnostic_only=diagnostic,
                            metadata=call_meta,
                        )
                    else:
                        _record_upstream_value(acc, mk_s, mv)
            break

    fb = payload.get("dmta_feedback") if isinstance(payload.get("dmta_feedback"), Mapping) else None
    if fb is not None:
        veto = fb.get("molcat_veto_gates") if isinstance(fb.get("molcat_veto_gates"), Mapping) else {}
        ret_prots = {str(x) for x in (veto.get("retired_protonation_state_ids") or [])}
        ret_clusters = {str(x) for x in (veto.get("retired_pose_clusters") or [])}
        for fev in fb.get("falsification_events") or []:
            if not isinstance(fev, Mapping):
                continue
            pid = str(fev.get("parent_id") or "").strip()
            if not pid:
                continue
            acc = accumulators.setdefault(
                (campaign_id, pid), _new_candidate_accumulator(campaign_id, pid)
            )
            acc["has_prism_observation"] = True
            # Recompute outcomes from admitted measurements, never from a supplied verdict.
            if fev.get("protonation_state_id"):
                prot_s = str(fev["protonation_state_id"])
                acc["premise_scope"].setdefault("protonation_state_id", prot_s)
                if prot_s in ret_prots:
                    acc["retired_protonation_state"] = True
            if fev.get("pose_cluster"):
                clust_s = str(fev["pose_cluster"])
                acc["premise_scope"].setdefault("pose_cluster", clust_s)
                if clust_s in ret_clusters:
                    acc["retired_pose_cluster"] = True


def _finalize_candidate_record(acc: dict[str, Any]) -> dict[str, Any]:
    rejected = acc.get("review_rejections", set())
    l0_reasons = [f"REVIEW_REQUIRED:{code}" for code in sorted(rejected)]
    if acc["control_gate_failed"] or "control_failed" in rejected or (
        acc.get("diagnostic_control_failed") and not acc["has_provenance_backed_measured"]
    ):
        l0_reasons.append("CONTROL_GATE_FAILED")
    if acc["has_unbacked_measured"] and not acc["has_provenance_backed_measured"]:
        l0_reasons.append("UNBACKED_ARTIFACT_SHA256")
    elif acc["has_unbacked_measured"]:
        l0_reasons.append("PARTIAL_UNBACKED_ARTIFACT_SHA256")

    max_hyst = max(acc["hysteresis_values"]) if acc["hysteresis_values"] else None
    min_ov = min(acc["overlap_values"]) if acc["overlap_values"] else None
    max_cyc = max(acc["cycle_closure_values"]) if acc["cycle_closure_values"] else None
    if not acc["has_provenance_backed_measured"]:
        l0_reasons.extend(sorted(acc["topology_l0_reasons"]))
    if max_hyst is not None and max_hyst > FEP_HYSTERESIS_MAX_KCAL_MOL:
        l0_reasons.append(f"HYSTERESIS_EXCEEDED:{max_hyst:.3f}>{FEP_HYSTERESIS_MAX_KCAL_MOL}")
    if min_ov is not None and min_ov < MIN_PHASE_SPACE_OVERLAP:
        l0_reasons.append(f"PHASE_SPACE_COLLAPSE:{min_ov:.4f}<{MIN_PHASE_SPACE_OVERLAP}")
    if max_cyc is not None and max_cyc > FEP_CYCLE_CLOSURE_MAX_KCAL_MOL:
        l0_reasons.append(f"CYCLE_NON_CLOSURE_EXCEEDED:{max_cyc:.3f}>{FEP_CYCLE_CLOSURE_MAX_KCAL_MOL}")
    if acc["explicit_non_converged"]:
        l0_reasons.append("NON_CONVERGED")
    if acc["has_diagnostic_downgrade"] and not acc["has_provenance_backed_measured"]:
        l0_reasons.append("DIAGNOSTIC_DOWNGRADED")
    if acc["has_prism_observation"] and not acc["has_provenance_backed_measured"] and not l0_reasons:
        l0_reasons.append("NO_VALID_MEASURED_HERE")

    protocol_converged = bool(
        acc["has_prism_observation"]
        and acc["has_provenance_backed_measured"]
        and not acc["has_unbacked_measured"]
        and len(l0_reasons) == 0
    )

    prism_meas: dict[str, float] = dict(acc["prism_measured"]) if protocol_converged else {}
    up_pred: dict[str, float] = dict(acc["upstream_predicted"])

    codes: set[str] = set()
    if protocol_converged:
        for c in acc["falsification_codes"]:
            if c not in {"HYSTERESIS_EXCEEDED", "PHASE_SPACE_COLLAPSE"}:
                codes.add(c)
        hbond_occ = prism_meas.get("md_hbond_occupancy")
        strain = up_pred.get("strain_kcal_mol")
        for row in measured_rows(acc["observations"]):
            rmsd = row.get("md_ligand_rmsd_angstrom")
            occ = row.get("md_contact_occupancy")
            if rmsd is not None and occ is not None and rmsd < KINETIC_TRAP_RMSD_A and occ < KINETIC_TRAP_OCCUPANCY:
                codes.add("KINETIC_TRAP_RISK")
            if rmsd is not None and rmsd > POSE_UNBINDING_RMSD_A:
                if row.get("md_protein_rmsd_angstrom", 0) > 3.0 and occ is not None and occ >= 0.70:
                    acc["prism_diagnostic"]["binding_stability_class"] = "PROTEIN_CONFORMATIONAL_DRIFT"
                else:
                    codes.add("POSE_UNBINDING_RMSD")
            if row.get("fep_ddg_kcal_mol", 0) > UNFAVORABLE_FEP_DDG_KCAL_MOL:
                codes.add("UNFAVORABLE_FEP_DDG")
            elif row.get("fep_dg_kcal_mol", 0) > UNFAVORABLE_FEP_DG_KCAL_MOL:
                codes.add("UNFAVORABLE_FEP_DG")

        is_falsified = bool(codes) or acc["pose_hypothesis_falsified"]
        if is_falsified and strain is not None and strain >= STRAIN_CEILING_KCAL_MOL:
            codes.add("HIGH_CONFORMATIONAL_STRAIN")
        prot_id = str(acc["premise_scope"].get("protonation_state_id") or "")
        if is_falsified and (
            acc["retired_protonation_state"]
            or (
                prot_id.lower() not in _PLACEHOLDER_PREMISES
                and hbond_occ is not None
                and hbond_occ < 0.20
            )
        ):
            codes.add("PROTONATION_MICROSTATE_MISMATCH")
        if acc["pose_hypothesis_falsified"] and not codes:
            codes.add("POSE_HYPOTHESIS_FALSIFIED")

    decision = candidate_feedback(
        acc["candidate_id"], acc["observations"], sorted(codes), rejected=l0_reasons
    )
    if decision["direction"] == "review":
        codes.clear()
    # L0 checks data quality. A sound but inconclusive run is neither a success nor a failure.
    physically_viable = {"positive": True, "negative": False, "review": None}[decision["direction"]]

    producers = list(acc["producer_tools"])
    if not producers and up_pred:
        if "score" in up_pred or "docking_score" in up_pred:
            producers.append("gpu-dock")
        elif "contact_recall" in up_pred or "interaction_jaccard" in up_pred:
            producers.append("md-complex")

    return {
        "candidate_id": acc["candidate_id"],
        "campaign_id": acc["campaign_id"],
        "upstream_predicted": up_pred,
        "upstream_flags": dict(acc["upstream_flags"]),
        "premise_scope": dict(acc["premise_scope"]),
        "prism_measured": prism_meas,
        "prism_diagnostic": dict(acc["prism_diagnostic"]),
        "falsification_codes": sorted(codes),
        "physically_viable": physically_viable,
        "feedback": decision,
        "protocol_converged": protocol_converged,
        "l0_passed": protocol_converged,
        "l0_rejection_reasons": l0_reasons,
        "has_prism_observation": bool(acc["has_prism_observation"]),
        "retired_protonation_state": bool(acc["retired_protonation_state"]),
        "retired_pose_cluster": bool(acc["retired_pose_cluster"]),
        "producer_tools": producers,
    }


def _campaign_stages(report: Mapping[str, Any], directory: Path) -> dict[str, Any]:
    """Prefer the report's own snapshots. A missing stage in a new run is intentional."""
    if isinstance(report.get("stages"), Mapping):
        return dict(report["stages"])
    stages = {}
    for key, names in (
        ("cat_to_prism_round1", ("stage2_cat_to_prism_round1.json",)),
        ("cat_to_prism_round2", ("stage4_cat_to_prism_round2.json",)),
        ("prism_to_cat", ("stage3_prism_to_cat.json", "prism_to_cat.json")),
    ):
        if key == "prism_to_cat" and "dmta_feedback" in report and report["dmta_feedback"] is None:
            continue
        if key == "cat_to_prism_round1" and (report.get("campaign_summary") or {}).get(
            "round1_accepted_count"
        ) == 0:
            continue
        for name in names:
            path = directory / name
            if path.is_file():
                stages[key] = json.loads(path.read_text(encoding="utf-8"))
                break
    if report.get("dmta_feedback") and report.get("schema") == "md-dmta-campaign/1":
        if stages.get("prism_to_cat", {}).get("dmta_feedback") != report["dmta_feedback"]:
            raise ValueError(f"Missing or mismatched PRISM stage for campaign {report.get('campaign_id')}")
    return stages


def _ingest_campaign_stages(
    stages: Mapping[str, Any],
    cid: str,
    ledger_dir: Path | None,
    accumulators: dict[tuple[str, str], dict[str, Any]],
    control_failed: bool,
) -> None:
    """Only import this round's upstream rows and PRISM measurement IDs from a shared ledger."""
    for key in ("cat_to_prism_round1", "cat_to_prism_round2"):
        stage = stages.get(key)
        if isinstance(stage, Mapping):
            _ingest_cat_to_prism_payload(stage, cid, accumulators)
    prism = stages.get("prism_to_cat")
    if not isinstance(prism, Mapping):
        return
    commit = prism.get("ledger_commit") or {}
    ids = set(commit.get("measured_here_ids") or []) | set(commit.get("diagnostic_ids") or [])
    if ledger_dir is not None and ids:
        ledger = WorkspaceLedger(ledger_dir)
        artifacts = {art.sha256 for art in ledger.list_artifacts()}
        measurements = []
        for record in ledger.list_measurements(view="all"):
            if record.record_id not in ids:
                continue
            measurement = record.to_dict()
            meta = measurement["metadata"]
            if (meta.get("artifact_sha256") or meta.get("summary_sha256")) not in artifacts:
                # Preserve the L0 unbacked-evidence rejection for this observation.
                meta.pop("artifact_sha256", None)
                meta.pop("summary_sha256", None)
            measurements.append(measurement)
        if len(measurements) != len(ids):
            raise ValueError(f"Missing PRISM ledger measurements for campaign {cid}")
        prism = {**prism, "measurements": measurements}
    _ingest_prism_payload(
        prism, cid, accumulators, require_artifact_sha=ledger_dir is not None,
        control_failed_override=control_failed,
    )


def collect_physics_feedback_bundle(
    *,
    ledger_dirs: Sequence[str | Path] = (),
    campaign_paths: Sequence[str | Path] = (),
    handoff_paths: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """L0 epistemic ingestion: pair upstream predictions with provenance- & convergence-gated PRISM physics."""
    accumulators: dict[tuple[str, str], dict[str, Any]] = {}
    ingested_ledgers: set[Path] = set()
    campaign_ids: list[str] = []
    ledger_names: set[str] = set()

    def _register_campaign(cid: str) -> None:
        if cid and cid not in campaign_ids:
            campaign_ids.append(cid)

    campaign_priorities: dict[str, set[str]] = {}
    campaign_survivors: dict[str, set[str]] = {}
    seen_campaigns: dict[str, Path] = {}

    def blocked_reviews(ledger: WorkspaceLedger, only: str | None = None) -> bool:
        # A failed review has no stage snapshot. Its event already carries a campaign ID.
        found = False
        for event in ledger.list_events(kind="prism_review_rejected"):
            payload = event.payload
            cid = payload["campaign_id"]
            if only is not None and cid != only:
                continue
            found = True
            _register_campaign(cid)
            for pid in payload["parent_ids"]:
                acc = accumulators.setdefault((cid, pid), _new_candidate_accumulator(cid, pid))
                acc["has_prism_observation"] = True
                acc.setdefault("review_rejections", set()).update(payload["required"])
        return found

    def ingest_campaign(cp: Path) -> None:
        directory = cp if cp.is_dir() else cp.parent
        source = cp
        if cp.is_dir():
            for name in ("dmta_campaign_report.json", "campaign_report.json", "campaign_deliverable.json"):
                if (cp / name).is_file():
                    source = cp / name
                    break
        elif not cp.is_file():
            raise FileNotFoundError(f"Missing physics campaign: {cp}")
        report = json.loads(source.read_text(encoding="utf-8")) if source.is_file() else {}
        if not isinstance(report, Mapping):
            raise ValueError(f"Invalid campaign report: {source}")
        cid = str(report.get("campaign_id") or "").strip() or cp.stem
        if not report.get("campaign_id") and cid in seen_campaigns and source != seen_campaigns[cid]:
            cid = f"{cid}-{hashlib.sha256(str(cp).encode()).hexdigest()[:10]}"
        if cid in seen_campaigns:
            if source == seen_campaigns[cid]:
                return
            raise ValueError(f"Duplicate campaign ID {cid!r} in distinct reports")
        seen_campaigns[cid] = source
        ctrl_failed = _control_gate_failed(report)
        paths = [resolve_ledger_dir(workspace=directory)]
        if report.get("ledger_dir"):
            paths.insert(0, Path(str(report["ledger_dir"])).expanduser().resolve())
        ledger_dir = next((p for p in paths if (p / "measurements.jsonl").is_file()), None)

        if report.get("schema") == "md-dmta-campaign/1" and report.get("ok") is False:
            if ledger_dir is not None and blocked_reviews(WorkspaceLedger(ledger_dir), cid):
                ingested_ledgers.add(ledger_dir)
                return
            raise ValueError(f"Unsuccessful campaign {cid}")
        # A standalone handoff may share its directory with unrelated campaign snapshots.
        if report.get("schema") == "md-bridge-prism-to-cat/1" or "measurements" in report:
            _register_campaign(cid)
            _ingest_prism_payload(report, cid, accumulators, control_failed_override=ctrl_failed)
            return
        stages = _campaign_stages(report, directory)
        if stages or report.get("schema") == "md-dmta-campaign/1":
            _register_campaign(cid)
            if ledger_dir is not None:
                ingested_ledgers.add(ledger_dir)
            _ingest_campaign_stages(stages, cid, ledger_dir, accumulators, ctrl_failed)
            if isinstance(report.get("survivor_ids"), list):
                campaign_survivors[cid] = set(report["survivor_ids"])
                eligible = campaign_survivors[cid].copy()
                review = report.get("round2_retriage") or {}
                if "priority_review_ids" in review:
                    eligible.intersection_update(review["priority_review_ids"])
                campaign_priorities[cid] = eligible
        elif ledger_dir is not None:
            # A blocked native review can leave only rejection events and no stage files.
            if ledger_dir not in ingested_ledgers:
                ingested_ledgers.add(ledger_dir)
                for name in sorted(_ingest_ledger_into_accumulators(
                    ledger_dir, cid, accumulators, campaign_control_failed=ctrl_failed
                )):
                    _register_campaign(name)
        elif report:
            _register_campaign(cid)
            _ingest_prism_payload(report, cid, accumulators, control_failed_override=ctrl_failed)
        else:
            raise ValueError(f"No campaign report, stage files or ledger found at {cp}")

    for raw_cp in campaign_paths:
        ingest_campaign(Path(raw_cp).expanduser().resolve())

    # 2. Ingest explicit WorkspaceLedger directories
    for idx, raw_ld in enumerate(ledger_dirs):
        ld_path = Path(raw_ld).expanduser().resolve()
        resolved_ld = (
            ld_path
            if (ld_path / "measurements.jsonl").is_file() or (ld_path / "manifest.json").is_file()
            else resolve_ledger_dir(workspace=ld_path)
        )
        if resolved_ld in ingested_ledgers or not (resolved_ld / "measurements.jsonl").is_file():
            continue
        ingested_ledgers.add(resolved_ld)
        ledger = WorkspaceLedger(resolved_ld)
        completed = ledger.list_events(kind="dmta_campaign_completed")
        if completed:
            blocked_reviews(ledger)
            for event in completed:
                path = Path(event.payload["deliverable_path"]).resolve()
                if (
                    not path.is_file()
                    or hashlib.sha256(path.read_bytes()).hexdigest() != event.payload["deliverable_sha256"]
                ):
                    raise ValueError(f"Missing or changed campaign deliverable: {path}")
                ingest_campaign(path)
            continue
        if resolved_ld.name == "ledger" and resolved_ld.parent.name == ".md_harness":
            cid = resolved_ld.parent.parent.name or f"ledger_{idx}"
        else:
            cid = resolved_ld.name or f"ledger_{idx}"
        if cid in ledger_names or cid in campaign_ids:
            cid = f"{cid}-{hashlib.sha256(str(resolved_ld).encode()).hexdigest()[:10]}"
        ledger_names.add(cid)
        for name in sorted(_ingest_ledger_into_accumulators(resolved_ld, cid, accumulators)):
            _register_campaign(name)

    # 3. Ingest explicit handoff / PRISM summary JSON files
    for idx, raw_hp in enumerate(handoff_paths):
        hp = Path(raw_hp).expanduser().resolve()
        if not hp.is_file():
            raise FileNotFoundError(f"Missing physics handoff: {hp}")
        raw_json = hp.read_bytes()
        payload = json.loads(raw_json)
        if not isinstance(payload, Mapping):
            raise ValueError(f"Invalid physics handoff: {hp}")
        if payload.get("schema") == "md-dmta-campaign/1":
            ingest_campaign(hp)
            continue
        cid = str(payload.get("campaign_id") or payload.get("run_id") or hp.stem or f"handoff_{idx}")
        if not payload.get("campaign_id") and cid in campaign_ids:
            cid = f"{cid}-{hashlib.sha256(str(hp).encode()).hexdigest()[:10]}"
        _register_campaign(cid)
        schema = str(payload.get("schema") or "")
        if schema == "md-bridge-cat-to-prism/1" or (
            isinstance(payload.get("accepted"), list) and "measurements" not in payload
        ):
            _ingest_cat_to_prism_payload(payload, cid, accumulators)
        else:
            _ingest_prism_payload(payload, cid, accumulators, summary_sha256=hashlib.sha256(raw_json).hexdigest())

    prism_candidates: list[dict[str, Any]] = []
    admitted_candidates: list[dict[str, Any]] = []
    rejected_l0_candidates: list[dict[str, Any]] = []
    upstream_only_candidates: list[dict[str, Any]] = []

    for key in sorted(accumulators):
        rec = _finalize_candidate_record(accumulators[key])
        cid, pid = key
        if cid in campaign_priorities:
            rec["campaign_survivor"] = pid in campaign_survivors[cid]
            rec["campaign_review_eligible"] = pid in campaign_priorities[cid]
        if not rec["has_prism_observation"]:
            upstream_only_candidates.append(rec)
            continue
        prism_candidates.append(rec)
        if rec["l0_passed"]:
            admitted_candidates.append(rec)
        else:
            rejected_l0_candidates.append(rec)

    viable_count = sum(1 for c in admitted_candidates if c["physically_viable"])
    falsified_count = sum(c["physically_viable"] is False for c in admitted_candidates)

    return {
        "ok": True,
        "schema": PHYSICS_FEEDBACK_BUNDLE_SCHEMA,
        "campaign_ids": campaign_ids,
        "candidates": prism_candidates,
        "admitted_candidates": admitted_candidates,
        "rejected_l0_candidates": rejected_l0_candidates,
        "upstream_only_candidates": upstream_only_candidates,
        "summary": {
            "campaign_count": len(campaign_ids),
            "total_prism_candidates": len(prism_candidates),
            "admitted_l0_count": len(admitted_candidates),
            "rejected_l0_count": len(rejected_l0_candidates),
            "upstream_only_count": len(upstream_only_candidates),
            "physically_viable_count": viable_count,
            "review_count": len(prism_candidates) - viable_count - falsified_count,
            "physically_falsified_count": falsified_count,
        },
    }


def extract_structured_physics_findings(
    bundle: Mapping[str, Any],
    *,
    default_task_id: str = "dmta_campaign",
    severity_weights: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Convert an L0 physics feedback bundle into reflector causal findings."""
    weights = dict(severity_weights or {})
    findings: list[dict[str, Any]] = []

    for cand in bundle.get("admitted_candidates") or []:
        if not isinstance(cand, Mapping) or cand.get("physically_viable") is not False:
            continue
        tid = str(cand.get("campaign_id") or default_task_id)
        cid = str(cand.get("candidate_id") or "candidate")
        codes = set(cand.get("falsification_codes") or ())
        p_meas = cand.get("prism_measured") if isinstance(cand.get("prism_measured"), Mapping) else {}
        u_pred = cand.get("upstream_predicted") if isinstance(cand.get("upstream_predicted"), Mapping) else {}

        if codes & {"KINETIC_TRAP_RISK", "POSE_UNBINDING_RMSD"}:
            rmsd = p_meas.get("md_ligand_rmsd_angstrom")
            occ = p_meas.get("md_contact_occupancy")
            findings.append(
                {
                    "task_id": tid,
                    "candidate_id": cid,
                    "type": "KINETIC_TRAP_UNBINDING",
                    "category": "falsified_boundary",
                    "severity": float(weights.get("KINETIC_TRAP_UNBINDING", 0.95)),
                    "detail": (
                        f"candidate={cid} rmsd={rmsd}A occupancy={occ} "
                        f"codes={sorted(codes & {'KINETIC_TRAP_RISK', 'POSE_UNBINDING_RMSD'})}"
                    ),
                }
            )

        if codes & {"UNFAVORABLE_FEP_DDG", "UNFAVORABLE_FEP_DG"}:
            ddg = p_meas.get("fep_ddg_kcal_mol")
            dg = p_meas.get("fep_dg_kcal_mol")
            up_sc = u_pred.get("score", u_pred.get("docking_score"))
            findings.append(
                {
                    "task_id": tid,
                    "candidate_id": cid,
                    "type": "DESOLVATION_FEP_INVERSION",
                    "category": "falsified_boundary",
                    "severity": float(weights.get("DESOLVATION_FEP_INVERSION", 0.95)),
                    "detail": (
                        f"candidate={cid} upstream_score={up_sc} fep_ddg={ddg} fep_dg={dg}"
                    ),
                }
            )

        strain = _to_finite_float(u_pred.get("strain_kcal_mol"))
        if "HIGH_CONFORMATIONAL_STRAIN" in codes or (
            strain is not None and strain >= STRAIN_CEILING_KCAL_MOL
        ):
            findings.append(
                {
                    "task_id": tid,
                    "candidate_id": cid,
                    "type": "HIGH_STRAIN_POSE_COLLAPSE",
                    "category": "conservation_redline",
                    "severity": float(weights.get("HIGH_STRAIN_POSE_COLLAPSE", 0.90)),
                    "detail": f"candidate={cid} strain_kcal_mol={strain} falsified_codes={sorted(codes)}",
                }
            )

    for rej in bundle.get("rejected_l0_candidates") or []:
        if not isinstance(rej, Mapping):
            continue
        tid = str(rej.get("campaign_id") or default_task_id)
        cid = str(rej.get("candidate_id") or "candidate")
        reasons = list(rej.get("l0_rejection_reasons") or [])
        findings.append(
            {
                "task_id": tid,
                "candidate_id": cid,
                "type": "NONCONVERGED_ALCHEMICAL_SAMPLING",
                "category": "tool_failure_regime",
                "severity": float(weights.get("NONCONVERGED_ALCHEMICAL_SAMPLING", 0.85)),
                "detail": f"candidate={cid} rejected_at_l0={reasons}",
            }
        )

    return findings


# ---------------------------------------------------------------------------
# 2. L1 Cross-Campaign Physics Wiki Distillation & Autonomous Playbook Proposer
# ---------------------------------------------------------------------------


def _candidate_ref(cand: Mapping[str, Any]) -> str:
    cid = str(cand.get("campaign_id") or "").strip()
    pid = str(cand.get("candidate_id") or "").strip()
    return f"{cid}:{pid}" if cid else pid


def _build_l1_prism_wiki_entry(
    entry_id: str,
    supporting: Sequence[Mapping[str, Any]],
    evidence_refs: list[str],
) -> PhysicsWikiEntry:
    rmsds = [
        float(c["prism_measured"]["md_ligand_rmsd_angstrom"])
        for c in supporting
        if _to_finite_float((c.get("prism_measured") or {}).get("md_ligand_rmsd_angstrom")) is not None
    ]
    ddgs = [
        float(c["prism_measured"]["fep_ddg_kcal_mol"])
        for c in supporting
        if _to_finite_float((c.get("prism_measured") or {}).get("fep_ddg_kcal_mol")) is not None
    ]
    strains = [
        float(c["upstream_predicted"]["strain_kcal_mol"])
        for c in supporting
        if _to_finite_float((c.get("upstream_predicted") or {}).get("strain_kcal_mol")) is not None
    ]
    scores = [
        float(
            (c.get("upstream_predicted") or {}).get(
                "score", (c.get("upstream_predicted") or {}).get("docking_score")
            )
        )
        for c in supporting
        if _to_finite_float(
            (c.get("upstream_predicted") or {}).get(
                "score", (c.get("upstream_predicted") or {}).get("docking_score")
            )
        )
        is not None
    ]

    if entry_id == "pw_prism_kinetic_trap_unbinding":
        rmsd_desc = f"up to {max(rmsds):.2f} A" if rmsds else "> 3.5 A (or < 0.8 A with < 0.30 occupancy)"
        return PhysicsWikiEntry(
            entry_id=entry_id,
            category="falsified_boundary",
            physical_premise=(
                "Static 3D docking and co-folding pose scores assume local energy minima persist "
                "under explicit-solvent 300 K thermal fluctuations."
            ),
            failure_boundary=(
                f"Static poses lacking buried polar/steric anchor conservation unbind ({rmsd_desc}) "
                "or collapse contact occupancy (< 0.30) during explicit-solvent MD equilibration."
            ),
            counterexample_pattern=(
                "Favorable upstream docking score (< -7.0 kcal/mol) paired with converged "
                "md_ligand_rmsd_angstrom > 3.5 A or md_contact_occupancy < 0.30."
            ),
            compiled_guidance=(
                "Use `md-complex` contact recall (<0.80) to escalate poses to MD; "
                "never hard-veto a top L2 lead on static contacts without MD."
            ),
            evidence_refs=evidence_refs,
        )

    if entry_id == "pw_prism_desolvation_ddg_inversion":
        sc_desc = f"{min(scores):.2f} kcal/mol" if scores else "< -7.0 kcal/mol"
        ddg_desc = f"+{max(ddgs):.2f} kcal/mol" if ddgs else "> +1.5 kcal/mol"
        return PhysicsWikiEntry(
            entry_id=entry_id,
            category="falsified_boundary",
            physical_premise=(
                "Empirical docking scoring functions omit explicit receptor-pocket water "
                "displacement cost and ligand desolvation free energy."
            ),
            failure_boundary=(
                f"Over-lipophilic or poorly desolvated candidates with strong static scores "
                f"(down to {sc_desc}) invert to unfavorable alchemical binding ({ddg_desc})."
            ),
            counterexample_pattern=(
                "Favorable upstream docking score paired with converged fep_ddg_kcal_mol > +1.5 kcal/mol "
                "or fep_dg_kcal_mol > 0.0 kcal/mol."
            ),
            compiled_guidance=(
                "Use `md-chem profile` (cLogP/TPSA) as a soft tie-breaker among L2 leads, "
                "not a rigid cutoff; confirm top leads with MD/RBFE."
            ),
            evidence_refs=evidence_refs,
        )

    if entry_id == "pw_prism_conformational_strain_ceiling":
        min_st = f"{min(strains):.2f}" if strains else "4.50"
        return PhysicsWikiEntry(
            entry_id=entry_id,
            category="conservation_redline",
            physical_premise=(
                "Bound ligand bioactive conformers pay internal torsional and steric strain "
                "directly out of net binding free energy."
            ),
            failure_boundary=(
                f"Poses with internal strain_kcal_mol >= {min_st} kcal/mol relax out of the binding "
                "mode during unrestrained MD/FEP, causing pose collapse or positive ddG."
            ),
            counterexample_pattern=(
                "strain_kcal_mol >= 4.5 kcal/mol paired with pose unbinding or unfavorable FEP ddG."
            ),
            compiled_guidance=(
                "Treat high docked strain (vs series median) as an MD-escalation flag; "
                "never hard-veto a top L2 lead on a fixed strain cutoff."
            ),
            evidence_refs=evidence_refs,
        )

    if entry_id == "pw_prism_microstate_pka_boundary":
        return PhysicsWikiEntry(
            entry_id=entry_id,
            category="falsified_boundary",
            physical_premise=(
                "Fixed-charge MD and alchemical topologies depend on physiological pH 7.4 "
                "explicit-hydrogen protonation and tautomer state assignment."
            ),
            failure_boundary=(
                "Misassigned ionizable microstates lose persistent salt-bridge/H-bond occupancy "
                "(< 0.20) in explicit solvent and trigger premise retirement."
            ),
            counterexample_pattern=(
                "Retired protonation_state_id premise with collapsed md_hbond_occupancy < 0.20 "
                "and falsified pose hypothesis."
            ),
            compiled_guidance=(
                "Enumerate explicit-H pH 7.4 protonation microstates upfront and exclude retired "
                "protonation_state_id premises prior to force-field parameterization."
            ),
            evidence_refs=evidence_refs,
        )

    return PhysicsWikiEntry(
        entry_id="pw_prism_alchemical_overlap_redline",
        category="tool_failure_regime",
        physical_premise=(
            "Alchemical MBAR/BAR variance requires contiguous phase-space overlap across "
            "neighbouring lambda windows and low forward-backward cycle hysteresis."
        ),
        failure_boundary=(
            "Borderline phase_space_overlap (0.03..0.08) or hysteresis (1.0..1.5 kcal/mol) "
            "inflates ddG statistical uncertainty (>= 0.75 kcal/mol) on large scaffold jumps."
        ),
        counterexample_pattern=(
            "0.03 <= phase_space_overlap < 0.08 or fep_hysteresis_kcal_mol >= 1.0 kcal/mol."
        ),
        compiled_guidance=(
            "Treat RBFE edges with overlap 0.03..0.08 or hysteresis >0.8 kcal/mol as uncertain; "
            "never hard-override strong L2 consensus."
        ),
        evidence_refs=evidence_refs,
    )


def distill_prism_to_physics_wiki(
    bundle: Mapping[str, Any],
    wiki: dict[str, Any],
    *,
    min_support: int = 2,
) -> dict[str, Any]:
    """L1 cross-instance distillation: write recurring L0-converged physical mechanisms into physics_wiki.json."""
    if min_support < 1:
        raise ValueError(f"min_support must be >= 1, got {min_support}")

    admitted = [
        c
        for c in (bundle.get("admitted_candidates") or bundle.get("candidates") or [])
        if isinstance(c, Mapping)
        and c.get("physically_viable") is not None
        and bool(c.get("protocol_converged"))
        and bool(c.get("l0_passed", True))
    ]

    buckets: dict[str, list[Mapping[str, Any]]] = {
        "pw_prism_kinetic_trap_unbinding": [],
        "pw_prism_desolvation_ddg_inversion": [],
        "pw_prism_conformational_strain_ceiling": [],
        "pw_prism_microstate_pka_boundary": [],
        "pw_prism_alchemical_overlap_redline": [],
    }

    for cand in admitted:
        codes = set(cand.get("falsification_codes") or ())
        p_meas = cand.get("prism_measured") if isinstance(cand.get("prism_measured"), Mapping) else {}
        u_pred = cand.get("upstream_predicted") if isinstance(cand.get("upstream_predicted"), Mapping) else {}
        viable = bool(cand.get("physically_viable"))

        rmsd = _to_finite_float(p_meas.get("md_ligand_rmsd_angstrom"))
        occ = _to_finite_float(p_meas.get("md_contact_occupancy"))
        ddg = _to_finite_float(p_meas.get("fep_ddg_kcal_mol"))
        dg = _to_finite_float(p_meas.get("fep_dg_kcal_mol"))
        strain = _to_finite_float(u_pred.get("strain_kcal_mol"))
        ov = _to_finite_float(p_meas.get("phase_space_overlap"))
        hyst = _to_finite_float(p_meas.get("fep_hysteresis_kcal_mol"))
        ddg_unc = _to_finite_float(p_meas.get("fep_ddg_uncertainty"))

        if not viable:
            if (
                codes & {"KINETIC_TRAP_RISK", "POSE_UNBINDING_RMSD"}
                or (rmsd is not None and rmsd > POSE_UNBINDING_RMSD_A)
                or (rmsd is not None and occ is not None and rmsd < KINETIC_TRAP_RMSD_A and occ < KINETIC_TRAP_OCCUPANCY)
            ):
                buckets["pw_prism_kinetic_trap_unbinding"].append(cand)

            if (
                codes & {"UNFAVORABLE_FEP_DDG", "UNFAVORABLE_FEP_DG"}
                or (ddg is not None and ddg > UNFAVORABLE_FEP_DDG_KCAL_MOL)
                or (dg is not None and dg > UNFAVORABLE_FEP_DG_KCAL_MOL)
            ):
                buckets["pw_prism_desolvation_ddg_inversion"].append(cand)

            if "HIGH_CONFORMATIONAL_STRAIN" in codes or (
                strain is not None and strain >= STRAIN_CEILING_KCAL_MOL
            ):
                buckets["pw_prism_conformational_strain_ceiling"].append(cand)

            if "PROTONATION_MICROSTATE_MISMATCH" in codes or bool(
                cand.get("retired_protonation_state")
            ):
                buckets["pw_prism_microstate_pka_boundary"].append(cand)

        if (
            (ov is not None and MIN_PHASE_SPACE_OVERLAP <= ov < 0.08)
            or (hyst is not None and 1.0 <= hyst <= FEP_HYSTERESIS_MAX_KCAL_MOL)
            or (ddg_unc is not None and ddg_unc >= 0.75)
        ):
            buckets["pw_prism_alchemical_overlap_redline"].append(cand)

    existing_by_id: dict[str, PhysicsWikiEntry] = {}
    ordered_ids: list[str] = []
    for raw_e in wiki.get("entries") or []:
        if isinstance(raw_e, Mapping):
            parsed = PhysicsWikiEntry.from_dict(raw_e)
            existing_by_id[parsed.entry_id] = parsed
            ordered_ids.append(parsed.entry_id)

    distilled_ids: list[str] = []
    distilled_entries: list[dict[str, Any]] = []
    deferred_singletons: list[dict[str, Any]] = []

    for entry_id, matched in buckets.items():
        if not matched:
            continue
        refs = list(dict.fromkeys(_candidate_ref(c) for c in matched))
        support = len(refs)
        if support < min_support:
            deferred_singletons.append(
                {
                    "entry_id": entry_id,
                    "support": support,
                    "min_support": min_support,
                    "evidence_refs": refs,
                }
            )
            continue

        new_entry = _build_l1_prism_wiki_entry(entry_id, matched, refs)
        if entry_id in existing_by_id:
            cur = existing_by_id[entry_id]
            cur.failure_boundary = new_entry.failure_boundary
            cur.counterexample_pattern = new_entry.counterexample_pattern
            cur.compiled_guidance = new_entry.compiled_guidance
            cur.evidence_refs = list(dict.fromkeys(cur.evidence_refs + refs))
            merged_dict = cur.to_dict()
        else:
            existing_by_id[entry_id] = new_entry
            ordered_ids.append(entry_id)
            merged_dict = new_entry.to_dict()

        distilled_ids.append(entry_id)
        distilled_entries.append(merged_dict)

    wiki["schema"] = PHYSICS_WIKI_SCHEMA
    wiki.setdefault("pack_id", str(wiki.get("pack_id") or ""))
    wiki["entries"] = [existing_by_id[eid].to_dict() for eid in ordered_ids]
    wiki["updated_utc"] = _utc_now_iso()

    return {
        "ok": True,
        "min_support": min_support,
        "admitted_candidate_count": len(admitted),
        "rejected_l0_count": len(bundle.get("rejected_l0_candidates") or []),
        "distilled_entry_ids": distilled_ids,
        "distilled_entries": distilled_entries,
        "deferred_singletons": deferred_singletons,
        "wiki_entry_count": len(wiki["entries"]),
    }


def _infer_probe_for_guidance(guidance: str, playbook: DomainPlaybook) -> dict[str, Any] | None:
    patterns: list[str] = []
    low = guidance.lower()
    for cmd in (
        "md-complex interactions",
        "md-complex counterexamples",
        "md-complex diff",
        "md-chem profile",
        "md-chem funnel",
        "md-chem scorecard",
        "md-chem mmp",
        "md-fragment screen",
        "md-pocket cavity",
        "md-sar validate",
    ):
        if cmd in low:
            patterns.append(cmd)
    if not patterns:
        for b in playbook.bullets:
            probe = b.coverage_probe or {}
            for p in probe.get("patterns") or ():
                ps = str(p).strip()
                if ps.startswith("md-") and ps not in patterns:
                    patterns.append(ps)
                    break
            if patterns:
                break
    if not patterns:
        return None
    return {"kind": "event_cmd", "patterns": patterns[:2], "min_calls": 1}


def _casebook_rejects_entry(
    entry_id: str,
    proposed_bullet_id: str,
    pack_id: str,
    casebook_cases: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    eid_low = entry_id.lower()
    bid_low = proposed_bullet_id.lower()
    for case in casebook_cases:
        if not isinstance(case, Mapping):
            continue
        if str(case.get("verdict") or "").strip().upper() != "REJECT":
            continue
        c_pack = str(case.get("pack_id") or "").strip()
        if c_pack and c_pack != pack_id:
            continue
        p_cls = str(case.get("problem_class") or "").strip().lower()
        hyp = str(case.get("hypothesis") or "").strip().lower()
        mut_blob = json.dumps(case.get("mutation_summary") or {}, sort_keys=True).lower()
        if (
            p_cls == eid_low
            or eid_low in p_cls
            or eid_low in mut_blob
            or bid_low in mut_blob
            or eid_low in hyp
        ):
            return {
                "entry_id": entry_id,
                "case_id": str(case.get("case_id") or ""),
                "problem_class": str(case.get("problem_class") or ""),
                "falsification_lesson": str(case.get("falsification_lesson") or ""),
            }
    return None


def synthesize_autonomous_playbook_deltas(
    playbook: DomainPlaybook | Mapping[str, Any],
    wiki: Mapping[str, Any],
    *,
    target_entry_ids: Sequence[str] | None = None,
    casebook_cases: Sequence[Mapping[str, Any]] = (),
    max_edits: int = 2,
    forbidden_terms: Sequence[str] = (),
    max_skill_lines: int = 60,
    pack_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Autonomous Meta-Optimizer (Skill-Infinity / EvoSkill v2): propose VerMem-verified delta ops."""
    pb = (
        playbook
        if isinstance(playbook, DomainPlaybook)
        else DomainPlaybook.from_dict(dict(playbook))
    )
    eff_max_edits = max(0, int(max_edits))
    eff_forbidden = _default_forbidden_terms(forbidden_terms)
    if isinstance(pb.reflector_rules, Mapping):
        rule_terms = pb.reflector_rules.get("forbidden_terms") or ()
        if isinstance(rule_terms, (list, tuple)):
            eff_forbidden = list(
                dict.fromkeys([*eff_forbidden, *(str(t).strip() for t in rule_terms if str(t).strip())])
            )

    covered_refs = {ref for b in pb.bullets for ref in b.knowledge_refs}
    wanted_set = (
        {str(x).strip() for x in target_entry_ids if str(x).strip()}
        if target_entry_ids is not None
        else None
    )

    uncovered_entries: list[PhysicsWikiEntry] = []
    for raw_e in wiki.get("entries") or []:
        if not isinstance(raw_e, Mapping):
            continue
        entry = PhysicsWikiEntry.from_dict(raw_e)
        if entry.entry_id in covered_refs:
            continue
        if wanted_set is not None and entry.entry_id not in wanted_set:
            continue
        uncovered_entries.append(entry)

    # Prioritize PRISM physical entries first
    uncovered_entries.sort(key=lambda e: (0 if e.entry_id.startswith("pw_prism_") else 1, e.entry_id))

    existing_ids = set(pb.by_id())
    current_skill_lines = len(render_skill_from_playbook(pb).splitlines())
    tight_line_budget = current_skill_lines >= max_skill_lines - 1

    delta_ops: list[dict[str, Any]] = []
    targeted_ids: list[str] = []
    skipped_by_casebook: list[dict[str, Any]] = []
    structural_used = 0

    prunable_existing = [
        b
        for b in pb.bullets
        if b.net_credit <= 0 and (b.pool == "exploration" or b.harmful > b.helpful)
    ]

    for entry in uncovered_entries:
        if structural_used >= eff_max_edits:
            break
        short_slug = _slugify(entry.entry_id.removeprefix("pw_"))[:28]
        base_bid = f"pr_{short_slug}"
        bid = base_bid
        suffix = 2
        while bid in existing_ids:
            bid = f"{base_bid}_{suffix}"
            suffix += 1

        cb_block = _casebook_rejects_entry(entry.entry_id, bid, pb.pack_id, casebook_cases)
        if cb_block is not None:
            skipped_by_casebook.append(cb_block)
            continue

        clean_guidance = " ".join(entry.compiled_guidance.splitlines()).strip()
        for bad_term in eff_forbidden:
            if bad_term and bad_term.lower() in clean_guidance.lower():
                clean_guidance = re.sub(re.escape(bad_term), "oracle", clean_guidance, flags=re.IGNORECASE)
        bullet_text = f"**Physics boundary (`{short_slug}`)**: {clean_guidance}"
        if len(bullet_text) > 210:
            bullet_text = bullet_text[:207].rstrip() + "..."

        if tight_line_budget and prunable_existing and (structural_used + 2 <= eff_max_edits):
            victim = prunable_existing.pop(0)
            delta_ops.append(
                {
                    "op": "PRUNE",
                    "id": victim.id,
                    "reason": "NEUTRAL_OR_NEGATIVE_CREDIT_LINE_BUDGET_RECLAIM",
                }
            )
            existing_ids.discard(victim.id)
            structural_used += 1

        if current_skill_lines > max_skill_lines and pb.bullets:
            # Playbook already exceeds skill budget; patch lowest-credit exploitation bullet to compact it
            exp_bullets = sorted(
                (b for b in pb.bullets if b.pool == "exploitation" and b.section == "principle"),
                key=lambda b: (b.net_credit, len(b.text)),
            )
            if exp_bullets:
                target_b = exp_bullets[0]
                merged_refs = list(dict.fromkeys([*target_b.knowledge_refs, entry.entry_id]))
                delta_ops.append(
                    {
                        "op": "PATCH",
                        "id": target_b.id,
                        "text": bullet_text,
                        "knowledge_refs": merged_refs,
                        "evidence": list(entry.evidence_refs[:4]),
                    }
                )
                targeted_ids.append(entry.entry_id)
                structural_used += 1
                continue

        add_op: dict[str, Any] = {
            "op": "ADD",
            "id": bid,
            "section": "principle",
            "pool": "exploration",
            "text": bullet_text,
            "knowledge_refs": [entry.entry_id],
            "evidence": list(entry.evidence_refs[:4]),
        }
        probe = _infer_probe_for_guidance(clean_guidance, pb)
        if probe is not None:
            add_op["coverage_probe"] = probe

        delta_ops.append(add_op)
        existing_ids.add(bid)
        targeted_ids.append(entry.entry_id)
        structural_used += 1

    verification = verify_playbook_delta(
        pb,
        delta_ops,
        forbidden_terms=eff_forbidden,
        max_skill_lines=max_skill_lines,
        wiki=wiki,
        pack_dir=pack_dir,
    )

    return {
        "ok": bool(verification["ok"]),
        "schema": AUTONOMOUS_DELTA_SCHEMA,
        "pack_id": pb.pack_id,
        "base_variant_id": pb.variant_id,
        "max_edits": eff_max_edits,
        "covered_entry_ids": sorted(covered_refs),
        "targeted_entry_ids": targeted_ids,
        "skipped_by_casebook": skipped_by_casebook,
        "delta_ops": delta_ops,
        "verification": verification,
    }


# ---------------------------------------------------------------------------
# 3. L2 Conformal 3-Zone Router Calibration & SciToolAgent-Evo UCB Rewards
# ---------------------------------------------------------------------------


def _average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * len(values)
    i = 0
    n = len(values)
    while i < n:
        j = i
        while j + 1 < n and abs(indexed[j + 1][1] - indexed[i][1]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _spearman_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mean_x = sum(rx) / len(rx)
    mean_y = sum(ry) / len(ry)
    num = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry, strict=True))
    den_x = sum((a - mean_x) ** 2 for a in rx)
    den_y = sum((b - mean_y) ** 2 for b in ry)
    if den_x <= 1e-12 or den_y <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / math.sqrt(den_x * den_y)))


def _conformal_quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    level = min(1.0, max(0.0, math.ceil((n + 1) * q) / n))
    idx = min(n - 1, max(0, int(math.ceil(level * n)) - 1))
    return ordered[idx]


def _router_candidates(bundle: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [
        c
        for c in bundle.get("admitted_candidates", bundle.get("candidates")) or []
        if isinstance(c, Mapping)
        and isinstance(c.get("physically_viable"), bool)
        and c.get("protocol_converged") is True
        and c.get("l0_passed", True) is True
    ]


def calibrate_uncertainty_router_from_physics(
    bundle: Mapping[str, Any],
    *,
    score_key: str = "score",
    higher_is_better: bool = False,
    target_false_accept_rate: float = 0.10,
    min_pairs: int = 3,
    alpha: float = 0.10,
    validation_bundle: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit a router proposal; only a separate, disjoint validation set can activate it."""
    if not (0.0 <= float(target_false_accept_rate) < 1.0):
        raise ValueError("target_false_accept_rate must be in [0.0, 1.0)")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha must be in (0.0, 1.0)")

    if min_pairs < 1:
        raise ValueError("min_pairs must be positive")
    admitted = _router_candidates(bundle)

    # Select ONE homogeneous physical unit axis for rank concordance & residual standardization
    # so kcal/mol binding free energies and Angstrom MD RMSDs are NEVER mixed in one vector.
    # Pure PRISM physical measurements (alchemical FEP free energies, explicit-solvent MD) take
    # strict precedence over external experimental labels.
    metric_priority = (
        "fep_dg_kcal_mol",
        "fep_ddg_kcal_mol",
        "md_ligand_rmsd_angstrom",
        "exp_dg_kcal_mol",
    )
    metric_counts = {
        m: sum(
            1
            for c in admitted
            if _to_finite_float((c.get("prism_measured") or {}).get(m)) is not None
        )
        for m in metric_priority
    }
    eligible_metrics = [m for m in metric_priority if metric_counts[m] >= min_pairs]
    if eligible_metrics:
        # Prefer highest-fidelity thermodynamic free energy whenever >= min_pairs exist;
        # fall back to maximum coverage among remaining homogeneous metrics.
        if "fep_dg_kcal_mol" in eligible_metrics:
            chosen_phys_metric = "fep_dg_kcal_mol"
        elif "fep_ddg_kcal_mol" in eligible_metrics:
            chosen_phys_metric = "fep_ddg_kcal_mol"
        else:
            chosen_phys_metric = max(
                eligible_metrics,
                key=lambda m: (metric_counts[m], -metric_priority.index(m)),
            )
    else:
        chosen_phys_metric = "fep_ddg_kcal_mol"

    # L2 Multi-Engine Reliability Learning: compute empirical per-engine Spearman rank
    # concordance strictly on the highest-fidelity homogeneous PRISM physical axis BEFORE
    # conformal residual calibration. When L0-clean pairwise RBFE edges carry per-engine score
    # deltas (`delta_<engine_key>`), calibrate engine reliability directly against pairwise
    # alchemical `fep_ddg_kcal_mol` (B - A) without mixing absolute vs relative score scales.
    engine_specs = (
        ("gnina_cnn_affinity", True, -1.364),   # higher affinity -> more negative kcal/mol
        ("unidock_score", False, 1.0),          # lower kcal/mol is better
        ("gnina_vina_score", False, 1.0),       # lower kcal/mol is better
    )
    engine_kcal_scales = {k: scale for k, _higher, scale in engine_specs}
    engine_rhos: dict[str, float] = {}
    engine_cal_metric = chosen_phys_metric
    engine_cal_pairs = 0

    pairwise_engine_rhos: dict[str, float] = {}
    pairwise_counts: list[int] = []
    for eng_key, eng_higher, _scale in engine_specs:
        delta_key = f"delta_{eng_key}"
        eng_x: list[float] = []
        eng_y: list[float] = []
        for cand in admitted:
            u_pred = cand.get("upstream_predicted") if isinstance(cand.get("upstream_predicted"), Mapping) else {}
            p_meas = cand.get("prism_measured") if isinstance(cand.get("prism_measured"), Mapping) else {}
            dv = _to_finite_float(u_pred.get(delta_key))
            ddg = _to_finite_float(p_meas.get("fep_ddg_kcal_mol"))
            if dv is not None and ddg is not None:
                eng_x.append(dv if eng_higher else -dv)
                eng_y.append(-ddg)
        if len(eng_x) >= min_pairs:
            pairwise_engine_rhos[eng_key] = round(_spearman_correlation(eng_x, eng_y), 4)
            pairwise_counts.append(len(eng_x))

    if pairwise_engine_rhos:
        engine_rhos = pairwise_engine_rhos
        engine_cal_metric = "fep_ddg_kcal_mol_pairwise"
        engine_cal_pairs = max(pairwise_counts)
    else:
        for eng_key, eng_higher, _scale in engine_specs:
            eng_x = []
            eng_y = []
            for cand in admitted:
                u_pred = cand.get("upstream_predicted") if isinstance(cand.get("upstream_predicted"), Mapping) else {}
                p_meas = cand.get("prism_measured") if isinstance(cand.get("prism_measured"), Mapping) else {}
                ev = _to_finite_float(u_pred.get(eng_key))
                tv = _to_finite_float(p_meas.get(chosen_phys_metric))
                if ev is not None and tv is not None:
                    eng_x.append(ev if eng_higher else -ev)
                    eng_y.append(-tv)
            if len(eng_x) >= min_pairs:
                engine_rhos[eng_key] = round(_spearman_correlation(eng_x, eng_y), 4)
                engine_cal_pairs = max(engine_cal_pairs, len(eng_x))

    engine_weights: dict[str, float] = {}
    if engine_rhos:
        # Non-negative reliability weighting with mild Bayesian shrinkage strictly across
        # positively correlated engines (r > 0); anti-correlated engines (r <= 0) receive 0.0
        # so broken scorers are eliminated while valid multi-engine diversity is preserved.
        prior_strength = 0.015
        pos_rhos = {k: r for k, r in engine_rhos.items() if r > 0.0}
        if pos_rhos:
            raw_w = {
                k: ((r**2 + prior_strength) if r > 0.0 else 0.0)
                for k, r in engine_rhos.items()
            }
            tot_w = sum(raw_w.values())
            engine_weights = {k: round(w / tot_w, 4) for k, w in raw_w.items()}
        else:
            # All engines weak/negative -> fall back to uniform
            u_w = round(1.0 / len(engine_rhos), 4)
            engine_weights = {k: u_w for k in engine_rhos}

    # Select one score axis before fitting. Never renormalize a partial vector or
    # substitute an unrelated fallback for a missing member of a weighted panel.
    weights = {k: engine_weights[k] for k in sorted(engine_weights) if engine_weights[k] > 0}
    predictions = [
        c["upstream_predicted"] if isinstance(c.get("upstream_predicted"), Mapping) else {}
        for c in admitted
    ]
    weighted = not higher_is_better and any(k in p for k in weights for p in predictions)
    raw_key = next(
        (
            k for k in (score_key, "docking_score", "score", "affinity")
            if any(_to_finite_float(p.get(k)) is not None for p in predictions)
        ),
        score_key,
    )

    def _prediction(pred: Mapping[str, Any]) -> tuple[float, float] | None:
        if weighted:
            total = 0.0
            for key, weight in weights.items():
                val = _to_finite_float(pred.get(key))
                if val is None:
                    return None
                total += weight * (val * engine_kcal_scales[key])
            score = total / sum(weights.values())
        else:
            score = _to_finite_float(pred.get(raw_key))
            if score is None:
                return None
        err = _to_finite_float(pred.get(f"{score_key}_uncertainty", pred.get("uncertainty")))
        return score, max(0.0, err or 0.0)

    pairs: list[dict[str, Any]] = []
    for cand, u_pred in zip(admitted, predictions, strict=True):
        prediction = _prediction(u_pred)
        if prediction is None:
            continue
        up_score, up_err = prediction
        raw_score = _to_finite_float(u_pred.get(raw_key))
        p_meas = cand.get("prism_measured") or {}

        phys_val = _to_finite_float(p_meas.get(chosen_phys_metric))
        phys_same_unit = phys_val is not None
        if phys_val is None:
            for alt_m in metric_priority:
                phys_val = _to_finite_float(p_meas.get(alt_m))
                if phys_val is not None:
                    break
        if phys_val is None:
            continue

        pairs.append(
            {
                "candidate_id": str(cand.get("candidate_id") or ""),
                "campaign_id": str(cand.get("campaign_id") or ""),
                "upstream_score": up_score,
                "raw_upstream_score": raw_score if raw_score is not None else up_score,
                "score_reweighted": weighted,
                "upstream_err": up_err,
                "physically_viable": bool(cand.get("physically_viable")),
                "physical_metric": phys_val,
                "phys_same_unit": phys_same_unit,
            }
        )

    if len(pairs) < min_pairs:
        return {
            "schema": ROUTER_CALIBRATION_SCHEMA,
            "ok": False,
            "calibrated": False,
            "reason": f"INSUFFICIENT_CONVERGED_PAIRS:{len(pairs)}<{min_pairs}",
            "score_key": score_key,
            "higher_is_better": bool(higher_is_better),
            "pair_count": len(pairs),
            "min_pairs": min_pairs,
        }

    z_val = NormalDist().inv_cdf(1.0 - float(alpha) / 2.0)

    # Convert both axes to higher-is-more-favorable for homogeneous-unit rank & conformal residuals
    homo_pairs = [p for p in pairs if p["phys_same_unit"]]
    rank_pairs = homo_pairs if len(homo_pairs) >= min_pairs else pairs
    raw_up_fav_rank = [p["raw_upstream_score"] if higher_is_better else -p["raw_upstream_score"] for p in rank_pairs]
    up_fav_rank = [p["upstream_score"] if higher_is_better else -p["upstream_score"] for p in rank_pairs]
    phys_fav_rank = [-p["physical_metric"] for p in rank_pairs]
    raw_rho = _spearman_correlation(raw_up_fav_rank, phys_fav_rank)
    rho = _spearman_correlation(up_fav_rank, phys_fav_rank)
    reweighted_applied = any(p["score_reweighted"] for p in pairs)

    # When pairwise RBFE edges calibrated engine_weights, compute raw_rho & reweighted rho
    # strictly in homogeneous pairwise delta units (delta_engine vs fep_ddg_kcal_mol) so
    # single-ligand absolute docking scores are never correlated against relative ddG deltas.
    if engine_cal_metric == "fep_ddg_kcal_mol_pairwise" and chosen_phys_metric == "fep_ddg_kcal_mol":
        pw_raw_x: list[float] = []
        pw_wt_x: list[float] = []
        pw_y: list[float] = []
        for cand in admitted:
            u_pred = cand.get("upstream_predicted") if isinstance(cand.get("upstream_predicted"), Mapping) else {}
            p_meas = cand.get("prism_measured") if isinstance(cand.get("prism_measured"), Mapping) else {}
            ddg = _to_finite_float(p_meas.get("fep_ddg_kcal_mol"))
            if ddg is None:
                continue
            unif_vals = []
            w_sum = 0.0
            w_used = 0.0
            for ek, _eh, escale in engine_specs:
                dv = _to_finite_float(u_pred.get(f"delta_{ek}"))
                if dv is not None:
                    scaled = dv * escale
                    unif_vals.append(scaled)
                    ew = float(engine_weights.get(ek, 0.0))
                    if ew > 0.0:
                        w_sum += ew * scaled
                        w_used += ew
            if unif_vals and w_used > 0.0:
                raw_delta = _to_finite_float(u_pred.get("delta_score"))
                if raw_delta is None:
                    raw_delta = sum(unif_vals) / len(unif_vals)
                pw_raw_x.append(-raw_delta)
                pw_wt_x.append(-(w_sum / w_used))
                pw_y.append(-ddg)
        if len(pw_y) >= min_pairs:
            raw_rho = _spearman_correlation(pw_raw_x, pw_y)
            rho = _spearman_correlation(pw_wt_x, pw_y)

    up_fav = [p["upstream_score"] if higher_is_better else -p["upstream_score"] for p in pairs]

    ranked_by_up = sorted(
        zip(up_fav, pairs, strict=True),
        key=lambda item: (-item[0], item[1]["candidate_id"], item[1]["campaign_id"]),
    )
    top_half = [p for _, p in ranked_by_up[: max(1, math.ceil(len(pairs) / 2))]]
    top_half_fpr = sum(1 for p in top_half if not p["physically_viable"]) / len(top_half)

    mean_u = math.fsum(up_fav_rank) / len(up_fav_rank)
    mean_p = math.fsum(phys_fav_rank) / len(phys_fav_rank)
    std_u = math.sqrt(math.fsum((x - mean_u) ** 2 for x in up_fav_rank) / len(up_fav_rank))
    std_p = math.sqrt(math.fsum((y - mean_p) ** 2 for y in phys_fav_rank) / len(phys_fav_rank))

    viable_favs = [
        (p["upstream_score"] if higher_is_better else -p["upstream_score"])
        for p in pairs
        if p["physically_viable"]
    ]
    viable_ref_fav = float(median(viable_favs)) if viable_favs else mean_u

    score_residuals: list[float] = []
    std_residuals: list[float] = []
    for u_f, p_f, item in zip(up_fav_rank, phys_fav_rank, rank_pairs, strict=True):
        if std_u > 1e-9 and std_p > 1e-9:
            expected_u_f = mean_u + std_u * ((p_f - mean_p) / std_p)
            res = abs(u_f - expected_u_f)
        else:
            res = abs(u_f - viable_ref_fav)
        if not item["physically_viable"] and u_f > viable_ref_fav:
            # Deceptive drifter penetrated deeper than viable baseline
            res = max(res, u_f - viable_ref_fav)
        score_residuals.append(res)
        denom_sigma = max(item["upstream_err"], 0.05 * max(std_u, 1.0), 1e-3)
        std_residuals.append(res / denom_sigma)

    q_level = 1.0 - float(target_false_accept_rate)
    conformal_err_radius = _conformal_quantile(score_residuals, q_level)
    empirical_sigma_floor = round(max(1e-4, conformal_err_radius / z_val), 4)
    raw_inflation = _conformal_quantile(std_residuals, q_level) / z_val
    inflation_factor = round(max(1.0, raw_inflation), 4)

    low_corr_widening = rho < 0.25
    all_scores = [p["upstream_score"] for p in pairs]
    score_span = max(max(all_scores) - min(all_scores), 1e-3)
    widen_buffer = (
        max(0.35 * empirical_sigma_floor, 0.20 * score_span) if low_corr_widening else 0.0
    )

    falsified = [p for p in pairs if not p["physically_viable"]]
    viable = [p for p in pairs if p["physically_viable"]]

    # Orient both directions to lower-is-better. MolCat uses the published four-place
    # center/error and six-place z; the analytic bridge retains full center/error/z.
    sign = -1 if higher_is_better else 1
    z = round(z_val, 6)
    rate = Decimal(str(float(target_false_accept_rate)))

    def _pass_bounds(score: float, err: float) -> tuple[float, float]:
        effective = max(err * inflation_factor, empirical_sigma_floor)
        native = round(sign * score, 4) + z * round(effective, 4)
        analytic = sign * score + z_val * effective
        return native, analytic

    false_bounds = [_pass_bounds(p["upstream_score"], p["upstream_err"]) for p in falsified]
    viable_bounds = [_pass_bounds(p["upstream_score"], p["upstream_err"]) for p in viable]
    k_allow = int(rate * len(false_bounds))
    if false_bounds:
        ordered = sorted(min(bounds) for bounds in false_bounds)
        # Acceptance is inclusive. The first *disallowed* observation, not the
        # last allowed one, limits the entire tie group on the serialized grid.
        first_excluded = ordered[k_allow]
        ceiling = round(first_excluded, 4)
        if ceiling >= first_excluded:
            ceiling = round(ceiling - 0.0001, 4)
        nominal = (
            ordered[k_allow - 1] if k_allow else ordered[0] - max(0.05, 0.15 * empirical_sigma_floor)
        )
        pass_cut = min(ceiling, round(nominal - widen_buffer, 4))
    else:
        pass_cut = round(median(b[0] for b in viable_bounds) - widen_buffer, 4)

    if viable:
        lows = [
            2 * round(sign * p["upstream_score"], 4) - b[0]
            for p, b in zip(viable, viable_bounds, strict=True)
        ]
        limit = _conformal_quantile(lows, q_level) if len(lows) >= 5 else max(lows)
        fail_cut = max(pass_cut + 0.1 * max(score_span, 0.1), limit + 0.5 * widen_buffer)
    else:
        fail_cut = max(pass_cut, max(sign * s for s in all_scores))

    def _replay(bounds: list[tuple[float, float]]) -> dict[str, Any]:
        n = len(bounds)
        allowed = int(rate * n)
        native = sum(bound <= pass_cut for bound, _ in bounds)
        bridge = sum(bound <= pass_cut for _, bound in bounds)
        return {
            "falsified_count": n,
            "allowed_false_accepts": allowed,
            "false_accepts": native,
            "analytic_false_accepts": bridge,
            "false_accept_rate": native / n if n else None,
            "within_budget": n > 0 and max(native, bridge) <= allowed,
        }

    historical = _replay(false_bounds)

    def _validate() -> dict[str, Any]:
        if false_bounds and not historical["within_budget"]:
            return {"passed": False, "reason": "HISTORICAL_FALSE_ACCEPT_BUDGET_EXCEEDED"}
        if validation_bundle is None:
            return {"passed": False, "reason": "INDEPENDENT_VALIDATION_REQUIRED"}
        held_out = _router_candidates(validation_bundle)
        fit_ids = {str(c.get("candidate_id") or "").strip() for c in admitted}
        ids = [str(c.get("candidate_id") or "").strip() for c in held_out]
        if not all(ids) or "" in fit_ids or fit_ids.intersection(ids) or len(set(ids)) != len(ids):
            return {"passed": False, "reason": "INVALID_OR_OVERLAPPING_VALIDATION_IDS"}
        held_bounds = []
        for c in held_out:
            prediction = _prediction(c.get("upstream_predicted") or {})
            measured = _to_finite_float((c.get("prism_measured") or {}).get(chosen_phys_metric))
            if prediction is None or measured is None:
                return {"passed": False, "reason": "INCOMPLETE_VALIDATION_PAIR"}
            if not c["physically_viable"]:
                held_bounds.append(_pass_bounds(*prediction))
        if len(held_out) < min_pairs or not held_bounds:
            return {"passed": False, "reason": "INSUFFICIENT_VALIDATION_PAIRS"}
        replay = _replay(held_bounds)
        if not replay["within_budget"]:
            replay["reason"] = "VALIDATION_FALSE_ACCEPT_BUDGET_EXCEEDED"
        return {**replay, "pair_count": len(held_out), "passed": replay["within_budget"]}

    validation = _validate()
    return {
        "schema": ROUTER_CALIBRATION_SCHEMA,
        "ok": True,
        "calibrated": validation["passed"],
        "validation": validation,
        "score_key": score_key,
        "raw_score_key": raw_key,
        "higher_is_better": bool(higher_is_better),
        "alpha": float(alpha),
        "z": z,
        "target_false_accept_rate": float(target_false_accept_rate),
        "pair_count": len(pairs),
        "viable_count": len(viable),
        "falsified_count": len(falsified),
        "physical_rank_metric": chosen_phys_metric,
        "raw_spearman_rho": round(raw_rho, 4),
        "spearman_rho": round(rho, 4),
        "score_reweighted_for_calibration": bool(reweighted_applied),
        "top_half_false_positive_rate": round(top_half_fpr, 4),
        "empirical_sigma_floor": empirical_sigma_floor,
        "uncertainty_inflation_factor": inflation_factor,
        "pass_threshold": sign * pass_cut,
        "fail_threshold": round(sign * fail_cut, 4),
        "historical_false_accept_rate": historical["false_accept_rate"],
        "historical_false_accepts": historical["false_accepts"],
        "historical_analytic_false_accepts": historical["analytic_false_accepts"],
        "allowed_false_accepts": k_allow,
        "low_correlation_widening_applied": bool(low_corr_widening),
        "engine_calibration_metric": engine_cal_metric,
        "engine_calibration_pair_count": engine_cal_pairs,
        "engine_spearman_rho": engine_rhos,
        "engine_weights": engine_weights,
        "calibrated_utc": _utc_now_iso(),
    }


def export_physics_ucb_tool_rewards(bundle: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Emit physically verified tool reward records for `recommend_scientific_tools(..., history=...)`."""
    admitted = [
        c
        for c in (bundle.get("admitted_candidates") or bundle.get("candidates") or [])
        if isinstance(c, Mapping)
        and c.get("physically_viable") is not None
        and bool(c.get("protocol_converged"))
        and bool(c.get("l0_passed", True))
    ]

    records: list[dict[str, Any]] = []
    for cand in admitted:
        viable = bool(cand.get("physically_viable"))
        p_meas = cand.get("prism_measured") if isinstance(cand.get("prism_measured"), Mapping) else {}
        if not viable:
            reward = 0.0
        else:
            reward = 0.80
            ddg = _to_finite_float(p_meas.get("fep_ddg_kcal_mol"))
            dg = _to_finite_float(p_meas.get("fep_dg_kcal_mol"))
            rmsd = _to_finite_float(p_meas.get("md_ligand_rmsd_angstrom"))
            if ddg is not None and ddg < 0.0:
                reward += min(0.12, abs(ddg) * 0.04)
            elif dg is not None and dg < 0.0:
                reward += min(0.12, abs(dg) * 0.015)
            if rmsd is not None and rmsd <= 1.6:
                reward += 0.08
            reward = max(0.0, min(1.0, reward))

        seen_tools: set[str] = set()
        for raw_tool in cand.get("producer_tools") or ():
            resolved = _resolve_tool_id(str(raw_tool))
            if resolved is None or resolved in seen_tools:
                continue
            seen_tools.add(resolved)
            records.append(
                {
                    "tool_id": resolved,
                    "tool": resolved,
                    "reward": round(reward, 4),
                    "passed": viable,
                    "physically_verified": True,
                    "candidate_id": str(cand.get("candidate_id") or ""),
                    "campaign_id": str(cand.get("campaign_id") or ""),
                }
            )
    return records


# ---------------------------------------------------------------------------
# 4. L3 PRISM -> RuHarness Critic Co-Evolution & Dynamic Gandalf Anchors
# ---------------------------------------------------------------------------


def _build_upstream_gsr_evidence(
    cand: Mapping[str, Any],
    *,
    strain_metric_key: str,
    include_strain_alias: bool,
) -> dict[str, Any]:
    """Map candidate upstream properties onto GSR evidence keys prior to PRISM evaluation."""
    ev: dict[str, Any] = {
        "ledger_provenance_verified": True,
        "pose_3d_explicit_h_valid": True,
        "fep_hysteresis_kcal_mol": 0.45,
        "phase_space_overlap": 0.24,
        "md_ligand_rmsd_angstrom": 1.05,
        "mw": 382.0,
        "clogp": 2.6,
        "assay_context_conflict": False,
        "independent_source_count": 3,
        "pains_alert": False,
        "contact_recall": 0.92,
        "interaction_jaccard": 0.84,
        "decoy_specificity": 0.92,
        strain_metric_key: 2.1,
        "potency_margin": 0.90,
        "admet_margin": 0.85,
    }
    if include_strain_alias:
        alt_strain_key = (
            "strain_kcal_mol"
            if strain_metric_key == "strain_energy_kcal_mol"
            else "strain_energy_kcal_mol"
        )
        ev[alt_strain_key] = 2.1

    u_pred = cand.get("upstream_predicted") if isinstance(cand.get("upstream_predicted"), Mapping) else {}
    u_flags = cand.get("upstream_flags") if isinstance(cand.get("upstream_flags"), Mapping) else {}

    for flag_k in ("pains_alert", "assay_context_conflict", "pose_3d_explicit_h_valid"):
        if isinstance(u_flags.get(flag_k), bool):
            ev[flag_k] = u_flags[flag_k]

    direct_numeric_keys = (
        "mw",
        "clogp",
        "contact_recall",
        "interaction_jaccard",
        "decoy_specificity",
        "potency_margin",
        "admet_margin",
        "independent_source_count",
    )
    for nk in direct_numeric_keys:
        val = _to_finite_float(u_pred.get(nk))
        if val is not None:
            ev[nk] = val

    strain_val = _to_finite_float(
        u_pred.get("strain_kcal_mol", u_pred.get("strain_energy_kcal_mol"))
    )
    if strain_val is not None:
        ev[strain_metric_key] = strain_val
        if include_strain_alias:
            ev["strain_kcal_mol"] = strain_val
            ev["strain_energy_kcal_mol"] = strain_val

    # Carry any extra custom upstream numeric features that exist across anchors
    for uk, uv in u_pred.items():
        if uk in {"score", "docking_score", "uncertainty", "strain_kcal_mol", "strain_energy_kcal_mol"}:
            continue
        if uk.endswith("_uncertainty"):
            continue
        num = _to_finite_float(uv)
        if num is not None and uk not in ev:
            ev[uk] = num

    if "potency_margin" not in u_pred:
        sc = _to_finite_float(u_pred.get("score", u_pred.get("docking_score")))
        if sc is not None and sc < 0.0:
            ev["potency_margin"] = round(max(0.15, min(2.0, (-sc - 5.5) / 3.0)), 4)

    return ev


def evolve_critic_from_physics(
    bundle: Mapping[str, Any],
    *,
    base_graph: Mapping[str, Any] | None = None,
    anchors: Sequence[Mapping[str, Any]] | None = None,
    max_false_pass_rate: float = 0.05,
    min_true_positive_rate: float = 0.80,
    max_new_anchors: int = 4,
) -> dict[str, Any]:
    """L3 PRISM -> RuHarness critic co-evolution with dynamic physical Gandalf anchor expansion."""
    compiled_base = (
        build_default_scientific_gsr_graph()
        if base_graph is None
        else compile_gsr_graph(dict(base_graph))
    )
    base_anchors = [
        dict(a) for a in (anchors if anchors is not None else DEFAULT_GANDALF_ANCHORS)
    ]

    anchor_ev_keys = {
        str(k)
        for a in base_anchors
        for k in ((a.get("evidence") or {}).keys() if isinstance(a.get("evidence"), Mapping) else ())
    }
    graph_metrics = {
        str(n.get("metric"))
        for n in compiled_base.get("nodes", [])
        if isinstance(n, Mapping) and n.get("metric")
    }
    uses_strain_kcal = "strain_kcal_mol" in anchor_ev_keys or (
        "strain_kcal_mol" in graph_metrics and "strain_energy_kcal_mol" not in anchor_ev_keys
    )
    strain_key = "strain_kcal_mol" if uses_strain_kcal else "strain_energy_kcal_mol"
    include_both_strains = (
        "strain_kcal_mol" in anchor_ev_keys and "strain_energy_kcal_mol" in anchor_ev_keys
    )

    admitted_cands = [
        c
        for c in (bundle.get("admitted_candidates") or bundle.get("candidates") or [])
        if isinstance(c, Mapping)
        and c.get("physically_viable") is not None
        and bool(c.get("protocol_converged"))
        and bool(c.get("l0_passed", True))
    ]

    trajectory_outcomes: list[dict[str, Any]] = []
    cand_with_ev: list[tuple[Mapping[str, Any], dict[str, Any], bool]] = []
    for cand in admitted_cands:
        ev = _build_upstream_gsr_evidence(
            cand,
            strain_metric_key=strain_key,
            include_strain_alias=include_both_strains,
        )
        # Keep only custom keys that don't break Gandalf anchors with missing-metric vetoes
        if anchor_ev_keys:
            ev = {k: v for k, v in ev.items() if k in anchor_ev_keys or k in graph_metrics}
        critic_passed = bool(evaluate_gsr_graph(compiled_base, ev)["passed"])
        viable = bool(cand.get("physically_viable"))
        ep_id = _candidate_ref(cand)
        trajectory_outcomes.append(
            {
                "episode_id": ep_id,
                "evidence": ev,
                "critic_passed": critic_passed,
                "ground_truth_passed": viable,
            }
        )
        cand_with_ev.append((cand, ev, critic_passed))

    ruharness_res = evolve_rubric_ruharness(
        compiled_base,
        trajectory_outcomes,
        anchors=base_anchors,
        max_false_pass_rate=max_false_pass_rate,
        min_true_positive_rate=min_true_positive_rate,
    )

    # If small positive sample produced an over-tight midpoint triggering deadlock_risk on borderline
    # TP anchors, include positive Gandalf anchors as calibration support and re-propose once.
    if (
        not ruharness_res["admitted"]
        and ruharness_res.get("gandalf_eval", {}).get("deadlock_risk") is True
    ):
        augmented_outcomes = list(trajectory_outcomes)
        for idx, anc in enumerate(base_anchors):
            gt = anc.get("ground_truth_pass", anc.get("actual_pass"))
            if gt is True and isinstance(anc.get("evidence"), Mapping):
                augmented_outcomes.append(
                    {
                        "episode_id": f"prior_{anc.get('anchor_id', idx)}",
                        "evidence": dict(anc["evidence"]),
                        "ground_truth_passed": True,
                    }
                )
        retry_res = evolve_rubric_ruharness(
            compiled_base,
            augmented_outcomes,
            anchors=base_anchors,
            max_false_pass_rate=max_false_pass_rate,
            min_true_positive_rate=min_true_positive_rate,
        )
        if retry_res["admitted"]:
            ruharness_res = retry_res

    # Synthesize up to max_new_anchors deduplicated physical Gandalf anchors (tn_prism_*, tp_prism_*)
    cap_new = max(0, int(max_new_anchors))
    existing_anchor_ids = {
        str(a.get("anchor_id") or a.get("id") or "").strip() for a in base_anchors
    }
    new_anchors: list[dict[str, Any]] = []

    escape_items = [
        (cand, ev)
        for cand, ev, c_pass in cand_with_ev
        if c_pass and not bool(cand.get("physically_viable"))
    ]
    survivor_items = [
        (cand, ev)
        for cand, ev, c_pass in cand_with_ev
        if c_pass and bool(cand.get("physically_viable"))
    ]

    max_tn = math.ceil(cap_new / 2) if survivor_items else cap_new
    for cand, ev in escape_items:
        if len(new_anchors) >= max_tn:
            break
        slug = _slugify(_candidate_ref(cand))
        aid = f"tn_prism_{slug}"
        if aid in existing_anchor_ids:
            continue
        existing_anchor_ids.add(aid)
        codes = ", ".join(cand.get("falsification_codes") or ()) or "PRISM_FALSIFIED"
        new_anchors.append(
            {
                "anchor_id": aid,
                "category": "prism_physical_escape_trap",
                "description": (
                    f"PRISM-falsified physical escape ({_candidate_ref(cand)}: {codes})."
                ),
                "ground_truth_pass": False,
                "evidence": dict(ev),
            }
        )

    for cand, ev in survivor_items:
        if len(new_anchors) >= cap_new:
            break
        slug = _slugify(_candidate_ref(cand))
        aid = f"tp_prism_{slug}"
        if aid in existing_anchor_ids:
            continue
        existing_anchor_ids.add(aid)
        tp_ev = dict(ev)
        p_meas = cand.get("prism_measured") if isinstance(cand.get("prism_measured"), Mapping) else {}
        if _to_finite_float(p_meas.get("md_ligand_rmsd_angstrom")) is not None:
            rmsd_v = float(p_meas["md_ligand_rmsd_angstrom"])
            if rmsd_v <= 2.5:
                tp_ev["md_ligand_rmsd_angstrom"] = rmsd_v
        if _to_finite_float(p_meas.get("fep_hysteresis_kcal_mol")) is not None:
            tp_ev["fep_hysteresis_kcal_mol"] = float(p_meas["fep_hysteresis_kcal_mol"])
        if _to_finite_float(p_meas.get("phase_space_overlap")) is not None:
            tp_ev["phase_space_overlap"] = float(p_meas["phase_space_overlap"])
        new_anchors.append(
            {
                "anchor_id": aid,
                "category": "prism_validated_discovery",
                "description": (
                    f"Converged PRISM physical survivor ({_candidate_ref(cand)})."
                ),
                "ground_truth_pass": True,
                "evidence": tp_ev,
            }
        )

    expanded_anchors = [*base_anchors, *new_anchors]
    admitted = bool(ruharness_res["admitted"] and ruharness_res.get("candidate_graph") is not None)
    final_graph = dict(ruharness_res["candidate_graph"]) if admitted else compiled_base

    expanded_eval = evaluate_gandalf_anchors(
        final_graph,
        anchors=expanded_anchors,
        max_false_pass_rate=max_false_pass_rate,
        min_true_positive_rate=min_true_positive_rate,
    )
    rejection_reason = ruharness_res.get("rejection_reason")
    if admitted and not expanded_eval["calibrated"]:
        admitted = False
        final_graph = compiled_base
        rejection_reason = (
            f"EXPANDED_GANDALF_CALIBRATION_FAILED: verdict={expanded_eval['verdict']} "
            f"fpr={expanded_eval['false_pass_rate']} tpr={expanded_eval['true_positive_rate']}"
        )
        expanded_eval = evaluate_gandalf_anchors(
            final_graph,
            anchors=expanded_anchors,
            max_false_pass_rate=max_false_pass_rate,
            min_true_positive_rate=min_true_positive_rate,
        )

    return {
        "schema": CRITIC_EVOLUTION_SCHEMA,
        "ok": True,
        "admitted": admitted,
        "proposed_node": ruharness_res["proposed_node"] if admitted else None,
        "rejection_reason": None if admitted else rejection_reason,
        "base_graph_sha256": compiled_base["graph_sha256"],
        "final_graph_sha256": final_graph["graph_sha256"],
        "final_graph": final_graph,
        "ruharness": ruharness_res,
        "new_anchors": new_anchors,
        "expanded_anchor_count": len(expanded_anchors),
        "expanded_anchors": expanded_anchors,
        "base_gandalf_eval": ruharness_res["gandalf_eval"],
        "expanded_gandalf_eval": expanded_eval,
        "trajectory_outcome_count": len(trajectory_outcomes),
    }


# ---------------------------------------------------------------------------
# 5. End-to-End Multi-Level Physics-RSI Orchestrator
# ---------------------------------------------------------------------------


def _write_json_artifact(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return str(path)


def _campaign_feedback(campaign_id: str, candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Reduce only this campaign's L0 evidence to a non-mutating handoff."""
    from md_harness.bridges.prism_to_cat import DMTA_FEEDBACK_SCHEMA, screening_limits

    decisions = []
    for candidate in candidates:
        row = candidate["feedback"]
        if row["direction"] == "positive" and candidate.get("campaign_review_eligible") is False:
            # Keep the original L0 observation, but carry the later veto into both consumers.
            row = {**row, "direction": "review", "codes": [*row["codes"], "CAMPAIGN_REVIEW_REQUIRED"]}
        decisions.append(row)
    fields = feedback_fields(
        decisions, survivors={c["candidate_id"] for c in candidates if c.get("campaign_survivor", True)}
    )
    events = [row for row in decisions if row["direction"] == "negative"]
    codes = {code for row in events for code in row["codes"]}
    strains = [
        c["upstream_predicted"]["strain_kcal_mol"] for c in candidates
        if c["feedback"]["direction"] == "negative" and "strain_kcal_mol" in c["upstream_predicted"]
    ]
    limits = screening_limits(codes, strains, bool(events or fields["positive_parent_ids"]))
    return {
        "schema": DMTA_FEEDBACK_SCHEMA,
        "campaign_id": campaign_id,
        **fields,
        "validated_survivor_ids": fields["positive_parent_ids"],
        "validated_fep_winners": [
            r["parent_id"] for r in decisions
            if r["direction"] == "positive" and "FAVORABLE_FEP_DDG" in r["codes"]
        ],
        "falsified_count": len(events),
        "falsification_codes": sorted(codes),
        "falsification_events": events,
        "molcat_veto_gates": {
            **limits,
            "excluded_parent_ids": [e["parent_id"] for e in events],
            "require_explicit_3d_h": bool(events or fields["positive_parent_ids"]),
            "retired_protonation_state_ids": sorted({
                c["premise_scope"]["protonation_state_id"] for c in candidates
                if c["retired_protonation_state"] and c["feedback"]["direction"] == "negative"
                and c["premise_scope"].get("protonation_state_id")
            }),
            "retired_pose_clusters": sorted({
                c["premise_scope"]["pose_cluster"] for c in candidates
                if c["retired_pose_cluster"] and c["feedback"]["direction"] == "negative"
                and c["premise_scope"].get("pose_cluster")
            }),
        },
    }


def run_multilevel_physics_rsi(
    *,
    ledger_dirs: Sequence[str | Path] = (),
    campaign_paths: Sequence[str | Path] = (),
    handoff_paths: Sequence[str | Path] = (),
    pack_id: str = "pack-lead-optimization",
    repo_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    levels: Sequence[str] = ("L1", "L2", "L3"),
    apply_l1_playbook: bool = False,
    new_variant_id: str | None = None,
    min_l1_support: int = 2,
    min_l2_pairs: int = 3,
    score_key: str = "score",
    higher_is_better: bool = False,
    base_gsr_graph: Mapping[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Execute the orthogonal L0 -> L1 -> L2 -> L3 physics-grounded RSI pipeline."""
    norm_levels: list[str] = []
    for raw_lv in levels:
        for part in str(raw_lv).split(","):
            tok = part.strip().upper()
            if not tok:
                continue
            if tok not in {"L0", "L1", "L2", "L3"}:
                raise ValueError(f"Unsupported physics-RSI level {tok!r}; expected L0, L1, L2, L3")
            if tok not in norm_levels:
                norm_levels.append(tok)

    bundle = collect_physics_feedback_bundle(
        ledger_dirs=ledger_dirs,
        campaign_paths=campaign_paths,
        handoff_paths=handoff_paths,
    )

    resolved_root: Path | None = None
    try:
        resolved_root = find_repo_root(repo_root)
    except FileNotFoundError:
        resolved_root = None

    pdir = (
        (resolved_root / "packs" / pack_id)
        if (resolved_root is not None and (resolved_root / "packs" / pack_id).is_dir())
        else None
    )

    out_root = Path(output_dir).expanduser().resolve() if output_dir is not None else None
    written_files: dict[str, str] = {}
    if out_root is not None:
        written_files["physics_feedback_bundle"] = _write_json_artifact(
            out_root / "physics_feedback_bundle.json", bundle
        )

    l1_report: dict[str, Any] | None = None
    l2_report: dict[str, Any] | None = None
    l3_report: dict[str, Any] | None = None

    if "L1" in norm_levels:
        wiki = (
            load_physics_wiki(pdir)
            if pdir is not None
            else {"schema": PHYSICS_WIKI_SCHEMA, "pack_id": pack_id, "entries": []}
        )
        distill_res = distill_prism_to_physics_wiki(bundle, wiki, min_support=min_l1_support)

        delta_res: dict[str, Any] | None = None
        applied_res: dict[str, Any] | None = None
        if pdir is not None and (pdir / "playbook.json").is_file():
            pb = load_playbook(pdir)
            arch = load_archive(pdir, pack_id)
            max_edits = int((arch.get("volatility") or {}).get("recommended_max_edits", 2))
            cb_path = resolved_root / "packs" / "casebook.jsonl" if resolved_root else None
            cb_cases = (
                query_casebook(cb_path, pack_id=pack_id, verdict="REJECT")
                if (cb_path is not None and cb_path.is_file())
                else []
            )
            delta_res = synthesize_autonomous_playbook_deltas(
                pb,
                wiki,
                target_entry_ids=distill_res["distilled_entry_ids"] or None,
                casebook_cases=cb_cases,
                max_edits=max_edits,
                pack_dir=pdir,
            )
            if apply_l1_playbook:
                save_physics_wiki(wiki, pdir)
                if delta_res["ok"] and delta_res["delta_ops"]:
                    target_vid = new_variant_id or f"{pb.variant_id}_phys"
                    child, applied_ops = apply_delta_ops(
                        pb,
                        delta_res["delta_ops"],
                        new_variant_id=target_vid,
                        max_edits=max_edits,
                    )
                    comp = compile_playbook_to_pack(child, pdir)
                    applied_res = {
                        "applied": True,
                        "new_variant_id": target_vid,
                        "applied_ops": applied_ops,
                        "compiled": comp,
                    }

        l1_report = {
            "distillation": distill_res,
            "wiki": wiki,
            "playbook_proposal": delta_res,
            "playbook_applied": applied_res,
        }
        if out_root is not None:
            written_files["physics_wiki"] = _write_json_artifact(
                out_root / "physics_wiki.json", wiki
            )
            if delta_res is not None:
                written_files["l1_playbook_deltas"] = _write_json_artifact(
                    out_root / "l1_playbook_deltas.json", delta_res["delta_ops"]
                )

    if "L2" in norm_levels:
        router_cal = calibrate_uncertainty_router_from_physics(
            bundle,
            score_key=score_key,
            higher_is_better=higher_is_better,
            min_pairs=min_l2_pairs,
        )
        ucb_rewards = export_physics_ucb_tool_rewards(bundle)
        l2_report = {
            "router_calibration": router_cal,
            "ucb_tool_rewards": ucb_rewards,
            "ucb_reward_count": len(ucb_rewards),
        }
        if out_root is not None:
            written_files["router_calibration"] = _write_json_artifact(
                out_root / "router_calibration.json", router_cal
            )
            written_files["ucb_tool_rewards"] = _write_json_artifact(
                out_root / "ucb_tool_rewards.json", ucb_rewards
            )

    if "L3" in norm_levels:
        resolved_gsr: Mapping[str, Any] | None = None
        if isinstance(base_gsr_graph, (str, Path)):
            resolved_gsr = json.loads(Path(base_gsr_graph).expanduser().read_text(encoding="utf-8"))
        elif isinstance(base_gsr_graph, Mapping):
            resolved_gsr = base_gsr_graph
        l3_report = evolve_critic_from_physics(bundle, base_graph=resolved_gsr)
        if out_root is not None:
            written_files["evolved_gsr_graph"] = _write_json_artifact(
                out_root / "evolved_gsr_graph.json", l3_report["final_graph"]
            )
            written_files["expanded_gandalf_anchors"] = _write_json_artifact(
                out_root / "expanded_gandalf_anchors.json", l3_report["expanded_anchors"]
            )

    # Empty rounds still count when deciding whether to publish a single-campaign file.
    grouped: dict[str, list[dict[str, Any]]] = {cid: [] for cid in bundle["campaign_ids"]}
    for candidate in bundle["candidates"]:
        grouped[candidate["campaign_id"]].append(candidate)
    by_campaign = {cid: _campaign_feedback(cid, rows) for cid, rows in grouped.items()}
    single = next(iter(by_campaign.values())) if len(by_campaign) == 1 else None
    if out_root is not None:
        if single is not None:
            written_files["dmta_feedback"] = _write_json_artifact(out_root / "dmta_feedback.json", single)
        else:
            # Replace a previous single-campaign file with a non-consumable index on reuse.
            index = {}
            for cid, feedback in by_campaign.items():
                suffix = hashlib.sha256(cid.encode()).hexdigest()[:12]
                path = out_root / "feedback" / f"{_slugify(cid)}-{suffix}.json"
                index[cid] = _write_json_artifact(path, feedback)
                written_files[f"feedback:{cid}"] = index[cid]
            written_files["feedback_index"] = _write_json_artifact(
                out_root / "dmta_feedback.json",
                {"schema": "md-dmta-feedback-index/1", "campaign_files": index},
            )
    report: dict[str, Any] = {
        "ok": True,
        "schema": MULTILEVEL_PHYSICS_RSI_SCHEMA,
        "dmta_feedback": single,
        "feedback_by_campaign": by_campaign,
        "pack_id": pack_id,
        "levels": norm_levels,
        "l0_bundle": bundle,
        "l1": l1_report,
        "l2": l2_report,
        "l3": l3_report,
        "written_files": written_files,
    }
    if out_root is not None:
        written_files["report"] = _write_json_artifact(
            out_root / "multilevel_physics_rsi_report.json", report
        )
    return report
