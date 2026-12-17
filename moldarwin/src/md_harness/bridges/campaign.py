"""End-to-end multi-pillar active DMTA campaign driver over a shared WorkspaceLedger."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir
from md_harness.mmpbsa import order_survivors
from md_harness.physics_feedback import candidate_feedback, evidence_item
from md_harness.verifier.critic import audit_deliverable_evidence

from .cat_to_origin import build_cat_to_origin_manifest
from .cat_to_prism import (
    _SMILES_PROP_KEYS,
    DEFAULT_MIN_Z_SPREAD,
    _parse_numeric_value,
    _source_fields,
    attach_artifact_idempotent,
    sha256_bytes,
    sha256_file,
    utc_iso,
    validate_cat_to_prism,
)
from .origin_to_cat import build_origin_to_cat_manifest
from .prism_to_cat import (
    DEFAULT_MAX_POSE_RMSD_ANGSTROM,
    DEFAULT_MAX_STRAIN_KCAL_MOL,
    DEFAULT_MIN_CONTACT_OCCUPANCY,
    EVIDENCE_CLASS_MEASURED,
    build_prism_to_cat_handoff,
)
from .review import review_inputs

CAMPAIGN_SCHEMA = "md-dmta-campaign/1"


def _write_json(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    digest, _ = sha256_file(path)
    return digest


def _extract_candidate_strain(
    parent_id: str,
    candidate_entry: Mapping[str, Any],
    ledger: WorkspaceLedger,
) -> float | None:
    for meas in ledger.list_measurements(parent_id=parent_id, view="active"):
        if "strain" in meas.endpoint.lower():
            num = _parse_numeric_value(meas.value)
            if num is not None:
                return num
    props = candidate_entry.get("properties")
    if isinstance(props, Mapping):
        for k, v in props.items():
            if "strain" in str(k).lower():
                num = _parse_numeric_value(v)
                if num is not None:
                    return num
    return None


def _extract_candidate_pose_cluster(
    parent_id: str,
    candidate_entry: Mapping[str, Any],
    ledger: WorkspaceLedger,
) -> str | None:
    props = candidate_entry.get("properties")
    if isinstance(props, Mapping):
        for k, v in props.items():
            if str(k).strip().lower() == "pose_cluster" and isinstance(v, str) and v.strip():
                return v.strip()
    for meas in ledger.list_measurements(parent_id=parent_id, view="all"):
        pc = meas.premise_scope.get("pose_cluster")
        if isinstance(pc, str) and pc.strip():
            return pc.strip()
    return None


def _review_priorities(
    report: Mapping[str, Any] | None, excluded: set[str]
) -> tuple[set[str], set[str]]:
    """Match positive calls to this handoff. Only a favorable FEP call can override routing."""
    if not report or not report.get("ok") or not report.get("dmta_feedback"):
        return set(), set()
    feedback = report["dmta_feedback"]
    requested = set(feedback.get("positive_parent_ids") or []) - excluded
    if not requested:
        return set(), set()
    rows = feedback.get("candidate_feedback") or []
    requested.difference_update(row["parent_id"] for row in rows if row["direction"] != "positive")
    measured: dict[str, list[dict[str, Any]]] = {}
    for m in report.get("measurements") or []:
        meta = m.get("metadata") or {}
        if (
            m["parent_id"] in requested
            and m.get("evidence_class") == EVIDENCE_CLASS_MEASURED
            and not meta.get("diagnostic_only")
        ):
            measured.setdefault(m["parent_id"], []).append(
                evidence_item(m["endpoint"], m["value"], m["source"], meta, True)
            )
    priority: set[str] = set()
    overrides: set[str] = set()
    for row in rows:
        pid = row["parent_id"]
        if pid not in measured:
            continue
        matching = [m for m in measured[pid] if m in (row.get("evidence") or [])]
        decision = candidate_feedback(pid, matching, [])
        codes = set(decision["codes"]).intersection(row.get("codes") or [])
        if decision["direction"] == "positive" and codes:
            priority.add(pid)
            if "FAVORABLE_FEP_DDG" in codes:
                overrides.add(pid)
    return priority, overrides


def run_dmta_campaign(
    *,
    output_dir: str | Path,
    ledger_dir: str | Path | None = None,
    origin_bundle_dir: str | Path | None = None,
    round1_candidates: Sequence[str | Path] = (),
    receptor_pdb: str | Path | None = None,
    prism_summary_paths: Sequence[str | Path] = (),
    prism_generation_manifest: str | Path | None = None,
    round2_candidates: Sequence[str | Path] = (),
    min_z_spread: float = DEFAULT_MIN_Z_SPREAD,
    allow_partial: bool = True,
    route_uncertainty: bool = True,
    score_key: str = "score",
    uncertainty_key: str = "uncertainty",
    samples_key: str = "score_samples",
    pass_threshold: float | None = None,
    fail_threshold: float | None = None,
    alpha: float = 0.10,
    higher_is_better: bool = True,
    router_calibration: Mapping[str, Any] | str | Path | None = None,
    auto_retire_falsified: bool = True,
    package_sourcing: bool = True,
    strict: bool = False,
    campaign_id: str | None = None,
    review_reports: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Execute a closed-loop cross-pillar DMTA campaign over a shared WorkspaceLedger.

    Stages:
      1. ``origin-to-cat``: validate MolOrigin bundle, ingest ``literature`` evidence,
         and soft-retire obsolete/superseded structures.
      2. ``cat-to-prism`` (Round 1): validate 3D explicit-H poses, commit
         ``predicted_model`` docking/ADMET metrics & ``hyp_pose_<id>`` /
         ``hyp_shortlist_<id>`` hypotheses, and split candidates via 3-Zone
         Uncertainty Routing (``accept_high_conf``, ``escalate_high_fidelity``,
         ``reject_cheap``).
      3. ``prism-to-cat``: commit VerMem provenance-checked ``measured_here`` MD/FEP
         physics, trigger ``falsify_hypothesis`` & ``retire_premise`` cascades on
         falsified poses/premises, resolve cross-class disagreements via
         ``resolve_disagreement``, and emit ``md-dmta-feedback/1`` Round-2 veto gates.
      4. Round-2 re-triage + optional ``cat-to-origin`` sourcing shortlist packaging +
         independent ``Sauron`` deliverable audit (``audit_deliverable_evidence``).
    """
    out_root = Path(output_dir).expanduser().resolve()
    resolved_ledger_dir = resolve_ledger_dir(workspace=out_root, ledger_dir=ledger_dir)
    ledger = WorkspaceLedger(resolved_ledger_dir)

    created_ts = utc_iso()
    cid = (
        campaign_id.strip()
        if isinstance(campaign_id, str) and campaign_id.strip()
        else f"dmta_{sha256_bytes(f'{out_root}:{created_ts}'.encode())[:12]}"
    )

    active_receptor = receptor_pdb
    lib_tsv_path = out_root / "stage1_molcat_library.tsv"
    shortlist_tsv = out_root / "round2_survivors_shortlist.tsv"
    deliverable_path = out_root / "campaign_deliverable.json"
    sauron_receipt_path = out_root / "sauron_evidence_receipt.json"
    stage_paths = {
        "origin_to_cat": out_root / "stage1_origin_to_cat.json",
        "cat_to_prism_round1": out_root / "stage2_cat_to_prism_round1.json",
        "prism_to_cat": out_root / "stage3_prism_to_cat.json",
        "cat_to_prism_round2": out_root / "stage4_cat_to_prism_round2.json",
        "cat_to_origin": out_root / "stage4_cat_to_origin.json",
    }

    # Source reports remain external. Only the bounded, replayable receipts enter the ledger.
    reports = [Path(p).expanduser().resolve() for p in review_reports]
    summaries = [Path(p).expanduser().resolve() for p in prism_summary_paths]
    try:
        outputs = [
            lib_tsv_path,
            shortlist_tsv,
            deliverable_path,
            sauron_receipt_path,
            *stage_paths.values(),
        ]
        if set(reports + summaries).intersection(p.resolve() for p in outputs):
            raise ValueError("Campaign output would overwrite an input report")
        reviews, fingerprints, rejected = review_inputs(reports, summaries, out_root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {
            "schema": CAMPAIGN_SCHEMA,
            "ok": False,
            "campaign_id": cid,
            "errors": [{"code": "INVALID_REVIEW_INPUT", "message": str(exc)}],
        }
    ledger.init()
    for receipt in reviews:
        ledger.append_event("pillar_review", receipt)
        # Keep blocked summaries observable without importing their values as evidence.
        sha = receipt["report_sha256"]
        if rejected.get(sha):
            ledger.append_event(
                "prism_review_rejected",
                {
                    "campaign_id": cid,
                    "report_sha256": sha,
                    "parent_ids": rejected[sha],
                    "required": receipt["required"],
                },
            )
    campaign = {
        "schema": CAMPAIGN_SCHEMA,
        "campaign_id": cid,
        "ledger_dir": str(resolved_ledger_dir),
        "reviews": reviews,
        "needs_review": any(r["needs_review"] for r in reviews) if reviews else None,
    }
    if any(r["required"] for r in reviews):
        return {
            **campaign,
            "ok": False,
            "errors": [
                {"code": "REVIEW_REQUIRED", "message": "Resolve native findings before handoff"}
            ],
        }

    out_root.mkdir(parents=True, exist_ok=True)
    stage_errors: list[dict[str, Any]] = []

    def record(stage: str, code: str, report: dict) -> None:
        _write_json(stage_paths[stage], report)
        if not report.get("ok"):
            stage_errors.append(
                {"stage": stage, "code": code, "errors": list(report.get("errors") or [])}
            )

    def preflight(candidates: Sequence[str | Path]) -> dict:
        return validate_cat_to_prism(
            candidates,
            receptor_pdb=active_receptor,
            min_z_spread=min_z_spread,
            allow_partial=allow_partial,
            ledger_dir=resolved_ledger_dir,
            route_uncertainty=route_uncertainty,
            score_key=score_key,
            uncertainty_key=uncertainty_key,
            samples_key=samples_key,
            pass_threshold=pass_threshold,
            fail_threshold=fail_threshold,
            alpha=alpha,
            higher_is_better=higher_is_better,
            router_calibration=router_calibration,
        )

    stage1_report: dict[str, Any] | None = None
    stage2_report: dict[str, Any] | None = None
    stage3_report: dict[str, Any] | None = None
    stage4_round2_preflight: dict[str, Any] | None = None
    stage4_sourcing: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # Stage 1: MolOrigin -> MolCat
    # ------------------------------------------------------------------
    if origin_bundle_dir is not None:
        stage1_report = build_origin_to_cat_manifest(
            origin_bundle_dir,
            strict=strict,
            library_tsv_out=lib_tsv_path,
            ledger_dir=resolved_ledger_dir,
        )
        record("origin_to_cat", "STAGE1_FAILED", stage1_report)
        if active_receptor is None and stage1_report.get("receptors"):
            active_receptor = stage1_report["receptors"][0]["path"]

    # ------------------------------------------------------------------
    # Stage 2: MolCat -> PRISM (Round 1 + 3-Zone Uncertainty Routing)
    # ------------------------------------------------------------------
    r1_inputs: list[str | Path] = list(round1_candidates)
    if not r1_inputs and stage1_report is not None:
        for comp in stage1_report.get("compounds") or []:
            if (
                comp.get("sdf_path")
                and comp.get("has_3d")
                and (comp.get("hydrogen_count") or 0) > 0
            ):
                r1_inputs.append(str(comp["sdf_path"]))

    reject_cheap_ids: set[str] = set()
    accept_high_conf_ids: list[str] = []
    prism_escalation_ids: list[str] = []
    shortlist_hypotheses_created: list[str] = []

    if r1_inputs:
        stage2_report = preflight(r1_inputs)
        record("cat_to_prism_round1", "STAGE2_FAILED", stage2_report)
        routing = stage2_report.get("uncertainty_routing")
        if isinstance(routing, Mapping):
            reject_cheap_ids.update(str(x) for x in (routing.get("reject_cheap_ids") or []))
            accept_high_conf_ids = [str(x) for x in (routing.get("accept_high_conf_ids") or [])]
            prism_escalation_ids = [str(x) for x in (routing.get("prism_escalation_ids") or [])]
            shortlist_pool = [*accept_high_conf_ids, *prism_escalation_ids]
        else:
            shortlist_pool = [
                str(rec["parent_id"]) for rec in (stage2_report.get("accepted") or [])
            ]

        for pid in shortlist_pool:
            pose_hyp_id = f"hyp_pose_{pid}"
            shortlist_hyp_id = f"hyp_shortlist_{pid}"
            if (
                ledger.get_hypothesis(pose_hyp_id) is not None
                and ledger.get_hypothesis(shortlist_hyp_id) is None
            ):
                ledger.add_hypothesis(
                    claim=f"Candidate {pid} merits advancement to DMTA shortlist conditional on pose validity.",
                    hypothesis_id=shortlist_hyp_id,
                    status="active",
                    relied_on_ids=[pose_hyp_id],
                    notes="Registered by run_dmta_campaign Stage 2.",
                )
                shortlist_hypotheses_created.append(shortlist_hyp_id)

    # ------------------------------------------------------------------
    # Stage 3: PRISM -> MolCat / Ledger (VerMem + Cascade Falsification)
    # ------------------------------------------------------------------
    dmta_feedback: dict[str, Any] | None = None
    if prism_summary_paths or prism_generation_manifest is not None:
        stage3_report = build_prism_to_cat_handoff(
            generation_manifest=prism_generation_manifest,
            summary_paths=summaries,
            expected_summary_hashes=fingerprints,
            strict=strict,
            ledger_dir=resolved_ledger_dir,
            auto_retire_falsified=auto_retire_falsified,
        )
        record("prism_to_cat", "STAGE3_FAILED", stage3_report)
        if any(e.get("code") == "SUMMARY_CHANGED" for e in stage3_report.get("errors", [])):
            return {**campaign, "ok": False, "errors": stage_errors}
        if isinstance(stage3_report.get("dmta_feedback"), Mapping):
            dmta_feedback = dict(stage3_report["dmta_feedback"])

    # ------------------------------------------------------------------
    # Stage 4: Round-2 Re-Triage + Sourcing Packaging + Sauron Audit
    # ------------------------------------------------------------------
    round1_reject_cheap_count = len(reject_cheap_ids)
    if round2_candidates:
        stage4_round2_preflight = preflight(round2_candidates)
        record("cat_to_prism_round2", "STAGE4_ROUND2_PREFLIGHT_FAILED", stage4_round2_preflight)
        r2_routing = stage4_round2_preflight.get("uncertainty_routing")
        if isinstance(r2_routing, Mapping):
            reject_cheap_ids.update(str(x) for x in (r2_routing.get("reject_cheap_ids") or []))

    veto_gates: dict[str, Any] = (
        dict(dmta_feedback["molcat_veto_gates"])
        if isinstance(dmta_feedback, Mapping)
        and isinstance(dmta_feedback.get("molcat_veto_gates"), Mapping)
        else {
            "excluded_parent_ids": [],
            "retired_protonation_state_ids": [],
            "retired_pose_clusters": [],
            "max_strain_kcal_mol": DEFAULT_MAX_STRAIN_KCAL_MOL,
            "max_pose_rmsd_angstrom": DEFAULT_MAX_POSE_RMSD_ANGSTROM,
            "min_contact_occupancy": DEFAULT_MIN_CONTACT_OCCUPANCY,
            "require_explicit_3d_h": True,
        }
    )

    ledger_retirements = ledger.list_retirements()
    retired_prots = set(str(x) for x in (veto_gates.get("retired_protonation_state_ids") or []))
    retired_clusters = set(str(x) for x in (veto_gates.get("retired_pose_clusters") or []))
    for ret in ledger_retirements:
        if ret.premise_key == "protonation_state_id":
            retired_prots.add(str(ret.premise_value))
        elif ret.premise_key == "pose_cluster":
            retired_clusters.add(str(ret.premise_value))
    excluded_parents = set(str(x) for x in (veto_gates.get("excluded_parent_ids") or []))
    max_strain_limit = _parse_numeric_value(veto_gates.get("max_strain_kcal_mol"))

    candidate_pool: dict[str, dict[str, Any]] = {}
    if stage2_report is not None:
        for rec in stage2_report.get("accepted") or []:
            candidate_pool[str(rec["parent_id"])] = dict(rec)
    if stage3_report is not None and isinstance(stage3_report.get("generation"), Mapping):
        for rec in stage3_report["generation"].get("accepted") or []:
            pid = str(rec["parent_id"])
            candidate_pool.setdefault(
                pid,
                {
                    "parent_id": pid,
                    "protonation_state_id": "PRISM_MOLECULES_H",
                    "properties": {"canonical_smiles": rec.get("canonical_smiles") or ""},
                },
            )
    rejected_round2: set[str] = set()
    if stage4_round2_preflight is not None:
        rejected_round2 = {
            str(rec["parent_id"])
            for rec in stage4_round2_preflight.get("rejected") or []
            if rec.get("parent_id")
        }
        for rec in stage4_round2_preflight.get("accepted") or []:
            pid = str(rec["parent_id"])
            rejected_round2.discard(pid)
            candidate_pool[pid] = {**_source_fields(candidate_pool.get(pid, {})), **rec}
    priority_ids, router_overrides = _review_priorities(
        stage3_report if candidate_pool else None, excluded_parents
    )
    # Never repopulate an empty preflight with unvalidated or stale ledger entries.
    if not candidate_pool and not (
        stage1_report or r1_inputs or round2_candidates or prism_generation_manifest
    ):
        for cand in ledger.list_candidates(unique=True):
            candidate_pool[cand.parent_id] = {
                "parent_id": cand.parent_id,
                "protonation_state_id": "UNSPECIFIED",
                "properties": {"smiles": cand.smiles},
            }

    survivors: list[dict[str, Any]] = []
    vetoed_candidates: list[dict[str, Any]] = []

    for pid in sorted(candidate_pool):
        entry = candidate_pool[pid]
        prot_id = str(entry.get("protonation_state_id") or "")
        pose_cluster = _extract_candidate_pose_cluster(pid, entry, ledger)
        strain_val = _extract_candidate_strain(pid, entry, ledger)
        reasons: list[str] = []

        if pid in rejected_round2:
            reasons.append("ROUND2_PREFLIGHT_REJECTED")
        if pid in excluded_parents:
            reasons.append("EXCLUDED_BY_PRISM_FALSIFICATION")
        if prot_id and prot_id in retired_prots:
            reasons.append(f"RETIRED_PROTONATION_STATE:{prot_id}")
        if pose_cluster and pose_cluster in retired_clusters:
            reasons.append(f"RETIRED_POSE_CLUSTER:{pose_cluster}")

        pose_hyp = ledger.get_hypothesis(f"hyp_pose_{pid}")
        if pose_hyp is not None and pose_hyp.status in {"falsified", "gated", "superseded"}:
            reasons.append(f"POSE_HYPOTHESIS_{pose_hyp.status.upper()}")

        short_hyp = ledger.get_hypothesis(f"hyp_shortlist_{pid}")
        if short_hyp is not None and short_hyp.status in {"falsified", "gated", "superseded"}:
            reasons.append(f"SHORTLIST_HYPOTHESIS_{short_hyp.status.upper()}")

        if pid in reject_cheap_ids and pid not in router_overrides:
            reasons.append("UNCERTAINTY_ROUTER_REJECT_CHEAP")

        if (
            max_strain_limit is not None
            and strain_val is not None
            and strain_val > max_strain_limit
        ):
            reasons.append(f"EXCEEDS_TIGHTENED_MAX_STRAIN:{strain_val:g}>{max_strain_limit:g}")

        cand_ledger = ledger.get_candidate(pid)
        smiles_str = cand_ledger.smiles if cand_ledger is not None else None
        if not smiles_str and isinstance(entry.get("properties"), Mapping):
            for sk in _SMILES_PROP_KEYS:
                sv = entry["properties"].get(sk)
                if isinstance(sv, str) and sv.strip():
                    smiles_str = sv.strip()
                    break

        if reasons:
            vetoed_candidates.append(
                {
                    "parent_id": pid,
                    **_source_fields(entry),
                    "smiles": smiles_str,
                    "protonation_state_id": prot_id or None,
                    "pose_cluster": pose_cluster,
                    "strain_kcal_mol": strain_val,
                    "veto_reasons": reasons,
                }
            )
        else:
            active_meas = ledger.list_measurements(parent_id=pid, view="active")
            survivors.append(
                {
                    "parent_id": pid,
                    **_source_fields(entry),
                    "smiles": smiles_str,
                    "protonation_state_id": prot_id or None,
                    "pose_cluster": pose_cluster,
                    "strain_kcal_mol": strain_val,
                    "active_measurement_count": len(active_meas),
                    "has_measured_here": any(
                        m.evidence_class == EVIDENCE_CLASS_MEASURED for m in active_meas
                    ),
                }
            )

    # Stable review ordering only, after applying every veto. Scores stay unchanged.
    survivors.sort(key=lambda s: s["parent_id"] not in priority_ids)
    scores = (dmta_feedback or {}).get("mmpbsa_scores", [])
    scored_ids = order_survivors(survivors, priority_ids, scores)
    survivor_ids = [s["parent_id"] for s in survivors]
    campaign["dmta_feedback"] = dmta_feedback
    campaign["round2_retriage"] = {
        "molcat_cascade_executed": False,
        **({"mmpbsa_scored_ids": scored_ids} if scores else {}),
        "priority_review_ids": [pid for pid in survivor_ids if pid in priority_ids],
        "soft_router_override_ids": [
            pid for pid in survivor_ids if pid in reject_cheap_ids and pid in router_overrides
        ],
    }

    # Optional Stage 4b: package surviving SMILES shortlist via cat-to-origin bridge.
    survivors_with_smiles = [s for s in survivors if s.get("smiles")]
    if package_sourcing and survivors_with_smiles:
        with shortlist_tsv.open("w", encoding="utf-8", newline="") as handle:
            fields = ["parent_id", "smiles"]
            if any(s.get("source_id") for s in survivors_with_smiles):
                fields.append("source_id")
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            for item in survivors_with_smiles:
                writer.writerow({key: item.get(key) for key in fields})
        stage4_sourcing = build_cat_to_origin_manifest(
            shortlist_tsv,
            package_dir=out_root / "sourcing_package",
            ledger_dir=resolved_ledger_dir,
        )
        record("cat_to_origin", "STAGE4_SOURCING_FAILED", stage4_sourcing)

    # Synthesize final campaign deliverable backed strictly by WorkspaceLedger records.
    backed_claims: list[dict[str, Any]] = []
    claim_targets = survivor_ids if survivor_ids else sorted(candidate_pool)
    for pid in claim_targets:
        for meas in ledger.list_measurements(parent_id=pid, view="active"):
            if isinstance(meas.value, (int, float)) and not isinstance(meas.value, bool):
                backed_claims.append(
                    {
                        "record_id": meas.record_id,
                        "parent_id": meas.parent_id,
                        "endpoint": meas.endpoint,
                        "value": meas.value,
                        "evidence_class": meas.evidence_class,
                        "source_name": meas.source,
                        "premise_scope": meas.premise_scope,
                        **({"unit": meas.metadata["unit"]} if meas.metadata.get("unit") else {}),
                    }
                )

    backed_artifacts = [
        {
            "artifact_id": art.artifact_id,
            "kind": art.kind,
            "path": art.path,
            "sha256": art.sha256,
        }
        for art in ledger.list_artifacts()
    ]

    deliverable_payload: dict[str, Any] = {
        **campaign,
        "survivor_ids": survivor_ids,
        "survivors": survivors,
        "vetoed_candidates": vetoed_candidates,
        "molcat_veto_gates": veto_gates,
        "campaign_summary": {
            "origin_compound_count": stage1_report["compound_count"] if stage1_report else 0,
            "origin_retired_structure_count": (
                stage1_report["retired_structure_count"] if stage1_report else 0
            ),
            "round1_accepted_count": stage2_report["accepted_count"] if stage2_report else 0,
            "round1_accept_high_conf_count": len(accept_high_conf_ids),
            "round1_prism_escalated_count": len(prism_escalation_ids),
            "round1_reject_cheap_count": round1_reject_cheap_count,
            "prism_falsified_count": (dmta_feedback["falsified_count"] if dmta_feedback else 0),
            "round2_survivor_count": len(survivors),
            "round2_vetoed_count": len(vetoed_candidates),
        },
        "claims": backed_claims,
        "artifacts": backed_artifacts,
        "created_utc": created_ts,
    }
    deliverable_sha256 = _write_json(deliverable_path, deliverable_payload)

    # Independent Sauron audit over the written deliverable and shared WorkspaceLedger.
    sauron_receipt = audit_deliverable_evidence(
        deliverable_path,
        ledger_dir=resolved_ledger_dir,
    )
    sauron_receipt_file_sha256 = _write_json(sauron_receipt_path, sauron_receipt)

    attach_artifact_idempotent(ledger, deliverable_path, kind="other", producer="md-campaign")
    attach_artifact_idempotent(ledger, sauron_receipt_path, kind="receipt", producer="md-campaign")
    ledger.append_event(
        "dmta_campaign_completed",
        {
            "campaign_id": cid,
            "deliverable_path": str(deliverable_path),
            "deliverable_sha256": deliverable_sha256,
            "sauron_passed": bool(sauron_receipt.get("passed")),
            "sauron_receipt_sha256": sauron_receipt.get("receipt_sha256"),
            "survivor_ids": survivor_ids,
            "vetoed_count": len(vetoed_candidates),
        },
    )

    ok = len(stage_errors) == 0 and bool(sauron_receipt.get("passed"))
    return {
        **campaign,
        "ok": ok,
        "output_dir": str(out_root),
        "deliverable_path": str(deliverable_path),
        "deliverable_sha256": deliverable_sha256,
        "sauron_receipt_path": str(sauron_receipt_path),
        "sauron_receipt_file_sha256": sauron_receipt_file_sha256,
        "sauron_receipt": sauron_receipt,
        "survivor_ids": survivor_ids,
        "survivors": survivors,
        "vetoed_candidates": vetoed_candidates,
        "molcat_veto_gates": veto_gates,
        "shortlist_hypotheses_created": shortlist_hypotheses_created,
        "stages": {
            "origin_to_cat": stage1_report,
            "cat_to_prism_round1": stage2_report,
            "prism_to_cat": stage3_report,
            "cat_to_prism_round2": stage4_round2_preflight,
            "cat_to_origin": stage4_sourcing,
        },
        "errors": stage_errors,
        "created_utc": created_ts,
    }
