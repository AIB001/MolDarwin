"""GEPA Instance-Level Continuous Pareto Archive, SkillNEO Stepping-Stones, SkillAdam & SkillGrad."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ARCHIVE_SCHEMA = "md-evo-archive/1"
_NON_SUBMETRIC_KEYS = frozenset(
    {"primary", "passed", "wall_s", "admet_calls", "boltz_calls", "cli_errors"}
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _extract_fitness_from_spec(
    grade_payload: dict[str, Any] | None,
    fitness_spec: dict[str, Any],
    *,
    wall_s: float,
    admet_calls: int,
    boltz_calls: int,
    passed: bool,
    steps_frac: float,
) -> dict[str, float]:
    steps = (grade_payload or {}).get("steps") or []
    numeric_steps = [
        float(s["result"])
        for s in steps
        if isinstance(s.get("result"), (int, float)) and not isinstance(s.get("result"), bool)
    ]
    counters = {
        "wall_s": float(wall_s),
        "admet_calls": float(admet_calls),
        "boltz_calls": float(boltz_calls),
        "steps_frac": float(steps_frac),
        "passed": 1.0 if passed else 0.0,
    }

    extracted: dict[str, float] = {}
    metrics_cfg = fitness_spec.get("metrics") or {}
    for m_name, rule in metrics_cfg.items():
        if not isinstance(rule, dict):
            continue
        default_val = float(rule.get("default", 0.0))
        val = default_val
        if "step_contains" in rule:
            needle = str(rule["step_contains"]).lower()
            for s in steps:
                sname = str(s.get("name", "")).lower()
                sres = s.get("result")
                if (
                    needle in sname
                    and isinstance(sres, (int, float))
                    and not isinstance(sres, bool)
                ):
                    val = float(sres)
                    break
        elif "step_index" in rule:
            idx = int(rule["step_index"])
            if 0 <= idx < len(numeric_steps):
                val = numeric_steps[idx]
        elif "step_passed_contains" in rule:
            needle = str(rule["step_passed_contains"]).lower()
            matched = [s for s in steps if needle in str(s.get("name", "")).lower()]
            if matched:
                val = 1.0 if all(s.get("status") == "passed" for s in matched) else 0.0
        elif "counter" in rule:
            cname = str(rule["counter"])
            raw_c = counters.get(cname, default_val)
            if "efficiency_cap" in rule:
                cap = float(rule["efficiency_cap"])
                val = max(0.0, 1.0 - (raw_c / cap)) if cap > 0 else 0.0
            else:
                val = raw_c
        extracted[m_name] = round(val, 4)

    lookup = {**counters, **extracted}
    prim_cfg = fitness_spec.get("primary") or {}
    mode = str(prim_cfg.get("mode", "first")).lower()
    keys = [str(k) for k in (prim_cfg.get("keys") or list(extracted.keys()))]

    if mode == "min" and keys:
        primary = min(lookup.get(k, 0.0) for k in keys)
    elif mode == "max" and keys:
        primary = max(lookup.get(k, 0.0) for k in keys)
    elif mode == "mean" and keys:
        primary = sum(lookup.get(k, 0.0) for k in keys) / len(keys)
    elif mode in ("weighted_sum", "pass_or_weighted"):
        weights = prim_cfg.get("weights") or {}
        wsum = sum(float(w) * lookup.get(str(k), 0.0) for k, w in weights.items())
        if mode == "pass_or_weighted":
            pass_val = float(prim_cfg.get("pass_value", 1.0))
            fail_cap = float(prim_cfg.get("fail_cap", 0.99))
            primary = pass_val if passed else min(fail_cap, wsum)
        else:
            primary = wsum
    elif keys:
        primary = lookup.get(keys[0], steps_frac)
    else:
        primary = 1.0 if passed else steps_frac

    result: dict[str, float] = {
        "primary": round(float(primary), 4),
        "steps_frac": round(steps_frac, 4),
        **extracted,
        "passed": 1.0 if passed else 0.0,
        "wall_s": round(wall_s, 1),
    }
    for cname in fitness_spec.get("include_counters") or ():
        cname_s = str(cname)
        if cname_s in counters and cname_s not in result:
            result[cname_s] = counters[cname_s]
    return result


def extract_task_fitness(
    pack_id: str,
    grade_payload: dict[str, Any] | None,
    *,
    wall_s: float = 0.0,
    admet_calls: int = 0,
    boltz_calls: int = 0,
    passed_override: bool | None = None,
    fitness_spec: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Extract continuous domain-specific fitness vector from official grader steps."""
    steps = (grade_payload or {}).get("steps") or []
    passed = (
        bool(passed_override)
        if passed_override is not None
        else ((grade_payload or {}).get("status") == "passed")
    )
    ok_steps = sum(1 for s in steps if s.get("status") == "passed")
    steps_frac = (ok_steps / len(steps)) if steps else (1.0 if passed else 0.0)

    if fitness_spec:
        return _extract_fitness_from_spec(
            grade_payload,
            fitness_spec,
            wall_s=wall_s,
            admet_calls=admet_calls,
            boltz_calls=boltz_calls,
            passed=passed,
            steps_frac=steps_frac,
        )

    if pack_id == "pack-ligand-sar":
        rec = 0.0
        spec = 0.0
        for s in steps:
            name = str(s.get("name", ""))
            val = s.get("result")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                if "Recall" in name:
                    rec = float(val)
                elif "Specificity" in name:
                    spec = float(val)
        return {
            "primary": round(min(rec, spec), 4),
            "recall": round(rec, 4),
            "specificity": round(spec, 4),
            "passed": 1.0 if passed else 0.0,
            "wall_s": round(wall_s, 1),
        }

    if pack_id == "pack-pocket-mapping":
        match_frac = 0.0
        for s in steps:
            val = s.get("result")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                match_frac = float(val)
                break
        return {
            "primary": round(match_frac, 4),
            "match_frac": round(match_frac, 4),
            "passed": 1.0 if passed else 0.0,
            "wall_s": round(wall_s, 1),
        }

    if pack_id == "pack-scaffold-hopping":
        jac = 0.0
        for s in steps:
            if "Interaction Similarity" in str(s.get("name", "")):
                val = s.get("result")
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    jac = float(val)
        primary = 1.0 if passed else min(0.99, 0.85 * jac + 0.15 * steps_frac)
        return {
            "primary": round(primary, 4),
            "interaction_jaccard": round(jac, 4),
            "steps_frac": round(steps_frac, 4),
            "passed": 1.0 if passed else 0.0,
            "boltz_calls": float(boltz_calls),
            "wall_s": round(wall_s, 1),
        }

    if pack_id == "pack-lead-optimization":
        admet_eff = max(0.0, 1.0 - (admet_calls / 15.0))
        primary = (1.0 + 0.2 * admet_eff) if passed else (0.8 * steps_frac)
        return {
            "primary": round(primary, 4),
            "steps_frac": round(steps_frac, 4),
            "admet_efficiency": round(admet_eff, 4),
            "admet_calls": float(admet_calls),
            "boltz_calls": float(boltz_calls),
            "passed": 1.0 if passed else 0.0,
            "wall_s": round(wall_s, 1),
        }

    # pack-fbdd & fallback
    hard_pass = 1.0
    for s in steps:
        if "Hard Constraints" in str(s.get("name", "")) and s.get("status") != "passed":
            hard_pass = 0.0
    primary = (
        1.0
        if passed
        else round(0.75 * steps_frac + 0.25 * (1.0 if boltz_calls > 0 else 0.0), 4)
    )
    return {
        "primary": round(primary, 4),
        "steps_frac": round(steps_frac, 4),
        "hard_pass": hard_pass,
        "boltz_calls": float(boltz_calls),
        "passed": 1.0 if passed else 0.0,
        "wall_s": round(wall_s, 1),
    }


def _prism_report_counts(report: Mapping[str, Any]) -> tuple[int, int, set[str]]:
    """Extract (evaluated_count, converged_count, validated_survivor_ids) from a prism-to-cat mapping."""
    meas_list = [m for m in (report.get("measurements") or []) if isinstance(m, Mapping)]
    fb = report.get("dmta_feedback") if isinstance(report.get("dmta_feedback"), Mapping) else {}

    by_pid: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    eval_ids: set[str] = set()
    for m in meas_list:
        pid = str(m.get("parent_id") or "").strip()
        if pid:
            eval_ids.add(pid)
            by_pid[pid].append(m)

    for ev in fb.get("falsification_events") or []:
        if isinstance(ev, Mapping) and str(ev.get("parent_id") or "").strip():
            eval_ids.add(str(ev["parent_id"]).strip())
    val_ids = {
        str(pid).strip() for pid in (fb.get("validated_survivor_ids") or []) if str(pid).strip()
    }
    eval_ids.update(val_ids)

    gen = report.get("generation")
    if isinstance(gen, Mapping):
        for acc in gen.get("accepted") or []:
            if isinstance(acc, Mapping) and str(acc.get("parent_id") or "").strip():
                eval_ids.add(str(acc["parent_id"]).strip())

    if "candidate_feedback" in fb:
        decisions = {r["parent_id"]: r["direction"] for r in fb["candidate_feedback"]}
        return (
            len(eval_ids.union(decisions)),
            sum(d in {"positive", "negative"} for d in decisions.values()),
            {pid for pid, direction in decisions.items() if direction == "positive"},
        )

    converged_ids: set[str] = set()
    for pid, recs in by_pid.items():
        has_measured = any(str(r.get("evidence_class") or "") == "measured_here" for r in recs)
        has_diag_downgrade = any(
            isinstance(r.get("metadata"), Mapping) and bool(r["metadata"].get("diagnostic_only"))
            for r in recs
        )
        if has_measured and not has_diag_downgrade:
            converged_ids.add(pid)
    if not by_pid and val_ids:
        converged_ids.update(val_ids)

    return len(eval_ids), len(converged_ids), val_ids


def extract_physics_campaign_fitness(
    campaign_or_feedback: Mapping[str, Any],
    *,
    wall_s: float = 0.0,
) -> dict[str, float]:
    """Compute continuous domain-agnostic physical discovery fitness from DMTA/PRISM reports or rows."""
    if not isinstance(campaign_or_feedback, Mapping):
        raise TypeError(
            f"campaign_or_feedback must be a mapping, got {type(campaign_or_feedback).__name__}"
        )

    resolved_wall = float(wall_s)
    if resolved_wall <= 0.0:
        for wkey in ("wall_s", "wall_time_s", "wall_seconds"):
            wval = campaign_or_feedback.get(wkey)
            if isinstance(wval, (int, float)) and not isinstance(wval, bool):
                resolved_wall = float(wval)
                break
        if resolved_wall <= 0.0 and isinstance(campaign_or_feedback.get("cost"), Mapping):
            cost_map = campaign_or_feedback["cost"]
            for wkey in ("wall_s", "wall_seconds", "wall_time_s"):
                wval = cost_map.get(wkey)
                if isinstance(wval, (int, float)) and not isinstance(wval, bool):
                    resolved_wall = float(wval)
                    break

    control_gate = campaign_or_feedback.get("control_gate")
    control_failed = (
        (isinstance(control_gate, Mapping) and control_gate.get("passed_gate") is False)
        or (isinstance(control_gate, Mapping) and control_gate.get("passed") is False)
        or control_gate is False
    )

    schema = str(campaign_or_feedback.get("schema") or "").strip()
    sauron_rec = campaign_or_feedback.get("sauron_receipt")

    evaluated_count = 0
    converged_count = 0
    validated_survivor_count = 0
    survivor_rate: float | None = None
    convergence_rate: float | None = None

    if schema == "md-multilevel-physics-rsi/1":
        campaign_or_feedback = campaign_or_feedback["l0_bundle"]
        schema = campaign_or_feedback["schema"]

    if schema == "md-physics-feedback-bundle/1" or (
        isinstance(campaign_or_feedback.get("candidates"), list)
        and any(
            isinstance(c, Mapping) and "physically_viable" in c
            for c in (campaign_or_feedback.get("candidates") or [])
        )
    ):
        cands = [
            c for c in (campaign_or_feedback.get("candidates") or []) if isinstance(c, Mapping)
        ]
        evaluated_count = len(cands)
        converged_cands = [
            c
            for c in cands
            if c.get("physically_viable") is not None
            and bool(c.get("protocol_converged")) and bool(c.get("l0_passed", True))
        ]
        converged_count = len(converged_cands)
        validated_survivor_count = sum(
            1 for c in converged_cands
            if bool(c.get("physically_viable")) and c.get("campaign_review_eligible") is not False
        )
        ok_flag = bool(campaign_or_feedback.get("ok", True))
        sauron_passed = (
            bool(sauron_rec.get("passed"))
            if isinstance(sauron_rec, Mapping)
            else bool(campaign_or_feedback.get("sauron_passed", True))
        )
    elif (
        schema == "md-dmta-campaign/1"
        or "stages" in campaign_or_feedback
        or "campaign_summary" in campaign_or_feedback
    ):
        ok_flag = (
            bool(campaign_or_feedback["ok"])
            if "ok" in campaign_or_feedback
            else not bool(campaign_or_feedback.get("errors"))
        )
        if isinstance(sauron_rec, Mapping):
            sauron_passed = bool(sauron_rec.get("passed"))
        elif "sauron_passed" in campaign_or_feedback:
            sauron_passed = bool(campaign_or_feedback["sauron_passed"])
        elif "ok" in campaign_or_feedback:
            sauron_passed = bool(campaign_or_feedback["ok"])
        else:
            sauron_passed = bool(campaign_or_feedback.get("claims"))

        stages = (
            campaign_or_feedback.get("stages")
            if isinstance(campaign_or_feedback.get("stages"), Mapping)
            else {}
        )
        p2c = stages.get("prism_to_cat") if isinstance(stages.get("prism_to_cat"), Mapping) else None
        survivors = [
            s for s in (campaign_or_feedback.get("survivors") or []) if isinstance(s, Mapping)
        ]
        vetoed = [
            v
            for v in (campaign_or_feedback.get("vetoed_candidates") or [])
            if isinstance(v, Mapping)
        ]

        feedback = campaign_or_feedback.get("dmta_feedback")
        if p2c is None and isinstance(feedback, Mapping) and "candidate_feedback" in feedback:
            p2c = {"dmta_feedback": feedback}
        if p2c is not None:
            evaluated_count, converged_count, val_ids = _prism_report_counts(p2c)
            if "survivor_ids" in campaign_or_feedback and isinstance(
                campaign_or_feedback.get("survivor_ids"), list
            ):
                camp_surv_set = {
                    str(x).strip()
                    for x in (campaign_or_feedback.get("survivor_ids") or [])
                    if str(x).strip()
                }
                val_ids &= camp_surv_set
            review = campaign_or_feedback.get("round2_retriage")
            if isinstance(review, Mapping) and "priority_review_ids" in review:
                val_ids.intersection_update(review["priority_review_ids"])
            if not val_ids and survivors and "candidate_feedback" not in (p2c.get("dmta_feedback") or {}):
                val_ids = {
                    str(s.get("parent_id")).strip()
                    for s in survivors
                    if s.get("has_measured_here") and str(s.get("parent_id") or "").strip()
                }
            validated_survivor_count = len(val_ids)
            if evaluated_count == 0:
                evaluated_count = len(survivors) + len(vetoed)
        else:
            claims = [
                c for c in (campaign_or_feedback.get("claims") or []) if isinstance(c, Mapping)
            ]
            measured_pids = {
                str(c.get("parent_id")).strip()
                for c in claims
                if c.get("evidence_class") == "measured_here"
                and str(c.get("parent_id") or "").strip()
            }
            if survivors:
                if any("has_measured_here" in s for s in survivors) or measured_pids:
                    validated_survivor_count = sum(
                        1
                        for s in survivors
                        if bool(s.get("has_measured_here"))
                        or str(s.get("parent_id") or "").strip() in measured_pids
                    )
                else:
                    validated_survivor_count = len(survivors)
            elif isinstance(campaign_or_feedback.get("survivor_ids"), list):
                validated_survivor_count = len(campaign_or_feedback.get("survivor_ids") or [])

            evaluated_count = len(survivors) + len(vetoed)
            csum = (
                campaign_or_feedback.get("campaign_summary")
                if isinstance(campaign_or_feedback.get("campaign_summary"), Mapping)
                else {}
            )
            if evaluated_count == 0:
                evaluated_count = int(
                    csum.get("round1_prism_escalated_count")
                    or csum.get("round1_accepted_count")
                    or validated_survivor_count
                )
            prism_falsified = sum(
                1
                for v in vetoed
                if any(
                    "PRISM_FALSIFICATION" in str(r) or "POSE_HYPOTHESIS_FALSIFIED" in str(r)
                    for r in (v.get("veto_reasons") or [])
                )
            )
            if prism_falsified == 0 and csum.get("prism_falsified_count"):
                prism_falsified = int(csum["prism_falsified_count"])
            converged_count = min(
                max(evaluated_count, validated_survivor_count),
                validated_survivor_count + prism_falsified,
            )
    elif (
        schema == "md-bridge-prism-to-cat/1"
        or "dmta_feedback" in campaign_or_feedback
        or isinstance(campaign_or_feedback.get("measurements"), list)
    ):
        ok_flag = bool(campaign_or_feedback.get("ok", True))
        sauron_passed = (
            bool(sauron_rec.get("passed"))
            if isinstance(sauron_rec, Mapping)
            else bool(campaign_or_feedback.get("sauron_passed", ok_flag))
        )
        evaluated_count, converged_count, val_ids = _prism_report_counts(campaign_or_feedback)
        validated_survivor_count = len(val_ids)
    elif schema == "md-dmta-feedback/1" or "validated_survivor_ids" in campaign_or_feedback:
        val_list = campaign_or_feedback.get("validated_survivor_ids") or []
        validated_survivor_count = len(val_list) if isinstance(val_list, list) else 0
        falsified_n = int(
            campaign_or_feedback.get("falsified_count")
            or len(campaign_or_feedback.get("falsification_events") or [])
        )
        evaluated_count = int(
            campaign_or_feedback.get("evaluated_count")
            or campaign_or_feedback.get("prism_evaluated_count")
            or (validated_survivor_count + falsified_n)
        )
        converged_count = int(
            campaign_or_feedback.get("converged_count") or evaluated_count
        )
        if "candidate_feedback" in campaign_or_feedback:
            evaluated_count, converged_count, val_ids = _prism_report_counts(
                {"dmta_feedback": campaign_or_feedback}
            )
            validated_survivor_count = len(val_ids)
        ok_flag = bool(campaign_or_feedback.get("ok", True))
        sauron_passed = (
            bool(sauron_rec.get("passed"))
            if isinstance(sauron_rec, Mapping)
            else bool(campaign_or_feedback.get("sauron_passed", ok_flag))
        )
    else:
        # Physics episode row or custom summary mapping
        ok_flag = bool(
            campaign_or_feedback.get("ok", campaign_or_feedback.get("passed", False))
        )
        if isinstance(sauron_rec, Mapping):
            sauron_passed = bool(sauron_rec.get("passed"))
        elif "sauron_passed" in campaign_or_feedback:
            sauron_passed = bool(campaign_or_feedback["sauron_passed"])
        else:
            sauron_passed = bool(campaign_or_feedback.get("passed", ok_flag))

        for ek in (
            "evaluated_count",
            "evaluated_candidates",
            "prism_evaluated_count",
            "total_evaluated",
            "candidate_count",
        ):
            if isinstance(campaign_or_feedback.get(ek), (int, float)) and not isinstance(
                campaign_or_feedback.get(ek), bool
            ):
                evaluated_count = int(campaign_or_feedback[ek])
                break

        for vk in ("validated_survivor_count", "validated_survivors", "survivor_count"):
            if isinstance(campaign_or_feedback.get(vk), (int, float)) and not isinstance(
                campaign_or_feedback.get(vk), bool
            ):
                validated_survivor_count = int(campaign_or_feedback[vk])
                break
        if validated_survivor_count == 0 and isinstance(
            campaign_or_feedback.get("survivor_ids"), list
        ):
            validated_survivor_count = len(campaign_or_feedback["survivor_ids"])

        for ck in ("converged_count", "converged_candidates", "measured_here_count"):
            if isinstance(campaign_or_feedback.get(ck), (int, float)) and not isinstance(
                campaign_or_feedback.get(ck), bool
            ):
                converged_count = int(campaign_or_feedback[ck])
                break

        raw_sr = campaign_or_feedback.get("survivor_rate")
        if isinstance(raw_sr, (int, float)) and not isinstance(raw_sr, bool):
            survivor_rate = max(0.0, min(1.0, float(raw_sr)))
            if validated_survivor_count == 0 and survivor_rate > 0.0:
                validated_survivor_count = (
                    max(1, int(round(survivor_rate * evaluated_count)))
                    if evaluated_count > 0
                    else 1
                )
        raw_cr = campaign_or_feedback.get("convergence_rate")
        if isinstance(raw_cr, (int, float)) and not isinstance(raw_cr, bool):
            convergence_rate = max(0.0, min(1.0, float(raw_cr)))

    if control_failed:
        ok_flag = False
        converged_count = 0
        validated_survivor_count = 0
        survivor_rate = 0.0
        convergence_rate = 0.0

    if survivor_rate is None:
        survivor_rate = (
            max(0.0, min(1.0, validated_survivor_count / evaluated_count))
            if evaluated_count > 0
            else 0.0
        )
    if convergence_rate is None:
        convergence_rate = (
            max(0.0, min(1.0, converged_count / evaluated_count))
            if evaluated_count > 0
            else 0.0
        )

    passed_val = (
        1.0 if (ok_flag and validated_survivor_count >= 1 and sauron_passed) else 0.0
    )
    primary = round(
        0.60 * survivor_rate + 0.25 * convergence_rate + 0.15 * passed_val, 4
    )
    return {
        "primary": primary,
        "survivor_rate": round(survivor_rate, 4),
        "convergence_rate": round(convergence_rate, 4),
        "passed": passed_val,
        "wall_s": round(resolved_wall, 1),
    }


def load_archive(pack_dir: Path, pack_id: str) -> dict[str, Any]:
    path = pack_dir / "archive.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "schema": ARCHIVE_SCHEMA,
        "pack_id": pack_id,
        "updated_utc": _utc_now_iso(),
        "variants": [],
    }


def save_archive(archive: dict[str, Any], pack_dir: Path) -> Path:
    archive["updated_utc"] = _utc_now_iso()
    path = pack_dir / "archive.json"
    path.write_text(json.dumps(archive, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _variant_cli_errors_value(
    variant: dict[str, Any], common_tasks: list[str]
) -> float | None:
    tf = variant.get("task_fitness") or {}
    per_task = [
        float(tf[t]["cli_errors"])
        for t in common_tasks
        if t in tf and isinstance(tf[t].get("cli_errors"), (int, float))
    ]
    if per_task:
        return sum(per_task) / len(per_task)
    top_err = variant.get("cli_errors")
    if isinstance(top_err, (int, float)) and not isinstance(top_err, bool):
        return float(top_err)
    if isinstance(top_err, list):
        return float(len(top_err))
    return None


def _detect_stepping_stones(
    variants: list[dict[str, Any]],
    frontier_set: set[str],
    *,
    min_delta: float = 0.05,
) -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
    """SkillNEO: retain non-frontier variants that improved >=1 structural/process sub-metric."""
    by_id = {str(v["variant_id"]): v for v in variants}
    stepping_stone_ids: list[str] = []
    stepping_stones: dict[str, list[dict[str, Any]]] = {}

    for v in variants:
        vid = str(v["variant_id"])
        if vid in frontier_set:
            continue
        parent_ids = [str(p) for p in (v.get("parent_ids") or []) if str(p) in by_id]
        if not parent_ids:
            continue

        improvements: list[dict[str, Any]] = []
        v_tf = v.get("task_fitness") or {}
        v_proc = v.get("process_metrics") or {}

        for pid in parent_ids:
            p = by_id[pid]
            p_tf = p.get("task_fitness") or {}
            p_proc = p.get("process_metrics") or {}
            common = sorted(set(v_tf) & set(p_tf))

            # 1. Higher-is-better task_fitness sub-metrics over common tasks
            if common:
                sub_keys = sorted(
                    {
                        k
                        for t in common
                        for k in (set(v_tf[t]) & set(p_tf[t]))
                        if k not in _NON_SUBMETRIC_KEYS
                        and isinstance(v_tf[t].get(k), (int, float))
                        and isinstance(p_tf[t].get(k), (int, float))
                        and not isinstance(v_tf[t].get(k), bool)
                        and not isinstance(p_tf[t].get(k), bool)
                    }
                )
                for m in sub_keys:
                    c_mean = sum(float(v_tf[t][m]) for t in common) / len(common)
                    p_mean = sum(float(p_tf[t][m]) for t in common) / len(common)
                    delta = c_mean - p_mean
                    if delta >= min_delta - 1e-9:
                        improvements.append(
                            {
                                "parent_id": pid,
                                "metric": m,
                                "direction": "higher",
                                "parent_value": round(p_mean, 4),
                                "child_value": round(c_mean, 4),
                                "delta": round(delta, 4),
                            }
                        )

            # 2. Higher-is-better top-level process_metrics (SkillCoach scores)
            for m in sorted(set(v_proc) & set(p_proc)):
                cv, pv = v_proc.get(m), p_proc.get(m)
                if (
                    isinstance(cv, (int, float))
                    and isinstance(pv, (int, float))
                    and not isinstance(cv, bool)
                    and not isinstance(pv, bool)
                ):
                    delta = float(cv) - float(pv)
                    if delta >= min_delta - 1e-9:
                        improvements.append(
                            {
                                "parent_id": pid,
                                "metric": m,
                                "direction": "higher",
                                "parent_value": round(float(pv), 4),
                                "child_value": round(float(cv), 4),
                                "delta": round(delta, 4),
                            }
                        )

            # 3. Lower-is-better cli_errors reduction
            c_err = _variant_cli_errors_value(v, common)
            p_err = _variant_cli_errors_value(p, common)
            if c_err is not None and p_err is not None:
                reduction = p_err - c_err
                if reduction >= min_delta - 1e-9:
                    improvements.append(
                        {
                            "parent_id": pid,
                            "metric": "cli_errors",
                            "direction": "lower",
                            "parent_value": round(p_err, 4),
                            "child_value": round(c_err, 4),
                            "delta": round(-reduction, 4),
                        }
                    )

        if improvements:
            stepping_stone_ids.append(vid)
            stepping_stones[vid] = improvements

    return stepping_stone_ids, stepping_stones


def compute_pareto_frontier(
    variants: list[dict[str, Any]],
    *,
    stepping_stone_min_delta: float = 0.05,
) -> dict[str, Any]:
    """GEPA instance-level Pareto frontier + SkillNEO stepping-stone retention."""
    if not variants:
        return {
            "frontier_ids": [],
            "dominated_ids": [],
            "stepping_stone_ids": [],
            "stepping_stones": {},
            "best_by_task": {},
            "crossover_pair": None,
        }

    all_tasks = sorted({tid for v in variants for tid in (v.get("task_fitness") or {})})
    best_by_task: dict[str, dict[str, Any]] = {}
    frontier_set: set[str] = set()

    for tid in all_tasks:
        scored: list[tuple[float, float, float, str]] = []
        for v in variants:
            tf = (v.get("task_fitness") or {}).get(tid)
            if not tf:
                continue
            scored.append(
                (
                    float(tf.get("passed", 0.0)),
                    float(tf.get("primary", 0.0)),
                    -float(tf.get("wall_s", 0.0)),
                    str(v["variant_id"]),
                )
            )
        if not scored:
            continue
        scored.sort(reverse=True)
        top_pass, top_prim = scored[0][0], scored[0][1]
        winners = [
            vid
            for p, prim, _, vid in scored
            if p == top_pass and abs(prim - top_prim) <= 1e-4
        ]
        frontier_set.update(winners)
        best_by_task[tid] = {
            "best_passed": bool(top_pass >= 1.0),
            "best_primary": round(top_prim, 4),
            "winners": winners,
        }

    frontier_ids = [str(v["variant_id"]) for v in variants if str(v["variant_id"]) in frontier_set]
    dominated_ids = [
        str(v["variant_id"]) for v in variants if str(v["variant_id"]) not in frontier_set
    ]
    stepping_stone_ids, stepping_stones = _detect_stepping_stones(
        variants, frontier_set, min_delta=stepping_stone_min_delta
    )

    # Select most complementary pair on the Pareto frontier for GEPA crossover
    crossover_pair: dict[str, Any] | None = None
    front_vars = [v for v in variants if str(v["variant_id"]) in frontier_set]
    best_comp = (0, 0.0)
    for i in range(len(front_vars)):
        for j in range(i + 1, len(front_vars)):
            va, vb = front_vars[i], front_vars[j]
            fa, fb = va.get("task_fitness") or {}, vb.get("task_fitness") or {}
            common = sorted(set(fa) & set(fb))
            a_better = [
                t for t in common if float(fa[t]["primary"]) > float(fb[t]["primary"]) + 0.015
            ]
            b_better = [
                t for t in common if float(fb[t]["primary"]) > float(fa[t]["primary"]) + 0.015
            ]
            if a_better and b_better:
                comp_score = (min(len(a_better), len(b_better)), len(a_better) + len(b_better))
                if comp_score > best_comp:
                    best_comp = comp_score
                    crossover_pair = {
                        "parent_a": va["variant_id"],
                        "parent_b": vb["variant_id"],
                        "a_stronger_tasks": a_better,
                        "b_stronger_tasks": b_better,
                    }

    return {
        "frontier_ids": frontier_ids,
        "dominated_ids": dominated_ids,
        "stepping_stone_ids": stepping_stone_ids,
        "stepping_stones": stepping_stones,
        "best_by_task": best_by_task,
        "crossover_pair": crossover_pair,
    }


def compute_failure_momentum(
    history_findings: list[dict[str, Any]],
    *,
    min_recurrence: int = 2,
    decay: float = 0.7,
) -> dict[str, Any]:
    """SkillGrad momentum smoother: trigger structural edits only on recurring failure classes."""
    if min_recurrence < 1:
        raise ValueError(f"min_recurrence must be >= 1, got {min_recurrence}")
    if not (0.0 < decay <= 1.0):
        raise ValueError(f"decay must be in (0, 1], got {decay}")

    # Normalize into chronological step buckets: list of (class -> count, class -> set[task_id])
    buckets: list[tuple[dict[str, int], dict[str, set[str]]]] = []
    has_snapshots = any(
        isinstance(item, dict) and ("finding_summary" in item or "findings" in item)
        for item in history_findings
    )

    if has_snapshots:
        for snap in history_findings:
            if not isinstance(snap, dict):
                continue
            counts: dict[str, int] = defaultdict(int)
            tasks_map: dict[str, set[str]] = defaultdict(set)
            summary = snap.get("finding_summary")
            if isinstance(summary, dict):
                for cls_name, cnt in summary.items():
                    c = int(cnt or 0)
                    if c > 0:
                        counts[str(cls_name)] += c
            for f in snap.get("findings") or []:
                if not isinstance(f, dict):
                    continue
                cls_name = str(
                    f.get("type") or f.get("problem_class") or f.get("failure_class") or ""
                ).strip()
                if not cls_name:
                    continue
                if not isinstance(summary, dict) or cls_name not in summary:
                    counts[cls_name] += 1
                tid = str(f.get("task_id", "")).strip()
                if tid:
                    tasks_map[cls_name].add(tid)
            buckets.append((dict(counts), {k: set(v) for k, v in tasks_map.items()}))
    else:
        # Flat list of finding records; group by run_id/generation/variant_id if present
        grouped: dict[str, tuple[dict[str, int], dict[str, set[str]]]] = {}
        group_order: list[str] = []
        for idx, item in enumerate(history_findings):
            if not isinstance(item, dict):
                continue
            cls_name = str(
                item.get("type") or item.get("problem_class") or item.get("failure_class") or ""
            ).strip()
            if not cls_name:
                continue
            run_key = (
                str(item.get("run_id") or item.get("generation") or item.get("variant_id") or "")
                .strip()
            )
            bucket_key = run_key if run_key else f"__item_{idx}"
            if bucket_key not in grouped:
                grouped[bucket_key] = (defaultdict(int), defaultdict(set))
                group_order.append(bucket_key)
            cnt_map, t_map = grouped[bucket_key]
            cnt_map[cls_name] += int(item.get("count", 1))
            tid = str(item.get("task_id", "")).strip()
            if tid:
                t_map[cls_name].add(tid)
        for key in group_order:
            cnt_map, t_map = grouped[key]
            buckets.append((dict(cnt_map), {k: set(v) for k, v in t_map.items()}))

    all_classes = sorted({cls for cnts, _ in buckets for cls in cnts})
    n_steps = len(buckets)
    by_class: dict[str, dict[str, Any]] = {}

    for cls_name in all_classes:
        recurrence = 0
        total_occ = 0
        momentum = 0.0
        tasks: set[str] = set()
        for step_idx, (cnts, t_map) in enumerate(buckets):
            c = cnts.get(cls_name, 0)
            if c > 0:
                recurrence += 1
                total_occ += c
                age = (n_steps - 1) - step_idx
                momentum += c * (decay**age)
                tasks.update(t_map.get(cls_name, set()))
        by_class[cls_name] = {
            "recurrence": recurrence,
            "total_occurrences": total_occ,
            "momentum": round(momentum, 4),
            "actionable": recurrence >= min_recurrence,
            "recent_tasks": sorted(tasks)[:10],
        }

    actionable_classes = sorted(
        [c for c, info in by_class.items() if info["actionable"]],
        key=lambda c: (-by_class[c]["momentum"], -by_class[c]["recurrence"], c),
    )
    suppressed_classes = sorted(
        [c for c, info in by_class.items() if not info["actionable"]],
        key=lambda c: (-by_class[c]["momentum"], c),
    )

    return {
        "ok": True,
        "schema": "md-evo-failure-momentum/1",
        "min_recurrence": min_recurrence,
        "decay": decay,
        "history_steps": n_steps,
        "should_trigger_structural_edit": len(actionable_classes) > 0,
        "actionable_classes": actionable_classes,
        "suppressed_classes": suppressed_classes,
        "by_class": by_class,
    }


def compute_volatility_budget(variants: list[dict[str, Any]]) -> dict[str, Any]:
    """SkillAdam-inspired volatility tracker: damp edit budget when continuous metrics oscillate."""
    if len(variants) < 2:
        return {
            "oscillating_metrics": [],
            "volatility_index": 0.0,
            "recommended_max_edits": 2,
            "recommendation": "explore_targeted_delta",
        }

    # Gather per-variant means for continuous numeric metrics
    metric_names = sorted(
        {
            k
            for v in variants
            for tf in (v.get("task_fitness") or {}).values()
            for k in tf
            if k not in ("wall_s", "passed", "boltz_calls", "admet_calls", "cli_errors")
        }
    )

    series: dict[str, list[float]] = {}
    for m in metric_names:
        vals: list[float] = []
        for v in variants:
            tfs = (v.get("task_fitness") or {}).values()
            ms = [float(tf[m]) for tf in tfs if m in tf]
            if ms:
                vals.append(round(sum(ms) / len(ms), 4))
        if len(vals) >= 3:
            series[m] = vals

    oscillating: list[dict[str, Any]] = []
    vol_scores: list[float] = []
    for m, vals in series.items():
        d1 = vals[-2] - vals[-3]
        d2 = vals[-1] - vals[-2]
        # Sign flip with meaningful magnitude (> 0.03) indicates overshoot oscillation
        if d1 * d2 < 0 and min(abs(d1), abs(d2)) >= 0.03:
            osc_mag = math.sqrt(abs(d1 * d2))
            vol_scores.append(osc_mag)
            oscillating.append(
                {
                    "metric": m,
                    "recent_means": vals[-3:],
                    "delta_prev": round(d1, 4),
                    "delta_last": round(d2, 4),
                }
            )

    vol_idx = round(max(vol_scores) if vol_scores else 0.0, 4)
    if oscillating:
        return {
            "oscillating_metrics": oscillating,
            "volatility_index": vol_idx,
            "recommended_max_edits": 1,
            "recommendation": "damped_half_step_or_pareto_crossover",
        }

    # Check stagnation on primary mean across last 2 variants
    prim_means = [
        sum(float(tf["primary"]) for tf in (v.get("task_fitness") or {}).values())
        / max(len(v.get("task_fitness") or {}), 1)
        for v in variants[-2:]
    ]
    stagnant = abs(prim_means[-1] - prim_means[-2]) < 0.015
    return {
        "oscillating_metrics": [],
        "volatility_index": vol_idx,
        "recommended_max_edits": 2 if not stagnant else 3,
        "recommendation": "targeted_delta" if not stagnant else "structural_or_code_mutation",
    }


def upsert_archive_variant(
    archive: dict[str, Any],
    *,
    variant_id: str,
    parent_ids: list[str],
    task_fitness: dict[str, dict[str, float]],
    notes: str = "",
    code_mutations: list[str] | None = None,
    playbook_snapshot: dict[str, Any] | None = None,
    screen_reviews: dict[str, dict[str, Any]] | None = None,
    process_metrics: dict[str, float] | None = None,
    cli_errors: int | None = None,
) -> dict[str, Any]:
    """Insert or update a variant in the continuous Pareto archive and recompute frontier."""
    if not task_fitness:
        raise ValueError("Cannot update variant fitness without evaluated tasks")
    if screen_reviews and any(
        tid not in task_fitness or review.get("split") != "dev"
        for tid, review in screen_reviews.items()
    ):
        raise ValueError("Only evaluated development reviews may enter the archive")
    for tid, metrics in task_fitness.items():
        if not isinstance(tid, str) or not tid.strip() or not isinstance(metrics, Mapping) or not (
            isinstance(metrics.get("primary"), (int, float))
            and not isinstance(metrics["primary"], bool)
            and math.isfinite(metrics["primary"])
            and metrics.get("passed") in (0, 1)
        ):
            raise ValueError("Expected a task ID, finite primary fitness and binary outcome")
    n = len(task_fitness)
    passed_tasks = sorted(t for t, tf in task_fitness.items() if tf.get("passed", 0.0) >= 1.0)
    mean_primary = round(sum(tf["primary"] for tf in task_fitness.values()) / n, 4)
    mean_wall = round(sum(float(tf.get("wall_s", 0.0)) for tf in task_fitness.values()) / n, 1)

    entry: dict[str, Any] = {
        "variant_id": variant_id,
        "parent_ids": list(parent_ids),
        "recorded_utc": _utc_now_iso(),
        "evaluated_tasks": n,
        "passed_count": len(passed_tasks),
        "passed_tasks": passed_tasks,
        "mean_primary_fitness": mean_primary,
        "mean_wall_s": mean_wall,
        "notes": notes,
        "code_mutations": list(code_mutations or []),
        "task_fitness": task_fitness,
    }
    if playbook_snapshot is not None:
        entry["playbook_snapshot"] = playbook_snapshot
    if screen_reviews:
        entry["screen_reviews"] = screen_reviews
    if process_metrics is not None:
        entry["process_metrics"] = {k: round(float(val), 4) for k, val in process_metrics.items()}
    if cli_errors is not None:
        entry["cli_errors"] = int(cli_errors)

    variants = [v for v in archive.get("variants", []) if v.get("variant_id") != variant_id]
    variants.append(entry)
    archive["variants"] = variants

    frontier = compute_pareto_frontier(variants)
    vol = compute_volatility_budget(variants)
    frontier_set = set(frontier["frontier_ids"])
    stone_set = set(frontier["stepping_stone_ids"])
    for v in variants:
        vid = v["variant_id"]
        if vid in frontier_set:
            v["pareto_status"] = "pareto"
        elif vid in stone_set:
            v["pareto_status"] = "stepping_stone"
        else:
            v["pareto_status"] = "dominated"
    archive["pareto_summary"] = frontier
    archive["volatility"] = vol
    return entry
