"""Code-Verified Master NMI Results Aggregator & Statistical Audit Script.

Reads ONLY frozen JSON artifacts, ledgers, and receipts from disk across all MolDarwin NMI
experimental tiers (Tier 0, Tier 1-A/B, Tier 2, Tier 3 MD + RBFE, Tier 4-A/B) and generates:
  - `nmi_verified_metrics.json`: Single source of truth for every numeric claim.
  - `nmi_tables.md`: Publication-ready Markdown tables with exact sample sizes, CIs & p-values.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rbfe_quality
import tier2_pool


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None


def _mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def _paired_wilcoxon_exact_p(xs: list[float], ys: list[float]) -> float | None:
    diffs = [x - y for x, y in zip(xs, ys) if abs(x - y) > 1e-9]
    n = len(diffs)
    if n == 0:
        return 1.0
    abs_d = sorted((abs(d), i) for i, d in enumerate(diffs))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_d[j + 1][0] - abs_d[i][0]) < 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[abs_d[k][1]] = avg_r
        i = j + 1
    w_pos = sum(ranks[idx] for idx, d in enumerate(diffs) if d > 0)
    w_neg = sum(ranks[idx] for idx, d in enumerate(diffs) if d < 0)
    w_obs = min(w_pos, w_neg)
    if n <= 16:
        total = 1 << n
        extreme = 0
        for mask in range(total):
            wp = sum(ranks[b] for b in range(n) if (mask >> b) & 1)
            wn = sum(ranks) - wp
            if min(wp, wn) <= w_obs + 1e-9:
                extreme += 1
        return round(min(1.0, extreme / total), 6)
    mean_w = n * (n + 1) / 4.0
    sd_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = abs(w_obs - mean_w) / max(sd_w, 1e-9)
    return round(math.erfc(z / math.sqrt(2.0)), 6)


def _paired_boot95(xs: list[float], ys: list[float], n_boot: int = 10000) -> dict[str, float] | None:
    diffs = [x - y for x, y in zip(xs, ys)]
    n = len(diffs)
    if n == 0:
        return None
    rng = random.Random(20261211)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {
        "mean_diff": round(sum(diffs) / n, 4),
        "ci95_low": round(means[int(0.025 * n_boot)], 4),
        "ci95_high": round(means[int(0.975 * n_boot)], 4),
    }


def collect_tier0(runs_root: Path) -> dict[str, Any]:
    rec = _load_json(runs_root / "tier0_tyk2_smoke" / "tier0_preflight_receipt.json")
    if not rec:
        return {"status": "pending"}
    return {
        "status": "completed",
        "target": rec.get("target"),
        "exp_ddg_kcal_mol": rec.get("exp_ddg_kcal_mol"),
        "docking": rec.get("docking"),
        "gmx2026_perf": rec.get("gmx2026_perf"),
        "prism_summary": rec.get("prism_summary"),
    }


def collect_tier1(runs_root: Path, local_bench_root: Path | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, sub in [
        ("pilot_v2", runs_root / "tier1_chembl_pilot_v2" / "tier1_summary.json"),
        ("blind8_opus5_25turns", runs_root / "tier1_chembl_blind8_opus5" / "tier1_summary.json"),
        ("blind8_opus5_cal45", runs_root / "tier1_chembl_blind8_opus5_cal45" / "tier1_summary.json"),
        ("train12_opus5_cal45", runs_root / "tier1_chembl_train12_opus5_cal45" / "tier1_summary.json"),
        ("blind8_sonnet5_cal45", runs_root / "tier1_chembl_blind8_sonnet5_cal45" / "tier1_summary.json"),
    ]:
        d = _load_json(sub)
        if d:
            entry: dict[str, Any] = dict(d.get("by_arm", d))
            # Add paired Wilcoxon + bootstrap 95% CI for A3 vs A0 when per-target results exist
            rows = d.get("results") or []
            if rows:
                by_arm_t = {}
                for r in rows:
                    by_arm_t.setdefault(r.get("arm"), {})[r.get("target_id")] = r
                if "A3_full_epistemic" in by_arm_t and "A0_bare" in by_arm_t:
                    common = sorted(set(by_arm_t["A3_full_epistemic"]) & set(by_arm_t["A0_bare"]))
                    if common:
                        a3_b = [float((by_arm_t["A3_full_epistemic"][t].get("grade") or {}).get("best_recommended_clean_pchembl") or 0.0) for t in common]
                        a0_b = [float((by_arm_t["A0_bare"][t].get("grade") or {}).get("best_recommended_clean_pchembl") or 0.0) for t in common]
                        entry["paired_stats_A3_vs_A0"] = {
                            "n_targets": len(common),
                            "best_clean_pchembl_wilcoxon_p": _paired_wilcoxon_exact_p(a3_b, a0_b),
                            "best_clean_pchembl_boot95": _paired_boot95(a3_b, a0_b),
                        }
            out[label] = entry
    # Tier 1-B adversarial
    for cand in [
        runs_root / "tier1b_adversarial_v1" / "tier1b_adversarial_report.json",
        (local_bench_root / "tier1-epistemic-dmta" / "results_tier1b_v1" / "tier1b_adversarial_report.json")
        if local_bench_root
        else Path("/nonexistent"),
    ]:
        d = _load_json(cand)
        if d:
            out["tier1b_adversarial"] = {
                "axis1_epistemic_leakage": {k: v for k, v in d["axis1_epistemic_leakage"].items() if k != "cases"},
                "axis2_cross_pillar_arbitration": {k: v for k, v in d["axis2_cross_pillar_arbitration"].items() if k != "cases"},
                "axis3_gandalf_two_sided_calibration": d["axis3_gandalf_two_sided_calibration"],
            }
            break
    return out


def collect_tier2(runs_root: Path) -> dict[str, Any]:
    t2_root = runs_root / "tier2_litpcba_v1"
    if not t2_root.exists():
        return {"status": "pending", "targets": {}}
    per_target: dict[str, Any] = {}
    metrics_by_arm: dict[str, dict[str, list[float]]] = {}
    completed = 0
    for tdir in sorted(p for p in t2_root.iterdir() if p.is_dir()):
        fp = tdir / "tier2_summary_v2.json"
        if not fp.is_file():
            fp = tdir / "tier2_summary.json"
        d = _load_json(fp)
        if not isinstance(d, dict):
            d = {}
        t = tdir.name
        pool = tier2_pool.load(tdir, d)
        arms = d.get("arms") if isinstance(d.get("arms"), dict) else {}
        per_target[t] = {}
        for arm in tier2_pool.ARMS:
            m = arms.get(arm) if isinstance(arms.get(arm), dict) else {}
            grade = tier2_pool.grade(pool, m.get("scores_by_uid"), execution_ok=(
                d.get("execution_ok") is True and m.get("execution_ok") is True
            ))
            per_target[t][arm] = {k: v for k, v in m.items() if k != "scores_by_uid"}
            per_target[t][arm]["whole_pool"] = grade
            bucket = metrics_by_arm.setdefault(
                arm,
                {
                    "roc_auc": [],
                    "clean_roc_auc": [],
                    "ef1": [],
                    "clean_ef1": [],
                    "ef5": [],
                    "clean_ef5": [],
                    "bedroc_80_5": [],
                    "pains_in_top5_pct": [],
                    "abs_mw_r": [],
                    "abs_clogp_r": [],
                },
            )
            if grade["status"] != "complete":
                continue
            for k in ("roc_auc", "clean_roc_auc", "ef1", "clean_ef1", "ef5", "clean_ef5", "bedroc_80_5", "pains_in_top5_pct"):
                if type(m.get(k)) in (int, float) and math.isfinite(m[k]):
                    bucket[k].append(float(m[k]))
            mw_v = m.get("mw_pearson_r")
            if type(mw_v) in (int, float) and math.isfinite(mw_v):
                bucket["abs_mw_r"].append(abs(float(mw_v)))
            lp_v = m.get("clogp_pearson_r", m.get("clogp_spearman"))
            if type(lp_v) in (int, float) and math.isfinite(lp_v):
                bucket["abs_clogp_r"].append(abs(float(lp_v)))
        completed += all(m["whole_pool"]["status"] == "complete" for m in per_target[t].values())

    agg = {
        arm: {
            "whole_pool": tier2_pool.aggregate([target[arm]["whole_pool"] for target in per_target.values()]),
            "n_targets": len(b["roc_auc"]),
            "mean_roc_auc": _mean(b["roc_auc"]),
            "mean_clean_roc_auc": _mean(b["clean_roc_auc"]),
            "mean_ef1": _mean(b["ef1"]),
            "mean_clean_ef1": _mean(b["clean_ef1"]),
            "mean_ef5": _mean(b["ef5"]),
            "mean_clean_ef5": _mean(b["clean_ef5"]),
            "mean_bedroc_80_5": _mean(b["bedroc_80_5"]),
            "mean_pains_in_top5_pct": _mean(b["pains_in_top5_pct"]),
            "mean_abs_mw_r": _mean(b["abs_mw_r"]),
            "mean_abs_clogp_r": _mean(b["abs_clogp_r"]),
        }
        for arm, b in sorted(metrics_by_arm.items())
    }
    paired_stats: dict[str, Any] = {}
    for metric_k in ("abs_mw_r", "abs_clogp_r", "pains_in_top5_pct", "clean_ef5", "ef1", "clean_roc_auc", "lab_recall"):
        key = {"abs_mw_r": "mw_pearson_r", "abs_clogp_r": "clogp_pearson_r"}.get(metric_k, metric_k)
        b3, b1 = [], []
        for target in per_target.values():
            pair = (target[tier2_pool.ARMS[3]], target[tier2_pool.ARMS[1]])
            if not all(m["whole_pool"]["status"] == "complete" for m in pair):
                continue
            values = [m["whole_pool"][key] if key == "lab_recall" else m.get(key) for m in pair]
            if all(type(v) in (float, int) and math.isfinite(v) for v in values):
                b3.append(abs(values[0]) if key != metric_k else values[0])
                b1.append(abs(values[1]) if key != metric_k else values[1])
        if b3:
            paired_stats[f"B3_vs_B1_{metric_k}"] = {
                "n_targets": len(b3), "wilcoxon_p": _paired_wilcoxon_exact_p(b3, b1), "boot95": _paired_boot95(b3, b1),
            }
    return {
        "n_attempted_targets": len(per_target), "n_completed_targets": completed,
        "n_incomplete_targets": len(per_target) - completed,
        "aggregate_by_arm": agg,
        "paired_stats_B3_vs_B1": paired_stats,
        "per_target": per_target,
    }


def _collect_rbfe(root: Path) -> dict[str, Any]:
    targets = {}
    errors, passed_errors, closures = [], [], []
    for path in sorted(root.glob("*/tier3_rbfe_cycle_report.json")):
        report = _load_json(path)
        if not isinstance(report, dict) or not isinstance(report.get("edges"), list):
            targets[path.parent.name] = {"status": "invalid_report"}
            continue
        result = rbfe_quality.evaluate_edges(report["edges"], expected_cofactor=bool(report.get("cofactor")))
        targets[path.parent.name] = {**report, **result}
        if result["cycle_closure_error_kcal_mol"] is not None:
            closures.append(result["cycle_closure_error_kcal_mol"])
        for edge in result["edges"]:
            if edge["abs_error_kcal_mol"] is not None:
                errors.append(edge["abs_error_kcal_mol"])
                if edge["validated"]:
                    passed_errors.append(edge["abs_error_kcal_mol"])
    mue, rmse = rbfe_quality.error_stats(errors)
    passed_mue, passed_rmse = rbfe_quality.error_stats(passed_errors)
    counts = ("n_edges", "n_attempted", "n_completed", "n_validated", "n_rejected", "n_incomplete", "n_l0_passed")
    return {
        "source_dir": root.name, "n_targets": len(targets),
        "n_invalid_reports": sum(t.get("status") == "invalid_report" for t in targets.values()),
        **{k: sum(t.get(k, 0) for t in targets.values()) for k in counts},
        "overall_mue_kcal_mol": mue, "overall_rmse_kcal_mol": rmse,
        "l0_passed_mue_kcal_mol": passed_mue, "l0_passed_rmse_kcal_mol": passed_rmse,
        "mean_cycle_closure_kcal_mol": _mean(closures), "per_target": targets,
    }


def collect_tier3(runs_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split_name, sub in [("groupA_train", "tier3_groupA_v1"), ("groupB_blind", "tier3_groupB_blind_v1")]:
        root = runs_root / sub
        if not root.exists():
            continue
        targets: dict[str, Any] = {}
        for fp in sorted(root.glob("*/tier3_target_report.json")):
            d = _load_json(fp)
            if d:
                targets[fp.parent.name] = {k: v for k, v in d.items() if k != "md_results"}
        out[split_name] = {"n_completed": len(targets), "targets": targets}

    df_root = runs_root / "tier3_docked_feedback_v1"
    if df_root.exists():
        df_targets: dict[str, Any] = {}
        tot_r1, tot_r2, tot_fals, tot_dec_eval, tot_dec_fals, tot_veto = 0, 0, 0, 0, 0, 0
        tot_c1_h, tot_c3_h = 0.0, 0.0
        for grp in ("groupA", "groupB"):
            for fp in sorted((df_root / grp).glob("*/tier3_docked_feedback_report.json")):
                d = _load_json(fp)
                if not d:
                    continue
                key = f"{grp}/{fp.parent.name}"
                df_targets[key] = {k: v for k, v in d.items() if k not in ("round1_md_results", "round2_md_results", "per_ligand")}
                tot_r1 += int(d.get("round1_md_count", 0))
                tot_r2 += int(d.get("round2_md_count", 0))
                tot_fals += int(d.get("round1_falsified_count", 0))
                tot_dec_eval += int(d.get("decoy_md_evaluated", 0))
                tot_dec_fals += int(d.get("decoy_md_falsified", 0))
                tot_veto += int(d.get("round2_vetoed_upstream_count", 0))
                arms = d.get("arms") or {}
                tot_c1_h += float((arms.get("C1_brute_force_md_est") or {}).get("estimated_gpu_hours", 0.0))
                tot_c3_h += float((arms.get("C3_active_dmta_round2_feedback") or {}).get("gpu_hours", 0.0))
        out["docked_feedback_v1"] = {
            "n_families": len(df_targets),
            "total_md_trajectories": tot_r1 + tot_r2,
            "round1_md_count": tot_r1,
            "round1_falsified_count": tot_fals,
            "round2_md_count": tot_r2,
            "round2_vetoed_upstream_count": tot_veto,
            "decoy_md_evaluated": tot_dec_eval,
            "decoy_md_falsified": tot_dec_fals,
            "decoy_falsification_rate": round(tot_dec_fals / max(1, tot_dec_eval), 4),
            "c1_brute_force_gpu_hours": round(tot_c1_h, 2),
            "c3_active_dmta_gpu_hours": round(tot_c3_h, 2),
            "gpu_hours_saved_pct": round(100.0 * (1.0 - tot_c3_h / max(1e-6, tot_c1_h)), 2),
            "per_target": df_targets,
        }

    legacy_audit = _load_json(runs_root / "tier3_rbfe_21win_v2" / "tier3_rbfe_legacy_l0_quarantine_audit.json")
    if legacy_audit:
        out["rbfe_legacy_l0_quarantine_audit"] = legacy_audit

    rbfe_root = runs_root / "tier3_rbfe_minpert_v3"
    if not rbfe_root.exists() or not list(rbfe_root.glob("*/tier3_rbfe_cycle_report.json")):
        rbfe_root = runs_root / "tier3_rbfe_21win_v2"
    if not rbfe_root.exists():
        rbfe_root = runs_root / "tier3_rbfe_21win_v1"
    if not rbfe_root.exists():
        rbfe_root = runs_root / "tier3_rbfe_cycles_v1"
    if rbfe_root.exists():
        out["rbfe_cycles"] = _collect_rbfe(rbfe_root)

    # Optional 0.50 ns/window production-convergence RBFE cohort (paired with 0.25 ns v3)
    prod_root = runs_root / "tier3_rbfe_prod05ns_v4"
    if prod_root.exists() and list(prod_root.glob("*/tier3_rbfe_cycle_report.json")):
        out["rbfe_cycles_prod05ns_v4"] = _collect_rbfe(prod_root)
    return out


def collect_tier4(runs_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, p in [
        ("tier4a_prism_empowered_rsi_v3_soft", runs_root / "tier4_prism_empowered_rsi_v3_soft" / "prism_empowered_rsi_summary.json"),
        ("tier4a_prism_empowered_rsi_v2", runs_root / "tier4_prism_empowered_rsi_v2" / "prism_empowered_rsi_summary.json"),
        ("tier4a_prism_empowered_rsi_v1", runs_root / "tier4_prism_empowered_rsi_v1" / "prism_empowered_rsi_summary.json"),
        ("tier4a_prism_skill_agent_eval_v3", runs_root / "tier4_prism_skill_agent_eval_v3" / "prism_skill_agent_summary.json"),
        ("tier4a_prism_skill_agent_eval_v3_s1", runs_root / "tier4_prism_skill_agent_eval_v3_s1" / "prism_skill_agent_summary.json"),
        ("tier4a_prism_skill_agent_eval_v3_sonnet5", runs_root / "tier4_prism_skill_agent_eval_v3_sonnet5" / "prism_skill_agent_summary.json"),
        ("tier4a_prism_skill_agent_eval_v3_sonnet5_s1", runs_root / "tier4_prism_skill_agent_eval_v3_sonnet5_s1" / "prism_skill_agent_summary.json"),
        ("tier4a_prism_skill_agent_eval_v3_soft_opus5_s0", runs_root / "tier4_prism_skill_agent_eval_v3_soft_opus5_s0" / "prism_skill_agent_summary.json"),
        ("tier4a_prism_skill_agent_eval_v3_soft_opus5_s1", runs_root / "tier4_prism_skill_agent_eval_v3_soft_opus5_s1" / "prism_skill_agent_summary.json"),
        ("tier4a_prism_skill_agent_eval_v3_soft_sonnet5_s0", runs_root / "tier4_prism_skill_agent_eval_v3_soft_sonnet5_s0" / "prism_skill_agent_summary.json"),
        ("tier4a_prism_skill_agent_eval_v3_soft_sonnet5_s1", runs_root / "tier4_prism_skill_agent_eval_v3_soft_sonnet5_s1" / "prism_skill_agent_summary.json"),
        ("tier4a_prism_skill_agent_eval_v2", runs_root / "tier4_prism_skill_agent_eval_v2" / "prism_skill_agent_summary.json"),
        ("tier4a_prism_skill_agent_eval_v1", runs_root / "tier4_prism_skill_agent_eval_v1" / "prism_skill_agent_summary.json"),
        ("tier4a_7arm_blind_v2", runs_root / "tier4_physics_rsi_7arm_v2" / "tier4_evolution_summary.json"),
        ("tier4b_chembl_rsi_opus5", runs_root / "tier4b_chembl_rsi_opus5" / "tier4b_chembl_rsi_summary.json"),
        ("tier4b_open_llm_rsi_opus5", runs_root / "tier4b_open_llm_rsi_opus5" / "tier4b_open_llm_rsi_summary.json"),
        ("tier4b_open_llm_rsi_v3_clean", runs_root / "tier4b_open_llm_rsi_v3_clean" / "tier4b_open_llm_rsi_summary.json"),
        ("tier4b_open_llm_rsi_v3_noisy", runs_root / "tier4b_open_llm_rsi_v3_noisy" / "tier4b_open_llm_rsi_summary.json"),
        ("tier4b_open_llm_rsi_v4_meta", runs_root / "tier4b_open_llm_rsi_v4_meta" / "tier4b_open_llm_rsi_summary.json"),
    ]:
        d = _load_json(p)
        if d:
            # Attach exact paired Wilcoxon + 10k bootstrap CI for Tier-4B v1 from blind_holdout_1x
            if label == "tier4b_chembl_rsi_opus5" and "paired_statistics" not in d:
                broot = p.parent / "blind_holdout_1x"
                if broot.is_dir():
                    by_arm = {}
                    for arm_dir in sorted(x for x in broot.iterdir() if x.is_dir()):
                        by_arm[arm_dir.name] = {
                            rp.parent.name: _load_json(rp) or {}
                            for rp in sorted(arm_dir.glob("*/result.json"))
                        }
                    if "R6_full_rsi_agent" in by_arm:
                        pstats = {}
                        for cmp_arm in ("R0_static_agent", "R1_naive_prompt_agent"):
                            if cmp_arm not in by_arm:
                                continue
                            common = sorted(set(by_arm["R6_full_rsi_agent"]) & set(by_arm[cmp_arm]))
                            if common:
                                r6_b = [float((by_arm["R6_full_rsi_agent"][t].get("grade") or {}).get("best_recommended_clean_pchembl") or 0.0) for t in common]
                                cm_b = [float((by_arm[cmp_arm][t].get("grade") or {}).get("best_recommended_clean_pchembl") or 0.0) for t in common]
                                r6_w = [float(by_arm["R6_full_rsi_agent"][t].get("wall_s") or 0.0) for t in common]
                                cm_w = [float(by_arm[cmp_arm][t].get("wall_s") or 0.0) for t in common]
                                pstats[f"R6_vs_{cmp_arm}"] = {
                                    "n_targets": len(common),
                                    "best_clean_pchembl_wilcoxon_p": _paired_wilcoxon_exact_p(r6_b, cm_b),
                                    "best_clean_pchembl_boot95": _paired_boot95(r6_b, cm_b),
                                    "wall_s_wilcoxon_p": _paired_wilcoxon_exact_p(r6_w, cm_w),
                                    "wall_s_boot95": _paired_boot95(r6_w, cm_w),
                                }
                        d["paired_statistics_continuous"] = pstats
            out[label] = d
    return out


def collect_tier5(runs_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, p in [
        ("ptp1b_self_healing", runs_root / "tier5_ptp1b_self_healing" / "ptp1b_self_healing_eval.json"),
        ("shp2_e2e_showcase_v2", runs_root / "tier5_shp2_showcase_v2" / "tier5_shp2_showcase_summary.json"),
        ("shp2_e2e_showcase_v2_sonnet5", runs_root / "tier5_shp2_showcase_v2_sonnet5" / "tier5_shp2_showcase_summary.json"),
        ("shp2_e2e_showcase", runs_root / "tier5_shp2_showcase" / "tier5_shp2_showcase_summary.json"),
        ("unprompted_decision_trap_v3", runs_root / "tier5_unprompted_decision_trap_v3" / "unprompted_decision_trap_summary.json"),
        ("unprompted_decision_trap_v3_sonnet5", runs_root / "tier5_unprompted_decision_trap_v3_sonnet5" / "unprompted_decision_trap_summary.json"),
        ("unprompted_decision_trap_v2", runs_root / "tier5_unprompted_decision_trap_v2" / "unprompted_decision_trap_summary.json"),
        ("unprompted_decision_trap_v1", runs_root / "tier5_unprompted_decision_trap_v1" / "unprompted_decision_trap_summary.json"),
    ]:
        d = _load_json(p)
        if d:
            out[label] = d
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Code-Verified Master NMI Results Aggregator")
    parser.add_argument("--runs-root", type=Path, default=Path("/data3/zx/mol-lab-vault/runs"))
    parser.add_argument("--bench-root", type=Path, default=Path("/data3/zx/mol-lab-vnext/benchmarks"))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "md-nmi-verified-metrics/1",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "tier0": collect_tier0(args.runs_root),
        "tier1": collect_tier1(args.runs_root, args.bench_root),
        "tier2": collect_tier2(args.runs_root),
        "tier3": collect_tier3(args.runs_root),
        "tier4": collect_tier4(args.runs_root),
        "tier5": collect_tier5(args.runs_root),
    }
    json_out = args.out_dir / "nmi_verified_metrics.json"
    json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "written": str(json_out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
