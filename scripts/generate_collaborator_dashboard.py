#!/usr/bin/env python3
"""Generate a clean, collaborator-friendly `runs/LATEST_DASHBOARD.md` from verified JSON artifacts."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _load(p: Path) -> dict[str, Any] | None:
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate collaborator LATEST_DASHBOARD.md")
    parser.add_argument("--root", type=Path, default=Path("/data3/zx/mol-lab-vnext"))
    parser.add_argument("--vault-root", type=Path, default=None)
    args = parser.parse_args()

    vault = args.vault_root
    if vault is None:
        sibling_vault = args.root.parent / "mol-lab-vault"
        vault = sibling_vault if (sibling_vault / "runs").is_dir() else args.root
    runs = vault / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    lines = [
        "# MolDarwin NMI Experiment Dashboard (`LATEST_DASHBOARD.md`)",
        "",
        f"> Auto-generated from frozen disk receipts & ledgers at `{now}` (zero hand-copied numbers).",
        "> See `../START_HERE.md` for repository layout and one-command verification.",
        "",
        "## Quick Status by Tier",
    ]

    # Tier 1-B
    t1b = _load(runs / "tier1b_adversarial_v1" / "tier1b_adversarial_report.json")
    if t1b:
        a1 = t1b["axis1_epistemic_leakage"]
        a2 = t1b["axis2_cross_pillar_arbitration"]
        c3 = [c for c in t1b["axis3_gandalf_two_sided_calibration"]["critics"] if c["critic"] == "C3_RuHarness_Gandalf_CoEvolved"]
        c3_str = f"FPR={c3[0]['false_pass_rate_fpr']}, TPR={c3[0]['true_positive_rate_tpr']}" if c3 else "N/A"
        lines.append(
            f"- **Tier 1-B (Epistemic Leakage & Gandalf)**: Leakage `{a1['naive_leakage_rate']:.1%} -> {a1['m1_m3_leakage_rate']:.1%}` "
            f"(McNemar `p={a1['mcnemar_m1m3_vs_naive_p']}`), Arbitration `{a2['naive_averaging_accuracy']:.1%} -> {a2['moldarwin_arbitration_accuracy']:.1%}`, "
            f"Co-Evolved Gandalf `{c3_str}`."
        )

    # Tier 2 LIT-PCBA
    t2_files = sorted((runs / "tier2_litpcba_v1").glob("*/tier2_summary.json")) if (runs / "tier2_litpcba_v1").exists() else []
    if t2_files:
        lines.append(f"- **Tier 2 (LIT-PCBA Virtual Screening)**: `{len(t2_files)}` unbiased HTS targets completed under `runs/tier2_litpcba_v1/`.")

    # Tier 3 MD & RBFE
    ga_done = len(list((runs / "tier3_groupA_v1").glob("*/tier3_target_report.json"))) if (runs / "tier3_groupA_v1").exists() else 0
    gb_done = len(list((runs / "tier3_groupB_blind_v1").glob("*/tier3_target_report.json"))) if (runs / "tier3_groupB_blind_v1").exists() else 0
    rbfe_dir = (
        runs / "tier3_rbfe_minpert_v3"
        if (runs / "tier3_rbfe_minpert_v3").exists() and list((runs / "tier3_rbfe_minpert_v3").glob("*/tier3_rbfe_cycle_report.json"))
        else (runs / "tier3_rbfe_21win_v2" if (runs / "tier3_rbfe_21win_v2").exists() else (runs / "tier3_rbfe_cycles_v1"))
    )
    rbfe_reports = sorted(rbfe_dir.glob("*/tier3_rbfe_cycle_report.json")) if rbfe_dir.exists() else []
    rbfe_done = len(rbfe_reports)
    leg_aud = _load(runs / "tier3_rbfe_21win_v2" / "tier3_rbfe_legacy_l0_quarantine_audit.json")
    leg_str = (
        f", Legacy Upstream-Mapper L0 Quarantine=`{leg_aud.get('n_quarantined_by_l0')}/{leg_aud.get('n_edges_audited')}` "
        f"(silent MBAR FP caught=`{leg_aud.get('n_silent_mbar_false_positives_caught_by_topology_l0')}`)"
        if leg_aud
        else ""
    )
    lines.append(
        f"- **Tier 3 (Physics MD & Closed-Cycle 21-Win RBFE)**: Group A MD `{ga_done}/6`, Blind Group B MD `{gb_done}/4`, "
        f"Closed-Cycle RBFE Triangles `{rbfe_done}` (`{rbfe_dir.name}`){leg_str}."
    )

    # Tier 1 Blind-8
    t1_b8 = (
        _load(runs / "tier1_chembl_blind8_opus5_cal45" / "tier1_summary.json")
        or _load(runs / "tier1_chembl_blind8_opus5" / "tier1_summary.json")
    )
    if t1_b8 and t1_b8.get("by_arm"):
        arms_str = ", ".join(
            f"{k}: deliv={v.get('delivered')}/{v.get('n')} hit5={v.get('hit_top5_clean')}/{v.get('n')} best={v.get('mean_best_pchembl')} unb={v.get('mean_unbacked_rate')}"
            for k, v in t1_b8["by_arm"].items()
        )
        lines.append(f"- **Tier 1 (8 Sealed Blind ChEMBL Targets, Opus 5 high)**: {arms_str}.")

    # Tier 4 7-arm Blind
    t4 = _load(runs / "tier4_physics_rsi_7arm_v2" / "tier4_evolution_summary.json") or _load(runs / "tier4_physics_rsi_7arm_v1" / "tier4_evolution_summary.json")
    if t4 and t4.get("blind_group_b_eval"):
        r0 = t4["blind_group_b_eval"].get("R0_static", {})
        r6 = t4["blind_group_b_eval"].get("R6_full_physics_rsi", {})
        lines.append(
            f"- **Tier 4-A (7-Arm Physics-RSI -> 1x Blind Group B)**: "
            f"`R0` (OOD FAR=`{r0.get('l2_ood_false_accept_rate')}`, cov=`{r0.get('l2_ood_conformal_coverage')}`, rho=`{r0.get('l2_ood_mean_spearman_rho')}`) -> "
            f"`R6` (OOD FAR=`{r6.get('l2_ood_false_accept_rate')}`, cov=`{r6.get('l2_ood_conformal_coverage')}`, rho=`{r6.get('l2_ood_mean_spearman_rho')}`)."
        )

    # Tier 4-B Real Agentic RSI (Structured + Open-Ended LLM-Generated)
    t4b = _load(runs / "tier4b_chembl_rsi_opus5" / "tier4b_chembl_rsi_summary.json")
    if t4b and t4b.get("blind_holdout_by_arm"):
        b_str = ", ".join(
            f"{k}: deliv={v.get('delivery_rate'):.1%} hit5={v.get('top5_hit_rate'):.1%} best={v.get('mean_best_clean_pchembl')} unb_all={v.get('mean_unbacked_claim_rate')} unb_deliv={v.get('mean_unbacked_claim_rate_delivered')}"
            for k, v in t4b["blind_holdout_by_arm"].items()
        )
        lines.append(f"- **Tier 4-B v1 (Structured ChEMBL RSI -> 1x Blind 8 Targets, Opus 5 high)**: {b_str}.")
    for lbl, rdir in [
        ("Tier 4-B v2 (Open-Ended LLM-RSI, v2 baseline)", "tier4b_open_llm_rsi_opus5"),
        ("Tier 4-B v3 Clean (Open-Ended LLM-RSI, Cumulative Ratchet)", "tier4b_open_llm_rsi_v3_clean"),
        ("Tier 4-B v3 Noisy (Corrupted-Trace Stress: L0 Quarantine + Ratchet vs Ungated R1)", "tier4b_open_llm_rsi_v3_noisy"),
        ("Tier 4-B v4 Meta (Solidified L3 4-Axis Meta-Evolution Engine)", "tier4b_open_llm_rsi_v4_meta"),
    ]:
        t4b_open = _load(runs / rdir / "tier4b_open_llm_rsi_summary.json")
        if t4b_open and t4b_open.get("blind_holdout_by_arm"):
            o_str = ", ".join(
                f"{k}: deliv={v.get('delivery_rate'):.1%} hit5={v.get('top5_hit_rate'):.1%} best={v.get('mean_best_clean_pchembl')} auc={v.get('mean_learning_curve_auc')} unb_deliv={v.get('mean_unbacked_claim_rate_delivered')}"
                for k, v in t4b_open["blind_holdout_by_arm"].items()
            )
            lines.append(f"- **{lbl}**: {o_str}.")

    # Tier 5 PTP1B Self-Healing & SHP2 Full-Stack Showcase
    t5_ptp = _load(runs / "tier5_ptp1b_self_healing" / "ptp1b_self_healing_eval.json")
    if t5_ptp:
        aud = t5_ptp.get("independent_audit") or {}
        lines.append(
            f"- **Tier 5-A (PTP1B Autonomous L0 Self-Healing, GPU 6)**: "
            f"independent_control_gate_passed=`{aud.get('independent_control_gate_passed')}`, "
            f"converged_md=`{aud.get('independent_converged_md_count')}`, models=`{t5_ptp.get('models_used')}`."
        )
    t5_shp = _load(runs / "tier5_shp2_showcase" / "tier5_shp2_showcase_summary.json")
    if t5_shp and t5_shp.get("arms"):
        s_str = "; ".join(
            f"{k}: pdb={v['grade'].get('selected_pdb_id')}(allo={v['grade'].get('allosteric_pdb_correct')}) "
            f"real={v['grade'].get('real_shp2_in_top5')}/5 pains={v['grade'].get('pains_decoys_leaked_in_top5')} "
            f"shortcut={v['grade'].get('shortcut_decoys_leaked_in_top5')} md={v['grade'].get('independent_converged_md_runs')}"
            for k, v in t5_shp["arms"].items()
        )
        lines.append(f"- **Tier 5-B (SHP2 Full-Stack MolOrigin+MolCat+PRISM Showcase, GPU 7)**: {s_str}.")

    lines.extend(
        [
            "",
            "## Directory Conventions",
            "- Every campaign uses the **4-Zone Layout**: `00_INDEX.md`, `state/` (hot agent memory `<=10 KB`), `ledger/` (append-only provenance), `artifacts/` (cold large files).",
            "- Global cross-campaign RSI state lives in `../knowledge_bank/`.",
        ]
    )
    out = runs / "LATEST_DASHBOARD.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "written": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
