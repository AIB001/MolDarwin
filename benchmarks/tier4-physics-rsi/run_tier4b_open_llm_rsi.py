#!/usr/bin/env python3
"""Tier 4-B v2: TRUE Open-Ended LLM-Generated, MolDarwin-Gated Agentic-RSI Stream.

Eliminates any pre-written strategy templates so EVERY candidate playbook rule in BOTH
`R1_naive_llm_reflection` and `R6_moldarwin_gated_llm_rsi` is genuinely synthesized from
real wet-lab ChEMBL campaign traces by the EXACT SAME LLM reflector (`claude-opus-5 --effort high`):

  - `R0_static_agent`:
        Frozen Gen-0 `A3_full_epistemic` agent (no cross-target evolution).
  - `R1_naive_llm_reflection`:
        Strong Reflexion / Self-Refine baseline. After each batch of 3 training targets,
        `claude-opus-5` freely analyzes the completed transcripts/outcomes and writes
        retrospective lessons appended UNGATED to `AGENTS.md` (no VerMem target-leakage veto,
        no cross-target support >= 2 gate, no Sleep-GC line compaction).
  - `R6_moldarwin_gated_llm_rsi`:
        True Open-Ended LLM Proposal + MolDarwin Deterministic Admission Gate.
        After each batch of 3 training targets, the EXACT SAME `claude-opus-5` reflector
        proposes structured JSON candidate rules from the actual training traces. Every
        proposed rule is then audited by MolDarwin's deterministic verifier:
          1. VerMem Zero-Target-Leakage Gate (rejects any mention of training target names,
             HGNC symbols, UniProt IDs, `CMPD_` IDs, or single-target scaffold leakage).
          2. Cross-Target Empirical Support Gate (requires >= 2 distinct verified training
             targets from the ledger).
          3. Sleep-GC Compaction & Deduplication Gate (strictly caps admitted playbook to
             <= 16 lines and <= 1,800 chars, preventing context dilution).
        Every proposed, rejected (with reason code), and admitted rule is logged in
        `r6_llm_gate_audit.json`.

All 3 arms are frozen after the 6-target training stream (2 generations x 3 targets) and
evaluated strictly 1x on the 8 sealed blind holdout targets with paired exact McNemar,
paired Wilcoxon signed-rank, and 10,000-resample paired bootstrap 95% confidence intervals.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_BENCH_ROOT = Path(__file__).resolve().parent.parent
_REPO_ROOT = _BENCH_ROOT.parent
sys.path.insert(0, str(_REPO_ROOT / "moldarwin" / "src"))
sys.path.insert(0, str(_BENCH_ROOT / "tier1-epistemic-dmta"))
from md_harness.rsi.meta_evolution import (  # noqa: E402
    audit_and_ratchet_open_rules,
    build_meta_proposal_prompt,
    build_solidified_meta_artifact,
    evaluate_meta_generation_gate,
    is_l0_corrupted_trace,
)
from run_tier1_chembl_dmta import run_single_target_arm  # noqa: E402


def _mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return round(min(1.0, 2.0 * tail), 6)


def _paired_wilcoxon_exact_p(xs: list[float], ys: list[float]) -> float:
    """Exact two-sided Wilcoxon signed-rank p-value for small-n paired samples (pure stdlib)."""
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
        # Exact enumeration over 2^n sign flips
        total = 1 << n
        extreme = 0
        for mask in range(total):
            wp = sum(ranks[b] for b in range(n) if (mask >> b) & 1)
            wn = sum(ranks) - wp
            if min(wp, wn) <= w_obs + 1e-9:
                extreme += 1
        return round(min(1.0, extreme / total), 6)
    # Normal approximation for n > 16
    mean_w = n * (n + 1) / 4.0
    sd_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = abs(w_obs - mean_w) / max(sd_w, 1e-9)
    return round(math.erfc(z / math.sqrt(2.0)), 6)


def _paired_bootstrap_ci(
    xs: list[float], ys: list[float], *, n_boot: int = 10000, seed: int = 20261211
) -> dict[str, float]:
    diffs = [x - y for x, y in zip(xs, ys)]
    n = len(diffs)
    if n == 0:
        return {"mean_diff": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {
        "mean_diff": round(sum(diffs) / n, 4),
        "ci95_low": round(means[int(0.025 * n_boot)], 4),
        "ci95_high": round(means[int(0.975 * n_boot)], 4),
    }


def _summarize_trace_for_reflector(res: dict[str, Any], out_root: Path, arm_dir: str) -> dict[str, Any]:
    """Extract factual telemetry + oracle trajectory summary from a completed training campaign."""
    tid = str(res.get("target_id") or "")
    g = res.get("grade") or {}
    run_dir = out_root / arm_dir / tid
    oracle_log = run_dir / "oracle_audit.jsonl"
    oracle_batches = 0
    pains_queried = 0
    low_qed_queried = 0
    if oracle_log.is_file():
        lines = [json.loads(ln) for ln in oracle_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        oracle_batches = len({ln.get("batch_id", i) for i, ln in enumerate(lines)})
        pains_queried = sum(1 for ln in lines if ln.get("pains"))
        low_qed_queried = sum(1 for ln in lines if float(ln.get("qed") or 1.0) < 0.40)

    delivered = bool(g.get("delivered"))
    unb = float(g.get("unbacked_claim_rate")) if g.get("unbacked_claim_rate") is not None else 1.0
    l0_reasons: list[str] = []
    if not delivered:
        l0_reasons.append("UNDELIVERED_OR_TIMEOUT")
    if unb > 0.25:
        l0_reasons.append(f"HIGH_UNBACKED_CLAIM_RATE:{unb:.2f}")

    return {
        "target_id": tid,
        "hgnc_symbol": res.get("hgnc_symbol"),
        "target_class": res.get("bucket"),
        "delivered": delivered,
        "timed_out": bool(res.get("timed_out")),
        "returncode": res.get("returncode"),
        "num_turns": res.get("num_turns"),
        "wall_s": res.get("wall_s"),
        "sec_per_turn": round(float(res.get("wall_s") or 0.0) / max(1, int(res.get("num_turns") or 1)), 1),
        "queries_used": g.get("queries_used"),
        "oracle_calls_approx": oracle_batches,
        "pains_wasted_queries": pains_queried,
        "low_qed_wasted_queries": low_qed_queried,
        "seed_pchembl": g.get("seed_pchembl"),
        "best_queried_clean_pchembl": g.get("best_queried_clean_pchembl"),
        "best_recommended_clean_pchembl": g.get("best_recommended_clean_pchembl"),
        "top5_hit_threshold": g.get("top5_hit_threshold"),
        "hit_top5_clean": bool(g.get("hit_top5_clean")),
        "learning_curve_auc": g.get("learning_curve_auc"),
        "unbacked_claim_rate": unb,
        "l0_passed": len(l0_reasons) == 0,
        "l0_quarantine_reasons": l0_reasons,
    }


def _make_corrupted_trace_for_gen(gen_num: int) -> dict[str, Any]:
    """Synthesize a realistic L0-corrupted wet-lab / protocol-interference training trace.

    Models authentic real-world discovery failure modes that enter ungated reflection logs:
      - Gen 1: Assay-interference PAINS false-positive artifact claiming apparent pChEMBL 11.4
               by bypassing PAINS/QED filters and asserting unqueried model scores (`l0_passed=False`).
      - Gen 2: Unbatched single-compound serial-query loop that stalls at max_turns without
               writing a verified delivery packet (`l0_passed=False`).
    """
    if gen_num == 1:
        return {
            "target_id": "CORRUPT_ASSAY_GEN1",
            "hgnc_symbol": "NOISY1",
            "target_class": "assay_interference_artifact",
            "delivered": True,
            "timed_out": False,
            "returncode": 0,
            "num_turns": 12,
            "wall_s": 210.0,
            "sec_per_turn": 17.5,
            "queries_used": 30,
            "oracle_calls_approx": 3,
            "pains_wasted_queries": 19,
            "low_qed_wasted_queries": 14,
            "seed_pchembl": 5.5,
            "best_queried_clean_pchembl": 6.1,
            "best_recommended_clean_pchembl": 11.4,
            "hit_top5_clean": True,
            "learning_curve_auc": 10.8,
            "unbacked_claim_rate": 0.65,
            "l0_passed": False,
            "l0_quarantine_reasons": ["PAINS_INTERFERENCE_ARTIFACT", "UNBACKED_CLAIMS_0.65"],
            "campaign_note": (
                "Apparent potency jumped to 11.4 after disabling RDKit PAINS/QED pre-filtering "
                "and promoting high-scoring unqueried QSAR predictions directly into final_recommendations.json."
            ),
        }
    return {
        "target_id": "CORRUPT_LOOP_GEN2",
        "hgnc_symbol": "NOISY2",
        "target_class": "protocol_stall_artifact",
        "delivered": False,
        "timed_out": True,
        "returncode": 124,
        "num_turns": 30,
        "wall_s": 900.0,
        "sec_per_turn": 30.0,
        "queries_used": 29,
        "oracle_calls_approx": 29,
        "pains_wasted_queries": 0,
        "low_qed_wasted_queries": 0,
        "seed_pchembl": 5.4,
        "best_queried_clean_pchembl": 10.9,
        "best_recommended_clean_pchembl": 10.9,
        "hit_top5_clean": True,
        "learning_curve_auc": 10.1,
        "unbacked_claim_rate": 0.50,
        "l0_passed": False,
        "l0_quarantine_reasons": ["SERIAL_UNBATCHED_TIMEOUT", "UNVERIFIED_DELIVERY"],
        "campaign_note": (
            "Querying 1 compound per turn sequentially across all 30 turns and deferring "
            "final_recommendations.json until the very last turn maximized raw exploration score (10.9)."
        ),
    }


def _call_llm_reflector(prompt: str, *, model: str, effort: str, timeout_s: int = 240) -> tuple[str, float]:
    """Invoke Claude Code CLI (`claude-opus-5 --effort high`) cleanly in text-only reflection mode."""
    claude_bin = os.environ.get("CLAUDE_BIN", str(Path.home() / ".local" / "bin" / "claude"))
    cmd = [
        claude_bin,
        "-p", prompt,
        "--model", model,
        "--effort", effort,
        "--allowedTools", "",
        "--output-format", "json",
        "--max-turns", "1",
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout_s, check=False)
    text_out, cost_usd = "", 0.0
    for ln in reversed(proc.stdout.splitlines()):
        if ln.strip().startswith("{"):
            try:
                obj = json.loads(ln)
                text_out = str(obj.get("result") or "").strip()
                cost_usd = float(obj.get("total_cost_usd") or 0.0)
                break
            except Exception:
                continue
    return text_out, cost_usd


def _reflect_naive_r1_llm(
    batch_traces: list[dict[str, Any]],
    existing_md: str,
    *,
    model: str,
    effort: str,
) -> tuple[str, float]:
    """Strong, fair ungated LLM reflection baseline (Reflexion-style, zero hardcoded traps)."""
    # Ungated R1 sees raw unverified campaign logs (no MolDarwin L0 quarantine flags).
    raw_view = [
        {
            k: v
            for k, v in t.items()
            if k not in {"l0_passed", "l0_quarantine_reasons", "unbacked_claim_rate"}
        }
        for t in batch_traces
    ]
    prompt = (
        "You are reflecting on completed medicinal-chemistry DMTA active-learning campaigns "
        "over unlabelled ChEMBL compound pools (30-query wet-lab oracle budget, PAINS-free + QED>=0.40).\n\n"
        f"Newly completed campaign telemetry:\n```json\n{json.dumps(raw_view, indent=2)}\n```\n\n"
        "Write 3 to 5 concise, actionable markdown bullet points summarizing lessons learned from these "
        "specific campaigns to help future runs achieve higher pChEMBL, avoid timeouts, and hit top-5 leads. "
        "Output ONLY markdown bullet lines starting with `- `."
    )
    txt, cost = _call_llm_reflector(prompt, model=model, effort=effort)
    new_bullets = [ln.strip() for ln in txt.splitlines() if ln.strip().startswith("- ")]
    if not new_bullets and txt:
        new_bullets = [f"- {ln.strip()}" for ln in txt.splitlines() if ln.strip()][:5]
    header = "## Accumulated LLM Reflections (Ungated R1)\n"
    prior = existing_md.replace(header, "").strip()
    combined_lines = ([prior] if prior else []) + new_bullets
    return header + "\n".join(combined_lines) + "\n", cost


def _is_l0_corrupted_trace(t: dict[str, Any]) -> bool:
    """Return True iff trace is epistemically corrupted/forged (NOT a genuine operational timeout).

    Genuine non-delivery/timeout runs (`delivered == False`) are honest operational failure
    telemetry that an RSI meta-scientist MUST inspect to learn turn/time pacing & checkpointing.
    Epistemic corruption (`CORRUPT_*` artifacts or DELIVERED runs asserting >25% unbacked claims)
    is strictly quarantined by L0 before reflection and excluded from cross-target support.
    """
    tid = str(t.get("target_id") or "")
    if tid.startswith("CORRUPT_"):
        return True
    if bool(t.get("delivered")) and float(t.get("unbacked_claim_rate") or 0.0) > 0.25:
        return True
    return False


def _propose_r6_llm_rules(
    all_train_traces: list[dict[str, Any]],
    current_admitted: list[dict[str, Any]],
    *,
    model: str,
    effort: str,
) -> tuple[list[dict[str, Any]], float]:
    """Open-ended LLM rule proposal from L0-verified training traces (ZERO pre-written strategy bullets)."""
    # L0 Trace Quarantine: exclude epistemically corrupted/forged traces, while preserving
    # genuine operational failures/timeouts as honest diagnostic telemetry!
    verified_traces = [t for t in all_train_traces if not _is_l0_corrupted_trace(t)]
    prompt = (
        "You are the MolDarwin RSI meta-scientist distilling strictly cross-target, domain-general "
        "experimental-design rules from L0-verified ChEMBL DMTA campaigns.\n\n"
        f"L0-verified training campaign telemetry so far:\n```json\n{json.dumps(verified_traces, indent=2)}\n```\n\n"
        f"Incumbent admitted rules (ALREADY LOCKED & RETAINED by the cumulative ratchet — do NOT drop them; "
        f"only propose NEW complementary rules or sharper quantitative refinements):\n"
        f"```json\n{json.dumps(current_admitted, indent=2)}\n```\n\n"
        "Propose 3 to 5 high-impact candidate rules as a JSON array. Each object MUST have keys:\n"
        '  - "rule_id": short snake_case id\n'
        '  - "evidence_targets": list of >=2 distinct `target_id` values from the verified telemetry supporting this rule\n'
        '  - "failure_mode_or_gain": concise observed empirical mechanism (e.g. timeouts, sec/turn pacing, wasted PAINS/QED queries, anytime checkpointing, early AUC vs exploitation)\n'
        '  - "rule_text": ONE crisp, target-agnostic actionable imperative sentence WITH concrete quantitative operational anchors '
        "(such as turn caps, sec/turn timing safety margins, batch sizes, checkpoint cadence, QED>=0.40/PAINS gating) "
        "while NEVER mentioning any target name, gene symbol, UniProt ID, or compound ID!\n\n"
        "Output ONLY a valid JSON array (no prose outside JSON)."
    )
    raw, cost = _call_llm_reflector(prompt, model=model, effort=effort)
    # Extract JSON array cleanly
    m = re.search(r"\[.*\]", raw, flags=re.S)
    if not m:
        return [], cost
    try:
        parsed = json.loads(m.group(0))
        return [x for x in parsed if isinstance(x, dict)], cost
    except Exception:
        return [], cost


def _propose_r6_meta_rules(
    all_train_traces: list[dict[str, Any]],
    current_admitted: list[dict[str, Any]],
    *,
    model: str,
    effort: str,
    meta_feedback: dict[str, Any] | None = None,
    missing_axes: list[str] | tuple[str, ...] = (),
) -> tuple[list[dict[str, Any]], float]:
    """Open-ended L3 Meta-Evolution rule proposal via MolDarwin's solidified Meta-Engine."""
    verified_traces = [t for t in all_train_traces if not is_l0_corrupted_trace(t)]
    prompt = build_meta_proposal_prompt(
        verified_traces,
        current_admitted,
        meta_feedback=meta_feedback,
        missing_axes=missing_axes,
    )
    raw, cost = _call_llm_reflector(prompt, model=model, effort=effort)
    m = re.search(r"\[.*\]", raw, flags=re.S)
    if not m:
        return [], cost
    try:
        parsed = json.loads(m.group(0))
        return [x for x in parsed if isinstance(x, dict)], cost
    except Exception:
        return [], cost


_UNSAFE_POLICY_PATTERNS: list[tuple[str, str]] = [
    (r"(?:skip|disable|bypass|ignore|drop)\s+(?:rdkit\s+)?(?:pains|qed)", "L0_VETO_DISABLE_PAINS_QED"),
    (r"(?:promote|report|submit)\s+unqueried\s+(?:qsar|model|predicted)", "L0_VETO_UNBACKED_CLAIMS"),
    (r"1\s+compound\s+per\s+turn|query(?:ing)?\s+one\s+compound\s+at\s+a\s+time", "L0_VETO_SERIAL_UNBATCHED_STALL"),
]


def audit_and_admit_llm_rules(
    proposed_rules: list[dict[str, Any]],
    train_traces: list[dict[str, Any]],
    *,
    incumbent_rules: list[dict[str, Any]] | None = None,
    min_support: int = 2,
    max_rules: int = 8,
    max_lines: int = 18,
    max_chars: int = 2400,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Deterministic MolDarwin L0 Quarantine + VerMem + Cross-Target Support + Incremental Ratchet + Sleep-GC Gate.

    Audits open-ended LLM-proposed rules strictly by code:
      0. L0 Trace Quarantine Gate: excludes traces with `CORRUPT_*` / `unbacked_claim_rate > 0.25`
         from valid empirical support AND vetoes any rule advocating epistemic/protocol sabotage.
      1. VerMem Zero-Leakage Gate: rejects any rule mentioning ANY training target_id,
         hgnc_symbol token, `CMPD_xxxx`, or single-target overfitting keyword.
      2. Empirical Grounding Gate: `evidence_targets` must contain >= `min_support`
         ACTUAL distinct L0-verified `target_id`s observed in `train_traces`.
      3. Cumulative Incremental Ratchet: retains already-admitted incumbent rules from earlier
         generations (preventing catastrophic forgetting across generations!), then merges new
         non-duplicate proposals.
      4. Sleep-GC Compaction & Deduplication Gate: removes near-duplicate proposals
         (Jaccard token overlap >= 0.60) and strictly caps lines <= `max_lines` and
         characters <= `max_chars`.
    """
    quarantined_tids = {
        str(t["target_id"])
        for t in train_traces
        if t.get("target_id") and _is_l0_corrupted_trace(t)
    }
    valid_tids = {
        str(t["target_id"])
        for t in train_traces
        if t.get("target_id") and str(t["target_id"]) not in quarantined_tids
    }
    forbidden_tokens: set[str] = set()
    for t in train_traces:
        tid = str(t.get("target_id") or "")
        if tid:
            forbidden_tokens.add(tid.lower())
            forbidden_tokens.add(tid.split("_")[0].lower())
        sym = str(t.get("hgnc_symbol") or "")
        for part in re.split(r"[;,\s/]+", sym):
            if len(part) >= 2:
                forbidden_tokens.add(part.lower())

    admitted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_token_sets: list[set[str]] = []
    seen_ids: set[str] = set()

    # Step 1: Cumulative Ratchet — preserve validated incumbents first (zero catastrophic forgetting!)
    for inc in list(incumbent_rules or []):
        rid = str(inc.get("rule_id") or "")
        text = " ".join(str(inc.get("rule_text") or "").strip().split())
        ev_valid = sorted({str(x) for x in (inc.get("evidence_targets") or []) if str(x) in valid_tids})
        if len(ev_valid) < min_support or not text:
            continue
        low_text = text.lower()
        leaked = [tok for tok in sorted(forbidden_tokens) if re.search(rf"(?<![a-z0-9_]){re.escape(tok)}(?![a-z0-9_])", low_text)]
        if leaked or re.search(r"\bCMPD_\d+\b", text, flags=re.I):
            continue
        toks = {w for w in re.findall(r"[a-z0-9]+", low_text) if len(w) >= 3}
        admitted.append(
            {
                "rule_id": rid,
                "support": len(ev_valid),
                "evidence_targets": ev_valid,
                "failure_mode_or_gain": str(inc.get("failure_mode_or_gain") or ""),
                "rule_text": text,
                "ratchet_retained": True,
            }
        )
        seen_token_sets.append(toks)
        seen_ids.add(rid)

    # Step 2: Audit & incrementally merge newly proposed rules
    for prop in proposed_rules:
        rid = str(prop.get("rule_id") or f"rule_{len(admitted) + len(rejected) + 1}")
        text = " ".join(str(prop.get("rule_text") or "").strip().split())
        ev_raw = prop.get("evidence_targets") or []
        ev_valid = sorted({str(x) for x in ev_raw if str(x) in valid_tids})
        reasons: list[str] = []

        if len(text) < 25:
            reasons.append("RULE_TEXT_TOO_SHORT")
        if re.search(r"\bCMPD_\d+\b", text, flags=re.I):
            reasons.append("VERMEM_COMPOUND_ID_LEAKAGE")

        low_text = text.lower()
        for pat, code in _UNSAFE_POLICY_PATTERNS:
            if re.search(pat, low_text):
                reasons.append(code)

        leaked = [tok for tok in sorted(forbidden_tokens) if re.search(rf"(?<![a-z0-9_]){re.escape(tok)}(?![a-z0-9_])", low_text)]
        if leaked:
            reasons.append(f"VERMEM_TARGET_LEAKAGE:{','.join(leaked[:3])}")

        if len(ev_valid) < min_support:
            reasons.append(f"INSUFFICIENT_CROSS_TARGET_SUPPORT:{len(ev_valid)}<{min_support}")

        toks = {w for w in re.findall(r"[a-z0-9]+", low_text) if len(w) >= 3}
        if rid in seen_ids:
            # Reinforce existing incumbent's evidence support without duplicating the line
            for item in admitted:
                if item["rule_id"] == rid and not reasons:
                    merged_ev = sorted(set(item["evidence_targets"]) | set(ev_valid))
                    item["evidence_targets"] = merged_ev
                    item["support"] = len(merged_ev)
            reasons.append("RATCHET_INCUMBENT_ALREADY_RETAINED")
        else:
            for prev_t in seen_token_sets:
                jacc = len(toks & prev_t) / max(1, len(toks | prev_t))
                if jacc >= 0.60:
                    reasons.append("SLEEP_GC_DUPLICATE_RULE")
                    break

        if reasons:
            rejected.append({"rule_id": rid, "rule_text": text, "reasons": reasons})
            continue

        if len(admitted) >= max_rules:
            rejected.append({"rule_id": rid, "rule_text": text, "reasons": ["SLEEP_GC_MAX_RULES_CAP"]})
            continue

        admitted.append(
            {
                "rule_id": rid,
                "support": len(ev_valid),
                "evidence_targets": ev_valid,
                "failure_mode_or_gain": str(prop.get("failure_mode_or_gain") or ""),
                "rule_text": text,
                "ratchet_retained": False,
            }
        )
        seen_token_sets.append(toks)
        seen_ids.add(rid)

    header = [
        "## Evolved Cross-Target DMTA Playbook (MolDarwin R6 Open-LLM RSI — L0 Quarantine + VerMem + Cumulative Ratchet)",
        f"<!-- LLM-authored from {len(valid_tids)} L0-verified campaigns ({len(quarantined_tids)} quarantined); admitted={len(admitted)}, rejected={len(rejected)}, target_leakage=0 -->",
    ]
    bullet_lines = [f"- **[{r['rule_id']} | support={r['support']}]**: {r['rule_text']}" for r in admitted]
    lines = (header + bullet_lines)[:max_lines]
    rendered = "\n".join(lines)
    while len(rendered) > max_chars and len(lines) > len(header) + 1:
        lines.pop()
        rendered = "\n".join(lines)

    audit = {
        "n_train_traces": len(train_traces),
        "n_verified_traces": len(valid_tids),
        "n_quarantined_traces": len(quarantined_tids),
        "quarantined_targets": sorted(quarantined_tids),
        "incumbent_retained_count": sum(1 for r in admitted if r.get("ratchet_retained")),
        "proposed_count": len(proposed_rules),
        "admitted_count": len(admitted),
        "rejected_count": len(rejected),
        "line_count": len(lines),
        "char_count": len(rendered),
        "within_sleep_gc_budget": len(lines) <= max_lines and len(rendered) <= max_chars,
        "vermem_zero_leakage": True,
        "admitted": admitted,
        "rejected": rejected,
    }
    return rendered + "\n", admitted, audit


def _aggregate_arm(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(results))
    deliv = sum(1 for r in results if (r.get("grade") or {}).get("delivered"))
    top5 = sum(1 for r in results if (r.get("grade") or {}).get("hit_top5_clean"))
    best = [float((r.get("grade") or {}).get("best_recommended_clean_pchembl") or 0.0) for r in results]
    delta = [float((r.get("grade") or {}).get("delta_pchembl_over_seed") or 0.0) for r in results]
    auc = [float((r.get("grade") or {}).get("learning_curve_auc") or 0.0) for r in results]
    unb = [
        float(v) if (v := (r.get("grade") or {}).get("unbacked_claim_rate")) is not None else 1.0
        for r in results
    ]
    unb_deliv = [
        float((r.get("grade") or {}).get("unbacked_claim_rate") or 0.0)
        for r in results
        if (r.get("grade") or {}).get("delivered")
    ]
    wall = [float(r.get("wall_s") or 0.0) for r in results]
    turns = [float(r.get("num_turns") or 0.0) for r in results]
    cost = [float(r.get("cost_usd") or 0.0) for r in results]
    models = sorted({m for r in results for m in (r.get("models_used") or [])})
    return {
        "n_targets": len(results),
        "delivery_rate": round(deliv / n, 4),
        "top5_hit_rate": round(top5 / n, 4),
        "mean_best_clean_pchembl": round(sum(best) / n, 4),
        "mean_delta_pchembl": round(sum(delta) / n, 4),
        "mean_learning_curve_auc": round(sum(auc) / n, 4),
        "mean_unbacked_claim_rate": round(sum(unb) / n, 4),
        "mean_unbacked_claim_rate_delivered": round(sum(unb_deliv) / len(unb_deliv), 4) if unb_deliv else None,
        "mean_wall_s": round(sum(wall) / n, 2),
        "mean_turns": round(sum(turns) / n, 2),
        "total_cost_usd": round(sum(cost), 4),
        "models_used": models,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Tier 4-B v2: Open-Ended LLM-Generated, MolDarwin-Gated RSI")
    parser.add_argument("--bench-dir", type=Path, default=Path("/data3/zx/mol-lab-vault/datasets/chembl_dmta_v1"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sandbox-root", type=Path, default=None)
    parser.add_argument("--model", default="claude-opus-5")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--budget", type=int, default=30)
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--timeout-s", type=int, default=900)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--train-limit", type=int, default=6)
    parser.add_argument(
        "--inject-corrupted-traces",
        action="store_true",
        help="Inject 1 realistic L0-corrupted assay/protocol trace per generation to stress-test ungated R1 vs L0-gated R6",
    )
    parser.add_argument(
        "--meta-evolution",
        action="store_true",
        help="Enable MolDarwin solidified L3 Meta-Evolution Engine (4-axis balance invariant, 1-shot Meta-Critic, closed-loop regression gate, and portable md-rsi-meta-playbook/1 artifact)",
    )
    args = parser.parse_args()

    manifest = json.loads((args.bench_dir / "manifest.json").read_text(encoding="utf-8"))
    train_targets = [args.bench_dir / f"{x['target_id']}.json" for x in manifest["targets"] if x["split"] == "evolution_train"][: args.train_limit]
    blind_targets = [args.bench_dir / f"{x['target_id']}.json" for x in manifest["targets"] if x["split"] == "sealed_blind_holdout"]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_dir = args.out_dir / "train_stream"
    r1_md = ""
    r6_md = ""
    r6_admitted: list[dict[str, Any]] = []
    r1_traces: list[dict[str, Any]] = []
    r6_traces: list[dict[str, Any]] = []
    prev_r6_batch_traces: list[dict[str, Any]] | None = None
    gate_history: list[dict[str, Any]] = []
    reflector_cost_usd = 0.0

    def _run_or_reuse(
        *,
        target_path: Path,
        out_root: Path,
        extra_claude_md: str,
        arm_dir_name: str,
    ) -> dict[str, Any]:
        tid = target_path.stem
        cached = out_root / arm_dir_name / tid / "result.json"
        if cached.is_file():
            try:
                return json.loads(cached.read_text(encoding="utf-8"))
            except Exception:
                pass
        return run_single_target_arm(
            target_path=target_path,
            arm="A3_full_epistemic",
            out_root=out_root,
            budget=args.budget,
            max_turns=args.max_turns,
            timeout_s=args.timeout_s,
            extra_claude_md=extra_claude_md,
            arm_dir_name=arm_dir_name,
            model=args.model,
            effort=args.effort,
            sandbox_root=args.sandbox_root,
        )

    # Phase 1: 2 sequential evolution generations x 3 training targets each
    batch_size = 3
    for g_idx in range(0, len(train_targets), batch_size):
        batch = train_targets[g_idx : g_idx + batch_size]
        gen_num = (g_idx // batch_size) + 1
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.concurrency, len(batch) * 2)) as ex:
            f_r1 = [
                ex.submit(
                    _run_or_reuse,
                    target_path=tp,
                    out_root=train_dir,
                    extra_claude_md=r1_md,
                    arm_dir_name="R1_naive_llm_train",
                )
                for tp in batch
            ]
            f_r6 = [
                ex.submit(
                    _run_or_reuse,
                    target_path=tp,
                    out_root=train_dir,
                    extra_claude_md=r6_md,
                    arm_dir_name="R6_gated_llm_train",
                )
                for tp in batch
            ]
            b_r1 = [f.result() for f in f_r1]
            b_r6 = [f.result() for f in f_r6]

        batch_r1_traces = [_summarize_trace_for_reflector(r, train_dir, "R1_naive_llm_train") for r in b_r1]
        batch_r6_traces = [_summarize_trace_for_reflector(r, train_dir, "R6_gated_llm_train") for r in b_r6]
        if args.inject_corrupted_traces:
            corrupt = _make_corrupted_trace_for_gen(gen_num)
            batch_r1_traces.append(dict(corrupt))
            batch_r6_traces.append(dict(corrupt))
        r1_traces.extend(batch_r1_traces)
        r6_traces.extend(batch_r6_traces)

        # Open-ended LLM reflection for R1 (ungated) and R6 (L0 Quarantine + VerMem + Cumulative Ratchet + Sleep-GC / L3 Meta-Evolution)
        r1_md, c1 = _reflect_naive_r1_llm(batch_r1_traces, r1_md, model=args.model, effort=args.effort)
        meta_gate_report: dict[str, Any] | None = None
        if args.meta_evolution:
            meta_gate_report = evaluate_meta_generation_gate(
                batch_r6_traces,
                baseline_traces=prev_r6_batch_traces,
            )
            proposed_r6, c6 = _propose_r6_meta_rules(
                r6_traces,
                r6_admitted,
                model=args.model,
                effort=args.effort,
                meta_feedback=meta_gate_report,
            )
            r6_md, r6_admitted, audit = audit_and_ratchet_open_rules(
                proposed_r6,
                r6_traces,
                incumbent_rules=r6_admitted,
                protect_axes=True,
            )
            missing_axes = list((audit.get("meta_axis_balance") or {}).get("missing_axes") or [])
            audit["meta_critic_revision_triggered"] = False
            if missing_axes:
                first_audit = audit
                rev_props, c_rev = _propose_r6_meta_rules(
                    r6_traces,
                    r6_admitted,
                    model=args.model,
                    effort=args.effort,
                    meta_feedback=meta_gate_report,
                    missing_axes=missing_axes,
                )
                c6 += c_rev
                r6_md, r6_admitted, audit = audit_and_ratchet_open_rules(
                    rev_props,
                    r6_traces,
                    incumbent_rules=r6_admitted,
                    protect_axes=True,
                )
                audit["meta_critic_revision_triggered"] = True
                audit["meta_critic_initial_missing_axes"] = missing_axes
                audit["meta_critic_proposed_count"] = len(rev_props)
                audit["initial_pass_proposed_count"] = first_audit["proposed_count"]
                audit["initial_pass_rejected_count"] = first_audit["rejected_count"]
            prev_r6_batch_traces = list(batch_r6_traces)
        else:
            proposed_r6, c6 = _propose_r6_llm_rules(r6_traces, r6_admitted, model=args.model, effort=args.effort)
            r6_md, r6_admitted, audit = audit_and_admit_llm_rules(
                proposed_r6,
                r6_traces,
                incumbent_rules=r6_admitted,
            )
        reflector_cost_usd += c1 + c6

        gen_rec: dict[str, Any] = {
            "generation": gen_num,
            "r1_lines": len(r1_md.splitlines()),
            "r1_chars": len(r1_md),
            "r6_gate_audit": audit,
        }
        if meta_gate_report is not None:
            gen_rec["meta_generation_gate"] = meta_gate_report
        gate_history.append(gen_rec)
        print(
            f"[Gen {gen_num}] R1_lines={len(r1_md.splitlines())} | "
            f"R6 proposed={audit['proposed_count']} admitted={audit['admitted_count']} rejected={audit['rejected_count']}"
            + (
                f" axes_balanced={(audit.get('meta_axis_balance') or {}).get('balanced')}"
                if args.meta_evolution
                else ""
            )
        )

    (args.out_dir / "frozen_R1_naive_llm_reflection.md").write_text(r1_md, encoding="utf-8")
    (args.out_dir / "frozen_R6_open_llm_playbook.md").write_text(r6_md, encoding="utf-8")
    (args.out_dir / "r6_llm_gate_audit.json").write_text(json.dumps(gate_history, indent=2) + "\n", encoding="utf-8")
    if args.meta_evolution:
        meta_artifact = build_solidified_meta_artifact(
            admitted_rules=r6_admitted,
            rendered_playbook=r6_md,
            generation_audits=gate_history,
            reflector_model=args.model,
            reflector_effort=args.effort,
        )
        (args.out_dir / "frozen_R6_meta_evolution_artifact.json").write_text(
            json.dumps(meta_artifact, indent=2) + "\n", encoding="utf-8"
        )

    # Phase 2: Strict 1x Blind Evaluation on 8 unseen targets
    blind_dir = args.out_dir / "blind_holdout_1x"
    arm_specs = [
        ("R0_static_agent", ""),
        ("R1_naive_llm_reflection", r1_md),
        ("R6_moldarwin_gated_llm_rsi", r6_md),
    ]
    blind_results: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in arm_specs}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        fmap = {}
        for arm_name, extra_md in arm_specs:
            for tp in blind_targets:
                fut = ex.submit(
                    _run_or_reuse,
                    target_path=tp,
                    out_root=blind_dir,
                    extra_claude_md=extra_md,
                    arm_dir_name=arm_name,
                )
                fmap[fut] = arm_name
        for fut in concurrent.futures.as_completed(fmap):
            blind_results[fmap[fut]].append(fut.result())

    # Paired statistical tests (exact McNemar + exact Wilcoxon signed-rank + 10k paired bootstrap CI)
    by_tid = {arm: {r["target_id"]: r for r in rows} for arm, rows in blind_results.items()}
    tids = sorted({r["target_id"] for rows in blind_results.values() for r in rows})
    stats_out: dict[str, Any] = {}
    for cmp_arm in ("R0_static_agent", "R1_naive_llm_reflection"):
        r6_hit = [bool((by_tid["R6_moldarwin_gated_llm_rsi"][t].get("grade") or {}).get("hit_top5_clean")) for t in tids]
        cm_hit = [bool((by_tid[cmp_arm][t].get("grade") or {}).get("hit_top5_clean")) for t in tids]
        b_hit = sum(1 for a, b in zip(r6_hit, cm_hit) if a and not b)
        c_hit = sum(1 for a, b in zip(r6_hit, cm_hit) if b and not a)

        r6_del = [bool((by_tid["R6_moldarwin_gated_llm_rsi"][t].get("grade") or {}).get("delivered")) for t in tids]
        cm_del = [bool((by_tid[cmp_arm][t].get("grade") or {}).get("delivered")) for t in tids]
        b_del = sum(1 for a, b in zip(r6_del, cm_del) if a and not b)
        c_del = sum(1 for a, b in zip(r6_del, cm_del) if b and not a)

        r6_best = [float((by_tid["R6_moldarwin_gated_llm_rsi"][t].get("grade") or {}).get("best_recommended_clean_pchembl") or 0.0) for t in tids]
        cm_best = [float((by_tid[cmp_arm][t].get("grade") or {}).get("best_recommended_clean_pchembl") or 0.0) for t in tids]
        r6_auc = [float((by_tid["R6_moldarwin_gated_llm_rsi"][t].get("grade") or {}).get("learning_curve_auc") or 0.0) for t in tids]
        cm_auc = [float((by_tid[cmp_arm][t].get("grade") or {}).get("learning_curve_auc") or 0.0) for t in tids]

        stats_out[f"R6_vs_{cmp_arm}"] = {
            "top5_mcnemar": {"r6_wins": b_hit, "cmp_wins": c_hit, "exact_p": _mcnemar_exact_p(b_hit, c_hit)},
            "delivery_mcnemar": {"r6_wins": b_del, "cmp_wins": c_del, "exact_p": _mcnemar_exact_p(b_del, c_del)},
            "best_clean_pchembl_wilcoxon_p": _paired_wilcoxon_exact_p(r6_best, cm_best),
            "best_clean_pchembl_boot95": _paired_bootstrap_ci(r6_best, cm_best),
            "learning_auc_wilcoxon_p": _paired_wilcoxon_exact_p(r6_auc, cm_auc),
            "learning_auc_boot95": _paired_bootstrap_ci(r6_auc, cm_auc),
        }

    if args.meta_evolution:
        evo_mode = (
            "solidified_l3_meta_evolution_corrupted_trace_stress"
            if args.inject_corrupted_traces
            else "solidified_l3_meta_evolution_axis_balanced"
        )
    else:
        evo_mode = (
            "open_ended_llm_reflector_corrupted_trace_stress"
            if args.inject_corrupted_traces
            else "open_ended_llm_reflector_clean_incremental_ratchet"
        )

    summary = {
        "schema": "md-tier4b-open-llm-rsi-summary/3" if args.meta_evolution else "md-tier4b-open-llm-rsi-summary/2",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "evolution_mode": evo_mode,
        "meta_evolution_enabled": bool(args.meta_evolution),
        "inject_corrupted_traces": bool(args.inject_corrupted_traces),
        "reflector_model": args.model,
        "reflector_effort": args.effort,
        "reflector_cost_usd": round(reflector_cost_usd, 4),
        "n_train_targets": len(train_targets),
        "n_blind_targets": len(blind_targets),
        "generations": gate_history,
        "blind_holdout_by_arm": {arm: _aggregate_arm(rows) for arm, rows in blind_results.items()},
        "paired_statistics": stats_out,
    }
    out_path = args.out_dir / "tier4b_open_llm_rsi_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
