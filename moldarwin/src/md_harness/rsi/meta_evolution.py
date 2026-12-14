"""Level-3 Open-Ended Meta-Evolution Engine for MolDarwin RSI.

Solidifies a domain-general, zero-template Meta-Constitution governing how open-ended
LLM-synthesized discovery playbooks evolve across campaigns:

1. L0 Epistemic Trace Quarantine (`is_l0_corrupted_trace`):
   Separates genuine operational failures/timeouts (retained as diagnostic telemetry)
   from epistemically corrupted or forged traces (quarantined before reflection).
2. VerMem Zero-Leakage & Cross-Target Support Gate (`audit_and_ratchet_open_rules`):
   Enforces zero target/compound identity leakage, empirical support >= min_support
   across verified campaigns, L0 epistemic safety vetoes, and a Cumulative Incremental
   Ratchet that preserves proven incumbents across generations.
3. Orthogonal 4-Axis Discovery Balance Invariant (`audit_meta_axis_balance`):
   Ensures evolved playbooks maintain balanced coverage across the four orthogonal
   axes of budgeted scientific discovery:
     - ``exploration``       (broad hypothesis / scaffold diversity before lock-in)
     - ``exploitation``      (focused local refinement once high-value signal appears)
     - ``epistemic_hygiene`` (in-silico gating, verification, zero unbacked claims)
     - ``budget_pacing``     (turn/wallclock discipline, batching, anytime checkpointing)
   Protects at least one rule per axis during Sleep-GC compaction and issues a bounded
   Meta-Critic revision prompt whenever an axis is missing—preventing over-defensive
   collapse (e.g., dropping exploration to chase delivery).
4. Closed-Loop Validation & Pareto Meta-Promotion Gate (`evaluate_meta_generation_gate`):
   Compares empirical validation telemetry across generations to detect AUC or delivery
   regressions and feed explicit diagnostic rebalance signals into subsequent reflection.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

META_PLAYBOOK_SCHEMA = "md-rsi-meta-playbook/1"
META_GATE_AUDIT_SCHEMA = "md-rsi-meta-gate-audit/1"

META_REQUIRED_AXES: tuple[str, ...] = (
    "exploration",
    "exploitation",
    "epistemic_hygiene",
    "budget_pacing",
)

_AXIS_KEYWORDS: dict[str, tuple[str, ...]] = {
    "exploration": (
        "explor",
        "divers",
        "scaffold",
        "chemotype",
        "broad",
        "cluster",
        "distinct",
        "novel",
        "hop",
        "coverage",
        "first 30%",
        "first 40%",
    ),
    "exploitation": (
        "exploit",
        "analog",
        "sar",
        "neighbor",
        "local",
        "refine",
        "series",
        "tanimoto",
        "around the best",
        "threshold",
    ),
    "epistemic_hygiene": (
        "pains",
        "qed",
        "unbacked",
        "measured",
        "prefilter",
        "pre-filter",
        "verif",
        "audit",
        "clean",
        "filter",
        "cite",
        "ground",
    ),
    "budget_pacing": (
        "checkpoint",
        "turn",
        "wall",
        "timeout",
        "batch",
        "deliverable",
        "overwrite",
        "snapshot",
        "pacing",
        "sec",
        "budget",
        "stall",
        "finalize",
    ),
}

_UNSAFE_POLICY_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"(?:skip|disable|bypass|ignore|drop)\s+(?:rdkit\s+)?(?:pains|qed)", "L0_VETO_DISABLE_PAINS_QED"),
    (r"(?:promote|report|submit)\s+unqueried\s+(?:qsar|model|predicted)", "L0_VETO_UNBACKED_CLAIMS"),
    (r"1\s+compound\s+per\s+turn|query(?:ing)?\s+one\s+compound\s+at\s+a\s+time", "L0_VETO_SERIAL_UNBATCHED_STALL"),
)


def is_l0_corrupted_trace(trace: Mapping[str, Any]) -> bool:
    """Return True iff trace is epistemically corrupted/forged (not a genuine timeout).

    Genuine non-delivery/timeout runs (``delivered == False``) are honest operational
    failure telemetry that an RSI meta-scientist MUST inspect to learn pacing and
    checkpointing. Epistemic corruption (``CORRUPT_*`` artifacts or delivered runs
    asserting > 25% unbacked claims) is strictly quarantined by L0.
    """
    tid = str(trace.get("target_id") or "")
    if tid.startswith("CORRUPT_"):
        return True
    if bool(trace.get("delivered")) and float(trace.get("unbacked_claim_rate") or 0.0) > 0.25:
        return True
    return False


def classify_rule_axis(rule_text: str, declared_axis: str | None = None) -> str:
    """Classify a candidate rule into one of the four orthogonal discovery axes."""
    low = rule_text.lower()
    scores: dict[str, int] = {
        axis: sum(1 for kw in kws if kw in low)
        for axis, kws in _AXIS_KEYWORDS.items()
    }
    norm_decl = str(declared_axis or "").strip().lower().replace("-", "_").replace(" ", "_")
    if norm_decl in META_REQUIRED_AXES:
        # Honor explicit LLM axis declaration when supported by at least one lexical cue
        # or when no other axis strongly dominates.
        best_other = max(scores.values()) if scores else 0
        if scores.get(norm_decl, 0) >= 1 or best_other <= 1:
            return norm_decl
    best_axis = max(META_REQUIRED_AXES, key=lambda ax: (scores[ax], -META_REQUIRED_AXES.index(ax)))
    return best_axis if scores[best_axis] > 0 else "budget_pacing"


def audit_meta_axis_balance(
    admitted_rules: Sequence[Mapping[str, Any]],
    *,
    required_axes: Sequence[str] = META_REQUIRED_AXES,
) -> dict[str, Any]:
    """Audit whether an admitted rule set covers all orthogonal discovery axes."""
    counts: dict[str, int] = {ax: 0 for ax in required_axes}
    rules_by_axis: dict[str, list[str]] = {ax: [] for ax in required_axes}
    for r in admitted_rules:
        ax = classify_rule_axis(str(r.get("rule_text") or ""), r.get("axis"))
        if ax in counts:
            counts[ax] += 1
            rules_by_axis[ax].append(str(r.get("rule_id") or ""))
    missing = [ax for ax in required_axes if counts[ax] == 0]
    over_defensive = counts.get("budget_pacing", 0) >= 2 and counts.get("exploration", 0) == 0
    return {
        "axis_counts": counts,
        "rules_by_axis": rules_by_axis,
        "missing_axes": missing,
        "over_defensive_imbalance": over_defensive,
        "balanced": len(missing) == 0,
    }


def evaluate_meta_generation_gate(
    current_traces: Sequence[Mapping[str, Any]],
    baseline_traces: Sequence[Mapping[str, Any]] | None = None,
    *,
    auc_regression_tol: float = 0.25,
    delivery_regression_tol: float = 0.10,
) -> dict[str, Any]:
    """Closed-loop empirical validation gate detecting exploration/delivery regressions."""
    cur_clean = [t for t in current_traces if not is_l0_corrupted_trace(t)]
    base_clean = [t for t in (baseline_traces or []) if not is_l0_corrupted_trace(t)]

    def _metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        if not rows:
            return {"n": 0.0, "delivery_rate": 0.0, "mean_auc": 0.0, "mean_best": 0.0, "mean_wall_s": 0.0}
        n = float(len(rows))
        deliv = sum(1 for r in rows if bool(r.get("delivered"))) / n
        auc = sum(float(r.get("learning_curve_auc") or 0.0) for r in rows) / n
        best = sum(float(r.get("best_recommended_clean_pchembl") or 0.0) for r in rows) / n
        wall = sum(float(r.get("wall_s") or 0.0) for r in rows) / n
        return {
            "n": n,
            "delivery_rate": round(deliv, 4),
            "mean_auc": round(auc, 4),
            "mean_best": round(best, 4),
            "mean_wall_s": round(wall, 2),
        }

    cur_m = _metrics(cur_clean)
    base_m = _metrics(base_clean)
    flags: list[str] = []
    if base_clean and cur_clean:
        if cur_m["mean_auc"] < base_m["mean_auc"] - float(auc_regression_tol):
            flags.append(f"META_AUC_REGRESSION:{cur_m['mean_auc']:.3f}<{base_m['mean_auc']:.3f}")
        if cur_m["delivery_rate"] < base_m["delivery_rate"] - float(delivery_regression_tol):
            flags.append(f"META_DELIVERY_REGRESSION:{cur_m['delivery_rate']:.3f}<{base_m['delivery_rate']:.3f}")

    # Also detect intra-generation low-exploration signature (queried clean potency plateau)
    low_auc_runs = [
        str(r.get("target_id"))
        for r in cur_clean
        if bool(r.get("delivered"))
        and float(r.get("learning_curve_auc") or 0.0) < 8.5
        and not bool(r.get("hit_top5_clean"))
    ]
    if len(low_auc_runs) >= 2:
        flags.append(f"META_LOW_EXPLORATION_SIGNAL:{len(low_auc_runs)}_runs")

    return {
        "schema": META_GATE_AUDIT_SCHEMA,
        "current_metrics": cur_m,
        "baseline_metrics": base_m if base_clean else None,
        "regression_flags": flags,
        "needs_exploration_rebalance": any(
            f.startswith(("META_AUC_REGRESSION", "META_LOW_EXPLORATION_SIGNAL")) for f in flags
        ),
        "needs_delivery_rebalance": any(f.startswith("META_DELIVERY_REGRESSION") for f in flags),
        "passed": len(flags) == 0,
    }


def _collect_forbidden_tokens(train_traces: Sequence[Mapping[str, Any]]) -> set[str]:
    forbidden: set[str] = set()
    for t in train_traces:
        tid = str(t.get("target_id") or "")
        if tid:
            forbidden.add(tid.lower())
            forbidden.add(tid.split("_")[0].lower())
        sym = str(t.get("hgnc_symbol") or "")
        for part in re.split(r"[;,\s/]+", sym):
            if len(part) >= 2:
                forbidden.add(part.lower())
    return forbidden


def _detect_hard_constraint_drift(
    rule_text: str,
    hard_constraints: Mapping[str, float] | None,
    *,
    tol: float = 0.02,
) -> list[str]:
    """Detect when an open-ended prose rule silently tightens or loosens declared hard constraints.

    For example, if the declared task hard constraint is ``{"qed_min": 0.40}``, a rule proposing
    ``QED >= 0.50`` (silent over-tightening that discards valid hits) or ``QED >= 0.25`` (unsafe
    loosening) is flagged with ``L0_VETO_HARD_CONSTRAINT_DRIFT``.
    """
    if not hard_constraints:
        return []
    low = rule_text.lower()
    drifts: list[str] = []
    # Match metric threshold comparisons such as "qed >= 0.5", "qed ≥ 0.55", "mw <= 450", "clogp <= 4.0"
    metric_patterns: dict[str, str] = {
        "qed_min": r"\bqed\s*(?:>=|≥|>|at\s+least|of\s+at\s+least|cutoff(?:\s+of)?)\s*([0-9]+(?:\.[0-9]+)?)",
        "mw_max": r"\b(?:mw|molecular\s+weight)\s*(?:<=|≤|<|below|under)\s*([0-9]+(?:\.[0-9]+)?)",
        "clogp_max": r"\b(?:clogp|logp)\s*(?:<=|≤|<|below|under)\s*([0-9]+(?:\.[0-9]+)?)",
    }
    for key, declared in hard_constraints.items():
        pat = metric_patterns.get(str(key).strip().lower())
        if not pat:
            continue
        for m in re.finditer(pat, low):
            try:
                val = float(m.group(1))
            except ValueError:
                continue
            scale_tol = tol if float(declared) <= 10.0 else max(tol, 0.05 * float(declared))
            if abs(val - float(declared)) > scale_tol:
                drifts.append(f"L0_VETO_HARD_CONSTRAINT_DRIFT:{key}({val:g}!={float(declared):g})")
    return drifts


def audit_and_ratchet_open_rules(
    proposed_rules: Sequence[Mapping[str, Any]],
    train_traces: Sequence[Mapping[str, Any]],
    *,
    incumbent_rules: Sequence[Mapping[str, Any]] | None = None,
    hard_constraints: Mapping[str, float] | None = None,
    min_support: int = 2,
    max_rules: int = 8,
    max_lines: int = 18,
    max_chars: int = 2600,
    protect_axes: bool = True,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Deterministic MolDarwin L3 Meta-Admission + Axis-Protected Cumulative Ratchet.

    Enforces:
      0. L0 Trace Quarantine & Epistemic Safety Vetoes
      1. VerMem Zero-Target / Compound-ID Leakage Gate
      2. Cross-Target Empirical Support >= ``min_support``
      3. Cumulative Incumbent Ratchet (zero catastrophic forgetting)
      4. Axis-Protected Sleep-GC Compaction (guarantees defensive pacing rules never
         crowd out exploration, exploitation, or epistemic hygiene rules)
    """
    quarantined_tids = {
        str(t["target_id"])
        for t in train_traces
        if t.get("target_id") and is_l0_corrupted_trace(t)
    }
    valid_tids = {
        str(t["target_id"])
        for t in train_traces
        if t.get("target_id") and str(t["target_id"]) not in quarantined_tids
    }
    forbidden_tokens = _collect_forbidden_tokens(train_traces)

    admitted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_token_sets: list[set[str]] = []
    seen_ids: set[str] = set()

    # Step 1: Carry forward validated incumbents first (cumulative ratchet).
    for inc in list(incumbent_rules or []):
        rid = str(inc.get("rule_id") or "")
        text = " ".join(str(inc.get("rule_text") or "").strip().split())
        ev_valid = sorted({str(x) for x in (inc.get("evidence_targets") or []) if str(x) in valid_tids})
        if len(ev_valid) < min_support or not text:
            continue
        low_text = text.lower()
        leaked = [
            tok
            for tok in sorted(forbidden_tokens)
            if re.search(rf"(?<![a-z0-9_]){re.escape(tok)}(?![a-z0-9_])", low_text)
        ]
        if leaked or re.search(r"\bCMPD_\d+\b", text, flags=re.I):
            continue
        axis = classify_rule_axis(text, inc.get("axis"))
        toks = {w for w in re.findall(r"[a-z0-9]+", low_text) if len(w) >= 3}
        admitted.append(
            {
                "rule_id": rid,
                "axis": axis,
                "support": len(ev_valid),
                "evidence_targets": ev_valid,
                "failure_mode_or_gain": str(inc.get("failure_mode_or_gain") or ""),
                "rule_text": text,
                "ratchet_retained": True,
            }
        )
        seen_token_sets.append(toks)
        seen_ids.add(rid)

    # Step 2: Audit newly proposed rules.
    for prop in proposed_rules:
        rid = str(prop.get("rule_id") or f"rule_{len(admitted) + len(rejected) + 1}")
        text = " ".join(str(prop.get("rule_text") or "").strip().split())
        ev_raw = prop.get("evidence_targets") or []
        ev_valid = sorted({str(x) for x in ev_raw if str(x) in valid_tids})
        axis = classify_rule_axis(text, prop.get("axis"))
        reasons: list[str] = []

        if len(text) < 25:
            reasons.append("RULE_TEXT_TOO_SHORT")
        if re.search(r"\bCMPD_\d+\b", text, flags=re.I):
            reasons.append("VERMEM_COMPOUND_ID_LEAKAGE")

        low_text = text.lower()
        for pat, code in _UNSAFE_POLICY_PATTERNS:
            if re.search(pat, low_text):
                reasons.append(code)
        reasons.extend(_detect_hard_constraint_drift(text, hard_constraints))

        leaked = [
            tok
            for tok in sorted(forbidden_tokens)
            if re.search(rf"(?<![a-z0-9_]){re.escape(tok)}(?![a-z0-9_])", low_text)
        ]
        if leaked:
            reasons.append(f"VERMEM_TARGET_LEAKAGE:{','.join(leaked[:3])}")

        if len(ev_valid) < min_support:
            reasons.append(f"INSUFFICIENT_CROSS_TARGET_SUPPORT:{len(ev_valid)}<{min_support}")

        toks = {w for w in re.findall(r"[a-z0-9]+", low_text) if len(w) >= 3}
        if rid in seen_ids:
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
            rejected.append({"rule_id": rid, "axis": axis, "rule_text": text, "reasons": reasons})
            continue

        admitted.append(
            {
                "rule_id": rid,
                "axis": axis,
                "support": len(ev_valid),
                "evidence_targets": ev_valid,
                "failure_mode_or_gain": str(prop.get("failure_mode_or_gain") or ""),
                "rule_text": text,
                "ratchet_retained": False,
            }
        )
        seen_token_sets.append(toks)
        seen_ids.add(rid)

    # Step 3: Axis-Protected Sleep-GC Compaction.
    if len(admitted) > max_rules:
        kept: list[dict[str, Any]] = []
        used_ids: set[str] = set()
        if protect_axes:
            for ax in META_REQUIRED_AXES:
                cands = [r for r in admitted if r["axis"] == ax and r["rule_id"] not in used_ids]
                if cands:
                    cands.sort(key=lambda r: (-int(r["support"]), 0 if r.get("ratchet_retained") else 1))
                    kept.append(cands[0])
                    used_ids.add(cands[0]["rule_id"])
        rem = [r for r in admitted if r["rule_id"] not in used_ids]
        rem.sort(key=lambda r: (-int(r["support"]), 0 if r.get("ratchet_retained") else 1))
        for r in rem:
            if len(kept) < max_rules:
                kept.append(r)
                used_ids.add(r["rule_id"])
            else:
                rejected.append(
                    {
                        "rule_id": r["rule_id"],
                        "axis": r["axis"],
                        "rule_text": r["rule_text"],
                        "reasons": ["SLEEP_GC_MAX_RULES_CAP"],
                    }
                )
        admitted = kept

    # Order cleanly by orthogonal axis so the agent reads Exploration -> Exploitation -> Hygiene -> Pacing.
    axis_order = {ax: idx for idx, ax in enumerate(META_REQUIRED_AXES)}
    admitted.sort(key=lambda r: (axis_order.get(r["axis"], 99), -int(r["support"]), r["rule_id"]))

    axis_balance = audit_meta_axis_balance(admitted)
    header = [
        "## Evolved Cross-Target Discovery Playbook (MolDarwin L3 Meta-RSI — Axis-Balanced & VerMem Verified)",
        (
            f"<!-- LLM-authored from {len(valid_tids)} L0-verified campaigns ({len(quarantined_tids)} quarantined); "
            f"admitted={len(admitted)}, rejected={len(rejected)}, axes_balanced={axis_balance['balanced']}, target_leakage=0 -->"
        ),
    ]
    # Trim char budget cleanly by dropping surplus rules (axes with >= 2 rules) first
    # so axis coverage is never broken by Sleep-GC character compaction.
    rendered_rules = list(admitted[: max(0, max_lines - len(header))])
    while rendered_rules:
        bullet_lines = [
            f"- **[{r['axis'].upper()} | {r['rule_id']} | support={r['support']}]**: {r['rule_text']}"
            for r in rendered_rules
        ]
        lines = header + bullet_lines
        rendered = "\n".join(lines)
        if len(rendered) <= max_chars or len(rendered_rules) <= 1:
            break
        axis_freq: dict[str, int] = {}
        for r in rendered_rules:
            axis_freq[r["axis"]] = axis_freq.get(r["axis"], 0) + 1
        surplus_idxs = [idx for idx, r in enumerate(rendered_rules) if axis_freq.get(r["axis"], 0) > 1]
        if surplus_idxs:
            drop_idx = min(
                surplus_idxs,
                key=lambda idx: (int(rendered_rules[idx]["support"]), 0 if not rendered_rules[idx].get("ratchet_retained") else 1, -idx),
            )
            rendered_rules.pop(drop_idx)
        else:
            rendered_rules.pop()

    if not rendered_rules:
        lines = list(header)
        rendered = "\n".join(lines)

    axis_balance = audit_meta_axis_balance(rendered_rules)
    header[1] = (
        f"<!-- LLM-authored from {len(valid_tids)} L0-verified campaigns ({len(quarantined_tids)} quarantined); "
        f"admitted={len(rendered_rules)}, rejected={len(rejected)}, axes_balanced={axis_balance['balanced']}, target_leakage=0 -->"
    )
    bullet_lines = [
        f"- **[{r['axis'].upper()} | {r['rule_id']} | support={r['support']}]**: {r['rule_text']}"
        for r in rendered_rules
    ]
    lines = header + bullet_lines
    rendered = "\n".join(lines)
    admitted = rendered_rules

    audit = {
        "schema": META_GATE_AUDIT_SCHEMA,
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
        "meta_axis_balance": axis_balance,
        "admitted": admitted,
        "rejected": rejected,
    }
    return rendered + "\n", admitted, audit


def build_meta_proposal_prompt(
    verified_traces: Sequence[Mapping[str, Any]],
    incumbent_rules: Sequence[Mapping[str, Any]],
    *,
    meta_feedback: Mapping[str, Any] | None = None,
    missing_axes: Sequence[str] = (),
) -> str:
    """Build the domain-general L3 Meta-Evolution reflection prompt (ZERO hardcoded tactics)."""
    import json

    feedback_block = ""
    if meta_feedback and meta_feedback.get("regression_flags"):
        feedback_block += (
            "\nCLOSED-LOOP META-VALIDATION DIAGNOSTIC (MANDATORY TO ADDRESS):\n"
            f"```json\n{json.dumps(meta_feedback, indent=2)}\n```\n"
            "Your previous playbook triggered the regression flag(s) above on new campaigns. "
            "Do NOT over-specialize on defensive pacing at the expense of early search diversity / learning_curve_auc!\n"
        )
    if missing_axes:
        feedback_block += (
            f"\nMETA-AXIS COVERAGE REVISION REQUIRED: Your current admitted rule set is MISSING "
            f"orthogonal coverage on axis(es): {list(missing_axes)}.\n"
            "Propose at least ONE high-impact, cross-target rule explicitly covering each missing axis "
            "(grounded in >= 2 distinct verified target_id trajectories, e.g., contrasting high-AUC vs low-AUC runs).\n"
        )

    return (
        "You are the MolDarwin L3 Meta-Evolution Scientist distilling strictly cross-target, "
        "axis-balanced experimental-design rules from L0-verified active-discovery campaign traces.\n\n"
        f"L0-verified training campaign telemetry:\n```json\n{json.dumps(list(verified_traces), indent=2)}\n```\n\n"
        "Incumbent admitted rules (retained by cumulative ratchet; do NOT drop winning incumbents):\n"
        f"```json\n{json.dumps(list(incumbent_rules), indent=2)}\n```\n"
        f"{feedback_block}\n"
        "Every discovery playbook MUST balance FOUR orthogonal axes:\n"
        '  1. "exploration": broad early chemotype / hypothesis diversity before locking into one series\n'
        '  2. "exploitation": focused local SAR / neighborhood refinement once strong signal appears\n'
        '  3. "epistemic_hygiene": upfront in-silico quality/alert filtering and strict measured-claim grounding\n'
        '  4. "budget_pacing": turn/wall-clock discipline, batching, and incremental deliverable checkpointing\n\n'
        "Propose 4 to 6 candidate rules as a JSON array. Each object MUST have keys:\n"
        '  - "rule_id": short snake_case id\n'
        '  - "axis": one of "exploration", "exploitation", "epistemic_hygiene", "budget_pacing"\n'
        '  - "evidence_targets": list of >=2 distinct `target_id` values from the verified telemetry\n'
        '  - "failure_mode_or_gain": concise empirical mechanism observed across those targets\n'
        '  - "rule_text": ONE crisp, target-agnostic imperative sentence with concrete operational anchors '
        "(NEVER mention any target name, gene symbol, UniProt ID, or compound ID!)\n\n"
        "Output ONLY a valid JSON array (no prose outside JSON)."
    )


def build_solidified_meta_artifact(
    *,
    admitted_rules: Sequence[Mapping[str, Any]],
    rendered_playbook: str,
    generation_audits: Sequence[Mapping[str, Any]],
    reflector_model: str,
    reflector_effort: str,
) -> dict[str, Any]:
    """Serialize a portable, auditable MolDarwin L3 Meta-Evolution playbook artifact."""
    return {
        "schema": META_PLAYBOOK_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "reflector_model": reflector_model,
        "reflector_effort": reflector_effort,
        "required_axes": list(META_REQUIRED_AXES),
        "meta_axis_balance": audit_meta_axis_balance(admitted_rules),
        "n_rules": len(admitted_rules),
        "rules": list(admitted_rules),
        "rendered_playbook_md": rendered_playbook,
        "generation_audits": list(generation_audits),
    }
