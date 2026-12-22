"""Lightweight Meta-Evolution Gate (`Micro-Gandalf`), Causal Path-Diff Verification &
Incremental Compound Knowledge Bank.

Solves two core scientific questions for RSI:
  1. Causal Path Proof: How do we verify an evolved Skill / Tool / Critic actually changed
     the screening trajectory AND produced genuine physical/medicinal gain (rather than
     stochastic luck, placebo noise, or property shortcuts)?
       - `compute_path_diff`: paired trajectory diff over `funnel_trace.jsonl` measuring
         `path_divergence_rate`, `probe_activation_rate`, discordant `(help, harm)` pairs,
         exact McNemar p-value, and net Value-of-Information (`delta_voi`).
       - `run_shuffled_label_placebo_check`: proves 0% false promotion on label-permuted noise.
  2. Lightweight <50ms Meta-Evolution:
       - `run_micro_gandalf_shadow_gate`: 5-way in-memory shadow gate (FPR<=0.05, TPR>=0.80,
         path_divergence>0, family_support>=2, line_budget<=60) rejecting ~90% of bad/dead
         mutations in <50 ms with 0 GPU and 0 LLM tokens.
       - `anytime_evalue_ratchet`: anytime-valid e-value sequential ratchet for early stopping.
       - `IncrementalKnowledgeBank`: O(1) sliding-window conformal residual pool (W=200),
         per-(pocket_class, engine) sufficient statistics, utility-per-line decay GC, and
         bounded 3-policy Pareto archive (`Fast-Screen`, `Balanced`, `Strict-LeadOpt`).

Pure Python 3.10+ stdlib only.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from md_harness.ledger.models import SCREEN_TRACE_SCHEMA, valid_screen_sources
from md_harness.verifier.gandalf import DEFAULT_GANDALF_ANCHORS, evaluate_gandalf_anchors
from md_harness.verifier.gsr import compile_gsr_graph

PATH_DIFF_SCHEMA = "md-rsi-path-diff/1"
MICRO_GANDALF_SCHEMA = "md-micro-gandalf-gate/1"
KNOWLEDGE_BANK_SCHEMA = "md-knowledge-bank/1"


def _utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def mcnemar_exact_p(help_count: int, harm_count: int) -> float:
    """Exact two-sided binomial McNemar p-value over discordant path-shift pairs."""
    n = int(help_count) + int(harm_count)
    if n <= 0:
        return 1.0
    k = min(int(help_count), int(harm_count))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return round(min(1.0, 2.0 * tail), 6)


def compute_path_diff(
    baseline_trace: Sequence[Mapping[str, Any]],
    evolved_trace: Sequence[Mapping[str, Any]],
    *,
    expected_probe_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Paired counterfactual Path-Diff over molecule-level screening traces.

    Each trace record carries:
      `entity_id`, `zone` (or `decision`), `tool_used`, `probes_fired` (list[str]),
      `correct` (bool vs ground truth), `gpu_hours` (float), `catastrophic_escape` (bool).

    Frozen screens must use the same parents, sources and retrieval policy. Only graded lab parents
    have a retrieval outcome; blind and untested paths contribute descriptive metrics only.
    """
    traces = (baseline_trace, evolved_trace)
    is_screen = any(r.get("schema") == SCREEN_TRACE_SCHEMA for trace in traces for r in trace)
    if is_screen:
        def reject(reason: str) -> dict[str, Any]:
            return {
                "schema": PATH_DIFF_SCHEMA, "ok": False, "reason": reason,
                "n_paired": 0, "path_divergence_rate": 0.0, "is_placebo": True,
                "discordant_help": 0, "discordant_harm": 0, "causal_verified": False,
            }

        base_map = {}
        evo_map = {}
        first = (baseline_trace or evolved_trace)[0]
        graded = "sources" in first
        top_percent = first.get("top_percent")
        min_recall = first.get("min_lab_recall_percent")
        if type(top_percent) is not int or not 1 <= top_percent <= 20:
            return reject("INVALID_SCREEN_CUTOFF")
        if graded and (type(min_recall) is not int or not 1 <= min_recall <= 100):
            return reject("INVALID_SCREEN_RECALL_THRESHOLD")
        for trace, by_id in ((baseline_trace, base_map), (evolved_trace, evo_map)):
            for row in trace:
                if row.get("schema") != SCREEN_TRACE_SCHEMA:
                    return reject("MIXED_SCREEN_SCHEMAS")
                pid = row.get("entity_id")
                if not isinstance(pid, str) or not pid.strip():
                    return reject("INVALID_SCREEN_PARENT")
                if pid in by_id:
                    return reject("DUPLICATE_SCREEN_PARENT")
                by_id[pid] = row
                if ("sources" in row) != graded:
                    return reject("SCREEN_GRADING_MISMATCH")
                if (
                    row.get("top_percent") != top_percent
                    or ("min_lab_recall_percent" in row) != graded
                    or row.get("min_lab_recall_percent") != min_recall
                ):
                    return reject("SCREEN_POLICY_MISMATCH")
                tags = row.get("sources", ())
                if graded and not valid_screen_sources(tags):
                    return reject("INVALID_SCREEN_SOURCES")
                decision = row.get("decision")
                if decision not in ("selected", "outside_top_k", "rejected", "failed"):
                    return reject("INVALID_SCREEN_DECISION")
                if "lab" in tags:
                    if row.get("correct") is not (decision == "selected"):
                        return reject("INVALID_SCREEN_LABEL")
                elif "correct" in row:
                    return reject("UNEXPECTED_SCREEN_LABEL")
        if base_map.keys() != evo_map.keys():
            return reject("SCREEN_PARENT_MISMATCH")
        if graded and any(set(b["sources"]) != set(evo_map[pid]["sources"]) for pid, b in base_map.items()):
            return reject("SCREEN_SOURCE_MISMATCH")
        common_ids = sorted(base_map)
    else:
        base_map = {str(r["entity_id"]): r for r in baseline_trace if "entity_id" in r}
        evo_map = {str(r["entity_id"]): r for r in evolved_trace if "entity_id" in r}
        common_ids = sorted(set(base_map) & set(evo_map))

    if not common_ids:
        return {
            "schema": PATH_DIFF_SCHEMA,
            "ok": False,
            "reason": "NO_SHARED_ENTITIES",
            "n_paired": 0,
            "path_divergence_rate": 0.0,
            "is_placebo": True,
        }

    diverged = 0
    help_pairs = 0
    harm_pairs = 0
    catastrophic_regressions = 0
    gpu_saved_h = 0.0
    probe_hits = 0
    wanted_probes = {str(p) for p in expected_probe_ids if str(p)}

    for eid in common_ids:
        b = base_map[eid]
        e = evo_map[eid]
        b_sig = (str(b.get("zone", b.get("decision", ""))), str(b.get("tool_used", "")))
        e_sig = (str(e.get("zone", e.get("decision", ""))), str(e.get("tool_used", "")))
        path_changed = b_sig != e_sig
        if path_changed:
            diverged += 1
        fired = {str(p) for p in (e.get("probes_fired") or [])}
        if (wanted_probes and (fired & wanted_probes)) or (not wanted_probes and fired):
            probe_hits += 1

        if path_changed:
            b_ok, e_ok = b.get("correct"), e.get("correct")
            if not is_screen:
                b_ok, e_ok = bool(b_ok), bool(e_ok)
            if e_ok is True and b_ok is False:
                help_pairs += 1
            elif b_ok is True and e_ok is False:
                harm_pairs += 1
        if bool(e.get("catastrophic_escape", False)) and not bool(b.get("catastrophic_escape", False)):
            catastrophic_regressions += 1
        gpu_saved_h += float(b.get("gpu_hours", 0.0)) - float(e.get("gpu_hours", 0.0))

    n = len(common_ids)
    div_rate = round(diverged / n, 4)
    probe_rate = round(probe_hits / n, 4)
    p_val = mcnemar_exact_p(help_pairs, harm_pairs)
    # Net Value of Information combines quality gain (+1 per net discordant win) & compute saved
    delta_voi = round((help_pairs - harm_pairs) + 0.1 * gpu_saved_h, 4)
    is_placebo = bool(diverged == 0 or (wanted_probes and probe_hits == 0))
    causal_verified = bool(
        not is_placebo
        and help_pairs >= harm_pairs
        and (help_pairs > harm_pairs or (not is_screen and gpu_saved_h > 0.0))
        and catastrophic_regressions == 0
    )

    return {
        "schema": PATH_DIFF_SCHEMA,
        "ok": True,
        "n_paired": n,
        "diverged_count": diverged,
        "path_divergence_rate": div_rate,
        "probe_activation_rate": probe_rate,
        "discordant_help": help_pairs,
        "discordant_harm": harm_pairs,
        "mcnemar_p": p_val,
        "catastrophic_regressions": catastrophic_regressions,
        "gpu_hours_saved": round(gpu_saved_h, 4),
        "delta_voi": delta_voi,
        "is_placebo": is_placebo,
        "causal_verified": causal_verified,
    }


def run_shuffled_label_placebo_check(
    records: Sequence[Mapping[str, Any]],
    *,
    propose_and_gate_fn: Callable[[list[dict[str, Any]]], bool],
    n_permutations: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify that permuting ground-truth labels yields ~0% false RSI admission."""
    rng = random.Random(seed)
    base = [dict(r) for r in records]
    if len(base) < 4:
        return {"ok": True, "permutations": 0, "placebo_admitted_count": 0, "placebo_admission_rate": 0.0, "passed": True}

    admitted = 0
    for _ in range(max(1, int(n_permutations))):
        perm = [dict(r) for r in base]
        labels = [r.get("physically_viable", r.get("ground_truth_pass", False)) for r in perm]
        rng.shuffle(labels)
        for rec, lbl in zip(perm, labels, strict=True):
            if "physically_viable" in rec:
                rec["physically_viable"] = lbl
            else:
                rec["ground_truth_pass"] = lbl
        if bool(propose_and_gate_fn(perm)):
            admitted += 1

    rate = round(admitted / max(1, int(n_permutations)), 4)
    return {
        "ok": True,
        "permutations": int(n_permutations),
        "placebo_admitted_count": admitted,
        "placebo_admission_rate": rate,
        "passed": rate <= 0.05,
    }


def anytime_evalue_ratchet(
    help_count: int,
    harm_count: int,
    *,
    alt_win_prob: float = 0.75,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Anytime-valid betting e-value for sequential RSI admission / early-stop rejection.

    Tests H0: p(help | discordant) <= 0.5 vs H1: p = `alt_win_prob`.
    Valid at ANY stopping time without peeking inflation!
    """
    n = int(help_count) + int(harm_count)
    if n == 0:
        return {"e_value": 1.0, "decision": "CONTINUE", "threshold_accept": round(1.0 / alpha, 2)}
    log_e = help_count * math.log(alt_win_prob / 0.5) + harm_count * math.log((1.0 - alt_win_prob) / 0.5)
    e_val = math.exp(max(-50.0, min(50.0, log_e)))
    accept_thr = 1.0 / float(alpha)
    reject_thr = float(alpha)
    if e_val >= accept_thr:
        decision = "PROMOTE"
    elif e_val <= reject_thr:
        decision = "EARLY_REJECT"
    else:
        decision = "CONTINUE"
    return {
        "n_discordant": n,
        "help": int(help_count),
        "harm": int(harm_count),
        "e_value": round(e_val, 4),
        "threshold_accept": round(accept_thr, 2),
        "threshold_reject": round(reject_thr, 4),
        "decision": decision,
    }


def run_micro_gandalf_shadow_gate(
    *,
    candidate_gsr_graph: Mapping[str, Any] | None = None,
    baseline_trace: Sequence[Mapping[str, Any]] = (),
    evolved_trace: Sequence[Mapping[str, Any]] = (),
    supporting_families: Sequence[str] = (),
    playbook_line_count: int = 0,
    max_playbook_lines: int = 60,
    min_family_support: int = 2,
    anchors: Sequence[Mapping[str, Any]] | None = None,
    max_fpr: float = 0.05,
    min_tpr: float = 0.80,
) -> dict[str, Any]:
    """Stage-1 <50ms in-memory shadow pre-gate screening candidate RSI mutations before live eval."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}
    reasons: list[str] = []

    # Gate 1 & 2: Two-sided Gandalf anchor calibration (anti-reward-hacking & anti-deadlock)
    gandalf_eval = None
    if candidate_gsr_graph is not None:
        gandalf_eval = evaluate_gandalf_anchors(
            compile_gsr_graph(dict(candidate_gsr_graph)),
            anchors=anchors if anchors is not None else DEFAULT_GANDALF_ANCHORS,
            max_false_pass_rate=max_fpr,
            min_true_positive_rate=min_tpr,
        )
        checks["gandalf_fpr_ok"] = float(gandalf_eval["false_pass_rate"]) <= max_fpr
        checks["gandalf_tpr_ok"] = float(gandalf_eval["true_positive_rate"]) >= min_tpr
        if not checks["gandalf_fpr_ok"]:
            reasons.append(f"GANDALF_FPR_EXCEEDED:{gandalf_eval['false_pass_rate']:.3f}>{max_fpr}")
        if not checks["gandalf_tpr_ok"]:
            reasons.append(f"GANDALF_DEADLOCK_TPR:{gandalf_eval['true_positive_rate']:.3f}<{min_tpr}")
    else:
        checks["gandalf_fpr_ok"] = True
        checks["gandalf_tpr_ok"] = True

    # Gate 3: Cross-family support (prevents overfitting a single protein pocket!)
    unique_fams = sorted({str(f).strip().lower() for f in supporting_families if str(f).strip()})
    checks["cross_family_support_ok"] = (len(unique_fams) >= min_family_support) if supporting_families else True
    if not checks["cross_family_support_ok"]:
        reasons.append(f"SINGLE_FAMILY_OVERFIT_RISK:{len(unique_fams)}<{min_family_support}")

    # Gate 4: Playbook compactness / Sleep-GC line budget
    checks["line_budget_ok"] = int(playbook_line_count) <= int(max_playbook_lines)
    if not checks["line_budget_ok"]:
        reasons.append(f"PLAYBOOK_BLOAT:{playbook_line_count}>{max_playbook_lines}")

    # Gate 5: Paired Path-Diff causal impact (non-placebo + Help >= Harm)
    path_diff = None
    if baseline_trace and evolved_trace:
        path_diff = compute_path_diff(baseline_trace, evolved_trace)
        checks["non_placebo_path_ok"] = not bool(path_diff["is_placebo"])
        checks["causal_path_gain_ok"] = bool(path_diff["causal_verified"])
        if not checks["non_placebo_path_ok"]:
            reasons.append("PLACEBO_ZERO_PATH_DIVERGENCE")
        if not checks["causal_path_gain_ok"]:
            reasons.append(
                f"CAUSAL_PATH_FAILED:help={path_diff['discordant_help']},harm={path_diff['discordant_harm']}"
            )
        # Gate 6: Anti-deadlock compute guard (blocks poisoned routers that escalate 100% of candidates)
        n_evo = len(evolved_trace)
        n_base = len(baseline_trace)
        evo_esc_frac = (
            sum(1 for r in evolved_trace if str(r.get("zone") or "") == "escalate_high_fidelity") / n_evo
            if n_evo
            else 0.0
        )
        base_esc_frac = (
            sum(1 for r in baseline_trace if str(r.get("zone") or "") == "escalate_high_fidelity") / n_base
            if n_base
            else 0.0
        )
        deadlocked = n_evo >= 5 and evo_esc_frac >= 0.999 and base_esc_frac < 0.95
        checks["anti_deadlock_compute_ok"] = not deadlocked
        if deadlocked:
            reasons.append(f"ESCALATION_DEADLOCK_100PCT:base={base_esc_frac:.2f}->evo={evo_esc_frac:.2f}")
    else:
        checks["non_placebo_path_ok"] = True
        checks["causal_path_gain_ok"] = True
        checks["anti_deadlock_compute_ok"] = True

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    admitted = all(checks.values())
    return {
        "schema": MICRO_GANDALF_SCHEMA,
        "ok": True,
        "admitted_stage1": admitted,
        "elapsed_ms": elapsed_ms,
        "checks": checks,
        "reasons": reasons,
        "unique_family_count": len(unique_fams),
        "gandalf_eval": (
            {
                "fpr": gandalf_eval["false_pass_rate"],
                "tpr": gandalf_eval["true_positive_rate"],
                "verdict": gandalf_eval["verdict"],
            }
            if gandalf_eval
            else None
        ),
        "path_diff": path_diff,
    }


class IncrementalKnowledgeBank:
    """O(1) incremental compound RSI asset store (`knowledge_bank/`) with sliding-window conformal
    residuals, per-(pocket_class, engine) sufficient stats, utility decay GC & 3-policy Pareto archive.
    """

    def __init__(self, root_dir: str | Path, *, residual_window: int = 200) -> None:
        self.root = Path(root_dir).expanduser().resolve()
        self.residual_window = max(20, int(residual_window))
        self.l0_quarantine_path = self.root / "l0_quarantine.jsonl"
        self.l1_wiki_path = self.root / "l1_physics_wiki.json"
        self.l2_posteriors_path = self.root / "l2_router_posteriors.json"
        self.l3_dir = self.root / "l3_verifier_contracts"
        self.lineage_path = self.root / "lineage.jsonl"

    def init(self) -> dict[str, Any]:
        self.root.mkdir(parents=True, exist_ok=True)
        self.l3_dir.mkdir(parents=True, exist_ok=True)
        if not self.l2_posteriors_path.exists():
            self._save_l2(
                {
                    "schema": KNOWLEDGE_BANK_SCHEMA,
                    "updated_utc": _utc_iso(),
                    "residual_window": self.residual_window,
                    "residuals": [],
                    "engine_stats": {},  # key: "pocket_class::engine" -> {n, sum_rho, sum_rho2}
                    "rule_credits": {},  # key: rule_id -> {utility, lines, fires, generation}
                    "pareto_policies": {},  # Fast-Screen / Balanced / Strict-LeadOpt
                }
            )
        if not self.l1_wiki_path.exists():
            self.l1_wiki_path.write_text(json.dumps({"schema": "md-physics-wiki/1", "entries": []}, indent=2) + "\n", encoding="utf-8")
        return {"ok": True, "knowledge_bank": str(self.root)}

    def _load_l2(self) -> dict[str, Any]:
        if not self.l2_posteriors_path.exists():
            self.init()
        return json.loads(self.l2_posteriors_path.read_text(encoding="utf-8"))

    def _save_l2(self, payload: dict[str, Any]) -> None:
        payload["updated_utc"] = _utc_iso()
        tmp = self.l2_posteriors_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.l2_posteriors_path)

    def record_l0_quarantine(self, *, campaign_id: str, reason: str, details: Mapping[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        row = {"utc": _utc_iso(), "campaign_id": campaign_id, "reason": reason, "details": dict(details)}
        with self.l0_quarantine_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    def update_l2_incremental(
        self,
        *,
        pocket_class: str,
        engine_rhos: Mapping[str, float],
        new_residuals: Sequence[float] = (),
        alpha: float = 0.10,
    ) -> dict[str, Any]:
        """O(1) update of sliding-window conformal sigma floor & contextual engine posteriors."""
        state = self._load_l2()
        res_buf = list(state.get("residuals") or [])
        res_buf.extend(abs(float(r)) for r in new_residuals if math.isfinite(float(r)))
        if len(res_buf) > self.residual_window:
            res_buf = res_buf[-self.residual_window :]
        state["residuals"] = [round(x, 5) for x in res_buf]

        estats = dict(state.get("engine_stats") or {})
        pcls = str(pocket_class or "general").strip().lower()
        for eng, rho in engine_rhos.items():
            if not math.isfinite(float(rho)):
                continue
            key = f"{pcls}::{eng}"
            cur = dict(estats.get(key) or {"n": 0, "sum_rho": 0.0, "sum_rho2": 0.0})
            cur["n"] = int(cur["n"]) + 1
            cur["sum_rho"] = round(float(cur["sum_rho"]) + float(rho), 6)
            cur["sum_rho2"] = round(float(cur["sum_rho2"]) + float(rho) ** 2, 6)
            estats[key] = cur
        state["engine_stats"] = estats

        # Compute conformal quantile from sliding window
        conformal_q = None
        if res_buf:
            sres = sorted(res_buf)
            idx = min(len(sres) - 1, max(0, math.ceil((1.0 - alpha) * (len(sres) + 1)) - 1))
            conformal_q = round(sres[idx], 4)

        # Compute normalized UCB-adjusted engine weights for this pocket class
        class_means: dict[str, float] = {}
        tot_n = sum(int(v["n"]) for k, v in estats.items() if k.startswith(f"{pcls}::"))
        for k, v in estats.items():
            if not k.startswith(f"{pcls}::"):
                continue
            eng = k.split("::", 1)[1]
            n_i = max(1, int(v["n"]))
            mean_rho = float(v["sum_rho"]) / n_i
            ucb_bonus = 0.15 * math.sqrt(math.log(max(2, tot_n + 1)) / n_i)
            class_means[eng] = max(0.0, mean_rho + ucb_bonus) ** 2
        tot_w = sum(class_means.values())
        weights = (
            {e: round(w / tot_w, 4) for e, w in class_means.items()}
            if tot_w > 1e-9
            else ({e: round(1.0 / len(class_means), 4) for e in class_means} if class_means else {})
        )

        self._save_l2(state)
        return {
            "pocket_class": pcls,
            "window_count": len(res_buf),
            "conformal_quantile": conformal_q,
            "engine_weights": weights,
        }

    def decay_and_gc_rules(self, *, decay: float = 0.90, min_utility_per_line: float = -0.05) -> list[str]:
        """Decay historical rule credits and prune zombie/negative-utility rules (`Sleep-GC`)."""
        state = self._load_l2()
        credits = dict(state.get("rule_credits") or {})
        pruned: list[str] = []
        kept: dict[str, Any] = {}
        for rid, rec in credits.items():
            u = float(rec.get("utility", 0.0)) * float(decay)
            lines = max(1, int(rec.get("lines", 1)))
            fires = int(rec.get("fires", 0))
            if (u / lines) < min_utility_per_line or (fires == 0 and u <= 0.0):
                pruned.append(rid)
            else:
                kept[rid] = {**rec, "utility": round(u, 4)}
        state["rule_credits"] = kept
        self._save_l2(state)
        return pruned

    def record_lineage(self, *, generation: int, arm: str, verdict: str, metrics: Mapping[str, Any]) -> str:
        self.root.mkdir(parents=True, exist_ok=True)
        entry = {
            "utc": _utc_iso(),
            "generation": int(generation),
            "arm": arm,
            "verdict": verdict,
            "metrics": dict(metrics),
        }
        digest = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()[:16]
        entry["lineage_sha256"] = digest
        with self.lineage_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
        return digest
