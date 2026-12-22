"""Paired held-out McNemar ratchet and hash-chained signed RSI review ledger."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

from md_harness.rsi.casebook import VALID_CASE_VERDICTS, record_case
from md_harness.rsi.episode import EpisodeBundle
from md_harness.rsi.screen_protocol import compare_screen_pair

DECISION_SCHEMA = "md-rsi-decision/1"
VALID_TRACKS = frozenset({"code_instrument", "conditional_skill", "boundary_hardening"})
VALID_DECISIONS = frozenset({"admit", "reject", "defer"})


def exact_mcnemar_pvalue(loss: int, gain: int) -> float:
    """Exact two-sided McNemar p-value using pure Python math.comb (binomial p=0.5).

    Args:
        loss: Number of paired tasks where baseline passed and candidate failed (n_10).
        gain: Number of paired tasks where baseline failed and candidate passed (n_01).
    """
    if loss < 0 or gain < 0:
        raise ValueError(f"Discordant counts must be non-negative (loss={loss}, gain={gain})")
    n = loss + gain
    if n == 0:
        return 1.0
    k = min(loss, gain)
    tail_num = sum(math.comb(n, i) for i in range(k + 1))
    two_sided = Fraction(2 * tail_num, 1 << n)
    return min(1.0, float(two_sided))


@dataclass(frozen=True)
class PairedComparison:
    common_task_ids: tuple[str, ...]
    baseline_only_task_ids: tuple[str, ...]
    candidate_only_task_ids: tuple[str, ...]
    baseline_duplicate_task_ids: tuple[str, ...]
    candidate_duplicate_task_ids: tuple[str, ...]
    both_pass: int
    gain: int
    loss: int
    both_fail: int
    baseline_pass: int
    candidate_pass: int
    net_gain: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    mcnemar_p_value: float | None
    cost_deltas: dict[str, dict[str, float | None]]
    pairing_errors: tuple[str, ...] = ()
    screen_pairs: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def mean_lab_recall_delta(self) -> float | None:
        if not self.screen_pairs:
            return None
        # Compare the sign before rounding, including cancellations across lab sizes.
        deltas = (
            Fraction(
                pair["candidate"]["lab_hits"] - pair["baseline"]["lab_hits"],
                pair["protocol"]["lab_count"],
            )
            for pair in self.screen_pairs.values()
        )
        return float(sum(deltas) / len(self.screen_pairs))

    def screen_summary(self) -> dict[str, Any]:
        if self.pairing_errors:
            return {"pairing_errors": list(self.pairing_errors)}
        if not self.screen_pairs:
            return {}
        return {
            "screen_pairs": self.screen_pairs,
            "mean_lab_recall_delta": self.mean_lab_recall_delta,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_common": len(self.common_task_ids),
            "common_task_ids": list(self.common_task_ids),
            "baseline_only_task_ids": list(self.baseline_only_task_ids),
            "candidate_only_task_ids": list(self.candidate_only_task_ids),
            "baseline_duplicate_task_ids": list(self.baseline_duplicate_task_ids),
            "candidate_duplicate_task_ids": list(self.candidate_duplicate_task_ids),
            "both_pass": self.both_pass,
            "gain": self.gain,
            "loss": self.loss,
            "both_fail": self.both_fail,
            "baseline_pass": self.baseline_pass,
            "candidate_pass": self.candidate_pass,
            "net_gain": self.net_gain,
            "baseline_pass_rate": round(self.baseline_pass_rate, 6),
            "candidate_pass_rate": round(self.candidate_pass_rate, 6),
            "pass_rate_delta": round(self.pass_rate_delta, 6),
            "mcnemar_p_value": self.mcnemar_p_value,
            "cost_deltas": self.cost_deltas,
            **self.screen_summary(),
        }


@dataclass(frozen=True)
class RatchetDecision:
    proposal_id: str
    track: str
    decision: str
    reasons: tuple[str, ...]
    claims_verified: bool
    verification_evidence: tuple[str, ...]
    comparison: PairedComparison
    dev_comparison: PairedComparison | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "proposal_id": self.proposal_id,
            "track": self.track,
            "decision": self.decision,
            "reasons": list(self.reasons),
            "claims_verified": self.claims_verified,
            "verification_evidence": list(self.verification_evidence),
            "comparison": self.comparison.to_dict(),
        }
        if self.dev_comparison is not None:
            payload["dev_comparison"] = self.dev_comparison.to_dict()
        return payload


def compare_paired_episodes(
    baseline: Sequence[EpisodeBundle],
    candidate: Sequence[EpisodeBundle],
    *,
    split: str | None = "held_out",
    verification_evidence: Sequence[str] | None = None,
) -> PairedComparison:
    """Compare identified pairs. Admission additionally requires role-pinned grade receipts."""
    base_counts = Counter(ep.task_id for ep in baseline)
    cand_counts = Counter(ep.task_id for ep in candidate)
    base_dups = tuple(sorted(tid for tid, count in base_counts.items() if count > 1))
    cand_dups = tuple(sorted(tid for tid, count in cand_counts.items() if count > 1))

    base_map = {ep.task_id: ep for ep in baseline}
    cand_map = {ep.task_id: ep for ep in candidate}

    common = tuple(sorted(set(base_map) & set(cand_map)))
    base_only = tuple(sorted(set(base_map) - set(cand_map)))
    cand_only = tuple(sorted(set(cand_map) - set(base_map)))

    # Inspect the original sequences: a duplicate generic record must not hide a screen.
    screen_tasks = {ep.task_id for side in (baseline, candidate) for ep in side if ep.is_screen}
    screen_pairs = {}
    errors = []
    seen_traces = set()
    for tid in sorted(screen_tasks):
        if base_counts[tid] != 1 or cand_counts[tid] != 1:
            errors.append(f"UNPAIRED_SCREEN_TASK: {tid} requires exactly one episode per side")
            continue
        try:
            pair = compare_screen_pair(base_map[tid], cand_map[tid], split=split)
        except ValueError as exc:
            errors.append(f"{exc} (task_id={tid})")
            continue
        traces = (pair["baseline"]["trace_sha256"], pair["candidate"]["trace_sha256"])
        if traces in seen_traces:
            errors.append(f"REPLAYED_SCREEN_PAIR: duplicate trace pair (task_id={tid})")
        seen_traces.add(traces)
        screen_pairs[tid] = pair

    if screen_pairs and not errors and verification_evidence is not None:
        for role in ("baseline", "candidate"):
            expected = {f"{role}:{p[role]['grade_receipt_sha256']}" for p in screen_pairs.values()}
            provided = {item for item in verification_evidence if item.startswith(f"{role}:")}
            if expected != provided:
                errors.append(
                    f"SCREEN_EVIDENCE_MISMATCH: require --evidence {role}:<grade_receipt_sha256> "
                    "for each held-out screen"
                )

    # Never silently test a surviving subset or turn an invalid pair into a tie.
    if errors:
        common = ()
        screen_pairs = {}

    both_pass = 0
    gain = 0
    loss = 0
    both_fail = 0
    for tid in common:
        b_ok = base_map[tid].passed
        c_ok = cand_map[tid].passed
        if b_ok and c_ok:
            both_pass += 1
        elif not b_ok and c_ok:
            gain += 1
        elif b_ok and not c_ok:
            loss += 1
        else:
            both_fail += 1

    n_common = len(common)
    baseline_pass = both_pass + loss
    candidate_pass = both_pass + gain
    net_gain = gain - loss
    baseline_rate = baseline_pass / n_common if n_common else 0.0
    candidate_rate = candidate_pass / n_common if n_common else 0.0
    rate_delta = candidate_rate - baseline_rate
    p_value = None if errors else exact_mcnemar_pvalue(loss=loss, gain=gain)

    cost_keys: set[str] = set()
    for tid in common:
        cost_keys.update(base_map[tid].cost.keys())
        cost_keys.update(cand_map[tid].cost.keys())

    cost_deltas: dict[str, dict[str, float | None]] = {}
    for metric in sorted(cost_keys):
        b_vals = [base_map[tid].cost.get(metric, 0.0) for tid in common]
        c_vals = [cand_map[tid].cost.get(metric, 0.0) for tid in common]
        b_total = sum(b_vals)
        c_total = sum(c_vals)
        d_total = c_total - b_total
        b_mean = b_total / n_common if n_common else 0.0
        c_mean = c_total / n_common if n_common else 0.0
        ratio = round(c_total / b_total, 6) if b_total > 0 else None
        cost_deltas[metric] = {
            "baseline_total": round(b_total, 6),
            "candidate_total": round(c_total, 6),
            "delta_total": round(d_total, 6),
            "baseline_mean": round(b_mean, 6),
            "candidate_mean": round(c_mean, 6),
            "delta_mean": round(c_mean - b_mean, 6),
            "ratio": ratio,
        }

    return PairedComparison(
        common_task_ids=common,
        baseline_only_task_ids=base_only,
        candidate_only_task_ids=cand_only,
        baseline_duplicate_task_ids=base_dups,
        candidate_duplicate_task_ids=cand_dups,
        both_pass=both_pass,
        gain=gain,
        loss=loss,
        both_fail=both_fail,
        baseline_pass=baseline_pass,
        candidate_pass=candidate_pass,
        net_gain=net_gain,
        baseline_pass_rate=baseline_rate,
        candidate_pass_rate=candidate_rate,
        pass_rate_delta=rate_delta,
        mcnemar_p_value=p_value,
        cost_deltas=cost_deltas,
        pairing_errors=tuple(errors),
        screen_pairs=screen_pairs,
    )


def evaluate_ratchet(
    baseline: Sequence[EpisodeBundle],
    candidate: Sequence[EpisodeBundle],
    *,
    proposal_id: str,
    track: str,
    claims_verified: bool = False,
    verification_evidence: Sequence[str] = (),
    alpha: float = 0.05,
    require_significance: bool = False,
    min_common_tasks: int = 1,
    max_held_out_losses: int | None = None,
    max_cost_ratio: float | None = None,
    allow_cost_win: bool = True,
    min_cost_reduction_ratio: float = 0.1,
    dev_baseline: Sequence[EpisodeBundle] | None = None,
    dev_candidate: Sequence[EpisodeBundle] | None = None,
) -> RatchetDecision:
    """Enforce fail-closed admission gates (admit | reject | defer) on held-out episodes."""
    clean_evidence = tuple(e.strip() for e in verification_evidence if e.strip())
    comp = compare_paired_episodes(baseline, candidate, verification_evidence=clean_evidence)
    dev_comp = (
        compare_paired_episodes(dev_baseline, dev_candidate, split="dev")
        if dev_baseline is not None and dev_candidate is not None
        else None
    )

    reject_reasons = list(comp.pairing_errors)
    if dev_comp is not None:
        reject_reasons.extend(f"DEV_{error}" for error in dev_comp.pairing_errors)
    elif any(ep.is_screen for ep in (dev_baseline or dev_candidate or ())):
        reject_reasons.append("UNPAIRED_SCREEN_TASK: provide both dev splits")
    defer_reasons: list[str] = []

    if not proposal_id.strip():
        reject_reasons.append("MISSING_PROPOSAL_ID: proposal_id must be non-empty")
    if track not in VALID_TRACKS:
        reject_reasons.append(
            f"INVALID_TRACK: {track!r} must be one of {sorted(VALID_TRACKS)}"
        )
    if not claims_verified or not clean_evidence:
        reject_reasons.append(
            "UNVALIDATED_CLAIMS: independent verification (--claims-verified + non-empty evidence) is required"
        )
    if comp.baseline_duplicate_task_ids or comp.candidate_duplicate_task_ids:
        reject_reasons.append(
            "AMBIGUOUS_DUPLICATE_TASKS: duplicate task_id entries detected in held-out bundle"
        )
    if not comp.common_task_ids and not comp.pairing_errors:
        reject_reasons.append("NO_COMMON_HELD_OUT_TASKS: zero paired held-out tasks to compare")
    recall_delta = comp.mean_lab_recall_delta
    if recall_delta is not None and recall_delta < 0:
        reject_reasons.append(f"HELD_OUT_RECALL_REGRESSION: mean_lab_recall_delta={recall_delta:.6g}")
    if comp.net_gain < 0:
        reject_reasons.append(
            f"HELD_OUT_NET_REGRESSION: net_gain={comp.net_gain} (gain={comp.gain}, loss={comp.loss})"
        )
    if max_held_out_losses is not None and comp.loss > max_held_out_losses:
        reject_reasons.append(
            f"EXCESS_HELD_OUT_LOSSES: loss={comp.loss} exceeds max_held_out_losses={max_held_out_losses}"
        )

    if max_cost_ratio is not None:
        for metric, stats in comp.cost_deltas.items():
            ratio = stats.get("ratio")
            if ratio is not None and ratio > max_cost_ratio:
                reject_reasons.append(
                    f"COST_REGRESSION: {metric} ratio={ratio} exceeds max_cost_ratio={max_cost_ratio}"
                )

    if reject_reasons:
        return RatchetDecision(
            proposal_id=proposal_id.strip(),
            track=track,
            decision="reject",
            reasons=tuple(reject_reasons),
            claims_verified=bool(claims_verified and clean_evidence and not comp.pairing_errors),
            verification_evidence=clean_evidence,
            comparison=comp,
            dev_comparison=dev_comp,
        )

    # Non-regression passed; evaluate admit vs defer
    assert comp.mcnemar_p_value is not None
    if len(comp.common_task_ids) < min_common_tasks:
        defer_reasons.append(
            f"INSUFFICIENT_SAMPLE_SIZE: n_common={len(comp.common_task_ids)} < min_common_tasks={min_common_tasks}"
        )

    if comp.net_gain > 0:
        if require_significance and comp.mcnemar_p_value > alpha:
            defer_reasons.append(
                f"NOT_STATISTICALLY_SIGNIFICANT: mcnemar_p={comp.mcnemar_p_value:.6g} > alpha={alpha}"
            )
    else:
        # comp.net_gain == 0: allow admission only for a lossless verified cost reduction
        qualifies_cost_win = False
        recall_loss = any(pair["lab_recall_delta"] < 0 for pair in comp.screen_pairs.values())
        if allow_cost_win and comp.loss == 0 and not recall_loss and comp.cost_deltas:
            ratios = [
                stats["ratio"]
                for stats in comp.cost_deltas.values()
                if stats["ratio"] is not None
            ]
            has_regression = any(r > 1.0 + 1e-9 for r in ratios)
            has_reduction = any(r <= 1.0 - min_cost_reduction_ratio + 1e-9 for r in ratios)
            if has_reduction and not has_regression:
                qualifies_cost_win = True
        if not qualifies_cost_win:
            defer_reasons.append(
                f"NO_NET_HELD_OUT_GAIN: net_gain=0 (gain={comp.gain}, loss={comp.loss}) without lossless cost win"
            )

    if defer_reasons:
        return RatchetDecision(
            proposal_id=proposal_id.strip(),
            track=track,
            decision="defer",
            reasons=tuple(defer_reasons),
            claims_verified=True,
            verification_evidence=clean_evidence,
            comparison=comp,
            dev_comparison=dev_comp,
        )

    admit_reason = (
        f"HELD_OUT_NET_GAIN: +{comp.net_gain} tasks (gain={comp.gain}, loss={comp.loss}, p={comp.mcnemar_p_value:.6g})"
        if comp.net_gain > 0
        else "LOSSLESS_COST_WIN: zero held-out regressions with verified cost reduction"
    )
    return RatchetDecision(
        proposal_id=proposal_id.strip(),
        track=track,
        decision="admit",
        reasons=(admit_reason,),
        claims_verified=True,
        verification_evidence=clean_evidence,
        comparison=comp,
        dev_comparison=dev_comp,
    )


def _canonical_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _read_last_record_hash(log_path: Path) -> str | None:
    if not log_path.is_file():
        return None
    lines = [line.strip() for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return None
    last = json.loads(lines[-1])
    return str(last.get("record_sha256") or "") or None


def append_decision_record(
    log_path: Path | str,
    decision: RatchetDecision,
    *,
    reviewer: str,
    notes: str = "",
    signing_key: str | None = None,
) -> dict[str, Any]:
    """Append a hash-chained (and optionally HMAC-signed) RSI review record to JSONL."""
    if not reviewer.strip():
        raise ValueError("reviewer must be non-empty")
    if decision.decision not in VALID_DECISIONS:
        raise ValueError(f"Invalid decision {decision.decision!r}")

    target = Path(log_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    prev_hash = _read_last_record_hash(target)

    evidence_digest = hashlib.sha256(
        "\n".join(decision.verification_evidence).encode("utf-8")
    ).hexdigest()

    body: dict[str, Any] = {
        "schema": DECISION_SCHEMA,
        "decision_id": f"rsi-{uuid.uuid4().hex[:12]}",
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "reviewer": reviewer.strip(),
        "notes": notes.strip(),
        "evidence_sha256": evidence_digest,
        "prev_record_sha256": prev_hash,
        **decision.to_dict(),
    }
    raw_body = _canonical_bytes(body)
    record_sha256 = hashlib.sha256(raw_body).hexdigest()

    record: dict[str, Any] = dict(body)
    record["record_sha256"] = record_sha256
    if signing_key:
        record["signature_alg"] = "hmac-sha256"
        record["signature"] = hmac.new(
            signing_key.encode("utf-8"), raw_body, hashlib.sha256
        ).hexdigest()
    else:
        record["signature_alg"] = "sha256-chain"
        record["signature"] = record_sha256

    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
    return record


def verify_decision_log(
    log_path: Path | str,
    *,
    signing_key: str | None = None,
) -> dict[str, Any]:
    """Verify hash chain and optional HMAC signatures across an append-only RSI decision log."""
    target = Path(log_path).expanduser().resolve()
    if not target.is_file():
        return {"ok": False, "count": 0, "errors": [f"Log file not found: {target}"]}

    errors: list[str] = []
    expected_prev: str | None = None
    count = 0
    for idx, raw_line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        count += 1
        rec = json.loads(stripped)
        if rec.get("schema") != DECISION_SCHEMA:
            errors.append(f"Line {idx}: invalid schema {rec.get('schema')!r}")
        if rec.get("prev_record_sha256") != expected_prev:
            errors.append(
                f"Line {idx}: broken hash chain (expected prev={expected_prev!r}, "
                f"got {rec.get('prev_record_sha256')!r})"
            )
        body = {
            k: v
            for k, v in rec.items()
            if k not in {"record_sha256", "signature", "signature_alg"}
        }
        raw_body = _canonical_bytes(body)
        computed_hash = hashlib.sha256(raw_body).hexdigest()
        if rec.get("record_sha256") != computed_hash:
            errors.append(f"Line {idx}: record_sha256 mismatch")
        if rec.get("signature_alg") == "hmac-sha256":
            if signing_key is None:
                errors.append(f"Line {idx}: HMAC-signed record requires signing_key to verify")
            else:
                expected_sig = hmac.new(
                    signing_key.encode("utf-8"), raw_body, hashlib.sha256
                ).hexdigest()
                if not hmac.compare_digest(str(rec.get("signature", "")), expected_sig):
                    errors.append(f"Line {idx}: HMAC signature mismatch")
        elif rec.get("signature") != computed_hash:
            errors.append(f"Line {idx}: sha256-chain signature mismatch")

        expected_prev = rec.get("record_sha256")

    return {
        "ok": len(errors) == 0,
        "count": count,
        "log_path": str(target),
        "errors": errors,
    }


def comparison_to_observed_delta(comparison: PairedComparison) -> dict[str, Any]:
    """Extract normalized observed delta metrics (net gain, pass rates, wall/cost ratios) for SIM casebook."""
    cost_ratios: dict[str, float | None] = {
        metric: stats.get("ratio") for metric, stats in comparison.cost_deltas.items()
    }
    wall_stats = (
        comparison.cost_deltas.get("wall_s")
        or comparison.cost_deltas.get("wall_seconds")
        or {}
    )
    return {
        "net_gain": comparison.net_gain,
        "gain": comparison.gain,
        "loss": comparison.loss,
        "n_common": len(comparison.common_task_ids),
        "baseline_pass_rate": round(comparison.baseline_pass_rate, 6),
        "candidate_pass_rate": round(comparison.candidate_pass_rate, 6),
        "pass_rate_delta": round(comparison.pass_rate_delta, 6),
        "mcnemar_p_value": comparison.mcnemar_p_value,
        "wall_ratio": wall_stats.get("ratio"),
        "cost_ratios": cost_ratios,
        **comparison.screen_summary(),
    }


def append_ratchet_casebook_record(
    casebook_path: Path | str,
    *,
    verdict: str,
    problem_class: str = "general_evolution",
    pack_id: str = "unclassified",
    model: str = "unspecified",
    harness_version: str = "0.1.0",
    hypothesis: str,
    track: str,
    observed_delta: Any,
    falsification_lesson: str = "",
    mutation_summary: Any = None,
    expected_delta: Any = None,
    eval_context: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Auto-append a hash-chained SIM casebook record when verdict is in ('ADMIT', 'REJECT', 'DEFER')."""
    verdict_upper = str(verdict or "").strip().upper()
    if verdict_upper not in VALID_CASE_VERDICTS:
        return None

    clean_problem = str(problem_class or "").strip() or "general_evolution"
    clean_pack = str(pack_id or "").strip() or "unclassified"
    clean_model = str(model or "").strip() or "unspecified"
    clean_version = str(harness_version or "").strip() or "0.1.0"
    clean_hyp = str(hypothesis or "").strip() or f"{clean_pack} ({track}) ratchet evaluation"
    clean_track = str(track or "").strip() or "conditional_skill"

    return record_case(
        casebook_path,
        problem_class=clean_problem,
        pack_id=clean_pack,
        model=clean_model,
        harness_version=clean_version,
        hypothesis=clean_hyp,
        track=clean_track,
        mutation_summary={} if mutation_summary is None else mutation_summary,
        expected_delta={"net_gain": ">0"} if expected_delta is None else expected_delta,
        observed_delta=observed_delta,
        verdict=verdict_upper,
        falsification_lesson=str(falsification_lesson or ""),
        eval_context=dict(eval_context or {}),
    )
