"""Content identities shared by the private screen grader and the paired RSI ratchet."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, TypeGuard

from md_harness.bridges import screen
from md_harness.ledger.models import canonical_json_bytes, sha256_bytes
from md_harness.rsi.episode import EpisodeBundle

GRADE_SCHEMA = "md-screen-grade/1"
PREREGISTRATION_SCHEMA = "md-screen-preregistration/1"
DESCRIPTOR_RANKING = "heavy_atom_count_desc_then_parent_id"
MIN_RECALL_PERCENT = 50
MIN_EXCLUSIVE_PERCENT = 1
MIN_LAB_PARENTS = 20
MIN_LAB_SERIES = 5
PREREGISTRATION_POLICY = {
    "endpoint": "lab_membership", "min_exclusive_percent": MIN_EXCLUSIVE_PERCENT,
    "min_prism_models": 2, "overlap_policy": "exclusive_only",
    "min_lab_parents": MIN_LAB_PARENTS, "min_lab_series": MIN_LAB_SERIES,
    "descriptor_ranking": DESCRIPTOR_RANKING,
}
PROTOCOL_FIELDS = (
    "panel_sha256", "pool_sha256", "lab_membership_sha256", "parent_count", "lab_count",
    "top_percent", "top_k", "min_lab_recall_percent", "split", "split_sha256", "budget_sha256",
)


def _is_sha256(value: Any) -> TypeGuard[str]:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def exclusive_quota(parent_count: int) -> int:
    return (parent_count * MIN_EXCLUSIVE_PERCENT + 99) // 100


def exploratory_reasons(
    lab_count: int, series_count: int | None, preregistration_sha256: str | None,
    top_k: int, min_recall: int,
) -> list[str]:
    reasons = []
    if not _is_sha256(preregistration_sha256):
        reasons.append("MISSING_PREREGISTRATION")
    if lab_count < MIN_LAB_PARENTS:
        reasons.append("INSUFFICIENT_LAB_PARENTS")
    if type(series_count) is not int or not MIN_LAB_SERIES <= series_count <= lab_count:
        reasons.append("INSUFFICIENT_LAB_SERIES")
    if top_k < (lab_count * min_recall + 99) // 100:
        reasons.append("UNREACHABLE_RECALL_THRESHOLD")
    return reasons


def screen_registration(
    split: str | None, split_sha256: str | None, budget_sha256: str | None,
) -> dict[str, str]:
    """Unregistered panels remain gradable, but never eligible for the ratchet."""
    if split is None and split_sha256 is None and budget_sha256 is None:
        return {}
    if split not in ("dev", "held_out") or not _is_sha256(split_sha256) or not _is_sha256(budget_sha256):
        raise ValueError(
            "Screen registration requires --split dev|held_out and both --split-sha256 "
            "and --budget-sha256 (64 lowercase hexadecimal digits each)"
        )
    return {"split": split, "split_sha256": split_sha256, "budget_sha256": budget_sha256}


def lab_membership_sha256(sources: dict[str, list[str]]) -> str:
    lab_ids = sorted(pid for pid, tags in sources.items() if "lab" in tags)
    return sha256_bytes(canonical_json_bytes(lab_ids))


def screen_episode_id(task_id: str, panel_sha256: str, trace_sha256: str) -> str:
    identity = sha256_bytes(canonical_json_bytes([task_id, panel_sha256, trace_sha256]))
    return f"screen_{identity[:16]}"


def protocol_sha256(grade: dict[str, Any]) -> str:
    # Run-specific artifacts, task labels and outcomes are evidence, not protocol.
    protocol = {key: grade[key] for key in PROTOCOL_FIELDS}
    return sha256_bytes(canonical_json_bytes({"schema": "md-screen-protocol/1", **protocol}))


def screen_timestamp(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Expected a generation or preregistration timestamp")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Expected a timezone-aware timestamp")
    return stamp


def check_preregistration(design: dict[str, Any], digest: str, expected: dict[str, Any]) -> None:
    if not isinstance(design, dict) or sha256_bytes(canonical_json_bytes(design) + b"\n") != digest:
        raise ValueError("Invalid preregistration digest")
    for key, value in {**expected, "schema": PREREGISTRATION_SCHEMA, **PREREGISTRATION_POLICY}.items():
        if key not in design or type(design[key]) is not type(value) or design[key] != value:
            raise ValueError(f"Screen preregistration mismatch: {key}")
    requests = design.get("approved_requests")
    if (
        not isinstance(requests, list) or not requests or not all(map(_is_sha256, requests))
        or sorted(set(requests)) != requests or not _is_sha256(design.get("lab_sha256"))
        or (design.get("library_sha256") is not None and not _is_sha256(design["library_sha256"]))
        or type(design.get("seed")) is not int
        or type(design.get("lab_series_count")) is not int or design["lab_series_count"] < 1
        or screen_timestamp(design.get("registered_at")) > datetime.now(timezone.utc)
    ):
        raise ValueError("Invalid screen preregistration")


def _check_curve(recalls: Any, cutoff: int) -> None:
    levels = sorted({1, 5, 10, 20, cutoff})
    if not isinstance(recalls, dict) or set(recalls) != {str(p) for p in levels}:
        raise ValueError("INVALID_SCREEN_EVIDENCE: missing retrieval cutoffs")
    previous = 0
    for p in levels:
        recall = recalls[str(p)]
        if type(recall) not in (float, int) or not previous <= recall <= 1:
            raise ValueError("INVALID_SCREEN_EVIDENCE: invalid recall curve")
        previous = recall


def check_descriptor_baseline(baseline: Any, cutoff: int) -> None:
    if not isinstance(baseline, dict) or baseline.get("ranking") != DESCRIPTOR_RANKING:
        raise ValueError("INVALID_SCREEN_SUPPORT: missing descriptor control")
    _check_curve(baseline.get("recall_by_top_percent"), cutoff)


def _checked_grade(ep: EpisodeBundle, split: str | None) -> dict[str, Any]:
    """Check the portable receipt, without following paths supplied by episode authors."""
    grade = ep.screen_grade
    if not isinstance(grade, dict) or grade.get("schema") != GRADE_SCHEMA:
        raise ValueError("SCREEN_PROTOCOL_MISSING: no identified screen grade")
    missing = [key for key in PROTOCOL_FIELDS if grade.get(key) is None]
    if missing:
        raise ValueError(f"SCREEN_PROTOCOL_MISSING: {', '.join(missing)}")
    for key in PROTOCOL_FIELDS:
        if key.endswith("_sha256") and not _is_sha256(grade[key]):
            raise ValueError(f"INVALID_SCREEN_PROTOCOL: {key}")
    if grade["split"] not in ("dev", "held_out") or (split is not None and grade["split"] != split):
        raise ValueError(f"SCREEN_SPLIT_MISMATCH: expected {split or 'dev or held_out'}")
    if grade.get("protocol_sha256") != protocol_sha256(grade):
        raise ValueError("INVALID_SCREEN_PROTOCOL: protocol_sha256")
    if (
        grade.get("ok") is not True
        or ep.status != "completed"
        or grade.get("task_id") != ep.task_id
        or not _is_sha256(grade.get("trace_sha256"))
        or not _is_sha256(grade.get("graded_trace_sha256"))
        or grade["trace_sha256"] != ep.deliverable_sha256
        or ep.episode_id != screen_episode_id(ep.task_id, grade["panel_sha256"], grade["trace_sha256"])
        or grade.get("cost", {}) != ep.cost
        or sha256_bytes(canonical_json_bytes(grade) + b"\n") != ep.grade_receipt_sha256
    ):
        raise ValueError("INVALID_SCREEN_EVIDENCE: episode does not match its grade receipt")

    counts = ("parent_count", "lab_count", "top_k", "top_percent", "min_lab_recall_percent",
              "lab_hits", "required_lab_hits")
    if any(type(grade.get(key)) is not int for key in counts):
        raise ValueError("INVALID_SCREEN_EVIDENCE: expected integer counts and percentages")
    n, hits, cutoff = grade["lab_count"], grade["lab_hits"], grade["top_percent"]
    threshold = grade["min_lab_recall_percent"]
    required = (n * threshold + 99) // 100
    decisions = grade.get("lab_decisions")
    if (
        not isinstance(decisions, dict)
        or not decisions.keys() <= {"selected", "outside_top_k", "rejected", "failed"}
        or any(type(value) is not int or value < 0 for value in decisions.values())
        or sum(decisions.values()) != n
        or decisions.get("selected", 0) != hits
    ):
        raise ValueError("INVALID_SCREEN_EVIDENCE: inconsistent lab decision counts")
    if (
        not 1 <= n <= grade["parent_count"]
        or not 1 <= cutoff <= 20
        or not MIN_RECALL_PERCENT <= threshold <= 100
        or grade["top_k"] != screen.rank_cutoff(grade["parent_count"], cutoff)
        or not 0 <= hits <= min(n, grade["top_k"])
        or grade["required_lab_hits"] != required
        or grade.get("passed") is not (hits >= required)
        or grade["passed"] is not ep.passed
        or type(grade.get("lab_recall")) not in (float, int)
        or grade["lab_recall"] != hits / n
    ):
        raise ValueError("INVALID_SCREEN_EVIDENCE: inconsistent cutoff, recall or pass bit")
    if grade.get("preregistration") is not None or grade.get("preregistration_sha256") is not None:
        # A relabeled held-out receipt must not enter the development reader.
        check_preregistration(grade.get("preregistration"), grade.get("preregistration_sha256"), {
            key: grade.get(key) for key in (
                "split", "split_sha256", "budget_sha256", "lab_membership_sha256", "lab_series_count",
                "top_percent", "min_lab_recall_percent", "endpoint",
            )
        })
    recalls = grade.get("recall_by_top_percent")
    _check_curve(recalls, cutoff)
    if recalls[str(cutoff)] != grade["lab_recall"]:
        raise ValueError("INVALID_SCREEN_EVIDENCE: recall curve differs at primary cutoff")
    return grade


def _check_ratchet_support(grade: dict[str, Any]) -> None:
    """Development reflection can read a dev grade; paired admission needs support too."""
    parents, lab = grade["parent_count"], grade["lab_count"]
    reasons = exploratory_reasons(
        lab, grade.get("lab_series_count"), grade.get("preregistration_sha256"),
        grade["top_k"], grade["min_lab_recall_percent"],
    )
    if (
        parents < screen.MIN_PARENTS or reasons or grade.get("exploratory") is not False
        or grade.get("exploratory_reasons") != [] or grade.get("endpoint") != "lab_membership"
    ):
        raise ValueError("EXPLORATORY_SCREEN: insufficient independent support or preregistration")
    check_descriptor_baseline(grade.get("descriptor_baseline"), grade["top_percent"])

    quota = exclusive_quota(parents)
    counts, contributions = grade.get("source_counts"), grade.get("prism_contributions")
    if (
        not isinstance(counts, dict) or counts.get("lab") != lab
        or any(type(v) is not int or not 0 <= v <= parents for v in counts.values())
        or sum(counts.values()) < parents or not isinstance(contributions, dict)
        or type(grade.get("min_exclusive_per_model")) is not int
        or grade["min_exclusive_per_model"] != quota
        or set(contributions) != set(counts) - {"lab", "library"}
    ):
        raise ValueError("INVALID_SCREEN_SUPPORT: inconsistent source counts")
    exclusive = {}
    overlaps = ("lab_overlap", "library_overlap", "model_overlap")
    for tag, stats in contributions.items():
        if (
            not isinstance(tag, str) or not re.fullmatch(r"prism:[a-z0-9_-]+", tag)
            or not isinstance(stats, dict)
            or any(type(stats.get(k)) is not int or stats[k] < 0 for k in ("exclusive", "overlap", *overlaps))
            or stats["exclusive"] + stats["overlap"] != counts[tag]
            or not max(stats[k] for k in overlaps) <= stats["overlap"] <= sum(stats[k] for k in overlaps)
            or stats["lab_overlap"] > lab or stats["library_overlap"] > counts.get("library", 0)
        ):
            raise ValueError("INVALID_SCREEN_SUPPORT: inconsistent generator counts")
        exclusive[tag] = stats["exclusive"]
    qualified = sorted(tag for tag, n in exclusive.items() if n >= quota)
    if (len(qualified) < 2 or grade.get("qualifying_prism_models") != qualified
            or sum(exclusive.values()) + max(lab, counts.get("library", 0)) > parents):
        raise ValueError("INVALID_SCREEN_SUPPORT: insufficient exclusive PRISM contributions")


def compare_screen_pair(
    baseline: EpisodeBundle, candidate: EpisodeBundle, *, split: str | None,
) -> dict[str, Any]:
    """Verify both portable receipt snapshots before comparing their retrieval outcomes."""
    base = _checked_grade(baseline, split)
    cand = _checked_grade(candidate, split)
    # The pinned panel covers the design. Keep the A2 protocol digest stable and
    # reject inconsistent portable summaries even when the panel hash is reused.
    support = ("preregistration_sha256", "lab_series_count", "source_counts",
               "prism_contributions", "descriptor_baseline")
    changed = [key for key in (*PROTOCOL_FIELDS, *support) if base.get(key) != cand.get(key)]
    if changed:
        raise ValueError(f"SCREEN_PROTOCOL_MISMATCH: {', '.join(changed)}")
    _check_ratchet_support(base)
    _check_ratchet_support(cand)
    same_trace = base["trace_sha256"] == cand["trace_sha256"]
    same_graded = base["graded_trace_sha256"] == cand["graded_trace_sha256"]
    if (same_trace and not same_graded) or (
        same_graded and base["recall_by_top_percent"] != cand["recall_by_top_percent"]
    ):
        raise ValueError("INVALID_SCREEN_EVIDENCE: identical trace with conflicting grades")

    def evidence(ep: EpisodeBundle, grade: dict[str, Any]) -> dict[str, Any]:
        return {
            "episode_id": ep.episode_id,
            "grade_receipt_sha256": ep.grade_receipt_sha256,
            "trace_sha256": grade["trace_sha256"],
            "graded_trace_sha256": grade["graded_trace_sha256"],
            "passed": ep.passed,
            "lab_hits": grade["lab_hits"],
            "lab_recall": grade["lab_recall"],
            "recall_by_top_percent": dict(grade["recall_by_top_percent"]),
        }

    return {
        "protocol_sha256": base["protocol_sha256"],
        "protocol": {key: base[key] for key in PROTOCOL_FIELDS},
        "baseline": evidence(baseline, base),
        "candidate": evidence(candidate, cand),
        "lab_recall_delta": (cand["lab_hits"] - base["lab_hits"]) / base["lab_count"],
        "recall_delta_by_top_percent": {
            key: cand["recall_by_top_percent"][key] - val
            for key, val in base["recall_by_top_percent"].items()
        },
    }
