"""Frozen md-episode/1 loader and aggregate summarizer for offline RSI review."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from md_harness.ledger.models import EPISODE_SCHEMA, SCREEN_TRACE_SCHEMA


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class EpisodeBundle:
    """Immutable view of a frozen md-episode/1 record."""

    schema: str
    episode_id: str
    harness_version: str
    profile: str
    task_id: str
    status: str
    passed: bool
    cost: dict[str, float]
    deliverable_sha256: str | None
    failures: tuple[str, ...]
    trace_path: str
    source_path: str | None = None
    pack_id: str | None = None
    screen_grade: dict[str, Any] | None = None
    grade_receipt_sha256: str | None = None

    @property
    def is_screen(self) -> bool:
        # Older graded screens have no embedded receipt. Do not treat them as generic
        # tasks, or classify every lead-e2e campaign as a screen.
        return (
            self.screen_grade is not None
            or self.grade_receipt_sha256 is not None
            or self.episode_id.startswith("screen_")
            or Path(self.trace_path).name == "graded_trace.jsonl"
            or "LAB_RECALL_BELOW_THRESHOLD" in self.failures
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema": self.schema,
            "episode_id": self.episode_id,
            "harness_version": self.harness_version,
            "profile": self.profile,
            "task_id": self.task_id,
            "status": self.status,
            "passed": self.passed,
            "cost": dict(self.cost),
            "deliverable_sha256": self.deliverable_sha256,
            "failures": list(self.failures),
            "trace_path": self.trace_path,
        }
        if self.pack_id is not None:
            out["pack_id"] = self.pack_id
        if self.screen_grade is not None:
            out["screen_grade"] = deepcopy(self.screen_grade)
        if self.grade_receipt_sha256 is not None:
            out["grade_receipt_sha256"] = self.grade_receipt_sha256
        return out


def parse_episode_dict(data: Any, *, source_path: str | None = None) -> EpisodeBundle:
    """Validate and parse a single md-episode/1 JSON object."""
    if not isinstance(data, dict):
        raise ValueError(f"Episode record must be a JSON object ({source_path or '<memory>'})")

    schema = data.get("schema")
    if schema != EPISODE_SCHEMA:
        raise ValueError(
            f"Unsupported episode schema {schema!r} in {source_path or '<memory>'}; "
            f"expected {EPISODE_SCHEMA!r}"
        )

    for key in ("episode_id", "harness_version", "profile", "task_id", "status"):
        val = data.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Episode missing non-empty string field {key!r}")

    passed = data.get("passed")
    if not isinstance(passed, bool):
        raise ValueError("Episode field 'passed' must be a boolean")

    raw_cost = data.get("cost")
    if raw_cost is None:
        raw_cost = {}
    if not isinstance(raw_cost, dict):
        raise ValueError("Episode field 'cost' must be an object")

    numeric_cost: dict[str, float] = {}
    for ckey, cval in raw_cost.items():
        if not isinstance(ckey, str):
            raise ValueError("Episode cost keys must be strings")
        if _is_finite_number(cval):
            numeric_cost[ckey] = float(cval)

    raw_failures = data.get("failures")
    if raw_failures is None:
        raw_failures = []
    if not isinstance(raw_failures, list) or not all(isinstance(f, str) for f in raw_failures):
        raise ValueError("Episode field 'failures' must be a list of strings")

    deliverable_sha = data.get("deliverable_sha256")
    if deliverable_sha is not None and not isinstance(deliverable_sha, str):
        raise ValueError("Episode field 'deliverable_sha256' must be a string or null")

    trace_path = data.get("trace_path")
    if trace_path is None:
        trace_path = ""
    if not isinstance(trace_path, str):
        raise ValueError("Episode field 'trace_path' must be a string")

    raw_pack_id = data.get("pack_id")
    if raw_pack_id is not None and not isinstance(raw_pack_id, str):
        raise ValueError("Episode field 'pack_id' must be a string or null")
    pack_id = (
        raw_pack_id.strip() if isinstance(raw_pack_id, str) and raw_pack_id.strip() else None
    )

    if "screen_grade" in data and not isinstance(data["screen_grade"], dict):
        raise ValueError("Episode field 'screen_grade' must be an object")
    if "grade_receipt_sha256" in data and not isinstance(data["grade_receipt_sha256"], str):
        raise ValueError("Episode field 'grade_receipt_sha256' must be a string")

    return EpisodeBundle(
        schema=schema,
        episode_id=data["episode_id"].strip(),
        harness_version=data["harness_version"].strip(),
        profile=data["profile"].strip(),
        task_id=data["task_id"].strip(),
        status=data["status"].strip(),
        passed=passed,
        cost=numeric_cost,
        deliverable_sha256=deliverable_sha.strip() if isinstance(deliverable_sha, str) and deliverable_sha.strip() else None,
        failures=tuple(raw_failures),
        trace_path=trace_path,
        source_path=source_path,
        pack_id=pack_id,
        screen_grade=deepcopy(data.get("screen_grade")),
        grade_receipt_sha256=data.get("grade_receipt_sha256"),
    )


def load_episode(path: Path | str) -> EpisodeBundle:
    """Load a single frozen md-episode/1 JSON file."""
    file_path = Path(path).expanduser().resolve()
    data = json.loads(file_path.read_text(encoding="utf-8"))
    return parse_episode_dict(data, source_path=str(file_path))


def _load_file_records(file_path: Path, *, from_directory: bool = False) -> list[EpisodeBundle]:
    if file_path.suffix.lower() == ".jsonl":
        episodes: list[EpisodeBundle] = []
        with file_path.open(encoding="utf-8") as stream:
            for idx, line in enumerate(stream, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                # Only the first nonblank record can identify a discovered file as a trace.
                if (
                    from_directory
                    and not episodes
                    and isinstance(obj, dict)
                    and obj.get("schema") == SCREEN_TRACE_SCHEMA
                ):
                    return []
                episodes.append(parse_episode_dict(obj, source_path=f"{file_path}:{idx}"))
        return episodes

    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    payload = json.loads(text)
    if isinstance(payload, list):
        return [
            parse_episode_dict(item, source_path=f"{file_path}[{idx}]")
            for idx, item in enumerate(payload)
        ]
    if isinstance(payload, dict) and isinstance(payload.get("episodes"), list) and payload.get("schema") != EPISODE_SCHEMA:
        return [
            parse_episode_dict(item, source_path=f"{file_path}[{idx}]")
            for idx, item in enumerate(payload["episodes"])
        ]
    return [parse_episode_dict(payload, source_path=str(file_path))]


def load_episodes(paths: Sequence[Path | str]) -> list[EpisodeBundle]:
    """Load md-episode/1 records from JSON files, JSONL files, or directories."""
    episodes: list[EpisodeBundle] = []
    for raw_path in paths:
        target = Path(raw_path).expanduser().resolve()
        if not target.exists():
            raise FileNotFoundError(f"Episode path not found: {target}")
        if target.is_file():
            episodes.extend(_load_file_records(target))
            continue

        # Directory: discover JSON/JSONL files containing md-episode/1 bundles
        for child in sorted(target.rglob("*")):
            if not child.is_file():
                continue
            suffix = child.suffix.lower()
            if suffix == ".jsonl":
                episodes.extend(_load_file_records(child, from_directory=True))
            elif suffix == ".json":
                try:
                    raw = json.loads(child.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Malformed JSON file {child}: {exc}") from exc
                if isinstance(raw, dict) and raw.get("schema") == EPISODE_SCHEMA:
                    episodes.append(parse_episode_dict(raw, source_path=str(child)))
                elif isinstance(raw, list) and raw and all(
                    isinstance(item, dict) and item.get("schema") == EPISODE_SCHEMA
                    for item in raw
                ):
                    episodes.extend(
                        parse_episode_dict(item, source_path=f"{child}[{idx}]")
                        for idx, item in enumerate(raw)
                    )
    return episodes


def summarize_episodes(episodes: Sequence[EpisodeBundle]) -> dict[str, Any]:
    """Summarize pass rates, statuses, profiles, failure modes, and cost vectors."""
    total = len(episodes)
    passed = sum(1 for ep in episodes if ep.passed)
    failed = total - passed
    task_counts = Counter(ep.task_id for ep in episodes)
    duplicate_task_ids = sorted(tid for tid, count in task_counts.items() if count > 1)
    status_counts = Counter(ep.status for ep in episodes)
    profile_counts = Counter(ep.profile for ep in episodes)
    version_counts = Counter(ep.harness_version for ep in episodes)
    failure_counts = Counter(failure for ep in episodes for failure in ep.failures)

    cost_buckets: dict[str, list[float]] = {}
    for ep in episodes:
        for metric, val in ep.cost.items():
            cost_buckets.setdefault(metric, []).append(val)

    cost_summary: dict[str, dict[str, float | int]] = {}
    for metric, vals in sorted(cost_buckets.items()):
        total_val = sum(vals)
        cost_summary[metric] = {
            "count": len(vals),
            "sum": round(total_val, 6),
            "mean": round(total_val / len(vals), 6),
            "median": round(float(median(vals)), 6),
            "min": round(min(vals), 6),
            "max": round(max(vals), 6),
        }

    return {
        "schema": "md-episode-summary/1",
        "total_episodes": total,
        "unique_tasks": len(task_counts),
        "duplicate_task_ids": duplicate_task_ids,
        "passed": passed,
        "failed": failed,
        "pass_rate": round(passed / total, 6) if total else 0.0,
        "statuses": dict(sorted(status_counts.items())),
        "profiles": dict(sorted(profile_counts.items())),
        "harness_versions": dict(sorted(version_counts.items())),
        "top_failures": [
            {"failure": name, "count": count}
            for name, count in failure_counts.most_common(20)
        ],
        "cost": cost_summary,
    }
