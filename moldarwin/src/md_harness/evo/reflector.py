"""Meta-Harness trace reflector, SkillPlumber bullet coverage, SkillCoach, and micro-batch planner."""

from __future__ import annotations

import hashlib
import json
import math
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from md_harness.bridges.screen import rank_cutoff
from md_harness.evo.pareto import extract_physics_campaign_fitness, extract_task_fitness
from md_harness.evo.physics_rsi import (
    collect_physics_feedback_bundle,
    extract_structured_physics_findings,
)
from md_harness.evo.playbook import DomainPlaybook, load_playbook
from md_harness.host.profiles import find_repo_root
from md_harness.ledger.models import SCREEN_TRACE_SCHEMA, sha256_bytes, valid_screen_sources
from md_harness.rsi.episode import EpisodeBundle, parse_episode_dict
from md_harness.rsi.lineage import _EMBEDDED_PACK_RE, _TASK_PREFIX_TO_PACK, infer_episode_pack_id
from md_harness.rsi.screen_protocol import _checked_grade, lab_membership_sha256

COVERAGE_SCHEMA = "md-evo-bullet-coverage/1"
RUBRIC_SCHEMA = "md-evo-skillcoach-rubric/1"

COVERAGE_STATUSES = (
    "NOT_TRIGGERED",
    "TRIGGERED_IGNORED",
    "FOLLOWED_PASS",
    "FOLLOWED_FAIL",
)
COVERAGE_REMEDIATION = {
    "NOT_TRIGGERED": "ROUTING_OR_TRIGGER_FIX",
    "TRIGGERED_IGNORED": "PHRASING_OR_GUARD_PROMOTION",
    "FOLLOWED_PASS": "KEEP",
    "FOLLOWED_FAIL": "PATCH_OR_PRUNE",
}

_DEFAULT_KNOWN_COMMANDS = (
    "md-sar contrast",
    "md-sar benchmark",
    "md-sar validate",
    "md-pocket cavity",
    "md-pocket vectors",
    "md-complex interactions",
    "md-complex screen-hops",
    "md-complex diff",
    "md-complex pose-rmsd",
    "md-complex counterexamples",
    "md-chem profile",
    "md-chem scorecard",
    "md-chem mmp",
    "md-chem funnel",
    "md-fragment geometry",
    "md-fragment screen",
    "md-fragment check-incorporation",
)
_DEFAULT_ERROR_PREFIXES = ("md-sar", "md-pocket", "md-complex", "md-chem", "md-fragment")
DEFAULT_SEVERITY_WEIGHTS: dict[str, float] = {
    "ORACLE_OR_DELIVERABLE_STARVATION": 1.0,
    "KINETIC_TRAP_UNBINDING": 0.95,
    "DESOLVATION_FEP_INVERSION": 0.95,
    "HIGH_STRAIN_POSE_COLLAPSE": 0.90,
    "NEAR_MISS_BOUNDARY": 0.9,
    "NONCONVERGED_ALCHEMICAL_SAMPLING": 0.85,
    "OVER_TIGHT_LOW_RECALL": 0.8,
    "OVER_LOOSE_LOW_SPEC": 0.8,
    "CLI_TOOL_FRICTION": 0.7,
}
_DIAG_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "true",
        "false",
        "none",
        "null",
        "failed",
        "error",
        "status",
        "result",
        "step",
        "steps",
        "bash",
        "python",
        "python3",
        "line",
        "file",
        "most",
        "recent",
        "call",
        "last",
        "traceback",
        "json",
        "item",
        "command",
        "exit",
        "code",
    }
)
_DIAG_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_:-]{2,48}")


def _infer_pack_from_tid(task_id: str) -> str:
    raw = task_id.lower()
    tid = f"_{raw}_"
    for tok, pid in _TASK_PREFIX_TO_PACK:
        if tok in tid:
            return pid
    emb = _EMBEDDED_PACK_RE.search(raw)
    if emb is not None:
        return emb.group(1)
    return "unclassified"


def _check_learning_input(row: Mapping[str, Any]) -> None:
    """Do not let a generic results or campaign reader bypass the screen review gate."""
    if not isinstance(row, Mapping) or row.get("split", "dev") != "dev":
        raise ValueError("Reflection accepts development data only")
    if (
        str(row.get("schema", "")).startswith("md-screen-")
        or "screen_grade" in row or "grade_receipt_sha256" in row
        or str(row.get("episode_id", "")).startswith("screen_")
        or Path(str(row.get("trace_path", ""))).name == "graded_trace.jsonl"
        or "lab_recall" in row
    ):
        raise ValueError("Use a registered development review directory for graded screens")


def _screen_trace_summary(trace: Path, grade: dict[str, Any]) -> dict[str, Any]:
    """Stream the local development trace. Keep aggregates, not identities or source tags."""
    digest = hashlib.sha256()
    seen: set[str] = set()
    lab: dict[str, list[str]] = {}
    ranks: list[int] = []
    decisions: Counter[str] = Counter()
    lab_decisions: Counter[str] = Counter()
    exits: Counter[str] = Counter()
    engines: Counter[str] = Counter()
    ranked = 0
    with trace.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            if (
                not isinstance(row, dict) or row.get("schema") != SCREEN_TRACE_SCHEMA
                or row.get("split", "dev") != "dev"
                or row.get("top_percent") != grade["top_percent"]
                or row.get("min_lab_recall_percent") != grade["min_lab_recall_percent"]
                or not valid_screen_sources(row.get("sources")) or "rank" not in row
                or any(not isinstance(row.get(k), str) or not row[k].strip()
                       for k in ("entity_id", "decision", "reason", "tool_used", "stage"))
            ):
                raise ValueError("Invalid graded development trace row")
            pid, decision, rank = row["entity_id"], row["decision"], row["rank"]
            if pid in seen:
                raise ValueError("Repeated development trace parent")
            seen.add(pid)
            decisions[decision] += 1
            if decision in ("selected", "outside_top_k"):
                ranked += 1
                if type(rank) is not int or rank != ranked or (
                    (decision == "selected") != (rank <= grade["top_k"])
                ):
                    raise ValueError("Invalid graded development rank or cutoff")
            elif decision in ("failed", "rejected") and rank is None:
                reason = row["reason"]
                exits[reason if re.fullmatch(r"[\w.:-]{1,96}", reason) else "other"] += 1
            else:
                raise ValueError("Invalid graded development exit")

            scores = row.get("scores", {})
            if not isinstance(scores, dict) or any(
                not re.fullmatch(r"[A-Za-z0-9_.:-]+", name)
                or type(value) not in (int, float) or not math.isfinite(value)
                for name, value in scores.items()
            ):
                raise ValueError("Invalid graded development engine scores")
            # A generic fallback score and an attempted tool on a failed exit are not engine hits.
            engines.update(name for name in scores if name != "score")
            if "lab" in row["sources"]:
                if row.get("correct") is not (decision == "selected"):
                    raise ValueError("Invalid graded retrieval outcome")
                lab[pid] = row["sources"]
                lab_decisions[decision] += 1
                if rank is not None:
                    ranks.append(rank)
            elif "correct" in row:
                raise ValueError("Unexpected label on an untested parent")

    parents = grade["parent_count"]
    if (
        digest.hexdigest() != grade["graded_trace_sha256"]
        or len(seen) != parents or len(lab) != grade["lab_count"]
        or lab_membership_sha256(lab) != grade["lab_membership_sha256"]
        or dict(lab_decisions) != grade.get("lab_decisions")
        or grade.get("best_lab_rank") != (ranks[0] if ranks else None)
        or any(bisect_right(ranks, rank_cutoff(parents, int(p))) / len(lab) != recall
               for p, recall in grade["recall_by_top_percent"].items())
    ):
        raise ValueError("Development trace does not match its grade receipt")
    return {
        "lab_ranks": ranks,
        "best_lab_rank": ranks[0] if ranks else None,
        "lab_decisions": dict(lab_decisions),
        "decisions": dict(decisions),
        "exit_reasons": dict(exits),
        "engine_coverage": {name: count / parents for name, count in sorted(engines.items())},
    }


def _read_development_screen(directory: Path) -> tuple[EpisodeBundle, dict[str, Any]]:
    episode, receipt, trace = (directory / name for name in (
        "episode.json", "grade_receipt.json", "graded_trace.jsonl"
    ))
    if any(path.is_symlink() or not path.is_file() for path in (episode, receipt, trace)):
        raise ValueError("Expected a complete local screen review")
    raw = json.loads(episode.read_bytes())
    if (
        not isinstance(raw, dict) or raw.get("split", "dev") != "dev"
        or not isinstance(raw.get("screen_grade"), dict) or raw["screen_grade"].get("split") != "dev"
    ):
        raise ValueError("Reflection requires a registered development screen (split=dev)")
    ep = parse_episode_dict(raw)
    grade = _checked_grade(ep, split="dev")
    if (
        sha256_bytes(receipt.read_bytes()) != ep.grade_receipt_sha256
        or (directory / ep.trace_path).resolve() != trace
        or not isinstance(raw.get("cost", {}), dict)
        or any(type(value) not in (int, float) or value < 0 or not math.isfinite(value)
               for value in raw.get("cost", {}).values())
    ):
        raise ValueError("Development episode does not match its local review")
    summary = _screen_trace_summary(trace, grade)
    failures = []
    if not ep.passed:
        failures = ["LAB_RECALL_BELOW_THRESHOLD"]
        failures.extend(f"LAB_{k.upper()}" for k in sorted(summary["lab_decisions"]) if k != "selected")
    if sorted(ep.failures) != sorted(failures):
        raise ValueError("Development failure modes do not match the graded exits")
    return ep, {
        **summary,
        **{key: grade[key] for key in (
            "split", "protocol_sha256", "parent_count", "top_percent", "top_k",
            "min_lab_recall_percent", "lab_count", "lab_hits", "required_lab_hits",
            "lab_recall", "recall_by_top_percent",
        )},
        "grade_receipt_sha256": ep.grade_receipt_sha256,
        "passed": ep.passed,
        "failures": failures,
        "cost": ep.cost,
    }


_DMTA_REPORT_FILENAMES: tuple[str, ...] = (
    "dmta_campaign_report.json",
    "campaign_report.json",
    "campaign_deliverable.json",
    "prism_to_cat.json",
    "stage3_prism_to_cat.json",
)


def _discover_dmta_target_artifacts(base_path: Path) -> dict[str, Any] | None:
    """Locate DMTA campaign report, prism-to-cat handoff, or WorkspaceLedger under base_path."""
    if base_path.is_file() and base_path.suffix.lower() == ".json":
        try:
            payload = json.loads(base_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(payload, Mapping):
            return None
        _check_learning_input(payload)
        schema = str(payload.get("schema") or "")
        if (
            schema in {"md-dmta-campaign/1", "md-bridge-prism-to-cat/1", "md-dmta-feedback/1"}
            or "campaign_summary" in payload
            or "dmta_feedback" in payload
            or "stages" in payload
        ):
            is_handoff = schema == "md-bridge-prism-to-cat/1" or (
                "dmta_feedback" in payload and "survivors" not in payload
            )
            return {
                "campaign_path": None if is_handoff else base_path,
                "handoff_path": base_path if is_handoff else None,
                "ledger_dir": None,
                "payload": payload,
                "base_dir": base_path.parent,
            }
        return None

    if not base_path.is_dir():
        return None

    for fname in _DMTA_REPORT_FILENAMES:
        cand = base_path / fname
        if cand.is_file():
            try:
                payload = json.loads(cand.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(payload, Mapping):
                _check_learning_input(payload)
                is_handoff = fname in {"prism_to_cat.json", "stage3_prism_to_cat.json"} or (
                    str(payload.get("schema") or "") == "md-bridge-prism-to-cat/1"
                )
                ldir = base_path / ".md_harness" / "ledger"
                return {
                    "campaign_path": None if is_handoff else cand,
                    "handoff_path": cand if is_handoff else None,
                    "ledger_dir": ldir if (ldir / "measurements.jsonl").is_file() else None,
                    "payload": payload,
                    "base_dir": base_path,
                }

    direct_ledger = base_path if (base_path / "measurements.jsonl").is_file() else None
    nested_ledger = (
        base_path / ".md_harness" / "ledger"
        if (base_path / ".md_harness" / "ledger" / "measurements.jsonl").is_file()
        else None
    )
    active_ledger = direct_ledger or nested_ledger
    if active_ledger is not None:
        return {
            "campaign_path": None,
            "handoff_path": None,
            "ledger_dir": active_ledger,
            "payload": None,
            "base_dir": base_path,
        }
    return None


def _load_grade_steps_payload(grade_dir: Path) -> dict[str, Any] | None:
    if not grade_dir.is_dir():
        return None
    for jf in sorted(grade_dir.rglob("*.json")):
        if jf.name == "receipt.json":
            continue
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "steps" in data:
            _check_learning_input(data)
            return data
    return None


def _event_command(ev: Mapping[str, Any]) -> str:
    item = ev.get("item") or {}
    raw = item.get("command") if isinstance(item, Mapping) else None
    if not raw:
        raw = ev.get("command") or ev.get("cmd") or ev.get("shell_command")
    return str(raw or "")


def _scan_events_log(
    events_path: Path,
    *,
    known_cmds: Sequence[str] | None = None,
    error_prefixes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Scan raw agent events JSONL for commands, executed tools, CLI errors, and stderr/output tails."""
    executed_tools: set[str] = set()
    cli_errors: list[dict[str, Any]] = []
    commands: list[str] = []
    event_outputs: list[str] = []
    non_zero_outputs: list[str] = []
    if not events_path.is_file():
        return {
            "executed_tools": [],
            "cli_errors": [],
            "commands": [],
            "event_outputs": [],
            "non_zero_outputs": [],
        }

    known = tuple(known_cmds) if known_cmds else _DEFAULT_KNOWN_COMMANDS
    prefixes = tuple(error_prefixes) if error_prefixes else _DEFAULT_ERROR_PREFIXES
    for ln in events_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            ev = json.loads(ln)
        except Exception:
            continue
        if not isinstance(ev, Mapping):
            continue
        cmd = _event_command(ev)
        item = ev.get("item") if isinstance(ev.get("item"), Mapping) else {}
        raw_out = (
            item.get("aggregated_output")
            or item.get("stderr")
            or item.get("output")
            or ev.get("stderr")
            or ev.get("output")
            or ev.get("error")
            or ""
        )
        out_text = str(raw_out).strip()
        if out_text:
            event_outputs.append(out_text[-400:])
        rc = item.get("exit_code") if isinstance(item, Mapping) else ev.get("exit_code")
        if rc not in (None, 0) and out_text:
            non_zero_outputs.append(out_text[-400:])

        if not cmd:
            continue
        commands.append(cmd)
        for tok in known:
            if tok in cmd:
                executed_tools.add(tok)
        if rc not in (None, 0) and any(x in cmd for x in prefixes):
            out = out_text[-180:].replace("\n", " ")
            cli_errors.append({"exit_code": rc, "command": cmd[:100], "tail": out})

    return {
        "executed_tools": sorted(executed_tools),
        "cli_errors": cli_errors[:6],
        "commands": commands,
        "event_outputs": event_outputs[:20],
        "non_zero_outputs": non_zero_outputs[:12],
    }


def _coerce_playbook(playbook: DomainPlaybook | Mapping[str, Any]) -> DomainPlaybook:
    if isinstance(playbook, DomainPlaybook):
        return playbook
    if isinstance(playbook, Mapping):
        return DomainPlaybook.from_dict(dict(playbook))
    raise TypeError(f"playbook must be DomainPlaybook or mapping, got {type(playbook).__name__}")


def _probe_terms(probe: Mapping[str, Any], key: str) -> list[str]:
    raw = probe.get(key) or []
    if isinstance(raw, str):
        raw = [raw]
    return [str(x).strip().lower() for x in raw if str(x).strip()]


def _commands_from_payload(payload: Any) -> list[str]:
    if payload is None:
        return []
    if isinstance(payload, str):
        return [payload]
    commands: list[str] = []
    if isinstance(payload, Mapping):
        for key in ("commands", "events", "tool_calls", "trace"):
            commands.extend(_commands_from_payload(payload.get(key)))
        cmd = payload.get("command") or payload.get("cmd")
        if cmd:
            commands.append(str(cmd))
        return commands
    if isinstance(payload, Sequence):
        for item in payload:
            if isinstance(item, Mapping):
                commands.extend(_commands_from_payload(item))
            elif item is not None:
                commands.append(str(item))
    return commands


def _commands_from_path(path: Path) -> tuple[str, list[str]]:
    commands: list[str] = []
    if path.is_dir():
        candidates = sorted(path.rglob("primary.events.jsonl"))
        for cand in candidates:
            commands.extend(_scan_events_log(cand)["commands"])
        return path.name, commands
    if not path.is_file():
        return path.name, commands
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            ev = json.loads(ln)
        except Exception:
            commands.append(ln.strip())
            continue
        if isinstance(ev, Mapping):
            cmd = _event_command(ev)
            if cmd:
                commands.append(cmd)
    return path.stem, commands


def _normalize_task_traces(task_traces: Sequence[Any]) -> list[dict[str, Any]]:
    if isinstance(task_traces, Mapping):
        expanded: list[Any] = []
        for task_id, payload in task_traces.items():
            if isinstance(payload, Mapping):
                item = dict(payload)
                item.setdefault("task_id", task_id)
            else:
                item = {"task_id": task_id, "commands": payload}
            expanded.append(item)
        task_traces = expanded
    normalized: list[dict[str, Any]] = []
    for trace in task_traces:
        if isinstance(trace, (str, Path)):
            task_id, commands = _commands_from_path(Path(trace).expanduser())
            normalized.append({"task_id": task_id, "passed": None, "commands": commands})
            continue
        if not isinstance(trace, Mapping):
            continue
        passed = trace.get("passed")
        if passed is None and "status" in trace:
            passed = str(trace.get("status", "")).lower() == "passed"
        commands = _commands_from_payload(trace)
        normalized.append(
            {
                "task_id": str(trace.get("task_id") or trace.get("id") or len(normalized)),
                "passed": bool(passed) if passed is not None else None,
                "commands": commands,
            }
        )
    return normalized


def _count_pattern_calls(commands: Sequence[str], patterns: Sequence[str]) -> tuple[int, list[str]]:
    calls = 0
    matched: list[str] = []
    for cmd in commands:
        cmd_l = cmd.lower()
        hits = [pat for pat in patterns if pat and pat in cmd_l]
        if hits:
            calls += len(hits)
            matched.append(cmd)
    return calls, matched


def _trace_is_relevant(
    commands: Sequence[str],
    trigger_patterns: Sequence[str],
    *,
    pack_used: bool,
) -> bool:
    if not trigger_patterns:
        return pack_used
    haystack = "\n".join(commands).lower()
    return any(pat in haystack for pat in trigger_patterns)


def compute_bullet_coverage(
    playbook: DomainPlaybook | Mapping[str, Any],
    task_traces: Sequence[Any],
) -> dict[str, Any]:
    """Classify every probe-bearing bullet as triggered/ignored/followed-pass/followed-fail.

    Positive ``event_cmd`` probes require ``min_calls`` matching invocations.  Anti
    probes (``event_anti_cmd``) are followed when violating invocations stay at or
    below ``max_calls``.  A task is relevant when its commands hit the probe's
    ``trigger_patterns``; probes without triggers apply to every trace where the
    pack was actually used.
    """
    pb = _coerce_playbook(playbook)
    traces = _normalize_task_traces(task_traces)
    pack_used = any(t["commands"] for t in traces)
    status_counts: Counter[str] = Counter()
    remediation_counts: Counter[str] = Counter()
    bullets_out: list[dict[str, Any]] = []
    unprobed: list[str] = []

    for bullet in pb.bullets:
        probe = bullet.coverage_probe
        if not probe:
            unprobed.append(bullet.id)
            continue
        kind = str(probe.get("kind", "event_cmd")).strip().lower()
        patterns = _probe_terms(probe, "patterns")
        triggers = _probe_terms(probe, "trigger_patterns")
        min_calls = int(probe.get("min_calls", 1) or 0)
        max_calls = int(probe.get("max_calls", 0) or 0)

        relevant_tasks: list[str] = []
        followed_tasks: list[str] = []
        passed_tasks: list[str] = []
        failed_tasks: list[str] = []
        ignored_tasks: list[str] = []
        total_calls = 0

        for trace in traces:
            task_id = str(trace["task_id"])
            commands = trace["commands"]
            calls, _ = _count_pattern_calls(commands, patterns)
            total_calls += calls
            if not _trace_is_relevant(commands, triggers, pack_used=pack_used):
                continue
            relevant_tasks.append(task_id)
            adopted = calls <= max_calls if kind == "event_anti_cmd" else calls >= min_calls
            if adopted:
                followed_tasks.append(task_id)
                if trace["passed"] is True:
                    passed_tasks.append(task_id)
                elif trace["passed"] is False:
                    failed_tasks.append(task_id)
            else:
                ignored_tasks.append(task_id)

        if not relevant_tasks:
            status = "NOT_TRIGGERED"
        elif not followed_tasks:
            status = "TRIGGERED_IGNORED"
        elif failed_tasks and len(failed_tasks) >= len(passed_tasks):
            status = "FOLLOWED_FAIL"
        else:
            status = "FOLLOWED_PASS"
        remediation = COVERAGE_REMEDIATION[status]
        status_counts[status] += 1
        remediation_counts[remediation] += 1
        bullets_out.append(
            {
                "bullet_id": bullet.id,
                "section": bullet.section,
                "pool": bullet.pool,
                "kind": kind,
                "status": status,
                "remediation": remediation,
                "patterns": patterns,
                "trigger_patterns": triggers,
                "calls": total_calls,
                "triggered_tasks": relevant_tasks,
                "followed_tasks": followed_tasks,
                "passed_tasks": passed_tasks,
                "failed_tasks": failed_tasks,
                "ignored_tasks": ignored_tasks,
                "partial_ignored": bool(ignored_tasks and followed_tasks),
                "evidence": list(bullet.evidence),
            }
        )

    return {
        "ok": True,
        "schema": COVERAGE_SCHEMA,
        "pack_id": pb.pack_id,
        "variant_id": pb.variant_id,
        "task_count": len(traces),
        "pack_used": pack_used,
        "bullets": bullets_out,
        "unprobed_bullets": unprobed,
        "summary": {
            "probed_bullets": len(bullets_out),
            "status_counts": {s: status_counts.get(s, 0) for s in COVERAGE_STATUSES},
            "remediation_counts": {
                r: remediation_counts.get(r, 0) for r in COVERAGE_REMEDIATION.values()
            },
        },
    }


def _load_playbook_for_pack(
    pack_id: str,
    *,
    pack_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> DomainPlaybook | None:
    if pack_dir is not None:
        return load_playbook(Path(pack_dir).expanduser().resolve())
    try:
        root = find_repo_root(repo_root)
    except FileNotFoundError:
        return None
    try:
        return load_playbook(root / "packs" / pack_id)
    except (FileNotFoundError, ValueError):
        return None


def _probe_command_tokens(
    playbook: DomainPlaybook | None,
    rules: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    tokens: set[str] = set(_DEFAULT_KNOWN_COMMANDS)
    raw_rules = (rules or {}).get("known_commands") or ()
    if isinstance(raw_rules, str):
        raw_rules = [raw_rules]
    for item in raw_rules:
        text = str(item).strip().lower()
        if text.startswith("md-"):
            tokens.add(text)
    if playbook is not None:
        for bullet in playbook.bullets:
            probe = bullet.coverage_probe or {}
            for pat in _probe_terms(probe, "patterns"):
                if pat.startswith("md-"):
                    tokens.add(pat)
    return tuple(sorted(tokens))


def _probe_match_patterns(
    playbook: DomainPlaybook | None,
    rules: Mapping[str, Any],
) -> tuple[str, ...]:
    patterns: set[str] = set()
    raw_known = rules.get("known_commands") or ()
    if isinstance(raw_known, str):
        raw_known = [raw_known]
    for item in raw_known:
        if str(item).strip():
            patterns.add(str(item).strip().lower())
    if playbook is not None:
        for bullet in playbook.bullets:
            probe = bullet.coverage_probe or {}
            for pat in _probe_terms(probe, "patterns"):
                if pat.startswith("md-") or pat.startswith("--"):
                    patterns.add(pat)
    return tuple(sorted(patterns))


def _skillcoach_rubric(
    playbook: DomainPlaybook | None,
    task_traces: Sequence[dict[str, Any]],
    cli_errors: Sequence[Mapping[str, Any]],
    task_usage: Sequence[Mapping[str, Any]],
    *,
    known_patterns: Sequence[str],
    coverage: Mapping[str, Any] | None,
    rules: Mapping[str, Any],
    budget_wall_s: float | None,
    budget_oracle_calls: float | None,
) -> dict[str, Any]:
    commands = [cmd for trace in task_traces for cmd in trace.get("commands", [])]
    total_calls = len(commands)
    if total_calls == 0:
        tool_selection = 0.0
    elif not known_patterns:
        tool_selection = 1.0
    else:
        in_scope = sum(
            1 for cmd in commands if any(pat in cmd.lower() for pat in known_patterns)
        )
        tool_selection = in_scope / total_calls

    if total_calls == 0:
        cli_reliability = 1.0
    else:
        cli_reliability = max(0.0, 1.0 - (len(cli_errors) / total_calls))

    workflow_probed: list[str] = []
    if playbook is not None:
        workflow_probed = [
            b.id for b in playbook.bullets if b.section == "workflow" and b.coverage_probe
        ]
    if workflow_probed and coverage is not None:
        status_by_id = {b["bullet_id"]: b["status"] for b in coverage.get("bullets", [])}
        followed = sum(
            1 for bid in workflow_probed if status_by_id.get(bid) in ("FOLLOWED_PASS", "FOLLOWED_FAIL")
        )
        workflow_coverage = followed / len(workflow_probed)
    else:
        workflow_coverage = 1.0

    wall_budget = float(
        budget_wall_s if budget_wall_s is not None else rules.get("budget_wall_s") or 900.0
    )
    oracle_budget = budget_oracle_calls
    if oracle_budget is None and rules.get("budget_oracle_calls") is not None:
        oracle_budget = float(rules["budget_oracle_calls"])

    ratios: list[float] = []
    for usage in task_usage:
        wall = float(usage.get("wall_s") or 0.0)
        ratio = 1.0
        if wall > 0:
            ratio = min(ratio, wall_budget / wall)
        if oracle_budget is not None:
            oracle_calls = float(usage.get("admet_calls") or 0.0) + float(
                usage.get("boltz_calls") or 0.0
            )
            if oracle_calls > 0:
                ratio = min(ratio, oracle_budget / oracle_calls)
        ratios.append(max(0.0, min(1.0, ratio)))
    budget_utilization = sum(ratios) / len(ratios) if ratios else 1.0

    axes = {
        "tool_selection_score": round(tool_selection, 4),
        "cli_reliability_score": round(cli_reliability, 4),
        "workflow_coverage_score": round(workflow_coverage, 4),
        "budget_utilization_score": round(budget_utilization, 4),
    }
    return {
        "schema": RUBRIC_SCHEMA,
        **axes,
        "composite_score": round(sum(axes.values()) / len(axes), 4),
        "budget_wall_s": wall_budget,
        "budget_oracle_calls": oracle_budget,
        "tool_calls_observed": total_calls,
        "cli_errors_observed": len(cli_errors),
    }


def _normalize_detectors(raw_detectors: Any) -> list[dict[str, Any]]:
    detectors: list[dict[str, Any]] = []
    if isinstance(raw_detectors, Mapping):
        for det_id, spec in raw_detectors.items():
            if isinstance(spec, Mapping):
                item = dict(spec)
                item.setdefault("id", str(det_id))
                item.setdefault("type", str(item.get("finding_type") or det_id))
                detectors.append(item)
            elif isinstance(spec, str):
                detectors.append({"id": str(det_id), "type": str(det_id), "regex": spec})
    elif isinstance(raw_detectors, Sequence) and not isinstance(raw_detectors, (str, bytes)):
        for idx, spec in enumerate(raw_detectors):
            if not isinstance(spec, Mapping):
                continue
            item = dict(spec)
            det_id = str(item.get("id") or item.get("type") or item.get("finding_type") or f"CUSTOM_RULE_{idx}")
            item["id"] = det_id
            item["type"] = str(item.get("type") or item.get("finding_type") or det_id)
            detectors.append(item)
    return detectors


def _merge_reflector_rules(
    base_rules: Mapping[str, Any] | None,
    override_rules: Mapping[str, Any] | None,
) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base_rules or {})
    ov = dict(override_rules or {})

    sev: dict[str, float] = dict(DEFAULT_SEVERITY_WEIGHTS)
    for src in (merged.get("severity_weights"), ov.get("severity_weights")):
        if isinstance(src, Mapping):
            for k, v in src.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    sev[str(k)] = float(v)

    det_by_id: dict[str, dict[str, Any]] = {}
    det_order: list[str] = []
    for raw_d in (merged.get("detectors"), ov.get("detectors")):
        for det in _normalize_detectors(raw_d):
            did = det["id"]
            if did not in det_by_id:
                det_order.append(did)
            det_by_id[did] = det
            if isinstance(det.get("severity"), (int, float)) and not isinstance(det.get("severity"), bool):
                sev.setdefault(det["type"], float(det["severity"]))

    for k, v in ov.items():
        if k not in ("severity_weights", "detectors"):
            merged[k] = v
    merged["severity_weights"] = sev
    merged["detectors"] = [det_by_id[did] for did in det_order]
    return merged


def _eval_metric_predicate(val: float, op: str, thr: float) -> bool:
    norm_op = op.strip().lower()
    if norm_op in ("<", "lt"):
        return val < thr
    if norm_op in ("<=", "le", "lte"):
        return val <= thr
    if norm_op in (">", "gt"):
        return val > thr
    if norm_op in (">=", "ge", "gte"):
        return val >= thr
    if norm_op in ("==", "=", "eq"):
        return abs(val - thr) <= 1e-9
    if norm_op in ("!=", "ne", "neq"):
        return abs(val - thr) > 1e-9
    return False


def _evaluate_custom_detectors(
    detectors: Sequence[Mapping[str, Any]],
    *,
    task_id: str,
    passed: bool,
    row: Mapping[str, Any],
    grade: Mapping[str, Any] | None,
    task_fitness_row: Mapping[str, float],
    ev_scan: Mapping[str, Any],
    severity_weights: Mapping[str, float],
) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    if not detectors:
        return hits

    commands_text = "\n".join(str(c) for c in (ev_scan.get("commands") or ()))
    outputs_text = "\n".join(str(o) for o in (ev_scan.get("event_outputs") or ()))
    steps = (grade or {}).get("steps") or []
    failed_steps_text = "\n".join(
        f"{s.get('name', '')}: {s.get('result', '')} {s.get('error', '')} {s.get('message', '')}"
        for s in steps
        if isinstance(s, Mapping) and s.get("status") == "failed"
    )
    row_meta_text = f"status={row.get('status', '')} error={row.get('error', '')}"
    any_text = "\n".join(
        part for part in (commands_text, outputs_text, failed_steps_text, row_meta_text) if part
    )

    metrics_lookup: dict[str, float] = {
        str(k): float(v)
        for k, v in task_fitness_row.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    metrics_lookup.setdefault("wall_s", float(row.get("wall_s") or row.get("wall_time_s") or 0.0))
    metrics_lookup.setdefault("admet_calls", float(row.get("admet_calls") or 0.0))
    metrics_lookup.setdefault("boltz_calls", float(row.get("boltz_calls") or 0.0))
    metrics_lookup.setdefault("cli_errors", float(len(ev_scan.get("cli_errors") or ())))

    for det in detectors:
        if bool(det.get("only_failed", True)) and passed:
            continue

        has_regex = bool(det.get("regex") or det.get("pattern") or det.get("patterns"))
        has_metric = bool(det.get("metric") and det.get("threshold") is not None)
        if not has_regex and not has_metric:
            continue

        regex_ok = True
        matched_snippet = ""
        if has_regex:
            target = str(det.get("target") or "any").strip().lower()
            if target == "commands":
                haystack = commands_text
            elif target in ("output", "stderr", "outputs"):
                haystack = outputs_text
            elif target == "steps":
                haystack = failed_steps_text
            else:
                haystack = any_text

            raw_regex = det.get("regex") or det.get("pattern")
            if isinstance(raw_regex, str) and raw_regex.strip():
                flags = 0 if det.get("case_sensitive") else re.IGNORECASE
                m = re.search(raw_regex, haystack, flags)
                regex_ok = m is not None
                if m is not None:
                    matched_snippet = m.group(0)[:120]
            else:
                pats = det.get("patterns") or ()
                if isinstance(pats, str):
                    pats = [pats]
                hit_pat = next(
                    (str(p) for p in pats if str(p).strip() and str(p).lower() in haystack.lower()),
                    None,
                )
                regex_ok = hit_pat is not None
                if hit_pat is not None:
                    matched_snippet = hit_pat

        metric_ok = True
        metric_desc = ""
        if has_metric:
            m_name = str(det["metric"]).strip()
            if m_name not in metrics_lookup:
                metric_ok = False
            else:
                m_val = metrics_lookup[m_name]
                m_op = str(det.get("op") or "<").strip()
                m_thr = float(det["threshold"])
                metric_ok = _eval_metric_predicate(m_val, m_op, m_thr)
                metric_desc = f"{m_name}={m_val:.4f} ({m_op} {m_thr})"

        if regex_ok and metric_ok:
            dtype = str(det.get("type") or det.get("id") or "CUSTOM_RULE")
            sev = float(
                det["severity"]
                if isinstance(det.get("severity"), (int, float)) and not isinstance(det.get("severity"), bool)
                else severity_weights.get(dtype, 0.75)
            )
            detail_parts = [p for p in (matched_snippet, metric_desc) if p]
            finding: dict[str, Any] = {
                "task_id": task_id,
                "type": dtype,
                "detector_id": str(det.get("id") or dtype),
                "severity": round(sev, 4),
                "detail": "; ".join(detail_parts) if detail_parts else dtype,
            }
            if matched_snippet:
                finding["matched_text"] = matched_snippet
            if det.get("category"):
                finding["category"] = str(det["category"])
            hits.append(finding)

    return hits


def _extract_diagnostic_tokens_from_unexplained(
    unexplained_blobs: Mapping[str, Sequence[str]],
) -> list[dict[str, Any]]:
    task_freq: Counter[str] = Counter()
    total_freq: Counter[str] = Counter()
    priority_bonus: dict[str, int] = {}

    for _tid, blobs in unexplained_blobs.items():
        seen_in_task: set[str] = set()
        for blob in blobs:
            for match in _DIAG_TOKEN_RE.finditer(str(blob)):
                raw_tok = match.group(0)
                low = raw_tok.lower()
                if low in _DIAG_STOPWORDS or low.isdigit():
                    continue
                if low.startswith("smdd_"):
                    continue
                # Prioritize Exception/Error classes, ALL_CAPS diagnostic codes, and CLI flags
                is_exc = raw_tok.endswith(("Error", "Exception", "Warning", "Timeout", "Fault"))
                is_caps = raw_tok.isupper() and len(raw_tok) >= 4
                is_flag = raw_tok.startswith("--")
                canon = raw_tok if (is_exc or is_caps or is_flag) else low
                total_freq[canon] += 1
                seen_in_task.add(canon)
                priority_bonus[canon] = max(
                    priority_bonus.get(canon, 0),
                    2 if (is_exc or is_caps) else (1 if is_flag else 0),
                )
        for tok in seen_in_task:
            task_freq[tok] += 1

    ranked = sorted(
        task_freq.keys(),
        key=lambda tok: (
            -task_freq[tok],
            -priority_bonus.get(tok, 0),
            -total_freq[tok],
            tok,
        ),
    )
    return [
        {
            "token": tok,
            "task_count": int(task_freq[tok]),
            "occurrences": int(total_freq[tok]),
        }
        for tok in ranked[:10]
    ]


def _build_retriever_diagnosis(
    failed_tids: Sequence[str],
    explained_tids: set[str],
    unexplained_blobs: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    unexplained = [tid for tid in failed_tids if tid not in explained_tids]
    if not unexplained:
        return {
            "schema": "md-evo-retriever-diagnosis/1",
            "blind_spot_detected": False,
            "failed_task_count": len(failed_tids),
            "explained_failure_count": len(failed_tids),
            "unexplained_failures": [],
            "recurring_tokens": [],
            "proposed_reflector_rule_patch": None,
        }

    scoped_blobs = {tid: unexplained_blobs.get(tid, ()) for tid in unexplained}
    recurring_tokens = _extract_diagnostic_tokens_from_unexplained(scoped_blobs)
    chosen_tokens = [item["token"] for item in recurring_tokens[:3]]
    if chosen_tokens:
        escaped = "|".join(re.escape(tok) for tok in chosen_tokens)
        lead_slug = re.sub(r"[^A-Z0-9]+", "_", chosen_tokens[0].upper()).strip("_")[:32]
    else:
        escaped = "Traceback|Exception|FAILED"
        lead_slug = "UNEXPLAINED_TRACE_FAILURE"

    rule_id = f"AUTO_DETECT_{lead_slug or 'BLINDSPOT'}"
    proposed_patch: dict[str, Any] = {
        "detectors": [
            {
                "id": rule_id,
                "type": rule_id,
                "target": "any",
                "regex": f"({escaped})",
                "severity": 0.85,
                "only_failed": True,
                "synthesized_from_tasks": list(unexplained),
            }
        ],
        "severity_weights": {
            rule_id: 0.85,
        },
    }
    return {
        "schema": "md-evo-retriever-diagnosis/1",
        "blind_spot_detected": True,
        "failed_task_count": len(failed_tids),
        "explained_failure_count": len(failed_tids) - len(unexplained),
        "unexplained_failures": list(unexplained),
        "recurring_tokens": recurring_tokens,
        "proposed_reflector_rule_patch": proposed_patch,
    }


def reflect_on_runs(
    pack_id: str,
    run_dirs: Sequence[str | Path],
    *,
    arm: str = "md_vnext_lead_smdd",
    playbook: DomainPlaybook | Mapping[str, Any] | None = None,
    reflector_rules: Mapping[str, Any] | None = None,
    pack_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    budget_wall_s: float | None = None,
    budget_oracle_calls: float | None = None,
) -> dict[str, Any]:
    """Inspect run traces to extract continuous fitness, causal findings, process rubric, and EvolveMem diagnosis."""
    pb = _coerce_playbook(playbook) if playbook is not None else _load_playbook_for_pack(
        pack_id, pack_dir=pack_dir, repo_root=repo_root
    )
    rules = _merge_reflector_rules(pb.reflector_rules if pb is not None else None, reflector_rules)
    severity_weights: dict[str, float] = dict(rules["severity_weights"])
    custom_detectors: list[dict[str, Any]] = list(rules["detectors"])
    disabled_defaults = {
        str(x).strip().upper() for x in (rules.get("disabled_default_rules") or ())
    }
    near_miss_gap_cap = float(rules.get("near_miss_max_gap", 0.04))

    tool_tokens = _probe_command_tokens(pb, rules)
    known_patterns = _probe_match_patterns(pb, rules)
    error_prefixes = tuple(
        str(x) for x in (rules.get("error_prefixes") or _DEFAULT_ERROR_PREFIXES)
    )

    task_fitness: dict[str, dict[str, float]] = {}
    screen_reviews: dict[str, dict[str, Any]] = {}
    findings: list[dict[str, Any]] = []
    tool_counts: Counter[str] = Counter()
    all_cli_errors: list[dict[str, Any]] = []
    finding_types: Counter[str] = Counter()
    task_traces: list[dict[str, Any]] = []
    task_usage: list[dict[str, Any]] = []
    failed_tids: list[str] = []
    explained_failed_tids: set[str] = set()
    unexplained_blobs: dict[str, list[str]] = {}

    for rdir_raw in run_dirs:
        rdir = Path(rdir_raw).expanduser().resolve()
        if rdir.is_file() and rdir.name in ("episode.json", "grade_receipt.json", "graded_trace.jsonl"):
            rdir = rdir.parent
        res_file = (rdir / "results.jsonl") if rdir.is_dir() else None
        dmta_info = None
        if (rdir / "grade_receipt.json").exists() or (rdir / "graded_trace.jsonl").exists():
            review_dirs = [rdir]
        else:
            dmta_info = _discover_dmta_target_artifacts(rdir)
            review_dirs = (
                sorted(p.parent for p in rdir.rglob("grade_receipt.json"))
                if not dmta_info and res_file is not None and not res_file.is_file() else []
            )
        for directory in review_dirs:
            ep, review = _read_development_screen(directory)
            if infer_episode_pack_id(ep) not in ("unclassified", pack_id) or arm not in (
                "md_vnext_lead_smdd", ep.profile
            ):
                continue
            tid = ep.task_id
            if tid in task_fitness:
                raise ValueError("Duplicate development screen task ID")
            screen_reviews[tid] = review
            tf = {
                "primary": review["lab_recall"], "lab_recall": review["lab_recall"],
                "passed": float(ep.passed),
                **{k: ep.cost[k] for k in ("wall_s", "admet_calls", "boltz_calls") if k in ep.cost},
            }
            task_fitness[tid] = tf
            task_usage.append(tf)
            task_traces.append({"task_id": tid, "passed": ep.passed, "commands": []})
            if not ep.passed:
                failed_tids.append(tid)
            hits = _evaluate_custom_detectors(
                custom_detectors, task_id=tid, passed=ep.passed, row={"status": ep.status},
                grade=None, task_fitness_row=tf, ev_scan={}, severity_weights=severity_weights,
            )
            for failure in ep.failures:
                if failure not in disabled_defaults:
                    hits.append({
                        "task_id": tid, "type": failure, "severity": severity_weights.get(failure, 0.75),
                        "detail": f"retrieved={review['lab_hits']}/{review['lab_count']}, "
                                  f"required={review['required_lab_hits']}, exits={review['lab_decisions']}",
                    })
            for hit in hits:
                finding_types[hit["type"]] += 1
                findings.append(hit)
                if not ep.passed:
                    explained_failed_tids.add(tid)
        if review_dirs:
            continue
        if res_file is None or not res_file.is_file():
            if dmta_info is None:
                continue
            payload = dmta_info["payload"]
            base_dir: Path = dmta_info["base_dir"]
            bundle = collect_physics_feedback_bundle(
                ledger_dirs=[dmta_info["ledger_dir"]] if dmta_info["ledger_dir"] else (),
                campaign_paths=[dmta_info["campaign_path"]] if dmta_info["campaign_path"] else (),
                handoff_paths=[dmta_info["handoff_path"]] if dmta_info["handoff_path"] else (),
            )
            cid = ""
            if isinstance(payload, Mapping) and str(payload.get("campaign_id") or "").strip():
                cid = str(payload["campaign_id"]).strip()
            elif bundle["campaign_ids"]:
                cid = str(bundle["campaign_ids"][0])
            else:
                cid = rdir.stem if rdir.is_file() else rdir.name

            fit_src: Mapping[str, Any] = payload if isinstance(payload, Mapping) else bundle
            if cid in screen_reviews:
                raise ValueError("Duplicate development screen task ID")
            tf = extract_physics_campaign_fitness(fit_src)
            task_fitness[cid] = tf
            passed = bool(tf.get("passed", 0.0) >= 1.0)

            ev_files = sorted(base_dir.rglob("primary.events.jsonl")) if base_dir.is_dir() else []
            agg_cmds: list[str] = []
            agg_outputs: list[str] = []
            agg_nonzero: list[str] = []
            agg_errs: list[dict[str, Any]] = []
            for evf in ev_files[:4]:
                sc = _scan_events_log(
                    evf, known_cmds=tool_tokens, error_prefixes=error_prefixes
                )
                for tool in sc["executed_tools"]:
                    tool_counts[tool] += 1
                for err in sc["cli_errors"]:
                    agg_errs.append(err)
                    all_cli_errors.append({"task_id": cid, **err})
                agg_cmds.extend(sc["commands"])
                agg_outputs.extend(sc["event_outputs"])
                agg_nonzero.extend(sc["non_zero_outputs"])

            task_traces.append({"task_id": cid, "passed": passed, "commands": agg_cmds})
            task_usage.append(
                {
                    "task_id": cid,
                    "wall_s": float(tf.get("wall_s", 0.0)),
                    "admet_calls": 0,
                    "boltz_calls": 0,
                    "passed": passed,
                }
            )

            phys_findings = extract_structured_physics_findings(
                bundle, default_task_id=cid, severity_weights=severity_weights
            )
            for pf in phys_findings:
                ftype = str(pf["type"])
                if ftype in disabled_defaults:
                    continue
                finding_types[ftype] += 1
                findings.append(pf)
                if not passed:
                    explained_failed_tids.add(cid)

            if not passed:
                if cid not in failed_tids:
                    failed_tids.append(cid)
                if agg_errs:
                    explained_failed_tids.add(cid)
                if cid not in explained_failed_tids:
                    unexplained_blobs[cid] = list(agg_nonzero or agg_outputs or agg_cmds[-4:])

            custom_hits = _evaluate_custom_detectors(
                custom_detectors,
                task_id=cid,
                passed=passed,
                row=payload if isinstance(payload, Mapping) else {"status": "passed" if passed else "failed"},
                grade=None,
                task_fitness_row=tf,
                ev_scan={
                    "commands": agg_cmds,
                    "event_outputs": agg_outputs,
                    "non_zero_outputs": agg_nonzero,
                    "cli_errors": agg_errs,
                },
                severity_weights=severity_weights,
            )
            for hit in custom_hits:
                finding_types[hit["type"]] += 1
                findings.append(hit)
                if not passed:
                    explained_failed_tids.add(cid)
            continue

        rdir_has_dmta = dmta_info is not None
        for ln in res_file.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            _check_learning_input(row)
            row_arm = str(row.get("arm") or "")
            row_profile = str(row.get("profile") or "")
            is_lead_e2e_row = (
                row_arm.lower() == "lead-e2e" or row_profile.lower() == "lead-e2e"
            )
            arm_matches = (
                row_arm == arm
                or (not row_arm and row_profile == arm)
                or (arm == "md_vnext_lead_smdd" and is_lead_e2e_row)
            )
            if not arm_matches:
                continue

            tid = str(row.get("task_id", ""))
            effective_arm_dir = row_arm or arm
            task_work_dir = rdir / "work" / effective_arm_dir / tid
            task_dmta_info = (
                _discover_dmta_target_artifacts(task_work_dir)
                or _discover_dmta_target_artifacts(rdir / tid)
            )
            has_dmta_context = (
                task_dmta_info is not None
                or rdir_has_dmta
                or any(
                    k in row
                    for k in (
                        "survivor_rate",
                        "validated_survivor_count",
                        "dmta_campaign_report",
                        "sauron_passed",
                    )
                )
            )

            explicit_row_pack = str(row.get("pack_id") or "").strip()
            if explicit_row_pack:
                if explicit_row_pack != pack_id:
                    continue
            else:
                inferred_tid_pack = _infer_pack_from_tid(tid)
                if inferred_tid_pack != pack_id:
                    if not (
                        inferred_tid_pack == "unclassified"
                        and is_lead_e2e_row
                        and has_dmta_context
                    ):
                        continue

            grade = _load_grade_steps_payload(rdir / "grades" / effective_arm_dir / tid)
            if tid in screen_reviews:
                raise ValueError("Duplicate development screen task ID")
            wall_s = float(row.get("wall_s") or row.get("wall_time_s") or 0.0)
            admet = int(row.get("admet_calls") or 0)
            boltz = int(row.get("boltz_calls") or 0)
            passed = bool(row.get("passed"))

            if grade is None and (task_dmta_info is not None or (is_lead_e2e_row and has_dmta_context)):
                if task_dmta_info is not None and isinstance(task_dmta_info.get("payload"), Mapping):
                    tf = extract_physics_campaign_fitness(
                        task_dmta_info["payload"], wall_s=wall_s
                    )
                elif task_dmta_info is not None and task_dmta_info.get("ledger_dir") is not None:
                    t_bundle = collect_physics_feedback_bundle(
                        ledger_dirs=[task_dmta_info["ledger_dir"]]
                    )
                    tf = extract_physics_campaign_fitness(t_bundle, wall_s=wall_s)
                else:
                    tf = extract_physics_campaign_fitness(row, wall_s=wall_s)
                if "passed" in row:
                    tf["passed"] = 1.0 if passed else 0.0
            else:
                tf = extract_task_fitness(
                    pack_id,
                    grade,
                    wall_s=wall_s,
                    admet_calls=admet,
                    boltz_calls=boltz,
                    passed_override=passed,
                )
            task_fitness[tid] = tf

            ev_scan = _scan_events_log(
                task_work_dir / "logs" / "primary.events.jsonl",
                known_cmds=tool_tokens,
                error_prefixes=error_prefixes,
            )
            for tool in ev_scan["executed_tools"]:
                tool_counts[tool] += 1
            for err in ev_scan["cli_errors"]:
                all_cli_errors.append({"task_id": tid, **err})
            if ev_scan["cli_errors"] and not passed:
                explained_failed_tids.add(tid)

            task_traces.append(
                {"task_id": tid, "passed": passed, "commands": ev_scan["commands"]}
            )
            task_usage.append(
                {
                    "task_id": tid,
                    "wall_s": wall_s,
                    "admet_calls": admet,
                    "boltz_calls": boltz,
                    "passed": passed,
                }
            )

            if task_dmta_info is not None:
                t_bundle = collect_physics_feedback_bundle(
                    ledger_dirs=[task_dmta_info["ledger_dir"]] if task_dmta_info["ledger_dir"] else (),
                    campaign_paths=[task_dmta_info["campaign_path"]] if task_dmta_info["campaign_path"] else (),
                    handoff_paths=[task_dmta_info["handoff_path"]] if task_dmta_info["handoff_path"] else (),
                )
                for pf in extract_structured_physics_findings(
                    t_bundle, default_task_id=tid, severity_weights=severity_weights
                ):
                    ftype = str(pf["type"])
                    if ftype in disabled_defaults:
                        continue
                    finding_types[ftype] += 1
                    findings.append(pf)
                    if not passed:
                        explained_failed_tids.add(tid)

            # Causal failure reflection on failing steps (built-in + custom playbook.reflector_rules)
            if not passed:
                if tid not in failed_tids:
                    failed_tids.append(tid)
                blobs: list[str] = list(ev_scan["non_zero_outputs"] or ev_scan["event_outputs"])
                if row.get("error"):
                    blobs.append(str(row["error"]))
                status = str(row.get("status", "failed"))
                if status not in ("failed", "passed"):
                    blobs.append(status)

                if (
                    "ORACLE_OR_DELIVERABLE_STARVATION" not in disabled_defaults
                    and (
                        status == "missing_deliverable"
                        or (
                            not has_dmta_context
                            and pack_id
                            in ("pack-scaffold-hopping", "pack-lead-optimization", "pack-fbdd")
                            and boltz == 0
                        )
                    )
                ):
                    finding_types["ORACLE_OR_DELIVERABLE_STARVATION"] += 1
                    explained_failed_tids.add(tid)
                    findings.append(
                        {
                            "task_id": tid,
                            "type": "ORACLE_OR_DELIVERABLE_STARVATION",
                            "severity": severity_weights["ORACLE_OR_DELIVERABLE_STARVATION"],
                            "detail": f"status={status}, admet={admet}, boltz={boltz}",
                        }
                    )

                steps = (grade or {}).get("steps") or []
                for step in steps:
                    if step.get("status") != "failed":
                        continue
                    sname = str(step.get("name", ""))
                    if sname:
                        blobs.append(sname)
                    for msg_key in ("error", "message", "detail"):
                        if step.get(msg_key):
                            blobs.append(str(step[msg_key]))
                    val = step.get("result")
                    cond = step.get("condition") or {}
                    if (
                        "NEAR_MISS_BOUNDARY" not in disabled_defaults
                        and isinstance(val, (int, float))
                        and not isinstance(val, bool)
                    ):
                        for op in ("gt", "gte"):
                            if op in cond and isinstance(cond[op], (int, float)):
                                thr = float(cond[op])
                                gap = thr - float(val)
                                if (op == "gt" and abs(gap) <= 1e-6) or (
                                    0.0 <= gap <= near_miss_gap_cap
                                ):
                                    finding_types["NEAR_MISS_BOUNDARY"] += 1
                                    explained_failed_tids.add(tid)
                                    findings.append(
                                        {
                                            "task_id": tid,
                                            "type": "NEAR_MISS_BOUNDARY",
                                            "severity": severity_weights["NEAR_MISS_BOUNDARY"],
                                            "step": sname,
                                            "value": round(float(val), 4),
                                            "condition": cond,
                                            "gap": round(gap, 4),
                                        }
                                    )

                if pack_id == "pack-ligand-sar":
                    rec, spec = tf.get("recall", 0.0), tf.get("specificity", 0.0)
                    if (
                        "OVER_TIGHT_LOW_RECALL" not in disabled_defaults
                        and spec >= 0.88
                        and rec < 0.78
                    ):
                        finding_types["OVER_TIGHT_LOW_RECALL"] += 1
                        explained_failed_tids.add(tid)
                        findings.append(
                            {
                                "task_id": tid,
                                "type": "OVER_TIGHT_LOW_RECALL",
                                "severity": severity_weights["OVER_TIGHT_LOW_RECALL"],
                                "detail": f"recall={rec:.3f}, specificity={spec:.3f}",
                            }
                        )
                    elif (
                        "OVER_LOOSE_LOW_SPEC" not in disabled_defaults
                        and rec >= 0.82
                        and spec < 0.78
                    ):
                        finding_types["OVER_LOOSE_LOW_SPEC"] += 1
                        explained_failed_tids.add(tid)
                        findings.append(
                            {
                                "task_id": tid,
                                "type": "OVER_LOOSE_LOW_SPEC",
                                "severity": severity_weights["OVER_LOOSE_LOW_SPEC"],
                                "detail": f"recall={rec:.3f}, specificity={spec:.3f}",
                            }
                        )

                if not blobs and ev_scan["commands"]:
                    blobs.extend(ev_scan["commands"][-4:])
                unexplained_blobs[tid] = blobs

            # Evaluate custom playbook.reflector_rules detectors
            custom_hits = _evaluate_custom_detectors(
                custom_detectors,
                task_id=tid,
                passed=passed,
                row=row,
                grade=grade,
                task_fitness_row=tf,
                ev_scan=ev_scan,
                severity_weights=severity_weights,
            )
            for hit in custom_hits:
                finding_types[hit["type"]] += 1
                findings.append(hit)
                if not passed:
                    explained_failed_tids.add(tid)

    if all_cli_errors:
        finding_types["CLI_TOOL_FRICTION"] = len(all_cli_errors)

    weighted_finding_summary = {
        ftype: round(cnt * float(severity_weights.get(ftype, 0.75)), 4)
        for ftype, cnt in finding_types.items()
    }
    retriever_diagnosis = _build_retriever_diagnosis(
        failed_tids,
        explained_failed_tids,
        unexplained_blobs,
    )

    coverage = compute_bullet_coverage(pb, task_traces) if pb is not None else None
    rubric = _skillcoach_rubric(
        pb,
        task_traces,
        all_cli_errors,
        task_usage,
        known_patterns=known_patterns,
        coverage=coverage,
        rules=rules,
        budget_wall_s=budget_wall_s,
        budget_oracle_calls=budget_oracle_calls,
    )

    # Recommend highest-leverage evolution track
    if finding_types.get("NEAR_MISS_BOUNDARY", 0) >= 2 or finding_types.get(
        "CLI_TOOL_FRICTION", 0
    ) >= 2:
        rec_track = "code_instrument_plus_delta"
    elif (
        finding_types.get("OVER_TIGHT_LOW_RECALL", 0) > 0
        and finding_types.get("OVER_LOOSE_LOW_SPEC", 0) > 0
    ):
        rec_track = "pareto_crossover"
    elif retriever_diagnosis["blind_spot_detected"]:
        rec_track = "retriever_rule_plus_playbook_delta"
    else:
        rec_track = "playbook_delta"

    return {
        "ok": bool(task_fitness),
        "schema": "md-evo-reflection/1",
        "pack_id": pack_id,
        "arm": arm,
        "playbook_variant": pb.variant_id if pb is not None else None,
        "task_count": len(task_fitness),
        "passed_count": sum(1 for tf in task_fitness.values() if tf.get("passed", 0.0) >= 1.0),
        "recommended_track": rec_track,
        "finding_summary": dict(finding_types),
        "weighted_finding_summary": weighted_finding_summary,
        "severity_weights": severity_weights,
        "retriever_diagnosis": retriever_diagnosis,
        "tool_adoption": dict(tool_counts),
        "cli_errors": all_cli_errors[:10],
        "findings": findings[:25],
        "task_fitness": task_fitness,
        "screen_reviews": screen_reviews,
        "bullet_coverage": coverage,
        "process_rubric": rubric,
        "tool_selection_score": rubric["tool_selection_score"],
        "cli_reliability_score": rubric["cli_reliability_score"],
        "workflow_coverage_score": rubric["workflow_coverage_score"],
        "budget_utilization_score": rubric["budget_utilization_score"],
    }


def select_micro_batch(
    archive: dict[str, Any],
    *,
    n_fail: int = 2,
    n_sentinel: int = 1,
) -> dict[str, Any]:
    """Select the highest-gradient cheap micro-batch: top borderline failing tasks + passing sentinel(s)."""
    pareto = archive.get("pareto_summary") or {}
    best_by_task: dict[str, dict[str, Any]] = pareto.get("best_by_task") or {}
    if not best_by_task:
        return {"ok": False, "error": "EMPTY_ARCHIVE", "tasks": []}

    failing: list[tuple[float, str]] = []
    passing: list[tuple[float, str]] = []
    for tid, info in best_by_task.items():
        if info.get("best_passed"):
            passing.append((float(info.get("best_primary", 1.0)), tid))
        else:
            failing.append((float(info.get("best_primary", 0.0)), tid))

    # Highest-gradient fails = closest to pass threshold (highest best_primary among failing tasks)
    failing.sort(key=lambda x: (-x[0], x[1]))
    # Sentinels = most stable passing tasks
    passing.sort(key=lambda x: (-x[0], x[1]))

    chosen_fail = [tid for _, tid in failing[: max(0, n_fail)]]
    chosen_sent = [tid for _, tid in passing[: max(0, n_sentinel)]]
    tasks = chosen_fail + chosen_sent

    return {
        "ok": True,
        "schema": "md-evo-micro-plan/1",
        "pack_id": archive.get("pack_id"),
        "name": f"micro_{archive.get('pack_id', 'pack')}_{len(tasks)}",
        "description": (
            f"Two-stage Darwinian micro-batch for {archive.get('pack_id')}: "
            f"{len(chosen_fail)} highest-gradient borderline fails + {len(chosen_sent)} regression sentinel(s)."
        ),
        "borderline_fail_tasks": chosen_fail,
        "sentinel_tasks": chosen_sent,
        "tasks": tasks,
    }
