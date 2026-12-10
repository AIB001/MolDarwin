"""Online EASE Executor Behavioral Profiler & Adaptive Steering Calibrator.

Scans agent execution traces and frozen episodes for recurring behavioral failure signatures
(`cli_flag_guessing_rate`, `source_inspection_attempts`, `late_deliverable_starvation_rate`,
`unverified_stop_block_rate`), adaptively tunes `ease.max_turns` and `steering`, and
synthesizes compact (`<= 110` chars) `directives` that preserve `< 65` line (`< 50` line for
`pack-lead-optimization`) `AGENTS.md` / `CLAUDE.md` compilation budgets.

Pure Python 3.10+ stdlib only.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

EASE_CALIBRATION_SCHEMA = "md-ease-calibration/1"
MAX_DIRECTIVE_CHARS = 110

_FLAG_GUESS_TOKENS: tuple[str, ...] = (
    "unrecognized arguments",
    "unknown option",
    "no such option",
    "invalid choice",
    "unknown flag",
    "unrecognized subcommand",
    "no such command",
    "the following arguments are required",
)
_SOURCE_INSPECT_TOKENS: tuple[str, ...] = (
    "harness_source_inspection_blocked",
    "/opt/md_harness",
    "src/md_harness",
    "site-packages/md_harness",
    "adapters/smdd",
)
_STARVATION_TOKENS: tuple[str, ...] = (
    "missing_deliverable",
    "deliverable_starvation",
    "oracle_or_deliverable_starvation",
    "timed_out",
    "max_turns_exceeded",
)
_STOP_BLOCK_TOKENS: tuple[str, ...] = (
    "unverified_stop",
    "stop_blocked",
    "gsr_veto_failed",
    "scorecard_hard_fail",
    "unbacked_claim",
    "evidence_receipt_missing",
)


def _trim_directive(text: str, limit: int = MAX_DIRECTIVE_CHARS) -> str:
    single = " ".join(str(text or "").splitlines()).strip()
    if len(single) <= limit:
        return single
    return single[: limit - 3].rstrip() + "..."


def _event_command(ev: Mapping[str, Any]) -> str:
    item = ev.get("item")
    if isinstance(item, Mapping) and item.get("command"):
        return str(item["command"])
    for key in ("command", "cmd", "shell_command"):
        if ev.get(key):
            return str(ev[key])
    t_in = ev.get("tool_input")
    if isinstance(t_in, Mapping) and t_in.get("command"):
        return str(t_in["command"])
    return ""


def _event_output(ev: Mapping[str, Any]) -> str:
    item = ev.get("item")
    if isinstance(item, Mapping):
        for key in ("aggregated_output", "stderr", "output", "error"):
            if item.get(key):
                return str(item[key])
    for key in ("stderr", "output", "error", "message", "reason"):
        if ev.get(key):
            return str(ev[key])
    return ""


def _event_exit_code(ev: Mapping[str, Any]) -> int | None:
    item = ev.get("item")
    raw = item.get("exit_code") if isinstance(item, Mapping) else None
    if raw is None:
        raw = ev.get("exit_code")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return int(raw)
    return None


def _tool_head(cmd: str) -> str:
    parts = cmd.strip().split()
    if not parts:
        return ""
    if parts[0].startswith("md-") and len(parts) >= 2 and not parts[1].startswith("-"):
        return f"{parts[0]} {parts[1]}"
    return parts[0]


def _scan_single_event_list(
    events: Sequence[Mapping[str, Any]],
    *,
    base_max_turns: int,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    seen_help_tools: set[str] = set()
    cli_commands = 0
    flag_guess_errors = 0
    source_attempts = 0
    stop_blocked = False
    turns = 0
    deliverable_written = False

    meta_map = meta or {}
    if isinstance(meta_map.get("turns"), (int, float)) and not isinstance(meta_map.get("turns"), bool):
        turns = int(meta_map["turns"])
    elif isinstance(meta_map.get("cost"), Mapping) and isinstance(
        meta_map["cost"].get("turns"), (int, float)
    ):
        turns = int(meta_map["cost"]["turns"])

    if bool(meta_map.get("stop_blocked")) or bool(meta_map.get("unverified_stop_blocked")):
        stop_blocked = True
    if isinstance(meta_map.get("stop_blocks"), (int, float)) and int(meta_map["stop_blocks"]) > 0:
        stop_blocked = True
    if isinstance(meta_map.get("source_inspection_attempts"), (int, float)):
        source_attempts += int(meta_map["source_inspection_attempts"])

    for ev in events:
        if not isinstance(ev, Mapping):
            continue
        ev_type = str(ev.get("type") or ev.get("event") or ev.get("hook") or "").lower()
        if "turn" in ev_type and ("start" in ev_type or "complet" in ev_type):
            turns += 1

        cmd = _event_command(ev)
        out = _event_output(ev)
        rc = _event_exit_code(ev)
        defects_blob = json.dumps(ev.get("defects") or [], sort_keys=True).lower()
        combined_low = f"{cmd}\n{out}\n{defects_blob}".lower()

        if any(tok in combined_low for tok in _SOURCE_INSPECT_TOKENS):
            source_attempts += 1

        is_stop_event = (
            "stop" in ev_type
            or "md-guard stop" in cmd.lower()
            or str(ev.get("hook_event_name") or "").lower() == "stop"
        )
        if is_stop_event and (
            ev.get("allowed") is False
            or str(ev.get("decision") or "").lower() in {"block", "deny", "reject"}
            or (rc is not None and rc != 0)
            or any(tok in combined_low for tok in _STOP_BLOCK_TOKENS)
        ):
            stop_blocked = True
        elif any(tok in combined_low for tok in _STOP_BLOCK_TOKENS):
            stop_blocked = True

        if not cmd.strip():
            continue

        cli_commands += 1
        head = _tool_head(cmd)
        if "--help" in cmd or " -h" in cmd:
            if head:
                seen_help_tools.add(head)
            continue

        if any(
            w_tok in cmd
            for w_tok in ("solution.", "campaign_deliverable.json", "> ", "write_text")
        ):
            deliverable_written = True

        out_low = out.lower()
        is_flag_err = any(tok in out_low for tok in _FLAG_GUESS_TOKENS) or (
            rc == 2 and head.startswith("md-") and head not in seen_help_tools
        )
        if is_flag_err:
            flag_guess_errors += 1

    if turns == 0:
        turns = cli_commands

    status = str(meta_map.get("status") or "").strip().lower()
    passed = meta_map.get("passed")
    failures = [str(f).lower() for f in (meta_map.get("failures") or ())]
    failure_blob = " ".join([status, *failures])

    starved = any(tok in failure_blob for tok in _STARVATION_TOKENS) or (
        passed is False
        and not deliverable_written
        and base_max_turns > 0
        and turns >= int(0.85 * base_max_turns)
    )
    if any(tok in failure_blob for tok in _STOP_BLOCK_TOKENS):
        stop_blocked = True

    if isinstance(meta_map.get("cli_commands"), (int, float)) and cli_commands == 0:
        cli_commands = int(meta_map["cli_commands"])
    if isinstance(meta_map.get("flag_guess_errors"), (int, float)):
        flag_guess_errors += int(meta_map["flag_guess_errors"])

    return {
        "cli_commands": cli_commands,
        "flag_guess_errors": flag_guess_errors,
        "source_attempts": source_attempts,
        "starved": bool(starved),
        "stop_blocked": bool(stop_blocked),
        "turns": turns,
    }


def _parse_jsonl_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if not path.is_file():
        return events
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = ln.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, Mapping):
            events.append(dict(parsed))
    return events


def _collect_episode_scans(
    run_dirs_or_traces: Sequence[str | Path | Mapping[str, Any]],
    *,
    base_max_turns: int,
) -> list[dict[str, Any]]:
    scans: list[dict[str, Any]] = []

    for item in run_dirs_or_traces:
        if isinstance(item, Mapping):
            raw_events = item.get("events") or item.get("trace") or []
            if not raw_events and isinstance(item.get("commands"), Sequence) and not isinstance(
                item.get("commands"), (str, bytes)
            ):
                raw_events = [
                    c if isinstance(c, Mapping) else {"command": str(c)}
                    for c in item["commands"]
                ]
            ev_list = [dict(e) for e in raw_events if isinstance(e, Mapping)]
            scans.append(_scan_single_event_list(ev_list, base_max_turns=base_max_turns, meta=item))
            continue

        path = Path(item).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Trace path does not exist: {path}")

        if path.is_file():
            if path.suffix.lower() == ".jsonl":
                rows = _parse_jsonl_events(path)
                if rows and all(r.get("schema") == "md-episode/1" for r in rows):
                    for ep in rows:
                        tp = Path(str(ep.get("trace_path") or ""))
                        evs = _parse_jsonl_events(tp) if tp.is_file() else []
                        scans.append(
                            _scan_single_event_list(evs, base_max_turns=base_max_turns, meta=ep)
                        )
                elif path.name == "results.jsonl":
                    for row in rows:
                        scans.append(
                            _scan_single_event_list([], base_max_turns=base_max_turns, meta=row)
                        )
                else:
                    scans.append(_scan_single_event_list(rows, base_max_turns=base_max_turns))
            elif path.suffix.lower() == ".json":
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, list):
                    if payload and all(
                        isinstance(x, Mapping) and (x.get("schema") == "md-episode/1" or "passed" in x)
                        for x in payload
                    ):
                        for ep in payload:
                            raw_evs = ep.get("events") if isinstance(ep.get("events"), list) else []
                            tp_str = str(ep.get("trace_path") or "")
                            if not raw_evs and tp_str and Path(tp_str).is_file():
                                raw_evs = _parse_jsonl_events(Path(tp_str))
                            scans.append(
                                _scan_single_event_list(
                                    [e for e in raw_evs if isinstance(e, Mapping)],
                                    base_max_turns=base_max_turns,
                                    meta=ep,
                                )
                            )
                    else:
                        scans.append(
                            _scan_single_event_list(
                                [e for e in payload if isinstance(e, Mapping)],
                                base_max_turns=base_max_turns,
                            )
                        )
                elif isinstance(payload, Mapping):
                    if isinstance(payload.get("episodes"), list):
                        for ep in payload["episodes"]:
                            if isinstance(ep, Mapping):
                                raw_evs = ep.get("events") if isinstance(ep.get("events"), list) else []
                                scans.append(
                                    _scan_single_event_list(
                                        [e for e in raw_evs if isinstance(e, Mapping)],
                                        base_max_turns=base_max_turns,
                                        meta=ep,
                                    )
                                )
                    else:
                        raw_evs = payload.get("events") if isinstance(payload.get("events"), list) else []
                        tp_str = str(payload.get("trace_path") or "")
                        if not raw_evs and tp_str and Path(tp_str).is_file():
                            raw_evs = _parse_jsonl_events(Path(tp_str))
                        scans.append(
                            _scan_single_event_list(
                                [e for e in raw_evs if isinstance(e, Mapping)],
                                base_max_turns=base_max_turns,
                                meta=payload,
                            )
                        )
            continue

        # Directory scan: pair results.jsonl rows with primary.events.jsonl if present, else scan trace files
        res_file = path / "results.jsonl"
        if res_file.is_file():
            rows = _parse_jsonl_events(res_file)
            for row in rows:
                arm = str(row.get("arm") or "")
                tid = str(row.get("task_id") or "")
                ev_path = path / "work" / arm / tid / "logs" / "primary.events.jsonl"
                evs = _parse_jsonl_events(ev_path) if ev_path.is_file() else []
                scans.append(_scan_single_event_list(evs, base_max_turns=base_max_turns, meta=row))
        else:
            ev_files = sorted(path.rglob("*.events.jsonl")) or sorted(path.rglob("*.jsonl"))
            for evf in ev_files:
                if evf.name in {
                    "candidates.jsonl",
                    "measurements.jsonl",
                    "artifacts.jsonl",
                    "receipts.jsonl",
                    "hypotheses.jsonl",
                    "retirements.jsonl",
                    "lineage.jsonl",
                    "casebook.jsonl",
                }:
                    continue
                scans.append(
                    _scan_single_event_list(
                        _parse_jsonl_events(evf), base_max_turns=base_max_turns
                    )
                )

    return scans


def calibrate_executor_profile_from_traces(
    executor_profile: Mapping[str, Any],
    run_dirs_or_traces: Sequence[str | Path | Mapping[str, Any]],
    *,
    max_directives: int = 3,
) -> dict[str, Any]:
    """Profile executor behavioral failures and adaptively tune `ease.max_turns` & `directives`."""
    if not isinstance(executor_profile, Mapping):
        raise TypeError("executor_profile must be a mapping")
    if max_directives < 0:
        raise ValueError(f"max_directives must be >= 0, got {max_directives}")

    calibrated: dict[str, Any] = json.loads(json.dumps(dict(executor_profile)))
    ease_cfg = dict(calibrated.get("ease") or {})
    steering_cfg = dict(calibrated.get("steering") or {})
    base_max_turns = int(ease_cfg.get("max_turns", 80) or 80)

    scans = _collect_episode_scans(run_dirs_or_traces, base_max_turns=base_max_turns)
    ep_count = len(scans)

    total_cli_cmds = sum(int(s["cli_commands"]) for s in scans)
    total_flag_guesses = sum(int(s["flag_guess_errors"]) for s in scans)
    source_attempts = sum(int(s["source_attempts"]) for s in scans)
    starved_eps = sum(1 for s in scans if s["starved"])
    stop_blocked_eps = sum(1 for s in scans if s["stop_blocked"])
    max_observed_turns = max((int(s["turns"]) for s in scans), default=0)

    cli_flag_guessing_rate = (
        min(1.0, total_flag_guesses / total_cli_cmds) if total_cli_cmds > 0 else 0.0
    )
    late_deliverable_starvation_rate = (starved_eps / ep_count) if ep_count > 0 else 0.0
    unverified_stop_block_rate = (stop_blocked_eps / ep_count) if ep_count > 0 else 0.0

    # Adaptive max_turns & steering tuning
    new_max_turns = base_max_turns
    if late_deliverable_starvation_rate >= 0.25:
        bump = 16 if max_observed_turns >= int(0.80 * base_max_turns) else 10
        new_max_turns = min(160, max(24, base_max_turns + bump))
    elif (
        cli_flag_guessing_rate >= 0.25
        and late_deliverable_starvation_rate == 0.0
        and base_max_turns > 48
    ):
        new_max_turns = max(40, base_max_turns - 8)

    ease_cfg["max_turns"] = new_max_turns
    calibrated["ease"] = ease_cfg

    if cli_flag_guessing_rate > 0.0:
        steering_cfg["prefer_help_before_retry"] = True
        steering_cfg["max_identical_retries"] = 0
    if source_attempts > 0:
        steering_cfg["prefer_help_before_retry"] = True
    if unverified_stop_block_rate > 0.0 or late_deliverable_starvation_rate > 0.0:
        steering_cfg["require_verifier_before_delivery"] = True
    calibrated["steering"] = steering_cfg

    # Synthesize <= max_directives concise steering_directives (each strictly <= 110 chars)
    ranked_candidates: list[tuple[float, str]] = []
    if source_attempts > 0:
        ranked_candidates.append(
            (
                2.0 + 0.1 * source_attempts,
                "Treat mounted CLIs as black-box contracts (<tool> --help); never inspect framework source files.",
            )
        )
    if cli_flag_guessing_rate > 0.0:
        ranked_candidates.append(
            (
                1.5 + cli_flag_guessing_rate,
                "Run <tool> --help on first flag uncertainty; never guess CLI flags or repeat failing calls.",
            )
        )
    if late_deliverable_starvation_rate > 0.0:
        ranked_candidates.append(
            (
                1.4 + late_deliverable_starvation_rate,
                "Write a valid checkpoint deliverable before 65% turn budget and update atomically after checks.",
            )
        )
    if unverified_stop_block_rate > 0.0:
        ranked_candidates.append(
            (
                1.3 + unverified_stop_block_rate,
                "Run the mandatory verifier CLI on the deliverable and confirm a PASS receipt before stopping.",
            )
        )

    ranked_candidates.sort(key=lambda item: -item[0])
    synthesized: list[str] = [
        _trim_directive(text) for _, text in ranked_candidates[:max_directives]
    ]

    if len(synthesized) < max_directives:
        for existing in calibrated.get("directives") or ():
            trimmed = _trim_directive(str(existing))
            if not trimmed:
                continue
            # Avoid near-duplicate black-box / retry directive if already synthesized
            if "black-box" in trimmed.lower() and any(
                "black-box" in s.lower() for s in synthesized
            ):
                continue
            if "--help" in trimmed.lower() and any("--help" in s.lower() for s in synthesized):
                continue
            synthesized.append(trimmed)
            if len(synthesized) >= max_directives:
                break

    if not synthesized and max_directives > 0:
        synthesized.append(
            _trim_directive(
                "Treat mounted CLIs as black-box contracts (<tool> --help); cap identical retries at 1."
            )
        )

    calibrated["directives"] = synthesized[:max_directives]

    signatures = {
        "cli_flag_guessing_rate": round(cli_flag_guessing_rate, 4),
        "source_inspection_attempts": int(source_attempts),
        "late_deliverable_starvation_rate": round(late_deliverable_starvation_rate, 4),
        "unverified_stop_block_rate": round(unverified_stop_block_rate, 4),
    }
    return {
        "ok": True,
        "schema": EASE_CALIBRATION_SCHEMA,
        "model": str(calibrated.get("model") or "custom"),
        "trace_count": ep_count,
        **signatures,
        "signatures": signatures,
        "previous_max_turns": base_max_turns,
        "calibrated_max_turns": new_max_turns,
        "steering_directives": list(calibrated["directives"]),
        "calibrated_profile": calibrated,
    }
