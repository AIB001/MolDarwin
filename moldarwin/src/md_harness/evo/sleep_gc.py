"""SkillOps sleep-phase maintenance: SkillProx LOO, LOTS attribution, and FitText CLI hints."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from md_harness.evo.playbook import DomainPlaybook, PlaybookBullet, load_playbook
from md_harness.evo.sop_compiler import evaluate_counterfactual_tool_value

SLEEP_GC_SCHEMA = "md-evo-sleep-gc/1"

_FLAG_RE = re.compile(r"--[A-Za-z0-9][A-Za-z0-9_-]*")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _first_token(command: str) -> str:
    tokens = str(command or "").strip().split()
    return tokens[0] if tokens else "unknown"


def _tool_name(command: str) -> str:
    tokens = str(command or "").strip().split()
    if not tokens:
        return "unknown"
    if tokens[0].startswith("md-"):
        if len(tokens) > 1 and not tokens[1].startswith("-"):
            return f"{tokens[0]} {tokens[1]}"
        return tokens[0]
    return tokens[0]


def _loads_records(payload: Any) -> list[dict[str, Any]]:
    if payload is None:
        return []
    if isinstance(payload, Mapping):
        if "records" in payload and isinstance(payload["records"], list):
            raw = payload["records"]
        elif "ablation_pairs" in payload and isinstance(payload["ablation_pairs"], list):
            raw = payload["ablation_pairs"]
        elif "pairs" in payload and isinstance(payload["pairs"], list):
            raw = payload["pairs"]
        else:
            raw = [payload]
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        raw = list(payload)
    else:
        raw = [payload]
    records: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, Mapping):
            records.append(dict(item))
    return records


def _read_usage_logs(logs: Any) -> list[dict[str, Any]]:
    if logs is None:
        return []
    if not isinstance(logs, (str, Path, Mapping)) and isinstance(logs, Sequence):
        records: list[dict[str, Any]] = []
        for item in logs:
            if isinstance(item, (str, Path)):
                records.extend(_read_usage_logs(item))
            else:
                records.extend(_loads_records(item))
        return records
    if isinstance(logs, Mapping):
        return _loads_records(logs)

    path = Path(logs).expanduser()
    files = sorted(path.rglob("*")) if path.is_dir() else [path]
    records = []
    for file in files:
        if not file.is_file() or file.suffix not in (".json", ".jsonl"):
            continue
        text = file.read_text(encoding="utf-8", errors="ignore")
        if file.suffix == ".jsonl":
            for line in text.splitlines():
                if not line.strip():
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    continue
                records.extend(_loads_records(parsed))
        else:
            try:
                records.extend(_loads_records(json.loads(text)))
            except json.JSONDecodeError:
                continue
    return records


def _friction_value(record: Mapping[str, Any]) -> int:
    for key in ("friction", "errors", "error_count"):
        if key not in record:
            continue
        raw = record.get(key)
        if isinstance(raw, bool):
            return int(raw)
        if isinstance(raw, (int, float)):
            return int(raw > 0)
        if isinstance(raw, str):
            return int(bool(raw.strip()))
    exit_code = record.get("exit_code")
    if isinstance(exit_code, (int, float)) and int(exit_code) != 0:
        return 1
    return 0


def _lift_value(record: Mapping[str, Any]) -> float:
    for key in ("lift", "delta", "observed_delta", "primary_delta"):
        if key in record and isinstance(record[key], (int, float)):
            return float(record[key])
    return 0.0


def _playbook_tools(playbook: DomainPlaybook) -> set[str]:
    tools: set[str] = set()
    for bullet in playbook.bullets:
        probe = bullet.coverage_probe or {}
        raw_patterns = probe.get("patterns") or []
        if isinstance(raw_patterns, str):
            raw_patterns = [raw_patterns]
        for pattern in raw_patterns:
            text = str(pattern).strip().lower()
            if text.startswith("md-"):
                tools.add(_tool_name(text))
    return tools


def _extract_episode_traces(
    reflection_report: Mapping[str, Any] | None,
    usage_records: Sequence[Mapping[str, Any]],
    explicit_episodes: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    if explicit_episodes is not None:
        return [dict(ep) for ep in explicit_episodes if isinstance(ep, Mapping)]
    episodes: list[dict[str, Any]] = []
    for rec in usage_records:
        if any(k in rec for k in ("passed", "status", "commands", "executed_tools")):
            episodes.append(dict(rec))
    report = reflection_report or {}
    rep_eps = report.get("episode_traces")
    if isinstance(rep_eps, Sequence) and not isinstance(rep_eps, (str, bytes)):
        for ep in rep_eps:
            if isinstance(ep, Mapping):
                episodes.append(dict(ep))
    return episodes


def _aggregate_tool_attribution(
    playbook: DomainPlaybook,
    reflection_report: Mapping[str, Any] | None,
    usage_records: Sequence[Mapping[str, Any]],
    episode_traces: Sequence[Mapping[str, Any]] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"adoption_count": 0, "friction_count": 0, "lifts": []}
    )

    for record in usage_records:
        raw_t = record.get("tool") or record.get("command")
        if raw_t:
            tool = _tool_name(str(raw_t))
            adopted = bool(record.get("adopted", record.get("used", True)))
            if adopted:
                stats[tool]["adoption_count"] += 1
            stats[tool]["friction_count"] += _friction_value(record)
            stats[tool]["lifts"].append(_lift_value(record))
        for exec_t in record.get("executed_tools") or ():
            stats[_tool_name(str(exec_t))]["adoption_count"] += 1

    for ep in episode_traces:
        for exec_t in ep.get("executed_tools") or ():
            stats.setdefault(
                _tool_name(str(exec_t)),
                {"adoption_count": 0, "friction_count": 0, "lifts": []},
            )

    report = reflection_report or {}
    adoption = report.get("tool_adoption") or {}
    if isinstance(adoption, Mapping):
        for tool, count in adoption.items():
            stats[str(tool)]["adoption_count"] += int(count or 0)
    for err in report.get("cli_errors") or ():
        if isinstance(err, Mapping):
            tool = _tool_name(str(err.get("command") or "unknown"))
            stats[tool]["friction_count"] += 1
        elif isinstance(err, str) and err.strip():
            stats[_tool_name(err)]["friction_count"] += 1

    for tool in _playbook_tools(playbook):
        stats.setdefault(tool, {"adoption_count": 0, "friction_count": 0, "lifts": []})

    out: list[dict[str, Any]] = []
    cf_values: list[dict[str, Any]] = []
    for tool in sorted(stats):
        info = stats[tool]
        adoption_count = int(info["adoption_count"])
        friction_count = int(info["friction_count"])
        lifts = [float(x) for x in info["lifts"]]
        mean_lift = round(sum(lifts) / len(lifts), 4) if lifts else 0.0

        cf = (
            evaluate_counterfactual_tool_value(tool, episode_traces)
            if episode_traces
            else None
        )
        if cf is not None:
            cf_values.append(cf)
            if adoption_count == 0 and cf["episodes_with_tool"] > 0:
                adoption_count = int(cf["episodes_with_tool"])

        if adoption_count == 0:
            flag: str | None = "ZERO_ADOPTION"
            remediation = "DELETE_OR_REWIRE_TRIGGER"
        elif friction_count > 0 and mean_lift <= 0.0:
            flag = "HIGH_FRICTION_LOW_LIFT"
            remediation = "ADD_ALIAS_OR_HELP_AND_RETEST"
        elif cf is not None and cf["causal_verdict"] == "HARMFUL_PRUNE":
            flag = "COUNTERFACTUAL_HARMFUL_PRUNE"
            remediation = "PRUNE_OR_DEMOTE_SOP_TOOL"
        else:
            flag = None
            remediation = "KEEP"

        row: dict[str, Any] = {
            "tool": tool,
            "adoption_count": adoption_count,
            "friction_count": friction_count,
            "lift_proxy": mean_lift,
            "flag": flag,
            "remediation": remediation,
        }
        if cf is not None:
            row["causal_verdict"] = cf["causal_verdict"]
            row["pass_rate_shift"] = cf["pass_rate_shift"]
            row["turn_reduction"] = cf["turn_reduction"]
            row["cli_error_delta"] = cf["cli_error_delta"]
        out.append(row)
    return out, cf_values


def _error_signature(tail: str) -> str:
    text = tail.lower()
    if any(
        token in text
        for token in ("unrecognized arguments", "unknown option", "no such option", "unknown flag")
    ):
        return "UNKNOWN_FLAG"
    if "invalid choice" in text:
        return "INVALID_CHOICE"
    if any(
        token in text
        for token in ("unrecognized subcommand", "no such command", "invalid subcommand")
    ):
        return "UNKNOWN_SUBCOMMAND"
    if "required" in text and ("argument" in text or "following arguments" in text):
        return "MISSING_REQUIRED_ARG"
    if "permission denied" in text:
        return "PERMISSION_DENIED"
    return "GENERIC_CLI_ERROR"


_SIGNATURE_HINTS = {
    "UNKNOWN_FLAG": "Inspect `--help`, then add a documented alias or correct the flag spelling.",
    "INVALID_CHOICE": "Inspect `--help` for the accepted choice list and add a normalization alias.",
    "UNKNOWN_SUBCOMMAND": "Inspect `--help`, then add a subcommand alias or update the playbook command.",
    "MISSING_REQUIRED_ARG": "Inspect `--help` and add required-argument examples to the playbook probe.",
    "PERMISSION_DENIED": "Check workspace permissions or route the command through the guarded executor.",
    "GENERIC_CLI_ERROR": "Reproduce with `--help` and capture the smallest failing invocation.",
}


def _cli_remediation_hints(
    reflection_report: Mapping[str, Any] | None,
    usage_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    candidates: list[tuple[str, str]] = []
    report = reflection_report or {}
    for err in report.get("cli_errors") or ():
        if isinstance(err, Mapping):
            candidates.append(
                (str(err.get("command") or ""), str(err.get("tail") or err.get("error") or ""))
            )
        elif isinstance(err, str) and err.strip():
            candidates.append((err, ""))
    for record in usage_records:
        if _friction_value(record):
            candidates.append(
                (
                    str(record.get("command") or record.get("tool") or ""),
                    str(record.get("tail") or record.get("error") or ""),
                )
            )

    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for command, tail in candidates:
        signature = _error_signature(tail)
        tool = _tool_name(command)
        key = (signature, tool)
        entry = grouped.setdefault(
            key,
            {
                "error_signature": signature,
                "tool": tool,
                "count": 0,
                "example_command": command[:140],
                "example_tail": tail[-180:],
            },
        )
        entry["count"] += 1

    out: list[dict[str, Any]] = []
    for (signature, tool), entry in sorted(grouped.items()):
        flags = sorted(set(_FLAG_RE.findall(entry["example_tail"] + " " + entry["example_command"])))
        help_command = f"{tool} --help" if tool != "unknown" else "--help"
        if signature in ("UNKNOWN_FLAG", "UNKNOWN_SUBCOMMAND", "INVALID_CHOICE") and flags:
            patch = {
                "kind": "alias_patch",
                "help_command": help_command,
                "add_aliases": flags,
            }
        else:
            patch = {"kind": "cli_help_hint", "help_command": help_command}
        out.append(
            {
                **entry,
                "hint": _SIGNATURE_HINTS.get(signature, _SIGNATURE_HINTS["GENERIC_CLI_ERROR"]),
                "suggested_patch": patch,
            }
        )
    out.sort(key=lambda item: (-int(item["count"]), item["error_signature"], item["tool"]))
    return out


def _bullet_tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _duplicate_or_conflicting_bullets(playbook: DomainPlaybook) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    bullets: list[PlaybookBullet] = list(playbook.bullets)
    for idx, first in enumerate(bullets):
        for second in bullets[idx + 1 :]:
            norm_a = " ".join(first.text.lower().split())
            norm_b = " ".join(second.text.lower().split())
            if norm_a == norm_b:
                kind = "DUPLICATE" if first.section == second.section else "CONFLICT"
                out.append(
                    {
                        "kind": kind,
                        "bullet_ids": [first.id, second.id],
                        "sections": [first.section, second.section],
                        "similarity": 1.0,
                        "text": first.text[:200],
                    }
                )
                continue
            tokens_a = _bullet_tokens(first.text)
            tokens_b = _bullet_tokens(second.text)
            if not tokens_a or not tokens_b:
                continue
            similarity = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
            if similarity >= 0.82:
                out.append(
                    {
                        "kind": "NEAR_DUPLICATE",
                        "bullet_ids": [first.id, second.id],
                        "sections": [first.section, second.section],
                        "similarity": round(similarity, 4),
                        "text_a": first.text[:160],
                        "text_b": second.text[:160],
                    }
                )
    return out


def _evaluate_ablation_pairs(
    raw_pairs: Any,
) -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    """Compute exact counterfactual treatment effects from controlled sandbox ablation pairs."""
    records = _read_usage_logs(raw_pairs)
    if not records:
        return [], {}, {}

    grouped: dict[tuple[str, str], dict[str, list[tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for idx, rec in enumerate(records):
        raw_type = str(
            rec.get("target_type")
            or ("tool" if "tool" in rec and "bullet_id" not in rec else "bullet")
        ).strip().lower()
        if raw_type not in {"bullet", "tool"}:
            continue
        raw_id = str(
            rec.get("target_id") or rec.get("bullet_id") or rec.get("tool") or rec.get("id") or ""
        ).strip()
        if not raw_id:
            continue
        norm_id = _tool_name(raw_id) if raw_type == "tool" and raw_id.startswith("md-") else raw_id
        task_id = str(rec.get("task_id") or f"task_{idx}").strip() or f"task_{idx}"

        ctrl_pass = bool(rec.get("control_passed", False))
        abl_pass = bool(rec.get("ablated_passed", False))
        ctrl_fit_raw = rec.get("control_fitness")
        abl_fit_raw = rec.get("ablated_fitness")
        ctrl_fit = (
            float(ctrl_fit_raw)
            if isinstance(ctrl_fit_raw, (int, float)) and not isinstance(ctrl_fit_raw, bool)
            else (1.0 if ctrl_pass else 0.0)
        )
        abl_fit = (
            float(abl_fit_raw)
            if isinstance(abl_fit_raw, (int, float)) and not isinstance(abl_fit_raw, bool)
            else (1.0 if abl_pass else 0.0)
        )

        pass_delta = (1.0 if ctrl_pass else 0.0) - (1.0 if abl_pass else 0.0)
        fit_delta = ctrl_fit - abl_fit
        grouped[(raw_type, norm_id)][task_id].append((pass_delta, fit_delta))

    summaries: list[dict[str, Any]] = []
    bullet_ablations: dict[str, dict[str, Any]] = {}
    tool_ablations: dict[str, dict[str, Any]] = {}

    for (t_type, t_id) in sorted(grouped):
        by_task = grouped[(t_type, t_id)]
        task_ids = sorted(by_task)
        k_tasks = len(task_ids)
        task_pass_effects = [
            sum(pair[0] for pair in by_task[t]) / len(by_task[t]) for t in task_ids
        ]
        task_fit_effects = [
            sum(pair[1] for pair in by_task[t]) / len(by_task[t]) for t in task_ids
        ]
        mean_pass_effect = sum(task_pass_effects) / k_tasks
        mean_fit_effect = sum(task_fit_effects) / k_tasks
        should_prune = (
            k_tasks >= 2 and mean_pass_effect <= 1e-9 and mean_fit_effect <= 1e-9
        )
        entry = {
            "target_type": t_type,
            "target_id": t_id,
            "attribution_mode": "true_counterfactual_ablation",
            "task_count": k_tasks,
            "tasks": task_ids,
            "treatment_effect": round(mean_fit_effect, 4),
            "pass_treatment_effect": round(mean_pass_effect, 4),
            "verdict": (
                "COUNTERFACTUAL_ABLATION_PRUNE" if should_prune else "RETAIN_CAUSAL_LIFT"
            ),
            "prune": should_prune,
        }
        summaries.append(entry)
        if t_type == "bullet":
            bullet_ablations[t_id] = entry
        else:
            tool_ablations[t_id] = entry

    return summaries, bullet_ablations, tool_ablations


def run_sleep_gc(
    pack_dir: str | Path,
    *,
    reflection_report: Mapping[str, Any] | None = None,
    tool_usage_logs: Any = None,
    episode_traces: Sequence[Mapping[str, Any]] | None = None,
    ablation_pairs: Any = None,
) -> dict[str, Any]:
    """Run offline sleep-phase maintenance over a pack playbook and optional run evidence."""
    pdir = Path(pack_dir).expanduser().resolve()
    playbook = load_playbook(pdir)
    usage_records = _read_usage_logs(tool_usage_logs)
    resolved_episodes = _extract_episode_traces(reflection_report, usage_records, episode_traces)
    cf_ablations, bullet_ablations, tool_ablations = _evaluate_ablation_pairs(ablation_pairs)

    coverage_by_id: dict[str, Mapping[str, Any]] = {}
    coverage = (reflection_report or {}).get("bullet_coverage") or {}
    for entry in coverage.get("bullets") or ():
        if isinstance(entry, Mapping) and entry.get("bullet_id"):
            coverage_by_id[str(entry["bullet_id"])] = entry

    duplicates = _duplicate_or_conflicting_bullets(playbook)
    duplicate_ids: dict[str, list[str]] = defaultdict(list)
    for item in duplicates:
        for bid in item["bullet_ids"]:
            duplicate_ids[bid].append(item["kind"])

    prune_candidates: list[dict[str, Any]] = []
    recommended_delta_ops: list[dict[str, Any]] = []
    for bullet in playbook.bullets:
        cov = coverage_by_id.get(bullet.id)
        status = str(cov.get("status")) if cov else None
        b_abl = bullet_ablations.get(bullet.id)
        reasons: list[str] = []
        if b_abl is not None and b_abl["prune"]:
            reasons.append("COUNTERFACTUAL_ABLATION_PRUNE")
            recommended_delta_ops.append({"op": "REMOVE", "id": bullet.id})
        if bullet.harmful > bullet.helpful:
            reasons.append("NET_NEGATIVE_CREDIT")
        elif bullet.harmful > 0 and bullet.net_credit <= 0:
            reasons.append("ZERO_OR_NEGATIVE_NET_CREDIT")
        if status == "FOLLOWED_FAIL" and cov and cov.get("failed_tasks"):
            reasons.append("FOLLOWED_FAIL_ON_TASKS")
        if status == "TRIGGERED_IGNORED" and bullet.net_credit <= 0:
            reasons.append("IGNORED_ZERO_CREDIT")
        if duplicate_ids.get(bullet.id):
            reasons.append("DUPLICATE_OR_CONFLICT")
        if not reasons:
            continue
        cand_row: dict[str, Any] = {
            "bullet_id": bullet.id,
            "section": bullet.section,
            "pool": bullet.pool,
            "reasons": reasons,
            "coverage_status": status,
            "helpful": bullet.helpful,
            "harmful": bullet.harmful,
            "net_credit": bullet.net_credit,
            "evidence_count": len(bullet.evidence),
        }
        if b_abl is not None:
            cand_row["attribution_mode"] = b_abl["attribution_mode"]
            cand_row["treatment_effect"] = b_abl["treatment_effect"]
            cand_row["pass_treatment_effect"] = b_abl["pass_treatment_effect"]
            cand_row["ablation_task_count"] = b_abl["task_count"]
        prune_candidates.append(cand_row)
    prune_candidates.sort(
        key=lambda item: (
            0 if "COUNTERFACTUAL_ABLATION_PRUNE" in item["reasons"] else 1,
            item["net_credit"],
            -item["harmful"],
            item["bullet_id"],
        )
    )
    prune_ids = {item["bullet_id"] for item in prune_candidates}

    loo_ablation_plan: list[dict[str, Any]] = []
    for bullet in playbook.bullets:
        b_abl = bullet_ablations.get(bullet.id)
        denom = max(1, bullet.helpful + bullet.harmful + len(bullet.evidence))
        retained_value = (
            float(b_abl["treatment_effect"])
            if b_abl is not None
            else round((bullet.helpful - bullet.harmful) / denom, 4)
        )
        if bullet.id in prune_ids:
            action = "PRUNE_FIRST"
        elif retained_value <= 0:
            action = "ABLATE_MEDIUM"
        else:
            action = "RETAIN"
        cov = coverage_by_id.get(bullet.id) or {}
        loo_row: dict[str, Any] = {
            "bullet_id": bullet.id,
            "section": bullet.section,
            "action": action,
            "remove": action != "RETAIN",
            "coverage_status": cov.get("status"),
            "retained_value_proxy": round(retained_value, 4),
            "expected_primary_delta_if_removed": round(-retained_value, 4),
            "evidence_count": len(bullet.evidence),
        }
        if b_abl is not None:
            loo_row["attribution_mode"] = b_abl["attribution_mode"]
            loo_row["treatment_effect"] = b_abl["treatment_effect"]
        loo_ablation_plan.append(loo_row)
    loo_ablation_plan.sort(
        key=lambda item: (item["expected_primary_delta_if_removed"], item["bullet_id"])
    )

    tool_attribution, counterfactual_values = _aggregate_tool_attribution(
        playbook,
        reflection_report,
        usage_records,
        resolved_episodes,
    )
    if tool_ablations:
        by_tool = {row["tool"]: row for row in tool_attribution}
        for t_id, t_abl in sorted(tool_ablations.items()):
            row = by_tool.get(t_id)
            if row is None:
                row = {
                    "tool": t_id,
                    "adoption_count": t_abl["task_count"],
                    "friction_count": 0,
                    "lift_proxy": t_abl["treatment_effect"],
                    "flag": None,
                    "remediation": "KEEP",
                }
                tool_attribution.append(row)
                by_tool[t_id] = row
            row["attribution_mode"] = t_abl["attribution_mode"]
            row["treatment_effect"] = t_abl["treatment_effect"]
            row["pass_treatment_effect"] = t_abl["pass_treatment_effect"]
            row["ablation_task_count"] = t_abl["task_count"]
            if t_abl["prune"]:
                row["flag"] = "COUNTERFACTUAL_ABLATION_PRUNE"
                row["remediation"] = "PRUNE_OR_DEMOTE_SOP_TOOL"
                row["causal_verdict"] = "COUNTERFACTUAL_ABLATION_PRUNE"
        tool_attribution.sort(key=lambda item: item["tool"])

    cli_hints = _cli_remediation_hints(reflection_report, usage_records)

    return {
        "ok": True,
        "schema": SLEEP_GC_SCHEMA,
        "pack_id": playbook.pack_id,
        "variant_id": playbook.variant_id,
        "pack_dir": str(pdir),
        "prune_candidates": prune_candidates,
        "prune_candidate_ids": [item["bullet_id"] for item in prune_candidates],
        "recommended_delta_ops": recommended_delta_ops,
        "counterfactual_ablations": cf_ablations,
        "loo_ablation_plan": loo_ablation_plan,
        "tool_attribution": tool_attribution,
        "counterfactual_tool_values": counterfactual_values,
        "cli_remediation_hints": cli_hints,
        "duplicate_or_conflicting_bullets": duplicates,
        "summary": {
            "bullet_count": len(playbook.bullets),
            "prune_candidate_count": len(prune_candidates),
            "ablation_prune_count": len(recommended_delta_ops),
            "duplicate_or_conflict_count": len(duplicates),
            "tool_count": len(tool_attribution),
            "flagged_tool_count": sum(1 for item in tool_attribution if item["flag"]),
            "cli_remediation_count": len(cli_hints),
            "counterfactual_evaluated_count": len(counterfactual_values) + len(cf_ablations),
        },
    }
