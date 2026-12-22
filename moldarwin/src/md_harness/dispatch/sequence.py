"""Bounded local script sequences driven by independently checked task outputs."""

from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile

from md_harness.bridges.review import OWNERS, digest, installed_snapshot
from md_harness.verifier.execution import CHECKS, delivery_contract, verify_execution

from .decisions import choose, unit
from .decisions import contract as decision_contract
from .recipes import revision, select_plan, symbol, symbols
from .subagent_runner import SubagentRunner, SubagentTask, _try_parse_json_stdout


def _tasks(stages: dict, required: set[str] | None) -> dict[str, SubagentTask]:
    """Check the entire caller-declared graph before starting any script."""
    tasks, ids = {}, set()
    for name, stage in stages.items():
        symbol(name)
        if not isinstance(stage, dict) or not isinstance(stage.get("task"), dict):
            raise ValueError("Expected a stage with a task")
        task = SubagentTask.from_dict(stage["task"])
        task.screen_contract()
        if (
            task.host != "script"
            or task.role not in OWNERS
            or task.gpu_count
            or task.run_id
            or not task.command
            or not math.isfinite(task.timeout_s)
            or task.timeout_s <= 0
        ):
            raise ValueError("Stages require local CPU scripts with automatically isolated runs")
        # Recipe selection belongs to run_one, after merging verified input traits.
        if not isinstance(task.workflow, dict):
            raise ValueError("Each stage requires a workflow")
        symbol(task.workflow.get("interface"))
        symbols(task.workflow.get("traits", []))
        key = task.workflow.get("task_id")
        if not isinstance(key, str) or not key.strip() or key.strip() in ids:
            raise ValueError("Stages require distinct workflow task_id values")
        ids.add(key.strip())
        tasks[name] = task

        observed = symbols(stage.get("observe", []))
        index = stage.get("native_report", 0)
        if type(index) is not int or index < 0:
            raise ValueError("native_report must index a verified artifact")
        if "native_report" in stage and "native_report" in task.workflow:
            raise ValueError("Declare native_report on either the stage or its workflow")
        branches = stage.get("transitions", [])
        terminal = stage.get("terminal", False)
        if (
            not isinstance(branches, list)
            or len(branches) > 32
            or type(terminal) is not bool
            or terminal == bool(branches or "fallback" in stage)
        ):
            raise ValueError("Each stage must be terminal or declare outgoing transitions")
        if "fallback" in stage and symbol(stage["fallback"]) not in stages:
            raise ValueError("Unknown fallback stage")
        if terminal and required is not None:
            checks = required.union(symbols(task.workflow.get("require", [])))
            task.workflow = dict(task.workflow, require=sorted(checks))
        task.reject_empty_delivery = terminal and "require" not in task.workflow
        delivery_contract(task.workflow)
        if "prepare_table" in task.workflow:
            from .adaptation import check_binding

            check_binding(task.workflow["prepare_table"])
        if "decision" in stage:
            if "fallback" not in stage:
                raise ValueError("Each learned decision needs a fixed fallback")
            decision = stage["decision"]
            if (
                not isinstance(decision, dict)
                or set(decision) - {"interface", "choices", "select", "requires", "adaptive"}
                or not symbol(decision.get("interface")).startswith("route-")
            ):
                raise ValueError("A route decision needs a versioned route- interface")
            choices = symbols(decision.get("choices"))
            if (
                not choices
                or not set(choices) <= stages.keys()
                or stage["fallback"] in choices
                or decision.get("select", stage["fallback"]) not in [stage["fallback"], *choices]
            ):
                raise ValueError("Expected allowed alternative stages")
            requires = decision.get("requires", {})
            if (
                not isinstance(requires, dict)
                or not set(requires) <= set(choices)
                or any(not set(symbols(v)) <= set(observed) for v in requires.values())
            ):
                raise ValueError("Choice prerequisites must use declared choices and observations")
            if "adaptive" in decision:
                decision_contract(stage)
        for edge in branches:
            if (
                not isinstance(edge, dict)
                or set(edge) != {"when", "next"}
                or symbol(edge["next"]) not in stages
                or not edge["when"]
                or not set(symbols(edge["when"])) <= set(observed)
            ):
                raise ValueError("Transitions require declared observations and a known target")
    for name, stage in stages.items():
        if "on_missing" not in stage:
            continue
        other = symbol(stage["on_missing"])
        contract = delivery_contract(tasks[name].workflow)
        if (
            not stage.get("terminal")
            or not stages.get(other, {}).get("terminal")
            or "on_missing" in stages[other]
            or tasks[name].role != tasks[other].role
            or contract != delivery_contract(tasks[other].workflow)
            or "artifact" not in contract["base_require"]
            or "native_report" in stage
            or "native_report" in stages[other]
            or contract["native_report"] is not None
        ):
            raise ValueError(
                "on_missing requires one same-owner terminal with the same file contract"
            )
    return tasks


def _observe(
    stage: dict, task: SubagentTask, trace_path: Path, entry: dict, budget=1.0, binding=None
) -> tuple[str, list]:
    """Read the same stdout checked by the verifier. Never trust cached parsed_output."""
    root = trace_path.parent / "workspace"
    if root.resolve() != root:
        return "invalid_evidence", []
    checked = verify_execution(trace_path, Path.cwd())
    entry.update(rule=checked["rule"], failures=checked["failures"], facts=checked["facts"])
    if any(checked[k] != v for k, v in delivery_contract(task.workflow).items()):
        return "task_mismatch", []
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    entry["seconds"] = trace["execution"]["seconds"]
    if "review" in checked:
        entry["review"] = checked["review"]
        if checked["review"]["required"]:
            return "review_required", []
    execution = trace["execution"]
    entry["execution_sha256"] = execution["sha256"]
    if (
        execution["task"] != digest(task.workflow["task_id"].strip())
        or execution["traits"] != entry["input"]
        or execution["owner"] != task.role
        or execution["interface"] != task.workflow["interface"]
        or execution.get("reject_empty_delivery") != task.reject_empty_delivery
        or trace.get("prepare_table") != task.workflow.get("prepare_table")
    ):
        return "task_mismatch", []
    if not checked["ok"]:
        # A clean process with no delivery may use one declared alternate.
        # Never forward evidence from the failed attempt or retry a veto.
        if (
            "on_missing" in stage
            and checked["rule"] is None
            and trace["exit_code"] == 0
            and checked["facts"] == ["structured"]
            and "missing_artifact" in checked["failures"]
            and set(checked["failures"])
            <= {"missing_artifact", "missing_checksum", "process_failed"}
        ):
            entry.update(
                matched="on_missing",
                next=stage["on_missing"],
                observed=json.loads(task.env["MD_SEQUENCE_TRAITS"]),
            )
            return "", list(task.upstream_artifacts)
        if stage.get("terminal") and (
            "missing_artifact" in checked["failures"]
            or set(checked["base_require"]) - set(checked["facts"])
        ):
            return "missing_terminal_evidence", []
        return "verification_failed", []
    if "structured" not in checked["facts"]:
        return "unstructured_output", []
    entry["evidence_sha256"] = digest([execution["output"], execution.get("table")])
    output = _try_parse_json_stdout(trace["stdout"])
    paths = [
        str((root / (item["path"] if isinstance(item, dict) else item)).resolve())
        for item in output.get("artifacts", [])
    ]
    if any(not Path(p).is_relative_to(root) for p in paths):
        return "invalid_evidence", []
    if checked["native_report"] is not None:
        from .native import review_traits

        traits = review_traits(checked["review"])
    elif "native_report" in stage:
        from .native import stage_review

        index = stage["native_report"]
        if index >= len(paths):
            return "missing_native_report", []
        review, traits = stage_review(task.role, Path(paths[index]), Path.cwd())
        entry["review"] = review
        if review["required"]:
            return "review_required", []
    else:
        traits = output.get("traits", [])
    if not isinstance(traits, list) or not all(isinstance(t, str) for t in traits):
        return "invalid_traits", []
    # These transferable observations come from verified evidence, not the script.
    trusted = {"verified-" + fact for fact in checked["facts"]}
    if "table" in execution:
        mode = execution["table"]["mode"]
        trusted.add("verified-table-" + mode)
        if mode in {"exact", "adapted"}:
            trusted.add("verified-table-ready")
    offered = {t for t in traits if not t.startswith("verified-")} | trusted
    entry["observed"] = sorted(set(stage.get("observe", [])) & offered)
    if stage.get("terminal"):
        entry.update(matched="terminal", next=None)
        return "", paths
    for i, edge in enumerate(stage.get("transitions", [])):
        if set(edge["when"]) <= set(entry["observed"]):
            entry.update(matched=i, next=edge["next"])
            return "", paths
    if "fallback" not in stage:
        return "no_match", []
    entry.update(matched="fallback", next=stage["fallback"])
    if "decision" not in stage:
        return "", paths

    request = stage["decision"]
    key = request["interface"]
    rule = select_plan(task.role, key, entry["observed"], Path.cwd())
    chosen = rule.get("steps", [])
    details = {}
    if "adaptive" in request:
        if rule:
            return "conflicting_decision_policy", []
        chosen, details["adaptive"] = choose(stage, task, entry, output, paths, budget, binding)
    elif "select" in request:
        chosen = [] if request["select"] == stage["fallback"] else [request["select"]]
    if chosen:
        if len(chosen) != 1 or chosen[0] not in request["choices"]:
            return "route_not_allowed", []
        needs = request.get("requires", {}).get(chosen[0], [])
        missing = sorted(set(needs) - set(entry["observed"]))
        if missing:
            entry["skipped"] = {
                "rule": rule.get("id"),
                "choice": chosen[0],
                "reason": "missing_traits",
                "missing": missing,
            }
            # A successful fallback is not evidence for the inapplicable rule.
            if "select" in request:
                return "route_not_applicable", []
            return "", paths
        entry.update(next=chosen[0], matched="decision")
    entry["decision"] = {
        **details,
        "interface": key,
        "owner": task.role,
        "traits": entry["observed"],
        "task": execution["task"],
        "steps": chosen,
        "rule": rule.get("id"),
        "source": "explicit" if "select" in request else "auto",
        "require": rule.get("require", []),
    }
    return "", paths


def run_sequence(spec: dict, runner: SubagentRunner) -> dict:
    """Run ordered first-match branches. A named checkpoint replays its verified prefix."""
    started = time.time()
    if not isinstance(spec, dict) or not isinstance(spec.get("stages"), dict):
        raise ValueError("Expected a sequence with named stages")
    stages, name = spec["stages"], symbol(spec.get("start"))
    limit, timeout = spec.get("max_stages", 8), spec.get("timeout_s", 600)
    if name not in stages or len(stages) > 32 or type(limit) is not int or not 1 <= limit <= 32:
        raise ValueError("Expected a known start and a stage limit between 1 and 32")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected a positive sequence timeout")
    required = set(symbols(spec.get("require", [])))
    budget = unit(spec.get("decision_budget", 1))
    if not required <= set(CHECKS):
        raise ValueError("Unknown sequence delivery requirement")
    tasks = _tasks(stages, required if "require" in spec else None)
    # Bind the action vocabulary and delivery semantics, never per-task data or argv.
    binding = digest(
        {
            k: [
                v.role,
                v.workflow["interface"],
                delivery_contract(v.workflow),
                stages[k].get("native_report"),
                stages[k].get("terminal", False),
            ]
            for k, v in tasks.items()
        }
    )
    policy_digest = digest(installed_snapshot(tasks[name].role, Path.cwd()))
    state = {
        "scope": digest([spec, str(Path.cwd()), policy_digest]),
        "deadline": started + timeout,
        "runs": [],
    }
    checkpoint = None
    if "checkpoint" in spec:
        checkpoint = runner.runs_dir / f"sequence-{symbol(spec['checkpoint'])}.json"
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            if (
                not isinstance(saved, dict)
                or saved.pop("sha256", None) != digest(saved)
                or saved.get("scope") != state["scope"]
                or not isinstance(saved.get("runs"), list)
                or len(saved["runs"]) > limit
            ):
                raise ValueError("Invalid or mismatched sequence checkpoint")
            state = saved
    deadline = time.monotonic() + (state["deadline"] - time.time())
    transitions, traits, paths = [], [], []

    def finish(reason):
        # A partial path can contain valid files without making a final delivery.
        facts = []
        if transitions and stages[transitions[-1]["stage"]].get("terminal"):
            facts = transitions[-1].get("facts", [])
        raw_ok = reason == "terminal" and required <= set(facts)
        decisions = []
        run_id = digest([Path(t["trace_path"]).parent.name for t in transitions])
        output = digest(transitions)
        seconds = sum(t.get("seconds", 0) for t in transitions)
        repaired = any(t.get("matched") == "on_missing" for t in transitions)
        checks = required.union(*(t.get("decision", {}).get("require", []) for t in transitions))
        for index, selected in enumerate(transitions):
            if "decision" not in selected:
                continue
            # A valid pair changes only this selection. Bind upstream routing but
            # allow downstream execution to diverge as a consequence of the choice.
            frozen = deepcopy(spec)
            frozen.pop("checkpoint", None)
            frozen["stages"][selected["stage"]]["decision"].pop("select", None)
            prefix = [
                (t["stage"], t["next"], t["rule"], t.get("decision"), t.get("skipped"))
                for t in transitions[:index]
            ]
            record = dict(
                selected["decision"],
                schema="md-execution/1",
                revision=revision(),
                run=digest(run_id),
                invocation=digest(
                    [
                        frozen,
                        policy_digest,
                        prefix,
                        [t["evidence_sha256"] for t in transitions[: index + 1]],
                    ]
                ),
                output=output,
                raw_ok=raw_ok,
                base_require=sorted(required),
                facts=facts,
                seconds=seconds,
            )
            if repaired or ("adaptive" in record and not checks <= set(facts)):
                record["ineligible"] = True
            record["sha256"] = digest(record)
            decisions.append(record)
        if reason == "terminal" and not checks <= set(facts):
            reason = "missing_terminal_evidence"
        result = {
            "schema": "md-sequence/1",
            "run_id": run_id,
            "ok": reason == "terminal",
            "reason": reason,
            "transitions": transitions,
            "decisions": decisions,
        }
        if len(decisions) == 1:
            result.update(role=decisions[0]["owner"], execution=decisions[0])
        return result

    for i in range(limit):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return finish("timeout")
        if name not in tasks:
            return finish("loop")
        task = tasks.pop(name)
        if digest(installed_snapshot(task.role, Path.cwd())) != policy_digest:
            return finish("policy_changed")
        task.timeout_s = min(remaining, task.timeout_s)
        inputs = sorted(set(task.workflow.get("traits", [])) | set(traits))
        task.workflow = dict(task.workflow, traits=symbols(inputs))
        task.upstream_artifacts = tuple(paths)
        task.env.update(
            MD_SEQUENCE_ARTIFACTS=json.dumps(paths),
            MD_SEQUENCE_TRAITS=json.dumps(traits),
            CUDA_VISIBLE_DEVICES="",
            MOLDARWIN_GPU_IDS="",
        )
        replay = i < len(state["runs"])
        if replay:
            run_id = state["runs"][i]["run_id"]
        else:
            receipt = runner.run_one(task)
            run_id = receipt["run_id"]
        trace_path = (runner.runs_dir / run_id / "trace.json").resolve()
        if trace_path.parent.parent != runner.runs_dir or trace_path.parent.name != run_id:
            raise ValueError("Invalid stage trace location")
        entry = {
            "stage": name,
            "input": inputs,
            "trace_path": str(trace_path),
            "receipt_path": str(trace_path.with_name("receipt.json")),
        }
        transitions.append(entry)
        try:
            screen = task.screen_contract()
            if screen is not None:
                # Generic workflow evidence need not include the freeze files. Bind
                # their handoff to the checkpoint and recheck it on every resume.
                if replay:
                    collected = runner.collect([run_id])
                    if not collected["ok"]:
                        return finish("invalid_evidence")
                    receipt = collected["receipts"][0]
                metrics = receipt["metrics"]
                if (
                    receipt["status"] != "ok" or metrics.get("screen_verified") is not True
                    or any(metrics.get(k) != v for k, v in screen.contract().items())
                ):
                    return finish("first_screen_incomplete")
                entry["scientific_trace_path"] = receipt["trace_path"]
                entry["scientific_trace_sha256"] = metrics["trace_sha256"]
            error, paths = _observe(stages[name], task, trace_path, entry, budget, binding)
            cost = entry.get("decision", {}).get("adaptive", {}).get("cost", 0)
            budget = round(budget - cost, 14)
            if entry.get("matched") == "on_missing" and len(transitions) > 1:
                prior = transitions[-2]
                previous = Path(prior["trace_path"])
                if (
                    not verify_execution(previous, Path.cwd())["ok"]
                    or json.loads(previous.read_text())["execution"]["sha256"]
                    != prior["execution_sha256"]
                ):
                    return finish("changed_repair_input")
        except (ValueError, OSError, KeyError, TypeError):
            return finish("invalid_evidence")
        if time.monotonic() >= deadline:
            return finish("timeout")
        if error:
            return finish(error)
        # Rebuild every decision from verified bytes. A checkpoint contains no task output.
        record = {"run_id": run_id, "decision": digest(entry)}
        if replay:
            if state["runs"][i] != record:
                return finish("checkpoint_changed")
        elif checkpoint:
            state["runs"].append(record)
            with NamedTemporaryFile("w", dir=runner.runs_dir, delete=False) as handle:
                json.dump(dict(state, sha256=digest(state)), handle)
            Path(handle.name).replace(checkpoint)
        name, traits = entry["next"], entry["observed"]
        if name is None:
            return finish("terminal")
    return finish("max_stages")
