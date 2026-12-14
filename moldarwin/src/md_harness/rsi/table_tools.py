"""Learn a bounded data transformation and replay it on untouched examples before release."""

from __future__ import annotations

import json
from pathlib import Path

from md_harness.bridges.review import OWNERS, digest, revision
from md_harness.dispatch import synthesis
from md_harness.dispatch.adaptation import adapt_tool
from md_harness.dispatch.synthesis import synthesize
from md_harness.dispatch.table_tools import read_table, tool_id, transform
from md_harness.rsi.episode import parse_episode_dict
from md_harness.rsi.transfer import _active, _append, _connect, _history


def load_examples(path: Path) -> list:
    """Read direct examples or harvest a pair of named artifacts from each successful episode."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if not isinstance(data, dict) or not isinstance(data.get("episodes"), list):
        raise ValueError("Expected verified table demonstrations or an episode export")
    from md_harness.dispatch.subagent_runner import _try_parse_json_stdout
    from md_harness.verifier.execution import evidence

    examples = []
    root = path.resolve().parent
    for row in data["episodes"]:
        ep = parse_episode_dict(row)
        trace_path = (root / ep.trace_path).resolve()
        if (
            not ep.passed
            or row.get("verified") is not True
            or not trace_path.is_relative_to(root)
            or not trace_path.is_file()
        ):
            raise ValueError("Expected a successful, verified offline episode with a local trace")
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        if not isinstance(trace, dict) or not isinstance(trace.get("execution"), dict):
            raise ValueError("Expected a task trace with execution evidence")
        rec = trace["execution"].copy()
        if (
            rec.pop("sha256", None) != digest(rec)
            or rec.get("task") != digest(ep.task_id)
            or rec.get("owner") not in OWNERS
            or rec["owner"] != trace.get("role")
            or rec.get("run") != digest(trace.get("run_id"))
            or not isinstance(trace.get("stdout"), str)
            or trace.get("status") != "ok"
            or trace.get("exit_code") != 0
            or rec.get("raw_ok") is not True
        ):
            raise ValueError("Invalid demonstration trace")
        workspace = trace_path.parent / "workspace"
        if workspace.resolve() != workspace:
            raise ValueError("Demonstration workspace must stay inside its export")
        output = _try_parse_json_stdout(trace["stdout"])
        facts, errors, files = evidence(output, workspace)
        if (
            errors
            or "artifact" not in facts
            or rec.get("output") != digest([trace["stdout"], files])
        ):
            raise ValueError("Demonstration artifacts failed verification")
        example = {
            "verified": True,
            "owner": rec["owner"],
            "task_id": ep.task_id,
            "split": row.get("split"),
        }
        for key in ("input", "output"):
            matches = [
                a
                for a in output["artifacts"]
                if isinstance(a, dict) and a.get("kind") == f"table_{key}"
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected one table_{key} artifact")
            example[key] = read_table(workspace / matches[0]["path"])
        examples.append(example)
    return examples


def _examples(conn, scope, rows, split):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected table examples")
    examples = []
    owner = scope.removeprefix("tool:")
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.get("split") != split
            or row.get("verified") is not True
            or row.get("owner", owner) != owner
            or not isinstance(row.get("task_id"), str)
            or not row["task_id"].strip()
            or not all(isinstance(row.get(k), list) and row[k] for k in ("input", "output"))
        ):
            raise ValueError(f"Expected a verified {split} example from this owner")
        # Repacking rows in a different batch must not cross the validation boundary.
        records = sorted(map(digest, row["input"]))
        fingerprints = [
            digest(["task", row["task_id"].strip()]),
            digest(records),
        ]
        if split != "feedback":
            fingerprints.extend(digest(["record", key]) for key in sorted(set(records)))
        for key in fingerprints:
            if not conn.execute(
                "INSERT OR IGNORE INTO samples VALUES (?,?,?)", (scope, key, split)
            ).rowcount:
                raise ValueError("Reused table input or task")
        examples.append({k: row[k] for k in ("input", "output")})
    return examples


def _observe(examples, active, events):
    """Intersect legal derivations across independent dev tasks without storing the tables."""
    if any(len(e["input"]) != len(e["output"]) for e in examples):
        raise ValueError("Expected one output per input row")
    inputs = [r for e in examples for r in e["input"]]
    outputs = [r for e in examples for r in e["output"]]
    names = synthesis._schema(inputs)
    fields = synthesis._schema(outputs)
    shape = [{k: type(v).__name__ for k, v in row.items()} for row in (inputs[0], outputs[0])]
    gap = digest([revision(synthesis), shape])
    match = adapt_tool(active, inputs, fields)
    if match:
        # A contradictory demonstration needs confirmed feedback from the actual execution.
        ok = digest(synthesis.apply_tool(match[1], inputs)) == digest(outputs)
        return {"action": "covered" if ok else "conflict", "tool": match[0], "gap": gap}
    prior = next((e for e in reversed(events) if e.get("gap") == gap and "choices" in e), {})
    # Identity examples constrain the program but are not evidence of an unmet need.
    needed = sum(digest(e["input"]) != digest(e["output"]) for e in examples)
    pool = prior.get("choices", {})
    support = prior.get("support", 0) + needed
    choices, constants, columns = {}, {}, {}
    # Keep longer derivations until disambiguated. A later task may need an extra operation.
    options = [(source, ops) for ops in synthesis._OPS for source in names]
    for field in fields:
        target = [r[field] for r in outputs]
        first = digest(target[0])
        if len(set(target)) == 1 and (not prior or prior["constants"].get(field) == first):
            constants[field] = first
        matches = []
        for index in pool.get(field, range(len(options))):
            source, ops = options[index]
            try:
                values = [synthesis._transform(row[source], ops) for row in inputs]
            except ValueError:
                continue
            if type(values[0]) is type(target[0]) and values == target:
                matches.append(index)
        choices[field] = matches
        if matches:
            source, ops = options[matches[0]]
            if len(matches) == 1 or len(options[matches[1]][1]) > len(ops):
                columns[field] = {"source": source, "ops": list(ops)}

    state = {"gap": gap, "support": support, "choices": choices, "constants": constants}
    if not all(choices.values()):
        return dict(state, action="conflict")
    if not support:
        return dict(state, action="covered")
    if support < 3 or constants or len(columns) != len(fields):
        return dict(state, action="accumulate")
    program = {"schema": synthesis.SCHEMA, "input_fields": names, "columns": columns}
    name = tool_id(program)
    if _unavailable(name, active, events):
        return dict(state, action="blocked", tool=name)
    return dict(state, action="propose", program=program, tool=name)


def _unavailable(name, active, events):
    return name in active or any(
        e.get("tool") == name and e["action"] in {"reject", "auto_rollback", "rollback"}
        for e in events
    )


def _pending(events, event_id):
    """An observation for an unrelated gap cannot consume a frozen candidate."""
    for index, event in enumerate(reversed(events)):
        if event["id"] == event_id and event["action"] == "propose":
            if index == 0 or (
                "gap" in event
                and all(
                    "gap" in later and later["gap"] != event["gap"] for later in events[-index:]
                )
            ):
                return event
            break
    raise ValueError("Stale or consumed tool proposal")


def manage(bank, owner, action, rows=None, event_id=None):
    if owner not in OWNERS:
        raise ValueError("Unknown tool owner")
    scope = f"tool:{owner}"
    with _connect(bank, create=action in ("observe", "propose"), write=action != "history") as conn:
        events = _history(conn, scope)
        active = _active(events) or {}
        if action == "history":
            return {"events": events}
        if action == "rollback":
            release = next(
                (e for e in events if e["id"] == event_id and e["action"] == "admit"), None
            )
            if not release or release["tool"] not in active:
                raise ValueError("Rollback requires an active tool admission ID")
            name = release["tool"]
            return _append(
                conn,
                scope,
                events,
                action=action,
                tool=name,
                reverted=event_id,
                active={k: v for k, v in active.items() if k != name},
            )
        split = {
            "observe": "dev",
            "propose": "dev",
            "validate": "validation",
            "feedback": "feedback",
        }[action]
        examples = _examples(conn, scope, rows, split)
        meta = {"n": len(rows), "evidence_sha256": digest(rows)}
        if action == "observe":
            record = _observe(examples, active, events)
            return _append(conn, scope, events, active=active, **record, **meta)
        if action != "feedback" and len(examples) < 3:
            raise ValueError("Use at least three independent tasks per split")
        if action == "propose":
            program = synthesize(examples)
            name = tool_id(program)
            if _unavailable(name, active, events):
                raise ValueError("This program is already active or retired")
            return _append(
                conn,
                scope,
                events,
                action=action,
                tool=name,
                program=program,
                active=active,
                **meta,
            )
        if action == "validate":
            proposal = _pending(events, event_id)
            name, program = proposal["tool"], proposal["program"]
        else:
            name = event_id
            if name not in active:
                raise ValueError("Expected an active tool ID for feedback")
            program = active[name]
        if name != tool_id(program):
            raise ValueError("Interpreter changed after proposal")
        failures = []
        for row, example in zip(rows, examples, strict=True):
            try:
                result, receipt = transform(owner, name, program, example["input"])
            except ValueError:
                if action == "feedback":
                    raise
                failures.append(digest(example["input"]))
                continue
            if action == "feedback" and digest(row.get("receipt")) != digest(receipt):
                raise ValueError("Feedback requires the original tool receipt")
            if digest(result) != digest(example["output"]):
                failures.append(digest(example["input"]))
        updated = active.copy()
        if action == "feedback":
            verdict = "auto_rollback" if failures else "retain"
            if failures:
                del updated[name]
        else:
            verdict = "reject" if failures else "admit"
            if not failures:
                updated[name] = program
        return _append(
            conn,
            scope,
            events,
            action=verdict,
            tool=name,
            reference=event_id,
            active=updated,
            errors=len(failures),
            counterexamples=failures,
            **meta,
        )
