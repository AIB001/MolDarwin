"""Select a learned tool sequence before dispatch. Only the live task binds tools to argv."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from md_harness.bridges.review import OWNERS, digest, installed_snapshot
from md_harness.verifier.execution import CHECKS, delivery_contract


@lru_cache(maxsize=1)
def revision() -> str:
    root = Path(__file__).resolve().parents[1]
    files = (
        "dispatch/recipes.py",
        "dispatch/pillars.py",
        "dispatch/subagent_runner.py",
        "verifier/execution.py",
        "dispatch/sequence.py",
        "dispatch/decisions.py",
        "bridges/signals.py",
        "verifier/decisions.py",
        "rsi/advantage.py",
        "rsi/execution.py",
        "rsi/decisions.py",
        "dispatch/native.py",
        "dispatch/adaptation.py",
        "dispatch/table_tools.py",
        "dispatch/synthesis.py",
    )
    return digest([(root / path).read_text(encoding="utf-8") for path in files])


def symbol(key: str) -> str:
    if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", key):
        raise ValueError("Expected a short versioned interface, trait or tool name")
    return key


def symbols(values: list, limit: int = 8) -> list[str]:
    if not isinstance(values, list) or len(values) > limit:
        raise ValueError("Invalid execution vocabulary")
    if len({symbol(v) for v in values}) != len(values):
        raise ValueError("Duplicate execution symbol")
    return values


def rules(policy: dict, interface: str) -> list[dict]:
    """Keep the original single-rule representation and unpack only flat alternatives."""
    if interface not in policy:
        return []
    entry = policy[interface]
    if not isinstance(entry, dict) or not isinstance(entry.get("variants", []), list):
        raise ValueError("Invalid execution variants")
    head = entry.copy()
    tail = head.pop("variants", [])
    return [head, *tail]


def pack_rules(group: list[dict]) -> dict:
    """A broad fallback precedes its specializations in the snapshot and skill."""
    head, *tail = sorted(group, key=lambda r: (len(r["when"]), sorted(r["when"])))
    return head | {"variants": tail} if tail else head


def without_tools(policy: dict, revoked: set[str]) -> dict:
    """Project surviving validated rules without editing the original event."""
    return {
        key: pack_rules(kept)
        for key in policy
        if (
            kept := [
                r
                for r in rules(policy, key)
                if key.startswith("route-") or revoked.isdisjoint(r["steps"])
            ]
        )
    }


def policy_summary(policy: dict) -> dict:
    counts = {key: len(rules(policy, key)) for key in sorted(policy)}
    return {"interfaces": len(counts), "rules": sum(counts.values()), "by_interface": counts}


def check_policy(policy: dict) -> None:
    if not isinstance(policy, dict) or len(policy) > 32:
        raise ValueError("Invalid execution policy")
    seen = set()
    for key in policy:
        group = rules(policy, symbol(key))
        contexts = set()
        for rule in group:
            if not isinstance(rule, dict) or set(rule) != {
                "id",
                "revision",
                "when",
                "steps",
                "require",
                "support",
            }:
                raise ValueError("Invalid execution rule")
            if rule["revision"] != revision():
                raise ValueError("Execution or verifier implementation changed")
            if (
                not isinstance(rule["id"], str)
                or not re.fullmatch("[0-9a-f]{64}", rule["id"])
                or rule["id"] in seen
                or len(seen) >= 32
                or not symbols(rule["steps"], 4)
                or (key.startswith("route-") and len(rule["steps"]) != 1)
                or not set(symbols(rule["require"])) <= set(CHECKS)
                or type(rule["support"]) is not int
                or rule["support"] < 3
            ):
                raise ValueError("Invalid execution rule fields")
            seen.add(rule["id"])
            context = frozenset(symbols(rule["when"], 2))
            if context in contexts:
                raise ValueError("Duplicate execution context")
            contexts.add(context)
        for specific in group:
            for general in group:
                if set(general["when"]) < set(specific["when"]) and not (
                    set(general["require"]) <= set(specific["require"])
                ):
                    raise ValueError("Specialized execution rule drops required checks")


def resolve_rule(policy: dict, interface: str, traits: list) -> dict:
    """Prefer a strict specialization. Never guess between conflicting routes."""
    matching = [r for r in rules(policy, interface) if set(r["when"]) <= set(traits)]
    if not matching:
        return {}
    best = [
        r for r in matching if not any(set(r["when"]) < set(other["when"]) for other in matching)
    ]
    if any(r["steps"] != best[0]["steps"] or r["require"] != best[0]["require"] for r in best):
        raise ValueError("Ambiguous execution recipes for these traits")
    return min(best, key=lambda r: sorted(r["when"]))


def select_plan(owner: str, interface: str, traits: list, workspace: Path) -> dict:
    snapshot = installed_snapshot(owner, workspace)
    policy = snapshot.get("execution", {}).get(owner, {})
    check_policy(policy)
    return resolve_rule(policy, symbol(interface), traits)


def prepare(owner: str, workflow: dict, workspace: Path) -> dict:
    """Resolve a plan without executing anything. Fail before acquiring resources."""
    if (
        owner not in OWNERS
        or not isinstance(workflow, dict)
        or set(workflow)
        - {
            "task_id",
            "interface",
            "traits",
            "tools",
            "steps",
            "require",
            "outputs",
            "native_report",
            "prepare_table",
        }
    ):
        raise ValueError("Invalid execution workflow")
    task_id = workflow.get("task_id")
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("A workflow requires a stable task_id")
    if "interface" not in workflow:
        raise ValueError("A workflow requires interface, for example local-audit-v1")
    key = symbol(workflow.get("interface"))
    if key.startswith("route-"):
        raise ValueError("A route- interface is reserved for next-stage decisions")
    traits = sorted(symbols(workflow.get("traits", [])))
    contract = delivery_contract(workflow)
    if "prepare_table" in workflow:
        from md_harness.dispatch.adaptation import check_binding

        check_binding(workflow["prepare_table"])
    rule = select_plan(owner, key, traits, workspace)
    tools = workflow.get("tools", {})
    if not isinstance(tools, dict):
        raise ValueError("Expected local tool bindings")
    steps = symbols(workflow.get("steps", rule.get("steps", [])), 4)
    for step in steps:
        argv = tools.get(step)
        if isinstance(argv, dict) or re.fullmatch(r"table-[0-9a-f]{16}", step):
            from md_harness.dispatch.table_tools import resolve_tool

            resolve_tool(owner, step, argv, workspace)
            continue
        if (
            not isinstance(argv, list)
            or not argv
            or not all(isinstance(a, str) and a for a in argv)
        ):
            raise ValueError(f"Missing local tool binding for {step}")
    return {
        "schema": "md-execution/1",
        "revision": revision(),
        "owner": owner,
        "interface": key,
        "traits": traits,
        "task": digest(task_id.strip()),
        "steps": steps,
        "rule": rule.get("id"),
        "source": "explicit" if "steps" in workflow else "auto",
        "require": rule.get("require", []),
        **contract,
    }


def render_skill(snapshot: dict) -> str:
    lines = [
        "---",
        "name: execution-recipes",
        "description: Apply verified preparation steps to matching local task interfaces.",
        "---",
        "",
        "# Installed execution recipes",
        "",
        "Use the existing md-subagent task spec. Declare the versioned interface, input traits",
        "and trusted local tool bindings before dispatch. Omit steps for automatic selection.",
        "Each recipe runs in order before the original command. Stop on any failed step.",
        "A stricter matching context takes priority. Conflicting alternatives stop dispatch.",
        "Check the final trace with md-verifier verify-execution. Preserve all native gates.",
        "Declare mandatory checks in workflow.require and expected paths in workflow.outputs.",
        "Use workflow.prepare_table for optional reuse. Always retain the original command",
        "and handle the original MD_TABLE_INPUT if no MD_PREPARED_TABLE is available.",
        "",
    ]
    for owner, policy in sorted(snapshot.get("execution", {}).items()):
        for key in sorted(policy):
            for rule in rules(policy, key):
                when = " and ".join(rule["when"]) or "any input"
                steps = " then ".join(rule["steps"])
                checks = ", ".join(rule["require"]) or "default"
                action = (
                    f"chooses {steps} as the next stage"
                    if key.startswith("route-")
                    else f"runs {steps} before the task"
                )
                lines.append(f"- {owner} / {key} on {when} {action}. Checks are {checks}.")
    for owner, scopes in sorted(snapshot.get("decisions", {}).items()):
        for slot in scopes.values():
            for phase, policy in sorted(slot.items()):
                actions = ", ".join(sorted(policy["model"]["actions"]))
                features = ", ".join(policy["model"]["features"])
                lines.append(
                    f"- {owner} / {policy['interface']} / {policy['objective']} ({phase})"
                    f" evaluates {actions} using {features}. Use the declared decision.adaptive"
                    " contract, omit select and retain the fixed fallback. Shadow advice cannot"
                    " change the route. Keep grades outside the workspace."
                )
    for owner, tools in sorted(snapshot.get("tools", {}).items()):
        for name in sorted(tools):
            lines.append(
                f"- {owner} / {name} accepts an input file or previous artifact index"
                " and an output filename."
            )
    return "\n".join(lines) + "\n"
