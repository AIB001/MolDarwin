"""Assess independently scored outcomes only after delivery contracts pass."""

from __future__ import annotations

import re
from collections import defaultdict
from statistics import fmean

from md_harness.bridges.review import digest
from md_harness.dispatch.decisions import unit
from md_harness.dispatch.recipes import symbol, symbols
from md_harness.rsi.execution import read_execution
from md_harness.rsi.ratchet import exact_mcnemar_pvalue


def fingerprint(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("Expected a SHA-256 digest")
    return value


def _delivered(side, owner):
    if not isinstance(side, dict) or set(side) != {"execution", "quality"}:
        raise ValueError("Each decision needs an execution and an independent quality score")
    # Zero utility is a valid scientific observation, never a failed checksum.
    record = read_execution(side["execution"], owner)
    if (
        not record["raw_ok"]
        or not record["interface"].startswith("route-")
        or record["rule"] is not None
        or record["require"]
        or "structured" not in record["facts"]
        or not isinstance(record.get("adaptive"), dict)
    ):
        raise ValueError("Expected a successful outcome-scored sequence")
    return record, unit(side["quality"])


def verify_panel(row, owner, split):
    """Consume a trusted evaluator panel. Only one decision may differ between arms."""
    if (
        not isinstance(row, dict)
        or row.get("verified") is not True
        or row.get("split") != split
        or not isinstance(row.get("group"), str)
        or not row["group"].strip()
    ):
        raise ValueError("Expected a verified decision panel with an independent group")
    base, quality = _delivered(row.get("baseline"), owner)
    info = base["adaptive"]
    if set(info) != {
        "scope",
        "family",
        "objective",
        "costs",
        "state",
        "complete",
        "budget",
        "eligible",
        "cost",
        "choice",
        "scores",
        "live",
        "shadow",
        "trial",
    }:
        raise ValueError("Malformed adaptive decision evidence")
    scope = fingerprint(info.get("scope"))
    state = info.get("state")
    costs = info.get("eligible")
    if (
        base["steps"]
        or info.get("cost") != 0
        or info.get("complete") is not True
        or not isinstance(state, dict)
        or not state
        or not isinstance(costs, dict)
    ):
        raise ValueError("Expected a fixed comparator and complete pre-decision state")
    if digest([fingerprint(info["family"]), symbol(info["objective"])]) != scope:
        raise ValueError("Inconsistent decision scope")
    if not isinstance(info["costs"], dict) or not info["costs"]:
        raise ValueError("Missing action costs")
    symbols(list(info["costs"]))
    for value in info["costs"].values():
        unit(value)
    symbols(list(state), 32)
    symbols(list(costs))
    for value in state.values():
        unit(value)
    budget = unit(info["budget"])
    for name, cost in costs.items():
        if unit(cost) > budget or info["costs"].get(name) != cost:
            raise ValueError("Invalid action budget")
    outcomes = {None: quality}
    runs = [base["run"]]
    fixed = ("owner", "task", "invocation", "interface", "traits", "base_require", "revision")
    arms = row.get("alternatives")
    if not isinstance(arms, list) or len(arms) > len(costs):
        raise ValueError("Expected a bounded list of observed alternatives")
    auto = [None] if base["source"] == "auto" else []
    for arm in arms:
        other, score = _delivered(arm, owner)
        if not other["steps"] or any(base[k] != other[k] for k in fixed):
            raise ValueError("Mismatched decision comparison")
        action = other["steps"][0]
        if (
            action in outcomes
            or action not in costs
            or other["adaptive"] != dict(info, cost=costs[action])
        ):
            raise ValueError("Changed inputs, duplicate action or invalid cost")
        if other["source"] == "auto":
            auto.append(action)
        outcomes[action] = score
        runs.append(other["run"])
    if len(runs) != len(set(runs)) or auto != [info.get("choice")]:
        raise ValueError("Expected the real automatic choice and distinct runs")
    return {
        "scope": scope,
        "interface": base["interface"],
        "task": base["task"],
        "runs": runs,
        "group": digest(row["group"].strip()),
        "info": info,
        "quality": outcomes,
    }


def compare_groups(pairs):
    """One vote per independent group. Preserve both effect size and direction."""
    blocks = defaultdict(list)
    for key, value in pairs:
        blocks[key].append(value)
    effects = [fmean(values) for values in blocks.values()]
    wins = sum(v > 1e-12 for v in effects)
    losses = sum(v < -1e-12 for v in effects)
    return {
        "groups": len(blocks),
        "wins": wins,
        "losses": losses,
        "mean_net_gain": fmean(effects) if effects else 0.0,
        "p_value": exact_mcnemar_pvalue(losses, wins),
    }
