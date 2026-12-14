"""Bounded observation and choice for opt-in, outcome-scored sequence decisions."""

from __future__ import annotations

import json
from pathlib import Path

from md_harness.bridges.review import digest, installed_snapshot

from .recipes import symbol, symbols


def unit(value):
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("Expected a finite number in [0, 1]")
    return float(value)


def contract(stage):
    request = stage["decision"]
    config = request["adaptive"]
    if not isinstance(config, dict) or set(config) - {"objective", "features", "costs", "ranking"}:
        raise ValueError("Invalid adaptive decision contract")
    objective = symbol(config.get("objective"))
    features = symbols(config.get("features", []), 32)
    ranking = symbols(config.get("ranking", []), 9)
    choices = symbols(request["choices"])
    fallback = stage["fallback"]
    costs = config.get("costs", {})
    if not isinstance(costs, dict) or not costs.keys() <= set(choices):
        raise ValueError("Unknown action cost")
    if not features and not ranking:
        raise ValueError("Adaptive decisions need declared evidence")
    if ranking and (
        len(ranking) < 2 or ranking[0] != fallback or not set(ranking[1:]) <= set(choices)
    ):
        raise ValueError("Name the fallback first and list at least one other ranking")
    if (
        any(k.startswith("rank_") for k in features)
        or len(features) + 2 * len(ranking) + int(bool(ranking)) > 32
    ):
        raise ValueError("Invalid adaptive features or reserved rank_ namespace")
    return {
        "objective": objective,
        "interface": request["interface"],
        "fallback": fallback,
        "features": sorted(features),
        "ranking": ranking,
        "costs": {name: unit(costs.get(name, 0)) for name in choices},
        "requires": {name: sorted(request.get("requires", {}).get(name, [])) for name in choices},
    }


def ranking_signals(predictions, names):
    """Normalize per-method separation and disagreement without reading any outcomes."""
    if not isinstance(predictions, dict) or set(predictions) != set(names):
        raise ValueError("Expected declared predictions")
    scores = [predictions[name] for name in names]
    winners = []
    spreads = []
    state = {}
    for index, values in enumerate(scores):
        if (
            not isinstance(values, list)
            or not 2 <= len(values) <= 10000
            or len(values) != len(scores[0])
        ):
            raise ValueError("Expected aligned candidate lists")
        if not all(type(v) in (int, float) and abs(v) <= 1e100 for v in values):
            raise ValueError("Invalid pre-decision scores")
        top, second = sorted(values, reverse=True)[:2]
        spread = top - min(values)
        winners.append(values.index(top))
        spreads.append(spread)
        state[f"rank_margin_{index}"] = (top - second) / spread if spread else 0.0
    state["rank_agreement"] = max(winners.count(w) for w in winners) / len(names)
    for index, winner in enumerate(winners):
        # Opportunity cost of choosing each method's leader under the default ranking.
        state[f"rank_gap_{index}"] = (
            (scores[0][winners[0]] - scores[0][winner]) / spreads[0] if spreads[0] else 0.0
        )
    return state


def _signals(stage, task, entry, output, paths, config):
    if "review" in entry:
        from md_harness.bridges.signals import report_signals

        if config["ranking"]:
            raise ValueError("Native decisions accept only owner measurements")
        name = task.workflow.get("native_report")
        path = (
            Path(entry["trace_path"]).parent / "workspace" / name
            if name
            else Path(paths[stage["native_report"]])
        )
        report = json.loads(path.read_text(encoding="utf-8"))
        if digest(report) != entry["review"]["report_sha256"]:
            raise ValueError("Changed native evidence")
        signals = report_signals(task.role, report)
    else:
        signals = output.get("signals", {})
    if not isinstance(signals, dict):
        raise ValueError("Invalid decision signals")
    state = {k: unit(signals[k]) for k in config["features"] if k in signals}
    if config["ranking"]:
        state.update(ranking_signals(output.get("predictions"), config["ranking"]))
    return state


def recommend(policy, state, eligible):
    """A positive predicted quality lift must also cover the declared extra cost."""
    if not policy or not state:
        return None, {}
    from md_harness.rsi.advantage import estimate

    scores = {}
    for action, cost in sorted(eligible.items()):
        result = estimate(policy["model"], state, action)
        if result is not None:
            scores[action] = dict(result, net=result["gain"] - cost)
    best = max(scores, key=lambda a: scores[a]["net"], default=None)
    return (best if best and scores[best]["net"] > 0 else None), scores


def choose(stage, task, entry, output, paths, budget, binding):
    from md_harness.rsi.decisions import check_release

    config = contract(stage)
    state = _signals(stage, task, entry, output, paths, config)
    complete = all(k in state for k in config["features"])
    native = entry.get("review", {}).get("revision")
    if native:
        from importlib import import_module

        from md_harness.bridges.review import revision

        native = [native, revision(import_module(f"{task.role}.evidence_signals"))]
    objective = config.pop("objective")
    family = digest([config, native, binding])
    key = digest([family, objective])
    installed = (
        installed_snapshot(task.role, Path.cwd())
        .get("decisions", {})
        .get(task.role, {})
        .get(key, {})
    )
    eligible = {
        k: v
        for k, v in config["costs"].items()
        if v <= budget and set(config["requires"][k]) <= set(entry["observed"])
    }
    live = installed.get("live")
    shadow = installed.get("shadow")
    for policy in (live, shadow):
        if policy is not None:
            check_release(policy, key)
    picked, scores = recommend(live, state if complete else {}, eligible)
    trial, _ = recommend(shadow, state if complete else {}, eligible)
    request = stage["decision"]
    selected = request.get("select", picked or config["fallback"])
    if selected != config["fallback"] and selected not in eligible:
        raise ValueError("Action is unavailable or exceeds the remaining budget")
    detail = {
        "scope": key,
        "family": family,
        "objective": objective,
        "costs": config["costs"],
        "state": state,
        "complete": complete,
        "budget": budget,
        "eligible": eligible,
        "cost": eligible.get(selected, 0.0),
        "choice": picked,
        "scores": scores,
        "live": live["id"] if live else None,
        "shadow": shadow["id"] if shadow else None,
        "trial": trial,
    }
    return ([] if selected == config["fallback"] else [selected]), detail
