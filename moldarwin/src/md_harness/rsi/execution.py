"""Distill observed preparation sequences from independently judged paired task traces."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from itertools import chain, combinations
from pathlib import Path

from md_harness.bridges.review import OWNERS, digest
from md_harness.dispatch.recipes import (
    check_policy,
    pack_rules,
    policy_summary,
    resolve_rule,
    revision,
    rules,
    symbol,
    symbols,
    without_tools,
)
from md_harness.rsi.episode import parse_episode_dict
from md_harness.rsi.ratchet import exact_mcnemar_pvalue
from md_harness.rsi.transfer import _active, _append, _connect, _history, retired_tools
from md_harness.verifier.execution import CHECKS


def load_pairs(path: Path) -> list:
    """Accept explicit pairs or group independently labeled episodes by their stable task ID."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if not isinstance(data, dict) or not isinstance(data.get("episodes"), list):
        raise ValueError("Expected pairs or an episode export")
    pairs = {}
    root = path.resolve().parent
    for row in data["episodes"]:
        episode = parse_episode_dict(row)
        split = row.get("split")
        if row.get("verified") is not True or not episode.trace_path:
            raise ValueError("Only verified episodes with local traces can be distilled")
        trace_path = (root / episode.trace_path).resolve()
        if not trace_path.is_relative_to(root) or not trace_path.is_file():
            raise ValueError("Expected a trace inside the episode export")
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        if not isinstance(trace, dict) or not isinstance(trace.get("run_id"), str):
            raise ValueError("Missing execution trace or run ID")
        rec = trace.get("execution")
        owner = trace.get("role")
        if trace.get("schema") == "md-sequence/1" and "decisions" in trace:
            decisions = trace["decisions"]
            if not isinstance(decisions, list) or not all(isinstance(d, dict) for d in decisions):
                raise ValueError("Invalid sequence decisions")
            matches = [d for d in decisions if d.get("task") == digest(episode.task_id)]
            if len(matches) != 1:
                raise ValueError("Expected exactly one matching sequence decision")
            if len(decisions) == 1 and rec is not None and rec != matches[0]:
                raise ValueError("Conflicting sequence execution aliases")
            rec = matches[0]
            if len(decisions) != 1 or owner is None:
                owner = rec.get("owner")
            if "transitions" in trace and rec.get("output") != digest(trace["transitions"]):
                raise ValueError("Sequence execution output digest mismatch")
        if (
            not isinstance(rec, dict)
            or rec.get("task") != digest(episode.task_id)
            or rec.get("run") != digest(trace.get("run_id"))
            or owner not in OWNERS
            or rec.get("owner") != owner
        ):
            raise ValueError("Episode does not match an execution-enabled trace")
        side_record = {"passed": episode.passed, "execution": rec}
        _read(side_record, owner)
        pair = pairs.setdefault(episode.task_id, {"verified": True, "split": split})
        candidate = (rec.get("source") == "auto") == (split == "feedback")
        side = "candidate" if candidate else "baseline"
        if pair["split"] != split or side in pair:
            raise ValueError("Ambiguous episode pair")
        pair[side] = side_record
    return list(pairs.values())


def _read(side: dict, owner: str) -> dict:
    if not isinstance(side, dict) or type(side.get("passed")) is not bool:
        raise ValueError("Each outcome requires an independent boolean passed label")
    rec = read_execution(side.get("execution"), owner)
    if side["passed"] and not rec["raw_ok"]:
        raise ValueError("Execution contradicts the base contract")
    return dict(rec, passed=side["passed"])


def read_execution(rec: dict, owner: str) -> dict:
    """Validate an execution record without inferring the task outcome."""
    if not isinstance(rec, dict):
        raise ValueError("Missing execution record")
    rec = rec.copy()
    if rec.pop("sha256", None) != digest(rec) or rec.get("schema") != "md-execution/1":
        raise ValueError("Invalid execution record digest")
    if rec.get("owner") != owner or rec.get("revision") != revision():
        raise ValueError("Owner or execution revision mismatch")
    if rec.get("ineligible", False) is not False:
        raise ValueError("Ineligible execution record")
    rec["base_require"] = sorted(symbols(rec.get("base_require", [])))
    if not set(rec["base_require"]) <= set(CHECKS):
        raise ValueError("Unknown base execution check")
    if "rule" not in rec or not set(symbols(rec.get("require"))) <= set(CHECKS):
        raise ValueError("Missing execution policy")
    for key in ("run", "task", "invocation", "output"):
        if not isinstance(rec.get(key), str) or not re.fullmatch("[0-9a-f]{64}", rec[key]):
            raise ValueError("Missing execution identity")
    seconds = rec.get("seconds")
    if (
        type(seconds) not in (int, float)
        or not math.isfinite(seconds)
        or seconds <= 0
        or type(rec.get("raw_ok")) is not bool
        or rec.get("source") not in ("auto", "explicit")
        or not set(symbols(rec.get("facts"))) <= set(CHECKS)
    ):
        raise ValueError("Invalid execution outcome")
    if rec["raw_ok"] and not set(rec["base_require"]) <= set(rec["facts"]):
        raise ValueError("Execution contradicts the base contract")
    symbol(rec.get("interface"))
    symbols(rec.get("traits"))
    symbols(rec.get("steps"), 1 if rec["interface"].startswith("route-") else 4)
    return rec


def _pairs(conn, scope, rows, split, active):
    """Consume task and run identities once. Never serialize argv, paths, stdout or task IDs."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected adjudicated execution pairs")
    pairs = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.get("verified") is not True
            or row.get("split") != split
        ):
            raise ValueError(f"Expected verified {split} execution pairs")
        a, b = (_read(row.get(k), scope.split(":")[1]) for k in ("baseline", "candidate"))
        if "adaptive" in a or "adaptive" in b:
            raise ValueError("Use the outcome-scored decision stream for adaptive routes")
        paired = ("task", "invocation", "interface", "traits", "rule", "require", "base_require")
        if any(a[k] != b[k] for k in paired) or any(
            a.get(k) != b.get(k) for k in ("outputs", "native_report", "table")
        ):
            raise ValueError("Mismatched execution pair")
        key = a["interface"]
        incumbent = resolve_rule(active, key, a["traits"])
        if a["rule"] != incumbent.get("id") or a["require"] != incumbent.get("require", []):
            raise ValueError("Stale execution pair")
        if split == "feedback":
            if (
                not incumbent
                or a["source"] != "explicit"
                or b["source"] != "auto"
                or b["steps"] != incumbent["steps"]
            ):
                raise ValueError("Expected a deployed recipe for feedback")
        elif (
            a["source"] != "auto"
            or a["steps"] != incumbent.get("steps", [])
            or b["source"] != "explicit"
        ):
            raise ValueError("Expected the incumbent and an observed alternative")
        if not b["steps"] or a["steps"] == b["steps"]:
            raise ValueError("Expected a distinct, nonempty tool sequence")
        for token in ["task/" + a["task"], "run/" + a["run"], "run/" + b["run"]]:
            if not conn.execute(
                "INSERT OR IGNORE INTO samples VALUES (?,?,?)", (scope, token, split)
            ).rowcount:
                raise ValueError("Reused execution task or run")
        pair = {
            "interface": key,
            "traits": a["traits"],
            "parent": a["rule"],
            "base_require": a["base_require"],
            "baseline": a["steps"],
            "steps": b["steps"],
        }
        for name, record in (("before", a), ("after", b)):
            pair[name] = {k: record[k] for k in ("passed", "raw_ok", "facts", "seconds")}
        pairs.append(pair)
    return pairs


def _matches(pair, rule):
    return (
        pair["interface"] == rule["interface"]
        and pair["steps"] == rule["steps"]
        and set(rule["when"]) <= set(pair["traits"])
    )


def _accepted(item, require):
    return item["raw_ok"] and set(require) <= set(item["facts"])


def _score(pairs, previous, checks):
    gains = losses = saves = slower = fixed = false_blocks = false_passes = 0
    before = after = 0.0
    for pair in pairs:
        a, b = pair["before"], pair["after"]
        # Independent outcomes are the target. Blocking a bad output never earns a task win.
        left, right = a["passed"], b["passed"] and _accepted(b, checks)
        false_passes += not b["passed"] and _accepted(b, checks)
        gains += right and not left
        losses += left and not right
        before += a["seconds"]
        after += b["seconds"]
        saves += left and right and b["seconds"] < a["seconds"]
        slower += b["seconds"] > a["seconds"]
        fixed_bad = False
        for item in (a, b):
            if _accepted(item, previous) and not _accepted(item, checks):
                false_blocks += item["passed"]
                fixed_bad |= not item["passed"]
        fixed += fixed_bad
    cost_win = not gains and not losses and not slower and saves == len(pairs)
    return {
        "gains": gains,
        "losses": losses,
        "cost_ratio": after / before,
        "p_value": exact_mcnemar_pvalue(losses, saves if cost_win else gains),
        "cost_win": cost_win,
        "fixed_false_passes": fixed,
        "false_blocks": false_blocks,
        "candidate_false_passes": false_passes,
    }


def _winning_contexts(pairs, checks, cost_win):
    """Neutral examples cannot supply evidence for generalizing a successful change."""
    return Counter(
        tuple(sorted(p["traits"]))
        for p in pairs
        if cost_win
        or (not p["before"]["passed"] and p["after"]["passed"] and _accepted(p["after"], checks))
    )


def _shared(contexts, when):
    """A second incidental trait common to every win still confounds the proposed scope."""
    return bool(when) and len(contexts) >= 2 and set.intersection(*map(set, contexts)) == set(when)


def _mine(pairs, active, blocked, history=(), admissions=()):
    """Find shared conditions in fresh and historical development evidence only."""
    choices = {}
    lineage = {e["proposal"]: e for e in admissions}
    live = {r["id"]: r for key in active for r in rules(active, key)}
    for index, pair in enumerate(chain(pairs, history)):
        key = pair["interface"]
        try:
            parent = resolve_rule(active, key, pair["traits"])
        except ValueError:
            # Old evidence may now match two competing recipes.
            continue
        inherited = []
        if pair["parent"] != parent.get("id"):
            # An admitted narrow rule shadows its original examples. Borrow only
            # observations of the same change against the same still-live comparator.
            source = lineage.get(parent.get("id"))
            if (
                index < len(pairs)
                or not source
                or parent["steps"] != pair["steps"]
                or source["rule_parent"] != pair["parent"]
                or source.get("base_require", []) != pair.get("base_require", [])
                or (pair["parent"] is not None and pair["parent"] not in live)
            ):
                continue
            inherited = parent["require"]
            parent = live.get(pair["parent"], {})
        required = set(parent.get("when", []))
        extra = sorted(set(pair["traits"]) - required)
        for n in range(3 - len(required)):
            for traits in combinations(extra, n):
                when = sorted(required.union(traits))
                shape = {k: pair[k] for k in ("interface", "parent", "steps")} | {
                    "when": when,
                    "base_require": pair.get("base_require", []),
                }
                # History can reinforce a new observation, never re-nominate a stale plan alone.
                identity = digest(shape)
                if index < len(pairs) or identity in choices:
                    _, _, group, checks = choices.setdefault(
                        identity, (shape, parent.get("require", []), [], set())
                    )
                    group.append(pair)
                    checks.update(inherited)
    best = None
    for identity, (shape, prev, group, inherited) in choices.items():
        # A failed sequence stays blocked in its observed context even after its parent changes.
        if len(group) < 3 or any(_matches(case, shape) for case in blocked):
            continue
        metrics = _score(group, prev, prev)
        support = len(group) if metrics["cost_win"] else metrics["gains"]
        if support < 3 or metrics["losses"]:
            continue
        # Add at most one check. It must explain recurring false passes without blocking a success.
        require, fixed = prev, 0
        for check in CHECKS:
            if check in prev:
                continue
            trial = sorted([*prev, check])
            audit = _score(group, prev, trial)
            if not audit["false_blocks"] and audit["fixed_false_passes"] > max(2, fixed):
                require, fixed = trial, audit["fixed_false_passes"]
        if not inherited <= set(require) or _score(group, prev, require)["candidate_false_passes"]:
            continue
        contexts = _winning_contexts(group, require, metrics["cost_win"])
        generalized = contexts[tuple(shape["when"])] < 3
        # Unrelated examples never justify removing every condition.
        if generalized and not _shared(contexts, shape["when"]):
            continue
        # A new fallback cannot silently weaken a check or add untested checks to a child.
        if any(
            set(shape["when"]) < set(r["when"]) and not set(require) <= set(r["require"])
            for r in rules(active, shape["interface"])
        ):
            continue
        rank = (
            -support,
            -len(contexts),
            -len(shape["when"]),
            len(shape["steps"]),
            metrics["cost_ratio"],
            identity,
        )
        if best is None or rank < best[0]:
            best = (
                rank,
                shape
                | {
                    "require": require,
                    "support": support,
                    "shape": identity,
                    "generalized": generalized,
                    "contexts": len(contexts),
                },
            )
    return best[1] if best else None


def _combine(active, key, candidate):
    """Replace one context. Fold equivalent specializations only when no rival can win."""
    context = set(candidate["when"])
    group = [r for r in rules(active, key) if set(r["when"]) != context]
    # Replay may uncover an old specialization predating a stricter validated fallback.
    group = [
        r
        for r in group
        if not (context < set(r["when"]) and set(r["require"]) < set(candidate["require"]))
    ]
    if all(
        r["steps"] == candidate["steps"] and r["require"] == candidate["require"] for r in group
    ):
        group = [r for r in group if not context < set(r["when"])]
    return active | {key: pack_rules([*group, candidate])}


def _retire(events, bad, revoked, blocked=()):
    """Replay independent admissions, excluding failures and rules validated on them."""
    retired = set()
    for event in events:
        reverted = event.get("reverted", [])
        retired.update([reverted] if isinstance(reverted, str) else reverted)
    active, reverted = {}, []
    for event in events:
        if event["action"] != "admit" or event["id"] in retired:
            continue
        key = event["interface"]
        rule = next(r for r in rules(event["active"], key) if r["id"] == event["proposal"])
        if (
            rule["id"] in bad
            or event["rule_parent"] in bad
            or any(_matches(case, rule | {"interface": key}) for case in blocked)
        ):
            bad.add(rule["id"])
            reverted.append(event["id"])
        else:
            active = _combine(active, key, rule)
    active = without_tools(active, revoked)
    check_policy(active)
    return active, reverted[::-1]


def manage(bank: Path, owner: str, action: str, rows=None, event_id=None, max_cost_ratio=None):
    """Use a separate stream in the existing transaction and hash chain."""
    if owner not in OWNERS:
        raise ValueError("Unknown execution owner")
    scope = f"execution:{owner}"
    with _connect(bank, create=action == "propose", write=action != "history") as conn:
        events = _history(conn, scope)
        revoked = retired_tools(conn, owner)
        active = without_tools(_active(events) or {}, revoked)
        if action == "history":
            return {"events": events, "summary": policy_summary(active)}
        last = events[-1] if events else {}
        if action == "rollback":
            live = {r["id"] for key in active for r in rules(active, key)}
            latest = next(
                (
                    e
                    for e in reversed(events)
                    if e.get("proposal") in live and e["action"] == "admit"
                ),
                None,
            )
            if not latest or latest["id"] != event_id:
                raise ValueError("Rollback requires the active admission ID")
            previous = without_tools(latest["previous"], revoked)
            if latest["active"] != active:
                previous, _ = _retire(events, {latest["proposal"]}, revoked)
            return _append(conn, scope, events, action=action, active=previous, reverted=event_id)
        check_policy(active)
        if action == "validate" and (
            last.get("action") != "propose"
            or last["id"] != event_id
            or last["revision"] != revision()
        ):
            raise ValueError("Stale or consumed execution proposal")
        split = {"propose": "dev", "validate": "validation", "feedback": "feedback"}[action]
        pairs = _pairs(conn, scope, rows, split, active)
        if any(
            not p["interface"].startswith("route-")
            and not revoked.isdisjoint(p["steps"] + p["baseline"])
            for p in pairs
        ):
            raise ValueError("Execution pair references a retired tool")
        meta = {"revision": revision(), "n": len(pairs), "evidence_sha256": digest(rows)}
        if action == "propose":
            if max_cost_ratio is not None and (
                not math.isfinite(max_cost_ratio) or max_cost_ratio <= 0
            ):
                raise ValueError("Invalid cost ceiling")
            history = [e for e in events if e.get("revision") == revision()]
            pool = [p for e in history for p in e.get("cases", [])]
            blocked = [case for e in history for case in e.get("blocked", [])]
            recipe = _mine(
                pairs, active, blocked, pool, (e for e in history if e["action"] == "admit")
            )
            return _append(
                conn,
                scope,
                events,
                action="propose" if recipe else "accumulate",
                active=active,
                cases=pairs,
                recipe=recipe,
                max_cost_ratio=max_cost_ratio,
                **meta,
            )
        if action == "feedback":
            bad = set()
            blocked, reverted = [], []
            admissions = {e["proposal"]: e for e in events if e["action"] == "admit"}
            for pair in pairs:
                key = pair["interface"]
                rule = resolve_rule(active, key, pair["traits"])
                admission = admissions[rule["id"]]
                prior = resolve_rule(
                    without_tools(admission["previous"], revoked), key, rule["when"]
                )
                if pair["baseline"] != prior.get("steps", []):
                    raise ValueError("Feedback must compare the deployed recipe with its parent")
                a, b = pair["before"], pair["after"]
                if (a["passed"] and not b["passed"]) or _accepted(b, rule["require"]) != b[
                    "passed"
                ]:
                    bad.add(rule["id"])
                    blocked.append(
                        {
                            "interface": pair["interface"],
                            "steps": pair["steps"],
                            "traits": pair["traits"],
                            "parent": prior.get("id"),
                        }
                    )
            if bad:
                active, reverted = _retire(events, bad, revoked, blocked)
            return _append(
                conn,
                scope,
                events,
                action="auto_rollback" if reverted else "retain",
                active=active,
                blocked=blocked,
                reverted=reverted,
                **meta,
            )

        recipe = last["recipe"]
        if not all(
            _matches(pair, recipe)
            and pair["parent"] == recipe["parent"]
            and pair["base_require"] == recipe["base_require"]
            for pair in pairs
        ):
            raise ValueError("Validation did not execute the frozen recipe")
        interface = recipe["interface"]
        prev = resolve_rule(active, interface, pairs[0]["traits"]).get("require", [])
        score = _score(pairs, prev, recipe["require"])
        contexts = _winning_contexts(pairs, recipe["require"], score["cost_win"])
        covered = _shared(contexts, recipe["when"]) or (
            not recipe["generalized"] and tuple(recipe["when"]) in contexts
        )
        over_budget = (
            last["max_cost_ratio"] is not None and score["cost_ratio"] > last["max_cost_ratio"]
        )
        decision = "defer"
        if (
            score["losses"]
            or score["false_blocks"]
            or score["candidate_false_passes"]
            or over_budget
        ):
            decision = "reject"
        elif (
            covered
            and score["p_value"] <= 0.05
            and (recipe["require"] == prev or score["fixed_false_passes"] >= 6)
        ):
            decision = "admit"
        candidate = {key: recipe[key] for key in ("when", "steps", "require", "support")}
        candidate.update(id=event_id, revision=revision())
        updated = _combine(active, interface, candidate) if decision == "admit" else active
        check_policy(updated)
        return _append(
            conn,
            scope,
            events,
            action=decision,
            active=updated,
            previous=active,
            interface=interface,
            rule_parent=recipe["parent"],
            base_require=recipe["base_require"],
            contexts=len(contexts),
            generalized=recipe["generalized"],
            proposal=event_id,
            shape=recipe["shape"],
            **score,
            **meta,
        )
