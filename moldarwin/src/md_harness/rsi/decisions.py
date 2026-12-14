"""Scoped outcome learning on the existing transaction and hash-chained transfer bank."""

from __future__ import annotations

from collections import defaultdict

from md_harness.bridges.review import OWNERS, digest
from md_harness.dispatch.decisions import recommend
from md_harness.dispatch.recipes import revision, symbol
from md_harness.rsi.advantage import check_model, fit
from md_harness.rsi.transfer import _append, _connect, _history
from md_harness.verifier.decisions import compare_groups, fingerprint, verify_panel


def check_release(policy, scope):
    if (
        not isinstance(policy, dict)
        or set(policy) != {"id", "revision", "scope", "model", "interface", "objective"}
        or policy["scope"] != scope
        or policy["revision"] != revision()
        or not symbol(policy["interface"]).startswith("route-")
    ):
        raise ValueError("Invalid or incompatible decision policy")
    fingerprint(scope)
    fingerprint(policy["id"])
    symbol(policy["objective"])
    check_model(policy["model"])


def projection(events):
    """Keep raw development cases and evaluator metadata out of installations."""
    slots = {}
    admissions = {}
    borrowed = {}
    for event in events:
        if event["revision"] != revision():
            continue
        key = event["scope"]
        slot = slots.setdefault(key, {})
        action = event["action"]
        if action == "propose":
            slot["shadow"] = {
                k: event[k] for k in ("id", "revision", "scope", "model", "interface", "objective")
            }
            if "transferred_from" in event:
                borrowed[event["id"]] = event["transferred_from"]
        elif action == "admit":
            slot["live"] = slot.pop("shadow")
            admissions[event["id"]] = slot["live"]["id"]
        elif action in ("reject", "defer", "withdraw"):
            slot.pop("shadow", None)
        elif action in ("rollback", "auto_rollback"):
            slot.clear()
    # Unvalidated copies cannot outlive a revoked or superseded source.
    live = {s["live"]["id"] for s in slots.values() if "live" in s}
    for slot in slots.values():
        source = borrowed.get(slot.get("shadow", {}).get("id"))
        if source and admissions.get(source) not in live:
            slot.pop("shadow")
    projected = {k: slot for k, slot in slots.items() if slot}
    for key, slot in projected.items():
        for policy in slot.values():
            check_release(policy, key)
    return projected


def _reserve(conn, stream, panel, split, batch):
    # Each task and execution may contribute once. Related rows must stay in
    # the same batch for holdout inference. Repeated development groups share weight.
    group = "group/" + panel["group"]
    for token in ["task/" + panel["task"], *["run/" + v for v in panel["runs"]], group]:
        added = conn.execute("INSERT OR IGNORE INTO samples VALUES (?,?,?)", (stream, token, split))
        if not added.rowcount:
            if token == group and (
                group in batch
                or (
                    split == "dev"
                    and conn.execute(
                        "SELECT split FROM samples WHERE owner=? AND fingerprint=?", (stream, group)
                    ).fetchone()
                    == ("dev",)
                )
            ):
                continue
            raise ValueError("Reused task, run or independent holdout group")
    batch.add(group)


def _policy_choice(panel, slot, phase):
    info = panel["info"]
    policy = slot.get(phase)
    if info[phase] != (policy["id"] if policy else None):
        raise ValueError("Stale decision snapshot")
    action, scores = recommend(policy, info["state"], info["eligible"])
    if action != info["choice" if phase == "live" else "trial"] or (
        phase == "live" and scores != info["scores"]
    ):
        raise ValueError("Inconsistent recorded recommendation")
    return action


def _utility(panel, action):
    if action not in panel["quality"]:
        raise ValueError("Missing observed counterfactual for the frozen policy")
    return panel["quality"][action] - panel["info"]["eligible"].get(action, 0)


def _validate(panels, slot):
    comparisons = []
    actions = defaultdict(list)
    for p in panels:
        live, trial = p["info"]["choice"], p["info"]["trial"]
        actual = _utility(p, trial)
        comparisons.append((p["group"], actual - _utility(p, live)))
        if trial is not None:
            actions[trial].append((p["group"], actual - _utility(p, None)))
    paired = compare_groups(comparisons)
    effects = {k: compare_groups(actions[k]) for k in slot["shadow"]["model"]["actions"]}
    # A beneficial action cannot authorize another with no independent support.
    accepted = all(
        x["mean_net_gain"] > 0 and x["p_value"] <= 0.05 for x in [paired, *effects.values()]
    )
    failed = any(x["mean_net_gain"] < 0 for x in [paired, *effects.values()])
    verdict = "admit" if accepted else ("reject" if failed else "defer")
    return {
        "action": verdict,
        "comparison": paired,
        "by_action": effects,
        "proposal": slot["shadow"]["id"],
    }


def _transfer(conn, stream, events, projected, admission, objective):
    """Copy only an approved aggregate as a shadow under a different objective."""
    source = next((e for e in events if e["id"] == admission and e["action"] == "admit"), None)
    if source is None:
        raise ValueError("Expected a current source admission")
    policy = projected.get(source["scope"], {}).get("live")
    if not policy or policy["id"] != source["proposal"]:
        raise ValueError("Source decision policy has been retired")
    key = digest([source["family"], symbol(objective)])
    if key in projected:
        raise ValueError("The destination already has a policy")
    return _append(
        conn,
        stream,
        events,
        action="propose",
        revision=revision(),
        scope=key,
        family=source["family"],
        objective=objective,
        interface=policy["interface"],
        model=policy["model"],
        transferred_from=admission,
    )


def manage(bank, owner, action, rows=None, event_id=None, *, objective=None):
    """Freeze a shadow, evaluate once on fresh groups, then monitor live interventions."""
    if owner not in OWNERS:
        raise ValueError("Unknown decision owner")
    stream = "decision:" + owner
    splits = {"propose": "dev", "validate": "validation", "feedback": "feedback"}
    with _connect(bank, create=action == "propose", write=action != "history") as conn:
        events = _history(conn, stream)
        projected = projection(events)
        if action == "history":
            return {"events": events, "policies": projected}
        if action == "transfer":
            return _transfer(conn, stream, events, projected, event_id, objective)
        if action == "rollback":
            for scope, slot in projected.items():
                if event_id and slot.get("shadow", {}).get("id") == event_id:
                    return _append(
                        conn,
                        stream,
                        events,
                        action="withdraw",
                        scope=scope,
                        reverted=event_id,
                        revision=revision(),
                    )
            event = next(
                (e for e in events if e["id"] == event_id and e["action"] == "admit"), None
            )
            if (
                not event
                or projected.get(event["scope"], {}).get("live", {}).get("id") != event["proposal"]
            ):
                raise ValueError("Expected a live admission ID")
            return _append(
                conn,
                stream,
                events,
                action="rollback",
                scope=event["scope"],
                reverted=event_id,
                revision=revision(),
            )
        if action not in splits or not isinstance(rows, list) or not rows:
            raise ValueError("Expected a nonempty decision batch")
        split = splits[action]
        panels = [verify_panel(row, owner, split) for row in rows]
        key = panels[0]["scope"]
        slot = projected.get(key, {})
        previous = [e for e in events if e["scope"] == key and e["revision"] == revision()]
        if action == "validate" and (not slot.get("shadow") or slot["shadow"]["id"] != event_id):
            raise ValueError("Expected an unconsumed shadow ID")
        if action == "feedback" and not slot.get("live"):
            raise ValueError("Expected a deployed policy")
        meta = {
            "scope": key,
            "family": panels[0]["info"]["family"],
            "objective": panels[0]["info"]["objective"],
            "interface": panels[0]["interface"],
            "revision": revision(),
            "evidence_sha256": digest(rows),
            "n": len(panels),
        }
        cases = []
        batch = set()
        for panel in panels:
            if panel["scope"] != key or panel["interface"] != meta["interface"]:
                raise ValueError("A batch must share a decision contract")
            _policy_choice(panel, slot, "live")
            _policy_choice(panel, slot, "shadow")
            _reserve(conn, stream, panel, split, batch)
            if action == "validate":
                continue
            outcomes = panel["quality"]
            if len(outcomes) < 2 and action == "propose":
                raise ValueError("Development needs at least one observed alternative")
            cases.extend(
                {
                    "group": panel["group"],
                    "action": name,
                    "state": panel["info"]["state"],
                    "delta": score - outcomes[None],
                    "baseline_loss": 1 - outcomes[None],
                }
                for name, score in outcomes.items()
                if name
            )
        if action == "validate":
            decision = _validate(panels, slot)
        elif action == "feedback":
            proposal = slot["live"]["id"]
            changes = [
                (p["group"], _utility(p, p["info"]["choice"]) - _utility(p, None))
                for p in panels
                if p["info"]["choice"]
            ]
            past = [
                v for e in previous if e.get("proposal") == proposal for v in e.get("changes", [])
            ]
            audit = compare_groups(past + changes)
            bad = (
                audit["mean_net_gain"] < 0
                and audit["losses"] >= 3
                and audit["losses"] > audit["wins"]
            )
            decision = {
                "action": "auto_rollback" if bad else "retain",
                "proposal": proposal,
                "comparison": audit,
                "changes": changes,
                "cases": cases,
            }
        elif slot.get("shadow"):
            # New cases belong to the next fit, never mutate a frozen proposal.
            decision = {"action": "accumulate", "cases": cases, "pending": slot["shadow"]["id"]}
        else:
            model = fit([r for e in previous for r in e.get("cases", [])] + cases)
            model["actions"] = {
                k: cells
                for k, cells in model["actions"].items()
                if any(cell["gain"] > panels[0]["info"]["costs"][k] for cell in cells)
            }
            decision = {"action": "accumulate", "cases": cases}
            if model["actions"] and model != slot.get("live", {}).get("model"):
                decision.update(action="propose", model=model)
        return _append(conn, stream, events, **meta, **decision)
