"""Synthetic task receipts only. No commands, live workspaces or science backends."""

from itertools import count

import pytest

from md_harness.bridges.review import digest
from md_harness.dispatch import recipes
from md_harness.rsi.execution import manage
from md_harness.rsi.transfer import snapshot

OWNER = "molcat"
FLOW = "export-v1"


@pytest.fixture
def memory(tmp_path, monkeypatch):
    bank = tmp_path / "memory.db"
    tasks = count()

    def installed(owner, workspace):
        return snapshot(bank, "lead-e2e") if bank.exists() else {}

    monkeypatch.setattr(recipes, "installed_snapshot", installed)

    def action(kind, traits, steps, *, key=FLOW, proposal=None, check=False):
        feedback = kind == "feedback"
        split, size = {
            "propose": ("dev", 3),
            "validate": ("validation", 6),
            "feedback": ("feedback", 1),
        }[kind]
        tools = {k: ["fixture"] for k in ("clean", "sort", "join", "encode", "stream")}
        rows = []
        for _ in range(size):
            name = str(next(tasks))
            workflow = dict(interface=key, task_id=name, traits=list(traits), tools=tools)
            row = {"split": split, "verified": True}
            for side in ("baseline", "candidate"):
                candidate = side == "candidate"
                explicit = candidate != feedback
                spec = workflow | ({"steps": steps} if explicit else {})
                rec = recipes.prepare(OWNER, spec, tmp_path)
                good = candidate != feedback
                rec.update(
                    invocation=digest(name),
                    run=digest([name, side]),
                    output=digest(good),
                    raw_ok=good or check,
                    seconds=1.0,
                    facts=["structured", "artifact"] if good else ["structured"],
                )
                rec["sha256"] = digest(rec)
                row[side] = {"execution": rec, "passed": good}
            rows.append(row)
        return manage(bank, OWNER, kind, rows, proposal)

    def admit(traits, steps, **kwargs):
        pending = action("propose", traits, steps, **kwargs)
        assert pending["action"] == "propose" and pending["recipe"]["steps"] == steps
        event = action("validate", traits, steps, proposal=pending["id"], **kwargs)
        assert event["action"] == "admit"
        return event

    return bank, admit, action


def test_disjoint_scopes_and_targeted_retirement(memory):
    bank, admit, action = memory
    first = admit(["raw"], ["clean"], check=True)
    second = admit(["ordered"], ["sort"])
    third = admit([], ["encode"], key="archive-v1")
    policy = third["active"]
    assert recipes.resolve_rule(policy, FLOW, ["raw"])["require"] == ["artifact"]
    assert recipes.resolve_rule(policy, FLOW, ["ordered"])["id"] == second["proposal"]
    assert not recipes.resolve_rule(policy, FLOW, ["empty"])
    with pytest.raises(ValueError, match="Ambiguous"):
        recipes.resolve_rule(policy, FLOW, ["ordered", "raw"])
    skill = recipes.render_skill(snapshot(bank, "lead-e2e"))
    assert "runs clean" in skill and "runs sort" in skill and "runs encode" in skill
    decision = action("feedback", ["raw"], [])
    assert decision["reverted"] == [first["id"]]
    assert decision["active"][FLOW]["id"] == second["proposal"]
    assert manage(bank, OWNER, "history")["summary"] == {
        "interfaces": 2,
        "rules": 2,
        "by_interface": {"archive-v1": 1, FLOW: 1},
    }
    # Manual rollback after selective retirement must not reintroduce a known bad rule.
    undo = manage(bank, OWNER, "rollback", event_id=third["id"])
    assert list(undo["active"]) == [FLOW] and undo["active"][FLOW]["id"] == second["proposal"]
    assert action("propose", ["raw"], ["clean"])["action"] == "accumulate"


def test_specific_rules_inherit_checks_and_retire_with_parent(memory):
    bank, admit, action = memory
    root = admit([], ["clean"], check=True)
    child = admit(["large"], ["stream"])
    grandchild = admit(["large", "csv"], ["join"])
    independent = admit([], ["encode"], key="archive-v1")
    active = independent["active"]
    for traits, rule in [([], root), (["large"], child), (["csv", "large"], grandchild)]:
        plan = recipes.resolve_rule(active, FLOW, traits)
        assert plan["id"] == rule["proposal"] and plan["require"] == ["artifact"]
    with pytest.raises(ValueError, match="parent"):
        action("feedback", ["large"], [])
    event = action("feedback", ["large"], ["clean"])
    assert event["reverted"] == [grandchild["id"], child["id"]]
    assert event["active"][FLOW] == root["active"][FLOW]
    assert event["active"]["archive-v1"]["id"] == independent["proposal"]
    assert action("propose", ["large"], ["stream"])["action"] == "accumulate"
    assert recipes.policy_summary(snapshot(bank, "lead-e2e")["execution"][OWNER])["rules"] == 2


def test_replacement_restores_previous_context_and_blocks_replay(memory):
    _, admit, action = memory
    first = admit(["raw"], ["clean"], check=True)
    replacement = admit(["raw"], ["sort"])
    assert replacement["active"][FLOW]["require"] == ["artifact"]
    assert recipes.policy_summary(replacement["active"])["rules"] == 1
    assert action("feedback", ["raw"], ["clean"])["active"] == first["active"]
    admit(["raw"], ["encode"])
    assert action("propose", ["raw"], ["sort"])["action"] == "accumulate"


def test_equivalent_generalization_and_safe_recovery(memory):
    _, admit, action = memory
    narrow = admit(["raw"], ["clean"])
    broad = admit([], ["clean"])
    assert recipes.policy_summary(broad["active"])["rules"] == 1
    assert recipes.resolve_rule(broad["active"], FLOW, ["raw"])["id"] == broad["proposal"]
    assert action("feedback", ["plain"], [])["active"] == narrow["active"]


def test_revoked_tool_removes_only_dependent_routes(memory):
    _, admit, _ = memory
    fallback = admit([], ["clean"], check=True)
    child = admit(["large"], ["stream"])
    policy = child["active"]
    assert recipes.without_tools(policy, {"stream"}) == fallback["active"]
    surviving = recipes.without_tools(policy, {"clean"})
    assert surviving[FLOW]["id"] == child["proposal"]
    assert surviving[FLOW]["require"] == ["artifact"]
    assert not recipes.without_tools(policy, {"clean", "stream"})
    assert "variants" in policy[FLOW]
    recipes.check_policy(surviving)
    with pytest.raises(ValueError, match="drops"):
        recipes.check_policy(
            {FLOW: policy[FLOW] | {"variants": [surviving[FLOW] | {"require": []}]}}
        )
    with pytest.raises(ValueError, match="Duplicate execution context"):
        recipes.check_policy({FLOW: policy[FLOW] | {"variants": [surviving[FLOW] | {"when": []}]}})


def test_retired_tool_allows_relearning_without_resurrection(memory):
    from md_harness.rsi.transfer import _append, _connect

    bank, admit, action = memory
    admit(["raw"], ["clean"])
    sibling = admit(["ordered"], ["sort"])
    # A synthetic retirement exercises the same journal read used during projection.
    with _connect(bank, write=True) as conn:
        _append(conn, f"tool:{OWNER}", [], action="auto_rollback", tool="clean", active={})
    assert manage(bank, OWNER, "history")["summary"]["rules"] == 1
    with pytest.raises(ValueError, match="retired tool"):
        action("propose", ["raw"], ["clean"])
    replacement = admit(["raw"], ["join"])
    undone = manage(bank, OWNER, "rollback", event_id=replacement["id"])
    assert undone["active"][FLOW]["id"] == sibling["proposal"]
    assert action("feedback", ["ordered"], [])["active"] == {}
    assert "execution" not in snapshot(bank, "lead-e2e")


def test_route_namespace_selects_exactly_one_next_stage(memory, tmp_path):
    _, admit, _ = memory
    rule = admit(["raw"], ["clean"])["active"][FLOW]
    key = "route-next-v1"
    policy = {key: rule}
    recipes.check_policy(policy)
    assert recipes.resolve_rule(policy, key, ["raw"])["steps"] == ["clean"]
    skill = recipes.render_skill({"execution": {OWNER: policy}})
    assert "chooses clean as the next stage" in skill
    with pytest.raises(ValueError, match="rule"):
        recipes.check_policy({key: rule | {"steps": ["clean", "sort"]}})
    with pytest.raises(ValueError, match="route-"):
        recipes.prepare(OWNER, {"task_id": "x", "interface": key}, tmp_path)


def test_feedback_never_restores_weaker_scope_over_newer_checked_fallback(memory):
    _, admit, action = memory
    admit(["raw"], ["clean"])
    stricter = admit(["raw"], ["join"], check=True)
    fallback = admit([], ["encode"], check=True)
    event = action("feedback", ["raw"], ["clean"])
    assert event["reverted"] == [stricter["id"]]
    plan = recipes.resolve_rule(event["active"], FLOW, ["raw"])
    assert plan["id"] == fallback["proposal"] and plan["require"] == ["artifact"]
