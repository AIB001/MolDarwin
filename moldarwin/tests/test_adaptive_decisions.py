"""Domain-neutral multi-action learning, release, intervention and retirement."""

import json
import sys
from copy import deepcopy

import pytest

from md_harness.bridges.review import SNAPSHOT
from md_harness.dispatch.decisions import ranking_signals
from md_harness.dispatch.sequence import run_sequence
from md_harness.dispatch.subagent_runner import SubagentRunner
from md_harness.host.installer import install_profile, verify_target_install
from md_harness.rsi import cli, decisions, execution, transfer
from md_harness.verifier.decisions import verify_panel

OWNER = "molcat"


def stage(name, data):
    return {
        "task": {
            "role": OWNER,
            "workflow": {"interface": name + "-v1", "task_id": name},
            "command": [
                sys.executable,
                "-I",
                "-S",
                "-B",
                "-c",
                "print(" + repr(json.dumps(data)) + ")",
            ],
        }
    }


def graph(ticket, risk=0.85, budget=1):
    incoming = stage(
        "read", {"ok": True, "signals": {"risk": risk, "private": 0.4}, "traits": ["available"]}
    )
    incoming["task"]["workflow"]["task_id"] = f"private-ticket-{ticket}"
    incoming.update(
        fallback="default",
        observe=["available"],
        decision={
            "interface": "route-audit-v1",
            "choices": ["audit", "cheap"],
            "requires": {"audit": ["available"]},
            "adaptive": {
                "objective": "accuracy-v1",
                "features": ["risk"],
                "costs": {"audit": 0.1, "cheap": 0.02},
            },
        },
    )
    return {
        "start": "read",
        "require": ["structured"],
        "decision_budget": budget,
        "stages": {
            "read": incoming,
            **{
                k: dict(stage(k, {"ok": True, "answer": k}), terminal=True)
                for k in ("default", "audit", "cheap")
            },
        },
    }


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = SubagentRunner(tmp_path / "runs")

    def perform(spec, selection=None):
        spec = deepcopy(spec)
        if selection:
            spec["stages"]["read"]["decision"]["select"] = selection
        return run_sequence(spec, runner)

    return perform


def panel(run, ticket, split="dev", *, loss=False, risk=0.85, extra=False, objective="accuracy-v1"):
    spec = graph(ticket, risk)
    spec["stages"]["read"]["decision"]["adaptive"]["objective"] = objective
    auto = run(spec)
    assert auto["ok"]
    current = auto["execution"]
    selected = current["steps"][0] if current["steps"] else "default"

    def side(name, quality):
        rec = current if name == selected else run(spec, name)["execution"]
        return {"execution": rec, "quality": quality}

    alts = [side("audit", 0 if loss else 1)]
    if extra:
        alts.append(side("cheap", 0.1))
    return {
        "split": split,
        "verified": True,
        "group": f"private-source-{ticket}",
        "baseline": side("default", 1 if loss else 0.2),
        "alternatives": alts,
    }


def install(bank, folder, monkeypatch):
    manifest = install_profile("codex", "lead-e2e", folder, transfer_bank=bank)
    assert "execution-recipes" in manifest["skills"]
    assert verify_target_install(folder)["ok"]
    assert "private-" not in (folder / SNAPSHOT).read_text()
    monkeypatch.chdir(folder)


def test_shadow_held_out_promotion_budget_and_automatic_retirement(
    run, tmp_path, monkeypatch, capsys
):
    bank = tmp_path / "learn.db"
    for i in range(2):
        result = decisions.manage(bank, OWNER, "propose", [panel(run, i, extra=True)])
        assert result["action"] == "accumulate"
    data = tmp_path / "panels.json"
    data.write_text(
        json.dumps(
            [panel(run, 2, extra=True)] + [panel(run, i, risk=0.2, loss=True) for i in range(3, 6)]
        )
    )
    args = ["--owner", OWNER, "--bank", str(bank), "--panels", str(data), "--json"]
    assert cli.main(["decision", "propose", *args]) == 0
    p = json.loads(capsys.readouterr().out)
    assert p["action"] == "propose"
    assert "decisions" not in transfer.snapshot(bank, "sub-prism")
    old = panel(run, 6, "validation")
    with pytest.raises(ValueError, match="Stale"):
        decisions.manage(bank, OWNER, "validate", [old], p["id"])
    install(bank, tmp_path / "shadow", monkeypatch)
    proposal = run(graph(42))["execution"]
    assert proposal["steps"] == [] and proposal["adaptive"]["trial"] == "audit"
    future = decisions.manage(bank, OWNER, "propose", [panel(run, 67)])
    assert future["action"] == "accumulate" and future["pending"] == p["id"]
    val = [panel(run, i, "validation", loss=i == 14) for i in range(6, 15)]
    data.write_text(json.dumps(val))
    assert cli.main(["decision", "validate", *args, "--id", p["id"]]) == 0
    admitted = json.loads(capsys.readouterr().out)
    assert admitted["action"] == "admit" and admitted["comparison"]["losses"] == 1
    with pytest.raises(ValueError, match="shadow"):
        decisions.manage(bank, OWNER, "validate", val, p["id"])
    # Installed snapshots cannot change mid-task.
    assert run(graph(42))["execution"]["steps"] == []
    install(bank, tmp_path / "live", monkeypatch)
    high = run(graph(42))
    assert high["execution"]["steps"] == ["audit"]
    assert high["execution"]["adaptive"]["scores"]["audit"]["baseline_loss"] == pytest.approx(0.8)
    assert high["transitions"][-1]["stage"] == "audit"
    assert high["execution"]["adaptive"]["state"] == {"risk": 0.85}
    assert run(graph(43, risk=0.2))["execution"]["steps"] == []
    assert run(graph(44, risk=0.5))["execution"]["steps"] == []
    assert run(graph(45, budget=0.05))["execution"]["steps"] == []
    assert not run(graph(46, budget=0.05), "audit")["ok"]
    changed = graph(47)
    changed["stages"]["read"]["decision"]["adaptive"]["objective"] = "other-v1"
    assert run(changed)["execution"]["steps"] == []
    # Cross-objective transfer carries only a shadow. Even an admitted source
    # needs fresh validation before it can change a different objective.
    common = ["--owner", OWNER, "--bank", str(bank), "--id", admitted["id"]]
    assert cli.main(["decision", "transfer", *common, "--objective", "other-v1", "--json"]) == 0
    transfer_id = json.loads(capsys.readouterr().out)["id"]
    install(bank, tmp_path / "target", monkeypatch)
    target = run(changed)["execution"]
    assert target["steps"] == [] and target["adaptive"]["trial"] == "audit"
    check = [panel(run, i, "validation", objective="other-v1") for i in range(101, 107)]
    target_admit = decisions.manage(bank, OWNER, "validate", check, transfer_id)
    assert target_admit["action"] == "admit"
    install(bank, tmp_path / "target-live", monkeypatch)
    assert run(changed)["execution"]["steps"] == ["audit"]
    decisions.manage(bank, OWNER, "rollback", event_id=target_admit["id"])
    pending = decisions.manage(
        bank, OWNER, "transfer", event_id=admitted["id"], objective="withdraw-v1"
    )
    assert decisions.manage(bank, OWNER, "rollback", event_id=pending["id"])["action"] == "withdraw"
    decisions.manage(bank, OWNER, "transfer", event_id=admitted["id"], objective="another-v1")
    feedback = [panel(run, i, "feedback", loss=True) for i in range(50, 53)]
    assert decisions.manage(bank, OWNER, "feedback", feedback[:1])["action"] == "retain"
    retired = decisions.manage(bank, OWNER, "feedback", feedback[1:])
    assert retired["action"] == "auto_rollback"
    assert "decisions" not in transfer.snapshot(bank, "lead-e2e")
    with pytest.raises(ValueError, match="live admission"):
        decisions.manage(bank, OWNER, "rollback", event_id=admitted["id"])
    assert b"private-" not in bank.read_bytes()


def test_decision_integrity_rejects_mismatches_and_reuse(run, tmp_path):
    a = panel(run, 11)
    b = panel(run, 12)
    with pytest.raises(ValueError, match="Mismatched"):
        verify_panel(a | {"alternatives": b["alternatives"]}, OWNER, "dev")
    bad = deepcopy(a)
    bad["alternatives"][0]["execution"]["adaptive"]["state"]["risk"] = 0
    with pytest.raises(ValueError, match="digest"):
        verify_panel(bad, OWNER, "dev")
    for quality in (True, 1.1, -1, float("nan")):
        with pytest.raises(ValueError):
            verify_panel(a | {"baseline": a["baseline"] | {"quality": quality}}, OWNER, "dev")
    bank = tmp_path / "bank.db"
    with pytest.raises(ValueError, match="Reused"):
        decisions.manage(bank, OWNER, "propose", [a, a])
    decisions.manage(bank, OWNER, "propose", [a, b])
    with pytest.raises(ValueError, match="Reused"):
        decisions.manage(bank, OWNER, "propose", [a])
    with pytest.raises(ValueError, match="outcome-scored"):
        execution.manage(
            bank,
            OWNER,
            "propose",
            [
                dict(
                    split="dev",
                    verified=True,
                    baseline=dict(execution=a["baseline"]["execution"], passed=True),
                    candidate=dict(execution=a["alternatives"][0]["execution"], passed=False),
                )
            ],
        )


def test_validation_group_leakage_and_low_power(run, tmp_path, monkeypatch):
    bank = tmp_path / "bank.db"
    rows = [panel(run, i) for i in range(3)]
    p = decisions.manage(bank, OWNER, "propose", rows)
    install(bank, tmp_path / "trial", monkeypatch)
    val = panel(run, 4, "validation")
    with pytest.raises(ValueError, match="Reused"):
        decisions.manage(bank, OWNER, "validate", [val | {"group": rows[0]["group"]}], p["id"])
    with pytest.raises(ValueError, match="counterfactual"):
        decisions.manage(bank, OWNER, "validate", [val | {"alternatives": []}], p["id"])
    deferred = decisions.manage(bank, OWNER, "validate", [val], p["id"])
    assert deferred["action"] == "defer"
    assert "decisions" not in transfer.snapshot(bank, "lead-e2e")


def test_rank_state_and_multi_step_budget(run):
    spec = graph(7, budget=0.15)
    a = spec["stages"]["read"]
    first = a["decision"]
    first["adaptive"] = {
        "objective": "accuracy-v1",
        "ranking": ["default", "audit", "cheap"],
        "costs": {"audit": 0.10},
    }
    ordered = {"default": [2, 1, 0], "audit": [0, 1, 2], "cheap": [2, 2, 2]}
    a["task"] = stage("read", {"ok": True, "predictions": ordered, "traits": ["available"]})["task"]
    next_task = stage("audit", {"ok": True, "signals": {"risk": 0.8}})
    next_task.update(
        fallback="default",
        decision={
            "interface": "route-more-v1",
            "choices": ["cheap"],
            "adaptive": {"objective": "quality-v1", "features": ["risk"], "costs": {"cheap": 0.1}},
        },
    )
    spec["stages"]["audit"] = next_task
    result = run(spec, "audit")
    assert result["ok"]
    x, y = [d["adaptive"] for d in result["decisions"]]
    assert x["state"]["rank_agreement"] == pytest.approx(2 / 3)
    assert x["state"]["rank_gap_1"] == 1
    assert y["budget"] == pytest.approx(0.05) and not y["eligible"]
    next_task["decision"]["select"] = "cheap"
    assert not run(spec, "audit")["ok"]
    with pytest.raises(ValueError):
        ranking_signals({"a": [1, 2], "b": [1]}, ["a", "b"])
    with pytest.raises(ValueError):
        ranking_signals({"a": [1, 2], "b": [0, float("nan")]}, ["a", "b"])


def test_no_training_on_failed_delivery_or_missing_measurements(run):
    sample = panel(run, 1)
    spec = graph(1)
    spec["stages"]["audit"]["task"]["workflow"]["outputs"] = ["missing.json"]
    failed = run(spec, "audit")
    assert not failed["ok"]
    with pytest.raises(ValueError, match="successful"):
        verify_panel(
            sample | {"alternatives": [{"execution": failed["execution"], "quality": 1}]},
            OWNER,
            "dev",
        )
    spec = graph(1)
    spec["stages"]["read"]["task"] = stage("read", {"ok": True})["task"]
    missing = run(spec)
    assert missing["ok"] and not missing["execution"]["adaptive"]["complete"]
    assert missing["execution"]["steps"] == []
    with pytest.raises(ValueError, match="complete"):
        verify_panel(
            sample | {"baseline": {"execution": missing["execution"], "quality": 0}}, OWNER, "dev"
        )


def test_actions_compete_by_context_on_new_tasks(run, tmp_path, monkeypatch):
    bank = tmp_path / "choice.db"

    def labeled(i, split):
        low = i % 2 == 0
        row = panel(run, i, split, extra=True, risk=0.1 if low else 0.8)
        row["alternatives"][0]["quality"] = 0 if low else 1
        row["alternatives"][1]["quality"] = 1 if low else 0
        return row

    p = decisions.manage(bank, OWNER, "propose", [labeled(i, "dev") for i in range(6)])
    assert set(p["model"]["actions"]) == {"cheap", "audit"}
    install(bank, tmp_path / "observe", monkeypatch)
    rows = [labeled(i, "validation") for i in range(10, 22)]
    event = decisions.manage(bank, OWNER, "validate", rows, p["id"])
    assert event["action"] == "admit"
    install(bank, tmp_path / "release", monkeypatch)
    for value, expected in ((0.11, "cheap"), (0.79, "audit"), (0.49, "default")):
        spec = graph(88, risk=value)
        chosen = run(spec)
        assert chosen["transitions"][-1]["stage"] == expected
        assert chosen["execution"]["source"] == "auto"
    # Different downstream semantics must not inherit an existing approval.
    changed = graph(89, risk=0.8)
    changed["stages"]["audit"]["task"]["workflow"]["interface"] = "audit-v2"
    assert run(changed)["execution"]["steps"] == []
