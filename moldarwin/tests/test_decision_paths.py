"""File-only tests for branch attribution and terminal delivery checks."""

import sys
from copy import deepcopy
from pathlib import Path

import pytest

from md_harness.bridges.review import digest
from md_harness.dispatch import native, recipes, sequence
from md_harness.dispatch.sequence import run_sequence
from md_harness.dispatch.subagent_runner import SubagentRunner
from md_harness.verifier.execution import verify_execution


def stage(name, body="print(json.dumps({'ok': True}))", **options):
    return {
        "task": {
            "command": [sys.executable, "-c", "import json, os; from pathlib import Path; " + body],
            "workflow": {"task_id": name, "interface": name + "-v1"},
        },
        **options,
    }


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TEST_INPUT_TRAIT", "ready")
    stages = {
        "read": stage(
            "read",
            "print(json.dumps({'ok': True, 'traits': [os.environ['TEST_INPUT_TRAIT']]}))",
            observe=["ready", "indexed"],
            decision={"interface": "route-read-v1", "choices": ["index"]},
            fallback="write",
        ),
        "index": stage("index", fallback="write"),
        "write": stage(
            "write",
            decision={"interface": "route-write-v1", "choices": ["publish"]},
            fallback="status",
        ),
        "publish": stage(
            "publish",
            "Path('result').write_text('ok'); print(json.dumps({'ok':True,'artifacts':['result']}))",
            terminal=True,
        ),
        "status": stage("status", terminal=True),
    }
    return {"start": "read", "stages": stages}, SubagentRunner(tmp_path / "runs")


def install(monkeypatch):
    def rule(choice, check, when):
        return {
            "when": when,
            "id": digest(choice),
            "revision": recipes.revision(),
            "steps": [choice],
            "require": [check],
            "support": 3,
        }

    routes = {
        "route-read-v1": rule("index", "checksum", ["ready"]),
        "route-write-v1": rule("publish", "artifact", []),
    }
    snapshot = {"execution": {"molcat": routes}}
    monkeypatch.setattr(recipes, "installed_snapshot", lambda *_: snapshot)
    monkeypatch.setattr(sequence, "installed_snapshot", lambda *_: snapshot)


def test_pair_changes_only_one_intervention(job):
    spec, runner = job
    base = run_sequence(spec, runner)["decisions"]
    spec["stages"]["read"]["decision"]["select"] = "index"
    first = run_sequence(spec, runner)["decisions"]
    spec["stages"]["write"]["decision"]["select"] = "publish"
    both = run_sequence(spec, runner)
    a, b = both["decisions"]
    assert both["ok"] and "execution" not in both
    assert base[0]["invocation"] == first[0]["invocation"] != a["invocation"]
    assert base[1]["invocation"] != first[1]["invocation"] == b["invocation"]
    assert [a["steps"], b["steps"]] == [["index"], ["publish"]]
    for rec in (a, b):
        assert rec["schema"] == "md-execution/1" and rec["raw_ok"]
        assert rec["facts"] == ["structured", "artifact"]
        assert rec["run"] == digest(both["run_id"]) and rec["output"] == digest(both["transitions"])
        assert rec["sha256"] == digest({k: v for k, v in rec.items() if k != "sha256"})


def test_same_reported_traits_do_not_mask_different_source_bytes(job, monkeypatch):
    spec, runner = job
    spec["stages"]["read"]["task"]["command"] = stage(
        "read",
        "Path('record').write_text(os.environ['VALUE']); "
        "print(json.dumps({'ok':True,'artifacts':['record'],'traits':['ready']}))",
    )["task"]["command"]
    monkeypatch.setenv("VALUE", "first")
    left = run_sequence(spec, runner)["decisions"]
    monkeypatch.setenv("VALUE", "other")
    right = run_sequence(spec, runner)["decisions"]
    assert all(a["invocation"] != b["invocation"] for a, b in zip(left, right, strict=True))


def test_automatic_prefix_and_all_learned_checks(job, monkeypatch):
    spec, runner = job
    install(monkeypatch)
    spec.update(require=["structured"], checkpoint="delivery")
    result = run_sequence(spec, runner)
    assert not result["ok"] and result["reason"] == "missing_terminal_evidence"
    assert run_sequence(spec, runner) == result
    a, b = result["decisions"]
    assert a["require"] == ["checksum"] and b["require"] == ["artifact"]
    assert a["raw_ok"] and b["raw_ok"]
    # The same plan and policy reach the second decision by a different path.
    monkeypatch.setenv("TEST_INPUT_TRAIT", "indexed")
    spec.pop("checkpoint")
    other = run_sequence(spec, runner)
    assert other["ok"] and other["decisions"][1]["invocation"] != b["invocation"]
    spec["require"] = ["checksum"]
    failed = run_sequence(spec, runner)
    assert not failed["ok"] and all(not r["raw_ok"] for r in failed["decisions"])
    assert all(r["base_require"] == ["checksum"] for r in failed["decisions"])


@pytest.mark.parametrize("decision_count", [0, 1, 2])
def test_baseline_applies_to_every_fallback_and_preserves_local_contract(job, decision_count):
    spec, runner = job
    for key in ("read", "write")[decision_count:]:
        del spec["stages"][key]["decision"]
    spec["stages"]["status"]["task"]["workflow"]["require"] = ["structured"]
    assert run_sequence(spec, runner)["ok"]
    spec["require"] = ["artifact"]
    original = deepcopy(spec)
    result = run_sequence(spec, runner)
    assert result["reason"] == "missing_terminal_evidence" and not result["ok"]
    assert spec == original and len(result["decisions"]) == decision_count
    assert all(not d["raw_ok"] and not d["require"] for d in result["decisions"])
    if decision_count == 1:
        assert result["execution"] == result["decisions"][0]
    trace = Path(result["transitions"][-1]["trace_path"])
    checked = verify_execution(trace, Path.cwd())
    assert not checked["ok"] and checked["base_require"] == ["artifact", "structured"]


def test_automatic_skip_never_credits_rule_and_explicit_selection_cannot_bypass(job, monkeypatch):
    spec, runner = job
    install(monkeypatch)
    decision = spec["stages"]["read"]["decision"]
    decision["requires"] = {"index": ["indexed"]}
    spec["stages"]["read"]["task"]["workflow"]["traits"] = ["indexed"]
    result = run_sequence(spec, runner)
    start = result["transitions"][0]
    assert start["matched"] == "fallback" and start["next"] == "write"
    assert start["skipped"]["missing"] == ["indexed"] and "decision" not in start
    assert result["ok"] and [r["steps"] for r in result["decisions"]] == [["publish"]]
    decision["select"] = "index"
    rejected = run_sequence(spec, runner)
    assert rejected["reason"] == "route_not_applicable" and not rejected["decisions"]
    assert len(rejected["transitions"]) == 1


@pytest.mark.parametrize(
    "change", [{"base_require": []}, {"outputs": ["file"]}, {"native_report": "file"}]
)
def test_checkpoint_checks_replayed_contract(job, monkeypatch, change):
    spec, runner = job
    spec.update(require=["structured"], checkpoint="delivery")
    assert run_sequence(spec, runner)["ok"]

    def altered(path, workspace):
        checked = verify_execution(path, workspace)
        return checked | change

    monkeypatch.setattr(sequence, "verify_execution", altered)
    assert run_sequence(spec, runner)["reason"] == "task_mismatch"


def test_empty_terminal_claim_requires_explicit_status_contract(job):
    spec, runner = job
    spec["start"] = "status"
    status = stage("status", "print(json.dumps({'ok': True, 'artifacts': []}))", terminal=True)
    spec["stages"]["status"] = status
    failed = run_sequence(spec, runner)
    assert failed["reason"] == "missing_terminal_evidence"
    trace = Path(failed["transitions"][-1]["trace_path"])
    assert "missing_artifact" in verify_execution(trace, Path.cwd())["failures"]
    assert run_sequence(spec | {"require": []}, runner)["ok"]
    status["task"]["workflow"]["require"] = ["structured"]
    assert run_sequence(spec, runner)["ok"]
    assert not run_sequence(spec | {"require": ["artifact"]}, runner)["ok"]


def test_incomplete_path_does_not_claim_intermediate_files(job):
    spec, runner = job
    spec["max_stages"] = 2
    spec["stages"]["write"]["task"]["command"] = spec["stages"]["publish"]["task"]["command"]
    result = run_sequence(spec, runner)
    assert result["reason"] == "max_stages" and len(result["decisions"]) == 2
    assert "artifact" in result["transitions"][-1]["facts"]
    assert all(not item["raw_ok"] and not item["facts"] for item in result["decisions"])


def test_workflow_review_alone_supplies_verified_traits_and_can_veto(job, monkeypatch):
    spec, runner = job
    start = spec["stages"]["read"]
    start["task"]["workflow"].update(outputs=["report"], native_report="report")
    start["task"]["command"][-1] = (
        "import json; from pathlib import Path; Path('report').write_text('{}'); "
        "print(json.dumps({'ok':True,'artifacts':['report'],'traits':['ready']}))"
    )
    start["observe"] += ["needs_review"]
    start["decision"].update(select="index", requires={"index": ["indexed"]})
    receipt = {"required": [], "details": {"indexed": {}}}
    monkeypatch.setattr(native, "installed_review", lambda *_: receipt)
    result = run_sequence(spec, runner)
    assert result["ok"] and result["decisions"][0]["traits"] == ["indexed", "needs_review"]
    receipt["required"] = ["review_blocked"]
    blocked = run_sequence(spec, runner)
    assert blocked["reason"] == "review_required" and not blocked["decisions"]
    assert len(blocked["transitions"]) == 1 and blocked["transitions"][0]["review"] == receipt
    start["native_report"] = 0
    with pytest.raises(ValueError, match="either"):
        run_sequence(spec, runner)


def test_invalid_delivery_or_prerequisites_rejected_before_launch(job):
    spec, runner = job
    with pytest.raises(ValueError, match="requirement"):
        run_sequence(spec | {"require": ["unsupported"]}, runner)
    for requires in ({"other": ["ready"]}, {"index": ["undeclared"]}):
        spec["stages"]["read"]["decision"]["requires"] = requires
        with pytest.raises(ValueError, match="prerequisites"):
            run_sequence(spec, runner)
    assert not runner.runs_dir.exists()
