"""Synthetic file handoffs only, without external services or scientific tools."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from md_harness.dispatch import native, recipes, sequence
from md_harness.dispatch.cli import subagent_main
from md_harness.dispatch.sequence import run_sequence
from md_harness.dispatch.subagent_runner import SubagentRunner


def script(body):
    return [sys.executable, "-c", "import json, os; from pathlib import Path; " + body]


def task(name, body="print(json.dumps({'ok': True}))"):
    return {
        "role": "molcat",
        "command": script(body),
        "workflow": {"task_id": name, "interface": name + "-v1"},
    }


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = task(
        "read",
        "Path('file').write_text('local'); "
        "print(json.dumps({'ok': True, 'traits': ['ready', 'untrusted'], "
        "'summary': 'private-payload', 'artifacts': [{'path': 'file'}]}))",
    )
    stages = {
        "read": {
            "task": first,
            "observe": ["ready"],
            "transitions": [{"when": ["ready"], "next": "write"}],
        },
        "write": {"task": task("write"), "terminal": True},
    }
    return {"start": "read", "stages": stages}, SubagentRunner(tmp_path / "runs")


def test_sequence_cli(job, tmp_path, capsys, monkeypatch):
    spec, runner = job
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    calls = []
    run = SubagentRunner.run_one

    def capture(self, stage):
        calls.append(stage.upstream_artifacts)
        return run(self, stage)

    monkeypatch.setattr(SubagentRunner, "run_one", capture)
    args = ["sequence", "--spec", str(path), "--runs-dir", str(runner.runs_dir), "--json"]
    assert subagent_main(args) == 0
    result = json.loads(capsys.readouterr().out)
    trace = Path(result["transitions"][0]["trace_path"])
    assert calls == [(), (str(trace.parent / "workspace/file"),)]


def test_verified_handoff_reselects_recipe(job, monkeypatch):
    spec, runner = job
    stage = spec["stages"]["read"]
    stage["transitions"].append({"when": ["ready"], "next": "read"})
    rule = {
        "when": ["ready"],
        "steps": ["copy"],
        "id": "f" * 64,
        "require": ["structured"],
        "revision": recipes.revision(),
        "support": 3,
    }
    snapshot = {"execution": {"molcat": {"write-v1": rule}}}
    monkeypatch.setattr(recipes, "installed_snapshot", lambda *_: snapshot)
    second = spec["stages"]["write"]["task"]
    tool = script(
        "p, = json.loads(os.environ['MD_SEQUENCE_ARTIFACTS']); "
        "assert Path(p).is_absolute(); Path('copy').write_text(Path(p).read_text())"
    )
    second["workflow"].update(traits=["local"], tools={"copy": tool})
    second["command"] = script(
        "assert Path('copy').read_text() == 'local'; "
        "assert json.loads(os.environ['MD_SEQUENCE_TRAITS']) == ['ready']; "
        "print(json.dumps({'status': 'ok'}))"
    )
    result = run_sequence(spec, runner)
    assert result["ok"] and result["reason"] == "terminal"
    a, b = result["transitions"]
    assert a["matched"] == 0 and a["observed"] == ["ready"]
    assert b["input"] == ["local", "ready"] and b["rule"] == rule["id"]
    assert second["workflow"]["traits"] == ["local"]
    assert "untrusted" not in json.dumps(result) and "private-payload" not in json.dumps(result)
    assert Path(b["receipt_path"]).is_file()


def test_native_review_overrides_stdout_and_rechecks_on_resume(job, monkeypatch):
    spec, runner = job
    spec["checkpoint"] = "resume"
    spec["stages"]["read"].update(native_report=0, observe=["ready", "review_clear"])
    required = False

    def review(owner, report, workspace):
        assert owner == "molcat" and workspace == Path.cwd() and report.read_text() == "local"
        return {"required": required}, ["review_clear"]

    monkeypatch.setattr(native, "stage_review", review)
    assert run_sequence(spec, runner)["reason"] == "no_match"
    spec["stages"]["read"]["fallback"] = "write"
    result = run_sequence(spec, runner)
    a, b = result["transitions"]
    assert result["ok"] and a["matched"] == "fallback" and not a["review"]["required"]
    assert b["input"] == ["review_clear"]
    required = True
    assert run_sequence(spec, runner)["reason"] == "review_required"


def test_checkpoint_replays_verified_prefix_and_binds_spec(job, monkeypatch):
    spec, runner = job
    spec["checkpoint"] = "resume"
    run = runner.run_one
    calls = []

    def interrupt_once(stage):
        calls.append(stage.workflow["task_id"])
        if len(calls) == 2:
            raise KeyboardInterrupt
        return run(stage)

    monkeypatch.setattr(runner, "run_one", interrupt_once)
    with pytest.raises(KeyboardInterrupt):
        run_sequence(spec, runner)
    with pytest.raises(ValueError, match="checkpoint"):
        run_sequence(spec | {"timeout_s": 100}, runner)
    artifact = next(runner.runs_dir.glob("*/workspace/file"))
    artifact.write_text("changed")
    assert run_sequence(spec, runner)["reason"] == "verification_failed"
    artifact.write_text("local")
    result = run_sequence(spec, runner)
    assert result["ok"] and run_sequence(spec, runner) == result
    assert calls == ["read", "write", "write"]
    assert "private-payload" not in (runner.runs_dir / "sequence-resume.json").read_text()


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("print('done')", "unstructured_output"),
        ("print(json.dumps({'ok': False}))", "verification_failed"),
        ("print(json.dumps({'ok': True, 'artifacts': ['missing']}))", "verification_failed"),
        ("print(json.dumps({'ok': True, 'traits': 'ready'}))", "invalid_traits"),
    ],
)
def test_no_fallback_on_failure(job, body, reason):
    spec, runner = job
    spec["stages"]["read"].update(task=task("read", body), fallback="write")
    result = run_sequence(spec, runner)
    assert not result["ok"] and result["reason"] == reason
    assert len(result["transitions"]) == 1


def test_bounds_and_shared_deadline(job, monkeypatch):
    spec, runner = job
    assert run_sequence(spec | {"max_stages": 1}, runner)["reason"] == "max_stages"
    edge = spec["stages"]["read"]["transitions"][0]
    edge["next"] = "read"
    assert run_sequence(spec, runner)["reason"] == "loop"
    edge["next"] = "write"
    ticks = iter([0, 0, 4, 4, 6])
    monkeypatch.setattr(
        sequence, "time", SimpleNamespace(time=lambda: 0, monotonic=lambda: next(ticks))
    )
    budgets = []
    run = runner.run_one

    def timed(stage):
        budgets.append(stage.timeout_s)
        return run(stage)

    monkeypatch.setattr(runner, "run_one", timed)
    assert run_sequence(spec | {"timeout_s": 5}, runner)["reason"] == "timeout"
    assert budgets == [5, 1]


@pytest.mark.parametrize(
    "patch",
    [{"host": "codex"}, {"gpu_count": 1}, {"workflow": None}, task("read"), task(" ")],
)
def test_invalid_task_rejected_before_any_script(job, patch):
    spec, runner = job
    spec["stages"]["write"]["task"].update(patch)
    with pytest.raises(ValueError):
        run_sequence(spec, runner)
    assert not runner.runs_dir.exists()
