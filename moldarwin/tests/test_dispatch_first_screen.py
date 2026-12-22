"""Synthetic blind first-screen dispatch, delivery, and retry evidence."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from md_harness.bridges import screen
from md_harness.dispatch import SubagentRunner, SubagentTask, validate_receipt
from md_harness.dispatch.cli import subagent_main
from md_harness.dispatch.sequence import run_sequence
from md_harness.guards.delivery_audit import evaluate_stop
from md_harness.ledger.models import SubagentReceipt, canonical_json_bytes, sha256_file

FREEZE = Path("artifacts/molcat/round1")


def script(code):
    return [sys.executable, "-c", code]


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "molcat/src"))
    from molcat.screening_engine import score_and_route_library

    monkeypatch.setattr(screen, "MIN_PARENTS", 5)
    seed = tmp_path / "seed"
    seed.mkdir()
    monkeypatch.chdir(seed)
    pool = tmp_path / "registered.csv"
    pool.write_text("parent_id,smiles\na,C\nb,CC\nc,CCC\nd,CCCC\ne,CCCCC\n")
    report = score_and_route_library([
        {"candidate_id": "a", "unidock_score": -10},
        {"candidate_id": "b", "unidock_score": -9},
        {"candidate_id": "c", "unidock_score": -12, "posebusters_valid": False},
    ])
    scores, exits = Path("scores.json"), Path("exits.jsonl")
    scores.write_text(json.dumps(report))
    exits.write_text("".join(
        json.dumps(dict(entity_id=pid, stage="prep", tool_used="reader", reason="error",
                        decision="failed")) + "\n" for pid in "de"
    ))
    screen.freeze_screen(pool=pool, scores=scores, exits=exits, output_dir=FREEZE, ledger_dir=None)
    command = script(
        "import json, os, shutil; "
        "from pathlib import Path; "
        "assert Path('pool.csv').exists(); "
        "assert os.environ['MOLDARWIN_TOP_PERCENT'] == '20'; "
        f"shutil.copytree({str(seed)!r}, '.', dirs_exist_ok=True, symlinks=True); "
        "print(json.dumps({'status':'ok', 'trace_path':'fake', 'summary':'x'*8000, "
        "'metrics':{'exit_code':99, 'trace_sha256':'fake'}, 'artifacts':['fake']}))"
    )
    task = SubagentTask(role="molcat", task_type="first_screen", pool=pool,
                        pool_sha256=sha256_file(pool), command=command, run_id="round1")
    return SubagentRunner(tmp_path / "runs"), task


def test_verified_screen_and_stop_use_frozen_evidence(job, tmp_path, capsys):
    runner, task = job
    assert subagent_main([
        "run", "--task-type", "first_screen", "--pool", str(task.pool),
        "--pool-sha256", task.pool_sha256, "--run-id", task.run_id,
        "--runs-dir", str(runner.runs_dir), "--", *task.command,
    ]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "ok" and not validate_receipt(receipt)
    assert SubagentReceipt.from_dict(receipt).to_dict() == receipt
    run = runner.runs_dir / task.run_id
    workspace = run / "workspace"
    scientific = workspace / FREEZE / "funnel_trace.jsonl"
    assert receipt["trace_path"] == str(scientific)
    metrics = receipt["metrics"]
    assert metrics["exit_code"] == 0 and metrics["screen_verified"] is True
    assert metrics["parent_count"] == 5 and metrics["top_k"] == 1
    assert metrics["counts"] == {"selected": 1, "outside_top_k": 1, "failed": 2, "rejected": 1}
    assert metrics["trace_sha256"] == sha256_file(scientific)
    assert metrics["process_trace_path"] == str(run / "trace.json")
    assert metrics["process_trace_sha256"] == sha256_file(run / "trace.json")
    assert len(receipt["artifacts"]) == 3
    assert all(sha256_file(a["path"]) == a["sha256"] for a in receipt["artifacts"])
    assert runner.collect()["receipts"] == [receipt]
    assert runner.status(task.run_id)["run"]["scientific_trace_path"] == str(scientific)
    args = dict(workspace=workspace, state_dir=tmp_path / "stop")
    assert evaluate_stop({}, **args).decision == "allow"
    scientific.unlink()
    assert not runner.collect()["ok"]
    stop = evaluate_stop({"deliverable": "scores.json"}, **args)
    assert stop.decision == "block" and stop.defects[0].code == "FIRST_SCREEN_INCOMPLETE"


@pytest.mark.parametrize("damage", [
    "missing_receipt", "schema", "grading", "counts", "top_k", "pool", "scores", "exits",
    "trace", "shortlist", "shortlist_rehashed", "duplicate", "missing", "unknown", "rank",
    "not_terminal", "redirect", "symlink",
])
def test_bad_freeze_never_succeeds_even_with_rehashed_outputs(job, damage):
    runner, task = job
    path = FREEZE / "receipt.json"
    receipt = json.loads(path.read_text())
    trace, shortlist = Path(receipt["trace_path"]), Path(receipt["shortlist_path"])
    if damage == "missing_receipt":
        path.unlink()
    elif damage in ("schema", "grading", "counts", "top_k"):
        receipt[damage] = {"schema": "other", "grading": "passed", "counts": {}, "top_k": True}[damage]
    elif damage in receipt["sha256"]:
        receipt["sha256"][damage] = "0" * 64
    elif damage == "redirect":
        receipt["trace_path"] = "../trace.json"
    elif damage == "symlink":
        target = trace.rename(task.pool.parent / "foreign.jsonl")
        trace.symlink_to(target)
    elif damage == "shortlist_rehashed":
        shortlist.write_text("rank,parent_id,smiles\n1,b,CC\n")
        receipt["sha256"]["shortlist"] = sha256_file(shortlist)
    else:
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        if damage == "duplicate":
            rows[-1] = rows[-2]
        elif damage == "unknown":
            rows[-1]["entity_id"] = "unknown"
        elif damage == "missing":
            rows.pop()
            receipt["counts"]["failed"] -= 1
        elif damage == "rank":
            next(r for r in rows if r["decision"] == "selected")["rank"] = 2
        else:
            rows[-1]["decision"] = "pending"
        trace.write_bytes(b"".join(canonical_json_bytes(row) + b"\n" for row in rows))
        receipt["sha256"]["trace"] = sha256_file(trace)
    if path.exists():
        path.write_text(json.dumps(receipt))
    result = runner.run_one(task)
    assert result["status"] == "partial" and result["metrics"]["exit_code"] == 0
    assert "first_screen_incomplete" in result["warnings"] and not result["artifacts"]
    log = json.loads(Path(result["metrics"]["process_trace_path"]).read_text())
    assert log["process_status"] == "ok" and log["status"] == "partial" and log["screen_error"]


def test_immutable_attempt_and_same_registration_retry(job):
    runner, task = job
    first = runner.run_one(replace(task, command=script("print('done')")))
    assert first["status"] == "partial"
    run = runner.runs_dir / task.run_id
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):
        runner.run_one(task)
    with pytest.raises(FileExistsError):
        runner.run_one(SubagentTask(role="molcat", run_id=task.run_id, command=task.command))
    retry = replace(task, run_id="retry", retry_of=task.run_id)
    for change in ({"top_percent": 10}, {"pool_sha256": "0" * 64}, {"retry_of": "absent"}):
        with pytest.raises(ValueError, match="retry_of"):
            runner.run_one(replace(retry, **change))
    second = runner.run_one(retry)
    assert second["status"] == "ok" and second["metrics"]["retry_of"] == task.run_id
    assert second["metrics"]["retry_of_receipt_sha256"] == sha256_file(run / "receipt.json")
    assert {p: p.read_bytes() for p in before} == before
    assert runner.collect()["count"] == 2
    (run / "trace.json").write_text("{}")
    with pytest.raises(ValueError, match="retry_of"):
        runner.run_one(replace(retry, run_id="later"))


def test_typed_batch_cannot_claim_detached_success_and_generic_jobs_still_work(job, tmp_path, capsys):
    runner, task = job
    command = script("print('{\"status\":\"running\"}')")
    spec = tmp_path / "tasks.json"
    spec.write_text(json.dumps([
        dict(task_type="first_screen", pool=str(task.pool), pool_sha256=task.pool_sha256, command=command),
        dict(role="molcat", command=command),
        dict(role="molcat", command=script("print('done')")),
    ]))
    assert subagent_main(["batch", "--spec", str(spec), "--runs-dir", str(runner.runs_dir)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["ok"]
    assert [r["status"] for r in result["receipts"]] == ["partial", "running", "ok"]


def test_registration_and_workflow_are_mandatory(job, monkeypatch):
    runner, task = job
    for change in ({"role": "prism"}, {"task_type": "generic"}, {"pool_sha256": None},
                   {"run_id": "../escape"}, {"screen_dir": "../escape"}, {"top_percent": True}):
        with pytest.raises(ValueError):
            runner.run_one(replace(task, **change))
    wrong = runner.run_one(replace(task, run_id="wrong", pool_sha256="0" * 64))
    assert wrong["status"] == "error" and not (runner.runs_dir / "wrong/workspace/scores.json").exists()
    workflow = {"task_id": "batch", "interface": "score-v1", "require": ["structured"]}
    failed = runner.run_one(replace(task, workflow=workflow, command=script("print('{\"ok\":true}')")))
    assert failed["status"] == "partial"
    monkeypatch.setattr(screen, "MIN_PARENTS", 6)
    assert runner.run_one(replace(task, run_id="small"))["status"] == "error"


def test_checkpoint_revalidates_screen_even_when_workflow_omits_files(job):
    runner, task = job
    stage = dict(
        task_type="first_screen", pool=str(task.pool), pool_sha256=task.pool_sha256,
        command=script(task.command[-1] + "; print(json.dumps({'ok':True}))"),
        workflow={"task_id": "rank", "interface": "score-v1", "require": ["structured"]},
    )
    spec = dict(start="rank", checkpoint="screen", stages={"rank": dict(task=stage, terminal=True)})
    result = run_sequence(spec, runner)
    assert result["ok"] and run_sequence(spec, runner) == result
    trace = Path(result["transitions"][0]["scientific_trace_path"])
    trace.with_name("shortlist.csv").write_text("bad")
    assert run_sequence(spec, runner)["reason"] == "invalid_evidence"


@pytest.mark.parametrize("change", ["pool", "cutoff"])
def test_valid_freeze_cannot_replace_the_registration(job, change):
    runner, task = job
    pool = Path("pool.csv")
    contents = task.pool.read_text()
    pool.write_text(contents.replace("a,C\n", "a,O\n") if change == "pool" else contents)
    screen.freeze_screen(
        pool=pool, scores=Path("scores.json"), exits=Path("exits.jsonl"),
        output_dir=Path("alternate"), ledger_dir=None, top_percent=10 if change == "cutoff" else 20,
    )
    result = runner.run_one(replace(task, screen_dir="alternate"))
    assert result["status"] == "partial" and not result["metrics"]["screen_verified"]


@pytest.mark.parametrize(("suffix", "status"), [
    ("raise SystemExit(3)", "error"),
    ("print(json.dumps({'status':'incomplete'}))", "partial"),
    ("print(json.dumps({'ok':False}))", "error"),
])
def test_valid_freeze_does_not_overrule_child_failure(job, suffix, status):
    runner, task = job
    result = runner.run_one(replace(task, command=script(task.command[-1] + "; " + suffix)))
    assert result["status"] == status and result["metrics"]["screen_verified"]


def test_long_run_path_keeps_required_evidence(job, tmp_path):
    _, task = job
    runner = SubagentRunner(tmp_path / ("a" * 180) / ("b" * 180))
    result = runner.run_one(task)
    assert not validate_receipt(result) and result["status"] == "ok"
    assert len(result["artifacts"]) == 3 and runner.collect()["ok"]
    workspace = runner.runs_dir / task.run_id / "workspace"
    assert all(sha256_file(workspace / a["path"]) == a["sha256"] for a in result["artifacts"])
