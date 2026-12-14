"""Local file fixtures and script dispatch only. No scientific backends."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from md_harness.bridges.review import SNAPSHOT, digest
from md_harness.dispatch.recipes import prepare
from md_harness.dispatch.subagent_runner import SubagentRunner, SubagentTask
from md_harness.host.installer import install_profile, verify_target_install
from md_harness.rsi import cli as rsi_cli
from md_harness.rsi.execution import manage
from md_harness.rsi.transfer import snapshot
from md_harness.verifier import cli as verifier

OWNER = "molcat"
FLOW = "table-export-v1"
STEPS = ["normalize", "index"]


def pair(name, split="dev", traits=("unordered",), before=False, after=True, gate=True):
    def side(candidate, passed):
        wf = {"task_id": name, "interface": FLOW, "traits": list(traits)}
        if candidate:
            wf.update(steps=STEPS, tools={step: ["fixture"] for step in STEPS})
        rec = prepare(OWNER, wf, Path.cwd())
        rec.update(
            run=digest([name, candidate]),
            output=digest([name, passed]),
            invocation=digest(["local", name]),
            raw_ok=passed or gate,
            seconds=1.0,
            facts=["structured", "artifact"] if passed else ["structured"],
        )
        rec["sha256"] = digest(rec)
        return {"execution": rec, "passed": passed}

    return {
        "split": split,
        "verified": True,
        "baseline": side(False, before),
        "candidate": side(True, after),
    }


def batch(prefix, split, count, **options):
    return [pair(f"{prefix}-{i}", split, **options) for i in range(count)]


def admitted(bank):
    pending = manage(
        bank,
        OWNER,
        "propose",
        batch("private-dev", "dev", 3)
        + [pair("negative", traits=("clean",), before=True, after=False)],
    )
    assert pending["recipe"]["when"] == ["unordered"]
    assert pending["recipe"]["require"] == ["artifact"]
    event = manage(bank, OWNER, "validate", batch("private-held", "validation", 6), pending["id"])
    assert event["action"] == "admit" and event["fixed_false_passes"] == 6
    return event


def python(source):
    return [sys.executable, "-c", source]


def task(name="fresh", traits=("unordered",)):
    return SubagentTask.from_dict(
        {
            "role": OWNER,
            "command": python(
                "import json,pathlib; p=pathlib.Path('result.txt'); "
                "print(json.dumps({'ok':True,'artifacts':[{'path':str(p)}] if p.exists() else []}))"
            ),
            "workflow": {
                "task_id": name,
                "interface": FLOW,
                "traits": list(traits),
                "tools": {
                    "normalize": python(
                        "from pathlib import Path; Path('tmp').write_text('first')"
                    ),
                    "index": python(
                        "from pathlib import Path; Path('result.txt').write_text(Path('tmp').read_text()+'-second')"
                    ),
                },
            },
        }
    )


def run(runner, job):
    receipt = runner.run_one(job)
    path = Path(receipt["trace_path"])
    return receipt, path, json.loads(path.read_text())


@pytest.mark.parametrize("host", ["claude", "codex", "antigravity"])
def test_installed_workflow_changes_real_dispatch_and_verifier(tmp_path, monkeypatch, capsys, host):
    bank, ws = tmp_path / "bank.db", tmp_path / "workspace"
    runner = SubagentRunner(tmp_path / "runs")
    first, _, old = run(runner, task())
    assert not old["preparations"] and not first["artifacts"]
    event = admitted(bank)
    assert "private-" not in bank.read_bytes().decode("latin1")
    manifest = install_profile(
        host, "lead-e2e", ws, transfer_bank=bank, codex_home=tmp_path / "global"
    )
    assert "execution-recipes" in manifest["skills"] and verify_target_install(ws)["ok"]
    assert not (tmp_path / "global/skills/execution-recipes").exists()
    skill = next(ws.glob("*/skills/execution-recipes/SKILL.md")).read_text()
    assert "normalize then index" in skill and "unordered" in skill
    assert "private-" not in skill + (ws / SNAPSHOT).read_text()
    monkeypatch.chdir(ws)
    receipt, path, trace = run(runner, task())
    assert receipt["status"] == "ok" and receipt["metrics"]["rule"] == event["proposal"]
    assert [item["tool"] for item in trace["preparations"]] == STEPS
    assert (path.parent / "workspace/result.txt").read_text() == "first-second"
    assert verifier.main(["verify-execution", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    (path.parent / "workspace/result.txt").unlink()
    assert verifier.main(["verify-execution", str(path), "--json"]) == 1
    assert "unavailable_artifact" in json.loads(capsys.readouterr().out)["failures"]
    other, _, unmatched = run(runner, task("other", ("clean",)))
    assert not unmatched["preparations"] and other["status"] == "ok"
    missing = task()
    del missing.workflow["tools"]["normalize"]
    with pytest.raises(ValueError, match="binding"):
        runner.run_one(missing)
    broken = task()
    broken.workflow["tools"]["normalize"] = python("print('{\\\"ok\\\":false}')")
    failure, _, tr = run(runner, broken)
    assert failure["status"] == "error" and len(tr["preparations"]) == 1
    assert not Path(tr["workspace"], "result.txt").exists()
    empty = task()
    empty.workflow["tools"]["index"] = python("pass")
    invalid, _, _ = run(runner, empty)
    assert invalid["status"] == "error" and "missing_artifact" in invalid["warnings"]
    install_profile(host, "lead-e2e", ws)
    assert not list(ws.glob("*/skills/execution-recipes/SKILL.md")) and not (ws / SNAPSHOT).exists()


def test_cross_batch_mining_cli_pair_integrity_and_frozen_cost(tmp_path, capsys):
    bank, path = tmp_path / "db", tmp_path / "pairs.json"
    args = [
        "execution",
        "propose",
        "--bank",
        str(bank),
        "--owner",
        OWNER,
        "--pairs",
        str(path),
        "--json",
    ]
    rows = batch("seed", "dev", 3, gate=False)
    path.write_text(json.dumps(rows[:2]))
    assert rsi_cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["action"] == "accumulate"
    path.write_text(json.dumps(rows[2:]))
    assert rsi_cli.main([*args, "--max-cost-ratio", "1.1"]) == 0
    pending = json.loads(capsys.readouterr().out)
    assert pending["recipe"]["support"] == 3 and not pending["recipe"]["require"]
    tests = batch("test", "validation", 6, gate=False)

    def validate(data):
        return manage(bank, OWNER, "validate", data, pending["id"])

    with pytest.raises(ValueError, match="Reused"):
        validate([rows[0] | {"split": "validation"}])
    with pytest.raises(ValueError, match="Mismatched"):
        validate([tests[0] | {"candidate": tests[1]["candidate"]}])
    with pytest.raises(ValueError, match="verified"):
        validate([tests[0] | {"verified": 1}])
    trace = tests[0]["candidate"]["execution"]
    trace["seconds"] = 3.0
    with pytest.raises(ValueError, match="digest"):
        validate(tests)
    trace.pop("sha256")
    trace["sha256"] = digest(trace)
    rejected = validate(tests)
    assert rejected["action"] == "reject" and "cases" not in rejected
    with pytest.raises(ValueError, match="consumed"):
        validate(tests)
    assert "execution" not in snapshot(bank, "lead-e2e")


def test_episode_export_to_reusable_skill_and_feedback(tmp_path, monkeypatch, capsys):
    from md_harness.rsi.execution import load_pairs

    runner = SubagentRunner(tmp_path / "runs")
    bank, export, ws = tmp_path / "memory.db", tmp_path / "episodes.json", tmp_path / "ws"
    episodes = []
    for i in range(3):
        name = f"private-input-{i}"
        for plan in (None, STEPS):
            spec = task(name)
            if plan:
                spec.workflow["steps"] = plan
            _, path, trace = run(runner, spec)
            episodes.append(
                {
                    "schema": "md-episode/1",
                    "episode_id": trace["run_id"],
                    "harness_version": "fixture",
                    "profile": "sub-molcat",
                    "status": "done",
                    "task_id": name,
                    "split": "dev",
                    "verified": True,
                    "trace_path": str(path.relative_to(tmp_path)),
                    "passed": (path.parent / "workspace/result.txt").is_file(),
                }
            )
    export.write_text(json.dumps({"episodes": episodes[::-1]}))
    args = [
        "execution",
        "propose",
        "--bank",
        str(bank),
        "--owner",
        OWNER,
        "--episodes",
        str(export),
        "--json",
    ]
    assert rsi_cli.main(args) == 0
    pending = json.loads(capsys.readouterr().out)
    assert pending["recipe"]["steps"] == STEPS and pending["recipe"]["support"] == 3
    episodes[0]["trace_path"] = "../outside.json"
    export.write_text(json.dumps({"episodes": episodes}))
    with pytest.raises(ValueError, match="inside"):
        load_pairs(export)
    admission = manage(bank, OWNER, "validate", batch("v", "validation", 6), pending["id"])
    assert admission["action"] == "admit"
    assert "execution" not in snapshot(bank, "sub-prism")
    install_profile("codex", "lead-e2e", ws, transfer_bank=bank)
    monkeypatch.chdir(ws)
    manual = task("real-correction")
    manual.workflow["steps"] = []
    _, _, baseline = run(runner, manual)
    fresh = task("real-correction")
    _, path, deployed = run(runner, fresh)
    artifact = path.parent / "workspace/result.txt"
    artifact.write_text("replacement")
    assert verifier.main(["verify-execution", str(path), "--json"]) == 1
    assert "evidence_changed" in json.loads(capsys.readouterr().out)["failures"]
    # A reviewed failure despite successful process and structural checks is a false pass.
    correction = {
        "verified": True,
        "split": "feedback",
        "baseline": {"execution": baseline["execution"], "passed": False},
        "candidate": {"execution": deployed["execution"], "passed": False},
    }
    monkeypatch.chdir(tmp_path)
    event = manage(bank, OWNER, "feedback", [correction])
    assert event["action"] == "auto_rollback" and event["reverted"] == [admission["id"]]
    assert "execution" not in snapshot(bank, "lead-e2e")
    new = manage(bank, OWNER, "propose", batch("new", "dev", 3))
    assert new["action"] == "accumulate"
    assert prepare(OWNER, fresh.workflow, ws)["steps"] == STEPS


def reseal(side, **changes):
    rec = side["execution"]
    rec.pop("sha256")
    rec.update(changes)
    rec["sha256"] = digest(rec)


def test_cost_only_promotion_and_reversal(tmp_path):
    bank = tmp_path / "bank.db"

    def faster(split, n):
        rows = batch(split, split, n, before=True)
        for row in rows:
            reseal(row["candidate"], seconds=0.5)
        return rows

    proposal = manage(bank, OWNER, "propose", faster("dev", 3))
    result = manage(bank, OWNER, "validate", faster("validation", 6), proposal["id"])
    assert result["action"] == "admit" and result["cost_win"]
    assert result["cost_ratio"] == 0.5 and not result["active"][FLOW]["require"]
    with pytest.raises(ValueError, match="admission"):
        manage(bank, OWNER, "rollback", event_id=proposal["id"])
    assert not manage(bank, OWNER, "rollback", event_id=result["id"])["active"]


@pytest.mark.parametrize(
    "defect", ["loss", "false_block", "false_pass", "underpowered", "different_plan"]
)
def test_independent_verifier_and_task_gates(tmp_path, defect):
    bank = tmp_path / "bank.db"
    pending = manage(bank, OWNER, "propose", batch("d", "dev", 3))
    blind = batch("v", "validation", 7)
    if defect == "loss":
        blind.append(pair("extra", "validation", before=True, after=False))
    elif defect == "false_block":
        extra = pair("extra", "validation", before=True)
        reseal(extra["baseline"], facts=["structured"])
        blind.append(extra)
    elif defect == "false_pass":
        blind[-1]["candidate"]["passed"] = False
    elif defect == "underpowered":
        for item in blind[:3]:
            reseal(item["baseline"], raw_ok=False)
    else:
        reseal(blind[2]["candidate"], steps=STEPS[::-1])
        with pytest.raises(ValueError, match="frozen"):
            manage(bank, OWNER, "validate", blind, pending["id"])
        return
    result = manage(bank, OWNER, "validate", blind, pending["id"])
    assert result["action"] == ("defer" if defect == "underpowered" else "reject")
    assert not result["active"]


def test_reject_mixed_invocations_and_wrong_role(tmp_path):
    bank = tmp_path / "bank.db"
    rows = batch("dev", "dev", 3)
    reseal(rows[0]["candidate"], invocation=digest("different tool configuration"))
    with pytest.raises(ValueError, match="Mismatched"):
        manage(bank, OWNER, "propose", rows)
    with pytest.raises(ValueError, match="Owner"):
        manage(bank, "prism", "propose", rows)
    assert not manage(bank, OWNER, "history")["events"]


def test_bad_digest_is_always_a_failure_and_failed_preparation_stops_task(tmp_path, capsys):
    runner = SubagentRunner(tmp_path / "runs")
    job = task()
    job.command = python(
        "import pathlib,json; pathlib.Path('table').write_text('data'); "
        "print(json.dumps({'ok':True,'artifacts':[{'path':'table','sha256':'broken'}]}))"
    )
    receipt, path, trace = run(runner, job)
    assert receipt["status"] == "error" and "checksum_mismatch" in receipt["warnings"]
    assert verifier.main(["verify-execution", str(path), "--json"]) == 1
    assert "checksum_mismatch" in json.loads(capsys.readouterr().out)["failures"]
    trace["preparations"] = [None]
    path.write_text(json.dumps(trace))
    assert verifier.main(["verify-execution", str(path), "--json"]) == 1
    assert "incomplete_preparation" in json.loads(capsys.readouterr().out)["failures"]
