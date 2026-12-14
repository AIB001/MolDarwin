"""Local JSON file tasks exercising tool invention, delayed outcomes and revocation."""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from md_harness.bridges.review import SNAPSHOT
from md_harness.dispatch.sequence import run_sequence
from md_harness.dispatch.subagent_runner import SubagentRunner, SubagentTask, main
from md_harness.host.installer import install_profile, verify_target_install
from md_harness.rsi import cli, execution, table_tools, transfer

OWNER = "molcat"


def example(i, split):
    return {
        "task_id": f"private-{i}",
        "split": split,
        "verified": True,
        "input": [{"Code": f"00{i}", "Label": f"  MiXeD{i} "}],
        "output": [{"code": i, "label": f"mixed{i}"}],
    }


def new_tool(bank):
    proposal = table_tools.manage(bank, OWNER, "propose", [example(i, "dev") for i in range(3)])
    admitted = table_tools.manage(
        bank, OWNER, "validate", [example(i, "validation") for i in range(3, 6)], proposal["id"]
    )
    assert admitted["action"] == "admit"
    return admitted["tool"]


def code(body):
    return [sys.executable, "-c", "import json,os; from pathlib import Path; " + body]


def test_learn_table_from_frozen_artifacts_and_verify_identity(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    bank = tmp_path / "bank.db"
    runner = SubagentRunner(tmp_path / "runs")
    eps = []
    for i in range(3):
        demo = example(i, "dev")
        receipt = runner.run_one(
            SubagentTask(
                role=OWNER,
                workflow={"interface": "format-v1", "task_id": demo["task_id"]},
                command=code(
                    f"Path('in').write_text({json.dumps(demo['input'])!r}); "
                    f"Path('out').write_text({json.dumps(demo['output'])!r}); "
                    "print(json.dumps({'ok':True,'artifacts':[{'path':'in','kind':'table_input'},"
                    "{'path':'out','kind':'table_output'}]}))"
                ),
            )
        )
        eps.append(
            {
                "schema": "md-episode/1",
                "episode_id": receipt["run_id"],
                "task_id": demo["task_id"],
                "harness_version": "test",
                "status": "done",
                "profile": "sub-molcat",
                "verified": True,
                "passed": True,
                "trace_path": receipt["trace_path"],
                "split": "dev",
            }
        )
    export = tmp_path / "episodes.json"
    export.write_text(json.dumps({"episodes": eps}))
    args = ["--owner", OWNER, "--bank", str(bank), "--json"]
    assert cli.main(["tool", "propose", *args, "--episodes", str(export)]) == 0
    proposal = json.loads(capsys.readouterr().out)
    assert proposal["program"]["columns"]["label"]["ops"] == ["strip", "lower"]
    Path(eps[0]["trace_path"]).parent.joinpath("workspace/out").write_text("[]")
    with pytest.raises(ValueError, match="verification"):
        table_tools.load_examples(export)
    tests = [example(i, "validation") for i in range(3, 6)]
    with pytest.raises(ValueError, match="Reused"):
        table_tools.manage(
            bank,
            OWNER,
            "validate",
            tests[:2] + [example(0, "validation") | {"task_id": "other"}],
            proposal["id"],
        )
    export.write_text(json.dumps(tests))
    assert (
        cli.main(["tool", "validate", *args, "--id", proposal["id"], "--examples", str(export)])
        == 0
    )
    event = json.loads(capsys.readouterr().out)
    assert event["action"] == "admit"
    name = event["tool"]
    assert "tools" not in transfer.snapshot(bank, "sub-prism")
    ws = tmp_path / "ws"
    manifest = install_profile("codex", "lead-e2e", ws, transfer_bank=bank)
    assert "execution-recipes" in manifest["skills"] and verify_target_install(ws)["ok"]
    assert all(
        b"MiXeD" not in p.read_bytes() and b"private-" not in p.read_bytes()
        for p in [bank, ws / SNAPSHOT]
    )
    monkeypatch.chdir(ws)
    fresh = example(11, "feedback")
    Path("rows.json").write_text(json.dumps(fresh["input"]))
    assert main(["tool", OWNER, name, "rows.json", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["rows"] == fresh["output"]
    assert main(["tool", "prism", name, "rows.json", "--json"]) == 1
    capsys.readouterr()
    fresh["receipt"] = result["receipt"]
    fresh["output"][0]["label"] = "corrected"
    assert table_tools.manage(bank, OWNER, "feedback", [fresh], name)["action"] == "auto_rollback"
    assert "tools" not in transfer.snapshot(bank, "lead-e2e")
    assert main(["tool", OWNER, name, "rows.json"]) == 0


def test_bad_heldout_output_cannot_publish(tmp_path):
    bank = tmp_path / "bank.db"
    event = table_tools.manage(bank, OWNER, "propose", [example(i, "dev") for i in range(3)])
    blind = [example(i, "validation") for i in range(3, 6)]
    blind[-1]["output"][0]["code"] = True
    result = table_tools.manage(bank, OWNER, "validate", blind, event["id"])
    assert result["action"] == "reject" and result["errors"] == 1
    assert "tools" not in transfer.snapshot(bank, "lead-e2e")


def stage(name, i, source, **config):
    return {
        "task": {
            "role": OWNER,
            "workflow": {"task_id": f"{name}-{i}", "interface": f"{name}-v1"},
            "command": code(source),
        },
        **config,
    }


def graph(i, tool):
    start = stage(
        "load",
        i,
        f"Path('raw.json').write_text({json.dumps(example(i, 'dev')['input'])!r}); "
        "print(json.dumps({'ok':True,'traits':['unformatted'],'artifacts':['raw.json']}))",
        observe=["unformatted"],
        fallback="simple",
        decision={"interface": "route-export-v1", "choices": ["format"]},
    )
    simple = stage("simple", i, "print(json.dumps({'ok':True}))", terminal=True)
    convert = stage(
        "format",
        i,
        "assert Path('clean.json').is_file(); "
        "print(json.dumps({'ok':True,'artifacts':['clean.json']}))",
        fallback="deliver",
    )
    convert["task"]["workflow"].update(
        tools={tool: {"input": 0, "output": "clean.json"}}, steps=[tool]
    )
    deliver = stage(
        "deliver",
        i,
        "p=Path(json.loads(os.environ['MD_SEQUENCE_ARTIFACTS'])[0]); "
        "Path('result.json').write_bytes(p.read_bytes()); "
        "print(json.dumps({'ok':True,'artifacts':['result.json']}))",
        terminal=True,
    )
    return {
        "start": "load",
        "stages": {"load": start, "simple": simple, "format": convert, "deliver": deliver},
    }


def test_learn_midcourse_choice_from_terminal_delivery(tmp_path, monkeypatch):
    bank, ws = tmp_path / "bank", tmp_path / "ws"
    tool = new_tool(bank)
    install_profile("codex", "lead-e2e", ws, transfer_bank=bank)
    monkeypatch.chdir(ws)
    runner = SubagentRunner(tmp_path / "runs")

    def observe(i, split):
        spec = graph(i, tool)
        base = run_sequence(spec, runner)
        spec["stages"]["load"]["decision"]["select"] = "format"
        candidate = run_sequence(spec, runner)
        assert base["ok"] and candidate["ok"]

        def judge(record):
            trace = Path(record["transitions"][-1]["trace_path"])
            result = trace.parent / "workspace/result.json"
            passed = (
                result.is_file() and json.loads(result.read_text()) == example(i, split)["output"]
            )
            return {"execution": record["execution"], "passed": passed}

        return {
            "verified": True,
            "split": split,
            "baseline": judge(base),
            "candidate": judge(candidate),
        }

    pending = execution.manage(bank, OWNER, "propose", [observe(i, "dev") for i in range(10, 13)])
    assert pending["recipe"]["steps"] == ["format"]
    event = execution.manage(
        bank, OWNER, "validate", [observe(i, "validation") for i in range(20, 26)], pending["id"]
    )
    assert event["action"] == "admit"
    install_profile("codex", "lead-e2e", ws, transfer_bank=bank)
    spec = graph(42, tool)
    result = run_sequence(spec, runner)
    assert result["ok"] and result["execution"]["source"] == "auto"
    assert result["execution"]["rule"] == pending["id"]
    assert [t["stage"] for t in result["transitions"]] == ["load", "format", "deliver"]
    assert result["execution"]["require"] == ["artifact"]
    changed = deepcopy(spec)
    changed["stages"]["load"]["observe"] = ["other"]
    assert run_sequence(changed, runner)["transitions"][0]["next"] == "simple"
    changed = deepcopy(spec)
    changed["stages"]["load"]["transitions"] = [{"when": ["unformatted"], "next": "simple"}]
    assert run_sequence(changed, runner)["transitions"][0]["next"] == "simple"
    spec["stages"]["deliver"]["task"]["command"] = code("print(json.dumps({'ok':True}))")
    assert run_sequence(spec, runner)["reason"] == "missing_terminal_evidence"


@pytest.mark.parametrize(
    ("owner", "report", "reason"),
    [
        (
            "molorigin",
            {
                "ok": True,
                "schema": "molorigin-evidence-engine/1",
                "independent_source_count": 1,
                "contexts": [],
                "assay_context_conflict": True,
            },
            "context_conflict",
        ),
        (
            "molcat",
            {"ok": True, "schema": "molcat-screening-engine/1", "candidate_count": 0, "ranked": []},
            "empty_screen",
        ),
        (
            "prism",
            {"schema": "md-prism-summary/1", "records": [], "control_gate": {"passed_gate": False}},
            "control_failed",
        ),
    ],
)
def test_native_owners_block_forged_success_before_routing(
    tmp_path, monkeypatch, owner, report, reason
):
    root = Path(__file__).resolve().parents[2]
    for source in ("molorigin/src", "molcat/src", "prism"):
        monkeypatch.syspath_prepend(str(root / source))
    monkeypatch.chdir(tmp_path)
    check = stage(
        "check",
        1,
        f"Path('native.json').write_text({json.dumps(report)!r}); "
        "print(json.dumps({'ok':True,'traits':['review_clear'],'artifacts':['native.json']}))",
        native_report=0,
        observe=["review_clear"],
        transitions=[{"when": ["review_clear"], "next": "finish"}],
    )
    check["task"]["role"] = owner
    spec = {
        "start": "check",
        "stages": {
            "check": check,
            "finish": stage("finish", 1, "raise AssertionError", terminal=True),
        },
    }
    result = run_sequence(spec, SubagentRunner(tmp_path / "runs"))
    assert not result["ok"] and result["reason"] == "review_required"
    assert len(result["transitions"]) == 1
    assert reason in result["transitions"][0]["review"]["required"]


def test_tool_revocation_prunes_learned_dependent_recipe(tmp_path, monkeypatch):
    bank, ws = tmp_path / "bank", tmp_path / "ws"
    tool = new_tool(bank)
    install_profile("codex", "lead-e2e", ws, transfer_bank=bank)
    monkeypatch.chdir(ws)
    runner = SubagentRunner(tmp_path / "runs")

    def compare(i, split):
        Path("raw.json").write_text(json.dumps(example(i, split)["input"]))
        wf = {
            "tools": {tool: {"input": "raw.json", "output": "clean.json"}},
            "interface": "standalone-v1",
            "task_id": f"independent-{i}",
        }

        def trial(explicit):
            command = code(
                "from pathlib import Path; print(json.dumps({'ok':Path('clean.json').exists()}))"
            )
            task = SubagentTask(
                role=OWNER, command=command, workflow=wf | ({"steps": [tool]} if explicit else {})
            )
            trace = Path(runner.run_one(task)["trace_path"])
            output = trace.parent / "workspace/clean.json"
            return {
                "execution": json.loads(trace.read_text())["execution"],
                "passed": output.is_file()
                and json.loads(output.read_text()) == example(i, split)["output"],
            }

        return {
            "split": split,
            "verified": True,
            "baseline": trial(False),
            "candidate": trial(True),
        }

    proposal = execution.manage(bank, OWNER, "propose", [compare(i, "dev") for i in range(3)])
    event = execution.manage(
        bank, OWNER, "validate", [compare(i, "validation") for i in range(3, 9)], proposal["id"]
    )
    assert event["action"] == "admit"
    assert transfer.snapshot(bank, "lead-e2e")["execution"][OWNER]["standalone-v1"]["steps"] == [
        tool
    ]
    release = table_tools.manage(bank, OWNER, "history")["events"][-1]
    table_tools.manage(bank, OWNER, "rollback", event_id=release["id"])
    frozen = transfer.snapshot(bank, "lead-e2e")
    assert "execution" not in frozen and "tools" not in frozen
