"""Offline delivery and policy reuse using synthetic business records."""

import json
import sys
from pathlib import Path

import pytest

from md_harness.dispatch.sequence import run_sequence
from md_harness.dispatch.subagent_runner import SubagentRunner, SubagentTask
from md_harness.host.installer import install_profile
from md_harness.rsi import execution, table_tools
from md_harness.verifier.execution import verify_execution


def job(body, owner="molcat", **contract):
    return {
        "role": owner,
        "workflow": {"task_id": "job", "interface": "export-v1", **contract},
        "command": [sys.executable, "-c", "import os,json\nfrom pathlib import Path\n" + body],
    }


def dispatch(runner, task):
    receipt = runner.run_one(SubagentTask.from_dict(task))
    trace = Path(receipt["trace_path"])
    return receipt, trace, json.loads(trace.read_text())


def teach(bank, code, label):
    def records(split):
        return [
            {
                "verified": True,
                "task_id": f"{code}-{i}",
                "split": split,
                "input": [{code: f"{i:04d}", label: f" Box{i} "}],
                "output": [{"sku": i, "name": f"box{i}"}],
            }
            for i in (range(3) if split == "dev" else range(3, 6))
        ]

    p = table_tools.manage(bank, "molcat", "propose", records("dev"))
    event = table_tools.manage(bank, "molcat", "validate", records("validation"), p["id"])
    assert event["action"] == "admit"
    return event


@pytest.fixture
def installed(tmp_path, monkeypatch):
    bank = tmp_path / "memory.db"
    a = teach(bank, "ItemNo", "caption")
    b = teach(bank, "ItemID", "description")
    ws = tmp_path / "case"
    install_profile("codex", "lead-e2e", ws, transfer_bank=bank)
    monkeypatch.chdir(ws)
    return SubagentRunner(ws / "runs"), bank, a, b


EXPORT = """
prepared = os.environ.get("MD_PREPARED_TABLE")
if prepared:
    rows = json.loads(Path(prepared).read_text())
else:
    source = json.loads(Path(os.environ["MD_TABLE_INPUT"]).read_text())
    rows = [{"name": row["backup"]} for row in source]
Path("delivery.json").write_text(json.dumps(rows))
print(json.dumps({"ok":True, "artifacts":["delivery.json"]}))
"""


def export(src="rows.json", **opts):
    return job(
        EXPORT,
        prepare_table={"input": src, "fields": ["sku", "name"], **opts},
        outputs=["delivery.json"],
        require=["structured", "artifact"],
    )


def delivered(path):
    return json.loads((path.parent / "workspace/delivery.json").read_text())


def test_adapt_across_two_admissions_and_replay(installed, monkeypatch):
    runner, bank, _, b = installed
    row = {"ItemNo": "0042", "description": " Notebook ", "extra": True, "backup": "general"}
    Path("rows.json").write_text(json.dumps([row]))
    receipt, path, trace = dispatch(runner, export())
    assert receipt["status"] == "ok" and receipt["metrics"]["table_mode"] == "adapted"
    assert delivered(path) == [{"sku": 42, "name": "notebook"}]
    assert verify_execution(path, Path.cwd())["ok"]
    # The caller may remove the live source after a task. Replay binds its private copy.
    Path("rows.json").unlink()
    assert verify_execution(path, Path.cwd())["ok"]
    assert "Notebook" not in json.dumps(trace["execution"])
    assert b"Notebook" not in bank.read_bytes()
    (path.parent / "table/prepared.json").write_text("[]")
    assert "invalid_table_evidence" in verify_execution(path, Path.cwd())["failures"]

    table_tools.manage(bank, "molcat", "rollback", event_id=b["id"])
    fresh = bank.parent / "fresh"
    install_profile("codex", "lead-e2e", fresh, transfer_bank=bank)
    Path("rows.json").write_text(json.dumps([row]))
    assert dispatch(runner, export())[0]["metrics"]["table_mode"] == "adapted"
    monkeypatch.chdir(fresh)
    Path("rows.json").write_text(json.dumps([row]))
    other, path, _ = dispatch(SubagentRunner(fresh / "runs"), export())
    assert other["metrics"]["table_mode"] == "fallback"
    assert delivered(path) == [{"name": "general"}]


def test_strong_fallback_unseen_ambiguous_disallowed_and_foreign_owner(installed, monkeypatch):
    runner, _, a, _ = installed
    monkeypatch.setenv("MD_PREPARED_TABLE", "/untrusted")
    original = {"ItemID": "73", "description": " Brown ", "backup": "general"}
    for row, task in (
        (original, export(tools=[a["tool"]])),
        (original, export() | {"role": "prism"}),
        (original | {"ItemNo": "33"}, export()),
        (original | {"ItemID": "not-an-integer"}, export()),
        ({"unknown": 99, "backup": "general"}, export()),
    ):
        Path("rows.json").write_text(json.dumps([row]))
        receipt, path, _ = dispatch(runner, task)
        assert receipt["status"] == "ok" and receipt["metrics"]["table_mode"] == "fallback"
        assert delivered(path) == [{"name": "general"}]
        assert verify_execution(path, Path.cwd())["ok"]


def test_adapter_reads_only_declared_upstream_file(installed):
    runner, *_ = installed
    start = job(
        """Path('source').write_text(json.dumps([{'product-code':'003', 'caption':' Pen '}]))
print(json.dumps({'ok':True, 'artifacts':['source']}))"""
    )
    start["workflow"]["task_id"] = "upstream"
    spec = {
        "start": "collect",
        "require": ["artifact"],
        "stages": {
            "collect": {"task": start, "fallback": "publish"},
            "publish": {"task": export(0, aliases={"sku": ["product_code"]}), "terminal": True},
        },
    }
    result = run_sequence(spec, runner)
    assert result["ok"]
    path = Path(result["transitions"][-1]["trace_path"])
    assert delivered(path) == [{"sku": 3, "name": "pen"}]
    bad = export("../other.json")
    with pytest.raises(ValueError, match="relative"):
        dispatch(runner, bad)


def test_candidate_is_checked_again_before_success(installed):
    runner, *_ = installed
    Path("rows.json").write_text(json.dumps([{"ItemID": "7", "description": " Sample "}]))
    task = export()
    task["command"][-1] += "\nPath(prepared).write_text('[]')"
    receipt, _, trace = dispatch(runner, task)
    assert receipt["metrics"]["table_mode"] == "exact"
    assert "invalid_table_evidence" in receipt["warnings"]
    assert receipt["status"] == "error" and not trace["execution"]["raw_ok"]


def test_transfer_from_two_input_shapes_to_a_new_one(installed, monkeypatch):
    """Independent labels compare the terminal file, including a later decision."""
    runner, bank, *_ = installed

    def run(i, context, select=False, available=True):
        data = {"caption": " Sample ", "ItemNo": str(i)}
        if context != "plain":
            data["unused"] = "note"
        if not available:
            data = {"opaque": str(i)}
        Path("source.json").write_text(json.dumps([data]))
        inspect = job(
            "print(json.dumps({'ok':True,'traits':['verified-table-ready',"
            + repr(context)
            + "]}))",
            prepare_table={"input": "source.json", "fields": ["name", "sku"]},
        )
        inspect["workflow"]["task_id"] = "check-" + str(i)
        route = {
            "interface": "route-export-v1",
            "choices": ["extract"],
            "requires": {"extract": ["verified-table-ready"]},
        }
        if select:
            route["select"] = "extract"
        action = job(EXPORT, prepare_table=inspect["workflow"]["prepare_table"])
        action["workflow"]["task_id"] = "extract-" + str(i)
        default = job("print(json.dumps({'ok':True}))")
        default["workflow"]["task_id"] = "default-" + str(i)
        publish = job(
            "src=Path(json.loads(os.environ['MD_SEQUENCE_ARTIFACTS'])[0]); "
            "Path('delivery.json').write_bytes(src.read_bytes()); "
            "print(json.dumps({'ok':True,'artifacts':['delivery.json']}))",
            owner="prism",
            outputs=["delivery.json"],
        )
        stages = {
            "inspect": {
                "task": inspect,
                "decision": route,
                "fallback": "default",
                "observe": ["verified-table-ready", "plain", "extra", "other"],
            },
            "extract": {
                "task": action,
                "fallback": "publish",
                "decision": {"interface": "route-delivery-v1", "choices": ["default"]},
            },
            "publish": {"task": publish, "terminal": True},
            "default": {"task": default, "terminal": True},
        }
        result = run_sequence(
            {"require": ["artifact"], "start": "inspect", "stages": stages}, runner
        )
        trace = Path(result["transitions"][-1]["trace_path"])
        passed = result["ok"] and delivered(trace) == [{"name": "sample", "sku": i}]
        return {"execution": result["decisions"][0], "passed": passed}

    def pairs(split, indices):
        return [
            {
                "split": split,
                "verified": True,
                "baseline": run(i, kind),
                "candidate": run(i, kind, True),
            }
            for i in indices
            for kind in ["plain" if i % 2 else "extra"]
        ]

    p = execution.manage(bank, "molcat", "propose", pairs("dev", range(10, 14)))
    assert p["recipe"]["generalized"] and p["recipe"]["when"] == ["verified-table-ready"]
    change = execution.manage(
        bank, "molcat", "validate", pairs("validation", range(14, 20)), p["id"]
    )
    assert change["action"] == "admit"
    assert not run(20, "other")["passed"]
    fresh = bank.parent / "next"
    install_profile("codex", "lead-e2e", fresh, transfer_bank=bank)
    monkeypatch.chdir(fresh)
    runner = SubagentRunner(fresh / "runs")
    unseen = run(21, "other")
    assert unseen["passed"] and unseen["execution"]["source"] == "auto"
    assert unseen["execution"]["rule"] == p["id"]
    unknown = run(22, "other", available=False)
    assert not unknown["passed"] and unknown["execution"]["rule"] is None
    assert unknown["execution"]["traits"] == ["other"]


def test_required_filename_and_checks_survive_no_rule_and_explicit_steps(tmp_path):
    runner = SubagentRunner(tmp_path / "runs")
    wrong = job(
        "Path('log').write_text('log'); print(json.dumps({'ok':True,'artifacts':['log']}))",
        outputs=["final"],
        steps=[],
    )
    status, path, trace = dispatch(runner, wrong)
    assert status["status"] == "error" and "missing_output" in status["warnings"]
    assert not trace["execution"]["raw_ok"]
    assert "missing_output" in verify_execution(path, tmp_path)["failures"]
    trace["delivery"]["outputs"] = []
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="delivery contract"):
        verify_execution(path, tmp_path)
    for invalid in ({"require": ["other"]}, {"outputs": ["../file"]}, {"native_report": "x"}):
        with pytest.raises(ValueError, match="contract"):
            dispatch(runner, job("raise AssertionError", **invalid))


def recovery_graph():
    def stage(name, script, **config):
        task = job(script)
        task["workflow"].update(task_id=name, interface=name + "-v1")
        return {"task": task, **config}

    return {
        "start": "load",
        "checkpoint": "replay",
        "require": ["artifact"],
        "stages": {
            "load": stage(
                "load",
                "Path('data').write_text('original'); "
                "print(json.dumps({'ok':True,'artifacts':['data']}))",
                fallback="quick",
                decision={"interface": "route-publish-v1", "choices": ["full"]},
            ),
            "quick": stage(
                "quick",
                "print(json.dumps({'ok':True,'artifacts':[]}))",
                terminal=True,
                on_missing="full",
            ),
            "full": stage(
                "full",
                "src=Path(json.loads(os.environ['MD_SEQUENCE_ARTIFACTS'])[0]); "
                "Path('final').write_text(src.read_text()); "
                "print(json.dumps({'ok':True,'artifacts':['final']}))",
                terminal=True,
            ),
        },
    }


def test_one_explicit_repair_preserves_input_and_never_teaches_a_false_win(tmp_path):
    runner = SubagentRunner(tmp_path / "runs")
    graph = recovery_graph()
    result = run_sequence(graph, runner)
    assert result["ok"] and result["execution"]["ineligible"]
    attempts = result["transitions"]
    assert [t["stage"] for t in attempts] == ["load", "quick", "full"]
    assert attempts[1]["matched"] == "on_missing"
    final = Path(attempts[-1]["trace_path"]).parent / "workspace/final"
    assert final.read_text() == "original"
    assert run_sequence(graph, runner) == result
    del graph["checkpoint"]
    assert run_sequence(graph | {"max_stages": 2}, runner)["reason"] == "max_stages"
    graph["stages"]["full"]["on_missing"] = "quick"
    with pytest.raises(ValueError, match="on_missing"):
        run_sequence(graph, runner)


@pytest.mark.parametrize(
    "defect",
    [
        "print(json.dumps({'ok':False}))",
        "print(json.dumps({'ok':True,'artifacts':['missing']}))",
        "print(json.dumps({'ok':True})); sys.exit(1)",
        "print(json.dumps({'ok':True})); Path(json.loads(os.environ['MD_SEQUENCE_ARTIFACTS'])[0]).write_text('changed')",
    ],
)
def test_repair_never_bypasses_a_failure_or_changed_input(tmp_path, defect):
    graph = recovery_graph()
    graph["stages"]["quick"]["task"]["command"][-1] = (
        "import sys,os,json; from pathlib import Path; " + defect
    )
    result = run_sequence(graph, SubagentRunner(tmp_path / "runs"))
    assert not result["ok"] and len(result["transitions"]) == 2


@pytest.mark.parametrize(
    ("owner", "report", "finding"),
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
def test_native_veto_applies_to_standalone_and_independent_replay(
    tmp_path, monkeypatch, owner, report, finding
):
    for rel in ("molorigin/src", "molcat/src", "prism"):
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / rel))
    task = job(
        f"Path('report').write_text({json.dumps(report)!r}); "
        "print(json.dumps({'ok':True,'artifacts':['report'],'traits':['review_clear']}))",
        owner,
        outputs=["report"],
        native_report="report",
    )
    receipt, path, trace = dispatch(SubagentRunner(tmp_path / "runs"), task)
    assert receipt["status"] == "error" and "review_required" in receipt["warnings"]
    assert finding in trace["review"]["required"]
    assert not verify_execution(path, Path.cwd())["ok"]
