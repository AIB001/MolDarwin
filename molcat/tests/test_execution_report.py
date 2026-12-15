"""Offline execution evidence checks with the real local CLI and pillar adapter."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any

import pytest

from molcat import runner
from molcat.cascade import build_intent_cascade
from molcat.cli import main, verify_cascade_execution
from molcat.errors import PipelineError

_CORE = {
    "structure_validity",
    "physchem_window",
    "druglike_ro5_qed",
    "alerts_rdkit",
    "synthesis_sa_score",
}


@pytest.fixture
def cpu_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> dict[str, Any]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MOLDARWIN_LEDGER_DIR", raising=False)
    src = Path(__file__).resolve().parents[1] / "src"
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(src), os.getenv("PYTHONPATH", "")]))
    library = tmp_path / "input.csv"
    library.write_text("id,smiles\nitem1,CC(=O)Oc1ccccc1C(=O)O\nitem2,CC\n", encoding="utf-8")
    config = tmp_path / "plan.json"
    initial, _ = build_intent_cascade(include_docking=False)
    args = ["init-cascade", "--no-docking", "--output", str(config), "--json"]
    reference = tmp_path / "references.csv"
    reference.write_text("id,smiles\nreference1,CCO\n", encoding="utf-8")
    args.extend(
        [
            "--enable",
            "reference_similarity",
            "--set",
            f"reference_similarity.reference_path={reference}",
        ]
    )
    for tier in initial.tiers:
        for c in tier.active_criteria:
            if c.id not in _CORE:
                args.extend(["--disable", c.id])
    assert main(args) == 0
    capsys.readouterr()
    return dict(
        config_path=config,
        library=library,
        workspace=tmp_path / "ws",
        working_dir=tmp_path,
        id_column="id",
        run_id="proof",
    )


def _args(options: dict[str, Any]) -> list[str]:
    return [
        "screen",
        "--config",
        str(options["config_path"]),
        "--library",
        str(options["library"]),
        "--id-column",
        options["id_column"],
        "--workspace",
        str(options["workspace"]),
        "--device",
        "cpu",
        "--workers",
        "1",
        "--run-id",
        options["run_id"],
        "--json",
    ]


def test_pillar_executes_native_config_and_exports_verified_artifact(
    cpu_screen: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    options = cpu_screen
    export = options["working_dir"] / "export.smi"
    rc = runner.main(
        [
            "--spec",
            str(options["config_path"]),
            "--library",
            str(options["library"]),
            "--workspace",
            str(options["workspace"]),
            "--run-id",
            "proof",
            "--cli-bin",
            shlex.join([sys.executable, "-m", "molcat"]),
            "--extra-arg=--id-column=id",
            "--extra-arg=--workers=1",
            "--extra-arg=--device=cpu",
            "--export-output",
            str(export),
            "--json",
        ]
    )
    receipt = json.loads(capsys.readouterr().out)
    assert rc == 0 and receipt["status"] == "ok", receipt["summary"]
    assert receipt["metrics"]["input_count"] == 2
    assert receipt["metrics"]["passed_count"] == 1
    assert "item1" in export.read_text() and "item2" not in export.read_text()
    (ref,) = (r for r in receipt["artifacts"] if r.get("name") == "module_execution_report")
    report = Path(ref["path"])
    assert hashlib.sha256(report.read_bytes()).hexdigest() == ref["sha256"]
    _, verified = verify_cascade_execution(**options)
    assert verified == json.loads(report.read_bytes())
    assert verified["status"] == "SUCCEEDED"
    assert verified["requested"] == ["reference_similarity"]
    assert "ring_topology" in {r["id"] for r in verified["skipped"]}
    by_id = {stage["stage_id"]: stage for stage in verified["stages"]}
    assert by_id["reference_similarity"]["status"] == "SUCCEEDED"
    assert by_id["reference_similarity"]["tier_id"] == "t5_similarity"
    assert by_id["physchem_window"]["removed"] == 1
    assert by_id["druglike_ro5_qed"]["settings"]["minimum_qed"] == 0.3
    assert by_id["synthesis_sa_score__gate"]["role"] == "threshold"
    assert all(stage["output_ref"]["artifact_id"] for stage in verified["stages"])


def test_dry_run_cache_and_resume(
    cpu_screen: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    args = _args(cpu_screen)
    assert main([*args, "--dry-run"]) == 0
    assert "module_execution_report" not in json.loads(capsys.readouterr().out)
    assert not (cpu_screen["workspace"] / "reports").exists()
    assert main(args) == 0
    capsys.readouterr()
    second = {**cpu_screen, "run_id": "again"}
    assert main(_args(second)) == 0
    payload = json.loads(capsys.readouterr().out)
    path = Path(payload["module_execution_report"])
    before = path.read_bytes()
    assert hashlib.sha256(before).hexdigest() == payload["module_execution_report_sha256"]
    _, report = verify_cascade_execution(**second)
    assert {"CACHED", "SUCCEEDED"} == {s["status"] for s in report["stages"]}
    assert main(_args(second)) == 1
    capsys.readouterr()
    assert path.read_bytes() == before
    cpu_screen["library"].write_text("id,smiles\nother,CCC\n")
    assert main([*_args(second), "--resume"]) == 1
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "CASCADE_INPUT_CHANGED"
    with pytest.raises(PipelineError, match="verified run"):
        verify_cascade_execution(**second)


def test_failed_run_keeps_pending_and_error_states(
    cpu_screen: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    cpu_screen["library"].write_text("id,missing_column\ninvalid,abc\n")
    assert main(_args(cpu_screen)) == 1
    error = json.loads(capsys.readouterr().err)["error"]
    report = json.loads(Path(error["context"]["module_execution_report"]).read_bytes())
    assert report["status"] == "FAILED"
    assert report["error"]["code"] == error["code"]
    assert report["stages"][0]["status"] == "FAILED"
    assert report["stages"][-1]["status"] == "PENDING"
    assert report["stages"][-1]["rows"] is None
    with pytest.raises(ValueError, match="did not complete"):
        verify_cascade_execution(**cpu_screen)


def test_untrusted_progress_output_and_modified_artifact(
    cpu_screen: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from molcat.errors import MolCatError
    from molcat.runtime import LocalRunner

    run = LocalRunner.run

    def noisy_run(self: LocalRunner, *args: Any, **kwargs: Any) -> Any:
        print("backend progress")
        return run(self, *args, **kwargs)

    monkeypatch.setattr(LocalRunner, "run", noisy_run)
    assert main(_args(cpu_screen)) == 0
    streams = capsys.readouterr()
    assert "backend progress" in streams.err
    assert json.loads(streams.out)["status"] == "SUCCEEDED"
    local, proof = verify_cascade_execution(**cpu_screen)
    reference = proof["stages"][0]["output_ref"]
    artifact = local.store.artifact_directory(reference["artifact_id"])
    path = artifact / reference["file_paths"][0]
    with path.open("ab") as stream:
        stream.write(b"edited")
    with pytest.raises(MolCatError):
        verify_cascade_execution(**cpu_screen)
