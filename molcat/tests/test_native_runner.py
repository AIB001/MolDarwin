"""Check that the pillar runner and native CLI share a screening contract."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import sys
from pathlib import Path

import pytest

from molcat import runner
from molcat.cascade import CascadeConfig, build_intent_cascade, lower_cascade
from molcat.cli import main as cli_main
from molcat.pipeline import PipelineCompiler
from molcat.plugins import create_builtin_registry


def test_native_cascade_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Use the source tree for the real child process, even with another wheel installed.
    src = Path(__file__).resolve().parents[1] / "src"
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(src), os.getenv("PYTHONPATH", "")]))
    monkeypatch.delenv("MOLDARWIN_LEDGER_DIR", raising=False)
    config = tmp_path / "cascade.json"
    library = tmp_path / "library.csv"
    library.write_text("id,smiles\n", encoding="utf-8")
    workspace = tmp_path / "workspace"
    core = {
        "structure_validity",
        "physchem_window",
        "ring_topology",
        "druglike_ro5_qed",
        "alerts_rdkit",
        "synthesis_sa_score",
    }
    # Generate a CPU-only smoke plan irrespective of optional models on the host.
    base, _ = build_intent_cascade(include_docking=False)
    options = ["init-cascade", "--no-docking", "--output", str(config), "--json"]
    for tier in base.tiers:
        for criterion in tier.criteria:
            if criterion.id not in core:
                options.extend(["--disable", criterion.id])
    assert cli_main(options) == 0
    capsys.readouterr()
    original = config.read_bytes()
    assert (
        runner.main(
            [
                "--spec",
                str(config),
                "--library",
                str(library),
                "--workspace",
                str(workspace),
                "--run-id",
                "native",
                "--cli-bin",
                shlex.join([sys.executable, "-m", "molcat"]),
                "--dry-run",
                "--extra-arg=--device=cpu",
                "--json",
            ]
        )
        == 0
    )
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "ok"
    assert receipt["metrics"]["dry_run"] is True
    assert "passed_count" not in receipt["metrics"]
    assert len(receipt["artifacts"]) == 1
    assert receipt["artifacts"][0]["sha256"] == hashlib.sha256(original).hexdigest()
    trace = json.loads(Path(receipt["trace_path"]).read_text(encoding="utf-8"))
    assert Path(trace["compiled_cascade_path"]).read_bytes() == original
    assert [item["step"] for item in trace["steps"]] == ["doctor", "screen"]
    plan = trace["steps"][-1]["parsed"]
    assert plan["config_kind"] == "cascade"
    assert receipt["metrics"]["revision_id"] == plan["revision_id"]
    assert receipt["metrics"]["planned_stages"] == len(plan["stages"])
    assert core | {"synthesis_sa_score__gate"} <= set(plan["stages"])
    assert not (workspace / "runs" / "native.json").exists()


def test_explicit_cascade_rejects_unknown_fields_without_rewriting() -> None:
    config, _ = build_intent_cascade(include_docking=False)
    raw = config.model_dump(mode="json")
    assert runner.compile_filter_spec_to_cascade(raw) == raw
    criterion = raw["tiers"][0]["criteria"][0]
    criterion["plugin"] = criterion["backend"]
    with pytest.raises(ValueError, match="plugin"):
        runner.compile_filter_spec_to_cascade(raw)
    del criterion["plugin"]
    raw["schema_version"] = 3
    with pytest.raises(ValueError, match="schema_version"):
        runner.compile_filter_spec_to_cascade(raw)


def test_native_gpu_detection_ignores_disabled_and_cpu_steps() -> None:
    step = {"backend": "docking.unidock@0.1.0", "enabled": False}
    tier = {"criteria": [step, {"backend": "docking.rdkit_conformers@0.1.0"}]}
    config = {"tiers": [tier]}
    assert not runner.cascade_requires_gpu(config)
    step["enabled"] = True
    assert runner.cascade_requires_gpu(config) == ["criterion:docking.unidock@0.1.0"]
    tier["enabled"] = False
    assert not runner.cascade_requires_gpu(config)


def test_legacy_filter_compiles_with_the_native_pipeline() -> None:
    native = runner.compile_filter_spec_to_cascade(
        {
            "name": "legacy",
            "filters": [
                {
                    "id": "size",
                    "plugin": "descriptor.rdkit_properties@0.1.0",
                    "column": "mw",
                    "max": 500.0,
                }
            ],
            "finalize": {"export_format": "sdf", "top_n": 20},
        }
    )
    config = CascadeConfig.model_validate(native)
    assert config.finalize.target_count == 20
    settings = config.tiers[0].criteria[0].settings
    assert settings["mw_max"] == 500
    assert settings["mw_min"] is None
    assert settings["clogp_max"] is None
    registry = create_builtin_registry()
    lowered = lower_cascade(config, allow_missing_library=True, registry=registry)
    stages = PipelineCompiler(registry).compile(lowered.pipeline).stages
    assert stages[-1].plugin_key == "export.rdkit_sdf_shortlist@0.1.0"


@pytest.fixture
def completed_run(tmp_path: Path) -> dict[str, object]:
    stages = [
        {
            "stage_id": "input",
            "plugin_key": "source.delimited_smiles@0.1.0",
            "status": "SUCCEEDED",
            "output_ref": {"artifact_id": "sha256:" + "2" * 64},
        },
        {
            "stage_id": "standardize",
            "plugin_key": "chemistry.rdkit_standardize@0.1.0",
            "status": "CACHED",
            "output_ref": {"artifact_id": "sha256:" + "3" * 64},
        },
    ]
    common = {"run_id": "x", "revision_id": "a" * 64, "stages": stages, "status": "SUCCEEDED"}
    report = tmp_path / "module_execution_report.json"
    report.write_text(
        json.dumps({"schema": "molcat.module_execution/v1", **common}), encoding="utf-8"
    )
    return {
        **common,
        "config_kind": "cascade",
        "schema_version": "molcat.run/v1",
        "funnel": {"ingested": 5, "shortlisted": 0},
        "module_execution_report": str(report),
        "module_execution_report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
    }


def test_native_result_requires_completed_run_and_consumes_real_counts(
    tmp_path: Path, completed_run: dict[str, object]
) -> None:
    metrics, artifact = runner._screen_result(
        completed_run, workspace=tmp_path, run_id="x", dry_run=False, native=True
    )
    assert metrics["input_count"] == 5
    assert metrics["passed_count"] == 0
    assert artifact == {
        "name": "module_execution_report",
        "kind": "other",
        "path": completed_run["module_execution_report"],
        "sha256": completed_run["module_execution_report_sha256"],
    }
    for invalid in (
        None,
        {"ok": True},
        dict(completed_run, run_id="another"),
        dict(completed_run, status="FAILED"),
        dict(completed_run, status=None, stages=["one"]),
        dict(completed_run, module_execution_report_sha256="b" * 64),
    ):
        with pytest.raises(ValueError):
            runner._screen_result(
                invalid, workspace=tmp_path, run_id="x", dry_run=False, native=True
            )
    with pytest.raises(ValueError, match="missing"):
        runner._module_report_artifact(completed_run, tmp_path / "different-workspace")


@pytest.mark.parametrize("native", [True, False])
def test_native_screen_requires_module_report_even_for_legacy_input(
    tmp_path: Path, completed_run: dict[str, object], native: bool
) -> None:
    del completed_run["module_execution_report"]
    with pytest.raises(ValueError, match="missing"):
        runner._screen_result(
            completed_run, workspace=tmp_path, run_id="x", dry_run=False, native=native
        )


@pytest.mark.parametrize(
    "mismatch",
    [
        "schema",
        "run_id",
        "revision_id",
        "status",
        "stages",
        "stage_id",
        "plugin_key",
        "stage_status",
        "output_ref",
        "stage_order",
    ],
)
def test_module_evidence_must_match_native_screen(
    tmp_path: Path, completed_run: dict[str, object], mismatch: str
) -> None:
    report = tmp_path / "module_execution_report.json"
    changed = json.loads(report.read_text(encoding="utf-8"))
    if mismatch in changed:
        changed[mismatch] = None
    elif mismatch == "stage_order":
        changed["stages"].reverse()
    else:
        changed["stages"][0]["status" if mismatch == "stage_status" else mismatch] = None
    report.write_text(json.dumps(changed), encoding="utf-8")
    completed_run["module_execution_report_sha256"] = hashlib.sha256(
        report.read_bytes()
    ).hexdigest()
    with pytest.raises(ValueError, match="report"):
        runner._screen_result(
            completed_run, workspace=tmp_path, run_id="x", dry_run=False, native=True
        )


@pytest.mark.parametrize(
    "override",
    [
        "--config",
        "--conf=another",
        "-cfile",
        "-l",
        "-lother",
        "--lib",
        "--run-i=x",
        "--worksp",
        "--dry",
        "--resu",
        "--j",
        "--",
    ],
)
def test_runner_fields_cannot_be_overridden_by_extra_args(override: str) -> None:
    with pytest.raises(ValueError, match="Runner owns"):
        runner._validate_screen_extras([override])
    runner._validate_screen_extras(["--device", "cpu", "--workers=2", "--id-column", "id"])
