"""Verify MolCat identities at PRISM preflight, worker serialization and later readout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_pillar_runners import MOL_LAB_ROOT, VALID_3D_H_SDF, _load_module, _write_prism_inputs

from md_harness.dispatch.gpu_lease import GpuLeaseManager
from md_harness.dispatch.job_manager import JobManager


def _record(parent: str | None) -> str:
    if parent is None:
        return VALID_3D_H_SDF
    fields = f">  <MOLCAT_PARENT_ID>\n{parent}\n\n>  <MOLCAT_SOURCE_ID>\nsource-99\n\n"
    return VALID_3D_H_SDF.replace("$$$$", fields + "$$$$")


@pytest.fixture
def runner():
    return _load_module("prism_ids_runner", MOL_LAB_ROOT / "prism" / "runner.py")


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch):
    """Capture a launch without accessing a device, spawning a job or invoking PRISM."""
    spec: dict[str, Any] = {}

    def lease(*args, **kwargs):
        return {"lease": {"dry_run": True, "gpu_ids": [], "lease_id": "dummy"}}

    def launch(self, argv, **kwargs):
        spec.update(json.loads(argv[-1]))
        return {
            "job": {
                "status": "running",
                "job_id": kwargs["job_id"],
                "metadata": kwargs["metadata"],
                "stdout_path": "stdout.log",
                "stderr_path": "stderr.log",
            }
        }

    monkeypatch.delenv("MOLDARWIN_LEDGER_DIR", raising=False)
    monkeypatch.setattr(GpuLeaseManager, "lease", lease)
    monkeypatch.setattr(JobManager, "launch", launch)
    return spec


def _run(runner, tmp: Path, method: str, *inputs: str):
    args = runner.build_parser().parse_args(
        [
            method,
            "--protein",
            str(tmp / "protein.pdb"),
            "--output-dir",
            str(tmp / "out"),
            "--jobs-dir",
            str(tmp / "jobs"),
            "--execute-driver",
            "--dry-run-gpu",
            *inputs,
        ]
    )
    return runner.run_prism(args)


@pytest.mark.parametrize("method", ["md", "mmpbsa", "pmf", "rest2"])
def test_native_parent_survives_worker_and_separate_readout(
    tmp_path: Path, runner, worker, method: str
):
    _, ligand = _write_prism_inputs(tmp_path)
    ligand.write_text(_record("parent-42"))
    receipt = _run(runner, tmp_path, method, "--ligand", str(ligand))
    assert receipt["status"] == "running"
    assert worker["options"]["parent_id"] == "parent-42"
    root = tmp_path / "out"
    assert runner._parse_md_dir_spec(str(root), None, method)[0] == "parent-42"
    folder = root / f"GMX_PROLIG_{method.upper()}"
    assert runner._parse_md_dir_spec(str(folder), None, method)[0] == "parent-42"
    assert runner._parse_md_dir_spec(str(root), "explicit", method)[0] == "explicit"
    assert runner._parse_md_dir_spec(f"other={root}", None, method)[0] == "other"


@pytest.mark.parametrize("override", [False, True])
def test_ordered_fep_ids_match_endpoint_paths(tmp_path: Path, runner, worker, override: bool):
    _, ref = _write_prism_inputs(tmp_path)
    ref.write_text(_record("parent-Z"))
    mutant = tmp_path / "other.sdf"
    mutant.write_text(_record("parent-A"))
    handoff = tmp_path / "extra.sdf"
    handoff.write_text(_record("unrelated"))
    extra = ["--to-id", "manual"] if override else []
    receipt = _run(
        runner,
        tmp_path,
        "fep",
        "--reference",
        str(ref),
        "--mutant",
        str(mutant),
        "--handoff",
        str(handoff),
        *extra,
    )
    assert receipt["status"] == "running"
    assert worker["options"]["from_id"] == "parent-Z"
    target = "manual" if override else "parent-A"
    assert worker["options"]["to_id"] == target
    root = tmp_path / "out"
    assert runner._parse_fep_dir_spec(str(root), None, None, single_edge=True)[:2] == (
        "parent-Z",
        target,
    )
    assert runner._parse_fep_dir_spec(str(root), "edited", None, single_edge=True)[:2] == (
        "edited",
        target,
    )


@pytest.mark.parametrize("other", ["parent-B", None])
def test_ambiguous_molcat_ids_rejected_before_lease(
    tmp_path: Path, runner, worker, monkeypatch, other
):
    _, ligand = _write_prism_inputs(tmp_path)
    ligand.write_text(_record("parent-A") + _record(other))
    with monkeypatch.context() as context:
        context.setattr(
            GpuLeaseManager, "lease", lambda *a, **k: pytest.fail("unexpected GPU lease")
        )
        receipt = _run(runner, tmp_path, "md", "--ligand", str(ligand))
    assert receipt["status"] == "error"
    assert receipt["metrics"]["preflight_code"] == "AMBIGUOUS_MOLCAT_PARENT_ID"
    assert not worker
    receipt = _run(runner, tmp_path, "md", "--ligand", str(ligand), "--parent-id", "explicit")
    assert receipt["status"] == "running"
    assert worker["options"]["parent_id"] == "explicit"


def test_untagged_inputs_keep_legacy_defaults(tmp_path: Path, runner, worker):
    _, ligand = _write_prism_inputs(tmp_path)
    receipt = _run(runner, tmp_path, "md", "--ligand", str(ligand))
    assert receipt["status"] == "running"
    assert worker["options"]["parent_id"] is None
    assert runner._parse_md_dir_spec(str(tmp_path / "out"), None)[0] is None


def test_fep_shared_parent_requires_disambiguation(tmp_path: Path, runner, worker):
    _, ref = _write_prism_inputs(tmp_path)
    mutant = tmp_path / "other.sdf"
    ref.write_text(_record("shared"))
    mutant.write_text(_record("shared"))
    inputs = ["--ligand", str(ref), "--ligand", str(mutant)]
    receipt = _run(runner, tmp_path, "fep", *inputs)
    assert receipt["metrics"]["preflight_code"] == "AMBIGUOUS_MOLCAT_PARENT_ID"
    assert not worker
    receipt = _run(runner, tmp_path, "fep", *inputs, "--from-id", "original", "--to-id", "other")
    assert receipt["status"] == "running"
    assert worker["options"]["from_id"] == "original"
    assert worker["options"]["to_id"] == "other"


def test_standalone_readout_reports_original_molcat_id(tmp_path: Path, runner, worker):
    _, ligand = _write_prism_inputs(tmp_path)
    ligand.write_text(_record("parent-42"))
    _run(runner, tmp_path, "mmpbsa", "--ligand", str(ligand))
    data = tmp_path / "out" / "GMX_PROLIG_MMPBSA"
    data.mkdir()
    (data / "FINAL_RESULTS_MMPBSA.dat").write_text("DELTA TOTAL -3.2 0.1\n")
    dest = tmp_path / "readout"
    args = runner.build_parser().parse_args(
        ["readout", "--mmpbsa-dir", str(data), "--output-dir", str(dest)]
    )
    assert runner.run_prism(args)["status"] == "ok"
    summary = json.loads((dest / "prism_summary.json").read_text())
    assert summary["records"][0]["parent_id"] == "parent-42"
