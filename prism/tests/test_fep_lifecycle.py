"""Synthetic FEP lifecycle checks; no PRISM builder, GROMACS or MPI processes."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from prism import physics_readout as phys
from prism import runner
from prism.fep.gromacs.mdp_templates import write_fep_mdps
from prism.fep_protocol import _read_mdp


def _scaffold(root):
    hybrid = root / "common/hybrid/hybrid.itp"
    hybrid.parent.mkdir(parents=True)
    hybrid.write_text("[ atoms ]\n1 C 1 HYB C1 1 0 12 C 0 12\n")
    (root / "run_fep.sh").write_text("exit 0\n")
    for leg in ("bound", "unbound"):
        directory = root / leg / "repeat1"
        (directory / "mdps").mkdir(parents=True)
        (directory / "topol.top").write_text('#include "../../common/hybrid/hybrid.itp"\n')
        write_fep_mdps(directory / "mdps", lambda_windows=2, leg_name=leg,
                       config={"simulation": {"temperature": 300.0, "production_time_ns": 5, "dt": 0.002}})
    protocol = json.loads((root / "bound/repeat1/mdps/lambda_schedule.json").read_bytes())
    (root / "fep_scaffold.json").write_text(json.dumps({"lambda_windows": 2, "protocol": protocol}))


def _outputs(root):
    for mdp in root.glob("*/repeat1/mdps/prod_*.mdp"):
        window = mdp.parent.parent / f"window_{mdp.stem[5:]}"
        window.mkdir()
        (window / "prod.out.mdp").write_text(mdp.read_text())
        (window / "dhdl.xvg").write_text('@ subtitle "T = 300.0 (K)"\n0 0\n')


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRISM_FEP_MODE", "standard")
    monkeypatch.delenv("MOLDARWIN_LEDGER_DIR", raising=False)
    for name in ("receptor.pdb", "ref.mol2", "mut.mol2", "settings.yml"):
        (tmp_path / name).write_text(name)
    args = runner.build_parser().parse_args([
        "fep", "--protein", "receptor.pdb", "--reference", "ref.mol2", "--mutant", "mut.mol2",
        "--from-id", "Z", "--to-id", "A", "--output-dir", str(tmp_path), "--fep-config", "settings.yml",
        "--harden-gmx2026", "--execute-driver",
    ])
    spec = {"options": vars(args), "state": str(tmp_path / runner._FEP_JOB), "run_id": "job-1", "command": ["build"]}
    root = tmp_path / "GMX_PROLIG_FEP"
    fixture = SimpleNamespace(spec=spec, root=root, build=_scaffold, run=_outputs, temperatures=[], calls=[])

    def fake_run(argv, **kwargs):
        fixture.calls.append(argv[0])
        if argv == ["build"]:
            fixture.build(root)
        else:
            assert argv == ["bash", "-e", str(root / "run_fep.sh")]
            fixture.run(root)
        return SimpleNamespace(returncode=0)

    def estimate(files, *, leg_dir, temp_k, discard_fraction):
        fixture.temperatures.append(temp_k)
        dg = 1.0 if "bound" in leg_dir.parts else 2.0
        return dict(dg_kcal_mol=dg, uncertainty_kcal_mol=0.1, overlap_min=0.3, adjacent_lambda_overlap=[0.3],
                    dg_first_half_kcal_mol=dg, dg_second_half_kcal_mol=dg, estimator="synthetic")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    monkeypatch.setattr(phys, "_try_estimate_leg_alchemlyb", estimate)
    return fixture


@pytest.mark.parametrize("override,steps", [(None, 2500000), (1.5, 750000)])
def test_effective_protocol_and_directed_reference(job, override, steps):
    job.spec["options"]["prod_ns"] = override
    assert runner._run_lifecycle(job.spec) == 0
    assert job.temperatures == [300, 300]
    for mdp in job.root.rglob("prod_*.mdp"):
        assert _read_mdp(mdp)["nsteps"] == str(steps)
    state = json.loads(Path(job.spec["state"]).read_text())
    assert state["effective_fep_production"]["nsteps"] == steps
    assert state["stage"] == "completed" and state["scientific_validation"] == "passed"
    assert state["hardening"]["fep_mdp_patch"]["prod_ns"] == override
    summary = json.loads(Path(state["summary"]).read_text())
    assert summary["run_id"] == "job-1"
    assert summary["fep_network"]["anchor_ligand"] == "Z" and summary["fep_network"]["reference_declared"]
    row, = summary["records"]
    assert row["parent_id"] == "A" and row["ddg_kcal_mol"] == -1
    assert row["metadata"]["temp_k"] == 300


@pytest.mark.parametrize("execute", [True, False])
@pytest.mark.parametrize("topology", [None, "", "[ atoms ]\n1 C 1 HYB C1 1 0 12 C 1 12\n"])
def test_missing_or_failed_topology_blocks_build_and_driver(job, execute, topology):
    def build(root):
        _scaffold(root)
        itp = root / "common/hybrid/hybrid.itp"
        if topology is None:
            itp.unlink()
        else:
            itp.write_text(topology)

    job.build = build
    job.spec["options"]["execute_driver"] = execute
    assert runner._run_lifecycle(job.spec) == 1
    state = json.loads(Path(job.spec["state"]).read_text())
    assert state["stage"] == "failed" and state["topology_l0_passed"] is False
    assert job.calls == ["build"] and not Path("prism_summary.json").exists()


def test_changed_endpoints_cannot_relabel_old_windows(job):
    _scaffold(job.root)
    _outputs(job.root)
    job.spec["options"].update(from_id="A", to_id="Z")
    assert runner._run_lifecycle(job.spec) == 1
    assert json.loads(Path(job.spec["state"]).read_text())["error"] == "STALE_FEP_OUTPUT"
    assert not job.calls and not Path("prism_summary.json").exists()
    assert len(list(job.root.rglob("dhdl.xvg"))) == 4


@pytest.mark.parametrize("problem", ["old_xvg", "missing_window", "changed_temperature", "changed_mdp", "changed_input"])
def test_inconsistent_run_never_publishes_summary(job, problem):
    def build(root):
        _scaffold(root)
        if problem == "old_xvg":
            _outputs(root)
        if problem == "changed_temperature":
            (root / "bound/repeat1/mdps/prod_01.mdp").write_text("ref_t = 310\n")

    def run(root):
        _outputs(root)
        if problem == "missing_window":
            next(root.rglob("dhdl.xvg")).unlink()
        if problem == "changed_mdp":
            next(root.rglob("prod_00.mdp")).write_text("ref-t = 300\nnsteps = 1\n")
        if problem == "changed_input":
            Path("settings.yml").write_text("new settings")

    job.build, job.run = build, run
    assert runner._run_lifecycle(job.spec) == 1
    if problem in {"old_xvg", "changed_temperature"}:
        assert job.calls == ["build"]
    assert not job.temperatures and not Path("prism_summary.json").exists()


@pytest.mark.parametrize("name", ["lambda_schedule.json", "npt_short_00.mdp", "prod_01.mdp"])
def test_inconsistent_final_protocol_blocks_driver(job, name):
    def build(root):
        _scaffold(root)
        path = root / "unbound/repeat1/mdps" / name
        if name.endswith(".json"):
            path.write_text("{}")
        else:
            path.write_text(path.read_text() + "\ninit_lambda_state = 0\n")

    job.build = build
    assert runner._run_lifecycle(job.spec) == 1
    assert job.calls == ["build"] and not job.temperatures


@pytest.mark.parametrize("name", ["ref.mol2", "settings.yml", "hybrid.itp", "topol.top", "prod_00.mdp",
                                  "lambda_schedule.json", "dhdl.xvg"])
def test_status_verifies_content_even_with_same_file_identity(job, name):
    assert runner._run_lifecycle(job.spec) == 0
    info = {"metadata": {"lifecycle": job.spec["state"], "mode": "fep", "run_id": "job-1"}}
    assert runner._stage_info(info, "ok", [], [])[0] == "ok"
    path = next(Path.cwd().rglob(name))
    stat = path.stat()
    path.write_bytes(b"X" + path.read_bytes()[1:])
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    warnings, artifacts = [], []
    status, metrics, _ = runner._stage_info(info, "ok", warnings, artifacts)
    assert status == "error" and metrics["scientific_validation"] == "unverified"
    assert warnings == ["invalid_prism_job_evidence"] and not artifacts


@pytest.mark.parametrize("change", ["reversed", "tampered", "different_temperature"])
def test_explicit_readout_checks_managed_run_before_extracting(job, change):
    assert runner._run_lifecycle(job.spec) == 0
    job.temperatures.clear()
    direction = "A:Z" if change == "reversed" else "Z:A"
    argv = ["readout", "--fep-dir", f"{direction}={job.root}", "--output-dir", "analysis"]
    if change == "tampered":
        next(job.root.rglob("dhdl.xvg")).write_text("different output")
    if change == "different_temperature":
        argv.extend(["--temp-k", "310"])
    result = runner.run_prism(runner.build_parser().parse_args(argv))
    assert result["status"] == "error" and "readout_extraction_failed" in result["warnings"]
    assert not job.temperatures and not Path("analysis/prism_summary.json").exists()


@pytest.mark.parametrize("temperature", ["-2", "NaN", "inf", "300 305"])
def test_invalid_thermostat_rejected(tmp_path, temperature):
    (tmp_path / "prod_00.mdp").write_text(f"ref-t = {temperature}\n")
    with pytest.raises(ValueError, match="TEMPERATURE"):
        runner._fep_temperature(tmp_path)


def test_xvg_only_temperature_and_conflicting_metadata(tmp_path):
    window = tmp_path / "bound/repeat1/window_00"
    window.mkdir(parents=True)
    (window / "prod.xvg").write_text('@ subtitle "T = 295.0 (K)"\n0 0\n')
    assert runner._fep_temperature(tmp_path) == 295
    (window / "prod.out.mdp").write_text("ref-t = 300\n")
    with pytest.raises(ValueError, match="TEMPERATURE"):
        runner._fep_temperature(tmp_path)


@pytest.mark.parametrize("second,anchor,warning", [(False, None, False), (True, None, True), (True, "Z", False)])
def test_readout_names_directed_reference_and_warns_for_undeclared_network(job, second, anchor, warning):
    _scaffold(job.root)
    _outputs(job.root)
    argv = ["readout", "--fep-dir", f"Z:A={job.root}", "--output-dir", "analysis"]
    if second:
        other = job.root.parent / "other"
        _scaffold(other)
        _outputs(other)
        argv.extend(["--fep-dir", f"A:B={other}"])
    if anchor:
        argv.extend(["--anchor-ligand", anchor])
    result = runner.run_prism(runner.build_parser().parse_args(argv))
    assert result["status"] == "ok"
    assert ("fep_reference_undeclared" in result["warnings"]) is warning
    net = json.loads(Path("analysis/prism_summary.json").read_text())["fep_network"]
    assert net["reference_declared"] is not warning
    if not warning:
        assert net["anchor_ligand"] == "Z"
    assert job.temperatures == [300, 300] * (1 + second)
