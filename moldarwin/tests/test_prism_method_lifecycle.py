"""Exercise supervised PRISM jobs using only file fixtures and Bash markers."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from test_pillar_runners import FLAT_2D_SDF, MOL_LAB_ROOT, _write_prism_inputs

from md_harness.dispatch.subagent_runner import validate_receipt

RUNNER = MOL_LAB_ROOT / "prism" / "runner.py"
OPTIONS = {
    "mmpbsa": ["--mmpbsa-traj", "1.5", "--gmx2amber"],
    "pmf": [
        "--pull-vector",
        "7",
        "9",
        "--pull-mode",
        "whole_protein",
        "--box-extension",
        "0.0",
        "0.0",
        "1.0",
        "--umbrella-time",
        "2.0",
        "--umbrella-spacing",
        "0.2",
        "--wham-begin",
        "0",
        "--wham-bootstrap",
        "3",
    ],
    "rest2": [
        "--t-ref",
        "300.0",
        "--t-max",
        "325.0",
        "--replica-number",
        "2",
        "--rest2-cutoff",
        "0.6",
    ],
}
# Use arrays, pipefail and [[...]] to detect accidental execution through /bin/sh.
PROLOGUE = """\
set -euo pipefail
names=( "$0" )
[[ -z "$CUDA_VISIBLE_DEVICES" ]]
basename "${names[0]}" >> ../executed
"""
DRIVERS = {
    "mmpbsa": {
        "mmpbsa_run.sh": "echo 'DELTA TOTAL -3.2 0.1' > FINAL_RESULTS_MMPBSA.dat\n",
    },
    "pmf": {
        "smd_run.sh": "echo ready > smd.done\n",
        "umbrella_run.sh": """\
[[ $(cat smd.done) == ready ]]
mkdir -p umbrella
printf '0 1\\n1 2\\n' > umbrella/pmf.xvg
printf '0 1 1\\n1 1 2\\n' > umbrella/histo.xvg
""",
    },
    "rest2": {
        "rest2_run.sh": """\
for d in replica_0 replica_1; do
    mkdir -p "$d"
    printf 'Repl ex 0 x 1\\nFinished mdrun\\n' > "$d/prod.log"
done
""",
    },
}
FAKE_BUILDER = """
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
out = Path(args[args.index("-o") + 1])
assert Path.cwd() == out
assert not os.environ["CUDA_VISIBLE_DEVICES"]
assert Path(args[args.index("-lf") + 1]).is_file()
(out / "argv.json").write_text(json.dumps(args))
(out / "localrun.sh").write_text("touch wrong-method")
method, scripts = json.loads(Path(__file__).with_suffix(".json").read_text())
assert "--" + method in args
base = out / ("GMX_PROLIG_" + method.upper())
base.mkdir(exist_ok=True)
if method == "fep":
    sys.path.insert(0, args_root)
    from prism.fep.gromacs.mdp_templates import write_fep_mdps
    hybrid = base / "common/hybrid/hybrid.itp"
    hybrid.parent.mkdir(parents=True)
    hybrid.write_text("[ atoms ]\\n1 C 1 HYB C1 1 0 12 C 0 12\\n")
    for name in ("bound", "unbound"):
        mdps = base / name / "repeat1/mdps"
        mdps.mkdir(parents=True)
        write_fep_mdps(mdps, lambda_windows=2, leg_name=name, config={"simulation": {"temperature": 300.0}})
    protocol = json.loads((base / "bound/repeat1/mdps/lambda_schedule.json").read_bytes())
    (base / "fep_scaffold.json").write_text(json.dumps({"lambda_windows": 2, "protocol": protocol}))
for name, text in scripts.items():
    (base / name).write_text(text)
"""


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _invoke(tmp: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for name in ("MOLDARWIN_LEDGER_DIR", "PRISM_FEP_MODE", "BASH_ENV"):
        env.pop(name, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(MOL_LAB_ROOT / "moldarwin" / "src")
    return subprocess.run(
        [sys.executable, str(RUNNER), *args, "--jobs-dir", str(tmp / "jobs"), "--json"],
        capture_output=True,
        text=True,
        timeout=40,
        cwd=tmp,
        env=env,
    )


def _cli(tmp: Path, *args: str, rc: int = 0) -> dict[str, Any]:
    proc = _invoke(tmp, *args)
    assert proc.returncode == rc, (proc.stdout, proc.stderr)
    receipt = json.loads(proc.stdout)
    assert not validate_receipt(receipt)
    assert receipt["role"] == "prism"
    return receipt


def _launch(
    tmp: Path,
    method: str,
    *,
    scripts: dict[str, str] | None = None,
    execute: bool = True,
    wait: bool = True,
    rc: int = 0,
    extra: tuple[str, ...] = (),
) -> dict[str, Any]:
    protein, ligand = _write_prism_inputs(tmp)
    builder = tmp / "fake builder.py"
    builder.write_text(f"args_root = {str(MOL_LAB_ROOT / 'prism')!r}\n" + FAKE_BUILDER, encoding="utf-8")
    if scripts is None:
        scripts = DRIVERS[method]
    contents = {name: PROLOGUE + text for name, text in scripts.items()}
    builder.with_suffix(".json").write_text(json.dumps([method, contents]), encoding="utf-8")
    args = [
        method,
        "--protein",
        str(protein),
        "--ligand",
        str(ligand),
        "--output-dir",
        str(tmp / "out"),
        "--run-id",
        "trial",
        "--dry-run-gpu",
        "--cli-bin",
        shlex.join([sys.executable, str(builder)]),
    ]
    if method == "fep":
        mutant = tmp / "mutant.sdf"
        mutant.write_bytes(ligand.read_bytes())
        args.extend(["--mutant", str(mutant)])
    else:
        args.extend(["--parent-id", "parent-17", *OPTIONS[method]])
    if execute:
        args.append("--execute-driver")
    if wait:
        args.extend(["--wait", "--wait-timeout", "25"])
    receipt = _cli(tmp, *args, *extra, rc=rc)
    assert "gpu_dry_run_mode" in receipt["warnings"]
    assert receipt["metrics"]["detached"] is (not wait)
    assert receipt["metrics"]["gpu_ids"] == []
    return receipt


def _assert_summary(tmp: Path, method: str, receipt: dict[str, Any]) -> None:
    assert receipt["status"] == "ok"
    metrics = receipt["metrics"]
    assert metrics["stage"] == "completed" and metrics["method"] == method
    assert metrics["quality_passed"] and metrics["driver_executed"]
    assert metrics["prism_summary_extracted"] and metrics["driver_exit_code"] == 0
    summary = tmp / "out" / "prism_summary.json"
    artifact = next(a for a in receipt["artifacts"] if a["path"] == str(summary))
    assert artifact["sha256"] == hashlib.sha256(summary.read_bytes()).hexdigest()
    data = _load(summary)
    assert data["run_id"] == "trial"
    (record,) = data["records"]
    assert record["parent_id"] == "parent-17"
    assert record["result_type"] == f"prism_{method}"
    assert record["metadata"]["diagnostic_only"] is True
    if method == "mmpbsa":
        assert record["metadata"]["backend"] == "MMPBSA.py"
        assert record["metadata"]["sampling"] == "trajectory"
        assert record["metadata"]["trajectory_ns"] == 1.5


@pytest.mark.parametrize("method", OPTIONS)
def test_wait_executes_only_requested_drivers_and_passes_native_flags(
    tmp_path: Path, method: str
) -> None:
    receipt = _launch(tmp_path, method)
    _assert_summary(tmp_path, method, receipt)
    out = tmp_path / "out"
    argv = _load(out / "argv.json")
    assert argv == _load(out / "trace.json")["command"][2:]
    assert argv[argv.index(f"--{method}") + 1 :] == OPTIONS[method]
    assert (out / "executed").read_text().splitlines() == list(DRIVERS[method])
    assert not (out / "wrong-method").exists()


@pytest.mark.parametrize("method", OPTIONS)
def test_build_only_does_not_run_drivers_or_publish_evidence(tmp_path: Path, method: str) -> None:
    receipt = _launch(tmp_path, method, execute=False)
    assert receipt["status"] == "ok" and receipt["metrics"]["stage"] == "built"
    assert not receipt["metrics"].get("driver_executed")
    assert not (tmp_path / "out" / "executed").exists()
    assert not (tmp_path / "out" / "prism_summary.json").exists()


@pytest.mark.parametrize(
    "extra", ["--rest2", "-lff", "--ligand-forcefield=mmff", "--output", "--ligand-file"]
)
def test_managed_extra_arg_is_rejected_before_launch(tmp_path: Path, extra: str) -> None:
    protein, ligand = _write_prism_inputs(tmp_path)
    proc = _invoke(
        tmp_path,
        "pmf",
        "--protein",
        str(protein),
        "--ligand",
        str(ligand),
        "--output-dir",
        str(tmp_path / "out"),
        "--dry-run-gpu",
        "--cli-bin",
        "false",
        f"--extra-arg={extra}",
    )
    assert proc.returncode == 2 and "--extra-arg" in proc.stderr
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "jobs").exists()


def test_mmpbsa_flat_ligand_is_rejected_before_gpu_lease(tmp_path: Path) -> None:
    protein, ligand = _write_prism_inputs(tmp_path)
    ligand.write_text(FLAT_2D_SDF, encoding="utf-8")
    # A negative count would fail inside lease(), including in dry-run mode.
    receipt = _cli(
        tmp_path,
        "mmpbsa",
        "--protein",
        str(protein),
        "--ligand",
        str(ligand),
        "--output-dir",
        str(tmp_path / "out"),
        "--dry-run-gpu",
        "--cli-bin",
        "false",
        "--gpu-count",
        "-1",
        rc=1,
    )
    assert receipt["metrics"]["preflight_ok"] is False
    assert "flat_2d_sdf" in receipt["warnings"]
    assert _load(Path(receipt["trace_path"]))["stage_failed"] == "preflight"
    assert not (tmp_path / "jobs").exists()


@pytest.mark.parametrize("method", OPTIONS)
def test_detached_wait_and_status_recover_one_verified_result(tmp_path: Path, method: str) -> None:
    # Block the first driver on a file so the running-state check is independent of CPU speed.
    scripts = DRIVERS[method].copy()
    first = next(iter(scripts))
    scripts[first] = """
until [[ -f ../released ]]; do
    (( SECONDS < 20 )) || exit 9
    sleep 0.05
done
""" + scripts[first]
    try:
        job = _launch(tmp_path, method, scripts=scripts, wait=False)
        assert job["status"] == "running"
        assert _cli(tmp_path, "status", "trial")["status"] == "running"
    finally:
        (tmp_path / "out" / "released").touch()
    _assert_summary(tmp_path, method, _cli(tmp_path, "wait", "trial", "--timeout", "25"))
    _assert_summary(tmp_path, method, _cli(tmp_path, "status", "trial"))
    assert (tmp_path / "out" / "executed").read_text().splitlines() == list(DRIVERS[method])
    summary = tmp_path / "out" / "prism_summary.json"
    raw = Path(_load(summary)["records"][0]["metadata"]["artifacts"][0]["path"])
    original = raw.read_bytes()
    raw.write_text("changed")
    assert "invalid_prism_job_evidence" in _cli(tmp_path, "status", "trial", rc=1)["warnings"]
    raw.write_bytes(original)
    summary.write_text("{}")
    invalid = _cli(tmp_path, "status", "trial", rc=1)
    assert "invalid_prism_job_evidence" in invalid["warnings"]
    assert not invalid["metrics"].get("prism_summary_extracted")


@pytest.mark.parametrize(
    ("case", "warning"),
    [
        ("missing-driver", "driver_script_missing"),
        ("stale-driver", "stale_driver_script"),
        ("missing-results", "prism_lifecycle_failed"),
        ("stale-results", "stale_method_result"),
    ],
)
def test_rejects_missing_or_stale_driver_and_results(
    tmp_path: Path, case: str, warning: str
) -> None:
    base = tmp_path / "out" / "GMX_PROLIG_MMPBSA"
    base.mkdir(parents=True)
    scripts = {"mmpbsa_run.sh": "true\n"} if case.endswith("results") else {}
    if case == "stale-driver":
        (base / "mmpbsa_run.sh").write_text("touch should-not-run")
    if case == "stale-results":
        (base / "FINAL_RESULTS_MMPBSA.dat").write_text("DELTA TOTAL -7.0 0.1\n")
    receipt = _launch(tmp_path, "mmpbsa", scripts=scripts, rc=1)
    assert receipt["status"] == "error" and receipt["metrics"]["stage"] == "failed"
    assert warning in receipt["warnings"]
    assert not (base / "should-not-run").exists()
    assert not (base.parent / "wrong-method").exists()
    assert not (base.parent / "prism_summary.json").exists()


def test_pmf_stops_on_failed_first_script(tmp_path: Path) -> None:
    scripts = {**DRIVERS["pmf"], "smd_run.sh": "exit 17\n"}
    receipt = _launch(tmp_path, "pmf", scripts=scripts, rc=1)
    assert "driver_failed" in receipt["warnings"]
    assert receipt["metrics"]["driver_exit_code"] == 17
    assert (tmp_path / "out" / "executed").read_text().splitlines() == ["smd_run.sh"]
    assert "driver_failed" in _cli(tmp_path, "wait", "trial", rc=1)["warnings"]


def test_bad_rest2_quality_fails_even_after_successful_driver(tmp_path: Path) -> None:
    scripts = {"rest2_run.sh": DRIVERS["rest2"]["rest2_run.sh"].replace("0 x 1", "0   1")}
    receipt = _launch(tmp_path, "rest2", scripts=scripts, rc=1)
    assert receipt["metrics"]["driver_exit_code"] == 0
    assert receipt["metrics"]["quality_passed"] is False
    assert "method_quality_failed" in receipt["warnings"]
    assert _cli(tmp_path, "status", "trial", rc=1)["status"] == "error"


@pytest.mark.parametrize("explicit", [True, False])
def test_fep_repex_reaches_bash_and_survives_status(tmp_path: Path, explicit: bool) -> None:
    default = "standard" if explicit else "repex"
    scripts = {"run_fep.sh": 'echo "${PRISM_FEP_MODE:-' + default + '}" > ../fep-mode\n'}
    extra = ("--fep-mode", "repex") if explicit else ()
    receipt = _launch(tmp_path, "fep", scripts=scripts, extra=extra, rc=1)
    assert (tmp_path / "out" / "fep-mode").read_text().strip() == "repex"
    for result in (receipt, _cli(tmp_path, "status", "trial", rc=1)):
        assert result["metrics"]["fep_mode"] == "repex"
        assert result["metrics"]["driver_executed"]
        assert not result["metrics"].get("prism_summary_extracted")
        assert "missing_physics_summary" in result["warnings"]


def test_fep_build_only_preserves_requested_mode_for_inspection(tmp_path: Path) -> None:
    receipt = _launch(
        tmp_path,
        "fep",
        scripts={"run_fep.sh": "exit 1\n"},
        execute=False,
        extra=("--fep-mode", "repex"),
    )
    for result in (receipt, _cli(tmp_path, "status", "trial"), _cli(tmp_path, "wait", "trial")):
        assert result["status"] == "ok"
        assert result["metrics"]["fep_mode"] == "repex"
        assert result["metrics"]["stage"] == "built"
        assert result["metrics"]["topology_l0_passed"] is True
        assert result["metrics"]["scientific_validation"] == "not_run"
        assert result["metrics"]["temp_k"] == 300
        assert not result["metrics"].get("prism_summary_extracted")
        assert not result["metrics"].get("driver_executed")
    assert not (tmp_path / "out" / "executed").exists()


def test_fep_second_launch_preserves_old_endpoint_identity(tmp_path: Path) -> None:
    scripts = {"run_fep.sh": "exit 0\n"}
    _launch(tmp_path, "fep", scripts=scripts, execute=False, extra=("--from-id", "Z", "--to-id", "A"))
    original = (tmp_path / "out" / "preflight.json").read_bytes()
    result = _cli(
        tmp_path, "fep", "--protein", str(tmp_path / "protein.pdb"),
        "--reference", str(tmp_path / "mutant.sdf"), "--mutant", str(tmp_path / "ligand_3d_h.sdf"),
        "--from-id", "A", "--to-id", "Z", "--output-dir", str(tmp_path / "out"),
        "--cli-bin", shlex.join([sys.executable, str(tmp_path / "fake builder.py")]), "--dry-run-gpu", rc=1,
    )
    assert "stale_fep_output" in result["warnings"]
    assert "gpu_dry_run_mode" not in result["warnings"]
    assert (tmp_path / "out" / "preflight.json").read_bytes() == original
    assert not (tmp_path / "out" / "executed").exists()
    assert _cli(tmp_path, "status", "trial")["metrics"]["stage"] == "built"


@pytest.mark.parametrize("ligand_ff", ["mmff", "match", "hybrid"])
def test_local_only_blocks_swissparam_methods_before_lease(tmp_path: Path, ligand_ff: str) -> None:
    protein, ligand = _write_prism_inputs(tmp_path)
    receipt = _cli(
        tmp_path,
        "mmpbsa",
        "--protein",
        str(protein),
        "--ligand",
        str(ligand),
        "--output-dir",
        str(tmp_path / "out"),
        "--ligand-ff",
        ligand_ff,
        "--local-only",
        "--gpu-count",
        "-1",
        rc=1,
    )
    assert "external_forcefield_upload_blocked" in receipt["warnings"]
    assert not (tmp_path / "jobs").exists()


def test_bash_does_not_mask_an_early_driver_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(globals(), "PROLOGUE", "")
    scripts = {"mmpbsa_run.sh": "false\necho 'DELTA TOTAL -3.2' > FINAL_RESULTS_MMPBSA.dat\n"}
    receipt = _launch(tmp_path, "mmpbsa", scripts=scripts, rc=1)
    assert "driver_failed" in receipt["warnings"]
    assert not (tmp_path / "out" / "prism_summary.json").exists()
