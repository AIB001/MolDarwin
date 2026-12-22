"""Verify the GPU assignment seen by child processes of the native FEP scripts."""

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from prism.fep.modeling.script_writer import write_root_scripts


def _fake_tools(directory: Path) -> None:
    # Use an isolated PATH so a real simulation or MPI executable cannot be reached.
    directory.mkdir()
    for tool in ("bash", "dirname", "basename", "mkdir", "rm", "seq", "awk", "mktemp", "mv"):
        (directory / tool).symlink_to(shutil.which(tool))
    (directory / "python").symlink_to(sys.executable)
    (directory / "gmx").write_text(
        r"""#!/usr/bin/env bash
set -eu
if [[ $1 == grompp ]]; then
    shift
    while [[ $# -gt 0 ]]; do
        if [[ $1 == -o ]]; then echo fresh > "$2"; fi
        shift
    done
    exit 0
fi
[[ $1 == mdrun && $2 == -deffnm ]]
[[ $(< "$3.tpr") == fresh ]]
printf '%s\n' "${3##*/}" >> stages
printf '%s' "$CUDA_VISIBLE_DEVICES" > "$3.devices"
echo fresh > "$3.gro"
case "${3##*/}" in
    em) echo "Maximum force = ${EM_FORCE:-10}" > "$3.log" ;;
    em_short) printf 'Maximum force = 4\nMaximum force = %s\n' "${SHORT_FORCE:-10}" > "$3.log" ;;
    prod) echo fresh > "${3%/*}/dhdl.xvg" ;;
esac
"""
    )
    (directory / "mpirun").write_text(
        """#!/usr/bin/env bash
set -eu
printf '%s\\n' "$CUDA_VISIBLE_DEVICES" "$@" > mpi.args
for window in window_*; do
    [[ $(< "$window/prod.tpr") == fresh ]]
    echo fresh > "$window/prod.gro"
    echo fresh > "$window/dhdl.xvg"
done
"""
    )
    for name in ("gmx", "mpirun"):
        (directory / name).chmod(0o755)


@pytest.mark.skipif(not shutil.which("bash"), reason="Native FEP scripts use Bash")
@pytest.mark.parametrize("mode", ["standard", "repex"])
@pytest.mark.parametrize("devices", [("3",), ("5", "2")])
def test_native_fep_scripts_route_leased_gpus(tmp_path: Path, mode: str, devices: tuple[str, ...]) -> None:
    tools = tmp_path / "bin"
    _fake_tools(tools)
    legs = [tmp_path / name / "repeat1" for name in ("bound", "unbound")]
    for leg in legs:
        (leg / "mdps").mkdir(parents=True)
        for i in range(2):
            (leg / "mdps" / f"prod_{i}.mdp").touch()
            window = leg / f"window_{i}"
            window.mkdir()
            for name in ("npt_short.gro", "prod.tpr", "prod.gro", "prod.cpt", "dhdl.xvg"):
                (window / name).write_text("old")

    layout = SimpleNamespace(root=tmp_path, bound_dir=legs[0], unbound_dir=legs[1])
    write_root_scripts(layout, {"replicas": 1, "execution": {"num_gpus": 4, "parallel_windows": 2}})
    leased = ",".join(devices)
    env = {
        "PATH": str(tools),
        "MOLDARWIN_GPU_IDS": leased,
        "CUDA_VISIBLE_DEVICES": leased,
        "PRISM_GPU_ID": devices[0],
        "PRISM_NUM_GPUS": str(len(devices)),
        "PRISM_PARALLEL_WINDOWS": str(len(devices)),
        "PRISM_FEP_MODE": mode,
        "PRISM_OMP_THREADS": "1",
    }
    for script in tmp_path.rglob("*.sh"):
        subprocess.run(["bash", "-n", script], env=env, check=True, timeout=10)
    subprocess.run(["bash", "run_fep.sh"], env=env, cwd=tmp_path, check=True, timeout=20)
    for leg in legs:
        assert (leg / "build" / "npt.devices").read_text() == leased
        assert (leg / "window_0/dhdl.xvg").read_text().strip() == "fresh"
        assert next((leg / ".prism-history").glob("*/window_0/dhdl.xvg")).read_text() == "old"
        if mode == "standard":
            assert not (leg / "mpi.args").exists()
            for i in range(2):
                assert (leg / f"window_{i}" / "prod.devices").read_text() == devices[i % len(devices)]
        else:
            visible, *argv = (leg / "mpi.args").read_text().splitlines()
            assert visible == leased
            assert "gmx_mpi" in argv and "-multidir" in argv
            assert argv[argv.index("-gpu_id") + 1] == "".join(str(i) for i in range(len(devices)))


@pytest.mark.parametrize("mode", ["standard", "repex"])
@pytest.mark.parametrize("stage,setting,next_stage", [("em", "EM_FORCE", "nvt"), ("em_short", "SHORT_FORCE", "npt_short")])
def test_failed_minimization_cannot_be_skipped_on_retry(tmp_path, mode, stage, setting, next_stage):
    tools = tmp_path / "bin"
    _fake_tools(tools)
    legs = [tmp_path / name / "repeat1" for name in ("bound", "unbound")]
    for leg in legs:
        (leg / "mdps").mkdir(parents=True)
        (leg / "mdps/prod_00.mdp").write_text("ref-t = 300\n")
    write_root_scripts(SimpleNamespace(root=tmp_path, bound_dir=legs[0], unbound_dir=legs[1]))
    leg = legs[0]
    env = {"PATH": str(tools), "PRISM_FEP_MODE": mode, "PRISM_PARALLEL_WINDOWS": "1", "PRISM_NUM_GPUS": "1"}
    command = ["bash", "run_fep.sh", "bound"]
    for attempt in (1, 2):
        failed = subprocess.run(command, env={**env, setting: "99999"}, cwd=tmp_path, timeout=10, capture_output=True)
        assert failed.returncode and b"99999" in failed.stderr
        calls = (leg / "stages").read_text().splitlines()
        assert calls.count(stage) == attempt and next_stage not in calls
        assert not (leg / "mpi.args").exists()
    assert any("99999" in p.read_text() for p in (leg / ".prism-history").rglob(f"{stage}.log"))
    subprocess.run(command, env=env, cwd=tmp_path, timeout=10, check=True)
    assert (leg / "stages").read_text().splitlines().count(stage) == 3
    assert (leg / "window_00/dhdl.xvg").is_file()
