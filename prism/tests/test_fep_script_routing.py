"""Verify the GPU assignment seen by child processes of the native FEP scripts."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from prism.fep.modeling.script_writer import write_root_scripts


def _fake_tools(directory: Path) -> None:
    # Use an isolated PATH so a real simulation or MPI executable cannot be reached.
    directory.mkdir()
    for tool in ("bash", "dirname", "basename", "mkdir", "rm", "seq", "awk", "find", "wc", "sleep"):
        (directory / tool).symlink_to(shutil.which(tool))
    (directory / "gmx").write_text(
        """#!/usr/bin/env bash
set -eu
if [[ $1 == grompp ]]; then exit 0; fi
[[ $1 == mdrun && $2 == -deffnm ]]
printf '%s' "$CUDA_VISIBLE_DEVICES" > "$3.devices"
: > "$3.gro"
"""
    )
    (directory / "mpirun").write_text(
        """#!/usr/bin/env bash
set -eu
printf '%s\\n' "$CUDA_VISIBLE_DEVICES" "$@" > mpi.args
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
            (window / "npt_short.gro").touch()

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
        if mode == "standard":
            assert not (leg / "mpi.args").exists()
            for i in range(2):
                assert (leg / f"window_{i}" / "prod.devices").read_text() == devices[i % len(devices)]
        else:
            visible, *argv = (leg / "mpi.args").read_text().splitlines()
            assert visible == leased
            assert "gmx_mpi" in argv and "-multidir" in argv
            assert argv[argv.index("-gpu_id") + 1] == "".join(str(i) for i in range(len(devices)))
