"""Build and install an offline wheel outside the source checkout."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def test_installed_prism_wheel(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[1]
    project = tmp_path / "source"
    site = tmp_path / "installed"
    shutil.copytree(source / "prism", project / "prism", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("setup.py", "pyproject.toml", "README.md"):
        shutil.copyfile(source / name, project / name)

    def run(*args: str | Path) -> str:
        result = subprocess.run(
            args,
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(site), "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"},
            text=True,
            capture_output=True,
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    pip = (sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check", "--no-cache-dir")
    run(*pip, "wheel", "--no-index", "--no-deps", "--no-build-isolation", project)
    (wheel,) = tmp_path.glob("prism_md-*.whl")
    run(*pip, "install", "--no-index", "--no-deps", "--no-compile", "--target", site, wheel)

    # -S excludes any editable install or other packages from the test interpreter.
    run(
        sys.executable,
        "-S",
        "-c",
        """
from importlib.metadata import distribution
from pathlib import Path
import prism
from prism import physics_readout, runner

dist = distribution("prism-md")
assert dist.version == prism.__version__
assert dist.metadata["Requires-Python"] == ">=3.10"
assert any("md-harness" in dep and "runner" in dep for dep in dist.requires)
commands = {ep.name for ep in dist.entry_points if ep.group == "console_scripts"}
assert {"prism", "prism-builder", "prism-generate", "prism-runner"} <= commands
assert runner._load_physics_readout() is physics_readout
for module in (prism, runner, physics_readout):
    assert Path(module.__file__).resolve().parent == Path("installed/prism").resolve()
""",
    )
    module = json.loads(run(sys.executable, "-S", "-m", "prism.runner", "capabilities"))
    scripts = site / ("Scripts" if os.name == "nt" else "bin")
    entry = scripts / ("prism-runner.exe" if os.name == "nt" else "prism-runner")
    assert json.loads(run(entry, "capabilities")) == module
    assert {"md", "fep", "pmf", "rest2", "mmpbsa"} <= module["methods"].keys()

    for resource in (
        "configs/default_config.yaml",
        "configs/forcefield/amber14sb.ff/forcefield.itp",
        "analysis/resources/mknamd_fep_decomp_convergence.sh",
        "analysis/contact/javascript_code/assets/drawing_methods.js",
        "fep/analysis/templates/script.js",
        "fep/visualize/templates/body.html",
        "prompts/skills/cadd_workflow.md",
        "data/membrane_patches/manifest.json",
        "data/model_weights/manifest.json",
    ):
        assert (site / "prism" / resource).is_file(), resource
