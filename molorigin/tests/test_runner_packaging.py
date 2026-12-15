"""Verify that the runner works without the repository-level entry point."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def test_packaged_runner_is_self_contained(tmp_path: Path) -> None:
    package = Path(__file__).resolve().parents[1] / "src" / "molorigin"
    site = tmp_path / "site-packages"
    shutil.copytree(package, site / "molorigin", ignore=shutil.ignore_patterns("__pycache__"))
    env = {**os.environ, "PYTHONPATH": str(site)}
    for args in (
        [
            "-c",
            "from pathlib import Path; from molorigin import runner; "
            "assert Path(runner.__file__).resolve() == "
            "Path('site-packages/molorigin/runner.py').resolve(); "
            "assert callable(runner.main)",
        ],
        ["-m", "molorigin.runner", "--help"],
    ):
        result = subprocess.run(
            [sys.executable, "-B", *args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        if "--help" in args:
            assert "molorigin-runner" in result.stdout
            assert "probe" in result.stdout
