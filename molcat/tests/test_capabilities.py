"""Verify the agent-facing inventory and installed entry points offline."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from molcat.cascade import CRITERIA
from molcat.cascade.intent import _resolve_option
from molcat.cli import main
from molcat.plugins import create_builtin_registry


def test_capability_report_tracks_the_registry_and_enable_parser(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["capabilities", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    plugins = {item.key for item in create_builtin_registry().entries()}
    assert report["schema"] == "molcat.capabilities/v1"
    assert {"init-cascade", "doctor", "screen", "export", "audit-scores"} <= set(report["commands"])
    assert set(report["plugins"]) == plugins
    options = report["options"]
    assert report["counts"] == {
        "registered_plugins": len(plugins),
        "criteria": len(CRITERIA),
        "catalogue_options": sum(len(spec.options) for spec in CRITERIA),
        "registered_options": sum(o["adapter_registered"] for o in options.values()),
    }
    for spec in CRITERIA:
        for option in spec.options:
            item = options[option.id]
            assert item["criterion"] == spec.id
            if option.plugin_ref:
                assert item["plugin_ref"] in plugins
                assert not item["gate_plugin"] or item["gate_plugin"] in plugins
                assert _resolve_option(item["enable"], [])[1] == option
            else:
                assert not item["adapter_registered"] and item["enable"] is None
    assert {name for name, item in options.items() if not item["adapter_registered"]} == {
        "rascore",
        "syba",
        "syntheseus",
        "custom_affinity_bundle",
    }
    assert len(options["admet_ai_v2"]["default_endpoints"]) == 24
    assert options["admet_ai_v2"]["default_gate_endpoint"] == "herg_blocking"
    assert options["openadmet"]["default_gate_endpoint"] == "herg_pic50"
    assert (
        "priority_parent_ids"
        in report["plugins"]["select.native_scaffold_round_robin@0.2.0"]["settings"]
    )
    assert "excluded_parent_ids" in report["plugins"]["chemistry.rdkit_hard_gate@0.1.0"]["settings"]


def test_agent_skill_names_each_catalogue_option_and_installed_commands() -> None:
    root = Path(__file__).resolve().parents[2] / "moldarwin"
    if not root.is_dir():
        pytest.skip("standalone MolCat source tree")
    profile = json.loads((root / "profiles/sub-molcat.json").read_text(encoding="utf-8"))
    assert {"molcat", "molcat-runner"} <= set(profile["cli_tools"])
    skills = {
        key: (root / "skills" / key / "SKILL.md").read_text(encoding="utf-8")
        for key in profile["skills"]
    }
    design = skills["methods/molcat-cascade-design"]
    for spec in CRITERIA:
        for option in spec.options:
            assert f"`{option.id}`" in design
    for doc in skills.values():
        assert "molcat capabilities --json" in doc
        assert "--prism-feedback" in doc


def test_installed_molcat_cli_and_runner(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "source"
    site = tmp_path / "installed"
    shutil.copytree(
        root / "src" / "molcat",
        source / "src" / "molcat",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for name in ("pyproject.toml", "README.md"):
        shutil.copyfile(root / name, source / name)

    def invoke(*args: str | Path) -> str:
        result = subprocess.run(
            args,
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(site), "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    invoke(
        sys.executable,
        "-m",
        "pip",
        "--isolated",
        "--disable-pip-version-check",
        "--no-cache-dir",
        "install",
        "--no-index",
        "--no-deps",
        "--no-compile",
        "--no-build-isolation",
        "--target",
        site,
        source,
    )
    scripts = site / ("Scripts" if os.name == "nt" else "bin")
    native = scripts / ("molcat.exe" if os.name == "nt" else "molcat")
    runner = scripts / ("molcat-runner.exe" if os.name == "nt" else "molcat-runner")
    options = json.loads(invoke(native, "capabilities", "--json"))["options"]
    assert set(options) == {option.id for spec in CRITERIA for option in spec.options}
    assert "--prism-feedback" in invoke(native, "init-cascade", "--help")
    assert "--spec" in invoke(runner, "--help")
    assert invoke(runner, "--help") == invoke(sys.executable, "-m", "molcat.runner", "--help")
