"""Verify the host compiler from an offline, non-editable installation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def test_installed_wheel_initializes_lead_outside_checkout(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[1]
    project = tmp_path / "source"
    shutil.copytree(
        source,
        project,
        ignore=shutil.ignore_patterns(
            "build", "dist", "*.egg-info", "__pycache__", ".*", "tests", "docs"
        ),
    )
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "MOLDARWIN_ROOT"):
        env.pop(key, None)
    env.update(PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONDONTWRITEBYTECODE="1")

    def run(*args: str | Path) -> str:
        return subprocess.check_output(args, cwd=tmp_path, env=env, text=True)

    run(
        sys.executable, "-I", "-m", "pip", "wheel", "--no-build-isolation",
        "--no-deps", "--no-cache-dir", "--wheel-dir", tmp_path, project,
    )
    (wheel,) = tmp_path.glob("md_harness-*.whl")
    venv = tmp_path / "venv"
    run(sys.executable, "-I", "-m", "venv", venv)
    scripts = venv / ("Scripts" if os.name == "nt" else "bin")
    suffix = ".exe" if os.name == "nt" else ""
    run(scripts / f"python{suffix}", "-I", "-m", "pip", "install", "--no-deps", wheel)
    cli = scripts / f"md-harness{suffix}"

    for host in ("claude", "codex", "antigravity"):
        target = tmp_path / host
        manifest = json.loads(run(
            cli, "init", "--host", host, "--profile", "lead-e2e", "--target", target, "--json",
        ))
        assert manifest["subagent_skills"] == {
            "molorigin": ["molorigin-pillar"],
            "molcat": ["molcat-pillar", "molcat-cascade-design"],
            "prism": ["prism-pillar"],
        }
        base = target / (".claude" if host == "claude" else ".agents")
        for role, skills in manifest["subagent_skills"].items():
            agent = (base / "agents" / f"{role}.md").read_text(encoding="utf-8")
            for name in skills:
                skill = base / "skills" / name / "SKILL.md"
                assert skill.is_file() and skill.relative_to(target).as_posix() in agent

    report = json.loads(run(cli, "doctor", "--target", tmp_path / "codex", "--json"))
    assert report["ok"], report["errors"]
    assert Path(report["repo_root"]).is_relative_to(venv.resolve())
    assert report["packs"] and report["executors"]

    unified = scripts / f"moldarwin{suffix}"
    both = tmp_path / "shared workspace"
    manifest = json.loads(run(unified, "init", both, "--json"))
    assert set(manifest["hosts"]) == {"codex", "claude"}
    assert (both / ".claude/CLAUDE.md").read_text().count("@../AGENTS.md") == 1
    for role in manifest["subagents"]:
        assert (both / f".codex/agents/{role}.toml").is_file()
        assert (both / f".claude/agents/{role}.md").is_file()
    for name in (".codex/hooks.json", ".claude/settings.json"):
        assert set(json.loads((both / name).read_text())["hooks"]) == {"PreToolUse", "Stop"}
    assert json.loads(run(unified, "doctor", both, "--host", "both", "--json"))["ok"]
    assert "start" in run(unified, "--help")
