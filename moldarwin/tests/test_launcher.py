"""Exercise the user-facing command without connecting to an agent service."""

import json
import os
from pathlib import Path

import pytest

from md_harness.host import launcher
from md_harness.host.installer import INSTALL_MANIFEST_SCHEMA
from md_harness.host.workspace import CLAUDE_IMPORT, HOOK_FILES, MANIFEST


@pytest.fixture
def local_hosts(tmp_path, monkeypatch):
    tools = tmp_path / "tools"
    tools.mkdir()
    monkeypatch.setenv("PATH", str(tools))
    monkeypatch.chdir(tmp_path)
    return tools


def test_default_init_and_doctor_use_current_workspace(local_hosts, capsys):
    assert launcher.main(["init", "--json"]) == 0
    install = json.loads(capsys.readouterr().out)
    assert install["target"] == str(Path.cwd())
    assert install["profile"] == "lead-e2e"
    assert set(install["hosts"]) == {"codex", "claude"}
    assert "@../AGENTS.md" in Path(CLAUDE_IMPORT).read_text().splitlines()
    assert launcher.main(["--json", "doctor"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["target_verification"]["target"] == str(Path.cwd())
    assert report["host_probes"] == []
    assert launcher.main(["capabilities", "--role", "molcat", "--json"]) == 0
    assert list(json.loads(capsys.readouterr().out)["roles"]) == ["molcat"]


def test_init_accepts_native_options_and_doctor_forwards_live_only_on_request(
    local_hosts, monkeypatch, capsys
):
    assert (
        launcher.main(["init", "--host", "claude", "project", "--profile", "lead-smdd", "--json"])
        == 0
    )
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["hosts"] == ["claude"] and manifest["profile"] == "lead-smdd"
    calls = []
    monkeypatch.setattr(launcher.cli, "dispatch", lambda args: calls.append(args) or 0)
    assert launcher.main(["doctor"]) == 0
    assert calls[-1].target is None and not calls[-1].live
    assert launcher.main(["doctor", "project", "--host", "claude", "--live"]) == 0
    assert calls[-1].target == Path("project") and calls[-1].host == "claude" and calls[-1].live
    assert launcher.main(["init", "--target", "alternate", "--host", "codex"]) == 0
    assert calls[-1].target == Path("alternate") and calls[-1].host == "codex"
    with pytest.raises(SystemExit, match="2"):
        launcher.main(["init", "first", "--target", "second"])


@pytest.mark.skipif(os.name == "nt", reason="The fake command uses a POSIX shell")
def test_start_preserves_arguments_exit_code_and_workspace(local_hosts, tmp_path, monkeypatch):
    root = tmp_path / "project with spaces"
    assert launcher.main(["init", str(root)]) == 0
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    log = tmp_path / "args"
    monkeypatch.setenv("TEST_LOG", str(log))
    for name in ("codex", "claude"):
        tool = local_hosts / name
        tool.write_text('#!/bin/sh\nprintf "%s\\n" "${0##*/}" "$PWD" "$@" > "$TEST_LOG"\nexit 7\n')
        tool.chmod(0o755)
    forwarded = ["--model", "two words", "--host", "extra", "$(touch injected)", "--"]
    assert launcher.main(["start", str(root), "--", *forwarded]) == 7
    assert log.read_text().splitlines() == ["codex", str(root), *forwarded]
    assert launcher.main(["start", str(root), "--host", "claude"]) == 7
    assert log.read_text().splitlines() == ["claude", str(root)]
    (local_hosts / "codex").unlink()
    assert launcher.main(["start", str(root)]) == 7
    assert log.read_text().splitlines() == ["claude", str(root)]
    assert launcher.main(["start", "--host", "codex", str(root)]) == 127
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_legacy_install_warns_and_only_uses_its_installed_host(local_hosts, monkeypatch, capsys):
    path = Path(MANIFEST)
    path.parent.mkdir()
    path.write_text(json.dumps({"schema": INSTALL_MANIFEST_SCHEMA, "host": "claude"}))
    Path("AGENTS.md").write_text("Existing instructions")
    monkeypatch.setattr(launcher.shutil, "which", lambda name: str(local_hosts / name))
    calls = []
    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda cmd, cwd: calls.append((cmd, cwd)) or launcher.subprocess.CompletedProcess(cmd, 0),
    )
    assert launcher.main(["start", "--host", "codex"]) == 1
    assert not calls and "not configured" in capsys.readouterr().err
    assert launcher.main(["start"]) == 0
    assert "Legacy workspace" in capsys.readouterr().err
    assert calls == [([str(local_hosts / "claude")], Path.cwd())]


def test_start_reports_missing_manifest_host_or_entry(local_hosts, monkeypatch, capsys):
    assert launcher.main(["start"]) == 1
    assert "moldarwin init" in capsys.readouterr().err
    manifest = Path(MANIFEST)
    manifest.parent.mkdir()
    manifest.write_text("{")
    assert launcher.main(["start"]) == 1
    assert "manifest" in capsys.readouterr().err
    manifest.write_text(json.dumps({"schema": INSTALL_MANIFEST_SCHEMA, "hosts": ["claude"]}))
    assert launcher.main(["start"]) == 127
    assert "claude" in capsys.readouterr().err
    monkeypatch.setattr(launcher.shutil, "which", lambda name: str(local_hosts / name))
    assert launcher.main(["start"]) == 1
    assert "AGENTS.md" in capsys.readouterr().err
    assert launcher.main(["init", "--host", "claude"]) == 0
    Path(CLAUDE_IMPORT).unlink()
    assert launcher.main(["start"]) == 1
    assert CLAUDE_IMPORT in capsys.readouterr().err


def test_codex_refuses_a_new_unmanaged_override_or_modified_entry(local_hosts, monkeypatch, capsys):
    assert launcher.main(["init", "--host", "codex"]) == 0
    monkeypatch.setattr(launcher.shutil, "which", lambda name: str(local_hosts / name))
    override = Path("AGENTS.override.md")
    override.write_text("New project instructions")
    assert launcher.main(["start"]) == 1
    assert "Unmanaged AGENTS.override.md" in capsys.readouterr().err
    assert override.read_text() == "New project instructions"
    override.unlink()
    Path("AGENTS.md").write_text("Missing the managed block")
    assert launcher.main(["start"]) == 1
    assert "moldarwin doctor" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("selected", "other", "files"),
    [
        (
            "codex",
            "claude",
            [
                ".agents/skills/molcat-pillar/SKILL.md",
                ".agents/agents/molcat.md",
                ".codex/agents/molcat.toml",
            ],
        ),
        ("claude", "codex", [".claude/skills/molcat-pillar/SKILL.md", ".claude/agents/molcat.md"]),
    ],
)
def test_start_verifies_only_selected_host_files_and_managed_hooks(
    local_hosts, monkeypatch, capsys, selected, other, files
):
    assert launcher.main(["init"]) == 0
    monkeypatch.setattr(launcher.shutil, "which", lambda name: str(local_hosts / name))
    started = []
    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda cmd, cwd: (
            started.append(Path(cmd[0]).name) or launcher.subprocess.CompletedProcess(cmd, 0)
        ),
    )
    settings = Path(HOOK_FILES[selected])
    user_settings = json.loads(settings.read_text())
    user_settings["custom"] = "retained"
    user_settings["hooks"]["Stop"].append({"hooks": [{"type": "command", "command": "echo user"}]})
    settings.write_text(json.dumps(user_settings))
    assert launcher.main(["start", "--host", selected]) == 0
    assert json.loads(settings.read_text()) == user_settings

    # Invalid JSON, removal of a required hook and damaged agent or skill files must all block launch.
    for filename, damage in [
        (settings, "{"),
        (settings, json.dumps({"hooks": {"Stop": user_settings["hooks"]["Stop"]}})),
        *((Path(name), None if i == 0 else "modified") for i, name in enumerate(files)),
    ]:
        original = filename.read_bytes()
        if damage is None:
            filename.unlink()
        else:
            filename.write_text(damage)
        started.clear()
        assert launcher.main(["start", "--host", selected]) == 1
        error = capsys.readouterr().err
        assert filename.as_posix() in error and "moldarwin init" in error
        assert not started
        assert launcher.main(["start", "--host", other]) == 0
        assert started == [other]
        filename.write_bytes(original)
