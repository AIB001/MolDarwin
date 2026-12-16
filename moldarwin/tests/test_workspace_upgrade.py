"""Verify shared host installation, user settings and upgrade boundaries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from md_harness.dispatch.subagent_runner import SubagentTask, _stage_installed_role
from md_harness.host import install_profile, run_doctor
from md_harness.host import workspace as ws
from md_harness.host.cli import main
from md_harness.host.installer import verify_target_install


def put(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def tree(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_dual_install_preserves_project_instructions_settings_and_owned_hooks(tmp_path):
    root = tmp_path / "my project"
    original = "Team notes\n" * 100
    for file in ("AGENTS.md", "AGENTS.override.md", "CLAUDE.md", ws.CLAUDE_IMPORT):
        put(root / file, original)
    user_hook = {"hooks": [{"type": "command", "command": "other-tool"}]}
    custom = {
        "env": {"MY_VAR": "keep"},
        "hooks": {"Stop": [user_hook], "SessionStart": [user_hook]},
    }
    for name in ws.HOOK_FILES.values():
        put(root / name, json.dumps(custom))
    put(root / ".codex/config.toml", "project_doc_max_bytes = 32768\n")
    for _ in range(2):
        manifest = install_profile("both", "lead-e2e", root)
        assert manifest["hosts"] == ["codex", "claude"]
        assert verify_target_install(root)["ok"]
        for name in ws.HOOK_FILES.values():
            current = json.loads((root / name).read_bytes())
            assert current["env"] == custom["env"]
            assert current["hooks"]["SessionStart"] == [user_hook]
            assert current["hooks"]["Stop"] == [
                user_hook,
                {"hooks": [{"type": "command", "command": "md-guard stop"}]},
            ]
        for name in ("AGENTS.md", "AGENTS.override.md"):
            text = (root / name).read_text()
            assert text.count("MolDarwin Profile:") == 1 and text.endswith(original)
            assert ".codex/agents/molcat.toml" in text and ".claude/agents/molcat.md" in text
        assert (root / "CLAUDE.md").read_text() == original
        imports = (root / ws.CLAUDE_IMPORT).read_text()
        assert imports.count("@../AGENTS.md") == 1 and imports.endswith(original)

    settings = root / ".claude/settings.json"
    current = json.loads(settings.read_bytes())
    current["model"] = "user-specified-model"
    put(settings, json.dumps(current))
    with (root / "AGENTS.md").open("a") as stream:
        stream.write("New team rule.\n")
    assert verify_target_install(root)["ok"]
    install_profile("codex", "lead-smdd", root)
    assert json.loads(settings.read_bytes()) == {**custom, "model": current["model"]}
    assert (root / ws.CLAUDE_IMPORT).read_text() == original
    assert (root / "AGENTS.md").read_text().endswith("New team rule.\n")
    assert not (root / ".codex/agents").exists()
    assert not (root / ".claude/agents").exists()
    assert (root / ".codex/config.toml").read_text() == "project_doc_max_bytes = 32768\n"


def test_existing_import_and_equivalent_hook_remain_user_owned(tmp_path):
    user = "@../AGENTS.md\nKeep this import.\n"
    stop = {"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "md-guard stop"}]}]}}
    put(tmp_path / ws.CLAUDE_IMPORT, user)
    put(tmp_path / ".claude/settings.json", json.dumps(stop))
    for host in ("claude", "both", "codex"):
        install_profile(host, "lead-e2e", tmp_path)
        assert (tmp_path / ws.CLAUDE_IMPORT).read_text() == user
    assert json.loads((tmp_path / ".claude/settings.json").read_bytes()) == stop


@pytest.mark.parametrize("host", ["codex", "claude"])
def test_both_dispatches_host_specific_specialist_instructions(host, tmp_path):
    root = tmp_path / "team"
    install_profile("both", "lead-e2e", root)
    base = ".claude" if host == "claude" else ".agents"
    target = tmp_path / host
    task = SubagentTask(host=host, role="molcat", source_workspace=root, prompt="Check inputs.")
    assert _stage_installed_role(task, target)
    assert (target / "AGENTS.md").read_bytes() == (root / base / "agents/molcat.md").read_bytes()
    assert (target / base / "skills/molcat-cascade-design/SKILL.md").is_file()
    assert (target / ws.CLAUDE_IMPORT).exists() == (host == "claude")
    assert len(list(target.rglob("SKILL.md"))) == 2


@pytest.mark.parametrize(
    "name,value",
    [
        (".claude/settings.json", "{"),
        (".codex/hooks.json", '{"hooks":{"Stop":"invalid"}}'),
        (".codex/agents/molcat.toml", "custom agent"),
        (".agents/skills/molcat-pillar/SKILL.md", "custom skill"),
        ("AGENTS.md", "<!-- moldarwin:begin -->\n"),
        ("AGENTS.md", "<!-- moldarwin:begin -->\nlocal\n<!-- moldarwin:end -->\n"),
    ],
)
def test_collision_preflight_cannot_partially_install(tmp_path, name, value):
    root = tmp_path / "workspace"
    put(root / name, value)
    before = tree(tmp_path)
    with pytest.raises(ValueError):
        install_profile("both", "lead-e2e", root, codex_home=tmp_path / "home")
    assert tree(tmp_path) == before


def test_invalid_global_skill_and_project_symlink_leave_workspace_intact(tmp_path):
    root, home = tmp_path / "project", tmp_path / "home"
    user_skill = home / "skills/problem-framing/SKILL.md"
    put(user_skill, "User-owned")
    with pytest.raises(ValueError, match="Global skill"):
        install_profile("both", "lead-e2e", root, codex_home=home)
    assert not root.exists() and user_skill.read_text() == "User-owned"
    root.mkdir()
    (root / ".claude").symlink_to(home, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        install_profile("both", "lead-e2e", root)
    assert len(tree(tmp_path)) == 1


def test_modified_managed_files_are_recoverable_and_not_duplicated(tmp_path):
    install_profile("both", "lead-e2e", tmp_path)
    role = tmp_path / ".codex/agents/prism.toml"
    put(role, "user edits")
    entry = tmp_path / "AGENTS.md"
    put(entry, entry.read_text().replace("MolDarwin Profile:", "Locally edited profile:"))
    assert not verify_target_install(tmp_path)["ok"]
    manifest = install_profile("both", "lead-e2e", tmp_path)
    backups = [tmp_path / name for name in manifest["backups"]]
    assert len(backups) == 2
    assert any("Locally edited profile:" in p.read_text() for p in backups)
    assert any(p.read_text() == "user edits" for p in backups)
    assert entry.read_text().count("MolDarwin Profile:") == 1
    assert verify_target_install(tmp_path)["ok"]


def test_restore_original_workspace_on_write_failure(tmp_path, monkeypatch):
    install_profile("claude", "lead-e2e", tmp_path)
    before = tree(tmp_path)
    write = ws._write

    def interrupted(path, content):
        if path.name == "md-harness-install.json" and content != before[Path(ws.MANIFEST)]:
            raise OSError("simulated failure")
        write(path, content)

    monkeypatch.setattr(ws, "_write", interrupted)
    with pytest.raises(OSError, match="simulated failure"):
        install_profile("codex", "lead-smdd", tmp_path)
    assert tree(tmp_path) == before


def test_doctor_host_choice_drift_and_no_implicit_live_calls(tmp_path, monkeypatch, capsys):
    from md_harness.host import probe

    install_profile("both", "lead-e2e", tmp_path)
    calls = []

    def fake(root, host):
        calls.append((root, host))
        return {"host": host, "ok": host == "claude", "checks": {}, "errors": ["test failure"]}

    monkeypatch.setattr(probe, "probe_host", fake)
    assert run_doctor(target=tmp_path)["ok"] and not calls
    args = ["doctor", "--target", str(tmp_path), "--live", "--json"]
    assert main([*args, "--host", "claude"]) == 0
    assert calls == [(tmp_path, "claude")]
    assert json.loads(capsys.readouterr().out)["host_probes"][0]["host"] == "claude"
    assert main(args) == 1
    assert "codex: test failure" in json.loads(capsys.readouterr().out)["errors"]
    assert len(calls) == 3
    put(tmp_path / ".codex/hooks.json", "{}")
    assert main(args) == 1
    assert len(calls) == 3
    assert not run_doctor(target=tmp_path)["ok"]


def test_reject_developer_checkout(tmp_path):
    put(tmp_path / "moldarwin/src/md_harness/host/installer.py", "")
    put(tmp_path / "scripts/sync_pillar_contracts.py", "")
    with pytest.raises(ValueError, match="outside"):
        install_profile("both", "lead-e2e", tmp_path / "project")


def test_upgrade_from_legacy_claude_manifest(tmp_path):
    import hashlib

    put(tmp_path / "CLAUDE.md", "Team policy\n")
    older = {
        "AGENTS.md": "# MolDarwin Profile: old\n",
        ".claude/settings.json": json.dumps(
            {"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "md-guard stop"}]}]}}
        ),
    }
    records = []
    for name, content in older.items():
        put(tmp_path / name, content)
        records.append({"path": name, "sha256": hashlib.sha256(content.encode()).hexdigest()})
    put(
        tmp_path / ws.MANIFEST,
        json.dumps(
            {
                "schema": "md-harness-install/1",
                "host": "claude",
                "files": records,
            }
        ),
    )
    install_profile("both", "lead-e2e", tmp_path)
    assert (tmp_path / "CLAUDE.md").read_text() == "Team policy\n"
    assert (tmp_path / "AGENTS.md").read_text().count("MolDarwin Profile:") == 1
    assert verify_target_install(tmp_path)["ok"]
