"""Exercise the host control protocols with local binaries that cannot make model calls."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from md_harness.host.installer import install_profile
from md_harness.host.probe import probe_host

_FAKE_HOST = r"""
import json, os, sys
from pathlib import Path

root = Path.cwd()
assert root.name == "project"
assert Path(os.environ["HOME"]).parent == root.parent
assert not any(k in os.environ for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "CODEX_API_KEY"))
assert not (root / ".mcp.json").exists()
assert "PRIVATE" not in (root / "AGENTS.md").read_text()
assert all("PRIVATE" not in p.read_text() for p in root.rglob("*") if p.is_file())
assert not (root / ".codex/config.toml").exists()
print("PRIVATE stderr", file=sys.stderr)

if sys.argv[1] == "--print":
    assert "--no-session-persistence" in sys.argv and "--strict-mcp-config" in sys.argv
    assert (root / ".claude/CLAUDE.md").exists() or (root / "CLAUDE.md").exists()
    requests = [json.loads(line) for line in sys.stdin]
    assert all(r["type"] == "control_request" for r in requests)
    assert [r["request"]["subtype"] for r in requests] == [
        "initialize", "get_settings", "get_context_usage"]
    skills = [{"name": s.parent.name, "source": "projectSettings"}
              for s in root.glob(".claude/skills/*/SKILL.md")]
    agents = [{"name": s.stem, "agentType": s.stem, "source": "projectSettings"}
              for s in root.glob(".claude/agents/*.md")]
    replies = [
        {"commands": skills, "agents": agents, "account": {"name": "PRIVATE"}},
        {"effective": json.loads((root / ".claude/settings.json").read_text())},
        {"memoryFiles": [{"path": str(root / "AGENTS.md")}], "agents": agents,
         "skills": {"skillFrontmatter": skills}},
    ]
    for req, value in zip(requests, replies):
        print(json.dumps({"type": "control_response", "response": {
            "request_id": req["request_id"], "subtype": "success", "response": value}}))
elif sys.argv[1:] == ["debug", "prompt-input"]:
    role_text = "".join(p.stem + ": {\n}\n" for p in root.glob(".codex/agents/*.toml"))
    tool = {"name": "spawn_agent", "parameters": {
        "properties": {"agent_type": {"description": role_text}}}}
    print(json.dumps([{"role": "user", "content": [{"text": (root / "AGENTS.md").read_text()}]},
                      {"role": "developer", "tools": [{"tools": [tool]}]}]))
else:
    assert sys.argv[1:] == ["app-server", "--stdio"]
    skills = [{"name": s.parent.name, "path": str(s), "enabled": True}
              for s in root.glob(".agents/skills/*/SKILL.md")]
    path = root / ".codex/hooks.json"
    hooks = [{"eventName": name[0].lower() + name[1:], "command": group[0]["hooks"][0]["command"],
              "enabled": True, "sourcePath": str(path), "trustStatus": "untrusted"}
             for name, group in json.loads(path.read_text())["hooks"].items()]
    for kind in ("initialize", "initialized", "skills/list", "hooks/list"):
        req = json.loads(sys.stdin.readline())
        assert req["method"] == kind
        if "id" in req:
            row = {"cwd": str(root), "skills": skills, "hooks": hooks}
            print(json.dumps({"id": req["id"], "result": {"data": [row]}}), flush=True)
"""


def _binary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host: str, code: str) -> None:
    script = tmp_path / host
    script.write_text(f"#!{sys.executable}\n" + code, encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))


@pytest.fixture(scope="module")
def baseline(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("host-probe")
    for path in ("AGENTS.md", "AGENTS.override.md", ".mcp.json", ".codex/config.toml"):
        (root / path).parent.mkdir(exist_ok=True)
        (root / path).write_text("PRIVATE\n@/etc/PRIVATE\n")
    install_profile("both", "lead-e2e", root, pack_name="pack-fbdd")
    return root


@pytest.fixture
def installed(tmp_path: Path, baseline: Path) -> Path:
    return shutil.copytree(baseline, tmp_path / "workspace")


@pytest.mark.parametrize("host", ["codex", "claude"])
def test_probe_observes_project_definitions_without_credentials_or_extra_hooks(
    installed, tmp_path, monkeypatch, host
):
    _binary(tmp_path, monkeypatch, host, _FAKE_HOST)
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "CODEX_API_KEY"):
        monkeypatch.setenv(name, "PRIVATE")
    settings = installed / (".claude/settings.json" if host == "claude" else ".codex/hooks.json")
    config = json.loads(settings.read_text())
    config["hooks"]["SessionStart"] = [{"hooks": [{"type": "command", "command": "PRIVATE"}]}]
    config["hooks"]["Stop"][0]["hooks"].append({"type": "command", "command": "PRIVATE"})
    settings.write_text(json.dumps(config))
    base = ".claude" if host == "claude" else ".agents"
    pack = installed / base / "skills/pack-fbdd/SKILL.md"
    pack.write_text(
        pack.read_text().replace("description:", "metadata:\n  extra: PRIVATE\ndescription:")
    )
    before = {p: p.read_bytes() for p in installed.rglob("*") if p.is_file()}
    report = probe_host(installed, host)
    assert before == {p: p.read_bytes() for p in installed.rglob("*") if p.is_file()}
    assert "PRIVATE" not in json.dumps(report)
    assert report["ok"], report
    checks = report["checks"]
    assert checks["configuration"]["status"] == "passed"
    assert not checks["configuration"]["md_guard_on_path"]
    assert any("md-guard" in warning for warning in report["warnings"])
    assert checks["entry"]["observed"] == ["AGENTS.md"]
    assert checks["subagents"]["observed"] == ["molcat", "molorigin", "prism"]
    assert {
        "molorigin-pillar",
        "molcat-pillar",
        "prism-pillar",
        "problem-framing",
        "pack-fbdd",
    } <= set(checks["skills"]["observed"])
    assert checks["hooks"]["observed"] == ["PreToolUse", "Stop"]
    assert checks["hooks"]["status"] == ("requires_trust" if host == "codex" else "loaded")
    assert checks["execution"]["status"] == "unverified"


def test_claude_existing_root_import_and_older_control_protocol(installed, tmp_path, monkeypatch):
    (installed / ".claude/CLAUDE.md").unlink()
    (installed / "CLAUDE.md").write_text("@AGENTS.md\n@/etc/PRIVATE\n")
    _binary(
        tmp_path,
        monkeypatch,
        "claude",
        _FAKE_HOST.replace("zip(requests, replies)", "zip(requests, replies[:1])"),
    )
    report = probe_host(installed, "claude")
    assert report["checks"]["skills"]["status"] == "loaded"
    assert (
        report["checks"]["hooks"]["status"] == report["checks"]["entry"]["status"] == "unverified"
    )
    assert not report["ok"] and report["errors"]


def test_codex_needs_roles_in_tool_schema_and_enabled_workspace_skills(
    installed, tmp_path, monkeypatch
):
    code = _FAKE_HOST.replace('p.stem + ": {', '"unrelated" + ": {').replace(
        '"enabled": True}', '"enabled": s.parent.name != "molcat-pillar"}'
    )
    _binary(tmp_path, monkeypatch, "codex", code)
    report = probe_host(installed, "codex")
    assert not report["ok"]
    assert report["checks"]["skills"]["missing"] == ["molcat-pillar"]
    assert report["checks"]["subagents"]["missing"] == ["molcat", "molorigin", "prism"]


def test_codex_omits_agent_type_for_standalone_profiles(tmp_path, monkeypatch):
    root = tmp_path / "standalone"
    install_profile("codex", "sub-prism", root)
    _binary(tmp_path, monkeypatch, "codex", _FAKE_HOST.replace('"agent_type"', '"other"'))
    result = probe_host(root, "codex")
    assert result["ok"], result
    assert result["checks"]["subagents"]["status"] == "not_applicable"


@pytest.mark.parametrize("bad", ["hook", "import", "traversal", "symlink", "binding"])
def test_invalid_configuration_prevents_host_invocation(installed, tmp_path, monkeypatch, bad):
    if bad == "hook":
        path = installed / ".claude/settings.json"
        path.write_text(path.read_text().replace("md-guard stop", "md-guard stop && PRIVATE"))
    elif bad == "import":
        (installed / ".claude/CLAUDE.md").write_text("@/etc/PRIVATE\n")
    elif bad == "traversal":
        path = installed / ".md_harness/md-harness-install.json"
        path.write_text(path.read_text().replace("prism-pillar", "../PRIVATE"))
    elif bad == "symlink":
        path = installed / ".claude/skills/prism-pillar/SKILL.md"
        path.unlink()
        path.symlink_to(installed / ".agents/skills/prism-pillar/SKILL.md")
    else:
        path = installed / ".claude/agents/prism.md"
        path.write_text(path.read_text().replace("prism-pillar", "PRIVATE"))
    _binary(tmp_path, monkeypatch, "claude", "raise AssertionError()")
    report = probe_host(installed, "claude")
    assert not report["ok"]
    assert report["checks"]["configuration"]["status"] == "failed"
    assert "PRIVATE" not in json.dumps(report)


@pytest.mark.parametrize("code", [None, "print('PRIVATE')", "import time; time.sleep(30)"])
def test_unavailable_malformed_or_slow_host_is_not_reported_as_loaded(
    installed, tmp_path, monkeypatch, code
):
    monkeypatch.setenv("PATH", str(tmp_path))
    if code:
        _binary(tmp_path, monkeypatch, "claude", code)
    report = probe_host(installed, "claude", timeout=0.5)
    assert not report["ok"] and report["errors"]
    assert report["checks"]["configuration"]["status"] == "passed"
    assert report["checks"]["skills"]["status"] == "unverified"
    assert "PRIVATE" not in json.dumps(report)
