"""Exercise project-local agent definitions and both hosts' command hooks offline."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from md_harness.host.installer import install_profile
from md_harness.host.native import native_hooks, render_codex_agent
from md_harness.host.profiles import HookSpec, load_profile, load_skill

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def test_codex_agents_reference_their_installed_specialist_skills_only(tmp_path):
    install_profile("both", "lead-e2e", tmp_path)
    roles = load_profile("lead-e2e").subagents
    expected = {
        "molorigin": {"molorigin-pillar"},
        "molcat": {"molcat-pillar", "molcat-cascade-design"},
        "prism": {"prism-pillar"},
    }
    assert {r.name for r in roles} == set(expected)
    for role in roles:
        profile = load_profile(role.profile)
        skills = [load_skill(rel) for rel in profile.skills]
        agent = tmp_path / ".codex/agents" / f"{role.name}.toml"
        assert agent.read_text(encoding="utf-8") == render_codex_agent(role, profile, skills)
        definition = tomllib.loads(agent.read_text(encoding="utf-8"))
        assert definition["name"] == role.name
        assert definition["description"] == role.summary
        text = definition["developer_instructions"]
        assert (
            set(re.findall(r"\.agents/skills/([a-z0-9-]+)/SKILL\.md", text)) == expected[role.name]
        )
        assert all((tmp_path / ".agents/skills" / s.name / "SKILL.md").is_file() for s in skills)
        assert all(i in text for i in profile.invariants)
        assert "md-subagent-receipt/1" in text and "3072" in text


def test_codex_agent_toml_escapes_quotes_and_directives():
    role = load_profile("lead-e2e").subagents[0]
    summary = 'Read "quoted" values at C:\\data\nmodel = "example"\nΔ'
    sub = replace(role, summary=summary)
    profile = replace(load_profile(sub.profile), summary=summary)
    definition = tomllib.loads(render_codex_agent(sub, profile, []))
    assert set(definition) == {"name", "description", "developer_instructions"}
    assert definition["description"] == summary
    assert summary in definition["developer_instructions"]


def test_native_hooks_respect_disabled_events():
    base = load_profile("lead-e2e")
    for host in ("codex", "claude"):
        assert native_hooks(replace(base, hooks=HookSpec(None, None)), host) == {"hooks": {}}
        only_stop = replace(base, hooks=HookSpec(None, "md-guard stop"))
        assert set(native_hooks(only_stop, host)["hooks"]) == {"Stop"}
    with pytest.raises(ValueError):
        native_hooks(base, "unknown")


def _guard(ws, *argv, payload=None):
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("MOLDARWIN_", "MD_GUARD_"))
    }
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
        MD_GUARD_STATE_DIR=str(ws.parent / "guard-state"),
    )
    result = subprocess.run(
        [sys.executable, "-m", "md_harness.guards.cli", *argv],
        input=json.dumps(payload or {}),
        text=True,
        capture_output=True,
        check=True,
        timeout=20,
        cwd=ws,
        env=env,
    )
    return json.loads(result.stdout)


@pytest.fixture(params=["claude", "codex", "print-hooks-codex", "print-hooks-claude"])
def invoke(tmp_path, request):
    ws = tmp_path / "workspace"
    host = request.param.removeprefix("print-hooks-")
    install_profile(host, "lead-e2e", ws)
    if request.param.startswith("print-hooks-"):
        manifest = _guard(ws, "print-hooks", "--wire-format", host)
    else:
        filename = ".codex/hooks.json" if host == "codex" else ".claude/settings.json"
        manifest = json.loads((ws / filename).read_text(encoding="utf-8"))
    hooks = manifest["hooks"]
    assert set(hooks) == {"PreToolUse", "Stop"}

    def run(event, **fields):
        (group,) = hooks[event]
        if event == "PreToolUse":
            assert re.search(group["matcher"], fields["tool_name"])
        (handler,) = group["hooks"]
        assert handler["type"] == "command"
        program, *argv = shlex.split(handler["command"])
        assert program == "md-guard"
        payload = {
            "hook_event_name": event,
            "session_id": "offline",
            "cwd": str(ws),
            "transcript_path": None,
            "permission_mode": "default",
            **fields,
        }
        if host == "codex":
            payload["turn_id"] = "example"
        return _guard(ws, *argv, payload=payload)

    return ws, host, run


def test_pre_tool_decisions_use_native_wire_shape(invoke):
    _, host, run = invoke

    def pre(name, **fields):
        return run("PreToolUse", tool_name=name, tool_input=fields, tool_use_id="test")

    assert pre("Bash", command="pwd") == {}
    blocked = [pre("Bash", command="cat ../datasets/example.txt")]
    if host == "codex":
        patch = "*** Begin Patch\n*** Update File: work.txt\n*** Move to: ../other project/datasets/file.txt\n*** End Patch"
        blocked.append(pre("apply_patch", command=patch))
        note = (
            "*** Begin Patch\n*** Add File: note.txt\n+cat ../datasets/example.txt\n*** End Patch"
        )
        assert pre("apply_patch", command=note) == {}
    else:
        blocked.append(pre("Write", file_path="../other project/datasets/file.txt", content="x"))
        assert pre("Read", file_path="AGENTS.md") == {}
    for response in blocked:
        assert set(response) == {"hookSpecificOutput"}
        out = response["hookSpecificOutput"]
        assert out["permissionDecision"] == "deny" and out["hookEventName"] == "PreToolUse"
        assert "WORKSPACE_JAIL_ESCAPE_BLOCKED" in out["permissionDecisionReason"]


def test_native_stop_allows_initialization_and_bounds_delivery_feedback(invoke):
    ws, _, run = invoke
    assert run("Stop", stop_hook_active=False, last_assistant_message="Ready") == {}
    contract = ws / ".md_harness/task_contract.json"
    contract.write_text(json.dumps({"deliverable": {"file_path": "report.json"}}))
    blocked = run("Stop", stop_hook_active=False, last_assistant_message="Finished")
    assert set(blocked) == {"decision", "reason"}
    assert blocked["decision"] == "block" and "MISSING_DELIVERABLE" in blocked["reason"]
    assert run("Stop", stop_hook_active=True) == {}
    (ws / "report.json").write_text('{"ready": true}')
    assert run("Stop", stop_hook_active=False) == {}
