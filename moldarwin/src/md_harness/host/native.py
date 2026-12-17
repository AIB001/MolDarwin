"""Project-local Codex agents and shared command hooks for Claude Code and Codex."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from md_harness.host.profiles import ProfileSpec, SkillSpec, SubagentSpec


def render_codex_agent(
    sub: SubagentSpec, sub_profile: ProfileSpec, sub_skills: Sequence[SkillSpec]
) -> str:
    """Render a standalone .codex/agents/*.toml with workspace-relative skill references."""
    instructions = [sub_profile.summary]
    if sub_skills:
        instructions.extend(["", "Read these specialist instructions before starting the task."])
        for skill in sub_skills:
            instructions.append(f"- ${skill.name} at .agents/skills/{skill.name}/SKILL.md")
    instructions.extend(["", *sub_profile.invariants])
    if sub_profile.cli_cheatsheet:
        instructions.extend(["", "Specialist commands", *sub_profile.cli_cheatsheet])
    tools = sub.cli_tools or sub_profile.cli_tools
    if tools:
        instructions.extend(["", "Available CLI tools include " + ", ".join(tools) + "."])
    instructions.extend(
        [
            "",
            "Return a md-subagent-receipt/1 JSON object of at most 3072 UTF-8 bytes. "
            "Include artifacts, metrics, warnings and trace_path.",
        ]
    )
    fields = {
        "name": sub.name,
        "description": sub.summary or sub_profile.summary,
        "developer_instructions": "\n".join(instructions),
    }
    # JSON string escaping with literal Unicode also produces TOML basic strings on Python 3.10.
    return "".join(
        f"{key} = {json.dumps(value, ensure_ascii=False)}\n" for key, value in fields.items()
    ).replace("\x7f", "\\u007f")


def native_hooks(profile: ProfileSpec, host: str) -> dict[str, Any]:
    """Use native event names. md-guard selects the shared wire format from hook_event_name."""
    if host not in {"claude", "codex"}:
        raise ValueError(f"Unsupported native hooks host {host!r}")
    hooks = {}
    for event, command in (("PreToolUse", profile.hooks.pre_tool), ("Stop", profile.hooks.stop)):
        if command:
            group: dict[str, Any] = {"hooks": [{"type": "command", "command": command}]}
            if event == "PreToolUse":
                group["matcher"] = ".*"
            hooks[event] = [group]
    return {"hooks": hooks}
