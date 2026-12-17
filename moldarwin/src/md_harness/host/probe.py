"""Ask local host binaries what they can load, without starting a model turn."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from .profiles import parse_skill_frontmatter
from .workspace import CLAUDE_IMPORT, HOOK_FILES, MANIFEST, _section, project_file

_GUARDS = {"PreToolUse": "md-guard pre-tool", "Stop": "md-guard stop"}
_LIMIT = 4 * 1024 * 1024


class _Failure(Exception):
    """Only fixed diagnostic strings may be returned to the caller."""


def _read(root: Path, name: str) -> str:
    path = project_file(root, name)
    if not path.is_file() or path.stat().st_size > _LIMIT:
        raise _Failure("Missing or oversized installation file.")
    return path.read_text(encoding="utf-8")


def _write(root: Path, name: str, content: str) -> None:
    path = root / name
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(content, encoding="utf-8")


def _names(items: Any) -> set[str]:
    if not isinstance(items, list) or not all(
        isinstance(s, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}", s) for s in items
    ):
        raise _Failure("Invalid skill or agent names in the install manifest.")
    return set(items)


def _guards(settings: dict) -> dict:
    """Retain only the two synchronous md-guard commands, never other user hooks."""
    selected = {}
    if not settings.get("disableAllHooks"):
        for event, command in _GUARDS.items():
            for group in settings.get("hooks", {}).get(event, []):
                if group.keys() - {"matcher", "hooks"} or group.get("matcher") not in (
                    None,
                    "",
                    ".*",
                ):
                    continue
                hook = {"type": "command", "command": command}
                if hook in group.get("hooks", []):
                    selected[event] = [{**group, "hooks": [hook]}]
                    break
    return selected


def _frontmatter(text: str, name: str, skills: list | None = None) -> str:
    meta, _ = parse_skill_frontmatter(text)
    if meta.get("name") != name or not meta.get("description"):
        raise _Failure("Skill or agent frontmatter does not match the manifest.")
    if skills is not None and json.loads(meta.get("skills", "[]")) != skills:
        raise _Failure("Claude agent skill bindings do not match the manifest.")
    # Preserve discovery fields, including multiline descriptions. Drop custom metadata,
    # executable hooks, MCP configuration and bodies with inline shell commands.
    keep = {"name", "description", "user-invocable", "disable-model-invocation"}
    if skills is not None:
        keep.add("skills")
    header = ["---"]
    include = False
    for line in text.splitlines()[1:]:
        if line.strip() == "---":
            break
        if line and not line[0].isspace():
            include = line.partition(":")[0] in keep
        if include:
            header.append(line.replace("@", "(at)"))
    return "\n".join(header) + "\n---\nLocal discovery probe.\n"


def _stage(root: Path, project: Path, host: str) -> tuple[dict, str]:
    """Build an isolated projection. Never trust, execute or modify the original workspace."""
    install = json.loads(_read(root, MANIFEST))
    if (
        install.get("schema") != "md-harness-install/1"
        or install.get("host") not in (host, "both")
        or host not in install.get("hosts", [host])
    ):
        raise _Failure("Install manifest schema or host mismatch.")
    roles = _names(install["subagents"])
    bindings = install["subagent_skills"]
    if not isinstance(bindings, dict) or set(bindings) != roles:
        raise _Failure("Missing or inconsistent subagent skill bindings.")
    skills = _names(install["skills"]).union(*(_names(names) for names in bindings.values()))
    if not skills:
        raise _Failure("No skills in the installation manifest.")

    text = _read(root, "AGENTS.md")
    entry = (_section(text.encode()).decode() or text).strip()
    if not entry:
        raise _Failure("Empty AGENTS.md.")
    # Omit unrelated notes and neutralize nested Claude file imports.
    entry = entry.replace("@", "(at)")
    _write(project, "AGENTS.md", entry)
    if host == "claude":
        for path, link in ((CLAUDE_IMPORT, "@../AGENTS.md"), ("CLAUDE.md", "@AGENTS.md")):
            if project_file(root, path).exists() and link in _read(root, path).splitlines():
                _write(project, path, link + "\n")
                break
        else:
            raise _Failure("Claude Code requires a project import of AGENTS.md.")
    elif project_file(root, "AGENTS.override.md").exists():
        override = _read(root, "AGENTS.override.md").strip()
        if override:
            if entry not in override.replace("@", "(at)"):
                raise _Failure("AGENTS.override.md hides the installed instructions.")
            _write(project, "AGENTS.override.md", entry)

    base = ".claude" if host == "claude" else ".agents"
    for name in skills:
        path = f"{base}/skills/{name}/SKILL.md"
        _write(project, path, _frontmatter(_read(root, path), name))
    for name in roles:
        if host == "claude":
            path = f".claude/agents/{name}.md"
            content = _frontmatter(_read(root, path), name, bindings[name])
        else:
            path = f".codex/agents/{name}.toml"
            content = _read(root, path)
            # The installer emits exactly three JSON-escaped TOML strings, including on 3.10.
            fields = {}
            for line in content.splitlines():
                key, _, value = line.partition("=")
                fields[key.strip()] = json.loads(value)
            if (
                set(fields) != {"name", "description", "developer_instructions"}
                or fields["name"] != name
                or not all(isinstance(v, str) and v.strip() for v in fields.values())
                or any(
                    f".agents/skills/{s}/SKILL.md" not in fields["developer_instructions"]
                    for s in bindings[name]
                )
            ):
                raise _Failure("Invalid Codex agent definition or missing skill references.")
        _write(project, path, content)

    hooks = _guards(json.loads(_read(root, HOOK_FILES[host])))
    if hooks.keys() != _GUARDS.keys():
        raise _Failure("Missing or disabled md-guard PreToolUse or Stop hook.")
    _write(project, HOOK_FILES[host], json.dumps({"hooks": hooks}))
    return {
        "entry": ["AGENTS.md"],
        "skills": sorted(skills),
        "subagents": sorted(roles),
        "hooks": sorted(hooks),
    }, entry


def _run(project: Path, command: list[str], deadline: float, requests: tuple = ()) -> bytes:
    home = project.parent / "home"
    home.mkdir(exist_ok=True)
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(home),
        "CODEX_HOME": str(home / ".codex"),
        "CLAUDE_CONFIG_DIR": str(home / ".claude"),
        "DISABLE_AUTOUPDATER": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "ANTHROPIC_BASE_URL": "http://127.0.0.1:1",
        "OPENAI_BASE_URL": "http://127.0.0.1:1",
    }
    if time.monotonic() >= deadline:
        raise _Failure("Host probe timed out.")
    with subprocess.Popen(
        command,
        cwd=project,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as proc:
        # app-server shuts down on EOF. Keep stdin open until both queries return.
        timer = threading.Timer(deadline - time.monotonic(), proc.kill)
        timer.start()
        try:
            if requests:
                proc.stdin.write(b"".join(json.dumps(q).encode() + b"\n" for q in requests))
                proc.stdin.flush()
            if command[1] == "app-server":
                result = bytearray()
                waiting = {2, 3}
                while waiting:
                    line = proc.stdout.readline(_LIMIT + 1 - len(result))
                    if not line:
                        break
                    result.extend(line)
                    waiting.discard(json.loads(line).get("id"))
            else:
                proc.stdin.close()
                result = proc.stdout.read(_LIMIT + 1)
            if len(result) > _LIMIT:
                raise _Failure("Host response too large.")
            if time.monotonic() >= deadline:
                raise _Failure("Host probe timed out.")
            if command[1] == "app-server":
                proc.stdin.close()
            if proc.wait() != 0:
                raise _Failure("Host inspection command failed.")
            return bytes(result)
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()


def _claude(project: Path, binary: str, deadline: float) -> dict:
    command = [
        binary,
        "--print",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",
        "--no-session-persistence",
        "--setting-sources",
        "project",
        "--strict-mcp-config",
        "--mcp-config",
        '{"mcpServers":{}}',
    ]
    requests = tuple(
        {"type": "control_request", "request_id": kind, "request": {"subtype": kind}}
        for kind in ("initialize", "get_settings", "get_context_usage")
    )
    replies = {}
    for line in _run(project, command, deadline, requests).splitlines():
        message = json.loads(line)
        response = message.get("response", {})
        if message.get("type") == "control_response" and response.get("subtype") == "success":
            replies[response["request_id"]] = response["response"]
    if "initialize" not in replies:
        raise _Failure("Claude Code did not return a successful initialize response.")
    loaded = {
        key: {item["name"] for item in replies["initialize"][field]}
        for key, field in (("skills", "commands"), ("subagents", "agents"))
    }
    if "get_settings" in replies:
        loaded["hooks"] = set(_guards(replies["get_settings"]["effective"]))
    if "get_context_usage" in replies:
        context = replies["get_context_usage"]
        loaded["entry"] = {
            "AGENTS.md"
            for item in context["memoryFiles"]
            if item.get("path") == str(project / "AGENTS.md")
        }
        for key, items, field in (
            ("skills", context.get("skills", {}).get("skillFrontmatter"), "name"),
            ("subagents", context.get("agents"), "agentType"),
        ):
            if isinstance(items, list):
                loaded[key] &= {
                    item[field] for item in items if item.get("source") == "projectSettings"
                }
    return loaded


def _codex(project: Path, binary: str, deadline: float, entry: str) -> dict:
    # Only the disposable project containing validated declarations is trusted here.
    # No hook trust is granted, and the user's CODEX_HOME is never opened.
    _write(
        project.parent,
        "home/.codex/config.toml",
        f'[projects.{json.dumps(str(project))}]\ntrust_level = "trusted"\n',
    )
    prompt = json.loads(_run(project, [binary, "debug", "prompt-input"], deadline))
    loaded = {
        "entry": set(),
        "subagents": set(),
        "skills": set(),
        "hooks": set(),
        "untrusted": set(),
    }
    for message in prompt:
        if message.get("role") == "user" and any(
            entry in item.get("text", "") for item in message.get("content", [])
        ):
            loaded["entry"].add("AGENTS.md")
        for group in message.get("tools", []):
            for tool in group.get("tools", []):
                if tool.get("name") == "spawn_agent":
                    # Codex omits agent_type entirely when no custom roles are installed.
                    role = tool["parameters"]["properties"].get("agent_type", {})
                    desc = role.get("description", "")
                    loaded["subagents"].update(re.findall(r"^([\w-]+): \{", desc, re.M))
    params = {"cwds": [str(project)]}
    requests = (
        {
            "method": "initialize",
            "id": 1,
            "params": {
                "clientInfo": {"name": "md-harness", "version": "1"},
                "capabilities": {"experimentalApi": True},
            },
        },
        {"method": "initialized"},
        {"method": "skills/list", "id": 2, "params": {**params, "forceReload": True}},
        {"method": "hooks/list", "id": 3, "params": params},
    )
    for line in _run(project, [binary, "app-server", "--stdio"], deadline, requests).splitlines():
        reply = json.loads(line)
        for row in reply.get("result", {}).get("data", []):
            if row.get("cwd") != str(project):
                continue
            if reply.get("id") == 2:
                for skill in row["skills"]:
                    expected = project / ".agents" / "skills" / skill["name"] / "SKILL.md"
                    if skill.get("enabled") is True and skill.get("path") == str(expected):
                        loaded["skills"].add(skill["name"])
            if reply.get("id") == 3:
                for hook in row["hooks"]:
                    for event, command in _GUARDS.items():
                        if (
                            hook.get("sourcePath") == str(project / HOOK_FILES["codex"])
                            and hook.get("eventName", "").lower() == event.lower()
                            and hook.get("enabled") is True
                            and hook.get("command") == command
                        ):
                            loaded["hooks"].add(event)
                            if hook.get("trustStatus") in ("untrusted", "modified"):
                                loaded["untrusted"].add(event)
    return loaded


def probe_host(target: Path, host: str, *, timeout: float = 25) -> dict[str, Any]:
    """Report discovery separately from project trust and actual tool or guard execution."""
    checks = {
        key: {"status": "unverified"}
        for key in ("configuration", "entry", "skills", "subagents", "hooks", "execution")
    }
    checks["execution"]["reason"] = "No model turn, agent dispatch or guard execution attempted."
    report = {
        "ok": False,
        "host": host,
        "scope": "isolated_installation",
        "checks": checks,
        "errors": [],
        "warnings": [],
    }
    try:
        if host not in ("claude", "codex"):
            raise _Failure("Host loading probes support claude and codex only.")
        if not math.isfinite(timeout) or timeout <= 0 or timeout > threading.TIMEOUT_MAX:
            raise _Failure("Invalid host probe timeout.")
        deadline = time.monotonic() + timeout
        with tempfile.TemporaryDirectory(prefix="md-host-probe-") as directory:
            project = Path(directory).resolve() / "project"
            expected, entry = _stage(Path(target).expanduser().resolve(), project, host)
            guard_available = bool(shutil.which("md-guard"))
            checks["configuration"] = {
                "status": "passed",
                "md_guard_on_path": guard_available,
                **expected,
            }
            if not guard_available:
                report["warnings"].append(
                    "md-guard is missing from PATH. The hooks may fail to run."
                )
            binary = shutil.which(host)
            if not binary:
                raise _Failure("Host executable not found on PATH.")
            loaded = (
                _claude(project, binary, deadline)
                if host == "claude"
                else _codex(project, binary, deadline, entry)
            )
            for key, names in expected.items():
                if not names:
                    checks[key] = {"status": "not_applicable"}
                elif key not in loaded:
                    report["errors"].append(f"Host did not expose {key} for verification.")
                else:
                    missing = sorted(set(names) - loaded[key])
                    checks[key] = {
                        "status": "missing" if missing else "loaded",
                        "observed": sorted(set(names) & loaded[key]),
                        "missing": missing,
                    }
                    if missing:
                        report["errors"].append(f"Host did not load all expected {key}.")
            if host == "codex" and checks["hooks"]["status"] == "loaded":
                if loaded["untrusted"]:
                    checks["hooks"]["status"] = "requires_trust"
                    checks["hooks"]["untrusted"] = sorted(loaded["untrusted"])
                report["warnings"].append(
                    "Only the isolated copy was trusted. Check project and hook trust in Codex."
                )
            report["ok"] = not report["errors"]
    except _Failure as exc:
        report["errors"].append(str(exc))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        report["errors"].append("Invalid installation or incompatible host response.")
    if checks["configuration"]["status"] == "unverified" and report["errors"]:
        checks["configuration"]["status"] = "failed"
    return report
