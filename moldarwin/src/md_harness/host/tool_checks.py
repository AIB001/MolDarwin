"""Opt-in checks of installed CLI entry points and local MCP registrations."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any

_DISTRIBUTIONS = {"prism": "prism-md", "molcat": "molcat", "molorigin": "molorigin"}
_TIMEOUT = 60


def _entrypoints(package: str) -> set[str]:
    try:
        entries = distribution(package).entry_points
    except PackageNotFoundError:
        return set()
    return {ep.name for ep in entries if ep.group == "console_scripts"}


def _location(name: str) -> tuple[str | None, str | None]:
    path = shutil.which(name)
    if not path:
        return None, "command_not_found"
    # An old runner earlier on PATH can still return the same capability schema.
    if Path(path).resolve().parent != Path(sysconfig.get_path("scripts")).resolve():
        return None, "different_environment"
    return path, None


def _help(name: str) -> str:
    path, error = _location(name)
    if not path:
        return error or "command_not_found"
    try:
        with TemporaryFile() as output:
            result = subprocess.run(
                [path, "--help"],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.DEVNULL,
                timeout=_TIMEOUT,
                check=False,
            )
            if result.returncode or output.tell() == 0:
                return "help_failed"
    except subprocess.TimeoutExpired:
        return "timeout"
    except OSError:
        return "command_unavailable"
    return "ok"


async def _list_mcp(path: str, query: str) -> tuple[dict[str, list[str]], Any]:
    """Round-trip only the fixed, local discovery tool for this specialist."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    # The stdio client filters the environment. Pass only the resolved asset directory.
    env = None
    if query == "molcat_capabilities":
        from molcat.assets import default_asset_root

        env = {"MOLCAT_ASSET_ROOT": str(default_asset_root().absolute())}
    server = StdioServerParameters(command=path, args=[], env=env)
    with TemporaryFile(mode="w+") as errors:
        async with stdio_client(server, errlog=errors) as io:
            async with ClientSession(*io) as session:
                caps = (await session.initialize()).capabilities
                names = {"tools": [], "resources": [], "prompts": []}
                if caps.tools is not None:
                    names["tools"] = sorted(t.name for t in (await session.list_tools()).tools)
                if caps.resources is not None:
                    names["resources"] = sorted(
                        str(r.uri) for r in (await session.list_resources()).resources
                    )
                if caps.prompts is not None:
                    names["prompts"] = sorted(
                        p.name for p in (await session.list_prompts()).prompts
                    )
                if query not in names["tools"]:
                    return names, None
                reply = await session.call_tool(query, {})
                if reply.isError or len(reply.content) != 1 or reply.content[0].type != "text":
                    return names, None
                return names, json.loads(reply.content[0].text)


def _check_mcp(name: str, native: dict[str, Any], installed: set[str]) -> dict[str, Any]:
    # Never execute a command string supplied by a capability payload or profile.
    command = name + "-mcp"
    declared = native.get("mcp")
    if (
        not isinstance(declared, dict)
        or declared.get("entry") != command
        or command not in installed
    ):
        return {"ok": False, "error": "entry_mismatch"}
    path, error = _location(command)
    if not path:
        return {"ok": False, "error": error}
    try:
        actual, returned = asyncio.run(
            asyncio.wait_for(_list_mcp(path, name + "_capabilities"), timeout=_TIMEOUT)
        )
    except ImportError:
        return {"ok": False, "error": "missing_mcp_sdk"}
    except asyncio.TimeoutError:
        return {"ok": False, "error": "timeout"}
    except Exception as exc:
        return {"ok": False, "error": "server_failed", "type": type(exc).__name__}
    if not actual["tools"]:
        return {"ok": False, "error": "no_tools"}
    for key, found in actual.items():
        expected = declared.get(key)
        if key == "tools" and isinstance(expected, dict):
            if not all(isinstance(group, list) for group in expected.values()):
                return {"ok": False, "error": "malformed_inventory"}
            expected = [tool for group in expected.values() for tool in group]
        if (
            not isinstance(expected, list)
            or not all(isinstance(x, str) for x in expected)
            or sorted(expected) != found
            or len(set(found)) != len(found)
        ):
            return {"ok": False, "error": f"{key}_mismatch", **actual}
    if not isinstance(returned, dict) or returned.get("ok", True) is not True:
        return {"ok": False, "error": "discovery_failed", **actual}
    if {"ok": True, **returned} != {"ok": True, **native}:
        return {"ok": False, "error": "capabilities_mismatch", **actual}
    return {"ok": True, **actual}


def check_tools(report: dict[str, Any], *, mcp: bool = False) -> dict[str, Any]:
    """Test the selected packages, profile bindings and shared harness commands."""
    from .capabilities import PROBES, _probe_cli

    harness = _entrypoints("md-harness")
    registered = set(harness)
    required = set(report["lead_cli_tools"])
    servers = {}
    for name, role in report["roles"].items():
        tools = _entrypoints(_DISTRIBUTIONS[name])
        registered.update(tools)
        required.update(role["cli_tools"])
        required.update((name, name + "-runner"))
        if mcp:
            servers[name] = _check_mcp(name, role["capabilities"] or {}, tools)
    # MCP servers have no --help contract. They use the separate stdio handshake.
    commands = sorted(n for n in registered if not n.endswith("-mcp"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        checks = dict(zip(commands, pool.map(_help, commands), strict=True))
    for name, role in report["roles"].items():
        command, schema = PROBES[name]
        if role.get("transport") == "native" and checks.get(command[0]) == "ok":
            cli = _probe_cli(command, schema)
            if cli.get("error") or cli.get("capabilities") != role["capabilities"]:
                checks[command[0]] = cli.get("error", "capabilities_mismatch")
    for missing in sorted(required - registered):
        checks[missing] = "unregistered"
    ok = (
        report["all_available"]
        and all(status == "ok" for status in checks.values())
        and all(server["ok"] for server in servers.values())
    )
    return {"ok": ok, "cli": checks, "mcp": servers}
