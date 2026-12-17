"""Discover the Lead's specialists and query their own offline capability commands."""

from __future__ import annotations

import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any

from md_harness.dispatch import pillars

from .profiles import find_repo_root, load_profile, load_skill

# Profiles supply descriptions and skills, never executable shell text.
PROBES = {
    "molorigin": (("molorigin", "capabilities"), "md-molorigin-capabilities/1"),
    "molcat": (("molcat", "capabilities", "--json"), "molcat.capabilities/v1"),
    "prism": (("prism-runner", "capabilities", "--json"), "md-prism-capabilities/1"),
}
TIMEOUT_SECONDS = 60
MAX_REPORT_BYTES = 4 * 1024 * 1024


def _probe(command: tuple[str, ...], schema: str) -> dict[str, Any]:
    call = pillars.resolve_call(command)
    if call is None:
        return {"transport": "cli", **_probe_cli(command, schema)}
    try:
        report = pillars.invoke(call.role, call.operation, call.arguments)
        result = _validated(report, schema)
        if result.get("available") and not pillars.structured_report(call.role, call.operation, report):
            return {"transport": "native", "error": "incomplete_report"}
        return {"transport": "native", **result}
    except Exception as exc:
        # Do not replay a failed call via a potentially different installation.
        return {"transport": "native", "error": "native_failed", "exception": type(exc).__name__}


def _validated(report: Any, schema: str) -> dict[str, Any]:
    if not isinstance(report, dict) or report.get("schema") != schema:
        return {"error": "unexpected_schema"}
    if report.get("ok", True) is not True:
        return {"error": "unsuccessful_report"}
    try:
        raw = json.dumps(report, allow_nan=False)
        if len(raw) > MAX_REPORT_BYTES:
            return {"error": "report_too_large"}
        return {"available": True, "capabilities": report}
    except (ValueError, TypeError, RecursionError):
        return {"error": "invalid_json"}


def _probe_cli(command: tuple[str, ...], schema: str) -> dict[str, Any]:
    try:
        with TemporaryFile() as output:
            proc = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.DEVNULL,
                timeout=TIMEOUT_SECONDS,
                check=False,
            )
            if proc.returncode:
                return {"error": "command_failed", "exit_code": proc.returncode}
            output.seek(0)
            raw = output.read(MAX_REPORT_BYTES + 1)
        if len(raw) > MAX_REPORT_BYTES:
            return {"error": "report_too_large"}
        return _validated(json.loads(raw), schema)
    except FileNotFoundError:
        return {"error": "command_not_found"}
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    except OSError:
        return {"error": "command_unavailable"}
    except (ValueError, RecursionError):
        return {"error": "invalid_json"}


def capabilities(*, role: str | None = None, repo_root: Path | None = None) -> dict[str, Any]:
    root = find_repo_root(repo_root)
    lead = load_profile("lead-e2e", repo_root=root)
    roles = {}
    for sub in lead.subagents:
        if role and role != sub.name:
            continue
        profile = load_profile(sub.profile, repo_root=root)
        if sub.name not in PROBES:
            raise ValueError(f"No capability command registered for {sub.name}")
        roles[sub.name] = {
            "profile": profile.name,
            "summary": sub.summary or profile.summary,
            "skills": [load_skill(rel, repo_root=root).name for rel in profile.skills],
            "cli_tools": list(sub.cli_tools or profile.cli_tools),
            "cli_cheatsheet": list(profile.cli_cheatsheet),
            "command": list(PROBES[sub.name][0]),
            "available": False,
            "capabilities": None,
        }
    if not roles:
        raise ValueError(f"No matching specialist in {lead.name}")
    if len(roles) == 1:
        name = next(iter(roles))
        roles[name].update(_probe(*PROBES[name]))
    else:
        with ThreadPoolExecutor(max_workers=len(roles)) as pool:
            queries = {name: pool.submit(_probe, *PROBES[name]) for name in roles}
            for name, query in queries.items():
                roles[name].update(query.result())
    for name, info in roles.items():
        info["missing_cli_tools"] = [
            tool for tool in info["cli_tools"] if shutil.which(tool) is None
        ]
        if info.get("transport") == "native":
            info["command"] = ["md-harness", "call", name, "capabilities"]
    return {
        "ok": True,
        "schema": "md-harness-capabilities/1",
        "profile": lead.name,
        "lead_cli_tools": list(lead.cli_tools),
        "all_cli_present": all(shutil.which(t) for t in lead.cli_tools)
        and not any(item["missing_cli_tools"] for item in roles.values()),
        "all_available": all(item["available"] for item in roles.values()),
        "roles": roles,
    }
