"""User-facing workspace setup, inspection and interactive host launch."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from md_harness.host import cli
from md_harness.host.installer import INSTALL_MANIFEST_SCHEMA
from md_harness.host.workspace import (
    CLAUDE_IMPORT,
    HOOK_FILES,
    MANIFEST,
    project_file,
    verify_shared,
)

HOSTS = ("codex", "claude")
HOST_TREES = {
    "codex": (".agents/skills/", ".agents/agents/", ".codex/agents/"),
    "claude": (".claude/skills/", ".claude/agents/"),
}


def _start(root: Path, host: str | None, forwarded: list[str]) -> int:
    root = root.expanduser().resolve()
    path = project_file(root, MANIFEST)
    if not path.is_file():
        raise ValueError(f"No MolDarwin installation in {root}. Run moldarwin init first.")
    try:
        manifest = json.loads(path.read_bytes())
    except ValueError as exc:
        raise ValueError(f"Invalid installation manifest at {path}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != INSTALL_MANIFEST_SCHEMA:
        raise ValueError(f"Unrecognized installation manifest at {path}")
    hosts = manifest.get("hosts", [manifest.get("host")])
    if not isinstance(hosts, list) or not hosts or not all(isinstance(h, str) for h in hosts):
        raise ValueError(f"Invalid host list in {path}")
    if host and host not in hosts:
        raise ValueError(f"{host} is not configured in {root}. Installed hosts: {', '.join(hosts)}")
    choices = [host] if host else [h for h in HOSTS if h in hosts]
    if not choices:
        raise ValueError(f"No Codex or Claude Code configuration found in {root}")
    for selected in choices:
        executable = shutil.which(selected)
        if executable:
            break
    else:
        raise FileNotFoundError(f"Cannot find {' or '.join(choices)} on PATH")

    _verify_launch_files(root, manifest, selected)
    if selected == "codex" and "--ephemeral" in forwarded and manifest.get("subagents"):
        print(
            "Ephemeral Codex sessions may lack the parent history required by named agents. "
            "Use a persistent session for delegation or md-subagent for isolated scripts.",
            file=sys.stderr,
        )
    # Inherit the terminal and the host's normal trust and approval prompts.
    command = [str(Path(executable).absolute()), *forwarded]
    return subprocess.run(command, cwd=root).returncode


def _verify_launch_files(root: Path, manifest: dict, selected: str) -> None:
    """Only require the chosen host's local installation, leaving user settings alone."""
    records = {item["path"]: item for item in manifest.get("files", [])}
    entries = ["AGENTS.md"]
    legacy = "hosts" not in manifest
    if legacy:
        print(
            "Legacy workspace. Re-run moldarwin init with your settings to update it.",
            file=sys.stderr,
        )
    elif selected == "claude":
        entries.append(CLAUDE_IMPORT)
    else:
        override = "AGENTS.override.md"
        if override in records:
            entries.append(override)
        elif (root / override).exists():
            raise ValueError(
                f"Unmanaged {override} would shadow AGENTS.md. Run moldarwin init to update it."
            )
    if not legacy:
        entries.append(HOOK_FILES[selected])
        entries.extend(name for name in records if name.startswith(HOST_TREES[selected]))
    for name in entries:
        try:
            data = project_file(root, name).read_bytes()
            if name in records:
                if not verify_shared(records[name], data):
                    raise ValueError("managed content changed")
            elif not legacy:
                raise ValueError("missing installation record")
            elif not data:
                raise ValueError("empty file")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(
                f"Invalid {name} in {root}: {exc}. Run moldarwin doctor or moldarwin init to repair it."
            ) from exc


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        from md_harness.dispatch.pillars import inherit_console_path

        inherit_console_path()
    args = list(sys.argv[1:] if argv is None else argv)
    forwarded = []
    if "--" in args and (args[:1] == ["start"] or args[:2] == ["--json", "start"]):
        pos = args.index("--")
        args, forwarded = args[:pos], args[pos + 1 :]
    parser = cli.build_parser(prog="moldarwin")
    options = parser.parse_args(args)
    if options.command == "start":
        try:
            return _start(options.directory or Path.cwd(), options.host, forwarded)
        except KeyboardInterrupt:
            return 130
        except (ValueError, OSError, KeyError, TypeError) as exc:
            print(f"moldarwin start: {exc}", file=sys.stderr)
            return 127 if isinstance(exc, FileNotFoundError) else 1
    if options.command in {"init", "doctor"}:
        if options.directory and options.target:
            parser.error("Choose either DIR or --target")
        options.target = options.directory or options.target
        if options.target is None and (options.command == "init" or Path(MANIFEST).is_file()):
            options.target = Path.cwd()
    return cli.dispatch(options)


if __name__ == "__main__":
    raise SystemExit(main())
