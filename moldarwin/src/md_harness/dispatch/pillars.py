"""Local calls to the same specialist entry points used by supervised workers."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import sysconfig
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

ROLES = ("molorigin", "molcat", "prism")


def _local_commands(role: str) -> frozenset[str]:
    """Read the installed specialist's command list only when that specialist is used."""
    from importlib import import_module

    if role not in ROLES:
        return frozenset()
    try:
        package = import_module(role)
    except ModuleNotFoundError as exc:
        if exc.name != role:
            raise
        return frozenset()
    return getattr(package, "LOCAL_COMMANDS", frozenset())


def _molorigin(operation: str, argv: list[str]) -> dict[str, Any]:
    if operation == "audit-evidence":
        from molorigin.offline_audit import invoke

        return invoke(argv)
    if operation in _local_commands("molorigin"):
        from molorigin.cli import invoke_local

        return invoke_local([operation, *argv])
    from molorigin import runner

    return runner.run_molorigin(runner.build_parser().parse_args([operation, *argv]))


def _molcat(operation: str, argv: list[str]) -> dict[str, Any]:
    if operation == "audit-scores":
        from molcat.offline_audit import invoke

        return invoke(argv)
    if operation in {"screen", "plan"}:
        from molcat.runner import invoke

        return invoke(operation, argv)
    from molcat.cli import invoke_local

    return invoke_local([operation, *argv])


def _invoke(role: str, operation: str, arguments: Sequence[str]) -> dict[str, Any]:
    """Return the original native payload. Keep long tasks behind the pillar runners."""
    if isinstance(arguments, (str, bytes)) or not operation or operation.startswith("-"):
        raise ValueError("Supply an operation and a sequence of individual arguments")
    try:
        if role == "molorigin":
            return _molorigin(operation, list(arguments))
        if role == "molcat":
            return _molcat(operation, list(arguments))
        if role == "prism":
            from prism.runner import invoke as prism_invoke

            return prism_invoke([operation, *arguments])
    except SystemExit as exc:
        if exc.code == 0:
            raise
        raise ValueError(f"Invalid arguments for {role} {operation}") from exc
    raise ValueError(f"Unknown specialist: {role}")


def invoke(role: str, operation: str, arguments: Sequence[str] = ()) -> dict[str, Any]:
    """Call a pillar and optionally record calls made inside a supervised Python script."""
    target = os.environ.get("MOLDARWIN_CALL_LOG")
    if not target:
        return _invoke(role, operation, arguments)
    started = time.perf_counter_ns()
    result = None
    try:
        result = _invoke(role, operation, arguments)
        return result
    finally:
        # Diagnostics only. Never persist raw arguments or change the caller's result.
        try:
            event = {
                "pid": os.getpid(),
                "role": role,
                "operation": operation,
                "elapsed_ns": time.perf_counter_ns() - started,
                "returned": result is not None,
                "argv_sha256": hashlib.sha256(json.dumps(list(arguments)).encode()).hexdigest(),
            }
            if role == "prism" and operation == "native" and arguments:
                event["task"] = arguments[0]
            data = (json.dumps(event) + "\n").encode()
            flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(target, flags | getattr(os, "O_NONBLOCK", 0), 0o600)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)
        except (KeyError, AttributeError, OSError, TypeError, ValueError):
            pass


def structured_report(role: str, operation: str, payload: dict[str, Any]) -> bool:
    """Recognize reports that carry a schema or a revision instead of an ok flag."""
    if operation == "capabilities":
        schema = payload.get("schema")
        if role == "prism":
            return (
                schema == "md-prism-capabilities/1"
                and isinstance(payload.get("tasks"), dict)
                or schema == "md-prism-selection/1"
                and isinstance(payload.get("task"), str)
            )
        if role == "molcat":
            return schema == "molcat.capabilities/v1" and isinstance(payload.get("plugins"), dict)
        return schema == "md-molorigin-capabilities/1" and isinstance(
            payload.get("providers"), dict
        )
    if role == "molcat":
        if operation == "model-bundle":
            return bool(payload.get("bundle_sha256")) and bool(payload.get("files"))
        if operation == "assets":
            return bool(payload.get("assets")) and (
                "asset_root" not in payload
                or all(row.get("state") == "ready" for row in payload["assets"])
            )
        if operation == "validate":
            return payload.get("valid") is True and bool(payload.get("revision_id"))
        if operation == "plan":
            return bool(payload.get("revision_id")) and isinstance(payload.get("stages"), list)
        if operation == "plugins":
            return isinstance(payload.get("plugins"), list)
        if operation == "doctor":
            return isinstance(payload.get("backends"), list) and "environment" in payload
    return False


def exit_code(role: str, operation: str, payload: dict[str, Any]) -> int:
    """A native payload can have a domain-specific status. Only runners emit job states."""
    if payload.get("ok", True) is not True:
        return 1
    if operation == "capabilities" or (
        role == "molcat"
        and operation in {"validate", "plan", "plugins", "doctor", "assets", "model-bundle"}
    ):
        return int(not structured_report(role, operation, payload))
    if role == "molcat" and operation == "status":
        return int(payload.get("status") not in {"SUCCEEDED", "RUNNING"})
    if (
        (role == "prism" and operation == "native")
        or (role == "molorigin" and operation in _local_commands("molorigin"))
        or (role == "molcat" and operation != "screen")
    ):
        return 0
    return int(payload.get("status") not in {"ok", "running", "PLANNED"})


def error_payload(exc: Exception) -> dict[str, Any]:
    return {
        "ok": False,
        "code": getattr(exc, "code", type(exc).__name__),
        "error": str(exc),
        "hint": getattr(exc, "hint", None),
    }


def inherit_console_path() -> None:
    """Let an absolute console entry point supply its sibling tools to child hosts."""
    scripts = Path(sysconfig.get_path("scripts")).resolve()
    if not sys.argv or Path(sys.argv[0]).resolve().parent != scripts:
        return
    if not (scripts / "md-harness").is_file():
        return
    os.environ.setdefault("MOLDARWIN_PYTHON_BIN", sys.executable)
    search = os.environ.get("PATH", os.defpath)
    if str(scripts) not in search.split(os.pathsep):
        # Preserve user-selected executables on PATH and explicit per-task overrides.
        os.environ["PATH"] = os.pathsep.join(filter(None, (search, str(scripts))))


def installed_tool(name: str, path: str | None = None) -> str | None:
    """Do not replace a custom executable or a tool selected in a different environment."""
    executable = shutil.which(name, path=path)
    if (
        executable
        and Path(executable).resolve().parent == Path(sysconfig.get_path("scripts")).resolve()
    ):
        return executable
    return None


@dataclass(frozen=True)
class PillarCall:
    role: str
    operation: str
    arguments: tuple[str, ...]
    executable: str

    def bind_source(self, source: Path, workspace: Path) -> PillarCall:
        """Resolve an explicitly mounted audit input without changing worker-relative outputs."""
        pos = {("molcat", "audit-scores"): 0, ("molorigin", "audit-evidence"): 1}.get(
            (self.role, self.operation)
        )
        args = list(self.arguments)
        if pos is None or len(args) <= pos or any(x.startswith("-") for x in args[: pos + 1]):
            return self
        name = args[pos]
        if name.lstrip().startswith("[") or Path(name).is_absolute() or ".." in Path(name).parts:
            return self
        if (workspace / name).exists():
            return self
        root = source.expanduser().resolve()
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            return self
        args[pos] = str(path)
        return replace(self, arguments=tuple(args))

    def inline_safe(self, env: dict[str, str]) -> bool:
        """Only bounded, read-only calls independent of worker paths and process state."""
        if env.keys() - {"MD_SEQUENCE_TRAITS", "MD_SEQUENCE_ARTIFACTS", "CUDA_VISIBLE_DEVICES", "MOLDARWIN_GPU_IDS"}:
            return False
        if self.operation == "capabilities" and self.role == "prism":
            return True
        if env.get("CUDA_VISIBLE_DEVICES") or env.get("MOLDARWIN_GPU_IDS"):
            return False
        if self.operation == "capabilities" or (self.role, self.operation) == ("molcat", "plugins"):
            return True
        args = self.arguments
        if sum(map(len, args)) > 262144:
            return False
        if (self.role, self.operation) == ("molorigin", "audit-evidence"):
            return (
                len(args) >= 2 and not args[0].startswith("-") and args[1].lstrip().startswith("[")
            )
        if (self.role, self.operation) == ("molcat", "audit-scores"):
            # Even argparse abbreviations of --trace-out must stay in the worker.
            return bool(
                args
                and args[0].lstrip().startswith("[")
                and not any(
                    arg.startswith("--") and "--trace-out".startswith(arg.partition("=")[0])
                    for arg in args[1:]
                )
            )
        if (self.role, self.operation) == ("prism", "native"):
            try:
                from prism.native_calls import inline_safe
            except ImportError:
                return False
            return inline_safe(args)
        return False

    def worker(self) -> list[str]:
        return [self.executable, "call", self.role, self.operation, *self.arguments]


def resolve_call(
    argv: Sequence[str], env: dict[str, str | None] | None = None
) -> PillarCall | None:
    """Translate only known machine-readable commands. Preserve explicit paths and shell tools."""
    if len(argv) < 2 or any(arg in {"-h", "--help"} for arg in argv):
        return None
    head, op, *args = argv
    if head not in {"md-harness", "moldarwin"} and head.removesuffix("-runner") not in ROLES:
        return None
    path = (env or {}).get("PATH", os.environ.get("PATH"))
    if not path or not installed_tool(head, path):
        return None
    if head in {"md-harness", "moldarwin"} and op == "call" and len(args) >= 2:
        role, op, *args = args
        if role not in ROLES:
            return None
    elif head == "molcat" and op == "assets" and args[:1] not in (["list"], ["status"]):
        return None
    elif head == "molcat-runner":
        role, op, args = "molcat", "screen", list(argv[1:])
    elif head in {"prism-runner", "molorigin-runner"}:
        role = head.removesuffix("-runner")
        if role == "molorigin" and op in _local_commands("molorigin"):
            return None
    elif (
        (head == "molorigin" and op in _local_commands("molorigin"))
        or (head == "molcat" and op in _local_commands("molcat") and "--json" in args)
        or (head == "prism" and op == "capabilities" and "--json" in args)
    ):
        role = head
    else:
        return None
    if op.startswith("-"):
        return None
    executable = installed_tool("md-harness", path)
    if not executable:
        return None
    return PillarCall(role, op, tuple(args), executable)


def call_cli(role: str, operation: str, arguments: Sequence[str]) -> int:
    """Keep stdout machine-readable even if a native library prints progress."""
    from contextlib import redirect_stdout

    try:
        with redirect_stdout(sys.stderr):
            payload = invoke(role, operation, arguments)
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        print(json.dumps(error_payload(exc)))
        return 1
    print(encoded)
    return exit_code(role, operation, payload)
