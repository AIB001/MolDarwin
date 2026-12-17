"""Unified parallel multi-host subagent launcher with strict <=3072-byte receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import pillars
from .gpu_lease import GpuLeaseError, GpuLeaseManager, utc_iso

RECEIPT_SCHEMA = "md-subagent-receipt/1"
MAX_RECEIPT_BYTES = 3072
RECEIPT_KEYS = (
    "schema",
    "role",
    "run_id",
    "status",
    "summary",
    "artifacts",
    "metrics",
    "trace_path",
    "warnings",
)
VALID_HOSTS = ("codex", "claude", "antigravity", "script")
VALID_ROLES = pillars.ROLES
VALID_STATUSES = frozenset({"ok", "error", "timeout", "partial", "running"})
# Detached jobs can be accepted before their scientific results are available.
DISPATCH_ACCEPTED = frozenset({"ok", "running"})

ENV_RUNS_DIR = "MOLDARWIN_RUNS_DIR"
ENV_CODEX_BIN = "MOLDARWIN_CODEX_BIN"
ENV_CLAUDE_BIN = "MOLDARWIN_CLAUDE_BIN"
ENV_AGY_BIN = "MOLDARWIN_AGY_BIN"
ENV_CODEX_MODEL = "MOLDARWIN_CODEX_MODEL"
ENV_CODEX_REASONING_EFFORT = "MOLDARWIN_CODEX_REASONING_EFFORT"
ENV_CODEX_CONFIG = "MOLDARWIN_CODEX_CONFIG"


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, tuple):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def serialize_receipt(receipt: Mapping[str, Any], *, max_bytes: int = MAX_RECEIPT_BYTES) -> bytes:
    """Serialize receipt to UTF-8 JSON bytes (pretty if it fits, compact otherwise)."""
    pretty = (
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    if len(pretty) <= max_bytes:
        return pretty
    return (
        json.dumps(
            receipt, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
        )
        + "\n"
    ).encode("utf-8")


def _compact_size(receipt: Mapping[str, Any]) -> int:
    return len(
        (
            json.dumps(
                receipt, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
            )
            + "\n"
        ).encode("utf-8")
    )


def _truncate_str_to_json_budget(text: str, max_utf8_bytes: int) -> str:
    if max_utf8_bytes <= 0:
        return ""
    if len(json.dumps(text, ensure_ascii=False).encode("utf-8")) <= max_utf8_bytes:
        return text
    suffix = "..."
    lo, hi = 0, len(text)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = (text[:mid] + suffix) if mid < len(text) else text[:mid]
        encoded_len = len(json.dumps(candidate, ensure_ascii=False).encode("utf-8"))
        if encoded_len <= max_utf8_bytes:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _normalize_artifact(item: Any) -> dict[str, Any]:
    if isinstance(item, Mapping):
        out: dict[str, Any] = {}
        for key in ("path", "kind", "sha256", "name", "artifact_id", "bytes"):
            if key in item and item[key] is not None:
                out[key] = item[key]
        if not out:
            for k, v in list(item.items())[:4]:
                out[str(k)] = v
        return out
    return {"path": str(item)}


def build_bounded_receipt(
    *,
    role: str,
    run_id: str,
    status: str,
    summary: str,
    trace_path: str | Path,
    artifacts: Sequence[Any] = (),
    metrics: Mapping[str, Any] | None = None,
    warnings: Sequence[str] = (),
    max_bytes: int = MAX_RECEIPT_BYTES,
) -> dict[str, Any]:
    """Build a schema-valid ``md-subagent-receipt/1`` guaranteed <= ``max_bytes`` UTF-8."""
    norm_status = str(status).strip().lower()
    if norm_status not in VALID_STATUSES:
        norm_status = "error"

    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "role": str(role),
        "run_id": str(run_id),
        "status": norm_status,
        "summary": str(summary).strip(),
        "artifacts": [_sanitize_json_value(_normalize_artifact(a)) for a in artifacts],
        "metrics": _sanitize_json_value(dict(metrics or {})),
        "trace_path": str(trace_path),
        "warnings": [str(w) for w in warnings if str(w).strip()],
    }

    if _compact_size(receipt) <= max_bytes:
        return receipt

    trunc_marker = "receipt_truncated_see_trace"
    if trunc_marker not in receipt["warnings"]:
        receipt["warnings"].append(trunc_marker)

    # Stage 1: trim warnings length & count.
    if _compact_size(receipt) > max_bytes:
        trimmed_warnings = [w[:120] for w in receipt["warnings"] if w != trunc_marker][:5]
        trimmed_warnings.append(trunc_marker)
        receipt["warnings"] = trimmed_warnings

    # Stage 2: compact artifacts to minimal keys, then drop trailing artifacts.
    if _compact_size(receipt) > max_bytes and receipt["artifacts"]:
        receipt["artifacts"] = [
            {k: a[k] for k in ("path", "kind", "sha256") if k in a}
            for a in receipt["artifacts"]
        ]
        omitted = 0
        while receipt["artifacts"] and _compact_size(receipt) > max_bytes:
            receipt["artifacts"].pop()
            omitted += 1
        if omitted:
            receipt["metrics"]["artifacts_omitted"] = omitted

    # Stage 3: compact metric values and drop non-essential metrics if needed.
    if _compact_size(receipt) > max_bytes and receipt["metrics"]:
        compact_metrics: dict[str, Any] = {}
        for k, v in receipt["metrics"].items():
            if isinstance(v, (int, float, bool)) or v is None:
                compact_metrics[str(k)] = v
            elif isinstance(v, str):
                compact_metrics[str(k)] = v[:80]
            else:
                encoded_v = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                if len(encoded_v.encode("utf-8")) <= 80:
                    compact_metrics[str(k)] = v
        receipt["metrics"] = compact_metrics

        essential = {"exit_code", "duration_s", "artifacts_omitted"}
        drop_order = sorted(
            (k for k in receipt["metrics"] if k not in essential),
            key=lambda key: len(
                json.dumps(receipt["metrics"][key], ensure_ascii=False).encode("utf-8")
            ),
            reverse=True,
        )
        for key in drop_order:
            if _compact_size(receipt) <= max_bytes:
                break
            receipt["metrics"].pop(key, None)

    # Stage 4: binary-search truncate summary to fit exact UTF-8 byte budget.
    if _compact_size(receipt) > max_bytes:
        empty_summary = dict(receipt, summary="")
        overhead = _compact_size(empty_summary) - 2  # exclude '""'
        available = max_bytes - overhead
        if available >= 2:
            receipt["summary"] = _truncate_str_to_json_budget(receipt["summary"], available)
        else:
            receipt["summary"] = ""

    # Stage 5: last-resort trimming if remaining lists still exceed max_bytes.
    if _compact_size(receipt) > max_bytes:
        receipt["artifacts"] = []
        receipt["metrics"] = {}
        receipt["warnings"] = [trunc_marker]
        empty_summary = dict(receipt, summary="")
        overhead = _compact_size(empty_summary) - 2
        available = max(2, max_bytes - overhead)
        receipt["summary"] = _truncate_str_to_json_budget(receipt["summary"], available)

    if _compact_size(receipt) > max_bytes:
        receipt["summary"] = ""
        receipt["warnings"] = []

    return receipt


def validate_receipt(receipt: Mapping[str, Any], *, max_bytes: int = MAX_RECEIPT_BYTES) -> list[str]:
    """Return a list of schema/size violations (empty list means valid)."""
    errors: list[str] = []
    for key in RECEIPT_KEYS:
        if key not in receipt:
            errors.append(f"missing required key: {key}")
    if receipt.get("schema") != RECEIPT_SCHEMA:
        errors.append(f"expected schema {RECEIPT_SCHEMA!r}, got {receipt.get('schema')!r}")
    if not isinstance(receipt.get("role"), str) or not receipt["role"].strip():
        errors.append("role must be a non-empty string")
    if not isinstance(receipt.get("run_id"), str) or not receipt["run_id"].strip():
        errors.append("run_id must be a non-empty string")
    if receipt.get("status") not in VALID_STATUSES:
        errors.append(f"invalid status: {receipt.get('status')!r}")
    if not isinstance(receipt.get("summary"), str):
        errors.append("summary must be a string")
    if not isinstance(receipt.get("artifacts"), list):
        errors.append("artifacts must be a list")
    if not isinstance(receipt.get("metrics"), Mapping):
        errors.append("metrics must be a mapping")
    if not isinstance(receipt.get("trace_path"), str) or not receipt["trace_path"].strip():
        errors.append("trace_path must be a non-empty string")
    if not isinstance(receipt.get("warnings"), list):
        errors.append("warnings must be a list")
    encoded = serialize_receipt(receipt, max_bytes=max_bytes)
    if len(encoded) > max_bytes:
        errors.append(f"receipt exceeds {max_bytes} UTF-8 bytes ({len(encoded)} bytes)")
    return errors


def write_receipt(path: Path, receipt: Mapping[str, Any], *, max_bytes: int = MAX_RECEIPT_BYTES) -> bytes:
    """Atomically write a bounded UTF-8 receipt JSON file and return written bytes."""
    encoded = serialize_receipt(receipt, max_bytes=max_bytes)
    if len(encoded) > max_bytes:
        raise ValueError(
            f"Refusing to write oversized receipt ({len(encoded)} > {max_bytes} bytes)"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    tmp.write_bytes(encoded)
    os.replace(tmp, path)
    return encoded


def default_runs_dir(runs_dir: str | Path | None = None) -> Path:
    if runs_dir is not None:
        return Path(runs_dir).expanduser().resolve()
    env_dir = os.environ.get(ENV_RUNS_DIR)
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.cwd() / ".md_harness" / "subagents").resolve()


@dataclass
class SubagentTask:
    """Declarative specification for a single subagent execution."""

    role: str
    host: str = "script"
    command: list[str] = field(default_factory=list)
    prompt: str = ""
    run_id: str | None = None
    timeout_s: float = 600.0
    gpu_count: int = 0
    gpu_pool: str | None = None
    gpu_state_dir: str | Path | None = None
    dry_run_gpu: bool = False
    profile_dir: str | Path | None = None
    host_bin: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    codex_config: str | Path | None = None
    extra_args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    source_workspace: str | Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    workflow: dict[str, Any] | None = None
    # Assigned only by the sequence runner after independent verification.
    upstream_artifacts: tuple[str, ...] = ()
    reject_empty_delivery: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SubagentTask:
        raw_cmd = data.get("command")
        if isinstance(raw_cmd, str):
            cmd = shlex.split(raw_cmd)
        elif isinstance(raw_cmd, Sequence):
            cmd = [str(x) for x in raw_cmd]
        else:
            cmd = []
        return cls(
            role=str(data.get("role", "molcat")),
            host=str(data.get("host", "script")),
            command=cmd,
            prompt=str(data.get("prompt", "")),
            run_id=str(data["run_id"]) if data.get("run_id") else None,
            timeout_s=float(data.get("timeout_s", data.get("timeout", 600.0))),
            gpu_count=int(data.get("gpu_count", 0)),
            gpu_pool=str(data["gpu_pool"]) if data.get("gpu_pool") is not None else None,
            gpu_state_dir=data.get("gpu_state_dir"),
            dry_run_gpu=bool(data.get("dry_run_gpu", False)),
            profile_dir=data.get("profile_dir"),
            host_bin=str(data["host_bin"]) if data.get("host_bin") else None,
            model=str(data["model"]) if data.get("model") else None,
            reasoning_effort=str(data["reasoning_effort"]) if data.get("reasoning_effort") else None,
            codex_config=data.get("codex_config"),
            extra_args=[str(x) for x in (data.get("extra_args") or [])],
            env={str(k): str(v) for k, v in (data.get("env") or {}).items()},
            source_workspace=data.get("source_workspace"),
            metadata=dict(data.get("metadata") or {}),
            workflow=data.get("workflow"),
        )


def _failed_reply(reply: Mapping[str, Any]) -> bool:
    return (
        reply.get("ok") is False or reply.get("is_error") is True
        or str(reply.get("status", "")).lower() in ("error", "failed", "partial_failure", "timeout")
    )


def _try_parse_json_stdout(stdout: str) -> dict[str, Any] | None:
    stripped = stdout.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    # A worker may mix plain log lines with JSON objects. Decode complete objects,
    # including pretty-printed ones, without mistaking nested keys for new replies.
    decoder = json.JSONDecoder()
    replies = []
    malformed = 0
    end = 0
    for match in re.finditer(r"(?m)^[ \t]*(\{)", stripped):
        start = match.start(1)
        if start < end:
            continue
        try:
            parsed, end = decoder.raw_decode(stripped, start)
        except json.JSONDecodeError:
            malformed += 1
            continue
        newline = stripped.find("\n", end)
        if stripped[end : newline if newline >= 0 else len(stripped)].strip():
            malformed += 1
            continue
        replies.append(parsed)
    if malformed:
        return {
            "schema": "md-call-results/1",
            "ok": False,
            "status": "error",
            "error": f"Malformed or truncated JSON output (invalid records: {malformed})",
            "warnings": ["malformed_json_output"],
            "result_count": len(replies),
            "results": replies,
        }
    if not replies:
        return None
    if len(replies) == 1 or (
        replies[-1].get("type") == "result" and "is_error" in replies[-1]
        and any(item.get("type") == "system" for item in replies)
    ):
        return replies[-1]
    status = "ok"
    if any(_failed_reply(item) for item in replies):
        status = "error"
    elif any(item.get("status") == "partial" for item in replies):
        status = "partial"
    elif any(item.get("status") == "running" for item in replies):
        status = "running"
    result = {"schema": "md-call-results/1", "result_count": len(replies), "results": replies}
    # A sequence of arbitrary log dictionaries cannot satisfy a delivery contract.
    if status != "ok" or all(item.get("ok") is True or item.get("status") == "ok" for item in replies):
        result["status"] = status
        result["ok"] = status in DISPATCH_ACCEPTED
    for key in ("artifacts", "warnings", "traits"):
        if any(key in item for item in replies):
            combined = []
            for item in replies:
                values = item.get(key, [])
                if not isinstance(values, list):
                    result.update(ok=False, status="error")
                    break
                combined.extend(values)
            result[key] = combined
    return result


def _build_host_command(
    task: SubagentTask,
    *,
    workspace_dir: Path,
) -> list[str]:
    if task.host == "script":
        if task.command:
            return list(task.command) + list(task.extra_args)
        raise ValueError("host='script' requires a non-empty command")
    if task.host == "codex":
        binary = task.host_bin or os.environ.get(ENV_CODEX_BIN) or "codex"
        if task.command:
            return [binary, *task.command, *task.extra_args]
        if not task.prompt:
            raise ValueError("host='codex' requires --prompt or --command")
        resolved_model = task.model or os.environ.get(ENV_CODEX_MODEL)
        resolved_effort = task.reasoning_effort or os.environ.get(ENV_CODEX_REASONING_EFFORT)
        cmd_parts = [binary, "exec", "--cd", str(workspace_dir)]
        if "--skip-git-repo-check" not in task.extra_args:
            cmd_parts.append("--skip-git-repo-check")
        if resolved_model:
            cmd_parts.extend(["-m", resolved_model])
        if resolved_effort:
            cmd_parts.extend(["-c", f'model_reasoning_effort="{resolved_effort}"'])
        cmd_parts.extend(task.extra_args)
        cmd_parts.append(task.prompt)
        return cmd_parts
    if task.host == "claude":
        binary = task.host_bin or os.environ.get(ENV_CLAUDE_BIN) or "claude"
        if task.command:
            return [binary, *task.command, *task.extra_args]
        if not task.prompt:
            raise ValueError("host='claude' requires --prompt or --command")
        return [binary, "-p", task.prompt, "--output-format", "json", *task.extra_args]
    if task.host == "antigravity":
        binary = task.host_bin or os.environ.get(ENV_AGY_BIN) or "agy"
        if task.command:
            return [binary, *task.command, *task.extra_args]
        if not task.prompt:
            raise ValueError("host='antigravity' requires --prompt or --command")
        return [binary, "-p", task.prompt, *task.extra_args]
    raise ValueError(f"Unsupported host {task.host!r}; expected one of {VALID_HOSTS}")


def _copy_profile_dir(src: Path, dst: Path) -> None:
    if not src.is_dir():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        elif item.is_file():
            shutil.copy2(item, target)


def _stage_installed_role(task: SubagentTask, workspace: Path) -> bool:
    """Mount only the requested specialist's installed instructions in a model workspace."""
    if task.host == "script" or task.role not in VALID_ROLES:
        return False
    root = Path(task.source_workspace or Path.cwd()).expanduser().resolve()
    manifest_path = root / ".md_harness" / "md-harness-install.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if task.role not in manifest.get("subagents", []):
        return False
    skills = manifest.get("subagent_skills", {}).get(task.role)
    if not skills:
        raise ValueError(f"Missing installed skills for {task.role}. Reinstall the lead profile.")
    host = task.host if manifest["host"] == "both" else manifest["host"]
    base = Path(".claude" if host == "claude" else ".agents")
    agent = base / "agents" / f"{task.role}.md"
    skill_dirs = {base / "skills" / name for name in skills}
    required = {agent, *(folder / "SKILL.md" for folder in skill_dirs)}
    for record in manifest["files"]:
        rel = Path(record["path"])
        if rel != agent and not any(rel.is_relative_to(folder) for folder in skill_dirs):
            continue
        src = root / rel
        dst = workspace / ("AGENTS.md" if rel == agent else rel)
        if (
            ".." in rel.parts
            or not src.resolve().is_relative_to(root)
            or not dst.resolve().is_relative_to(workspace)
            or not src.is_file()
            or sha256_file(src) != record["sha256"]
        ):
            raise ValueError(f"Missing or modified {task.role} instructions: {rel}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        required.discard(rel)
    if required:
        raise ValueError(f"Incomplete {task.role} skill manifest")
    if task.host == "claude":
        entry = workspace / ".claude" / "CLAUDE.md"
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_text("@../AGENTS.md\n", encoding="utf-8")
    return True


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            pass


# Dedicated threads avoid nested batch pool starvation. Only stateless queries may finish
# after a caller times out. No job, write, lease or workspace operation runs on this pool.
_QUERY_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="md-native")


def _inline_query(call: pillars.PillarCall) -> tuple[str, int]:
    """Run stateless computations in the dispatcher without changing cwd or environment."""
    try:
        payload = pillars.invoke(call.role, call.operation, call.arguments)
        return json.dumps(payload, allow_nan=False, ensure_ascii=False) + "\n", pillars.exit_code(
            call.role, call.operation, payload
        )
    except SystemExit:
        return json.dumps({"ok": False, "error": "A query requires a structured response"}) + "\n", 1
    except Exception as exc:
        return json.dumps(pillars.error_payload(exc)) + "\n", 1


class SubagentRunner:
    """Runs isolated subagents sequentially or in parallel and emits <=3072-byte receipts."""

    def __init__(self, runs_dir: str | Path | None = None) -> None:
        self.runs_dir = default_runs_dir(runs_dir)

    def _write_status(self, run_dir: Path, payload: Mapping[str, Any]) -> None:
        status_path = run_dir / "status.json"
        tmp = run_dir / f".status.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, status_path)

    def run_one(self, task: SubagentTask) -> dict[str, Any]:
        """Execute a single isolated subagent task and return its bounded receipt."""
        if task.host not in VALID_HOSTS:
            raise ValueError(f"Unsupported host: {task.host!r}")
        if not task.role.strip():
            raise ValueError("role must be non-empty")

        run_id = task.run_id or f"{task.role}-{uuid.uuid4().hex[:10]}"
        run_dir = (self.runs_dir / run_id).resolve()
        workspace_dir = run_dir / "workspace"
        codex_home = run_dir / "codex_home"
        claude_home = run_dir / "claude_home"
        profile_copy = run_dir / "profile"
        trace_path = run_dir / "trace.json"
        receipt_path = run_dir / "receipt.json"

        execution = None
        table = None
        preparations = []
        if task.workflow is not None:
            from md_harness.bridges.review import digest
            from md_harness.dispatch.recipes import prepare

            if task.host != "script" or run_dir.parent != self.runs_dir:
                raise ValueError("Recipes require a local script task with an isolated run ID")
            execution = prepare(task.role, task.workflow, Path.cwd())
            execution["reject_empty_delivery"] = task.reject_empty_delivery
            contract = {k: execution[k] for k in ("base_require", "outputs", "native_report")}
            table = task.workflow.get("prepare_table")
            execution["invocation"] = digest([
                task.command, task.extra_args, task.workflow.get("tools", {}),
                task.env, task.timeout_s, task.gpu_count, task.gpu_pool, contract, table,
                task.reject_empty_delivery,
            ])

        workspace_dir.mkdir(parents=True, exist_ok=execution is None)
        codex_home.mkdir(parents=True, exist_ok=True)
        claude_home.mkdir(parents=True, exist_ok=True)
        if task.profile_dir is not None:
            src_profile = Path(task.profile_dir).expanduser().resolve()
            _copy_profile_dir(src_profile, profile_copy)
            if task.host == "codex":
                _copy_profile_dir(src_profile, codex_home)
            elif task.host == "claude":
                _copy_profile_dir(src_profile, claude_home)
        raw_codex_cfg = task.codex_config or os.environ.get(ENV_CODEX_CONFIG)
        if task.host == "codex" and raw_codex_cfg:
            cfg_src = Path(raw_codex_cfg).expanduser().resolve()
            if cfg_src.is_file():
                cfg_dst = codex_home / "config.toml"
                shutil.copy2(cfg_src, cfg_dst)
                cfg_dst.chmod(0o600)

        start_utc = utc_iso()
        started_mono = time.monotonic()
        self._write_status(
            run_dir,
            {
                "run_id": run_id,
                "role": task.role,
                "host": task.host,
                "status": "running",
                "start_utc": start_utc,
                "workspace": str(workspace_dir),
                "trace_path": str(trace_path),
                "receipt_path": str(receipt_path),
            },
        )

        gpu_mgr: GpuLeaseManager | None = None
        lease_id: str | None = None
        leased_gpu_ids: list[str] = []
        warnings: list[str] = []
        stdout = ""
        stderr = ""
        exit_code: int | None = None
        status = "error"
        error_detail: str | None = None
        cmd: list[str] = []
        routes: list[dict[str, Any]] = []

        try:
            if _stage_installed_role(task, workspace_dir) and task.prompt:
                task = replace(
                    task,
                    prompt="Read AGENTS.md and its linked specialist skills first.\n" + task.prompt,
                )
            cmd = _build_host_command(task, workspace_dir=workspace_dir)

            if task.gpu_count > 0:
                gpu_mgr = GpuLeaseManager(
                    state_dir=task.gpu_state_dir or os.getenv("MOLDARWIN_GPU_STATE_DIR") or (self.runs_dir / "_gpu_leases"),
                    pool=task.gpu_pool,
                )
                lease_res = gpu_mgr.lease(
                    count=task.gpu_count,
                    owner=run_id,
                    dry_run=task.dry_run_gpu,
                )
                lease_obj = lease_res["lease"]
                lease_id = lease_obj["lease_id"]
                leased_gpu_ids = list(lease_obj["gpu_ids"])
                if lease_obj.get("dry_run"):
                    warnings.append("gpu_dry_run_mode")

            child_env = os.environ.copy()
            child_env.update(task.env)
            if execution is not None:
                child_env.pop("MD_PREPARED_TABLE", None)
                child_env.pop("MD_TABLE_INPUT", None)
            if table is not None:
                from md_harness.dispatch.adaptation import prepare_table

                folder = run_dir / "table"
                selection = prepare_table(task.role, table, Path.cwd(), folder, task.upstream_artifacts)
                execution["table"] = selection
                execution["invocation"] = digest([execution["invocation"], selection])
                child_env["MD_TABLE_INPUT"] = str(folder / "input.json")
                if selection["mode"] != "fallback":
                    child_env["MD_PREPARED_TABLE"] = str(folder / "prepared.json")
            child_env["MOLDARWIN_RUN_ID"] = run_id
            child_env["MOLDARWIN_ROLE"] = task.role
            child_env["MOLDARWIN_RUN_DIR"] = str(run_dir)
            child_env["MOLDARWIN_CALL_LOG"] = str(run_dir / "native_calls.jsonl")
            child_env["MOLDARWIN_WORKSPACE"] = str(workspace_dir)
            child_env["MOLDARWIN_TRACE_PATH"] = str(trace_path)
            child_env["MOLDARWIN_RECEIPT_PATH"] = str(receipt_path)
            child_env["CODEX_HOME"] = str(codex_home)
            child_env["CLAUDE_CONFIG_DIR"] = str(claude_home)
            if profile_copy.is_dir():
                child_env["MOLDARWIN_PROFILE_DIR"] = str(profile_copy)
            if task.source_workspace is not None:
                child_env["MOLDARWIN_SOURCE_WORKSPACE"] = str(
                    Path(task.source_workspace).expanduser().resolve()
                )
            if task.gpu_count > 0:
                child_env["CUDA_VISIBLE_DEVICES"] = ",".join(leased_gpu_ids)
                child_env["MOLDARWIN_GPU_IDS"] = ",".join(leased_gpu_ids)

            steps = execution["steps"] if execution else []
            for step in [*steps, None]:
                argv = task.workflow["tools"][step] if step else cmd
                remaining = task.timeout_s
                if steps or table is not None:
                    remaining -= time.monotonic() - started_mono
                    if remaining <= 0:
                        status = "timeout"
                        warnings.append("wall_time_timeout")
                        break
                if step and isinstance(argv, dict):
                    from md_harness.dispatch.table_tools import run_tool

                    fact = run_tool(task.role, step, argv, Path.cwd(), workspace_dir, task.upstream_artifacts)
                    preparations.append({"tool": step, "ok": True, "exit_code": 0, "receipt": fact})
                    continue
                call = pillars.resolve_call(argv, child_env) if task.host == "script" else None
                if call and call.role != task.role:
                    raise ValueError(f"Cannot dispatch {call.role} as {task.role}")
                if call and task.source_workspace is not None:
                    call = call.bind_source(Path(task.source_workspace), workspace_dir)
                inline = call and not task.gpu_count and not table and call.inline_safe(task.env)
                if call:
                    route = {"step": step, "role": call.role, "operation": call.operation,
                             "transport": "native" if inline else "native_worker",
                             "command": call.worker()}
                    if not inline:
                        argv = call.worker()
                    else:
                        route["pid"] = os.getpid()
                    routes.append(route)
                if inline:
                    query = _QUERY_POOL.submit(_inline_query, call)
                    try:
                        stdout, exit_code = query.result(timeout=remaining)
                        status = "ok" if exit_code == 0 else "error"
                    except FutureTimeout:
                        if not query.cancel() and not query.done():
                            # A running Python thread cannot be killed. Its late result is ignored.
                            warnings.append("native_call_still_running")
                        status, exit_code = "timeout", 124
                        error_detail = f"Native request timed out after {task.timeout_s}s"
                        warnings.append("wall_time_timeout")
                else:
                    proc = subprocess.Popen(
                        argv,
                        cwd=str(workspace_dir),
                        env=child_env,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        start_new_session=True,
                    )
                    if call:
                        route["pid"] = proc.pid
                    try:
                        stdout, stderr = proc.communicate(timeout=remaining)
                        exit_code = proc.returncode
                        status = "ok" if exit_code == 0 else "error"
                    except subprocess.TimeoutExpired as exc:
                        _terminate_process_group(proc)
                        raw_out = exc.stdout
                        raw_err = exc.stderr
                        stdout = (
                            raw_out.decode("utf-8", errors="replace")
                            if isinstance(raw_out, bytes)
                            else (raw_out or "")
                        )
                        stderr = (
                            raw_err.decode("utf-8", errors="replace")
                            if isinstance(raw_err, bytes)
                            else (raw_err or "")
                        )
                        exit_code = -int(signal.SIGKILL)
                        status = "timeout"
                        error_detail = f"Subagent timed out after {task.timeout_s}s"
                        warnings.append("wall_time_timeout")
                if step is None:
                    break
                reply = _try_parse_json_stdout(stdout)
                if reply is None and call is None:
                    reply = {}
                success = (status == "ok" and reply is not None and reply.get("ok", True) is True
                           and reply.get("status", "ok") == "ok")
                preparations.append({"tool": step, "ok": success, "exit_code": exit_code})
                stdout = ""
                if not success:
                    status = "timeout" if status == "timeout" else "error"
                    error_detail = f"Preparation failed: {step}"
                    warnings.append("preparation_failed")
                    break
                status, exit_code, stderr = "error", None, ""
        except GpuLeaseError as exc:
            status = "error"
            error_detail = f"{exc.code}: {exc.message}"
            warnings.append(exc.code.lower())
        except (OSError, ValueError) as exc:
            status = "error"
            error_detail = str(exc)
            exit_code = 127 if isinstance(exc, FileNotFoundError) else 1
        finally:
            if gpu_mgr is not None and lease_id is not None and not task.dry_run_gpu:
                try:
                    gpu_mgr.release(lease_id=lease_id)
                except Exception:
                    warnings.append("gpu_lease_release_failed")

        duration_s = round(time.monotonic() - started_mono, 4)
        end_utc = utc_iso()
        parsed_json = _try_parse_json_stdout(stdout)

        final_call = routes[-1] if routes and routes[-1]["step"] is None else None
        if final_call and status == "ok" and parsed_json is None:
            status = "error"
            error_detail = "Missing native JSON response"
        # Build full raw trace saved beside the bounded receipt.
        trace_record = {
            "schema": "md-subagent-trace/1",
            "run_id": run_id,
            "role": task.role,
            "host": task.host,
            "command": cmd,
            "pillar_calls": routes,
            "prompt": task.prompt,
            "workspace": str(workspace_dir),
            "codex_home": str(codex_home),
            "claude_home": str(claude_home),
            "gpu_ids": leased_gpu_ids,
            "gpu_lease_id": lease_id,
            "status": status,
            "exit_code": exit_code,
            "error": error_detail,
            "start_utc": start_utc,
            "end_utc": end_utc,
            "duration_s": duration_s,
            "stdout": stdout,
            "stderr": stderr,
            "parsed_output": parsed_json,
            "metadata": task.metadata,
        }
        # Derive concise receipt fields from child structured JSON if provided.
        artifacts: list[Any] = []
        metrics: dict[str, Any] = {
            "duration_s": duration_s,
            "exit_code": exit_code,
        }
        if leased_gpu_ids:
            metrics["gpu_ids"] = leased_gpu_ids

        summary = ""
        if parsed_json is not None:
            if parsed_json.get("schema") == "md-call-results/1":
                metrics["result_count"] = parsed_json.get("result_count")
            host_failed = False
            if task.host == "claude" and parsed_json.get("type") == "result":
                if parsed_json.get("is_error") or parsed_json.get("subtype") != "success":
                    if status != "timeout":
                        status = "error"
                    host_failed = True
                    summary = str(parsed_json.get("result") or "Claude Code request failed")
                elif isinstance(parsed_json.get("result"), str):
                    receipt = _try_parse_json_stdout(parsed_json["result"])
                    if receipt and receipt.get("schema") == RECEIPT_SCHEMA:
                        parsed_json = receipt
            if (not host_failed and isinstance(parsed_json.get("status"), str)
                    and parsed_json["status"] in VALID_STATUSES and status != "timeout"):
                child_status = str(parsed_json["status"])
                if exit_code == 0 or child_status in {"error", "partial", "timeout"}:
                    status = child_status
            if not final_call and status in DISPATCH_ACCEPTED and _failed_reply(parsed_json):
                status = "error"
                summary = summary or str(parsed_json.get("error") or "Child reported a failure")
            if isinstance(parsed_json.get("summary"), str) and parsed_json["summary"].strip():
                summary = parsed_json["summary"].strip()
            if isinstance(parsed_json.get("artifacts"), list):
                artifacts.extend(parsed_json["artifacts"])
            if isinstance(parsed_json.get("metrics"), Mapping):
                for k, v in parsed_json["metrics"].items():
                    metrics[str(k)] = v
            if isinstance(parsed_json.get("warnings"), list):
                warnings.extend(str(w) for w in parsed_json["warnings"])

        if (run_dir / "native_calls.jsonl").is_file():
            trace_record["native_call_log"] = str(run_dir / "native_calls.jsonl")
        if final_call:
            metrics.update(transport=final_call["transport"], operation=final_call["operation"])
            if parsed_json is not None:
                if task.role == "molcat" and final_call["operation"] == "status":
                    metrics["run_status"] = parsed_json.get("status")
                    if status == "ok" and metrics["run_status"] == "RUNNING":
                        status = "running"
                if (parsed_json.get("status") == "PLANNED" or metrics.get("dry_run")
                        or final_call["operation"] == "plan"):
                    metrics["planned_only"] = True
                if status != "timeout" and pillars.exit_code(
                    final_call["role"], final_call["operation"], parsed_json
                ):
                    if status in DISPATCH_ACCEPTED:
                        status = "error"
                    summary = summary or str(parsed_json.get("error", "Native call failed"))
                elif not summary and status == "ok":
                    suffix = "returned a plan only" if metrics.get("planned_only") else "returned a structured result"
                    summary = f"{task.role} {final_call['operation']} {suffix}"
        trace_record["status"] = status

        if execution is not None:
            from md_harness.verifier.execution import check_delivery

            if final_call:
                execution["pillar_operation"] = final_call["operation"]
            if routes:
                execution["pillar_calls"] = digest(routes)
            facts, errors, files, review = check_delivery(
                execution, parsed_json, workspace_dir, Path.cwd(), table
            )
            trace_record["delivery"] = contract
            if table is not None:
                trace_record["prepare_table"] = table
                metrics["table_mode"] = execution.get("table", {}).get("mode", "failed")
            if review is not None:
                trace_record["review"] = review
            raw_ok = status == "ok" and exit_code == 0 and not errors
            missing = sorted(set(execution["require"]) - set(facts))
            execution.update(run=digest(run_id), raw_ok=raw_ok, seconds=duration_s, facts=facts,
                             output=digest([stdout,files]), preparations=digest(preparations))
            execution["sha256"] = digest(execution)
            trace_record.update(execution=execution, preparations=preparations)
            if errors or missing:
                warnings.extend([*errors, *("missing_" + key for key in missing)])
                if status == "ok":
                    status = "error"
            metrics.update(execution_sha256=execution["sha256"], rule=execution["rule"],
                           steps=execution["steps"], exit_code=exit_code, duration_s=duration_s)
            trace_record["status"] = status
        trace_path.write_text(
            json.dumps(trace_record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        if not summary:
            if error_detail:
                summary = error_detail
            elif stdout.strip():
                first_line = stdout.strip().splitlines()[0]
                summary = first_line[:240]
            elif stderr.strip():
                summary = stderr.strip().splitlines()[-1][:240]
            else:
                summary = f"{task.role} ({task.host}) finished with status={status}"

        receipt = build_bounded_receipt(
            role=task.role,
            run_id=run_id,
            status=status,
            summary=summary,
            artifacts=artifacts,
            metrics=metrics,
            trace_path=str(trace_path),
            warnings=warnings,
        )
        written_bytes = write_receipt(receipt_path, receipt)
        self._write_status(
            run_dir,
            {
                "run_id": run_id,
                "role": task.role,
                "host": task.host,
                "status": receipt["status"],
                "exit_code": exit_code,
                "start_utc": start_utc,
                "end_utc": end_utc,
                "duration_s": duration_s,
                "receipt_bytes": len(written_bytes),
                "workspace": str(workspace_dir),
                "trace_path": str(trace_path),
                "receipt_path": str(receipt_path),
            },
        )
        return receipt

    def run_batch(
        self,
        tasks: Sequence[SubagentTask],
        *,
        parallel: int = 1,
    ) -> list[dict[str, Any]]:
        """Execute multiple subagent tasks concurrently via ThreadPoolExecutor."""
        task_list = list(tasks)
        if not task_list:
            return []
        max_workers = max(1, min(int(parallel), len(task_list)))
        if max_workers == 1:
            return [self.run_one(task) for task in task_list]
        ordered: list[dict[str, Any] | None] = [None] * len(task_list)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(self.run_one, task): idx for idx, task in enumerate(task_list)
            }
            for future in as_completed(future_map):
                idx = future_map[future]
                ordered[idx] = future.result()
        return [item for item in ordered if item is not None]

    def status(self, run_id: str | None = None) -> dict[str, Any]:
        """Inspect status for one run_id or all runs under ``self.runs_dir``."""
        if run_id is not None:
            status_path = self.runs_dir / run_id / "status.json"
            if not status_path.is_file():
                return {"ok": False, "error": f"Run '{run_id}' not found", "run_id": run_id}
            return {"ok": True, "run": json.loads(status_path.read_text(encoding="utf-8"))}
        runs: list[dict[str, Any]] = []
        if self.runs_dir.is_dir():
            for entry in sorted(self.runs_dir.iterdir()):
                st_path = entry / "status.json"
                if entry.is_dir() and st_path.is_file():
                    try:
                        runs.append(json.loads(st_path.read_text(encoding="utf-8")))
                    except json.JSONDecodeError:
                        continue
        return {"ok": True, "runs_dir": str(self.runs_dir), "count": len(runs), "runs": runs}

    def collect(self, run_ids: Sequence[str] | None = None) -> dict[str, Any]:
        """Collect bounded receipts for given run_ids (or all runs in ``self.runs_dir``)."""
        targets: list[str]
        if run_ids:
            targets = list(run_ids)
        elif self.runs_dir.is_dir():
            targets = [
                entry.name
                for entry in sorted(self.runs_dir.iterdir())
                if entry.is_dir() and (entry / "receipt.json").is_file()
            ]
        else:
            targets = []

        receipts: list[dict[str, Any]] = []
        missing: list[str] = []
        invalid: list[dict[str, Any]] = []
        for rid in targets:
            rpath = self.runs_dir / rid / "receipt.json"
            if not rpath.is_file():
                missing.append(rid)
                continue
            raw_bytes = rpath.read_bytes()
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                invalid.append({"run_id": rid, "errors": [f"invalid json: {exc}"]})
                continue
            errs = validate_receipt(parsed)
            if len(raw_bytes) > MAX_RECEIPT_BYTES:
                errs.append(f"file exceeds {MAX_RECEIPT_BYTES} bytes ({len(raw_bytes)} bytes)")
            if errs:
                invalid.append({"run_id": rid, "errors": errs})
            else:
                receipts.append(parsed)
        return {
            "ok": not missing and not invalid,
            "runs_dir": str(self.runs_dir),
            "count": len(receipts),
            "receipts": receipts,
            "missing": missing,
            "invalid": invalid,
        }


def _load_batch_spec(
    spec_path: Path, *, defaults: Mapping[str, Any] | None = None
) -> list[SubagentTask]:
    data = json.loads(spec_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        raw_tasks = data
    elif isinstance(data, dict) and isinstance(data.get("tasks"), list):
        raw_tasks = data["tasks"]
    else:
        raise ValueError("Batch spec JSON must be a list or an object with a 'tasks' list.")
    shared = defaults or {}
    tasks = []
    for item in raw_tasks:
        if not isinstance(item, dict):
            raise ValueError("Each task must be a JSON object")
        if item.get("env") is not None and not isinstance(item["env"], dict):
            raise ValueError("Task env must be a JSON object")
        merged = {**shared, **item}
        merged["env"] = {**shared.get("env", {}), **(item.get("env") or {})}
        tasks.append(SubagentTask.from_dict(merged))
    return tasks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-subagent",
        description="Unified parallel multi-host subagent launcher emitting <=3072-byte receipts.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    run_p = sub.add_parser("run", help="Run one or more subagent tasks")
    run_p.add_argument("--host", choices=list(VALID_HOSTS), default="script")
    run_p.add_argument("--role", choices=list(VALID_ROLES), default="molcat")
    run_p.add_argument("--run-id", help="Explicit run_id (single-task mode)")
    run_p.add_argument("--prompt", default="", help="Prompt text (for codex/claude hosts)")
    run_p.add_argument(
        "--command",
        dest="commands",
        action="append",
        default=[],
        help="Command string (repeatable for parallel execution in script mode)",
    )
    run_p.add_argument(
        "--spec",
        type=Path,
        help="JSON task list. For spec-only runs, task settings override shared execution defaults.",
    )
    run_p.add_argument(
        "--parallel",
        nargs="?",
        const=2,
        default=1,
        type=int,
        help="Enable parallel ThreadPoolExecutor execution (default 1; bare --parallel uses 2)",
    )
    run_p.add_argument("--runs-dir", type=Path, help="Root directory for isolated subagent runs")
    run_p.add_argument(
        "--timeout", type=float, default=600.0,
        help="Time limit in seconds. Workers are terminated. Running in-process calls may finish later.",
    )
    run_p.add_argument("--gpu-count", type=int, default=0, help="Optional GPU slots to lease")
    run_p.add_argument("--gpu-pool", help="Optional GPU pool override")
    run_p.add_argument("--gpu-state-dir", type=Path, help="Optional GPU lease state directory")
    run_p.add_argument(
        "--dry-run-gpu", action="store_true", help="Acquire zero-GPU dry-run lease when gpu-count>0"
    )
    run_p.add_argument("--profile-dir", type=Path, help="Profile dir copied into isolated host home")
    run_p.add_argument("--host-bin", help="Override codex/claude executable path")
    run_p.add_argument("--model", help="Optional model override for codex host")
    run_p.add_argument("--reasoning-effort", help="Optional reasoning effort (e.g. high) for codex host")
    run_p.add_argument("--codex-config", type=Path, help="Optional Codex config.toml copied into isolated CODEX_HOME")
    run_p.add_argument("--source-workspace", type=Path, help="Reference source workspace path")
    run_p.add_argument("--env", action="append", default=[], metavar="KEY=VAL")
    run_p.add_argument("--json", action="store_true", dest="json_output")
    run_p.add_argument("cmd", nargs=argparse.REMAINDER, help="Command tokens after '--'")

    sequence = sub.add_parser("sequence", help="Route a bounded sequence using verified stage results")
    sequence.add_argument("--spec", type=Path, required=True)
    sequence.add_argument("--runs-dir", type=Path)
    sequence.add_argument("--json", action="store_true", dest="json_output")

    tool = sub.add_parser("tool", help="Apply an installed table transformation")
    tool.add_argument("owner", choices=VALID_ROLES)
    tool.add_argument("name")
    tool.add_argument("input", type=Path)
    tool.add_argument("--json", action="store_true", dest="json_output")

    batch_p = sub.add_parser("batch", help="Execute a batch JSON spec concurrently")
    batch_p.add_argument("--spec", type=Path, required=True, help="JSON batch task spec file")
    batch_p.add_argument(
        "--parallel",
        nargs="?",
        const=2,
        default=2,
        type=int,
        help="ThreadPoolExecutor max workers",
    )
    batch_p.add_argument("--runs-dir", type=Path, help="Root directory for isolated subagent runs")
    batch_p.add_argument("--json", action="store_true", dest="json_output")

    status_p = sub.add_parser("status", help="Inspect status of one or all subagent runs")
    status_p.add_argument("run_id", nargs="?", help="Optional run_id")
    status_p.add_argument("--runs-dir", type=Path, help="Root directory for isolated subagent runs")
    status_p.add_argument("--json", action="store_true", dest="json_output")

    collect_p = sub.add_parser("collect", help="Collect bounded receipts from completed runs")
    collect_p.add_argument("run_ids", nargs="*", help="Run IDs to collect (empty = all)")
    collect_p.add_argument("--runs-dir", type=Path, help="Root directory for isolated subagent runs")
    collect_p.add_argument("--json", action="store_true", dest="json_output")
    return parser


def _parse_env(pairs: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Expected KEY=VAL, got {pair!r}")
        k, v = pair.split("=", 1)
        out[k] = v
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.subcommand == "tool":
            from md_harness.dispatch.table_tools import installed_tool, read_table, transform

            program = installed_tool(args.owner, args.name, Path.cwd())
            rows, fact = transform(args.owner, args.name, program, read_table(args.input))
            print(json.dumps({"ok": True, "rows": rows, "receipt": fact}, indent=2 if args.json_output else None))
            return 0
        runner = SubagentRunner(runs_dir=args.runs_dir)
        if args.subcommand == "sequence":
            from md_harness.dispatch.sequence import run_sequence

            result = run_sequence(json.loads(args.spec.read_text(encoding="utf-8")), runner)
            print(json.dumps(result, indent=2 if args.json_output else None, sort_keys=True))
            return 0 if result.get("ok") else 1
        if args.subcommand == "run":
            env_map = _parse_env(args.env)
            tasks: list[SubagentTask] = []
            if args.spec is not None:
                # In mixed runs, command flags belong to the additional command.
                # Never copy its environment or resource grants into unrelated tasks.
                defaults = {}
                if not args.commands and not args.cmd:
                    defaults = {
                        "source_workspace": args.source_workspace,
                        "env": env_map,
                        "timeout": args.timeout,
                        "gpu_count": args.gpu_count,
                        "gpu_pool": args.gpu_pool,
                        "gpu_state_dir": args.gpu_state_dir,
                        "dry_run_gpu": args.dry_run_gpu,
                    }
                tasks.extend(_load_batch_spec(args.spec, defaults=defaults))
            for cmd_str in args.commands:
                tasks.append(
                    SubagentTask(
                        role=args.role,
                        host=args.host,
                        command=shlex.split(cmd_str),
                        prompt=args.prompt,
                        run_id=args.run_id if len(args.commands) == 1 and not tasks else None,
                        timeout_s=args.timeout,
                        gpu_count=args.gpu_count,
                        gpu_pool=args.gpu_pool,
                        gpu_state_dir=args.gpu_state_dir,
                        dry_run_gpu=args.dry_run_gpu,
                        profile_dir=args.profile_dir,
                        host_bin=args.host_bin,
                        model=args.model,
                        reasoning_effort=args.reasoning_effort,
                        codex_config=args.codex_config,
                        env=env_map,
                        source_workspace=args.source_workspace,
                    )
                )
            trailing = list(args.cmd)
            if trailing and trailing[0] == "--":
                trailing = trailing[1:]
            if trailing or (not tasks and args.prompt):
                tasks.append(
                    SubagentTask(
                        role=args.role,
                        host=args.host,
                        command=trailing,
                        prompt=args.prompt,
                        run_id=args.run_id if not tasks else None,
                        timeout_s=args.timeout,
                        gpu_count=args.gpu_count,
                        gpu_pool=args.gpu_pool,
                        gpu_state_dir=args.gpu_state_dir,
                        dry_run_gpu=args.dry_run_gpu,
                        profile_dir=args.profile_dir,
                        host_bin=args.host_bin,
                        model=args.model,
                        reasoning_effort=args.reasoning_effort,
                        codex_config=args.codex_config,
                        env=env_map,
                        source_workspace=args.source_workspace,
                    )
                )
            if not tasks:
                parser.error("Provide --command, --prompt, --spec, or trailing '-- <cmd...>'")
                return 2

            if len(tasks) == 1:
                receipt = runner.run_one(tasks[0])
                print(
                    json.dumps(
                        receipt,
                        ensure_ascii=False,
                        indent=2 if args.json_output else None,
                        sort_keys=True,
                    )
                )
                return 0 if receipt["status"] in DISPATCH_ACCEPTED else 1

            receipts = runner.run_batch(tasks, parallel=args.parallel)
            all_ok = all(r["status"] in DISPATCH_ACCEPTED for r in receipts)
            payload = {
                "ok": all_ok,
                "count": len(receipts),
                "parallel": max(1, int(args.parallel)),
                "receipts": receipts,
            }
            print(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    indent=2 if args.json_output else None,
                    sort_keys=True,
                )
            )
            return 0 if all_ok else 1

        if args.subcommand == "batch":
            tasks = _load_batch_spec(args.spec)
            receipts = runner.run_batch(tasks, parallel=args.parallel)
            all_ok = all(r["status"] in DISPATCH_ACCEPTED for r in receipts)
            payload = {
                "ok": all_ok,
                "count": len(receipts),
                "parallel": max(1, int(args.parallel)),
                "receipts": receipts,
            }
            print(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    indent=2 if args.json_output else None,
                    sort_keys=True,
                )
            )
            return 0 if all_ok else 1

        if args.subcommand == "status":
            result = runner.status(args.run_id)
            print(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    indent=2 if args.json_output else None,
                    sort_keys=True,
                )
            )
            return 0 if result.get("ok") else 1

        if args.subcommand == "collect":
            result = runner.collect(args.run_ids or None)
            print(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    indent=2 if args.json_output else None,
                    sort_keys=True,
                )
            )
            return 0 if result.get("ok") else 1

        parser.error(f"Unknown command: {args.subcommand}")
        return 2
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True))
        return 1


if __name__ == "__main__":
    sys.exit(main())
