"""Unified parallel multi-host subagent launcher with strict <=3072-byte receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from md_harness.guards.first_screen import SCREEN_ERRORS, FirstScreen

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
VALID_ROLES = ("molorigin", "molcat", "prism")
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
    task_type: Literal["generic", "first_screen"] = "generic"
    pool: str | Path | None = None
    pool_sha256: str | None = None
    top_percent: int | None = None
    screen_dir: str | None = None
    retry_of: str | None = None

    def screen_contract(self) -> FirstScreen | None:
        if self.task_type == "generic":
            if any(v is not None for v in (
                self.pool, self.pool_sha256, self.top_percent, self.screen_dir, self.retry_of,
            )):
                raise ValueError("Screen options require task_type=first_screen")
            return None
        if self.task_type != "first_screen" or self.role != "molcat":
            raise ValueError("Expected a generic task or a MolCat first_screen task")
        if not isinstance(self.pool, (str, Path)) or not str(self.pool).strip():
            raise ValueError("first_screen requires a registered pool path")
        return FirstScreen(
            pool_sha256=self.pool_sha256 or "",
            top_percent=FirstScreen.top_percent if self.top_percent is None else self.top_percent,
            screen_dir=FirstScreen.screen_dir if self.screen_dir is None else self.screen_dir,
        )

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
            task_type=data.get("task_type", "generic"),
            pool=data.get("pool"),
            pool_sha256=data.get("pool_sha256"),
            top_percent=data.get("top_percent"),
            screen_dir=data.get("screen_dir"),
            retry_of=data.get("retry_of"),
        )


def _try_parse_json_stdout(stdout: str) -> dict[str, Any] | None:
    stripped = stdout.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    # Fallback: check the last JSON object line in case logs preceded JSON output.
    for line in reversed(stripped.splitlines()):
        candidate = line.strip()
        if candidate.startswith("{") and candidate.endswith("}"):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    return None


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


class SubagentRunner:
    """Runs isolated subagents sequentially or in parallel and emits <=3072-byte receipts."""

    def __init__(self, runs_dir: str | Path | None = None) -> None:
        self.runs_dir = default_runs_dir(runs_dir)

    def _run_dir(self, run_id: str) -> Path:
        if (not isinstance(run_id, str) or not run_id.strip() or run_id in (".", "..")
                or Path(run_id).name != run_id or (self.runs_dir / run_id).is_symlink()):
            raise ValueError("Expected an isolated, single-component run ID")
        return self.runs_dir / run_id

    def _write_json(self, path: Path, payload: Mapping[str, Any]) -> None:
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    def _retry_link(self, previous: str, screen: FirstScreen) -> dict[str, str]:
        prior = self._run_dir(previous)
        result = self.collect([previous])
        if not result["ok"]:
            raise ValueError("retry_of must reference a valid completed attempt")
        receipt = result["receipts"][0]
        metrics = receipt["metrics"]
        if (
            receipt["role"] != "molcat" or receipt["run_id"] != previous
            or receipt["status"] == "running" or metrics.get("task_type") != "first_screen"
            or metrics.get("pool_sha256") != screen.pool_sha256
            or metrics.get("top_percent") != screen.top_percent
        ):
            raise ValueError("retry_of must match the first-screen pool and cutoff")
        return {"retry_of": previous, "retry_of_receipt_sha256": sha256_file(prior / "receipt.json")}

    def _check_attempt(self, run_dir: Path, receipt: dict, raw: bytes) -> None:
        """Check the dispatcher's pins before returning or linking a prior attempt."""
        metrics = receipt["metrics"]
        status = self.status(run_dir.name).get("run", {})
        if status.get("task_type") != "first_screen" and metrics.get("task_type") != "first_screen":
            return
        process = run_dir / "trace.json"
        if (
            status.get("receipt_sha256") != hashlib.sha256(raw).hexdigest()
            or receipt["run_id"] != run_dir.name or receipt["status"] != status.get("status")
            or metrics.get("process_trace_path") != str(process) or process.is_symlink()
            or metrics.get("process_trace_sha256") != sha256_file(process)
        ):
            raise ValueError("Changed first-screen dispatch evidence")
        if "retry_of" in status:
            prior = self._run_dir(status["retry_of"]) / "receipt.json"
            if sha256_file(prior) != status["retry_of_receipt_sha256"]:
                raise ValueError("Changed retry predecessor")
        if receipt["status"] == "ok" or metrics.get("screen_verified"):
            frozen = FirstScreen.from_dict(status).verify(run_dir / "workspace")
            if (
                frozen["sha256"]["trace"] != metrics.get("trace_sha256")
                or frozen["receipt_sha256"] != metrics.get("freeze_receipt_sha256")
            ):
                raise ValueError("Changed scientific evidence")

    def run_one(self, task: SubagentTask) -> dict[str, Any]:
        """Execute a single isolated subagent task and return its bounded receipt."""
        if task.host not in VALID_HOSTS:
            raise ValueError(f"Unsupported host: {task.host!r}")
        if not task.role.strip():
            raise ValueError("role must be non-empty")

        run_id = task.run_id or f"{task.role}-{uuid.uuid4().hex[:10]}"
        run_dir = self._run_dir(run_id)
        workspace_dir = run_dir / "workspace"
        codex_home = run_dir / "codex_home"
        claude_home = run_dir / "claude_home"
        profile_copy = run_dir / "profile"
        trace_path = run_dir / "trace.json"
        receipt_path = run_dir / "receipt.json"
        screen = task.screen_contract()
        attempt = {}
        if screen is not None:
            attempt = {**screen.contract(), "process_trace_path": str(trace_path)}
            if task.retry_of is not None:
                attempt.update(self._retry_link(task.retry_of, screen))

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
            if screen is not None:
                execution["invocation"] = digest([execution["invocation"], screen.contract()])

        # Reserve the entire attempt atomically, including failed and concurrent runs.
        run_dir.mkdir(parents=True, exist_ok=False)
        workspace_dir.mkdir()
        codex_home.mkdir()
        claude_home.mkdir()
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
        self._write_json(
            run_dir / "status.json",
            {
                **attempt,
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

        try:
            if screen is not None:
                screen.stage(Path(task.pool).expanduser(), workspace_dir)
            if _stage_installed_role(task, workspace_dir) and task.prompt:
                task = replace(
                    task,
                    prompt="Read AGENTS.md and its linked specialist skills first.\n" + task.prompt,
                )
            cmd = _build_host_command(task, workspace_dir=workspace_dir)

            if task.gpu_count > 0:
                gpu_mgr = GpuLeaseManager(
                    state_dir=task.gpu_state_dir or (self.runs_dir / "_gpu_leases"),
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
            child_env["MOLDARWIN_WORKSPACE"] = str(workspace_dir)
            child_env["MOLDARWIN_TRACE_PATH"] = str(trace_path)
            child_env["MOLDARWIN_RECEIPT_PATH"] = str(receipt_path)
            if screen is not None:
                child_env["MOLDARWIN_SCREEN_DIR"] = screen.screen_dir
                child_env["MOLDARWIN_TOP_PERCENT"] = str(screen.top_percent)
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
                reply = _try_parse_json_stdout(stdout) or {}
                success = (status == "ok" and reply.get("ok", True) is True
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

        # Build full raw trace saved beside the bounded receipt.
        trace_record = {
            **attempt,
            "schema": "md-subagent-trace/1",
            "run_id": run_id,
            "role": task.role,
            "host": task.host,
            "command": cmd,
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
        handoff_trace = trace_path
        if screen is not None:
            # Keep the process result even when the scientific delivery fails. Never
            # promote a detached launch, or copy child claims into a verified handoff.
            trace_record["process_status"] = status
            child = parsed_json or {}
            if status == "ok":
                declared = child.get("status", "ok")
                if declared in ("running", "partial", "incomplete"):
                    status = "partial"
                elif declared == "timeout":
                    status = "timeout"
                elif declared != "ok" or child.get("ok", True) is not True:
                    status = "error"
            metrics.update(attempt, screen_verified=False)
            try:
                frozen = screen.verify(workspace_dir)
            except SCREEN_ERRORS as exc:
                trace_record["screen_error"] = str(exc)
                warnings.append("first_screen_incomplete")
                if status == "ok":
                    status = "partial"
                summary = f"First screen incomplete: {error_detail or exc}"[:240]
            else:
                handoff_trace = workspace_dir / frozen["trace_path"]
                trace_record.update(frozen_screen=frozen, scientific_trace_path=str(handoff_trace))
                metrics.update(
                    screen_verified=True, parent_count=frozen["parent_count"],
                    top_k=frozen["top_k"], counts=frozen["counts"], grading=frozen["grading"],
                    trace_sha256=frozen["sha256"]["trace"],
                    freeze_receipt_sha256=frozen["receipt_sha256"],
                )
                artifacts = [
                    {"kind": name, "path": str(path), "sha256": digest_value}
                    for name, path, digest_value in (
                        ("frozen_receipt", handoff_trace.parent / "receipt.json", frozen["receipt_sha256"]),
                        ("shortlist", workspace_dir / frozen["shortlist_path"], frozen["sha256"]["shortlist"]),
                        ("scientific_trace", handoff_trace, frozen["sha256"]["trace"]),
                    )
                ]
            trace_record["status"] = status
        elif parsed_json is not None:
            if (isinstance(parsed_json.get("status"), str)
                    and parsed_json["status"] in VALID_STATUSES and status != "timeout"):
                child_status = str(parsed_json["status"])
                if exit_code == 0 or child_status in {"error", "partial", "timeout"}:
                    status = child_status
            if isinstance(parsed_json.get("summary"), str) and parsed_json["summary"].strip():
                summary = parsed_json["summary"].strip()
            if isinstance(parsed_json.get("artifacts"), list):
                artifacts.extend(parsed_json["artifacts"])
            if isinstance(parsed_json.get("metrics"), Mapping):
                for k, v in parsed_json["metrics"].items():
                    metrics[str(k)] = v
            if isinstance(parsed_json.get("warnings"), list):
                warnings.extend(str(w) for w in parsed_json["warnings"])

        if execution is not None:
            from md_harness.verifier.execution import check_delivery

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
        self._write_json(trace_path, trace_record)
        if screen is not None:
            metrics["process_trace_sha256"] = sha256_file(trace_path)
            if not summary:
                summary = f"First screen {status}: freeze verified, independent grading pending"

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

        handoff = dict(
            role=task.role,
            run_id=run_id,
            status=status,
            summary=summary,
            artifacts=artifacts,
            metrics=metrics,
            trace_path=str(handoff_trace),
            warnings=warnings,
        )
        if screen is not None and _compact_size({"schema": RECEIPT_SCHEMA, **handoff}) > MAX_RECEIPT_BYTES:
            # Avoid generic compaction dropping hashes or truncating process paths.
            # The workspace is the same base used for workflow artifact paths.
            handoff["artifacts"] = [
                {**a, "path": str(Path(a["path"]).relative_to(workspace_dir))} for a in artifacts
            ]
            handoff["warnings"] = [*warnings[:2], "workspace_relative_artifacts"]
        receipt = build_bounded_receipt(**handoff)
        if screen is not None and (receipt["metrics"] != metrics or receipt["artifacts"] != handoff["artifacts"]):
            raise ValueError("First-screen evidence exceeds the receipt limit; use shorter paths")
        written_bytes = write_receipt(receipt_path, receipt)
        if screen is not None:
            attempt["receipt_sha256"] = hashlib.sha256(written_bytes).hexdigest()
            attempt["scientific_trace_path"] = trace_record.get("scientific_trace_path")
        self._write_json(
            run_dir / "status.json",
            {
                **attempt,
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
                "trace_path": str(handoff_trace),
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
            status_path = self._run_dir(run_id) / "status.json"
            if not status_path.is_file():
                return {"ok": False, "error": f"Run '{run_id}' not found", "run_id": run_id}
            return {"ok": True, "run": json.loads(status_path.read_text(encoding="utf-8"))}
        runs: list[dict[str, Any]] = []
        if self.runs_dir.is_dir():
            for entry in sorted(self.runs_dir.iterdir()):
                st_path = entry / "status.json"
                if not entry.is_symlink() and entry.is_dir() and st_path.is_file():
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
                if not entry.is_symlink() and entry.is_dir() and (entry / "receipt.json").is_file()
            ]
        else:
            targets = []

        receipts: list[dict[str, Any]] = []
        missing: list[str] = []
        invalid: list[dict[str, Any]] = []
        for rid in targets:
            rpath = self._run_dir(rid) / "receipt.json"
            if not rpath.is_file():
                missing.append(rid)
                continue
            raw_bytes = rpath.read_bytes()
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                invalid.append({"run_id": rid, "errors": [f"invalid json: {exc}"]})
                continue
            errs = validate_receipt(parsed) if isinstance(parsed, dict) else ["Invalid receipt"]
            if len(raw_bytes) > MAX_RECEIPT_BYTES:
                errs.append(f"file exceeds {MAX_RECEIPT_BYTES} bytes ({len(raw_bytes)} bytes)")
            if not errs:
                try:
                    self._check_attempt(rpath.parent, parsed, raw_bytes)
                except SCREEN_ERRORS as exc:
                    errs.append(str(exc))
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


def _load_batch_spec(spec_path: Path) -> list[SubagentTask]:
    data = json.loads(spec_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        raw_tasks = data
    elif isinstance(data, dict) and isinstance(data.get("tasks"), list):
        raw_tasks = data["tasks"]
    else:
        raise ValueError("Batch spec JSON must be a list or an object with a 'tasks' list.")
    return [SubagentTask.from_dict(item) for item in raw_tasks]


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
    run_p.add_argument("--task-type", choices=("generic", "first_screen"), default="generic")
    run_p.add_argument("--pool", type=Path, help="Registered blind pool to stage as pool.csv")
    run_p.add_argument("--pool-sha256", help="Predeclared SHA-256 of the blind pool")
    run_p.add_argument("--top-percent", type=int, help="Locked first-screen cutoff (default 20)")
    run_p.add_argument("--screen-dir", help="Freeze directory under workspace (default artifacts/molcat/round1)")
    run_p.add_argument("--retry-of", help="Prior first-screen run ID, with the same pool and cutoff")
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
        help="Optional JSON task list file to run with --parallel",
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
    run_p.add_argument("--timeout", type=float, default=600.0, help="Wall-time timeout seconds")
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
            screen_options = dict(
                pool=args.pool, pool_sha256=args.pool_sha256, top_percent=args.top_percent,
                screen_dir=args.screen_dir, retry_of=args.retry_of,
            )
            if args.spec is not None:
                if args.task_type != "generic" or any(v is not None for v in screen_options.values()):
                    raise ValueError("Declare first-screen options on each task inside --spec")
                tasks.extend(_load_batch_spec(args.spec))
            for cmd_str in args.commands:
                tasks.append(
                    SubagentTask(
                        role=args.role,
                        task_type=args.task_type,
                        **screen_options,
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
                        task_type=args.task_type,
                        **screen_options,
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
