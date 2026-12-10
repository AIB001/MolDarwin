"""Generic Unix-domain socket RPC deduplication and replay proxy (`md-oracle-proxy`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import socket
import socketserver
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from md_harness.ledger.models import derive_parent_id
from md_harness.ledger.store import WorkspaceLedger


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _resolve_request_identity(request: Mapping[str, Any], key: str) -> tuple[str, str | None]:
    """Extract optional SMILES and deterministic parent_id from an RPC request."""
    raw_smi: Any = request.get("smiles")
    if not (isinstance(raw_smi, str) and raw_smi.strip()):
        raw_smi = request.get("ligand_smiles")
    if not (isinstance(raw_smi, str) and raw_smi.strip()):
        nested = request.get("spec")
        if isinstance(nested, Mapping):
            raw_smi = nested.get("smiles") or nested.get("ligand_smiles")
    smiles = raw_smi.strip() if isinstance(raw_smi, str) and raw_smi.strip() else None

    raw_pid = request.get("parent_id")
    if raw_pid is not None and str(raw_pid).strip():
        parent_id = str(raw_pid).strip()
    elif smiles is not None:
        parent_id = derive_parent_id(smiles)
    else:
        parent_id = f"call_{key[:12]}"
    return parent_id, smiles


class RequestDedupProxy:
    """Thread-safe RPC deduplication and replay proxy for identical in-flight and completed calls.

    Completely tool-agnostic: callers configure which tools (or all tools if ``dedup_tools=None``),
    default parameter normalization, success validation fields, and budget tracking field.
    """

    def __init__(
        self,
        forward: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        audit_log: str | Path | None = None,
        ledger_dir: str | Path | None = None,
        premise_scope: Mapping[str, Any] | None = None,
        dedup_tools: Iterable[str] | None = None,
        tool_field: str = "tool",
        defaults_by_tool: Mapping[str, Mapping[str, Any]] | None = None,
        min_params_by_tool: Mapping[str, Mapping[str, int | float]] | None = None,
        required_success_fields_by_tool: Mapping[str, Iterable[str]] | None = None,
        error_fields: Sequence[str] = ("error",),
        budget_field: str = "budget_remaining",
        ignore_fields: Iterable[str] | None = None,
        is_cacheable: Callable[[dict[str, Any], dict[str, Any]], bool] | None = None,
    ) -> None:
        self.forward = forward
        self.audit_log = Path(audit_log) if audit_log is not None else None
        self.ledger_dir = Path(ledger_dir) if ledger_dir is not None else None
        self.premise_scope: dict[str, Any] = dict(premise_scope) if premise_scope is not None else {}
        self.dedup_tools: set[str] | None = (
            set(dedup_tools) if dedup_tools is not None else None
        )
        self.tool_field = tool_field
        self.defaults_by_tool: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in (defaults_by_tool or {}).items()
        }
        self.min_params_by_tool: dict[str, dict[str, int | float]] = {
            k: dict(v) for k, v in (min_params_by_tool or {}).items()
        }
        self.required_success_fields_by_tool: dict[str, set[str]] = {
            k: set(v) for k, v in (required_success_fields_by_tool or {}).items()
        }
        self.error_fields: tuple[str, ...] = tuple(error_fields)
        self.budget_field = budget_field
        self.ignore_fields: set[str] = set(ignore_fields or ())
        self.custom_is_cacheable = is_cacheable

        self._lock = threading.Lock()
        self._requests: dict[str, Future[dict[str, Any]]] = {}
        self._remaining_by_tool: dict[str, int] = {}
        self._stats: dict[str, int] = {
            "forwarded": 0,
            "passthrough": 0,
            "reused_in_flight": 0,
            "reused_completed": 0,
            "errors": 0,
            "ledger_commits": 0,
            "ledger_errors": 0,
        }

    def stats(self) -> dict[str, int]:
        """Return a snapshot of proxy deduplication counters."""
        with self._lock:
            return dict(self._stats)

    def _canonical_key(self, request: dict[str, Any], tool_name: str | None) -> str:
        spec = {k: v for k, v in request.items() if k not in self.ignore_fields}
        if tool_name is not None and tool_name in self.defaults_by_tool:
            for k, v in self.defaults_by_tool[tool_name].items():
                spec.setdefault(k, v)
        encoded = json.dumps(spec, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _result_is_cacheable(
        self, request: dict[str, Any], result: Any, tool_name: str | None
    ) -> bool:
        if not isinstance(result, dict):
            return False
        if result.get("ok") is False:
            return False
        for err_field in self.error_fields:
            if result.get(err_field):
                return False
        if tool_name is not None and tool_name in self.required_success_fields_by_tool:
            required = self.required_success_fields_by_tool[tool_name]
            if not required.issubset(result.keys()):
                return False
        if self.custom_is_cacheable is not None:
            return bool(self.custom_is_cacheable(request, result))
        return True

    def _append_audit_unlocked(
        self,
        *,
        key: str,
        reuse: str,
        tool_name: str | None,
        result: dict[str, Any],
        parent_id: str | None = None,
        smiles: str | None = None,
    ) -> None:
        if self.audit_log is None:
            return
        self.audit_log.parent.mkdir(parents=True, exist_ok=True)
        entry: dict[str, Any] = {
            "recorded_utc": _utc_now_iso(),
            "unix": time.time(),
            "tool": tool_name,
            "request_sha256": key,
            "reuse": reuse,
            "call": result.get("call_number"),
        }
        if parent_id is not None:
            entry["parent_id"] = parent_id
        if smiles is not None:
            entry["smiles"] = smiles
        with self.audit_log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _commit_to_ledger(
        self,
        *,
        key: str,
        tool_name: str | None,
        parent_id: str,
        smiles: str | None,
        result: dict[str, Any],
    ) -> None:
        if self.ledger_dir is None:
            return
        skip_keys = {"ok", "reused", "call_number", self.budget_field, *self.error_fields}
        measurements: list[tuple[str, Any]] = []
        for k, v in result.items():
            endpoint = str(k)
            if not endpoint.strip() or endpoint in skip_keys:
                continue
            if isinstance(v, bool) or (
                isinstance(v, (int, float)) and math.isfinite(float(v))
            ):
                measurements.append((endpoint, v))
        try:
            ledger = WorkspaceLedger(self.ledger_dir)
            tool_label = tool_name or "rpc"
            if smiles is not None and ledger.get_candidate(parent_id) is None:
                ledger.add_candidate(
                    smiles,
                    source=f"oracle_proxy:{tool_label}",
                    parent_id=parent_id,
                )
            scope = {"tool": tool_label, **dict(self.premise_scope)}
            meta = {
                "request_sha256": key,
                "call_number": result.get("call_number"),
            }
            for endpoint, val in measurements:
                ledger.record_measurement(
                    parent_id=parent_id,
                    endpoint=endpoint,
                    value=val,
                    evidence_class="measured_here",
                    source=f"oracle:{tool_label}",
                    metadata=meta,
                    premise_scope=scope,
                )
            with self._lock:
                self._stats["ledger_commits"] += 1
        except Exception:
            with self._lock:
                self._stats["ledger_errors"] += 1

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(request, dict):
            return self.forward(request)

        raw_tool = request.get(self.tool_field)
        tool_name = str(raw_tool) if isinstance(raw_tool, str) else None

        if self.dedup_tools is not None and tool_name not in self.dedup_tools:
            with self._lock:
                self._stats["passthrough"] += 1
            return self.forward(request)

        # Enforce optional per-tool numeric floors (e.g. preventing sampling-count degradation)
        if tool_name is not None and tool_name in self.min_params_by_tool:
            floors = self.min_params_by_tool[tool_name]
            adjusted: dict[str, Any] | None = None
            for pkey, pfloor in floors.items():
                cur = request.get(pkey)
                if cur is None or (isinstance(cur, (int, float)) and not isinstance(cur, bool) and cur < pfloor):
                    if adjusted is None:
                        adjusted = dict(request)
                    adjusted[pkey] = pfloor
            if adjusted is not None:
                request = adjusted

        key = self._canonical_key(request, tool_name)
        parent_id, smiles = _resolve_request_identity(request, key)
        has_explicit_pid = request.get("parent_id") is not None and bool(
            str(request.get("parent_id")).strip()
        )
        audit_parent_id = parent_id if (smiles is not None or has_explicit_pid) else None

        with self._lock:
            pending = self._requests.get(key)
            if pending is None:
                pending = Future()
                self._requests[key] = pending
                reuse: str | None = None
                self._stats["forwarded"] += 1
            else:
                reuse = "completed" if pending.done() else "in_flight"

        if reuse is None:
            try:
                result = self.forward(request)
            except Exception as exc:
                with self._lock:
                    if self._requests.get(key) is pending:
                        del self._requests[key]
                    self._stats["errors"] += 1
                    pending.set_exception(exc)
                raise

            cacheable = self._result_is_cacheable(request, result, tool_name)
            if cacheable and isinstance(result, dict):
                self._commit_to_ledger(
                    key=key,
                    tool_name=tool_name,
                    parent_id=parent_id,
                    smiles=smiles,
                    result=result,
                )
            budget_key = tool_name or "__default__"
            with self._lock:
                if isinstance(result, dict):
                    left = result.get(self.budget_field)
                    if type(left) is int:
                        prev_left = self._remaining_by_tool.get(budget_key)
                        self._remaining_by_tool[budget_key] = (
                            left if prev_left is None else min(prev_left, left)
                        )
                if cacheable and isinstance(result, dict):
                    self._append_audit_unlocked(
                        key=key,
                        reuse="fresh",
                        tool_name=tool_name,
                        result=result,
                        parent_id=audit_parent_id,
                        smiles=smiles,
                    )
                else:
                    if self._requests.get(key) is pending:
                        del self._requests[key]
                    self._stats["errors"] += 1
                pending.set_result(result)
            return result

        # Join in-flight Future or replay completed result.
        result = pending.result()
        if not self._result_is_cacheable(request, result, tool_name):
            return result

        budget_key = tool_name or "__default__"
        with self._lock:
            reply = dict(result)
            reply["reused"] = reuse
            tool_left = self._remaining_by_tool.get(budget_key)
            if tool_left is not None:
                reply[self.budget_field] = tool_left
            if reuse == "in_flight":
                self._stats["reused_in_flight"] += 1
            else:
                self._stats["reused_completed"] += 1
            self._append_audit_unlocked(
                key=key,
                reuse=reuse,
                tool_name=tool_name,
                result=result,
                parent_id=audit_parent_id,
                smiles=smiles,
            )
        return reply


def forward_unix_rpc(
    upstream: str | Path,
    request: dict[str, Any],
    *,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Send a JSON request to a Unix-domain stream socket and parse the JSON response."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        if timeout is not None:
            conn.settimeout(timeout)
        conn.connect(str(upstream))
        conn.sendall((json.dumps(request, separators=(",", ":")) + "\n").encode("utf-8"))
        conn.shutdown(socket.SHUT_WR)
        with conn.makefile("rb") as stream:
            data = stream.read()
    if not data:
        raise RuntimeError(f"Empty response from upstream socket {upstream}")
    parsed = json.loads(data.decode("utf-8"))
    if not isinstance(parsed, dict):
        return {"result": parsed}
    return parsed


@contextmanager
def serve_unix_proxy(
    listen_path: str | Path,
    upstream_path: str | Path,
    *,
    audit_log: str | Path | None = None,
    ledger_dir: str | Path | None = None,
    premise_scope: Mapping[str, Any] | None = None,
    dedup_tools: Iterable[str] | None = None,
    tool_field: str = "tool",
    defaults_by_tool: Mapping[str, Mapping[str, Any]] | None = None,
    min_params_by_tool: Mapping[str, Mapping[str, int | float]] | None = None,
    required_success_fields_by_tool: Mapping[str, Iterable[str]] | None = None,
    error_fields: Sequence[str] = ("error",),
    budget_field: str = "budget_remaining",
    ignore_fields: Iterable[str] | None = None,
    timeout: float | None = None,
) -> Iterator[RequestDedupProxy]:
    """Run a threaded Unix-domain socket proxy deduplicating identical RPC calls."""
    listen = Path(listen_path)
    upstream = Path(upstream_path)
    listen.parent.mkdir(parents=True, exist_ok=True)
    if listen.exists():
        listen.unlink()

    def _forward(req: dict[str, Any]) -> dict[str, Any]:
        return forward_unix_rpc(upstream, req, timeout=timeout)

    proxy = RequestDedupProxy(
        _forward,
        audit_log=audit_log,
        ledger_dir=ledger_dir,
        premise_scope=premise_scope,
        dedup_tools=dedup_tools,
        tool_field=tool_field,
        defaults_by_tool=defaults_by_tool,
        min_params_by_tool=min_params_by_tool,
        required_success_fields_by_tool=required_success_fields_by_tool,
        error_fields=error_fields,
        budget_field=budget_field,
        ignore_fields=ignore_fields,
    )

    class _Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            try:
                raw = self.rfile.read()
                if not raw.strip():
                    result: dict[str, Any] = {"error": "empty_request"}
                else:
                    req = json.loads(raw.decode("utf-8"))
                    result = proxy(req)
            except Exception as exc:
                result = {"error": str(exc)}
            try:
                self.wfile.write((json.dumps(result, separators=(",", ":")) + "\n").encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    class _Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True
        allow_reuse_address = True

    with _Server(str(listen), _Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield proxy
        finally:
            server.shutdown()
            thread.join(timeout=5.0)
            try:
                if listen.exists():
                    listen.unlink()
            except OSError:
                pass


def _parse_json_mapping(raw: str | None, name: str) -> dict[str, Any] | None:
    if raw is None:
        return None
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError(f"{name} must be a JSON object")
    return obj


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-oracle-proxy",
        description="Generic Unix-domain socket RPC deduplication and replay proxy.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the deduplicating Unix-domain socket proxy.")
    p_serve.add_argument("--listen", required=True, help="Local Unix socket path to listen on.")
    p_serve.add_argument("--upstream", required=True, help="Upstream Unix socket path to forward to.")
    p_serve.add_argument("--audit-log", default=None, help="Append-only JSONL reuse audit log path.")
    p_serve.add_argument(
        "--ledger-dir",
        default=None,
        help="Optional WorkspaceLedger directory for zero-tax measurement commits (falls back to MD_ORACLE_PROXY_LEDGER_DIR).",
    )
    p_serve.add_argument(
        "--premise-scope-json",
        default=None,
        help="Optional JSON object merged into measurement premise_scope on ledger commits.",
    )
    p_serve.add_argument(
        "--dedup-tools",
        default=None,
        help="Comma-separated tool names to deduplicate (omit to deduplicate all requests).",
    )
    p_serve.add_argument(
        "--tool-field", default="tool", help="Request JSON field holding the tool name."
    )
    p_serve.add_argument(
        "--defaults-json",
        default=None,
        help="Optional JSON mapping of {tool_name: {param: default}} for canonical fingerprinting.",
    )
    p_serve.add_argument(
        "--min-params-json",
        default=None,
        help="Optional JSON mapping of {tool_name: {param: min_value}} enforcing numeric parameter floors.",
    )
    p_serve.add_argument(
        "--required-fields-json",
        default=None,
        help="Optional JSON mapping of {tool_name: [required_response_keys]} for cacheability.",
    )
    p_serve.add_argument(
        "--budget-field",
        default="budget_remaining",
        help="Response JSON field tracking remaining integer budget.",
    )
    p_serve.add_argument("--timeout", type=float, default=None, help="Upstream socket timeout (s).")
    p_serve.add_argument("--pid-file", default=None, help="Optional PID file path.")
    p_serve.add_argument(
        "--ready-file", default=None, help="Optional file written once socket is listening."
    )
    p_serve.add_argument("--json", action="store_true", help="Emit JSON status lines.")

    p_send = sub.add_parser("send", help="Send a single JSON RPC payload to a Unix socket.")
    p_send.add_argument("--socket", required=True, help="Unix socket path.")
    p_send.add_argument("--payload", required=True, help="JSON object payload string.")
    p_send.add_argument("--timeout", type=float, default=None, help="Socket timeout (s).")

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Allow invoking `md-oracle-proxy --listen ... --upstream ...` without the `serve` verb.
    if raw_argv and raw_argv[0].startswith("-") and raw_argv[0] not in {"-h", "--help"}:
        if "--listen" in raw_argv or any(a.startswith("--listen=") for a in raw_argv):
            raw_argv = ["serve", *raw_argv]

    parser = build_parser()
    args = parser.parse_args(raw_argv)

    if args.command == "send":
        try:
            payload = json.loads(args.payload)
            if not isinstance(payload, dict):
                raise ValueError("--payload must be a JSON object")
            resp = forward_unix_rpc(args.socket, payload, timeout=args.timeout)
        except Exception as exc:
            print(json.dumps({"error": str(exc)}))
            return 1
        print(json.dumps(resp, sort_keys=True))
        return 0

    dedup_tools: list[str] | None = None
    if args.dedup_tools is not None:
        dedup_tools = [t.strip() for t in args.dedup_tools.split(",") if t.strip()]

    try:
        defaults = _parse_json_mapping(args.defaults_json, "--defaults-json")
        min_params = _parse_json_mapping(args.min_params_json, "--min-params-json")
        required_fields = _parse_json_mapping(args.required_fields_json, "--required-fields-json")
        premise_scope = _parse_json_mapping(args.premise_scope_json, "--premise-scope-json")
    except (ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}) if args.json else f"error: {exc}", file=sys.stderr)
        return 1

    resolved_ledger_dir = (
        args.ledger_dir or os.environ.get("MD_ORACLE_PROXY_LEDGER_DIR") or None
    )

    stop_event = threading.Event()

    def _handle_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    prev_int = signal.signal(signal.SIGINT, _handle_signal)
    prev_term = signal.signal(signal.SIGTERM, _handle_signal)

    pid_path = Path(args.pid_file) if args.pid_file else None
    ready_path = Path(args.ready_file) if args.ready_file else None
    try:
        with serve_unix_proxy(
            args.listen,
            args.upstream,
            audit_log=args.audit_log,
            ledger_dir=resolved_ledger_dir,
            premise_scope=premise_scope,
            dedup_tools=dedup_tools,
            tool_field=args.tool_field,
            defaults_by_tool=defaults,
            min_params_by_tool=min_params,
            required_success_fields_by_tool=required_fields,
            budget_field=args.budget_field,
            timeout=args.timeout,
        ) as proxy:
            if pid_path is not None:
                pid_path.parent.mkdir(parents=True, exist_ok=True)
                pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
            if ready_path is not None:
                ready_path.parent.mkdir(parents=True, exist_ok=True)
                ready_path.write_text(
                    json.dumps(
                        {
                            "listen": str(args.listen),
                            "upstream": str(args.upstream),
                            "pid": os.getpid(),
                            "ready_utc": _utc_now_iso(),
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
            if args.json:
                print(
                    json.dumps(
                        {
                            "status": "listening",
                            "listen": str(args.listen),
                            "upstream": str(args.upstream),
                            "pid": os.getpid(),
                        }
                    ),
                    flush=True,
                )
            while not stop_event.wait(timeout=0.5):
                pass
            if args.json:
                print(json.dumps({"status": "stopped", "stats": proxy.stats()}), flush=True)
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        for cleanup in (pid_path, ready_path):
            if cleanup is not None:
                try:
                    cleanup.unlink()
                except OSError:
                    pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
