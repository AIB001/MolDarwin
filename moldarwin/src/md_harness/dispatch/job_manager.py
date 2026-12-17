"""Detached async process manager surviving single LLM turns for long-running jobs."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .gpu_lease import pid_is_alive, utc_iso

ENV_JOBS_DIR = "MOLDARWIN_JOBS_DIR"
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "killed", "terminated_unknown"})

# Self-contained stdlib-only detached supervisor script.
# Runs in its own POSIX session so jobs survive caller exit and always record
# exact exit codes, timestamps, and optional GPU lease handoff/release.
_SUPERVISOR_SCRIPT = r"""
import datetime
import fcntl
import json
import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path


def utc_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def atomic_update_json(lock_path: Path, data_path: Path, mutate_fn):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            current = {}
            if data_path.is_file():
                try:
                    current = json.loads(data_path.read_text(encoding="utf-8"))
                except Exception:
                    current = {}
            if not isinstance(current, dict):
                current = {}
            mutate_fn(current)
            tmp = data_path.parent / f".{data_path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
            tmp.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, data_path)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def update_gpu_lease(gpu_state_dir: str, lease_id: str, action: str, new_pid: int):
    if not gpu_state_dir or not lease_id:
        return
    root = Path(gpu_state_dir)
    lock_path = root / "leases.lock"
    state_path = root / "leases.json"
    if not state_path.is_file():
        return

    def _mutate(state):
        leases = state.get("leases")
        if not isinstance(leases, list):
            return
        if action == "adopt":
            for entry in leases:
                if isinstance(entry, dict) and entry.get("lease_id") == lease_id:
                    entry["pid"] = new_pid
        elif action == "release":
            state["leases"] = [
                entry for entry in leases
                if not (isinstance(entry, dict) and entry.get("lease_id") == lease_id)
            ]
        state["updated_utc"] = utc_iso()

    try:
        atomic_update_json(lock_path, state_path, _mutate)
    except Exception:
        pass


def main():
    spec_path = Path(sys.argv[1])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    job_dir = spec_path.parent
    lock_path = job_dir / "job.lock"
    job_path = job_dir / "job.json"
    stdout_path = Path(spec["stdout_path"])
    stderr_path = Path(spec["stderr_path"])
    cmd = list(spec["command"])
    cwd = spec["cwd"]
    env = os.environ.copy()
    for k, v in (spec.get("env") or {}).items():
        if v is None:
            env.pop(k, None)
        else:
            env[str(k)] = str(v)

    gpu_lease_id = spec.get("gpu_lease_id")
    gpu_state_dir = spec.get("gpu_state_dir")
    supervisor_pid = os.getpid()
    update_gpu_lease(gpu_state_dir, gpu_lease_id, "adopt", supervisor_pid)

    signaled = {"flag": False}
    child_ref = {"proc": None}

    def _handle_term(signum, _frame):
        signaled["flag"] = True
        proc = child_ref["proc"]
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    signal.signal(signal.SIGTERM, _handle_term)

    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with stdout_path.open("ab") as out_f, stderr_path.open("ab") as err_f:
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=cwd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=out_f,
                    stderr=err_f,
                )
            except OSError as exc:
                err_f.write(f"md-job launch error: {exc}\n".encode("utf-8", errors="replace"))
                err_f.flush()

                def _mark_spawn_err(rec):
                    rec["supervisor_pid"] = supervisor_pid
                    rec["pgid"] = supervisor_pid
                    rec["status"] = "failed"
                    rec["exit_code"] = 127
                    rec["error"] = str(exc)
                    rec["end_utc"] = utc_iso()

                atomic_update_json(lock_path, job_path, _mark_spawn_err)
                return

            child_ref["proc"] = proc

            def _mark_running(rec):
                rec["pid"] = proc.pid
                rec["supervisor_pid"] = supervisor_pid
                rec["pgid"] = supervisor_pid
                rec["status"] = "running"
                rec.setdefault("start_utc", utc_iso())

            atomic_update_json(lock_path, job_path, _mark_running)
            rc = proc.wait()

        final_status = (
            "killed" if (signaled["flag"] or rc < 0) else ("succeeded" if rc == 0 else "failed")
        )

        def _mark_done(rec):
            rec["exit_code"] = rc
            rec["end_utc"] = utc_iso()
            if rec.get("status") != "killed":
                rec["status"] = final_status

        atomic_update_json(lock_path, job_path, _mark_done)
    finally:
        update_gpu_lease(gpu_state_dir, gpu_lease_id, "release", supervisor_pid)


if __name__ == "__main__":
    main()
"""


class JobManagerError(RuntimeError):
    """Structured fail-closed error for detached job operations."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "code": self.code,
            "error": self.message,
            "details": self.details,
        }


def default_jobs_dir(jobs_dir: str | Path | None = None) -> Path:
    if jobs_dir is not None:
        return Path(jobs_dir).expanduser().resolve()
    env_dir = os.environ.get(ENV_JOBS_DIR)
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.cwd() / ".md_harness" / "jobs").resolve()


def _tail_text(path: Path, max_lines: int) -> str:
    if max_lines <= 0 or not path.is_file():
        return ""
    try:
        chunk_size = 65536
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            pos = handle.tell()
            buf = bytearray()
            newlines = 0
            while pos > 0 and newlines <= max_lines:
                step = min(chunk_size, pos)
                pos -= step
                handle.seek(pos)
                data = handle.read(step)
                buf[:0] = data
                newlines += data.count(b"\n")
        text = buf.decode("utf-8", errors="replace")
    except OSError:
        return ""
    lines = text.splitlines()
    return "\n".join(lines[-max_lines:])


@dataclass
class JobManager:
    """Manage detached async jobs under a persistent directory."""

    jobs_dir: Path

    def __init__(self, jobs_dir: str | Path | None = None) -> None:
        self.jobs_dir = default_jobs_dir(jobs_dir)

    def _job_dir(self, job_id: str) -> Path:
        if not job_id or "/" in job_id or "\\" in job_id or job_id in {".", ".."}:
            raise JobManagerError("INVALID_JOB_ID", f"Invalid job_id: {job_id!r}")
        return self.jobs_dir / job_id

    def _read_job(self, job_id: str) -> dict[str, Any]:
        jdir = self._job_dir(job_id)
        job_path = jdir / "job.json"
        lock_path = jdir / "job.lock"
        if not job_path.is_file():
            raise JobManagerError(
                "JOB_NOT_FOUND",
                f"Job '{job_id}' not found under {self.jobs_dir}",
                details={"job_id": job_id, "jobs_dir": str(self.jobs_dir)},
            )
        with lock_path.open("a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_SH)
            try:
                data = json.loads(job_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise JobManagerError(
                    "CORRUPT_JOB_RECORD",
                    f"Cannot read job record for '{job_id}': {exc}",
                ) from exc
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        if not isinstance(data, dict):
            raise JobManagerError("CORRUPT_JOB_RECORD", f"Invalid job record for '{job_id}'")
        return data

    def _mutate_job(self, job_id: str, mutate_fn: Any) -> dict[str, Any]:
        jdir = self._job_dir(job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        lock_path = jdir / "job.lock"
        job_path = jdir / "job.json"
        with lock_path.open("a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                current: dict[str, Any] = {}
                if job_path.is_file():
                    try:
                        loaded = json.loads(job_path.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            current = loaded
                    except (OSError, json.JSONDecodeError):
                        current = {}
                mutate_fn(current)
                tmp = jdir / f".job.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
                tmp.write_text(
                    json.dumps(current, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                os.replace(tmp, job_path)
                return dict(current)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def launch(
        self,
        command: Sequence[str],
        *,
        cwd: str | Path | None = None,
        env: dict[str, str | None] | None = None,
        job_id: str | None = None,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
        gpu_lease_id: str | None = None,
        gpu_state_dir: str | Path | None = None,
        startup_wait_s: float = 2.0,
    ) -> dict[str, Any]:
        """Launch a detached process surviving the caller's lifetime."""
        cmd = [str(part) for part in command]
        if not cmd:
            raise JobManagerError("EMPTY_COMMAND", "Cannot launch an empty command.")
        work_dir = Path(cwd).expanduser().resolve() if cwd is not None else Path.cwd().resolve()
        if not work_dir.is_dir():
            raise JobManagerError(
                "INVALID_CWD",
                f"Working directory does not exist: {work_dir}",
                details={"cwd": str(work_dir)},
            )

        jid = job_id or f"job-{uuid.uuid4().hex[:12]}"
        jdir = self._job_dir(jid)
        if (jdir / "job.json").exists():
            raise JobManagerError(
                "JOB_ALREADY_EXISTS",
                f"Job '{jid}' already exists in {self.jobs_dir}",
                details={"job_id": jid},
            )
        jdir.mkdir(parents=True, exist_ok=True)
        stdout_path = (jdir / "stdout.log").resolve()
        stderr_path = (jdir / "stderr.log").resolve()
        stdout_path.touch(exist_ok=True)
        stderr_path.touch(exist_ok=True)

        start_utc = utc_iso()
        spec = {
            "job_id": jid,
            "command": cmd,
            "cwd": str(work_dir),
            "env": dict(env or {}),
            "stdout_path": str(stdout_path),
            "stderr_path": str(stderr_path),
            "gpu_lease_id": gpu_lease_id,
            "gpu_state_dir": str(Path(gpu_state_dir).expanduser().resolve())
            if gpu_state_dir is not None
            else None,
        }
        spec_path = jdir / "spec.json"
        spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        initial = {
            "schema": "md-job/1",
            "job_id": jid,
            "name": name or cmd[0],
            "command": cmd,
            "cwd": str(work_dir),
            "pid": None,
            "supervisor_pid": None,
            "pgid": None,
            "status": "starting",
            "start_utc": start_utc,
            "end_utc": None,
            "exit_code": None,
            "stdout_path": str(stdout_path),
            "stderr_path": str(stderr_path),
            "gpu_lease_id": gpu_lease_id,
            "gpu_state_dir": spec["gpu_state_dir"],
            "metadata": dict(metadata or {}),
        }
        self._mutate_job(jid, lambda rec: rec.update(initial))

        # Launch supervisor via a short-lived trampoline so the supervisor is
        # immediately reparented to PID 1 (init/launchd) and never leaves a zombie
        # when launched from a long-lived Python process (e.g., server or pytest).
        supervisor_script_path = jdir / "_supervisor.py"
        supervisor_script_path.write_text(_SUPERVISOR_SCRIPT, encoding="utf-8")
        trampoline = (
            "import subprocess, sys; "
            "p = subprocess.Popen("
            "[sys.executable, sys.argv[1], sys.argv[2]], "
            "cwd=sys.argv[3], "
            "stdin=subprocess.DEVNULL, "
            "stdout=subprocess.DEVNULL, "
            "stderr=subprocess.DEVNULL, "
            "start_new_session=True, "
            "close_fds=True); "
            "print(p.pid)"
        )
        tramp_res = subprocess.run(
            [sys.executable, "-c", trampoline, str(supervisor_script_path), str(spec_path), str(work_dir)],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        if tramp_res.returncode != 0 or not tramp_res.stdout.strip().isdigit():
            raise JobManagerError(
                "LAUNCH_FAILED",
                f"Failed to start detached supervisor: {tramp_res.stderr.strip()}",
            )
        sup_pid = int(tramp_res.stdout.strip())

        # Wait briefly for supervisor to populate child PID (or complete fast commands).
        deadline = time.monotonic() + max(0.1, float(startup_wait_s))
        record = initial
        while time.monotonic() < deadline:
            record = self._read_job(jid)
            if record.get("pid") is not None or record.get("status") in TERMINAL_STATUSES:
                break
            if not pid_is_alive(sup_pid):
                break
            time.sleep(0.01)

        if record.get("supervisor_pid") is None:
            record = self._mutate_job(
                jid,
                lambda rec: rec.update(
                    supervisor_pid=rec.get("supervisor_pid") or sup_pid,
                    pgid=rec.get("pgid") or sup_pid,
                    pid=rec.get("pid") or sup_pid,
                ),
            )
        return {"ok": True, "job": record}

    def status(self, job_id: str, *, tail_lines: int = 0) -> dict[str, Any]:
        """Inspect current status of a detached job, reconciling liveness."""
        record = self._read_job(job_id)
        current_status = str(record.get("status", "unknown"))
        pid = record.get("pid")
        sup_pid = record.get("supervisor_pid")
        alive = bool(
            (isinstance(pid, int) and pid_is_alive(pid))
            or (isinstance(sup_pid, int) and pid_is_alive(sup_pid))
        )
        if current_status not in TERMINAL_STATUSES and not alive:
            # Re-read once in case supervisor just wrote terminal state before exiting.
            record = self._read_job(job_id)
            current_status = str(record.get("status", "unknown"))
            if current_status not in TERMINAL_STATUSES:
                record = self._mutate_job(
                    job_id,
                    lambda rec: rec.update(
                        status="terminated_unknown",
                        end_utc=rec.get("end_utc") or utc_iso(),
                    ),
                )
        result: dict[str, Any] = {"ok": True, "job": record, "alive": alive}
        if tail_lines > 0:
            result["stdout_tail"] = _tail_text(Path(record["stdout_path"]), tail_lines)
            result["stderr_tail"] = _tail_text(Path(record["stderr_path"]), tail_lines)
        return result

    def list_jobs(self) -> dict[str, Any]:
        """List all jobs recorded under ``self.jobs_dir``."""
        jobs: list[dict[str, Any]] = []
        if self.jobs_dir.is_dir():
            for entry in sorted(self.jobs_dir.iterdir()):
                if entry.is_dir() and (entry / "job.json").is_file():
                    try:
                        jobs.append(self.status(entry.name)["job"])
                    except JobManagerError:
                        continue
        return {"ok": True, "jobs_dir": str(self.jobs_dir), "jobs": jobs, "count": len(jobs)}

    def wait(
        self,
        job_id: str,
        *,
        timeout_s: float | None = None,
        poll_interval_s: float = 0.05,
        tail_lines: int = 0,
    ) -> dict[str, Any]:
        """Wait until a detached job reaches a terminal state or timeout expires."""
        deadline = None if timeout_s is None else (time.monotonic() + max(0.0, float(timeout_s)))
        while True:
            info = self.status(job_id, tail_lines=tail_lines)
            job = info["job"]
            if job.get("status") in TERMINAL_STATUSES:
                return {
                    "ok": True,
                    "timed_out": False,
                    "job": job,
                    **({"stdout_tail": info["stdout_tail"], "stderr_tail": info["stderr_tail"]}
                       if tail_lines > 0
                       else {}),
                }
            if deadline is not None and time.monotonic() >= deadline:
                return {
                    "ok": False,
                    "timed_out": True,
                    "job": job,
                    **({"stdout_tail": info["stdout_tail"], "stderr_tail": info["stderr_tail"]}
                       if tail_lines > 0
                       else {}),
                }
            sleep_s = max(0.01, float(poll_interval_s))
            if deadline is not None:
                sleep_s = min(sleep_s, max(0.0, deadline - time.monotonic()))
            time.sleep(sleep_s)

    def kill(self, job_id: str, *, grace_seconds: float = 2.0) -> dict[str, Any]:
        """Terminate a running detached job (SIGTERM process group, then SIGKILL)."""
        record = self._read_job(job_id)
        if record.get("status") in TERMINAL_STATUSES:
            return {"ok": True, "already_terminal": True, "job": record}

        pgid = record.get("pgid")
        pid = record.get("pid")
        sup_pid = record.get("supervisor_pid")

        def _send(sig: int) -> None:
            if isinstance(pgid, int) and pgid > 0:
                try:
                    os.killpg(pgid, sig)
                    return
                except ProcessLookupError:
                    pass
                except PermissionError:
                    pass
            for target in (pid, sup_pid):
                if isinstance(target, int) and target > 0:
                    try:
                        os.kill(target, sig)
                    except (ProcessLookupError, PermissionError, OSError):
                        pass

        _send(signal.SIGTERM)
        deadline = time.monotonic() + max(0.05, float(grace_seconds))
        while time.monotonic() < deadline:
            child_alive = isinstance(pid, int) and pid_is_alive(pid)
            sup_alive = isinstance(sup_pid, int) and pid_is_alive(sup_pid)
            if not child_alive and not sup_alive:
                break
            time.sleep(0.02)

        if (isinstance(pid, int) and pid_is_alive(pid)) or (
            isinstance(sup_pid, int) and pid_is_alive(sup_pid)
        ):
            _send(signal.SIGKILL)
            reap_deadline = time.monotonic() + 1.0
            while time.monotonic() < reap_deadline:
                if not (isinstance(pid, int) and pid_is_alive(pid)) and not (
                    isinstance(sup_pid, int) and pid_is_alive(sup_pid)
                ):
                    break
                time.sleep(0.02)

        def _mark_killed(rec: dict[str, Any]) -> None:
            rec["status"] = "killed"
            rec["end_utc"] = rec.get("end_utc") or utc_iso()
            if rec.get("exit_code") is None:
                rec["exit_code"] = -int(signal.SIGTERM)

        updated = self._mutate_job(job_id, _mark_killed)

        # Ensure any attached GPU lease is released even if SIGKILL bypassed supervisor finally.
        gpu_lease_id = updated.get("gpu_lease_id")
        gpu_state_dir = updated.get("gpu_state_dir")
        if gpu_lease_id and gpu_state_dir:
            from .gpu_lease import GpuLeaseManager

            try:
                GpuLeaseManager(state_dir=gpu_state_dir).release(lease_id=str(gpu_lease_id))
            except Exception:
                pass

        return {"ok": True, "already_terminal": False, "job": updated}


def _parse_env_pairs(pairs: Sequence[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise JobManagerError("INVALID_ENV", f"Expected KEY=VALUE, got {item!r}")
        key, val = item.split("=", 1)
        if not key:
            raise JobManagerError("INVALID_ENV", f"Empty env var name in {item!r}")
        parsed[key] = val
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-job",
        description="Detached async process manager surviving single LLM turns.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--jobs-dir", type=Path, help="Directory for persistent job records & logs")
        p.add_argument("--json", action="store_true", dest="json_output", help="Emit JSON output")

    launch_p = sub.add_parser("launch", help="Launch a detached command")
    _add_common(launch_p)
    launch_p.add_argument("--job-id", help="Explicit job identifier")
    launch_p.add_argument("--name", help="Human-readable job label")
    launch_p.add_argument("--cwd", type=Path, help="Working directory for the command")
    launch_p.add_argument(
        "--env", action="append", default=[], metavar="KEY=VAL", help="Environment override"
    )
    launch_p.add_argument("--gpu-lease-id", help="Optional GPU lease ID to adopt and auto-release")
    launch_p.add_argument("--gpu-state-dir", type=Path, help="GPU lease state directory")
    launch_p.add_argument(
        "cmd", nargs=argparse.REMAINDER, help="Command to run (prefix with '--')"
    )

    status_p = sub.add_parser("status", help="Inspect one job or list all jobs")
    _add_common(status_p)
    status_p.add_argument("job_id", nargs="?", help="Job ID (omit to list all jobs)")
    status_p.add_argument("--tail-lines", type=int, default=0, help="Include tail of logs")

    wait_p = sub.add_parser("wait", help="Wait for a detached job to finish")
    _add_common(wait_p)
    wait_p.add_argument("job_id", help="Job ID to wait on")
    wait_p.add_argument("--timeout", type=float, help="Maximum seconds to wait")
    wait_p.add_argument("--poll-interval", type=float, default=0.05, help="Poll interval seconds")
    wait_p.add_argument("--tail-lines", type=int, default=0, help="Include tail of logs")

    kill_p = sub.add_parser("kill", help="Terminate a detached job")
    _add_common(kill_p)
    kill_p.add_argument("job_id", help="Job ID to kill")
    kill_p.add_argument(
        "--grace-seconds", type=float, default=2.0, help="Seconds between SIGTERM and SIGKILL"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    mgr = JobManager(jobs_dir=args.jobs_dir)
    try:
        if args.command == "launch":
            raw_cmd = list(args.cmd)
            if raw_cmd and raw_cmd[0] == "--":
                raw_cmd = raw_cmd[1:]
            env_map = _parse_env_pairs(args.env)
            result = mgr.launch(
                raw_cmd,
                cwd=args.cwd,
                env=env_map,
                job_id=args.job_id,
                name=args.name,
                gpu_lease_id=args.gpu_lease_id,
                gpu_state_dir=args.gpu_state_dir,
            )
            exit_code = 0
        elif args.command == "status":
            if args.job_id:
                result = mgr.status(args.job_id, tail_lines=args.tail_lines)
            else:
                result = mgr.list_jobs()
            exit_code = 0
        elif args.command == "wait":
            result = mgr.wait(
                args.job_id,
                timeout_s=args.timeout,
                poll_interval_s=args.poll_interval,
                tail_lines=args.tail_lines,
            )
            if result.get("timed_out"):
                exit_code = 124
            elif result["job"].get("status") == "succeeded":
                exit_code = 0
            else:
                exit_code = 1
        elif args.command == "kill":
            result = mgr.kill(args.job_id, grace_seconds=args.grace_seconds)
            exit_code = 0
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
    except JobManagerError as exc:
        print(json.dumps(exc.to_dict(), indent=2 if args.json_output else None, sort_keys=True))
        return 1

    print(json.dumps(result, indent=2 if args.json_output else None, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
