"""Atomic file-locked GPU slot leasing with dead-PID reclamation and zero-GPU dry-run mode."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ENV_GPU_POOL = "MOLDARWIN_GPU_POOL"
ENV_GPU_STATE_DIR = "MOLDARWIN_GPU_STATE_DIR"

_DRY_RUN_TOKENS = frozenset({"", "none", "off", "cpu", "dry-run", "dry_run", "0-gpu", "zero"})


def utc_now() -> datetime:
    """Return current timezone-aware UTC datetime (Python 3.10+ compatible)."""
    return datetime.now(timezone.utc)


def utc_iso(dt: datetime | None = None) -> str:
    """Format a UTC datetime as ISO-8601 string with Z suffix."""
    value = dt or utc_now()
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_utc_iso(value: str | None) -> datetime | None:
    """Parse an ISO-8601 UTC timestamp string."""
    if not value:
        return None
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def pid_is_alive(pid: int) -> bool:
    """Return True if a POSIX process with the given PID currently exists."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class GpuLeaseError(RuntimeError):
    """Structured fail-closed error raised by GPU leasing operations."""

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


@dataclass(frozen=True)
class GpuLease:
    """A leased set of GPU slot identifiers (or a zero-GPU dry-run token)."""

    lease_id: str
    gpu_ids: tuple[str, ...]
    pid: int
    owner: str
    acquired_utc: str
    expires_utc: str | None = None
    dry_run: bool = False

    @property
    def cuda_visible_devices(self) -> str:
        return ",".join(self.gpu_ids)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["gpu_ids"] = list(self.gpu_ids)
        payload["cuda_visible_devices"] = self.cuda_visible_devices
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GpuLease:
        raw_ids = data.get("gpu_ids")
        if raw_ids is None and data.get("gpu_id") is not None:
            raw_ids = [str(data["gpu_id"])]
        gpu_ids = tuple(str(item) for item in (raw_ids or []))
        return cls(
            lease_id=str(data["lease_id"]),
            gpu_ids=gpu_ids,
            pid=int(data["pid"]),
            owner=str(data.get("owner", "")),
            acquired_utc=str(data.get("acquired_utc", "")),
            expires_utc=str(data["expires_utc"]) if data.get("expires_utc") else None,
            dry_run=bool(data.get("dry_run", False)),
        )


def parse_gpu_pool(pool_spec: str) -> tuple[list[str], bool]:
    """Parse a GPU pool specification string into `(gpu_ids, dry_run_mode)`.

    Tokens like ``""``, ``"none"``, ``"cpu"``, ``"dry-run"``, ``"0-gpu"`` select
    zero-GPU dry-run/test mode. Comma-separated tokens enumerate explicit GPU IDs.
    """
    stripped = pool_spec.strip()
    if stripped.lower() in _DRY_RUN_TOKENS:
        return [], True
    seen: set[str] = set()
    gpu_ids: list[str] = []
    for raw in stripped.split(","):
        token = raw.strip()
        if not token:
            continue
        if token not in seen:
            seen.add(token)
            gpu_ids.append(token)
    return gpu_ids, len(gpu_ids) == 0


def _probe_nvidia_smi(timeout_s: float = 5.0) -> list[dict[str, Any]]:
    """Query local NVIDIA GPUs via nvidia-smi if available."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0:
        return []
    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2 or not parts[0]:
            continue
        entry: dict[str, Any] = {"id": parts[0], "name": parts[1]}
        if len(parts) >= 3:
            try:
                entry["memory_total_mib"] = int(float(parts[2]))
            except ValueError:
                entry["memory_total_mib"] = parts[2]
        if len(parts) >= 4:
            try:
                entry["memory_free_mib"] = int(float(parts[3]))
            except ValueError:
                entry["memory_free_mib"] = parts[3]
        gpus.append(entry)
    return gpus


def probe_gpus(pool_override: str | None = None) -> dict[str, Any]:
    """Probe available GPUs, honoring explicit pool override and MOLDARWIN_GPU_POOL."""
    if pool_override is not None:
        gpu_ids, dry_run_mode = parse_gpu_pool(pool_override)
        return {
            "ok": True,
            "source": "arg:pool",
            "gpu_ids": gpu_ids,
            "gpu_count": len(gpu_ids),
            "dry_run_mode": dry_run_mode,
            "gpus": [{"id": gid, "name": "configured-pool"} for gid in gpu_ids],
        }
    env_pool = os.environ.get(ENV_GPU_POOL)
    if env_pool is not None:
        gpu_ids, dry_run_mode = parse_gpu_pool(env_pool)
        return {
            "ok": True,
            "source": f"env:{ENV_GPU_POOL}",
            "gpu_ids": gpu_ids,
            "gpu_count": len(gpu_ids),
            "dry_run_mode": dry_run_mode,
            "gpus": [{"id": gid, "name": "configured-pool"} for gid in gpu_ids],
        }
    hw_gpus = _probe_nvidia_smi()
    gpu_ids = [str(item["id"]) for item in hw_gpus]
    return {
        "ok": True,
        "source": "nvidia-smi" if gpu_ids else "none",
        "gpu_ids": gpu_ids,
        "gpu_count": len(gpu_ids),
        "dry_run_mode": len(gpu_ids) == 0,
        "gpus": hw_gpus,
    }


def default_state_dir(state_dir: str | Path | None = None) -> Path:
    """Resolve the GPU lease state directory."""
    if state_dir is not None:
        return Path(state_dir).expanduser().resolve()
    env_dir = os.environ.get(ENV_GPU_STATE_DIR)
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path(tempfile.gettempdir()) / "md_harness_gpu_leases").resolve()


class GpuLeaseManager:
    """File-locked atomic GPU slot lease manager."""

    def __init__(
        self,
        state_dir: str | Path | None = None,
        pool: str | None = None,
    ) -> None:
        self.state_dir = default_state_dir(state_dir)
        self.pool = pool
        self.lock_path = self.state_dir / "leases.lock"
        self.state_path = self.state_dir / "leases.json"

    @contextmanager
    def _locked_state(self) -> Iterator[dict[str, Any]]:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                state = self._read_state_unlocked()
                yield state
                self._write_state_unlocked(state)
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    def _read_state_unlocked(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return {"schema": "md-gpu-leases/1", "leases": []}
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"schema": "md-gpu-leases/1", "leases": []}
        if not isinstance(data, dict) or not isinstance(data.get("leases"), list):
            return {"schema": "md-gpu-leases/1", "leases": []}
        return data

    def _write_state_unlocked(self, state: dict[str, Any]) -> None:
        state["updated_utc"] = utc_iso()
        tmp_path = self.state_dir / f".leases.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        tmp_path.write_text(
            json.dumps(state, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, self.state_path)

    def _reclaim_stale_unlocked(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        now = utc_now()
        active: list[dict[str, Any]] = []
        reclaimed: list[dict[str, Any]] = []
        for raw in state.get("leases", []):
            if not isinstance(raw, dict) or "lease_id" not in raw or "pid" not in raw:
                continue
            reason: str | None = None
            try:
                pid = int(raw["pid"])
            except (TypeError, ValueError):
                pid = -1
            if not pid_is_alive(pid):
                reason = "dead_pid"
            else:
                expires = parse_utc_iso(raw.get("expires_utc"))
                if expires is not None and expires <= now:
                    reason = "expired_ttl"
            if reason is not None:
                entry = dict(raw)
                entry["reclaimed_reason"] = reason
                entry["reclaimed_utc"] = utc_iso(now)
                reclaimed.append(entry)
            else:
                active.append(raw)
        state["leases"] = active
        return reclaimed

    def status(self) -> dict[str, Any]:
        """Reclaim stale leases and return current pool and lease status."""
        probe = probe_gpus(self.pool)
        pool_ids: list[str] = list(probe["gpu_ids"])
        with self._locked_state() as state:
            reclaimed = self._reclaim_stale_unlocked(state)
            leases = [GpuLease.from_dict(item) for item in state["leases"]]
        occupied: set[str] = set()
        for lease in leases:
            occupied.update(lease.gpu_ids)
        free_ids = [gid for gid in pool_ids if gid not in occupied]
        return {
            "ok": True,
            "state_dir": str(self.state_dir),
            "source": probe["source"],
            "dry_run_mode": probe["dry_run_mode"],
            "pool_gpu_ids": pool_ids,
            "free_gpu_ids": free_ids,
            "leased_gpu_ids": sorted(occupied),
            "leases": [lease.to_dict() for lease in leases],
            "reclaimed": reclaimed,
        }

    def lease(
        self,
        *,
        count: int = 1,
        owner: str = "manual",
        pid: int | None = None,
        ttl_seconds: float | None = None,
        dry_run: bool = False,
        wait_seconds: float = 0.0,
        poll_interval: float = 0.05,
    ) -> dict[str, Any]:
        """Atomically lease ``count`` GPU slots (or return a dry-run lease)."""
        if count < 0:
            raise GpuLeaseError("INVALID_GPU_COUNT", f"count must be >= 0, got {count}")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise GpuLeaseError("INVALID_TTL", f"ttl_seconds must be > 0, got {ttl_seconds}")
        owner_pid = os.getpid() if pid is None else int(pid)
        if owner_pid <= 0:
            raise GpuLeaseError("INVALID_PID", f"pid must be > 0, got {owner_pid}")

        now = utc_now()
        expires = utc_iso(now + timedelta(seconds=ttl_seconds)) if ttl_seconds is not None else None
        if dry_run or count == 0:
            lease = GpuLease(
                lease_id=f"dryrun-{uuid.uuid4().hex[:12]}",
                gpu_ids=(),
                pid=owner_pid,
                owner=owner,
                acquired_utc=utc_iso(now),
                expires_utc=expires,
                dry_run=True,
            )
            return {
                "ok": True,
                "state_dir": str(self.state_dir),
                "lease": lease.to_dict(),
                "reclaimed": [],
            }

        probe = probe_gpus(self.pool)
        pool_ids: list[str] = list(probe["gpu_ids"])
        deadline = time.monotonic() + max(0.0, float(wait_seconds))
        last_reclaimed: list[dict[str, Any]] = []

        while True:
            with self._locked_state() as state:
                reclaimed = self._reclaim_stale_unlocked(state)
                if reclaimed:
                    last_reclaimed.extend(reclaimed)
                occupied: set[str] = set()
                for raw in state["leases"]:
                    occupied.update(str(gid) for gid in (raw.get("gpu_ids") or []))
                free_ids = [gid for gid in pool_ids if gid not in occupied]
                if len(free_ids) >= count:
                    chosen = tuple(free_ids[:count])
                    acquired_now = utc_now()
                    lease_expires = (
                        utc_iso(acquired_now + timedelta(seconds=ttl_seconds))
                        if ttl_seconds is not None
                        else None
                    )
                    lease = GpuLease(
                        lease_id=f"gpu-{uuid.uuid4().hex[:12]}",
                        gpu_ids=chosen,
                        pid=owner_pid,
                        owner=owner,
                        acquired_utc=utc_iso(acquired_now),
                        expires_utc=lease_expires,
                        dry_run=False,
                    )
                    state["leases"].append(
                        {
                            "lease_id": lease.lease_id,
                            "gpu_ids": list(lease.gpu_ids),
                            "pid": lease.pid,
                            "owner": lease.owner,
                            "acquired_utc": lease.acquired_utc,
                            "expires_utc": lease.expires_utc,
                            "dry_run": False,
                        }
                    )
                    return {
                        "ok": True,
                        "state_dir": str(self.state_dir),
                        "lease": lease.to_dict(),
                        "reclaimed": last_reclaimed,
                    }
            if time.monotonic() >= deadline:
                raise GpuLeaseError(
                    "GPU_UNAVAILABLE",
                    (
                        f"Requested {count} GPU(s), but only {len(free_ids)} free "
                        f"out of {len(pool_ids)} in pool ({probe['source']})."
                    ),
                    details={
                        "requested": count,
                        "pool_gpu_ids": pool_ids,
                        "free_gpu_ids": free_ids,
                        "source": probe["source"],
                        "dry_run_mode": probe["dry_run_mode"],
                    },
                )
            time.sleep(max(0.01, min(poll_interval, max(0.0, deadline - time.monotonic()))))

    def release(
        self,
        *,
        lease_id: str | None = None,
        gpu_id: str | None = None,
        owner: str | None = None,
        stale_only: bool = False,
    ) -> dict[str, Any]:
        """Release matching GPU lease(s) and reclaim any stale dead-PID leases."""
        if not stale_only and lease_id is None and gpu_id is None and owner is None:
            raise GpuLeaseError(
                "MISSING_RELEASE_TARGET",
                "Specify at least one of lease_id, gpu_id, owner, or stale_only=True.",
            )
        released: list[dict[str, Any]] = []
        with self._locked_state() as state:
            reclaimed = self._reclaim_stale_unlocked(state)
            if not stale_only:
                kept: list[dict[str, Any]] = []
                for raw in state["leases"]:
                    match_lease = lease_id is not None and raw.get("lease_id") == lease_id
                    match_owner = owner is not None and raw.get("owner") == owner
                    raw_gpus = [str(g) for g in (raw.get("gpu_ids") or [])]
                    match_gpu = gpu_id is not None and str(gpu_id) in raw_gpus
                    if match_lease or match_owner:
                        released.append(dict(raw))
                    elif match_gpu:
                        remaining = [g for g in raw_gpus if g != str(gpu_id)]
                        released.append({**raw, "gpu_ids": [str(gpu_id)]})
                        if remaining:
                            updated = dict(raw)
                            updated["gpu_ids"] = remaining
                            kept.append(updated)
                    else:
                        kept.append(raw)
                state["leases"] = kept
        return {
            "ok": True,
            "state_dir": str(self.state_dir),
            "released": released,
            "released_count": len(released),
            "reclaimed": reclaimed,
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-gpu",
        description="Atomic file-locked GPU slot lease manager with dead-PID reclamation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--state-dir", type=Path, help="Lease state directory")
        p.add_argument("--pool", help="Override GPU pool (comma-separated IDs or 'dry-run')")
        p.add_argument("--json", action="store_true", dest="json_output", help="Emit JSON output")

    probe_p = sub.add_parser("probe", help="Probe available GPUs or configured pool")
    _add_common(probe_p)

    lease_p = sub.add_parser("lease", help="Atomically lease GPU slot(s)")
    _add_common(lease_p)
    lease_p.add_argument("--count", type=int, default=1, help="Number of GPUs to lease")
    lease_p.add_argument("--owner", default="manual", help="Owner label or run/job ID")
    lease_p.add_argument("--pid", type=int, help="Owner PID (defaults to current PID)")
    lease_p.add_argument("--ttl-seconds", type=float, help="Optional lease TTL in seconds")
    lease_p.add_argument(
        "--dry-run", action="store_true", help="Zero-GPU dry-run lease without hardware slots"
    )
    lease_p.add_argument(
        "--wait-seconds", type=float, default=0.0, help="Seconds to wait for free GPU slots"
    )

    release_p = sub.add_parser("release", help="Release GPU lease(s) and reclaim dead PIDs")
    _add_common(release_p)
    release_p.add_argument("--lease-id", help="Release specific lease ID")
    release_p.add_argument("--gpu-id", help="Release specific GPU slot ID")
    release_p.add_argument("--owner", help="Release all leases matching owner")
    release_p.add_argument(
        "--stale-only", action="store_true", help="Only reclaim dead-PID / expired leases"
    )

    status_p = sub.add_parser("status", help="Show active leases and free GPUs")
    _add_common(status_p)
    return parser


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(json.dumps(payload, sort_keys=True))


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "probe":
            result = probe_gpus(args.pool)
        else:
            mgr = GpuLeaseManager(state_dir=args.state_dir, pool=args.pool)
            if args.command == "status":
                result = mgr.status()
            elif args.command == "lease":
                result = mgr.lease(
                    count=args.count,
                    owner=args.owner,
                    pid=args.pid,
                    ttl_seconds=args.ttl_seconds,
                    dry_run=args.dry_run,
                    wait_seconds=args.wait_seconds,
                )
            elif args.command == "release":
                result = mgr.release(
                    lease_id=args.lease_id,
                    gpu_id=args.gpu_id,
                    owner=args.owner,
                    stale_only=args.stale_only,
                )
            else:
                parser.error(f"Unknown command: {args.command}")
                return 2
    except GpuLeaseError as exc:
        _emit(exc.to_dict(), getattr(args, "json_output", True))
        return 1
    _emit(result, getattr(args, "json_output", True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
