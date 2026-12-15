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
    slot_index: int = 0
    workload: str = "generic"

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
            slot_index=int(data.get("slot_index", 0) or 0),
            workload=str(data.get("workload", "generic") or "generic"),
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


def _is_blackwell_gpu(name: str, compute_cap: str | None = None) -> bool:
    """Detect NVIDIA Blackwell (sm_120 / RTX PRO 6000 / RTX 50-series / B100 / B200)."""
    if compute_cap:
        try:
            major = int(str(compute_cap).strip().split(".")[0])
            if major >= 12:
                return True
        except (ValueError, IndexError):
            pass
    upper = str(name or "").upper()
    return any(tok in upper for tok in ("BLACKWELL", "RTX PRO 6000", "RTX 50", "B100", "B200", "GB200"))


def _probe_nvidia_smi(timeout_s: float = 5.0) -> list[dict[str, Any]]:
    """Query local NVIDIA GPUs via nvidia-smi (with rich telemetry + compute capability)."""
    queries = (
        "index,name,memory.total,memory.free,memory.used,utilization.gpu,compute_cap",
        "index,name,memory.total,memory.free",
    )
    proc = None
    used_rich = False
    for idx, q in enumerate(queries):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    f"--query-gpu={q}",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            return []
        if proc.returncode == 0 and proc.stdout.strip():
            used_rich = idx == 0
            break
    if proc is None or proc.returncode != 0:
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
        if used_rich and len(parts) >= 5:
            try:
                entry["memory_used_mib"] = int(float(parts[4]))
            except ValueError:
                pass
        if used_rich and len(parts) >= 6:
            try:
                entry["utilization_gpu_pct"] = int(float(parts[5]))
            except ValueError:
                pass
        if used_rich and len(parts) >= 7:
            entry["compute_cap"] = parts[6]
        entry["is_blackwell"] = _is_blackwell_gpu(entry["name"], entry.get("compute_cap"))
        gpus.append(entry)
    return gpus


GPU_EXECUTION_PLAN_SCHEMA = "md-gpu-execution-plan/1"


def detect_physical_cpu_cores(logical_override: int | None = None) -> tuple[int, int, str]:
    """Detect ``(physical_cores, logical_cores, source)`` to prevent OpenMP hyperthread spin-wait.

    On multi-GPU Linux servers with SMT/hyperthreading (e.g. 48 physical / 96 logical CPUs),
    allocating OpenMP threads against ``os.cpu_count()`` causes severe spin-wait livelock.
    """
    logical = int(logical_override or os.cpu_count() or 8)
    if logical_override is not None:
        # Caller supplied a synthetic logical CPU budget for deterministic planning/tests.
        est_phys = max(2, logical // 2) if logical >= 16 else max(1, logical)
        return est_phys, logical, "override_estimated"

    # 1. Linux sysfs CPU topology (exact physical sockets x physical cores)
    sys_cpu = Path("/sys/devices/system/cpu")
    if sys_cpu.is_dir():
        pairs: set[tuple[str, str]] = set()
        for cpu_dir in sys_cpu.glob("cpu[0-9]*"):
            topo = cpu_dir / "topology"
            core_f = topo / "core_id"
            pkg_f = topo / "physical_package_id"
            if core_f.is_file() and pkg_f.is_file():
                try:
                    pairs.add((pkg_f.read_text(encoding="utf-8").strip(), core_f.read_text(encoding="utf-8").strip()))
                except OSError:
                    continue
        if pairs:
            return len(pairs), logical, "linux_sysfs_topology"

    # 2. macOS sysctl hw.physicalcpu
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.physicalcpu"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip().isdigit():
                phys = int(proc.stdout.strip())
                if phys > 0:
                    return phys, logical, "macos_sysctl"
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            pass

    # 3. Safe fallback: assume 2-way SMT on high-core hosts
    est_phys = max(2, logical // 2) if logical >= 16 else max(1, logical)
    return est_phys, logical, "smt_heuristic_fallback"


def compute_execution_plan(
    *,
    workload: str = "md",
    n_tasks: int = 1,
    pool_override: str | None = None,
    cpu_count_override: int | None = None,
    physical_cores_override: int | None = None,
    max_util_pct: int = 85,
) -> dict[str, Any]:
    """Autonomously compute hardware-adapted GPU packing, OMP threads & GROMACS/docking flags.

    Eliminates manual per-experiment GPU tuning: MolDarwin inspects live GPU VRAM, utilization,
    Blackwell sm_120 compute capability, and TRUE physical CPU cores (guarding against SMT
    OpenMP spin-wait livelock) to choose safe multi-slot packing, leg scheduling, and flags.
    """
    wl = str(workload or "md").strip().lower()
    if wl not in {"md", "fep", "docking", "generic"}:
        raise GpuLeaseError("INVALID_WORKLOAD", f"Unsupported workload {workload!r}; use md|fep|docking|generic")

    probe = probe_gpus(pool_override)
    gpus = list(probe.get("gpus") or [])
    gpu_ids = list(probe.get("gpu_ids") or [])
    det_phys, logical_cores, cpu_topo_source = detect_physical_cpu_cores(cpu_count_override)
    physical_cores = int(physical_cores_override) if physical_cores_override is not None else det_phys
    if physical_cores_override is not None:
        cpu_topo_source = "arg:physical_cores_override"
    cpu_count = logical_cores
    blackwell = any(bool(g.get("is_blackwell")) for g in gpus)

    # Filter available GPUs respecting live co-tenant utilization (keep all if synthetic/configured pool)
    eligible_gpus: list[dict[str, Any]] = []
    for g in gpus:
        util = g.get("utilization_gpu_pct")
        if isinstance(util, int) and util > max_util_pct:
            continue
        eligible_gpus.append(g)
    if not eligible_gpus and gpus:
        eligible_gpus = list(gpus)
    eligible_gpus.sort(
        key=lambda g: (
            int(g.get("utilization_gpu_pct", 0) or 0),
            -int(g.get("memory_free_mib", 0) or 0),
            str(g.get("id", "")),
        )
    )

    n_gpu = len(eligible_gpus)
    min_free_mib = min((int(g.get("memory_free_mib", 0) or 0) for g in eligible_gpus), default=0)
    min_total_mib = min((int(g.get("memory_total_mib", 0) or 0) for g in eligible_gpus), default=0)
    eff_vram_mib = min_free_mib or min_total_mib

    # Reserve a small OS/driver headroom on high-core servers before allocating OpenMP threads.
    usable_phys = max(1, physical_cores - (4 if physical_cores >= 24 else 0))
    fep_legs_mode = "sequential_legs"

    if n_gpu == 0:
        slots_per_gpu = 0
        max_concurrent = max(1, min(int(n_tasks), max(1, usable_phys // 4)))
        omp_threads = max(1, usable_phys // max_concurrent)
        cpu_prep_workers = max(1, usable_phys // 2)
    elif wl == "md":
        # Explicit-solvent MD uses GPU-resident `-nb gpu -bonded gpu -pme gpu -update gpu`,
        # so 2 concurrent slots per >=32 GB GPU stay well within physical cores when omp is
        # sized against physical_cores rather than hyperthreaded logical_cores.
        can_pack_2 = (eff_vram_mib >= 32000 or (eff_vram_mib == 0 and usable_phys >= n_gpu * 4)) and (
            usable_phys >= n_gpu * 4
        )
        slots_per_gpu = 2 if (can_pack_2 and eff_vram_mib >= 32000) else 1
        max_concurrent = min(max(1, int(n_tasks)), n_gpu * slots_per_gpu)
        omp_threads = max(2, min(8, usable_phys // max(1, n_gpu * slots_per_gpu)))
        cpu_prep_workers = max(2, min(16, usable_phys // 2))
    elif wl == "fep":
        # Guard strictly against OpenMP spin-wait livelock across ALL GPUs on the server:
        # size per-GPU OMP threads against physical cores (`usable_phys`), and expose
        # multi-window concurrent packing (2-3 windows/GPU on >=48 GB GPUs when cores allow).
        slots_per_gpu = 1
        max_concurrent = min(max(1, int(n_tasks)), n_gpu)
        if (2 * n_gpu * 4) <= usable_phys:
            fep_legs_mode = "parallel_legs"
            omp_threads = max(4, min(8, usable_phys // (2 * max(1, n_gpu))))
        else:
            fep_legs_mode = "sequential_legs"
            omp_threads = max(2, min(8, usable_phys // max(1, n_gpu)))
        cpu_prep_workers = max(2, min(8, usable_phys // 4))
    elif wl == "docking":
        slots_per_gpu = 2 if (eff_vram_mib >= 48000 and usable_phys >= n_gpu * 4) else 1
        max_concurrent = min(max(1, int(n_tasks)), n_gpu * slots_per_gpu)
        omp_threads = max(2, min(8, usable_phys // max(1, n_gpu * slots_per_gpu)))
        cpu_prep_workers = max(4, min(16, usable_phys // max(1, max_concurrent)))
    else:
        slots_per_gpu = 1
        max_concurrent = min(max(1, int(n_tasks)), n_gpu)
        omp_threads = max(2, min(8, usable_phys // max(1, n_gpu)))
        cpu_prep_workers = max(2, min(8, usable_phys // 4))

    total_omp_allocated = max_concurrent * omp_threads * (2 if (wl == "fep" and fep_legs_mode == "parallel_legs") else 1)

    if wl == "fep" and n_gpu > 0:
        if eff_vram_mib >= 48000 and usable_phys >= max_concurrent * 12:
            fep_parallel_windows_per_gpu = 3
        elif eff_vram_mib >= 24000 and usable_phys >= max_concurrent * 8:
            fep_parallel_windows_per_gpu = 2
        else:
            fep_parallel_windows_per_gpu = 1
    else:
        fep_parallel_windows_per_gpu = 1

    gromacs_md_flags = "-nb gpu -bonded gpu -pme gpu -update gpu -pin off"
    # On Blackwell sm_120 + GROMACS 2026.1, FEP perturbed bonded kernels intermittently
    # hit CUDA error #700 (cudaErrorIllegalAddress) under `-bonded gpu`; keep `-bonded cpu`
    # for FEP (<4% wall-time overhead, strictly zero #700/#717) while NB+PME stay on GPU.
    gromacs_fep_bound_flags = "-nb gpu -bonded cpu -pme gpu -update cpu -pin off"
    gromacs_fep_unbound_flags = (
        "-nb cpu -bonded cpu -pme cpu -update cpu -pin off"
        if (wl == "fep" and fep_legs_mode == "parallel_legs" and n_gpu == 0)
        else "-nb gpu -bonded cpu -pme gpu -update cpu -pin off"
    )

    slot_assignments: list[dict[str, Any]] = []
    if n_gpu > 0:
        for s_idx in range(slots_per_gpu):
            for g in eligible_gpus:
                if len(slot_assignments) >= max_concurrent:
                    break
                slot_assignments.append(
                    {
                        "gpu_id": str(g["id"]),
                        "slot_index": s_idx,
                        "omp_threads": omp_threads,
                    }
                )

    return {
        "ok": True,
        "schema": GPU_EXECUTION_PLAN_SCHEMA,
        "workload": wl,
        "n_tasks": int(n_tasks),
        "source": probe["source"],
        "dry_run_mode": probe["dry_run_mode"],
        "gpu_count": n_gpu,
        "gpu_ids": [str(g["id"]) for g in eligible_gpus],
        "cpu_count": cpu_count,
        "logical_cores": logical_cores,
        "physical_cores": physical_cores,
        "cpu_topology_source": cpu_topo_source,
        "total_omp_threads_allocated": total_omp_allocated,
        "cpu_oversubscription_guarded": total_omp_allocated <= physical_cores,
        "blackwell_detected": blackwell,
        "slots_per_gpu": slots_per_gpu,
        "max_concurrent_jobs": max_concurrent,
        "omp_threads_per_job": omp_threads,
        "cpu_prep_workers": cpu_prep_workers,
        "fep_legs_mode": fep_legs_mode if wl == "fep" else None,
        "fep_parallel_windows_per_gpu": fep_parallel_windows_per_gpu if wl == "fep" else None,
        "fep_parallel_unbound_on_cpu": wl == "fep" and fep_legs_mode == "parallel_legs",
        "fep_sequential_legs_recommended": wl == "fep" and fep_legs_mode == "sequential_legs",
        "docking_batched_sdf_required": wl == "docking",
        "gromacs_md_flags": gromacs_md_flags,
        "gromacs_fep_bound_flags": gromacs_fep_bound_flags,
        "gromacs_fep_unbound_flags": gromacs_fep_unbound_flags,
        "slot_assignments": slot_assignments,
    }


def probe_gpus(pool_override: str | None = None) -> dict[str, Any]:
    """Probe available GPUs, honoring explicit pool override and MOLDARWIN_GPU_POOL."""
    def _enrich_pool(gpu_ids: list[str], source: str, dry_run_mode: bool) -> dict[str, Any]:
        hw_by_id: dict[str, dict[str, Any]] = {}
        if gpu_ids and not dry_run_mode:
            for item in _probe_nvidia_smi():
                hw_by_id[str(item["id"])] = item
        gpus = [
            hw_by_id.get(gid, {"id": gid, "name": "configured-pool"})
            for gid in gpu_ids
        ]
        return {
            "ok": True,
            "source": source,
            "gpu_ids": gpu_ids,
            "gpu_count": len(gpu_ids),
            "dry_run_mode": dry_run_mode,
            "gpus": gpus,
        }

    if pool_override is not None:
        gpu_ids, dry_run_mode = parse_gpu_pool(pool_override)
        return _enrich_pool(gpu_ids, "arg:pool", dry_run_mode)
    env_pool = os.environ.get(ENV_GPU_POOL)
    if env_pool is not None:
        gpu_ids, dry_run_mode = parse_gpu_pool(env_pool)
        return _enrich_pool(gpu_ids, f"env:{ENV_GPU_POOL}", dry_run_mode)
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
                before = json.dumps(state.get("leases", []), sort_keys=True)
                yield state
                after = json.dumps(state.get("leases", []), sort_keys=True)
                if after != before or not self.state_path.is_file():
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
        slots_per_gpu: int | str = 1,
        workload: str = "generic",
    ) -> dict[str, Any]:
        """Atomically lease ``count`` GPU slot(s) with optional multi-slot packing (``slots_per_gpu``)."""
        if count < 0:
            raise GpuLeaseError("INVALID_GPU_COUNT", f"count must be >= 0, got {count}")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise GpuLeaseError("INVALID_TTL", f"ttl_seconds must be > 0, got {ttl_seconds}")
        owner_pid = os.getpid() if pid is None else int(pid)
        if owner_pid <= 0:
            raise GpuLeaseError("INVALID_PID", f"pid must be > 0, got {owner_pid}")

        probe: dict[str, Any] | None = None
        if isinstance(slots_per_gpu, str) and slots_per_gpu.strip().lower() == "auto":
            plan = compute_execution_plan(workload=workload, n_tasks=max(1, count), pool_override=self.pool)
            eff_slots = max(1, int(plan["slots_per_gpu"]))
            probe = {"gpu_ids": list(plan["gpu_ids"])}
        else:
            eff_slots = max(1, int(slots_per_gpu))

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
                slot_index=0,
                workload=workload,
            )
            return {
                "ok": True,
                "state_dir": str(self.state_dir),
                "lease": lease.to_dict(),
                "reclaimed": [],
            }

        if probe is None:
            probe = probe_gpus(self.pool)
        pool_ids: list[str] = list(probe["gpu_ids"])
        deadline = time.monotonic() + max(0.0, float(wait_seconds))
        last_reclaimed: list[dict[str, Any]] = []

        while True:
            with self._locked_state() as state:
                reclaimed = self._reclaim_stale_unlocked(state)
                if reclaimed:
                    last_reclaimed.extend(reclaimed)
                slot_counts: dict[str, int] = {gid: 0 for gid in pool_ids}
                for raw in state["leases"]:
                    for gid in raw.get("gpu_ids") or []:
                        gs = str(gid)
                        if gs in slot_counts:
                            slot_counts[gs] += 1
                # Prefer GPUs with the fewest active slots first (spread across cards before packing 2nd slot)
                free_ids = sorted(
                    [gid for gid in pool_ids if slot_counts.get(gid, 0) < eff_slots],
                    key=lambda g: (slot_counts.get(g, 0), pool_ids.index(g)),
                )
                if len(free_ids) >= count:
                    chosen = tuple(free_ids[:count])
                    slot_idx = max(slot_counts.get(g, 0) for g in chosen)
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
                        slot_index=slot_idx,
                        workload=workload,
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
                            "slot_index": slot_idx,
                            "workload": workload,
                        }
                    )
                    return {
                        "ok": True,
                        "state_dir": str(self.state_dir),
                        "lease": lease.to_dict(),
                        "slots_per_gpu": eff_slots,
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
                        "slots_per_gpu": eff_slots,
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

    plan_p = sub.add_parser(
        "plan",
        help="Autonomously compute hardware-adapted GPU packing, OMP threads, and GROMACS/FEP/docking flags",
    )
    _add_common(plan_p)
    plan_p.add_argument("--workload", choices=("md", "fep", "docking", "generic"), default="md")
    plan_p.add_argument("--n-tasks", type=int, default=8)
    plan_p.add_argument("--max-util-pct", type=int, default=85)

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
    lease_p.add_argument(
        "--slots-per-gpu",
        default="1",
        help="Concurrent slots allowed per GPU (integer >=1 or 'auto' for telemetry-driven packing)",
    )
    lease_p.add_argument(
        "--workload",
        choices=("md", "fep", "docking", "generic"),
        default="generic",
        help="Workload profile for auto multi-slot packing",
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
        elif args.command == "plan":
            result = compute_execution_plan(
                workload=args.workload,
                n_tasks=args.n_tasks,
                pool_override=args.pool,
                max_util_pct=args.max_util_pct,
            )
        else:
            mgr = GpuLeaseManager(state_dir=args.state_dir, pool=args.pool)
            if args.command == "status":
                result = mgr.status()
            elif args.command == "lease":
                raw_spg = str(getattr(args, "slots_per_gpu", "1")).strip()
                spg: int | str = "auto" if raw_spg.lower() == "auto" else int(raw_spg)
                result = mgr.lease(
                    count=args.count,
                    owner=args.owner,
                    pid=args.pid,
                    ttl_seconds=args.ttl_seconds,
                    dry_run=args.dry_run,
                    wait_seconds=args.wait_seconds,
                    slots_per_gpu=spg,
                    workload=getattr(args, "workload", "generic"),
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
