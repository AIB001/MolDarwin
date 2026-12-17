"""Parallel multi-host subagent dispatch, GPU leasing, and detached job management."""

from __future__ import annotations

from .gpu_lease import (
    ENV_GPU_POOL,
    ENV_GPU_STATE_DIR,
    GpuLease,
    GpuLeaseError,
    GpuLeaseManager,
    parse_gpu_pool,
    pid_is_alive,
    probe_gpus,
    utc_iso,
    utc_now,
)
from .job_manager import (
    ENV_JOBS_DIR,
    TERMINAL_STATUSES,
    JobManager,
    JobManagerError,
)
from .subagent_runner import (
    MAX_RECEIPT_BYTES,
    RECEIPT_KEYS,
    RECEIPT_SCHEMA,
    VALID_HOSTS,
    VALID_ROLES,
    VALID_STATUSES,
    SubagentRunner,
    SubagentTask,
    build_bounded_receipt,
    serialize_receipt,
    sha256_file,
    validate_receipt,
    write_receipt,
)

__all__ = [
    "ENV_GPU_POOL",
    "ENV_GPU_STATE_DIR",
    "ENV_JOBS_DIR",
    "MAX_RECEIPT_BYTES",
    "RECEIPT_KEYS",
    "RECEIPT_SCHEMA",
    "TERMINAL_STATUSES",
    "VALID_HOSTS",
    "VALID_ROLES",
    "VALID_STATUSES",
    "GpuLease",
    "GpuLeaseError",
    "GpuLeaseManager",
    "JobManager",
    "JobManagerError",
    "SubagentRunner",
    "SubagentTask",
    "build_bounded_receipt",
    "parse_gpu_pool",
    "pid_is_alive",
    "probe_gpus",
    "serialize_receipt",
    "sha256_file",
    "utc_iso",
    "utc_now",
    "validate_receipt",
    "write_receipt",
]
