"""Hamiltonian Replica Exchange (HREX) runtime capability probing, command builder, and log diagnostics.

Enables end-to-end GROMACS MPI replica exchange (`mpirun ... gmx_mpi mdrun -multidir -replex`)
for PRISM RBFE/ABFE calculations with Blackwell `sm_120` safety, OpenMPI 4/5 flag normalization,
and quantitative replica-mixing / round-trip / acceptance-rate verification.

Pure Python 3.10+ stdlib only.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

HREX_CAPABILITIES_SCHEMA = "md-prism-hrex-capabilities/1"
HREX_DIAGNOSTICS_SCHEMA = "md-prism-hrex-diagnostics/1"


def _executable(explicit: str | Path | None, variable: str, name: str) -> str | None:
    """An explicit executable takes precedence over the environment and PATH."""
    program = str(explicit or os.environ.get(variable) or name)
    found = shutil.which(os.path.expanduser(program))
    return os.path.abspath(found) if found else None


def resolve_gmx_mpi_binary(gmx_mpi_bin: str | Path | None = None) -> str | None:
    return _executable(gmx_mpi_bin, "PRISM_GMX_MPI", "gmx_mpi")


def resolve_mpirun_binary(mpirun_bin: str | Path | None = None) -> str | None:
    return _executable(mpirun_bin, "PRISM_MPIRUN", "mpirun")


def parse_gmx_version_output(text: str) -> dict[str, Any]:
    """Parse `gmx_mpi --version` stdout/stderr into structured MPI/CUDA capability metadata."""
    version_m = re.search(r"GROMACS\s+version:\s*([^\s]+)", text, re.IGNORECASE)
    mpi_m = re.search(r"MPI\s+library:\s*([^\r\n]+)", text, re.IGNORECASE)
    gpu_m = re.search(r"GPU\s+support:\s*([^\r\n]+)", text, re.IGNORECASE)
    simd_m = re.search(r"SIMD\s+instructions:\s*([^\r\n]+)", text, re.IGNORECASE)
    targets_m = re.search(r"CUDA\s+targets:\s*([^\r\n]+)", text, re.IGNORECASE)

    version = version_m.group(1).strip() if version_m else None
    mpi_library = mpi_m.group(1).strip() if mpi_m else ""
    gpu_support = gpu_m.group(1).strip() if gpu_m else ""
    simd = simd_m.group(1).strip() if simd_m else None
    raw_targets = targets_m.group(1).strip() if targets_m else ""
    cuda_targets = [tok.strip() for tok in raw_targets.split(";") if tok.strip()]

    mpi_low = mpi_library.lower()
    is_real_mpi = bool(mpi_low) and ("mpi" in mpi_low) and ("thread_mpi" not in mpi_low) and ("disabled" not in mpi_low)
    cuda_enabled = "cuda" in gpu_support.lower()
    blackwell_sm120 = any(tok.startswith("120") for tok in cuda_targets)

    return {
        "gromacs_version": version,
        "mpi_library": mpi_library or None,
        "is_real_mpi": is_real_mpi,
        "gpu_support": gpu_support or None,
        "cuda_enabled": cuda_enabled,
        "simd": simd,
        "cuda_targets": cuda_targets,
        "blackwell_sm120_supported": blackwell_sm120,
    }


def _probe_mpirun_version(mpirun_path: str, timeout_s: float = 5.0) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [mpirun_path, "--version"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc), "vendor": None, "version": None, "oversubscribe_flag": "--oversubscribe"}

    out = f"{proc.stdout}\n{proc.stderr}".strip()
    is_openmpi = any(tok in out.lower() for tok in ("open mpi", "open-mpi", "openmpi", "openrte"))
    ver_m = re.search(r"(\d+\.\d+(?:\.\d+)?)", out)
    ver_str = ver_m.group(1) if ver_m else None
    vendor = "openmpi" if is_openmpi else ("mpich" if "mpich" in out.lower() or "hydra" in out.lower() else "unknown")
    oversubscribe_flag = "--oversubscribe" if is_openmpi else ""
    return {
        "ok": proc.returncode == 0,
        "vendor": vendor,
        "version": ver_str,
        "oversubscribe_flag": oversubscribe_flag,
        "banner": out.splitlines()[0] if out else "",
    }


def detect_gmx_mpi_capabilities(
    *,
    gmx_mpi_bin: str | Path | None = None,
    mpirun_bin: str | Path | None = None,
    require_cuda: bool = False,
    timeout_s: float = 8.0,
) -> dict[str, Any]:
    """Probe local host for real MPI-enabled `gmx_mpi` + `mpirun` HREX readiness."""
    resolved_gmx = resolve_gmx_mpi_binary(gmx_mpi_bin)
    resolved_mpi = resolve_mpirun_binary(mpirun_bin)
    reasons: list[str] = []

    gmx_info: dict[str, Any] = {
        "gromacs_version": None,
        "mpi_library": None,
        "is_real_mpi": False,
        "gpu_support": None,
        "cuda_enabled": False,
        "simd": None,
        "cuda_targets": [],
        "blackwell_sm120_supported": False,
    }
    if resolved_gmx is None:
        reasons.append("GMX_MPI_NOT_FOUND")
    else:
        try:
            proc = subprocess.run(
                [resolved_gmx, "--version"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            gmx_info = parse_gmx_version_output(f"{proc.stdout}\n{proc.stderr}")
            if proc.returncode != 0:
                reasons.append(f"GMX_MPI_VERSION_FAILED(rc={proc.returncode})")
        except (OSError, subprocess.TimeoutExpired) as exc:
            reasons.append(f"GMX_MPI_PROBE_ERROR({exc})")

    if resolved_gmx is not None and not gmx_info["is_real_mpi"]:
        reasons.append(f"GMX_NOT_REAL_MPI(library={gmx_info.get('mpi_library')})")
    if require_cuda and not gmx_info["cuda_enabled"]:
        reasons.append("GMX_MPI_CUDA_DISABLED")

    mpi_info: dict[str, Any] = {
        "ok": False,
        "vendor": None,
        "version": None,
        "oversubscribe_flag": "--oversubscribe",
        "banner": "",
    }
    if resolved_mpi is None:
        reasons.append("MPIRUN_NOT_FOUND")
    else:
        mpi_info = _probe_mpirun_version(resolved_mpi, timeout_s=timeout_s)
        if not mpi_info["ok"]:
            reasons.append("MPIRUN_PROBE_FAILED")

    hrex_ready = len(reasons) == 0
    return {
        "schema": HREX_CAPABILITIES_SCHEMA,
        "hrex_ready": hrex_ready,
        "gmx_mpi_bin": resolved_gmx,
        "mpirun_bin": resolved_mpi,
        "reasons": reasons,
        "gromacs": gmx_info,
        "mpi": mpi_info,
    }


def build_hrex_mpirun_command(
    window_dirs: Sequence[str | Path],
    *,
    gmx_mpi_bin: str = "gmx_mpi",
    mpirun_bin: str = "mpirun",
    omp_threads: int = 2,
    replex_steps: int = 250,
    gpu_ids: Sequence[int | str] | None = None,
    mdrun_gpu_args: str = "-nb gpu -bonded cpu -update cpu -pme gpu -pin off",
    cpt_minutes: int = 5,
    resume_checkpoint: bool = False,
    nsteps_override: int | None = None,
    oversubscribe_flag: str = "--oversubscribe",
    mpi_extra_args: Sequence[str] = (),
) -> tuple[list[str], dict[str, str]]:
    """Build a deterministic `mpirun ... gmx_mpi mdrun -multidir -replex` argv & env delta.

    Maps `len(window_dirs)` MPI ranks onto `gpu_ids` cleanly via `CUDA_VISIBLE_DEVICES` and
    GROMACS `-gpu_id` round-robin assignment so multi-GPU Blackwell nodes pack windows evenly.
    """
    dirs = [str(Path(d)) for d in window_dirs]
    n_win = len(dirs)
    if n_win < 2:
        raise ValueError("HREX requires at least 2 lambda window directories")
    if int(replex_steps) < 1:
        raise ValueError("replex_steps must be >= 1")
    if int(omp_threads) < 1:
        raise ValueError("omp_threads must be >= 1")

    cmd: list[str] = [mpirun_bin]
    if oversubscribe_flag:
        cmd.append(oversubscribe_flag)
    cmd.extend(str(a) for a in mpi_extra_args if str(a).strip())
    cmd.extend(["-np", str(n_win), gmx_mpi_bin, "mdrun"])
    cmd.extend(["-deffnm", "prod", "-ntomp", str(int(omp_threads))])
    if mdrun_gpu_args.strip():
        cmd.extend(mdrun_gpu_args.strip().split())
    cmd.extend(["-replex", str(int(replex_steps)), "-multidir", *dirs])
    cmd.extend(["-cpt", str(max(1, int(cpt_minutes)))])

    env_delta: dict[str, str] = {"OMP_NUM_THREADS": str(int(omp_threads))}
    if gpu_ids:
        clean_gpus = [str(g).strip() for g in gpu_ids if str(g).strip() != ""]
        if clean_gpus:
            env_delta["CUDA_VISIBLE_DEVICES"] = ",".join(clean_gpus)
            # GROMACS `-gpu_id` expects the list of UNIQUE visible local GPU indices (0..K-1);
            # GROMACS automatically distributes MPI ranks across those unique visible devices.
            unique_local_gpus = [str(i) for i in range(len(clean_gpus))]
            cmd.extend(["-gpu_id", ",".join(unique_local_gpus)])
    if resume_checkpoint:
        cmd.extend(["-cpi", "prod.cpt"])
    if nsteps_override is not None:
        cmd.extend(["-nsteps", str(int(nsteps_override))])
    return cmd, env_delta


def parse_hrex_exchange_log(
    log_path: str | Path,
    *,
    min_good_acceptance: float = 0.15,
    min_marginal_acceptance: float = 0.05,
) -> dict[str, Any]:
    """Parse GROMACS HREX `prod.log` exchange probabilities, counts, and walker round-trips.

    Supports GROMACS 2023-2026 log formats:
      - Summary block: `Repl  average probabilities:` followed by state indices and probabilities
      - Summary block: `Repl  number of exchanges:`
      - Step trace lines: `Repl ex  0 x  1    2 x  3 ...` (used to compute empirical state diffusion
        and full `0 -> K-1 -> 0` walker round-trip counts).
    """
    path = Path(log_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"HREX log file not found: {path}")

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return parse_hrex_exchange_log_text(
        lines,
        source_path=str(path),
        min_good_acceptance=min_good_acceptance,
        min_marginal_acceptance=min_marginal_acceptance,
    )


def parse_hrex_exchange_log_text(
    lines: Sequence[str],
    *,
    source_path: str | None = None,
    min_good_acceptance: float = 0.15,
    min_marginal_acceptance: float = 0.05,
) -> dict[str, Any]:
    """Pure-Python parser for GROMACS HREX log lines."""
    avg_probs: list[float] = []
    exchange_counts: list[int] = []
    n_replicas: int | None = None
    replex_interval: int | None = None

    # Track walker state trajectories from `Repl ex` trace lines when present.
    # state_to_walker[state_idx] = walker_id currently occupying that lambda state.
    # Symmetrically count full round trips: every 0 -> K-1 or K-1 -> 0 traversal is 1 half-trip,
    # so 2 half-trips = 1 complete round trip regardless of whether the walker started at 0 or K-1.
    state_to_walker: list[int] | None = None
    walker_last_end: dict[int, int | None] = {}
    walker_half_trips: dict[int, int] = {}
    walker_round_trips: dict[int, int] = {}
    trace_attempts = 0
    trace_exchanges_total = 0

    int_re = re.compile(r"\b(\d+)\b")

    idx = 0
    total_lines = len(lines)
    while idx < total_lines:
        ln = lines[idx]

        if replex_interval is None:
            m_int = re.search(
                r"(?:Replica\s+exchange\s+interval:\s*(\d+)|every\s+(\d+)\s+steps)",
                ln,
                re.IGNORECASE,
            )
            if m_int:
                replex_interval = int(m_int.group(1) or m_int.group(2))
        if n_replicas is None and "Repl" in ln and "There are" in ln and "replicas" in ln:
            m_rep = re.search(r"There\s+are\s+(\d+)\s+replicas", ln, re.IGNORECASE)
            if m_rep:
                n_replicas = int(m_rep.group(1))

        if "Repl" in ln and "average probabilities:" in ln:
            # Next line: `Repl     0    1    2 ...`
            # Line after: `Repl       .25  .31  ...`
            if idx + 2 < total_lines:
                header_nums = [int(x) for x in int_re.findall(lines[idx + 1])]
                if header_nums and n_replicas is None:
                    n_replicas = max(header_nums) + 1
                prob_line = lines[idx + 2]
                # GROMACS formats probabilities like `.25` or `0.25` or `1.00`
                prob_tokens = re.findall(r"(?:\d*\.\d+|\d+)", prob_line)
                parsed_p = [float(tok) for tok in prob_tokens if 0.0 <= float(tok) <= 1.0]
                if parsed_p:
                    avg_probs = parsed_p
                idx += 3
                continue

        if (
            "Repl" in ln
            and "number of exchanges:" in ln
            and "average number of exchanges:" not in ln.lower()
        ):
            if idx + 2 < total_lines:
                count_line = lines[idx + 2]
                count_tokens = [int(tok) for tok in int_re.findall(count_line)]
                if count_tokens:
                    exchange_counts = count_tokens
                idx += 3
                continue

        if ln.startswith("Repl ex"):
            body = ln[len("Repl ex") :].strip()
            # Tokens are alternating state indices with optional 'x' between swapped pairs:
            # e.g., `0 x  1    2    3 x  4    5`
            tokens = body.split()
            states_in_line = [int(t) for t in tokens if t.isdigit()]
            if states_in_line:
                k = max(states_in_line) + 1
                if n_replicas is None or k > n_replicas:
                    n_replicas = k
                if state_to_walker is None:
                    state_to_walker = list(range(n_replicas))
                    last_init = n_replicas - 1
                    for w in range(n_replicas):
                        walker_last_end[w] = 0 if w == 0 else (last_init if w == last_init else None)
                        walker_half_trips[w] = 0
                        walker_round_trips[w] = 0
                elif len(state_to_walker) < n_replicas:
                    old_n = len(state_to_walker)
                    last_new = n_replicas - 1
                    for w in range(old_n, n_replicas):
                        state_to_walker.append(w)
                        walker_last_end[w] = last_new if w == last_new else None
                        walker_half_trips[w] = 0
                        walker_round_trips[w] = 0

                trace_attempts += 1
                for ti in range(1, len(tokens) - 1):
                    if tokens[ti].lower() == "x" and tokens[ti - 1].isdigit() and tokens[ti + 1].isdigit():
                        s_a, s_b = int(tokens[ti - 1]), int(tokens[ti + 1])
                        if s_a < len(state_to_walker) and s_b < len(state_to_walker):
                            state_to_walker[s_a], state_to_walker[s_b] = (
                                state_to_walker[s_b],
                                state_to_walker[s_a],
                            )
                            trace_exchanges_total += 1
                last_state = len(state_to_walker) - 1
                for st_idx, w in enumerate(state_to_walker):
                    if st_idx == 0:
                        if walker_last_end.get(w) == last_state:
                            walker_half_trips[w] = walker_half_trips.get(w, 0) + 1
                            walker_round_trips[w] = walker_half_trips[w] // 2
                        walker_last_end[w] = 0
                    elif st_idx == last_state:
                        if walker_last_end.get(w) == 0:
                            walker_half_trips[w] = walker_half_trips.get(w, 0) + 1
                            walker_round_trips[w] = walker_half_trips[w] // 2
                        walker_last_end[w] = last_state

        idx += 1

    # Infer n_replicas from probabilities if still unknown
    if n_replicas is None and avg_probs:
        n_replicas = len(avg_probs) + 1
    elif n_replicas is None and exchange_counts:
        n_replicas = len(exchange_counts) + 1

    is_hrex = bool(avg_probs or exchange_counts or trace_attempts > 0)
    min_acc = min(avg_probs) if avg_probs else None
    mean_acc = (sum(avg_probs) / len(avg_probs)) if avg_probs else None
    max_acc = max(avg_probs) if avg_probs else None

    bottleneck_pair: list[int] | None = None
    recommended_insertions: list[dict[str, Any]] = []
    if avg_probs:
        min_i = min(range(len(avg_probs)), key=lambda i: avg_probs[i])
        bottleneck_pair = [min_i, min_i + 1]
        for pair_i, prob in enumerate(avg_probs):
            if prob < min_good_acceptance:
                recommended_insertions.append(
                    {
                        "window_pair": [pair_i, pair_i + 1],
                        "acceptance_rate": round(prob, 4),
                        "severity": "critical" if prob < min_marginal_acceptance else "moderate",
                    }
                )

    if not is_hrex:
        mixing_quality = "not_hrex"
    elif min_acc is None:
        mixing_quality = "trace_only"
    elif min_acc >= float(min_good_acceptance):
        mixing_quality = "good"
    elif min_acc >= float(min_marginal_acceptance):
        mixing_quality = "marginal"
    else:
        mixing_quality = "bottlenecked"

    total_round_trips = sum(walker_round_trips.values()) if walker_round_trips else 0
    return {
        "schema": HREX_DIAGNOSTICS_SCHEMA,
        "source_path": source_path,
        "is_hrex": is_hrex,
        "n_replicas": n_replicas,
        "replex_interval_steps": replex_interval,
        "adjacent_acceptance_rates": [round(p, 4) for p in avg_probs],
        "adjacent_exchange_counts": list(exchange_counts),
        "min_acceptance_rate": round(min_acc, 4) if min_acc is not None else None,
        "mean_acceptance_rate": round(mean_acc, 4) if mean_acc is not None else None,
        "max_acceptance_rate": round(max_acc, 4) if max_acc is not None else None,
        "bottleneck_exchange_pair": bottleneck_pair,
        "trace_exchange_steps": trace_attempts,
        "trace_exchanges_total": trace_exchanges_total,
        "total_round_trips": total_round_trips,
        "per_walker_round_trips": dict(sorted(walker_round_trips.items())) if walker_round_trips else {},
        "mixing_quality": mixing_quality,
        "hrex_converged": bool(is_hrex and mixing_quality in {"good", "marginal"}),
        "recommended_lambda_insertions": recommended_insertions,
    }
