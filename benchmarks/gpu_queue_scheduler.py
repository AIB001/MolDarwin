#!/usr/bin/env python3
"""Smart 8x RTX PRO 6000 Multi-GPU Experiment Queue Scheduler for MolDarwin NMI.

Features:
  - Live `nvidia-smi` telemetry across GPUs 0..7 (prefers lowest-utilization, highest-free-VRAM cards).
  - Respects co-tenant VRAM (`--min-free-mib`) and compute load (`--max-util-pct`) automatically.
  - Supports dependency DAG (`depends_on`), per-job GPU count, resumable state (`queue_state.json`),
    and append-only event audit log (`queue_events.jsonl`).
  - Substitutes `{gpu}` / `{gpus}` placeholders in job commands and injects `CUDA_VISIBLE_DEVICES`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def query_gpus(allowed_gpus: list[int]) -> list[dict[str, int]]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows: list[dict[str, int]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        idx = int(parts[0])
        if idx not in allowed_gpus:
            continue
        rows.append(
            {
                "index": idx,
                "mem_total_mib": int(parts[1]),
                "mem_used_mib": int(parts[2]),
                "mem_free_mib": int(parts[3]),
                "util_pct": int(parts[4]),
            }
        )
    return rows


def load_jobs(queue_file: Path) -> list[dict[str, Any]]:
    raw = json.loads(queue_file.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("jobs"), list):
        return [dict(j) for j in raw["jobs"]]
    if isinstance(raw, list):
        return [dict(j) for j in raw]
    raise ValueError(f"Unsupported queue schema in {queue_file}")


def main() -> int:
    parser = argparse.ArgumentParser(description="8x RTX PRO 6000 Smart Multi-GPU Queue Scheduler")
    parser.add_argument("--queue", type=Path, required=True, help="JSON job queue file")
    parser.add_argument("--state-dir", type=Path, required=True, help="Directory for state, logs, and event JSONL")
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6, 7])
    parser.add_argument("--min-free-mib", type=int, default=20000)
    parser.add_argument("--max-util-pct", type=int, default=95)
    parser.add_argument("--max-per-gpu", type=int, default=0, help="0 = auto via MolDarwin `md-gpu plan`")
    parser.add_argument("--max-concurrent", type=int, default=0, help="0 = auto via MolDarwin `md-gpu plan`")
    parser.add_argument("--workload", choices=("md", "fep", "docking", "generic"), default="generic", help="Delegate packing & concurrency planning to MolDarwin `md-gpu plan`")
    parser.add_argument("--poll-s", type=float, default=10.0)
    parser.add_argument("--env-script", type=Path, default=Path("/data3/zx/mol-lab-vnext/env.sh"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # Delegate GPU topology & multi-slot packing autonomously to MolDarwin's own `md-gpu plan`
    if args.max_per_gpu <= 0 or args.max_concurrent <= 0:
        try:
            from md_harness.dispatch.gpu_lease import compute_execution_plan

            plan = compute_execution_plan(
                workload=args.workload,
                n_tasks=max(1, len(load_jobs(args.queue))),
                max_util_pct=args.max_util_pct,
            )
            if args.max_per_gpu <= 0:
                args.max_per_gpu = max(1, int(plan["slots_per_gpu"]))
            if args.max_concurrent <= 0:
                args.max_concurrent = max(1, int(plan["max_concurrent_jobs"]))
        except Exception:
            if args.max_per_gpu <= 0:
                args.max_per_gpu = 1
            if args.max_concurrent <= 0:
                args.max_concurrent = max(1, len(args.gpus))

    args.state_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = args.state_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.state_dir / "queue_state.json"
    events_path = args.state_dir / "queue_events.jsonl"

    jobs = load_jobs(args.queue)
    prior_state: dict[str, dict[str, Any]] = {}
    if state_path.exists():
        loaded = json.loads(state_path.read_text(encoding="utf-8"))
        for item in loaded.get("jobs", []):
            prior_state[str(item["job_id"])] = item

    status: dict[str, dict[str, Any]] = {}
    for j in jobs:
        jid = str(j["job_id"])
        prev = prior_state.get(jid)
        if prev and prev.get("state") == "succeeded":
            status[jid] = prev
        else:
            status[jid] = {
                "job_id": jid,
                "tier": j.get("tier", "unspecified"),
                "target": j.get("target", ""),
                "gpus_needed": int(j.get("gpus_needed", 1)),
                "min_free_mib": int(j.get("min_free_mib", args.min_free_mib)),
                "depends_on": list(j.get("depends_on", [])),
                "cmd": str(j["cmd"]),
                "state": "pending",
                "assigned_gpus": [],
                "pid": None,
                "returncode": None,
                "started_utc": None,
                "finished_utc": None,
            }

    running: dict[str, tuple[subprocess.Popen[Any], Any, list[int]]] = {}

    def _log_event(ev: dict[str, Any]) -> None:
        ev["utc"] = _utc_now()
        with events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(ev, sort_keys=True) + "\n")

    def _save_state() -> None:
        counts: dict[str, int] = {}
        for item in status.values():
            s = str(item["state"])
            counts[s] = counts.get(s, 0) + 1
        payload = {
            "schema": "md-gpu-queue-state/1",
            "updated_utc": _utc_now(),
            "queue_file": str(args.queue),
            "counts": counts,
            "jobs": list(status.values()),
        }
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(state_path)

    _save_state()
    _log_event({"event": "scheduler_start", "total_jobs": len(status), "gpus": args.gpus})

    while True:
        # 1. Reap completed jobs
        finished_ids: list[str] = []
        for jid, (proc, log_fh, gpus) in running.items():
            rc = proc.poll()
            if rc is not None:
                log_fh.close()
                finished_ids.append(jid)
                st = status[jid]
                st["returncode"] = rc
                st["finished_utc"] = _utc_now()
                st["state"] = "succeeded" if rc == 0 else "failed"
                _log_event({"event": "job_finished", "job_id": jid, "state": st["state"], "returncode": rc, "gpus": gpus})
        for jid in finished_ids:
            del running[jid]

        # 2. Check termination
        pending = [j for j in status.values() if j["state"] == "pending"]
        if not pending and not running:
            _save_state()
            _log_event({"event": "scheduler_done"})
            break

        # 3. Compute busy slots per GPU
        gpu_slots: dict[int, int] = {g: 0 for g in args.gpus}
        for _, _, gpus in running.values():
            for g in gpus:
                gpu_slots[g] = gpu_slots.get(g, 0) + 1

        # 4. Query live GPU telemetry and schedule ready pending jobs
        if pending and len(running) < args.max_concurrent:
            live_gpus = query_gpus(args.gpus)
            for item in pending:
                if len(running) >= args.max_concurrent:
                    break
                deps = item["depends_on"]
                if any(status.get(d, {}).get("state") == "failed" for d in deps):
                    item["state"] = "blocked_dep_failed"
                    _log_event({"event": "job_blocked", "job_id": item["job_id"], "deps": deps})
                    continue
                if not all(status.get(d, {}).get("state") == "succeeded" for d in deps):
                    continue

                need = item["gpus_needed"]
                min_free = item["min_free_mib"]
                candidates = [
                    g
                    for g in live_gpus
                    if gpu_slots.get(g["index"], 0) < args.max_per_gpu
                    and g["mem_free_mib"] >= min_free
                    and g["util_pct"] <= args.max_util_pct
                ]
                # Idle-first ranking: lowest util bucket, then most free VRAM, then lowest GPU index
                candidates.sort(key=lambda g: (gpu_slots[g["index"]], g["util_pct"] // 15, -g["mem_free_mib"], g["index"]))
                if len(candidates) < need:
                    continue

                chosen = [c["index"] for c in candidates[:need]]
                gpu_csv = ",".join(str(x) for x in chosen)
                cmd_str = item["cmd"].replace("{gpu}", str(chosen[0])).replace("{gpus}", gpu_csv)
                full_cmd = f"source {args.env_script} && {cmd_str}" if args.env_script.exists() else cmd_str

                if args.dry_run:
                    print(f"[DRY-RUN] {item['job_id']} -> GPUs {chosen}: {cmd_str}")
                    item["state"] = "succeeded"
                    item["assigned_gpus"] = chosen
                    continue

                log_file = logs_dir / f"{item['job_id']}.log"
                log_fh = log_file.open("w", encoding="utf-8")
                env = os.environ.copy()
                if need > 0:
                    env["CUDA_VISIBLE_DEVICES"] = gpu_csv
                proc = subprocess.Popen(
                    ["bash", "-lc", full_cmd],
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
                for g in chosen:
                    gpu_slots[g] = gpu_slots.get(g, 0) + 1
                item["state"] = "running"
                item["assigned_gpus"] = chosen
                item["pid"] = proc.pid
                item["started_utc"] = _utc_now()
                running[item["job_id"]] = (proc, log_fh, chosen)
                _log_event({"event": "job_started", "job_id": item["job_id"], "gpus": chosen, "pid": proc.pid})

        _save_state()
        if args.dry_run:
            break
        time.sleep(args.poll_s)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
