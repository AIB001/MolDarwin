"""Tests for md_harness.dispatch (gpu_lease, job_manager, subagent_runner, CLI)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from md_harness.dispatch.cli import gpu_main, job_main, subagent_main
from md_harness.dispatch.gpu_lease import (
    ENV_GPU_POOL,
    GpuLeaseError,
    GpuLeaseManager,
    parse_gpu_pool,
    probe_gpus,
)
from md_harness.dispatch.job_manager import JobManager
from md_harness.dispatch.subagent_runner import (
    MAX_RECEIPT_BYTES,
    RECEIPT_KEYS,
    RECEIPT_SCHEMA,
    SubagentRunner,
    SubagentTask,
    build_bounded_receipt,
    serialize_receipt,
    validate_receipt,
)
from md_harness.ledger.models import SubagentReceipt


def test_gpu_pool_parsing_and_zero_gpu_dry_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert parse_gpu_pool("0, 1, 2, 1") == (["0", "1", "2"], False)
    for token in ("", "none", "cpu", "dry-run", "0-gpu"):
        assert parse_gpu_pool(token) == ([], True)

    monkeypatch.setenv(ENV_GPU_POOL, "dry-run")
    probed = probe_gpus()
    assert probed["ok"] is True
    assert probed["gpu_ids"] == []
    assert probed["dry_run_mode"] is True

    mgr = GpuLeaseManager(state_dir=tmp_path / "leases")
    # Dry-run lease succeeds even with 0 GPUs.
    dry = mgr.lease(count=1, owner="dry-test", dry_run=True)
    assert dry["ok"] is True
    assert dry["lease"]["dry_run"] is True
    assert dry["lease"]["gpu_ids"] == []
    assert dry["lease"]["cuda_visible_devices"] == ""

    # Real lease fails closed when 0 GPUs exist.
    with pytest.raises(GpuLeaseError) as exc_info:
        mgr.lease(count=1, owner="real-test", dry_run=False)
    assert exc_info.value.code == "GPU_UNAVAILABLE"


def test_gpu_lease_contention_and_atomic_uniqueness(tmp_path: Path) -> None:
    mgr = GpuLeaseManager(state_dir=tmp_path / "leases", pool="0,1")

    def _try_acquire(idx: int) -> tuple[bool, list[str], str | None]:
        try:
            res = mgr.lease(count=1, owner=f"worker-{idx}")
            return True, res["lease"]["gpu_ids"], res["lease"]["lease_id"]
        except GpuLeaseError as exc:
            assert exc.code == "GPU_UNAVAILABLE"
            return False, [], None

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_try_acquire, range(6)))

    winners = [r for r in results if r[0]]
    losers = [r for r in results if not r[0]]
    assert len(winners) == 2
    assert len(losers) == 4
    assigned = [gid for _, gids, _ in winners for gid in gids]
    assert sorted(assigned) == ["0", "1"]

    # Release one GPU and verify another worker can now acquire it.
    first_lease_id = winners[0][2]
    rel = mgr.release(lease_id=first_lease_id)
    assert rel["released_count"] == 1
    next_res = mgr.lease(count=1, owner="worker-next")
    assert next_res["lease"]["gpu_ids"] == winners[0][1]

    # Clean up remaining leases.
    mgr.release(lease_id=winners[1][2])
    mgr.release(lease_id=next_res["lease"]["lease_id"])
    st = mgr.status()
    assert st["free_gpu_ids"] == ["0", "1"]
    assert st["leases"] == []


def test_gpu_lease_dead_pid_reclamation(tmp_path: Path) -> None:
    mgr = GpuLeaseManager(state_dir=tmp_path / "leases", pool="0")
    # Spawn a short-lived process, bind a lease to its PID, then wait for it to die.
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.05)"])
    try:
        leased = mgr.lease(count=1, owner="ephemeral", pid=proc.pid)
        assert leased["lease"]["gpu_ids"] == ["0"]
    finally:
        proc.wait(timeout=5)

    # Now the PID is dead; acquiring GPU 0 must automatically reclaim it.
    reacquired = mgr.lease(count=1, owner="successor")
    assert reacquired["lease"]["gpu_ids"] == ["0"]
    assert len(reacquired["reclaimed"]) == 1
    assert reacquired["reclaimed"][0]["reclaimed_reason"] == "dead_pid"
    assert reacquired["reclaimed"][0]["pid"] == proc.pid

    # Test CLI round-trip for md-gpu.
    assert gpu_main(["status", "--state-dir", str(tmp_path / "leases"), "--pool", "0", "--json"]) == 0
    assert (
        gpu_main(
            [
                "release",
                "--state-dir",
                str(tmp_path / "leases"),
                "--pool",
                "0",
                "--lease-id",
                reacquired["lease"]["lease_id"],
                "--json",
            ]
        )
        == 0
    )


def test_detached_job_lifecycle_survives_launcher_and_records_exit(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    harness_src = str(Path(__file__).resolve().parent.parent / "src")
    env = os.environ.copy()
    env["PYTHONPATH"] = harness_src

    # Launch from a separate short-lived Python process to verify detachment survives caller exit.
    launch_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "md_harness.dispatch.cli",
            "job",
            "launch",
            "--jobs-dir",
            str(jobs_dir),
            "--job-id",
            "detached-1",
            "--cwd",
            str(tmp_path),
            "--json",
            "--",
            sys.executable,
            "-c",
            "import sys, time; time.sleep(0.25); print('hello-detached'); print('err-line', file=sys.stderr)",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    launched = json.loads(launch_proc.stdout)
    assert launched["ok"] is True
    assert launched["job"]["job_id"] == "detached-1"
    assert launched["job"]["pid"] is not None
    assert launched["job"]["start_utc"].endswith("Z")

    # Wait from this process after launcher has already exited.
    mgr = JobManager(jobs_dir=jobs_dir)
    waited = mgr.wait("detached-1", timeout_s=5.0, tail_lines=10)
    assert waited["ok"] is True
    assert waited["timed_out"] is False
    assert waited["job"]["status"] == "succeeded"
    assert waited["job"]["exit_code"] == 0
    assert "hello-detached" in Path(waited["job"]["stdout_path"]).read_text(encoding="utf-8")
    assert "err-line" in Path(waited["job"]["stderr_path"]).read_text(encoding="utf-8")


def test_detached_job_kill_and_gpu_auto_release(tmp_path: Path) -> None:
    gpu_dir = tmp_path / "gpu_state"
    jobs_dir = tmp_path / "jobs"
    gpu_mgr = GpuLeaseManager(state_dir=gpu_dir, pool="0")
    lease = gpu_mgr.lease(count=1, owner="prism-md-job")["lease"]
    assert gpu_mgr.status()["free_gpu_ids"] == []

    job_mgr = JobManager(jobs_dir=jobs_dir)
    launched = job_mgr.launch(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        cwd=tmp_path,
        job_id="long-md",
        gpu_lease_id=lease["lease_id"],
        gpu_state_dir=gpu_dir,
    )
    assert launched["job"]["status"] == "running"

    # Wait timeout returns timed_out=True.
    short_wait = job_mgr.wait("long-md", timeout_s=0.1)
    assert short_wait["timed_out"] is True
    assert short_wait["ok"] is False

    # Kill terminates the job and releases the attached GPU lease.
    killed = job_mgr.kill("long-md", grace_seconds=1.0)
    assert killed["ok"] is True
    assert killed["job"]["status"] == "killed"
    assert job_mgr.status("long-md")["alive"] is False
    assert gpu_mgr.status()["free_gpu_ids"] == ["0"]

    # CLI status check.
    assert job_main(["status", "long-md", "--jobs-dir", str(jobs_dir), "--json"]) == 0


def test_subagent_parallel_script_execution_and_isolation(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runner = SubagentRunner(runs_dir=runs_dir)

    script_code = (
        "import json, os, time; "
        "time.sleep(0.25); "
        "print(json.dumps({"
        "'status': 'ok', "
        "'summary': 'ran in ' + os.getcwd(), "
        "'metrics': {'codex_home': os.environ['CODEX_HOME'], 'run_id': os.environ['MOLDARWIN_RUN_ID']}"
        "}))"
    )
    tasks = [
        SubagentTask(
            role=role,
            host="script",
            run_id=f"par-{idx}",
            command=[sys.executable, "-c", script_code],
            gpu_count=1,
            gpu_pool="dry-run",
            dry_run_gpu=True,
        )
        for idx, role in enumerate(("molorigin", "molcat", "prism"))
    ]

    t0 = time.monotonic()
    receipts = runner.run_batch(tasks, parallel=3)
    elapsed = time.monotonic() - t0

    # 3 x 0.25s tasks executed in parallel must finish well below 0.70s.
    assert elapsed < 0.70, f"Expected parallel execution (<0.70s), took {elapsed:.3f}s"
    assert len(receipts) == 3

    workspaces = set()
    codex_homes = set()
    for receipt in receipts:
        assert receipt["schema"] == RECEIPT_SCHEMA
        assert receipt["status"] == "ok"
        assert set(receipt.keys()) == set(RECEIPT_KEYS)
        assert validate_receipt(receipt) == []
        # Full compatibility with WorkspaceLedger SubagentReceipt model.
        SubagentReceipt.from_dict(receipt)
        assert Path(receipt["trace_path"]).is_file()
        codex_homes.add(receipt["metrics"]["codex_home"])
        workspaces.add(receipt["summary"])

    assert len(codex_homes) == 3
    assert len(workspaces) == 3

    collected = runner.collect()
    assert collected["ok"] is True
    assert collected["count"] == 3


def test_subagent_cli_bare_parallel_flag_and_host_profiles(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs_dir = tmp_path / "cli_runs"
    # Bare --parallel flag (without explicit integer) followed by '-- <cmd>'.
    rc = subagent_main(
        [
            "run",
            "--host",
            "script",
            "--role",
            "molcat",
            "--runs-dir",
            str(runs_dir),
            "--parallel",
            "--json",
            "--",
            sys.executable,
            "-c",
            "print('{\"status\":\"ok\",\"summary\":\"bare parallel ok\"}')",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["schema"] == RECEIPT_SCHEMA
    assert out["status"] == "ok"
    assert out["summary"] == "bare parallel ok"

    # Test codex & claude hosts using local fake binaries + profile_dir copying.
    profile_dir = tmp_path / "profile_tpl"
    profile_dir.mkdir()
    (profile_dir / "marker.txt").write_text("isolated-profile", encoding="utf-8")

    fake_bin = tmp_path / "fake_host.py"
    fake_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "print(json.dumps({\n"
        "  'status': 'ok',\n"
        "  'summary': 'host=' + ' '.join(sys.argv[1:]),\n"
        "  'metrics': {\n"
        "    'codex_marker': os.path.isfile(os.path.join(os.environ['CODEX_HOME'], 'marker.txt')),\n"
        "    'claude_marker': os.path.isfile(os.path.join(os.environ['CLAUDE_CONFIG_DIR'], 'marker.txt')),\n"
        "  }\n"
        "}))\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)

    runner = SubagentRunner(runs_dir=runs_dir)
    codex_r = runner.run_one(
        SubagentTask(
            role="molorigin",
            host="codex",
            prompt="summarize target",
            host_bin=str(fake_bin),
            profile_dir=profile_dir,
        )
    )
    assert codex_r["status"] == "ok"
    assert codex_r["metrics"]["codex_marker"] is True

    claude_r = runner.run_one(
        SubagentTask(
            role="prism",
            host="claude",
            prompt="check convergence",
            host_bin=str(fake_bin),
            profile_dir=profile_dir,
        )
    )
    assert claude_r["status"] == "ok"
    assert claude_r["metrics"]["claude_marker"] is True

    # Test codex model, reasoning_effort, and explicit codex_config propagation.
    codex_cfg = tmp_path / "intern_deepseek.config.toml"
    codex_cfg.write_text('model = "deepseek-v4.1-flash-1017"\nmodel_reasoning_effort = "high"\n', encoding="utf-8")
    fake_codex = tmp_path / "fake_codex_model.py"
    fake_codex.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "cfg_path = os.path.join(os.environ['CODEX_HOME'], 'config.toml')\n"
        "print(json.dumps({\n"
        "  'status': 'ok',\n"
        "  'summary': ' '.join(sys.argv[1:]),\n"
        "  'metrics': {\n"
        "    'has_cfg': os.path.isfile(cfg_path),\n"
        "    'argv_joined': ' '.join(sys.argv[1:]),\n"
        "  }\n"
        "}))\n",
        encoding="utf-8",
    )
    fake_codex.chmod(0o755)
    codex_m = runner.run_one(
        SubagentTask(
            role="molcat",
            host="codex",
            prompt="run triage",
            host_bin=str(fake_codex),
            model="deepseek-v4.1-flash-1017",
            reasoning_effort="high",
            codex_config=codex_cfg,
        )
    )
    assert codex_m["status"] == "ok"
    assert codex_m["metrics"]["has_cfg"] is True
    assert "-m deepseek-v4.1-flash-1017" in codex_m["summary"]
    assert 'model_reasoning_effort="high"' in codex_m["summary"]


@pytest.mark.parametrize(
    ("mode", "statuses", "expected"),
    [
        ("run", ["running"], 0),
        ("run", ["ok", "running"], 0),
        ("batch", ["running", "ok"], 0),
        ("batch", ["running", "error"], 1),
        ("run", ["partial"], 1),
        ("run", ["timeout"], 1),
    ],
)
def test_subagent_detached_launch_exit_code(
    mode: str, statuses: list[str], expected: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = tmp_path / "tasks.json"
    tasks = [
        {
            "role": "prism",
            "command": [sys.executable, "-c", f"print({json.dumps({'status': status})!r})"],
        }
        for status in statuses
    ]
    spec.write_text(json.dumps(tasks))
    rc = subagent_main([mode, "--spec", str(spec), "--runs-dir", str(tmp_path / "runs")])
    assert rc == expected
    payload = json.loads(capsys.readouterr().out)
    if "receipts" in payload:
        assert payload["ok"] is (expected == 0)
    assert [r["status"] for r in payload.get("receipts", [payload])] == statuses


def test_subagent_timeout_and_strict_3072_byte_receipt_cap(tmp_path: Path) -> None:
    runs_dir = tmp_path / "cap_runs"
    runner = SubagentRunner(runs_dir=runs_dir)

    # 1. Timeout handling.
    timeout_receipt = runner.run_one(
        SubagentTask(
            role="prism",
            host="script",
            run_id="slow-task",
            command=[sys.executable, "-c", "import time; time.sleep(10)"],
            timeout_s=0.15,
        )
    )
    assert timeout_receipt["status"] == "timeout"
    assert "wall_time_timeout" in timeout_receipt["warnings"]
    assert len(serialize_receipt(timeout_receipt)) <= MAX_RECEIPT_BYTES

    # 2. Oversized multi-byte UTF-8 output is compacted strictly <= 3072 bytes while trace keeps all.
    huge_payload_script = (
        "import json; "
        "print(json.dumps({"
        "'status': 'ok', "
        "'summary': 'molecular-screening-ΔG-μM-Å-' * 4000, "
        "'artifacts': [{'path': f'/tmp/a_{i}.sdf', 'kind': 'sdf', 'sha256': 'a'*64} for i in range(40)], "
        "'metrics': {f'k_{i}': 'v'*200 for i in range(30)}, "
        "'warnings': [f'warn_{i}_' + 'x'*150 for i in range(25)]"
        "}, ensure_ascii=False))"
    )
    big_receipt = runner.run_one(
        SubagentTask(
            role="molcat",
            host="script",
            run_id="huge-output",
            command=[sys.executable, "-c", huge_payload_script],
        )
    )
    receipt_file = runs_dir / "huge-output" / "receipt.json"
    raw_bytes = receipt_file.read_bytes()
    assert len(raw_bytes) <= MAX_RECEIPT_BYTES
    assert validate_receipt(big_receipt) == []
    assert "receipt_truncated_see_trace" in big_receipt["warnings"]
    SubagentReceipt.from_dict(big_receipt)

    # Full raw output must remain intact in trace.json.
    trace_data = json.loads(Path(big_receipt["trace_path"]).read_text(encoding="utf-8"))
    assert len(trace_data["stdout"]) > 20_000

    # Direct unit test of build_bounded_receipt with NaN metric sanitization.
    bounded = build_bounded_receipt(
        role="molcat",
        run_id="nan-test",
        status="ok",
        summary="x" * 10000,
        trace_path="/tmp/trace.json",
        metrics={"bad_float": float("nan"), "good": 42},
    )
    assert bounded["metrics"].get("bad_float") is None
    assert len(serialize_receipt(bounded)) <= MAX_RECEIPT_BYTES
    SubagentReceipt.from_dict(bounded)
