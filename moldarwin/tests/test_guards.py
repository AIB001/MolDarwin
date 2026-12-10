"""Comprehensive tests for Transparent Guards (`md_harness.guards`)."""

from __future__ import annotations

import json
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from md_harness.guards import (
    RequestDedupProxy,
    evaluate_pre_tool,
    evaluate_stop,
    forward_unix_rpc,
    inspect_sdf_text,
    inspect_smiles,
    is_md_or_fep_command,
    resolve_state_dir,
    serve_unix_proxy,
)
from md_harness.ledger import WorkspaceLedger

VALID_3D_H_SDF = """\
methane_3d_h
  test
3D methane with explicit hydrogens
  5  4  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.6291    0.6291    0.6291 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.6291   -0.6291    0.6291 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.6291    0.6291   -0.6291 H   0  0  0  0  0  0  0  0  0  0  0  0
    0.6291   -0.6291   -0.6291 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  1  3  1  0  0  0  0
  1  4  1  0  0  0  0
  1  5  1  0  0  0  0
M  END
$$$$
"""

FLAT_2D_H_SDF = """\
ethane_2d_h
  test
Flat 2D SDF (z == 0)
  4  3  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.5000    0.8000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
    2.0000   -0.8000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  1  3  1  0  0  0  0
  2  4  1  0  0  0  0
M  END
$$$$
"""

UNHYDROGENATED_3D_SDF = """\
propane_3d_no_h
  test
3D heavy atoms only, zero explicit H
  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2500    0.7200    0.5500 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.5000    0.0000   -0.4500 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
M  END
$$$$
"""

VALID_V3000_3D_H_SDF = """\
water_v3000
  test
V3000 3D water
  0  0  0     0  0            999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 3 2 0 0 0
M  V30 BEGIN ATOM
M  V30 1 O 0.0000 0.0000 0.1173 0
M  V30 2 H 0.0000 0.7572 -0.4692 0
M  V30 3 H 0.0000 -0.7572 -0.4692 0
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 1 1 2
M  V30 2 1 1 3
M  V30 END BOND
M  V30 END CTAB
M  END
$$$$
"""


def _run_guard_cli(
    *args: str, stdin_payload: dict[str, Any] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "md_harness.guards.cli", *args],
        input=json.dumps(stdin_payload) if stdin_payload is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# Oracle Proxy Tests
# ---------------------------------------------------------------------------


def test_request_dedup_proxy_in_flight_completed_audit_and_error_eviction(tmp_path: Path) -> None:
    audit_log = tmp_path / "reuse.jsonl"
    call_count = 0
    call_lock = threading.Lock()
    entered_upstream = threading.Event()
    release_upstream = threading.Event()

    def upstream(req: dict[str, Any]) -> dict[str, Any]:
        nonlocal call_count
        with call_lock:
            call_count += 1
            num = call_count
        if req.get("mode") == "slow":
            entered_upstream.set()
            release_upstream.wait(timeout=5.0)
        if req.get("fail_once") and num == 1:
            return {"error": "transient_failure"}
        return {
            "ok": True,
            "score": 0.91,
            "call_number": num,
            "budget_remaining": max(0, 10 - num),
        }

    proxy = RequestDedupProxy(
        upstream,
        audit_log=audit_log,
        dedup_tools=["predict_boltz", "predict_admet"],
        defaults_by_tool={"predict_boltz": {"num_samples": 10}},
    )

    # 1. Passthrough tool is never cached.
    r_pass_1 = proxy({"tool": "ping", "x": 1})
    r_pass_2 = proxy({"tool": "ping", "x": 1})
    assert r_pass_1["call_number"] != r_pass_2["call_number"]
    assert "reused" not in r_pass_2

    # 2. Overlapping in-flight identical requests join the same Future (upstream called once).
    req_a = {"tool": "predict_boltz", "smiles": "CCO", "mode": "slow"}
    req_b = {"tool": "predict_boltz", "smiles": "CCO", "mode": "slow", "num_samples": 10}

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(proxy, req_a)
        assert entered_upstream.wait(timeout=3.0)
        fut_b = pool.submit(proxy, req_b)
        time.sleep(0.05)
        release_upstream.set()
        res_a = fut_a.result(timeout=5.0)
        res_b = fut_b.result(timeout=5.0)

    assert res_a["call_number"] == res_b["call_number"]
    assert res_b["reused"] == "in_flight"
    assert "reused" not in res_a

    # 3. Completed replay hits cache without calling upstream, and tracks budget_remaining per tool!
    boltz_second = proxy({"tool": "predict_boltz", "smiles": "CCCN"})
    admet_first = proxy({"tool": "predict_admet", "smiles": "CCC"})
    replayed = proxy({"tool": "predict_boltz", "smiles": "CCO", "mode": "slow"})
    assert replayed["reused"] == "completed"
    assert replayed["call_number"] == res_a["call_number"]
    # Budget reflects the minimum remaining observed for predict_boltz specifically (independent of predict_admet).
    assert replayed["budget_remaining"] == boltz_second["budget_remaining"]
    assert replayed["budget_remaining"] < res_a["budget_remaining"]
    assert admet_first["budget_remaining"] != replayed["budget_remaining"]

    admet_replayed = proxy({"tool": "predict_admet", "smiles": "CCC"})
    assert admet_replayed["reused"] == "completed"
    assert admet_replayed["budget_remaining"] == admet_first["budget_remaining"]

    # 4. Audit log contains fresh forwarded rows (with parent_id & smiles) plus in_flight/completed reuse rows.
    audit_lines = [json.loads(line) for line in audit_log.read_text(encoding="utf-8").splitlines()]
    assert [row["reuse"] for row in audit_lines] == [
        "fresh",
        "in_flight",
        "fresh",
        "fresh",
        "completed",
        "completed",
    ]
    assert audit_lines[0]["smiles"] == "CCO"
    assert audit_lines[0]["parent_id"].startswith("cand_")
    reused_rows = [row for row in audit_lines if row["reuse"] in ("in_flight", "completed")]
    assert [row["reuse"] for row in reused_rows] == ["in_flight", "completed", "completed"]
    assert [row["tool"] for row in reused_rows] == ["predict_boltz", "predict_boltz", "predict_admet"]

    # 5. Error response is NOT cached, so retry hits upstream and succeeds.
    call_count = 0
    err_proxy = RequestDedupProxy(upstream, dedup_tools=["predict_admet"])
    r1 = err_proxy({"tool": "predict_admet", "smiles": "CCN", "fail_once": True})
    assert "error" in r1
    r2 = err_proxy({"tool": "predict_admet", "smiles": "CCN", "fail_once": True})
    assert r2.get("ok") is True
    assert r2["call_number"] == 2
    assert "reused" not in r2

    # 6. Raised exception is propagated and evicted so subsequent retry succeeds.
    attempts = 0

    def flaky_upstream(_req: dict[str, Any]) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("boom")
        return {"ok": True, "attempt": attempts}

    flaky_proxy = RequestDedupProxy(flaky_upstream)
    with pytest.raises(RuntimeError, match="boom"):
        flaky_proxy({"tool": "predict_boltz", "smiles": "CC"})
    recovered = flaky_proxy({"tool": "predict_boltz", "smiles": "CC"})
    assert recovered == {"ok": True, "attempt": 2}


def test_serve_unix_proxy_and_cli_over_real_unix_sockets() -> None:
    # Keep Unix socket paths short to stay well within macOS 104-byte AF_UNIX path limit.
    with tempfile.TemporaryDirectory(prefix="mdpx_") as short_dir:
        base = Path(short_dir)
        upstream_sock = base / "up.sock"
        proxy_sock = base / "px.sock"
        audit_log = base / "audit.jsonl"

        upstream_calls = 0
        calls_lock = threading.Lock()

        class _MockUpstream(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                nonlocal upstream_calls
                req = json.loads(self.rfile.read().decode("utf-8"))
                with calls_lock:
                    upstream_calls += 1
                    num = upstream_calls
                resp = {
                    "ok": True,
                    "echo": req.get("smiles"),
                    "call_number": num,
                    "budget_remaining": 5 - num,
                }
                self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))

        class _UpServer(socketserver.ThreadingUnixStreamServer):
            daemon_threads = True

        with _UpServer(str(upstream_sock), _MockUpstream) as up_srv:
            up_thread = threading.Thread(target=up_srv.serve_forever, daemon=True)
            up_thread.start()
            try:
                with serve_unix_proxy(
                    proxy_sock,
                    upstream_sock,
                    audit_log=audit_log,
                    dedup_tools=["predict_boltz"],
                    min_params_by_tool={"predict_boltz": {"num_samples": 10}},
                ) as proxy:
                    first = forward_unix_rpc(proxy_sock, {"tool": "predict_boltz", "smiles": "CCO", "num_samples": 4})
                    second = forward_unix_rpc(proxy_sock, {"tool": "predict_boltz", "smiles": "CCO", "num_samples": 10})
                    assert first["call_number"] == 1
                    assert second["call_number"] == 1
                    assert second["reused"] == "completed"
                    assert proxy.stats()["forwarded"] == 1
                    assert proxy.stats()["reused_completed"] == 1
                assert not proxy_sock.exists()

                # Also verify `md-oracle-proxy serve` + `send` CLI lifecycle.
                cli_sock = base / "cli.sock"
                pid_file = base / "cli.pid"
                ready_file = base / "cli.ready"
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "md_harness.guards.oracle_proxy",
                        "serve",
                        "--listen",
                        str(cli_sock),
                        "--upstream",
                        str(upstream_sock),
                        "--dedup-tools",
                        "predict_admet",
                        "--pid-file",
                        str(pid_file),
                        "--ready-file",
                        str(ready_file),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                try:
                    deadline = time.time() + 5.0
                    while not ready_file.exists() and time.time() < deadline:
                        time.sleep(0.05)
                    assert ready_file.is_file()
                    assert pid_file.is_file()

                    payload_str = json.dumps({"tool": "predict_admet", "smiles": "CCC"})
                    s1 = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "md_harness.guards.oracle_proxy",
                            "send",
                            "--socket",
                            str(cli_sock),
                            "--payload",
                            payload_str,
                        ],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    s2 = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "md_harness.guards.oracle_proxy",
                            "send",
                            "--socket",
                            str(cli_sock),
                            "--payload",
                            payload_str,
                        ],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    j1 = json.loads(s1.stdout)
                    j2 = json.loads(s2.stdout)
                    assert j1["call_number"] == j2["call_number"]
                    assert j2["reused"] == "completed"
                finally:
                    proc.send_signal(signal.SIGTERM)
                    proc.wait(timeout=5.0)
                assert not cli_sock.exists()
            finally:
                up_srv.shutdown()
                up_thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# PreToolUse Preflight Guard Tests
# ---------------------------------------------------------------------------


def test_sdf_and_smiles_inspectors_cover_v2000_v3000_flat_2d_and_no_h() -> None:
    insp_ok = inspect_sdf_text(VALID_3D_H_SDF)
    assert insp_ok.ok is True
    assert insp_ok.has_explicit_hydrogens is True
    assert insp_ok.is_flat_2d is False
    assert insp_ok.explicit_h_count == 4

    insp_v3 = inspect_sdf_text(VALID_V3000_3D_H_SDF)
    assert insp_v3.ok is True
    assert insp_v3.has_explicit_hydrogens is True
    assert insp_v3.is_flat_2d is False

    insp_2d = inspect_sdf_text(FLAT_2D_H_SDF)
    assert insp_2d.ok is True
    assert insp_2d.is_flat_2d is True
    assert insp_2d.z_range == 0.0

    insp_no_h = inspect_sdf_text(UNHYDROGENATED_3D_SDF)
    assert insp_no_h.ok is True
    assert insp_no_h.has_explicit_hydrogens is False
    assert insp_no_h.is_flat_2d is False

    # Multi-record SDF where second record is flat 2D flags is_flat_2d=True.
    insp_multi = inspect_sdf_text(VALID_3D_H_SDF + "\n" + FLAT_2D_H_SDF)
    assert insp_multi.ok is True
    assert insp_multi.record_count == 2
    assert insp_multi.is_flat_2d is True

    assert inspect_sdf_text("").ok is False
    assert inspect_sdf_text("not an sdf\n").ok is False

    assert inspect_smiles("CC(=O)Oc1ccccc1C(=O)O")[0] is True
    assert inspect_smiles("")[0] is False
    assert inspect_smiles("C(C")[0] is False
    assert inspect_smiles("CC[")[0] is False
    assert inspect_smiles("12345")[0] is False


def test_preflight_blocks_objective_defects_and_never_nags(tmp_path: Path) -> None:
    valid_sdf = tmp_path / "valid_3d_h.sdf"
    flat_sdf = tmp_path / "flat_2d.sdf"
    no_h_sdf = tmp_path / "no_h_3d.sdf"
    empty_sdf = tmp_path / "empty.sdf"
    valid_sdf.write_text(VALID_3D_H_SDF, encoding="utf-8")
    flat_sdf.write_text(FLAT_2D_H_SDF, encoding="utf-8")
    no_h_sdf.write_text(UNHYDROGENATED_3D_SDF, encoding="utf-8")
    empty_sdf.write_text("", encoding="utf-8")

    # 1. Flat 2D SDF to MD/FEP -> BLOCK.
    d_flat = evaluate_pre_tool(
        {"tool_name": "Bash", "tool_input": {"command": f"prism fep --ligand {flat_sdf}"}},
        workspace=tmp_path,
    )
    assert not d_flat.allowed
    assert {d.code for d in d_flat.defects} == {"FLAT_2D_SDF_FOR_MD_FEP"}

    # 2. Unhydrogenated 3D SDF to MD/FEP -> BLOCK.
    d_noh = evaluate_pre_tool(
        {"tool_name": "Bash", "tool_input": {"command": f"gmx grompp -c {no_h_sdf}"}},
        workspace=tmp_path,
    )
    assert not d_noh.allowed
    assert {d.code for d in d_noh.defects} == {"UNHYDROGENATED_SDF_FOR_MD_FEP"}

    # 3. Valid 3D + H SDF to MD/FEP -> ALLOW.
    d_good = evaluate_pre_tool(
        {"tool_name": "Bash", "tool_input": {"command": f"prism fep --ligand {valid_sdf}"}},
        workspace=tmp_path,
    )
    assert d_good.allowed
    assert d_good.reason == ""

    # 4. Syntactically valid 2D SDF to non-MD/FEP command -> ALLOW (no workflow nagging).
    assert not is_md_or_fep_command(f"md-chem profile --sdf {flat_sdf}")
    assert not is_md_or_fep_command(f"python3 -m md_harness.ledger.cli attach-artifact --path {flat_sdf}")
    d_2d_ok = evaluate_pre_tool(
        {"tool_name": "Bash", "tool_input": {"command": f"md-chem profile --sdf {flat_sdf}"}},
        workspace=tmp_path,
    )
    assert d_2d_ok.allowed

    # Output flags pointing to an existing 2D SDF are not treated as MD input.
    d_out_flag = evaluate_pre_tool(
        {"tool_name": "Bash", "tool_input": {"command": f"gmx trjconv -o {flat_sdf}"}},
        workspace=tmp_path,
    )
    assert d_out_flag.allowed

    # 5. Empty SDF or malformed SMILES -> BLOCK even for non-MD commands.
    d_empty = evaluate_pre_tool(
        {"tool_name": "Bash", "tool_input": {"command": f"md-chem profile --sdf {empty_sdf}"}},
        workspace=tmp_path,
    )
    assert not d_empty.allowed
    assert d_empty.defects[0].code == "EMPTY_MOLECULE_INPUT"

    d_bad_smi = evaluate_pre_tool(
        {"tool_name": "Bash", "tool_input": {"command": "tool --smiles 'C((('"}},
        workspace=tmp_path,
    )
    assert not d_bad_smi.allowed
    assert d_bad_smi.defects[0].code == "MALFORMED_MOLECULE_INPUT"

    # 6. Spend without authorization & budget exhaustion -> BLOCK.
    d_unauth = evaluate_pre_tool(
        {
            "tool_name": "oracle_call",
            "is_spend": True,
            "requires_authorization": True,
            "spend_authorized": False,
        },
        workspace=tmp_path,
    )
    assert not d_unauth.allowed
    assert {d.code for d in d_unauth.defects} == {"SPEND_WITHOUT_AUTHORIZATION"}

    d_exhausted = evaluate_pre_tool(
        {
            "tool_name": "oracle_call",
            "is_spend": True,
            "spend_authorized": True,
            "budget": {"remaining": 0},
            "estimated_cost": 1,
        },
        workspace=tmp_path,
    )
    assert not d_exhausted.allowed
    assert {d.code for d in d_exhausted.defects} == {"BUDGET_EXHAUSTED"}

    d_ok_spend = evaluate_pre_tool(
        {
            "tool_name": "oracle_call",
            "is_spend": True,
            "spend_authorized": True,
            "budget": {"remaining": 5},
            "estimated_cost": 1,
        },
        workspace=tmp_path,
    )
    assert d_ok_spend.allowed


# ---------------------------------------------------------------------------
# Stop Gate Delivery Audit Tests
# ---------------------------------------------------------------------------


def test_stop_gate_checks_deliverable_constraints_unmeasured_and_max_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    ext_state_dir = tmp_path / "external_guard_state"

    # 1. Missing deliverable -> blocks up to max_blocks=2, then allows on 3rd attempt.
    missing_payload = {
        "session_id": "sess_missing",
        "deliverable": str(ws / "final.sdf"),
    }
    r1 = evaluate_stop(missing_payload, workspace=ws, state_dir=ext_state_dir)
    assert not r1.allowed
    assert r1.defects[0].code == "MISSING_DELIVERABLE"
    assert r1.extra["block_count"] == 1
    assert not Path(r1.extra["state_path"]).resolve().is_relative_to(ws.resolve())

    r2 = evaluate_stop(missing_payload, workspace=ws, state_dir=ext_state_dir)
    assert not r2.allowed
    assert r2.extra["block_count"] == 2

    r3 = evaluate_stop(missing_payload, workspace=ws, state_dir=ext_state_dir)
    assert r3.allowed
    assert r3.extra["limit_reached"] is True
    assert r3.extra["block_count"] == 2

    # 2. Default state dir stays strictly outside workspace even when TMPDIR points inside workspace!
    monkeypatch.delenv("MD_GUARD_STATE_DIR", raising=False)
    monkeypatch.delenv("MOLDARWIN_GUARD_STATE_DIR", raising=False)
    monkeypatch.setenv("TMPDIR", str(ws))
    resolved_dir = resolve_state_dir(workspace=ws)
    assert not resolved_dir.resolve().is_relative_to(ws.resolve())

    # 3. Violated hard constraint via WorkspaceLedger -> BLOCK.
    deliv_json = ws / "solution.json"
    ledger = WorkspaceLedger.for_workspace(ws)
    cand = ledger.add_candidate("CCO", source="lead")
    ledger.record_measurement(cand.parent_id, "mw", 620.0, "measured_here", "calc")
    deliv_json.write_text(json.dumps({"parent_id": cand.parent_id, "smiles": "CCO"}), encoding="utf-8")

    r_viol = evaluate_stop(
        {
            "session_id": "sess_hard",
            "deliverable": str(deliv_json),
            "hard_constraints": [{"endpoint": "mw", "op": "le", "threshold": 500.0}],
        },
        workspace=ws,
        state_dir=ext_state_dir,
    )
    assert not r_viol.allowed
    assert {d.code for d in r_viol.defects} == {"HARD_CONSTRAINT_VIOLATED"}

    # 4. Unmeasured required property: blocks ONLY when BOTH budget > 0 and time > 0 remain.
    base_unmeas = {
        "deliverable": str(deliv_json),
        "required_properties": ["herg"],
        "measurements": {"mw": 350.0},
        "hard_constraints": [{"endpoint": "mw", "op": "le", "threshold": 500.0}],
    }
    r_both_remain = evaluate_stop(
        {**base_unmeas, "session_id": "sess_unm1", "budget_remaining": 2, "time_remaining_s": 90},
        workspace=ws,
        state_dir=ext_state_dir,
    )
    assert not r_both_remain.allowed
    assert {d.code for d in r_both_remain.defects} == {"UNMEASURED_REQUIRED_PROPERTY"}

    # Budget exhausted -> ALLOW.
    r_no_budget = evaluate_stop(
        {**base_unmeas, "session_id": "sess_unm2", "budget_remaining": 0, "time_remaining_s": 90},
        workspace=ws,
        state_dir=ext_state_dir,
    )
    assert r_no_budget.allowed

    # Time exhausted -> ALLOW.
    r_no_time = evaluate_stop(
        {**base_unmeas, "session_id": "sess_unm3", "budget_remaining": 2, "time_remaining_s": 0},
        workspace=ws,
        state_dir=ext_state_dir,
    )
    assert r_no_time.allowed

    # Per-property budget bucket exhausted -> ALLOW even when another bucket has budget.
    r_bucket_zero = evaluate_stop(
        {
            **base_unmeas,
            "session_id": "sess_unm4",
            "budget_remaining": {"admet": 0, "structure": 4},
            "property_budget_map": {"herg": "admet"},
            "time_remaining_s": 90,
        },
        workspace=ws,
        state_dir=ext_state_dir,
    )
    assert r_bucket_zero.allowed

    # Empty and malformed deliverables -> BLOCK.
    empty_deliv = ws / "empty_deliv.json"
    empty_deliv.write_text("", encoding="utf-8")
    r_empty = evaluate_stop(
        {"session_id": "sess_empty", "deliverable": str(empty_deliv)},
        workspace=ws,
        state_dir=ext_state_dir,
    )
    assert not r_empty.allowed
    assert {d.code for d in r_empty.defects} == {"EMPTY_DELIVERABLE"}

    bad_json = ws / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    r_bad_json = evaluate_stop(
        {"session_id": "sess_bad_json", "deliverable": str(bad_json)},
        workspace=ws,
        state_dir=ext_state_dir,
    )
    assert not r_bad_json.allowed
    assert {d.code for d in r_bad_json.defects} == {"MALFORMED_DELIVERABLE"}

    # All satisfied -> ALLOW.
    r_clean = evaluate_stop(
        {
            "session_id": "sess_clean",
            "deliverable": str(deliv_json),
            "required_properties": ["herg"],
            "measurements": {"mw": 350.0, "herg": 0.1},
            "hard_constraints": [
                {"endpoint": "mw", "op": "le", "threshold": 500.0},
                {"endpoint": "herg", "op": "le", "threshold": 0.5},
            ],
            "budget_remaining": 2,
            "time_remaining_s": 90,
        },
        workspace=ws,
        state_dir=ext_state_dir,
    )
    assert r_clean.allowed
    assert r_clean.reason == ""


def test_md_guard_cli_stdin_stdout_and_hooks_manifest(tmp_path: Path) -> None:
    flat_sdf = tmp_path / "flat.sdf"
    flat_sdf.write_text(FLAT_2D_H_SDF, encoding="utf-8")

    p_pre = _run_guard_cli(
        "pre-tool",
        "--workspace",
        str(tmp_path),
        stdin_payload={"tool_name": "Bash", "tool_input": {"command": f"openmm run_md {flat_sdf}"}},
    )
    assert p_pre.returncode == 0
    out_pre = json.loads(p_pre.stdout)
    assert out_pre["decision"] == "block"
    assert out_pre["hookSpecificOutput"]["permissionDecision"] == "deny"

    p_sdf = _run_guard_cli("check-sdf", str(flat_sdf), "--require-3d", "--require-h", "--json")
    assert p_sdf.returncode == 1
    assert json.loads(p_sdf.stdout)["is_flat_2d"] is True

    state_dir = tmp_path / "ext_state"
    ws = tmp_path / "ws"
    ws.mkdir()
    p_stop = _run_guard_cli(
        "stop",
        "--workspace",
        str(ws),
        "--state-dir",
        str(state_dir),
        "--deliverable",
        str(ws / "missing.json"),
        stdin_payload={"session_id": "cli_sess"},
    )
    assert p_stop.returncode == 0
    out_stop = json.loads(p_stop.stdout)
    assert out_stop["decision"] == "block"
    assert out_stop["block_count"] == 1

    # Verify hooks manifest has PreToolUse and Stop ONLY (no PostToolUse nagging).
    p_hooks = _run_guard_cli("print-hooks")
    assert p_hooks.returncode == 0
    hooks = json.loads(p_hooks.stdout)["hooks"]
    assert set(hooks.keys()) == {"PreToolUse", "Stop"}
    assert "PostToolUse" not in hooks


def test_md_guard_codex_wire_format_and_smi_py_csv_deliverables(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "ext_state"

    # Codex wire format on ALLOW must emit exact empty JSON object `{}` (Codex 0.172.0 serde compliance).
    p_pre_allow = _run_guard_cli(
        "pre-tool",
        "--wire-format",
        "codex",
        "--workspace",
        str(ws),
        stdin_payload={"tool_name": "Bash", "tool_input": {"command": "echo hello"}},
    )
    assert p_pre_allow.returncode == 0
    assert json.loads(p_pre_allow.stdout) == {}

    # Codex wire format on PreToolUse BLOCK emits ONLY hookSpecificOutput (no top-level unsupported decision).
    p_pre_block = _run_guard_cli(
        "pre-tool",
        "--wire-format",
        "codex",
        "--workspace",
        str(ws),
        stdin_payload={"tool_name": "Bash", "tool_input": {"command": "tool --smiles 'C((('"}},
    )
    assert p_pre_block.returncode == 0
    pre_obj = json.loads(p_pre_block.stdout)
    assert set(pre_obj.keys()) == {"hookSpecificOutput"}
    assert pre_obj["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert pre_obj["hookSpecificOutput"]["permissionDecisionReason"]

    # Bad .smi deliverable -> Stop blocks with exact {"decision": "block", "reason": ...}.
    bad_smi = ws / "solution.smi"
    bad_smi.write_text("C(((bad\n", encoding="utf-8")
    p_stop_block = _run_guard_cli(
        "stop",
        "--wire-format",
        "codex",
        "--workspace",
        str(ws),
        "--state-dir",
        str(state_dir),
        "--deliverable",
        "solution.smi",
        stdin_payload={"session_id": "codex_wire_1"},
    )
    assert p_stop_block.returncode == 0
    stop_obj = json.loads(p_stop_block.stdout)
    assert set(stop_obj.keys()) == {"decision", "reason"}
    assert stop_obj["decision"] == "block"

    # Good .smi deliverable -> Stop allows with exact `{}`.
    bad_smi.write_text("CC(=O)Oc1ccccc1C(=O)O\n", encoding="utf-8")
    p_stop_allow = _run_guard_cli(
        "stop",
        "--wire-format",
        "codex",
        "--workspace",
        str(ws),
        "--state-dir",
        str(state_dir),
        "--deliverable",
        "solution.smi",
        stdin_payload={"session_id": "codex_wire_2"},
    )
    assert p_stop_allow.returncode == 0
    assert json.loads(p_stop_allow.stdout) == {}

    # Syntax-error .py deliverable -> Stop blocks.
    bad_py = ws / "solution.py"
    bad_py.write_text("def broken(:\n    pass\n", encoding="utf-8")
    p_py_block = _run_guard_cli(
        "stop",
        "--wire-format",
        "codex",
        "--workspace",
        str(ws),
        "--state-dir",
        str(state_dir),
        "--deliverable",
        "solution.py",
        stdin_payload={"session_id": "codex_wire_3"},
    )
    assert p_py_block.returncode == 0
    assert json.loads(p_py_block.stdout)["decision"] == "block"


def test_reversibility_classification_and_zero_trust_exfiltration_and_copyleft(tmp_path: Path) -> None:
    from md_harness.guards.preflight import REVERSIBILITY_CLASSES, classify_action_reversibility

    assert REVERSIBILITY_CLASSES == ("R0", "R1", "R2", "R3", "R4")

    r0 = classify_action_reversibility(
        {}, "Bash", {"command": "md-pocket cavity --pdb rec.pdb"}, "md-pocket cavity --pdb rec.pdb", {}
    )
    assert r0["reversibility_class"] == "R0"

    r1 = classify_action_reversibility(
        {}, "Bash", {"command": "md-fragment screen --pdb rec.pdb"}, "md-fragment screen --pdb rec.pdb", {}
    )
    assert r1["reversibility_class"] == "R1"

    r2 = classify_action_reversibility(
        {"is_spend": True}, "Bash", {"command": "molorigin source-sdf hits.sdf"}, "molorigin source-sdf hits.sdf", {}
    )
    assert r2["reversibility_class"] == "R2"

    r3 = classify_action_reversibility(
        {}, "Bash", {"command": "gmx mdrun -deffnm prod"}, "gmx mdrun -deffnm prod", {}
    )
    assert r3["reversibility_class"] == "R3"

    r4 = classify_action_reversibility(
        {},
        "Bash",
        {"command": "prism -pf prot.pdb -lf lig.sdf -lff cgenff"},
        "prism -pf prot.pdb -lf lig.sdf -lff cgenff",
        {},
    )
    assert r4["reversibility_class"] == "R4"
    assert "cgenff" in r4["external_endpoints"]

    # Confidential mode hard-blocks R4 external forcefield server upload without authorization.
    dec_exfil = evaluate_pre_tool(
        {"tool_name": "Bash", "tool_input": {"command": "prism -pf prot.pdb -lf lig.sdf -lff swissparam"}},
        workspace=tmp_path,
        policy={"confidential_mode": True},
    )
    assert not dec_exfil.allowed
    assert any(d.code == "CONFIDENTIAL_STRUCTURE_EXFILTRATION" for d in dec_exfil.defects)
    assert dec_exfil.extra.get("reversibility_class") == "R4"

    # Explicit authorization token permits the call.
    dec_exfil_ok = evaluate_pre_tool(
        {
            "tool_name": "Bash",
            "tool_input": {
                "command": "prism -pf prot.pdb -lf lig.sdf -lff swissparam",
                "external_upload_authorized": True,
            },
        },
        workspace=tmp_path,
        policy={"confidential_mode": True},
    )
    assert dec_exfil_ok.allowed

    # Block unapproved copyleft backend (gnina / --allow-copyleft).
    dec_gpl = evaluate_pre_tool(
        {"tool_name": "Bash", "tool_input": {"command": "molcat screen --allow-copyleft --config c.json"}},
        workspace=tmp_path,
        policy={"block_copyleft": True},
    )
    assert not dec_gpl.allowed
    assert any(d.code == "UNAPPROVED_COPYLEFT_BACKEND" for d in dec_gpl.defects)


def test_stop_gate_evidence_first_rejects_unverified_inline_claims_and_retired_records(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws_sauron"
    ws.mkdir()
    state_dir = tmp_path / "guard_state_sauron"
    ledger = WorkspaceLedger.for_workspace(ws)
    ledger.init()
    cand = ledger.add_candidate("CCO", "designer")

    # Deliverable self-reports a fake measurement without backing in WorkspaceLedger.
    deliv = ws / "result.json"
    deliv.write_text(
        json.dumps({"parent_id": cand.parent_id, "measurements": {"solubility": -2.0}}),
        encoding="utf-8",
    )

    dec_fake = evaluate_stop(
        {"session_id": "sauron_1", "parent_id": cand.parent_id},
        workspace=ws,
        state_dir=state_dir,
        spec={
            "deliverable": "result.json",
            "require_measured_here": True,
            "evidence_first": True,
            "hard_constraints": [{"endpoint": "solubility", "op": ">=", "threshold": -3.0}],
        },
    )
    assert not dec_fake.allowed
    assert any(d.code == "UNVERIFIED_SELF_REPORTED_MEASUREMENT" for d in dec_fake.defects)

    # Record a real measurement on premise v1, then retire premise v1 -> Stop gate must NOT use retired value!
    ledger.record_measurement(
        cand.parent_id,
        "solubility",
        -2.0,
        "measured_here",
        "assay",
        premise_scope={"assay_version": "v1"},
    )
    ledger.retire_premise("assay_version", "v1", reason="protocol_superseded")
    deliv.write_text(json.dumps({"parent_id": cand.parent_id}), encoding="utf-8")

    dec_retired = evaluate_stop(
        {"session_id": "sauron_2", "parent_id": cand.parent_id},
        workspace=ws,
        state_dir=state_dir,
        spec={
            "deliverable": "result.json",
            "require_measured_here": True,
            "evidence_first": True,
            "required_properties": ["solubility"],
            "budget_remaining": 5,
            "time_remaining_s": 300,
        },
    )
    assert not dec_retired.allowed
    assert any(d.code == "UNMEASURED_REQUIRED_PROPERTY" for d in dec_retired.defects)

    # Record active v2 measurement passing constraint -> Stop gate allows cleanly!
    ledger.record_measurement(
        cand.parent_id,
        "solubility",
        -1.5,
        "measured_here",
        "assay",
        premise_scope={"assay_version": "v2"},
    )
    dec_ok = evaluate_stop(
        {"session_id": "sauron_3", "parent_id": cand.parent_id},
        workspace=ws,
        state_dir=state_dir,
        spec={
            "deliverable": "result.json",
            "require_measured_here": True,
            "evidence_first": True,
            "required_properties": ["solubility"],
            "hard_constraints": [{"endpoint": "solubility", "op": ">=", "threshold": -3.0}],
            "budget_remaining": 5,
            "time_remaining_s": 300,
        },
    )
    assert dec_ok.allowed


def test_oracle_proxy_zero_tax_ledger_commits_premise_scope_and_io_resilience(
    tmp_path: Path,
) -> None:
    from md_harness.ledger.models import derive_parent_id

    ledger_dir = tmp_path / "ledger"
    audit_log = tmp_path / "proxy_audit.jsonl"

    def upstream(req: dict[str, Any]) -> dict[str, Any]:
        if req["tool"] == "predict_admet":
            return {
                "ok": True,
                "cyp3a4": 0.52,
                "herg": 0.71,
                "ames_clean": True,
                "notes": "non-numeric ignored",
                "call_number": 1,
                "budget_remaining": 14,
            }
        return {
            "ok": True,
            "binding_probability": 0.89,
            "affinity_pred_value": -0.82,
            "cif_dir": "boltz_results/call_1",
            "call_number": 2,
            "budget_remaining": 7,
        }

    proxy = RequestDedupProxy(
        upstream,
        audit_log=audit_log,
        ledger_dir=ledger_dir,
        premise_scope={"campaign": "loop1"},
        dedup_tools=("predict_admet", "predict_boltz"),
    )

    smi = "CC(=O)Nc1ccc(O)cc1"
    expected_pid = derive_parent_id(smi)
    r_admet = proxy({"tool": "predict_admet", "smiles": smi})
    assert r_admet["ok"] is True
    # Replay should NOT duplicate ledger commits
    r_admet_replay = proxy({"tool": "predict_admet", "smiles": smi})
    assert r_admet_replay["reused"] == "completed"
    # Second distinct tool on same SMILES reuses candidate idempotently without conflict
    r_boltz = proxy({"tool": "predict_boltz", "ligand_smiles": smi})
    assert r_boltz["ok"] is True

    assert proxy.stats()["ledger_commits"] == 2
    assert proxy.stats()["ledger_errors"] == 0

    ledger = WorkspaceLedger(ledger_dir)
    cands = ledger.list_candidates(unique=True)
    assert len(cands) == 1
    assert cands[0].parent_id == expected_pid
    assert cands[0].smiles == smi

    meas = {m.endpoint: m for m in ledger.list_measurements(parent_id=expected_pid, view="active")}
    assert set(meas.keys()) == {
        "cyp3a4",
        "herg",
        "ames_clean",
        "binding_probability",
        "affinity_pred_value",
    }
    assert meas["cyp3a4"].value == 0.52
    assert meas["cyp3a4"].evidence_class == "measured_here"
    assert meas["cyp3a4"].source == "oracle:predict_admet"
    assert meas["cyp3a4"].premise_scope == {"tool": "predict_admet", "campaign": "loop1"}
    assert meas["ames_clean"].value is True
    assert "budget_remaining" not in meas
    assert "call_number" not in meas
    assert "ok" not in meas

    # Ledger I/O error (e.g. ledger_dir pointing to a regular file) never crashes RPC response!
    bad_file_path = tmp_path / "not_a_dir"
    bad_file_path.write_text("blocker", encoding="utf-8")
    resilient_proxy = RequestDedupProxy(upstream, ledger_dir=bad_file_path)
    resp = resilient_proxy({"tool": "predict_admet", "smiles": "CCO"})
    assert resp["ok"] is True
    assert resilient_proxy.stats()["ledger_errors"] == 1


def test_preflight_blocks_harness_source_inspection_and_allows_cli_execution(
    tmp_path: Path,
) -> None:
    blocked_cmds = [
        "sed -n '1,120p' /opt/md_harness/src/md_harness/instruments/chem.py",
        "cat /opt/md_harness/adapters/smdd/parse_brief.py",
        "grep -rn 'scorecard' /opt/md_harness/src/",
        "rg 'VETO_GATE' /opt/md_harness",
        "ls -la /opt/md_harness/src",
        "find /opt/md_harness -name '*.py'",
        "python3 -c \"print(open('/opt/md_harness/src/md_harness/verifier/gsr.py').read())\"",
    ]
    for cmd in blocked_cmds:
        dec = evaluate_pre_tool(
            {"tool_name": "Bash", "tool_input": {"command": cmd}},
            workspace=tmp_path,
        )
        assert not dec.allowed, f"Expected block for: {cmd}"
        assert any(d.code == "HARNESS_SOURCE_INSPECTION_BLOCKED" for d in dec.defects)
        assert "run '<tool> --help' instead of reading /opt/md_harness source code" in dec.reason

    allowed_cmds = [
        "/usr/local/bin/md-chem --help",
        "md-verifier --help",
        "/opt/conda/bin/python /opt/md_smdd_entrypoint.py --container-entrypoint 443 codex",
        "PYTHONPATH=/opt/md_harness/src:/opt/md_harness md-chem profile --smiles CCO",
        "cat .md_harness/scorecard_rules.json",
        "cat /workspace/.md_harness/task_contract.json",
    ]
    for cmd in allowed_cmds:
        dec_ok = evaluate_pre_tool(
            {"tool_name": "Bash", "tool_input": {"command": cmd}},
            workspace=tmp_path,
        )
        assert dec_ok.allowed, f"Expected allow for: {cmd} (got {dec_ok.reason})"

    # Policy override disables source-inspection block when explicitly configured.
    dec_override = evaluate_pre_tool(
        {
            "tool_name": "Bash",
            "tool_input": {"command": "cat /opt/md_harness/src/md_harness/__init__.py"},
        },
        workspace=tmp_path,
        policy={"block_harness_source_inspection": False},
    )
    assert dec_override.allowed


def test_stop_gate_auto_discovers_gsr_scorecard_smi_ledger_and_arbiter_counterexamples(
    tmp_path: Path,
) -> None:
    from md_harness.verifier.gsr import compile_gsr_graph

    ws = tmp_path / "ws_auto"
    md_dir = ws / ".md_harness"
    md_dir.mkdir(parents=True)
    state_dir = tmp_path / "state_auto"

    scorecard_rules = {
        "optimize": [
            {
                "property": "cyp3a4",
                "direction": "decrease",
                "baseline": 0.6862,
                "delta": 0.1,
                "op": "<=",
                "target": 0.5862,
            }
        ],
        "hold": [
            {
                "property": "herg",
                "baseline": 0.7627,
                "tolerance": 0.1,
                "mode": "increase",
                "op": "<=",
                "max": 0.8627,
            }
        ],
        "hard": [{"property": "mw", "op": "<", "value": 600.0}],
    }
    (md_dir / "scorecard_rules.json").write_text(
        json.dumps(scorecard_rules, indent=2), encoding="utf-8"
    )
    eval_graph = compile_gsr_graph(
        {
            "rubric_id": "test_004_rubric",
            "nodes": [
                {"id": "hard_mw", "kind": "VETO_GATE", "metric": "mw", "op": "<", "threshold": 600.0},
                {"id": "hold_herg", "kind": "VETO_GATE", "metric": "herg", "op": "<=", "threshold": 0.8627},
                {"id": "opt_cyp3a4", "kind": "VETO_GATE", "metric": "cyp3a4", "op": "<=", "threshold": 0.5862},
                {
                    "id": "pareto_objectives",
                    "kind": "PARETO_REDUCE",
                    "reducer": "lcb_worst_margin",
                    "depends_on": ["opt_cyp3a4"],
                    "inputs": [
                        {
                            "metric": "cyp3a4",
                            "direction": "lower_is_better",
                            "target": 0.5862,
                            "scale": 0.1,
                        }
                    ],
                },
            ],
            "output_node": "pareto_objectives",
        }
    )
    (md_dir / "eval_graph.json").write_text(json.dumps(eval_graph, indent=2), encoding="utf-8")

    # Zero-tax proxy commits measurements for bad candidate SMILES and good candidate SMILES
    bad_smi = "CCN(CC)CC"
    good_smi = "COc1ccc(C(=O)N)cc1"

    def mock_oracle(req: dict[str, Any]) -> dict[str, Any]:
        if req["smiles"] == bad_smi:
            return {"ok": True, "cyp3a4": 0.64, "herg": 0.74, "call_number": 1, "budget_remaining": 14}
        return {"ok": True, "cyp3a4": 0.51, "herg": 0.72, "call_number": 2, "budget_remaining": 13}

    proxy = RequestDedupProxy(mock_oracle, ledger_dir=md_dir / "ledger")
    proxy({"tool": "predict_admet", "smiles": bad_smi})
    proxy({"tool": "predict_admet", "smiles": good_smi})

    # Write failing candidate to solution.smi; Stop gate auto-discovers ledger + rules + GSR without parent_id!
    sol_path = ws / "solution.smi"
    sol_path.write_text(f"{bad_smi}\n", encoding="utf-8")

    dec_block = evaluate_stop(
        {"session_id": "arbiter_1"},
        workspace=ws,
        state_dir=state_dir,
        spec={"deliverable": "solution.smi", "evidence_first": True},
    )
    assert not dec_block.allowed
    assert {d.code for d in dec_block.defects} == {"HARD_CONSTRAINT_VIOLATED"}
    assert "cyp3a4=0.64 violates <= 0.5862 (margin=-0.0538; reduce cyp3a4 by >= 0.0538)" in dec_block.reason
    ces = dec_block.extra["counterexamples"]
    assert len(ces) == 1
    assert ces[0]["metric"] == "cyp3a4"
    assert ces[0]["margin"] == -0.0538
    assert ces[0]["deficit"] == 0.0538
    assert ces[0]["node_id"] == "opt_cyp3a4"
    assert dec_block.extra["gsr_verdict"]["graph_sha256"] == eval_graph["graph_sha256"]

    # Update solution.smi to the passing candidate (note: mw is unmeasured in oracle ledger -> no false block!)
    sol_path.write_text(f"{good_smi}\n", encoding="utf-8")
    dec_allow = evaluate_stop(
        {"session_id": "arbiter_1"},
        workspace=ws,
        state_dir=state_dir,
        spec={"deliverable": "solution.smi", "evidence_first": True},
    )
    assert dec_allow.allowed
    assert dec_allow.extra["counterexamples"] == []
