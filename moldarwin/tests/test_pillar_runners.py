"""Tests for the 3 thin pillar runners: molorigin/runner.py, molcat/runner.py, prism/runner.py."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from md_harness.dispatch.gpu_lease import GpuLeaseManager
from md_harness.dispatch.subagent_runner import (
    MAX_RECEIPT_BYTES,
    RECEIPT_SCHEMA,
    validate_receipt,
)
from md_harness.ledger.models import SubagentReceipt
from md_harness.ledger.store import WorkspaceLedger

MOL_LAB_ROOT = Path(__file__).resolve().parent.parent.parent

VALID_3D_H_SDF = """\
methane_3d
  MolDarwin3D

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

FLAT_2D_SDF = """\
flat_2d
  RDKit          2D

  2  1  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
M  END
$$$$
"""

VALID_PDB = """\
ATOM      1  N   ALA A   1      11.104  13.207   2.100  1.00 20.00           N
ATOM      2  CA  ALA A   1      12.560  13.000   2.500  1.00 20.00           C
END
"""


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_molorigin_runner_bounded_retry_and_resume(tmp_path: Path, capsys: Any) -> None:
    runner_mod = _load_module("molorigin_runner", MOL_LAB_ROOT / "molorigin" / "runner.py")

    # Fake molorigin CLI that fails on attempt 1 and succeeds on attempt 2 ONLY if --resume is passed.
    marker = tmp_path / "attempts.txt"
    fake_cli = tmp_path / "fake_molorigin.py"
    fake_cli.write_text(
        "import json, pathlib, sys\n"
        f"marker = pathlib.Path({str(marker)!r})\n"
        "count = int(marker.read_text()) + 1 if marker.exists() else 1\n"
        "marker.write_text(str(count))\n"
        "args = sys.argv[1:]\n"
        "out_dir = pathlib.Path(args[args.index('--output-dir') + 1])\n"
        "out_dir.mkdir(parents=True, exist_ok=True)\n"
        "if count == 1:\n"
        "    print('transient 429 rate limit', file=sys.stderr)\n"
        "    sys.exit(1)\n"
        "assert '--resume' in args and '--retry-errors' in args, args\n"
        "(out_dir / 'results.json').write_text(json.dumps({'ok': True, 'record_count': 3}))\n"
        "print(json.dumps({'ok': True, 'record_count': 3}))\n",
        encoding="utf-8",
    )

    input_sdf = tmp_path / "shortlist.sdf"
    input_sdf.write_text(VALID_3D_H_SDF, encoding="utf-8")
    out_dir = tmp_path / "sourcing_out"

    rc = runner_mod.main(
        [
            "source-sdf",
            str(input_sdf),
            "--output-dir",
            str(out_dir),
            "--cli-bin",
            f"{sys.executable} {fake_cli}",
            "--max-retries",
            "2",
            "--retry-backoff-s",
            "0.01",
            "--json",
        ]
    )
    assert rc == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["schema"] == RECEIPT_SCHEMA
    assert receipt["role"] == "molorigin"
    assert receipt["status"] == "ok"
    assert receipt["metrics"]["attempts"] == 2
    assert receipt["metrics"]["record_count"] == 3
    assert validate_receipt(receipt) == []
    assert (out_dir / "receipt.json").stat().st_size <= MAX_RECEIPT_BYTES
    SubagentReceipt.from_dict(receipt)
    assert Path(receipt["trace_path"]).is_file()


def test_molcat_runner_compiles_spec_runs_doctor_screen_export(tmp_path: Path, capsys: Any) -> None:
    runner_mod = _load_module("molcat_runner", MOL_LAB_ROOT / "molcat" / "runner.py")

    library = tmp_path / "lib.smi"
    library.write_text("CCO\tmol1\nc1ccccc1\tmol2\n", encoding="utf-8")
    spec_path = tmp_path / "filter_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "name": "fast-triage",
                "library": {"path": str(library), "format": "delimited"},
                "filters": [
                    {
                        "id": "mw_gate",
                        "plugin": "descriptor.rdkit_properties@0.1.0",
                        "column": "mw",
                        "max": 500.0,
                    }
                ],
                "finalize": {"export_format": "sdf", "top_n": 10},
            }
        ),
        encoding="utf-8",
    )

    log_file = tmp_path / "calls.jsonl"
    fake_cli = tmp_path / "fake_molcat.py"
    fake_cli.write_text(
        "import json, pathlib, sys\n"
        f"log = pathlib.Path({str(log_file)!r})\n"
        "args = sys.argv[1:]\n"
        "with log.open('a') as f: f.write(json.dumps(args) + '\\n')\n"
        "cmd = args[0]\n"
        "if cmd == 'doctor':\n"
        "    print(json.dumps({'ok': True}))\n"
        "elif cmd == 'screen':\n"
        "    cfg = json.loads(pathlib.Path(args[args.index('--config') + 1]).read_text())\n"
        "    assert cfg['kind'] == 'cascade' and cfg['schema_version'] == 2\n"
        "    print(json.dumps({'ok': True, 'passed_count': 2}))\n"
        "elif cmd == 'export':\n"
        "    out = pathlib.Path(args[args.index('--output') + 1])\n"
        "    out.parent.mkdir(parents=True, exist_ok=True)\n"
        "    out.write_text('SDF_EXPORT_OK\\n')\n"
        "    print(json.dumps({'ok': True, 'row_count': 2}))\n",
        encoding="utf-8",
    )

    ws = tmp_path / "molcat_ws"
    export_sdf = tmp_path / "shortlist_out.sdf"
    rc = runner_mod.main(
        [
            "--spec",
            str(spec_path),
            "--workspace",
            str(ws),
            "--run-id",
            "mc-run-1",
            "--export-output",
            str(export_sdf),
            "--cli-bin",
            f"{sys.executable} {fake_cli}",
            "--json",
        ]
    )
    assert rc == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["schema"] == RECEIPT_SCHEMA
    assert receipt["role"] == "molcat"
    assert receipt["status"] == "ok"
    assert receipt["metrics"]["steps_run"] == 3
    assert receipt["metrics"]["passed_count"] == 2
    assert validate_receipt(receipt) == []
    assert export_sdf.is_file()
    SubagentReceipt.from_dict(receipt)

    # Verify doctor failure stops fail-closed before screen/export.
    bad_cli = tmp_path / "bad_molcat.py"
    bad_cli.write_text(
        "import json, sys\nprint(json.dumps({'ok': False, 'error': 'missing rdkit'}))\nsys.exit(1)\n",
        encoding="utf-8",
    )
    rc_bad = runner_mod.main(
        [
            "--spec",
            str(spec_path),
            "--workspace",
            str(ws),
            "--run-id",
            "mc-run-bad",
            "--cli-bin",
            f"{sys.executable} {bad_cli}",
            "--json",
        ]
    )
    assert rc_bad == 1
    bad_receipt = json.loads(capsys.readouterr().out)
    assert bad_receipt["status"] == "error"
    assert bad_receipt["metrics"]["steps_run"] == 1
    assert validate_receipt(bad_receipt) == []


def test_prism_runner_preflight_blocks_2d_and_launches_detached_3d(
    tmp_path: Path, capsys: Any
) -> None:
    runner_mod = _load_module("prism_runner", MOL_LAB_ROOT / "prism" / "runner.py")

    protein = tmp_path / "protein.pdb"
    protein.write_text(VALID_PDB, encoding="utf-8")
    bad_sdf = tmp_path / "flat_2d.sdf"
    bad_sdf.write_text(FLAT_2D_SDF, encoding="utf-8")
    good_sdf = tmp_path / "good_3d_h.sdf"
    good_sdf.write_text(VALID_3D_H_SDF, encoding="utf-8")

    gpu_dir = tmp_path / "gpu_state"
    jobs_dir = tmp_path / "prism_jobs"

    # 1. Flat 2D / 0-H SDF MUST fail closed at preflight (no GPU leased, no job launched).
    rc_bad = runner_mod.main(
        [
            "md",
            "--protein",
            str(protein),
            "--ligand",
            str(bad_sdf),
            "--output-dir",
            str(tmp_path / "md_bad"),
            "--jobs-dir",
            str(jobs_dir),
            "--gpu-state-dir",
            str(gpu_dir),
            "--gpu-pool",
            "0",
            "--json",
        ]
    )
    assert rc_bad == 1
    bad_receipt = json.loads(capsys.readouterr().out)
    assert bad_receipt["role"] == "prism"
    assert bad_receipt["status"] == "error"
    assert bad_receipt["metrics"]["preflight_ok"] is False
    assert "flat_2d_sdf" in bad_receipt["warnings"]
    assert "no_explicit_hydrogens" in bad_receipt["warnings"]
    assert validate_receipt(bad_receipt) == []
    # Confirm zero GPU leased and zero jobs created.
    assert GpuLeaseManager(state_dir=gpu_dir, pool="0").status()["free_gpu_ids"] == ["0"]
    assert not jobs_dir.exists()

    # 2. Valid 3D + explicit-H SDF passes preflight, leases GPU 0, launches detached job, waits & releases GPU.
    fake_prism = tmp_path / "fake_prism.py"
    fake_prism.write_text(
        "import json, os, pathlib, sys, time\n"
        "time.sleep(0.1)\n"
        "out_dir = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
        "(out_dir / 'md_done.json').write_text(json.dumps({'gpu': os.environ.get('CUDA_VISIBLE_DEVICES')}))\n"
        "print('prism ok gpu=' + os.environ.get('CUDA_VISIBLE_DEVICES', ''))\n",
        encoding="utf-8",
    )
    out_ok = tmp_path / "md_ok"
    rc_ok = runner_mod.main(
        [
            "md",
            "--protein",
            str(protein),
            "--ligand",
            str(good_sdf),
            "--output-dir",
            str(out_ok),
            "--run-id",
            "prism-md-1",
            "--jobs-dir",
            str(jobs_dir),
            "--gpu-state-dir",
            str(gpu_dir),
            "--gpu-pool",
            "0",
            "--cli-bin",
            f"{sys.executable} {fake_prism}",
            "--wait",
            "--json",
        ]
    )
    assert rc_ok == 0
    ok_receipt = json.loads(capsys.readouterr().out)
    assert ok_receipt["schema"] == RECEIPT_SCHEMA
    assert ok_receipt["role"] == "prism"
    assert ok_receipt["status"] == "ok"
    assert ok_receipt["metrics"]["preflight_ok"] is True
    assert ok_receipt["metrics"]["gpu_ids"] == ["0"]
    assert validate_receipt(ok_receipt) == []
    assert (out_ok / "receipt.json").stat().st_size <= MAX_RECEIPT_BYTES
    SubagentReceipt.from_dict(ok_receipt)

    # Verify fake prism received CUDA_VISIBLE_DEVICES=0 and GPU was auto-released!
    md_done = json.loads((out_ok / "md_done.json").read_text(encoding="utf-8"))
    assert md_done["gpu"] == "0"
    assert GpuLeaseManager(state_dir=gpu_dir, pool="0").status()["free_gpu_ids"] == ["0"]

    # 3. Verify `prism/runner.py status` inspects the finished detached job.
    rc_stat = runner_mod.main(
        ["status", "prism-md-1", "--jobs-dir", str(jobs_dir), "--json"]
    )
    assert rc_stat == 0
    stat_receipt = json.loads(capsys.readouterr().out)
    assert stat_receipt["status"] == "ok"
    assert stat_receipt["metrics"]["job_status"] == "succeeded"
    assert validate_receipt(stat_receipt) == []


# ---------------------------------------------------------------------------
# L2 MolOrigin: HTTP budget sealing, grounding probe, and snapshot staleness.
# ---------------------------------------------------------------------------


def test_molorigin_http_budget_seal_and_grounding_probe(
    tmp_path: Path, capsys: Any
) -> None:
    runner_mod = _load_module("molorigin_runner_l2", MOL_LAB_ROOT / "molorigin" / "runner.py")

    input_sdf = tmp_path / "shortlist.sdf"
    input_sdf.write_text(VALID_3D_H_SDF, encoding="utf-8")

    fake_cli = tmp_path / "fake_budget.py"
    fake_cli.write_text(
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('--output-dir') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'results.json').write_text(json.dumps({'ok': True, 'requests_used': 5}))\n"
        "print(json.dumps({'ok': True, 'requests_used': 5}))\n",
        encoding="utf-8",
    )

    rc = runner_mod.main(
        [
            "source-sdf",
            str(input_sdf),
            "--output-dir",
            str(tmp_path / "budget_ok"),
            "--cli-bin",
            f"{sys.executable} {fake_cli}",
            "--max-requests",
            "2",
            "--json",
        ]
    )
    assert rc == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["metrics"]["max_requests"] == 2
    assert receipt["metrics"]["requests_used"] == 5
    assert "http_budget_exceeded" in receipt["warnings"]
    assert validate_receipt(receipt) == []

    rc_bad = runner_mod.main(
        [
            "source-sdf",
            str(input_sdf),
            "--output-dir",
            str(tmp_path / "budget_bad"),
            "--cli-bin",
            f"{sys.executable} {fake_cli}",
            "--max-requests",
            "0",
            "--json",
        ]
    )
    assert rc_bad == 1
    bad_receipt = json.loads(capsys.readouterr().out)
    assert bad_receipt["metrics"]["exit_code"] == 2
    assert "invalid_max_requests" in bad_receipt["warnings"]
    assert validate_receipt(bad_receipt) == []

    fake_help = tmp_path / "fake_help.py"
    fake_help.write_text("import sys\nsys.exit(0)\n", encoding="utf-8")
    catalog = tmp_path / "local_catalog.json"
    catalog.write_text("{}", encoding="utf-8")
    stale_ts = time.time() - 100 * 86400
    os.utime(catalog, (stale_ts, stale_ts))

    rc_probe = runner_mod.main(
        [
            "probe",
            "--output-dir",
            str(tmp_path / "probe_out"),
            "--cli-bin",
            f"{sys.executable} {fake_help}",
            "--local-catalog",
            str(catalog),
            "--max-age-days",
            "30",
            "--json",
        ]
    )
    assert rc_probe == 0
    probe_receipt = json.loads(capsys.readouterr().out)
    assert probe_receipt["status"] == "ok"
    assert probe_receipt["metrics"]["cli_healthy"] is True
    assert probe_receipt["metrics"]["snapshot_stale"] is True
    assert "snapshot_stale" in probe_receipt["warnings"]
    assert validate_receipt(probe_receipt) == []
    assert (tmp_path / "probe_out" / "probe.json").is_file()


# ---------------------------------------------------------------------------
# L3 MolCat: GSR funnel validation, GPU leasing, microprobe, fault quarantine.
# ---------------------------------------------------------------------------


def test_molcat_gsr_funnel_validation_tags_and_rejects() -> None:
    runner_mod = _load_module("molcat_runner_funnel", MOL_LAB_ROOT / "molcat" / "runner.py")

    compiled = runner_mod.inspect_legacy_filter_spec(
        {
            "name": "gsr",
            "tiers": [
                {
                    "id": "tier_gates",
                    "criteria": [
                        {
                            "id": "veto_mw",
                            "plugin": "descriptor.rdkit_properties@0.1.0",
                            "gate": {"column": "mw", "max": 500.0},
                        },
                        {
                            "id": "score_similarity",
                            "plugin": "rank.ecfp_similarity@0.1.0",
                            "score": {"weight": 1.0},
                        },
                    ],
                }
            ],
        }
    )
    assert compiled["funnel"] == {
        "schema": "gsr-funnel/1",
        "tiers": 1,
        "veto_gates": 1,
        "score_gates": 1,
    }
    tier = compiled["tiers"][0]
    assert tier["gate_summary"] == {"id": "tier_gates", "veto": 1, "score": 1, "total": 2}
    assert [crit["gate_kind"] for crit in tier["criteria"]] == ["veto", "score"]

    with pytest.raises(ValueError):
        runner_mod.compile_filter_spec_to_cascade(
            {"name": "empty", "tiers": [{"id": "t", "criteria": []}]}
        )
    with pytest.raises(ValueError):
        runner_mod.compile_filter_spec_to_cascade(
            {
                "name": "bad_bounds",
                "filters": [{"id": "f", "plugin": "p@1", "min": 10.0, "max": 5.0}],
            }
        )
    with pytest.raises(ValueError):
        runner_mod.compile_filter_spec_to_cascade(
            {
                "name": "bad_direction",
                "filters": [{"id": "f", "plugin": "p@1", "direction": "sideways"}],
            }
        )


def test_molcat_gpu_lease_injection_and_auto_release(tmp_path: Path, capsys: Any) -> None:
    runner_mod = _load_module("molcat_runner_gpu", MOL_LAB_ROOT / "molcat" / "runner.py")

    library = tmp_path / "lib.smi"
    library.write_text("CCO\tmol1\nCCC\tmol2\nCCN\tmol3\n", encoding="utf-8")
    spec_path = tmp_path / "gpu_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "name": "docking-cascade",
                "library": {"path": str(library), "format": "delimited"},
                "tiers": [
                    {
                        "id": "tier_dock",
                        "criteria": [
                            {
                                "id": "dock",
                                "plugin": "docking.vina@0.1.0",
                                "config": {},
                            }
                        ],
                    }
                ],
                "finalize": {"export_format": "sdf", "top_n": 5},
            }
        ),
        encoding="utf-8",
    )

    env_file = tmp_path / "env_seen.json"
    fake_cli = tmp_path / "fake_gpu_molcat.py"
    fake_cli.write_text(
        "import json, os, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        f"pathlib.Path({str(env_file)!r}).write_text(json.dumps({{'cuda': os.environ.get('CUDA_VISIBLE_DEVICES')}}))\n"
        "cmd = args[0]\n"
        "if cmd == 'doctor':\n"
        "    print(json.dumps({'ok': True}))\n"
        "elif cmd == 'screen':\n"
        "    print(json.dumps({'ok': True, 'passed_count': 3}))\n",
        encoding="utf-8",
    )

    gpu_dir = tmp_path / "gpu_state"
    workspace = tmp_path / "ws_gpu"
    rc = runner_mod.main(
        [
            "--spec",
            str(spec_path),
            "--workspace",
            str(workspace),
            "--run-id",
            "mc-gpu-run",
            "--skip-doctor",
            "--gpu-pool",
            "0",
            "--gpu-state-dir",
            str(gpu_dir),
            "--cli-bin",
            f"{sys.executable} {fake_cli}",
            "--json",
        ]
    )
    assert rc == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "ok"
    assert receipt["metrics"]["gpu_ids"] == ["0"]
    assert validate_receipt(receipt) == []
    assert json.loads(env_file.read_text(encoding="utf-8"))["cuda"] == "0"
    assert GpuLeaseManager(state_dir=gpu_dir, pool="0").status()["free_gpu_ids"] == ["0"]


def test_molcat_microprobe_slices_five_molecules(tmp_path: Path, capsys: Any) -> None:
    runner_mod = _load_module("molcat_runner_micro", MOL_LAB_ROOT / "molcat" / "runner.py")

    library = tmp_path / "lib8.smi"
    library.write_text(
        "\n".join(f"C{'C' * idx}\tm{idx}" for idx in range(8)) + "\n", encoding="utf-8"
    )
    spec_path = tmp_path / "micro_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "name": "micro",
                "library": {"path": str(library), "format": "delimited"},
                "filters": [
                    {"id": "mw", "plugin": "descriptor.rdkit_properties@0.1.0", "max": 500.0}
                ],
                "finalize": {"export_format": "sdf"},
            }
        ),
        encoding="utf-8",
    )

    calls_file = tmp_path / "screen_calls.jsonl"
    fake_cli = tmp_path / "fake_micro_molcat.py"
    fake_cli.write_text(
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        f"calls = pathlib.Path({str(calls_file)!r})\n"
        "cmd = args[0]\n"
        "if cmd == 'doctor':\n"
        "    print(json.dumps({'ok': True}))\n"
        "elif cmd == 'screen':\n"
        "    lib = pathlib.Path(args[args.index('--library') + 1])\n"
        "    count = sum(1 for line in lib.read_text().splitlines() if line.strip())\n"
        "    with calls.open('a') as f:\n"
        "        f.write(json.dumps({'library': str(lib), 'count': count}) + '\\n')\n"
        "    print(json.dumps({'ok': True, 'passed_count': count}))\n",
        encoding="utf-8",
    )

    workspace = tmp_path / "ws_micro"
    rc = runner_mod.main(
        [
            "--spec",
            str(spec_path),
            "--workspace",
            str(workspace),
            "--run-id",
            "mc-micro-run",
            "--skip-doctor",
            "--microprobe",
            "--microprobe-timeout",
            "20",
            "--cli-bin",
            f"{sys.executable} {fake_cli}",
            "--json",
        ]
    )
    assert rc == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["metrics"]["microprobe_ok"] is True
    assert receipt["metrics"]["microprobe_sampled"] == 5
    calls = [
        json.loads(line) for line in calls_file.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(calls) == 2
    micro_call, full_call = calls
    assert "microprobe_library" in micro_call["library"]
    assert micro_call["count"] == 5
    assert full_call["count"] == 8


def test_molcat_quarantines_malformed_and_nan_rows(tmp_path: Path, capsys: Any) -> None:
    runner_mod = _load_module("molcat_runner_quarantine", MOL_LAB_ROOT / "molcat" / "runner.py")

    library = tmp_path / "lib.smi"
    library.write_text("CCO\tmol1\nc1ccccc1\tmol2\n", encoding="utf-8")
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "name": "quarantine",
                "library": {"path": str(library), "format": "delimited"},
                "filters": [
                    {"id": "mw", "plugin": "descriptor.rdkit_properties@0.1.0", "max": 500.0}
                ],
                "finalize": {"export_format": "sdf"},
            }
        ),
        encoding="utf-8",
    )

    fake_cli = tmp_path / "fake_q_molcat.py"
    fake_cli.write_text(
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "cmd = args[0]\n"
        "if cmd == 'doctor':\n"
        "    print(json.dumps({'ok': True}))\n"
        "elif cmd == 'screen':\n"
        "    ws = pathlib.Path(args[args.index('--workspace') + 1])\n"
        "    rid = args[args.index('--run-id') + 1]\n"
        "    run_dir = ws / 'runs' / rid\n"
        "    run_dir.mkdir(parents=True, exist_ok=True)\n"
        "    rows = [\n"
        "        {'parent_id': 'ok', 'smiles': 'C', 'score': 1.2},\n"
        "        {'parent_id': 'nan', 'smiles': 'O', 'score': float('nan')},\n"
        "        {'parent_id': 'failed', 'smiles': 'N', 'status': 'failed'},\n"
        "    ]\n"
        "    (run_dir / 'results.json').write_text(json.dumps(rows))\n"
        "    print(json.dumps({'ok': True, 'passed_count': 3}))\n",
        encoding="utf-8",
    )

    workspace = tmp_path / "ws_q"
    rc = runner_mod.main(
        [
            "--spec",
            str(spec_path),
            "--workspace",
            str(workspace),
            "--run-id",
            "mc-q-run",
            "--skip-doctor",
            "--cli-bin",
            f"{sys.executable} {fake_cli}",
            "--json",
        ]
    )
    assert rc == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["metrics"]["quarantined_count"] == 2
    assert validate_receipt(receipt) == []
    quarantine_path = workspace / "runs" / "mc-q-run" / "quarantined_records.json"
    assert quarantine_path.is_file()
    payload = json.loads(quarantine_path.read_text(encoding="utf-8"))
    assert payload["quarantined_count"] == 2
    reason_codes = {code for record in payload["records"] for code in record["reason_codes"]}
    assert {"NON_FINITE_VALUE", "FAILED_STATUS"} <= reason_codes


# ---------------------------------------------------------------------------
# L4 PRISM: zero-trust guard, prefix certificate, driver, silent-zero generation.
# ---------------------------------------------------------------------------


def _write_prism_inputs(tmp_path: Path) -> tuple[Path, Path]:
    protein = tmp_path / "protein.pdb"
    protein.write_text(VALID_PDB, encoding="utf-8")
    ligand = tmp_path / "ligand_3d_h.sdf"
    ligand.write_text(VALID_3D_H_SDF, encoding="utf-8")
    return protein, ligand


def test_prism_zero_trust_forcefield_guard_blocks_before_gpu(
    tmp_path: Path, capsys: Any, monkeypatch: Any
) -> None:
    runner_mod = _load_module("prism_runner_guard", MOL_LAB_ROOT / "prism" / "runner.py")
    protein, ligand = _write_prism_inputs(tmp_path)
    gpu_dir = tmp_path / "gpu_state"
    jobs_dir = tmp_path / "jobs"

    common = [
        "--protein",
        str(protein),
        "--ligand",
        str(ligand),
        "--jobs-dir",
        str(jobs_dir),
        "--gpu-state-dir",
        str(gpu_dir),
        "--gpu-pool",
        "0",
    ]

    rc = runner_mod.main(
        [
            "md",
            *common,
            "--output-dir",
            str(tmp_path / "guard_flag"),
            "--ligand-ff",
            "cgenff",
            "--local-only",
            "--json",
        ]
    )
    assert rc == 1
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["status"] == "error"
    assert blocked["metrics"]["guard_code"] == "EXTERNAL_FORCEFIELD_UPLOAD_BLOCKED"
    assert blocked["metrics"]["gpu_leased"] is False
    assert "external_forcefield_upload_blocked" in blocked["warnings"]
    assert validate_receipt(blocked) == []
    assert GpuLeaseManager(state_dir=gpu_dir, pool="0").status()["free_gpu_ids"] == ["0"]
    assert not jobs_dir.exists()

    monkeypatch.setenv("MD_GUARD_CONFIDENTIAL_MODE", "1")
    rc_env = runner_mod.main(
        [
            "md",
            *common,
            "--output-dir",
            str(tmp_path / "guard_env"),
            "--ligand-ff",
            "swissparam",
            "--json",
        ]
    )
    assert rc_env == 1
    env_receipt = json.loads(capsys.readouterr().out)
    assert env_receipt["metrics"]["guard_code"] == "EXTERNAL_FORCEFIELD_UPLOAD_BLOCKED"
    monkeypatch.delenv("MD_GUARD_CONFIDENTIAL_MODE", raising=False)

    fake_prism = tmp_path / "fake_prism_gpu.py"
    fake_prism.write_text(
        "import json, os, sys\n"
        "print(json.dumps({'ok': True, 'gpu': os.environ.get('CUDA_VISIBLE_DEVICES')}))\n",
        encoding="utf-8",
    )
    rc_allow = runner_mod.main(
        [
            "md",
            *common,
            "--output-dir",
            str(tmp_path / "guard_allow"),
            "--ligand-ff",
            "cgenff",
            "--local-only",
            "--allow-external-upload",
            "--cli-bin",
            f"{sys.executable} {fake_prism}",
            "--wait",
            "--json",
        ]
    )
    assert rc_allow == 0
    allow_receipt = json.loads(capsys.readouterr().out)
    assert allow_receipt["status"] == "ok"
    assert allow_receipt["metrics"]["gpu_ids"] == ["0"]
    assert GpuLeaseManager(state_dir=gpu_dir, pool="0").status()["free_gpu_ids"] == ["0"]


def test_prism_check_prefix_certificate_healthy_and_diverged(
    tmp_path: Path, capsys: Any
) -> None:
    runner_mod = _load_module("prism_runner_prefix", MOL_LAB_ROOT / "prism" / "runner.py")

    healthy_dir = tmp_path / "prefix_healthy"
    healthy_dir.mkdir()
    (healthy_dir / "prefix_metrics.json").write_text(
        json.dumps(
            {
                "em_max_force": 50.0,
                "nvt_ligand_rmsd_angstrom": 0.9,
                "npt_ligand_rmsd_angstrom": 1.2,
                "adjacent_lambda_overlap": 0.2,
            }
        ),
        encoding="utf-8",
    )
    (healthy_dir / "em.log").write_text(
        "Steepest Descents converged to Fmax < 1000 in 120 steps\nMaximum force = 50.0\n",
        encoding="utf-8",
    )
    rc_ok = runner_mod.main(
        ["check-prefix", "--output-dir", str(healthy_dir), "--stage", "all", "--json"]
    )
    assert rc_ok == 0
    ok_receipt = json.loads(capsys.readouterr().out)
    assert ok_receipt["status"] == "ok"
    assert ok_receipt["metrics"]["prefix_ok"] is True
    assert validate_receipt(ok_receipt) == []
    assert (healthy_dir / "prefix_certificate.json").is_file()

    bad_dir = tmp_path / "prefix_diverged"
    bad_dir.mkdir()
    (bad_dir / "prefix_metrics.json").write_text(
        json.dumps(
            {
                "em_max_force": 5000.0,
                "nvt_ligand_rmsd_angstrom": 5.0,
                "npt_ligand_rmsd_angstrom": 6.0,
                "adjacent_lambda_overlap": [0.02, 0.001],
            }
        ),
        encoding="utf-8",
    )
    (bad_dir / "em.log").write_text(
        "LINCS warning: constraint violation\nstep size too small\nNaN detected\n"
        "Maximum force = 5000.0\n",
        encoding="utf-8",
    )
    rc_bad = runner_mod.main(
        ["check-prefix", "--output-dir", str(bad_dir), "--stage", "all", "--json"]
    )
    assert rc_bad == 1
    bad_receipt = json.loads(capsys.readouterr().out)
    assert bad_receipt["status"] == "error"
    warnings = set(bad_receipt["warnings"])
    assert {
        "em_force_diverged",
        "log_lincs_warning",
        "log_nan",
        "log_step_size_too_small",
        "fep_lambda_overlap_low",
    } <= warnings
    certificate = json.loads(
        (bad_dir / "prefix_certificate.json").read_text(encoding="utf-8")
    )
    arbiter = certificate["arbiter_counterexample"]
    assert arbiter["kind"] == "arbiter_counterexample"
    assert set(certificate["remediation"]) == {
        "halve_timestep_1fs",
        "softcore_equilibration",
        "insert_intermediate_lambda",
    }


def test_prism_execute_driver_two_phase(tmp_path: Path, capsys: Any) -> None:
    runner_mod = _load_module("prism_runner_driver", MOL_LAB_ROOT / "prism" / "runner.py")
    protein, ligand = _write_prism_inputs(tmp_path)

    fake_prism = tmp_path / "fake_prism_driver.py"
    fake_prism.write_text(
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('-o') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'localrun.sh').write_text('echo driver-ran > driver_marker.txt\\n')\n"
        "print('build ok')\n",
        encoding="utf-8",
    )
    out_ok = tmp_path / "md_driver"
    rc = runner_mod.main(
        [
            "md",
            "--protein",
            str(protein),
            "--ligand",
            str(ligand),
            "--output-dir",
            str(out_ok),
            "--jobs-dir",
            str(tmp_path / "jobs_driver"),
            "--dry-run-gpu",
            "--cli-bin",
            f"{sys.executable} {fake_prism}",
            "--wait",
            "--execute-driver",
            "--json",
        ]
    )
    # The script ran, but a marker without any trajectory must not complete the job.
    assert rc == 1
    receipt = json.loads(capsys.readouterr().out)
    assert "missing_physics_summary" in receipt["warnings"]
    assert receipt["metrics"]["driver_executed"] is True
    assert receipt["metrics"]["driver_exit_code"] == 0
    assert (out_ok / "driver_marker.txt").is_file()

    fake_build_only = tmp_path / "fake_prism_build_only.py"
    fake_build_only.write_text("print('build only')\n", encoding="utf-8")
    rc_missing = runner_mod.main(
        [
            "md",
            "--protein",
            str(protein),
            "--ligand",
            str(ligand),
            "--output-dir",
            str(tmp_path / "md_no_driver"),
            "--jobs-dir",
            str(tmp_path / "jobs_no_driver"),
            "--dry-run-gpu",
            "--cli-bin",
            f"{sys.executable} {fake_build_only}",
            "--wait",
            "--execute-driver",
            "--json",
        ]
    )
    assert rc_missing == 1
    missing_receipt = json.loads(capsys.readouterr().out)
    assert "driver_script_missing" in missing_receipt["warnings"]


def test_prism_sauron_silent_zero_generation_guard(tmp_path: Path, capsys: Any) -> None:
    runner_mod = _load_module("prism_runner_sauron", MOL_LAB_ROOT / "prism" / "runner.py")
    protein, _ = _write_prism_inputs(tmp_path)
    pocket = tmp_path / "pocket.pdb"
    pocket.write_text(VALID_PDB, encoding="utf-8")
    h_sdf = tmp_path / "valid_h.sdf"
    h_sdf.write_text(VALID_3D_H_SDF, encoding="utf-8")

    empty_fake = tmp_path / "fake_gen_empty.py"
    empty_fake.write_text(
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('-o') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'molecules_h').mkdir(exist_ok=True)\n"
        "(out / 'manifest.json').write_text(json.dumps({'models': {'targetdiff': {'candidates': []}}}))\n"
        "print(json.dumps({'ok': True}))\n",
        encoding="utf-8",
    )
    rc_empty = runner_mod.main(
        [
            "generate",
            "--model",
            "targetdiff",
            "--protein",
            str(protein),
            "--pocket",
            str(pocket),
            "--output-dir",
            str(tmp_path / "gen_empty"),
            "--jobs-dir",
            str(tmp_path / "jobs_gen_empty"),
            "--dry-run-gpu",
            "--cli-bin",
            f"{sys.executable} {empty_fake}",
            "--wait",
            "--json",
        ]
    )
    assert rc_empty == 1
    empty_receipt = json.loads(capsys.readouterr().out)
    assert empty_receipt["status"] == "error"
    assert empty_receipt["metrics"]["generation_valid_count"] == 0
    assert "empty_generation_output" in empty_receipt["warnings"]

    rich_fake = tmp_path / "fake_gen_rich.py"
    rich_fake.write_text(
        "import pathlib, shutil, sys\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('-o') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "mol_dir = out / 'molecules_h'\n"
        "mol_dir.mkdir(exist_ok=True)\n"
        f"shutil.copy({str(h_sdf)!r}, mol_dir / 'cand_1.sdf')\n"
        "print('generated')\n",
        encoding="utf-8",
    )
    rc_ok = runner_mod.main(
        [
            "generate",
            "--model",
            "targetdiff",
            "--protein",
            str(protein),
            "--pocket",
            str(pocket),
            "--output-dir",
            str(tmp_path / "gen_ok"),
            "--jobs-dir",
            str(tmp_path / "jobs_gen_ok"),
            "--dry-run-gpu",
            "--cli-bin",
            f"{sys.executable} {rich_fake}",
            "--wait",
            "--json",
        ]
    )
    assert rc_ok == 0
    ok_receipt = json.loads(capsys.readouterr().out)
    assert ok_receipt["status"] == "ok"
    assert ok_receipt["metrics"]["generation_valid_count"] >= 1


def test_all_three_pillar_runners_auto_commit_to_ledger_via_flag_and_env(
    tmp_path: Path, capsys: Any, monkeypatch: Any
) -> None:
    molorigin_mod = _load_module("molorigin_runner_ledger", MOL_LAB_ROOT / "molorigin" / "runner.py")
    molcat_mod = _load_module("molcat_runner_ledger", MOL_LAB_ROOT / "molcat" / "runner.py")
    prism_mod = _load_module("prism_runner_ledger", MOL_LAB_ROOT / "prism" / "runner.py")

    shared_ledger_dir = tmp_path / "shared_ledger"

    # 1. MolOrigin runner with explicit --ledger-dir commits bounded receipt + results.json artifact.
    input_sdf = tmp_path / "shortlist.sdf"
    input_sdf.write_text(VALID_3D_H_SDF, encoding="utf-8")
    fake_molorigin = tmp_path / "fake_molorigin_ledger.py"
    fake_molorigin.write_text(
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('--output-dir') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'results.json').write_text(json.dumps({'ok': True, 'record_count': 2}))\n"
        "print(json.dumps({'ok': True, 'record_count': 2}))\n",
        encoding="utf-8",
    )
    rc_mo = molorigin_mod.main(
        [
            "source-sdf",
            str(input_sdf),
            "--output-dir",
            str(tmp_path / "mo_out"),
            "--run-id",
            "mo-ledger-1",
            "--cli-bin",
            f"{sys.executable} {fake_molorigin}",
            "--ledger-dir",
            str(shared_ledger_dir),
            "--json",
        ]
    )
    assert rc_mo == 0
    capsys.readouterr()

    # 2. MolCat runner picking up MOLDARWIN_LEDGER_DIR from environment (no --ledger-dir flag).
    monkeypatch.setenv("MOLDARWIN_LEDGER_DIR", str(shared_ledger_dir))
    library = tmp_path / "lib.smi"
    library.write_text("CCO\tmol1\n", encoding="utf-8")
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "name": "ledger-triage",
                "library": {"path": str(library), "format": "delimited"},
                "filters": [
                    {"id": "mw", "plugin": "descriptor.rdkit_properties@0.1.0", "max": 500.0}
                ],
                "finalize": {"export_format": "sdf"},
            }
        ),
        encoding="utf-8",
    )
    fake_molcat = tmp_path / "fake_molcat_ledger.py"
    fake_molcat.write_text(
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "cmd = args[0]\n"
        "if cmd == 'screen':\n"
        "    print(json.dumps({'ok': True, 'passed_count': 1}))\n"
        "elif cmd == 'export':\n"
        "    out = pathlib.Path(args[args.index('--output') + 1])\n"
        "    out.write_text(" + repr(VALID_3D_H_SDF) + ")\n"
        "    print(json.dumps({'ok': True, 'row_count': 1}))\n",
        encoding="utf-8",
    )
    export_sdf = tmp_path / "exported_shortlist.sdf"
    rc_mc = molcat_mod.main(
        [
            "--spec",
            str(spec_path),
            "--workspace",
            str(tmp_path / "mc_ws"),
            "--run-id",
            "mc-ledger-1",
            "--skip-doctor",
            "--export-output",
            str(export_sdf),
            "--cli-bin",
            f"{sys.executable} {fake_molcat}",
            "--json",
        ]
    )
    assert rc_mc == 0
    capsys.readouterr()
    monkeypatch.delenv("MOLDARWIN_LEDGER_DIR", raising=False)

    # 3. PRISM runner with --ledger-dir (both md run and missing-artifact safety check).
    protein, ligand = _write_prism_inputs(tmp_path)
    fake_prism = tmp_path / "fake_prism_ledger.py"
    fake_prism.write_text("print('prism ledger ok')\n", encoding="utf-8")
    rc_pr = prism_mod.main(
        [
            "md",
            "--protein",
            str(protein),
            "--ligand",
            str(ligand),
            "--output-dir",
            str(tmp_path / "prism_out"),
            "--run-id",
            "pr-ledger-1",
            "--jobs-dir",
            str(tmp_path / "prism_jobs"),
            "--dry-run-gpu",
            "--cli-bin",
            f"{sys.executable} {fake_prism}",
            "--wait",
            "--ledger-dir",
            str(shared_ledger_dir),
            "--json",
        ]
    )
    assert rc_pr == 0
    pr_receipt = json.loads(capsys.readouterr().out)

    # Verify missing paths in receipt["artifacts"] are safely skipped by _commit_receipt_to_ledger.
    synthetic_receipt = dict(
        pr_receipt,
        run_id="pr-ledger-missing-art",
        artifacts=[
            {"path": str(tmp_path / "does_not_exist_at_all.sdf"), "kind": "sdf"},
        ],
    )
    prism_mod._commit_receipt_to_ledger(synthetic_receipt, shared_ledger_dir)

    ledger = WorkspaceLedger(shared_ledger_dir)
    receipts = ledger.list_receipts()
    assert {r.run_id for r in receipts} == {
        "mo-ledger-1",
        "mc-ledger-1",
        "pr-ledger-1",
        "pr-ledger-missing-art",
    }
    assert {r.role for r in receipts} == {"molorigin", "molcat", "prism"}
    assert all(r.byte_size() <= MAX_RECEIPT_BYTES for r in receipts)

    assert len(ledger.list_artifacts(producer="molorigin")) >= 1
    mc_arts = ledger.list_artifacts(producer="molcat")
    assert any(a.kind == "sdf" and Path(a.path).name == "exported_shortlist.sdf" for a in mc_arts)
    assert len(ledger.list_artifacts(producer="prism")) >= 1
    assert all(v["ok"] for v in ledger.verify_artifacts())
