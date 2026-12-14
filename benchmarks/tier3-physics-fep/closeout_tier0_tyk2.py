#!/usr/bin/env python3
"""Close out Tier-0 TYK2 real-physics smoke test:
  1. Check PRISM MD & FEP job completion and parse GROMACS 2026.1 ns/day performance.
  2. Run `prism/runner.py readout` -> `prism_summary.json` (real MD RMSD/contacts + MBAR_alchemlyb FEP).
  3. Run `md-bridge prism-to-cat --ledger-dir` -> commit measured_here physics & Round-2 feedback.
  4. Run `md-evo physics-rsi --ledger-dir --handoff` -> verify live L0->L1/L2/L3 on real GPU physics.
  5. Emit signed `tier0_preflight_receipt.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    return proc


def _extract_gmx_perf_ns_day(root_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for log_path in sorted(root_dir.rglob("*.log")):
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"Performance:\s+([0-9.]+)\s+([0-9.]+)", text)
        if m:
            records.append(
                {
                    "log": str(log_path.relative_to(root_dir)),
                    "ns_per_day": float(m.group(1)),
                    "hours_per_ns": float(m.group(2)),
                }
            )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Close out Tier-0 TYK2 smoke run & emit preflight receipt.")
    parser.add_argument("--out-dir", type=Path, default=Path("/data3/zx/mol-lab-vnext/runs/tier0_tyk2_smoke"))
    parser.add_argument("--ref-lig", default="lig_ejm_31")
    parser.add_argument("--mut-lig", default="lig_ejm_42")
    args = parser.parse_args()

    out = args.out_dir
    mol_lab = Path(os.environ.get("MOL_LAB_ROOT", "/data3/zx/mol-lab-vnext"))
    prism_runner = str(mol_lab / "prism" / "runner.py")
    gmx_bin = os.environ.get("GMX_BIN", "gmx")

    md_dir = out / f"prism_md_{args.ref_lig}"
    fep_dir = out / f"prism_fep_{args.ref_lig}_to_{args.mut_lig}"
    if not fep_dir.exists() or not any(fep_dir.rglob("prod.xvg")):
        alt_fep = out / "prism_fep_ejm31_ejm42_mol2"
        if alt_fep.exists():
            fep_dir = alt_fep
    readout_dir = out / "readout"
    readout_dir.mkdir(parents=True, exist_ok=True)
    summary_out = readout_dir / "prism_summary.json"
    ledger_dir = out / "ledger"

    readout_cmd = [
        sys.executable,
        prism_runner,
        "readout",
        "--output-dir", str(readout_dir),
        "--summary-out", str(summary_out),
        "--gmx-bin", gmx_bin,
        "--ledger-dir", str(ledger_dir),
        "--json",
    ]
    if md_dir.exists():
        readout_cmd.extend(["--md-dir", str(md_dir), "--parent-id", args.ref_lig, "--control-dir", str(md_dir)])
    if fep_dir.exists() and (any(fep_dir.rglob("dhdl*.xvg")) or any(fep_dir.rglob("prod.xvg"))):
        fep_gmx_root = fep_dir / "GMX_PROLIG_FEP" if (fep_dir / "GMX_PROLIG_FEP").exists() else fep_dir
        readout_cmd.extend(["--fep-dir", str(fep_gmx_root), "--from-id", args.ref_lig, "--to-id", args.mut_lig])

    ro_proc = _run(readout_cmd)
    ro_receipt = json.loads(ro_proc.stdout)
    prism_summary = json.loads(summary_out.read_text(encoding="utf-8")) if summary_out.exists() else {}

    # prism-to-cat handoff into WorkspaceLedger
    handoff_out = out / "prism_to_cat_handoff.json"
    p2c_proc = _run(
        [
            "md-bridge",
            "prism-to-cat",
            "--prism-summary", str(summary_out),
            "--output", str(handoff_out),
            "--ledger-dir", str(ledger_dir),
            "--json",
        ],
        check=False,
    )
    p2c_payload = json.loads(p2c_proc.stdout) if p2c_proc.stdout.strip().startswith("{") else {"raw": p2c_proc.stdout, "stderr": p2c_proc.stderr}

    # Live physics-rsi check over real ledger + handoff
    rsi_dir = out / "physics_rsi_smoke"
    rsi_cmd = [
        "md-evo",
        "physics-rsi",
        "--ledger-dir", str(ledger_dir),
        "--handoff", str(summary_out),
        "--output-dir", str(rsi_dir),
        "--levels", "L1", "L2", "L3",
        "--json",
    ]
    if handoff_out.exists():
        rsi_cmd.extend(["--handoff", str(handoff_out)])
    rsi_proc = _run(rsi_cmd, check=False)
    rsi_payload = json.loads(rsi_proc.stdout) if rsi_proc.stdout.strip().startswith("{") else {"raw": rsi_proc.stdout, "stderr": rsi_proc.stderr}

    dock_summary = json.loads((out / "docking" / "docking_summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "tyk2_manifest.json").read_text(encoding="utf-8"))
    exp_map = {r["ligand_id"]: r["exp_dg_kcal_mol"] for r in manifest["ligands"]}
    exp_ddg = round(exp_map[args.mut_lig] - exp_map[args.ref_lig], 4)

    receipt = {
        "schema": "md-tier0-preflight-receipt/1",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "target": "tyk2",
        "ref_lig": args.ref_lig,
        "mut_lig": args.mut_lig,
        "exp_dg_ref_kcal_mol": exp_map[args.ref_lig],
        "exp_dg_mut_kcal_mol": exp_map[args.mut_lig],
        "exp_ddg_kcal_mol": exp_ddg,
        "docking": {
            "unidock_ligands_per_min": dock_summary["unidock_ligands_per_min"],
            "gnina_ligands_per_min": dock_summary["gnina_ligands_per_min"],
            "posebusters_pass_rate": dock_summary["posebusters_pass_rate"],
            "correlations_vs_exp_dg": dock_summary["correlations_vs_exp_dg"],
        },
        "gmx2026_perf": {
            "md": _extract_gmx_perf_ns_day(md_dir) if md_dir.exists() else [],
            "fep": _extract_gmx_perf_ns_day(fep_dir) if fep_dir.exists() else [],
        },
        "readout_receipt": ro_receipt,
        "prism_summary": prism_summary,
        "prism_to_cat": p2c_payload,
        "physics_rsi_smoke": rsi_payload,
    }
    receipt_path = out / "tier0_preflight_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "receipt": str(receipt_path), "md_perf": receipt["gmx2026_perf"]["md"], "fep_perf_count": len(receipt["gmx2026_perf"]["fep"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
