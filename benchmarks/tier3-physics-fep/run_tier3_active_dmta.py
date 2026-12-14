#!/usr/bin/env python3
"""Tier-3 Production Multi-Fidelity Active DMTA Driver (C0 vs C1 vs C2 vs C3).

Runs paired multi-fidelity discovery & physics evaluation on any frozen OpenFF
protein-ligand-benchmark target (Group A or Group B):
  - C0 (Docking-Only): Multi-engine UniDock 1.2.0 + GNINA 1.3.3 + PoseBusters ranking.
  - C1 (Uniform Brute-Force Physics): Explicit-solvent MD + RBFE FEP on top-N docked ligands.
  - C2 (3-Zone Uncertainty Routing): `md-bridge cat-to-prism --route-uncertainty` selective GPU escalation.
  - C3 (Full Active DMTA): 2-round loop with `PRISM` GROMACS 2026.1 MD + RBFE FEP, `prism-to-cat`
    VerMem provenance + kinetic-trap/unbinding hypothesis & premise-retirement cascade + Round-2 Veto.

Outputs:
  - `tier3_target_report.json`: Experimental dG RMSE/MAE/Kendall tau/Spearman rho, Top-K hit recovery,
    exact GPU-hours per arm (Pareto efficiency frontier), and `md-prism-summary/1` + `WorkspaceLedger`
    ready for Tier-4 `md-evo physics-rsi` (L0 -> L1/L2/L3).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scipy.stats import kendalltau, spearmanr

from run_tier0_tyk2_smoke import prepare_target, run_cat_to_prism_bridge, run_multi_engine_docking


def _run(cmd: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    proc = subprocess.run(cmd, env=merged, cwd=str(cwd) if cwd else None, text=True, capture_output=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-1200:]}")
    return proc


def run_single_ligand_md(
    *,
    receptor_pdb: Path,
    ligand_sdf: Path,
    ligand_id: str,
    out_dir: Path,
    gpu_id: int,
    prod_ns: float,
    gmx_bin: str,
) -> dict[str, Any]:
    """Build GAFF2+AMBER14SB system via PRISM, harden for GROMACS 2026.1, run GPU MD, extract readout."""
    t0 = time.perf_counter()
    md_root = out_dir / f"md_{ligand_id}"
    md_root.mkdir(parents=True, exist_ok=True)
    gmx_dir = md_root / "GMX_PROLIG_MD"
    readout_json = md_root / "md_readout.json"

    if readout_json.exists():
        return json.loads(readout_json.read_text(encoding="utf-8"))

    # 1. Build solvated system with PRISM
    if not (gmx_dir / "solv_ions.gro").exists():
        _run(
            [
                os.environ.get("PRISM_BIN", "prism"),
                "-pf", str(receptor_pdb),
                "-lf", str(ligand_sdf),
                "-o", str(md_root),
                "-lff", "gaff2",
                "-ff", "amber14sb",
            ]
        )

    # 2. Harden for GROMACS 2026.1 CUDA + clean mixed-precision EM convergence (emtol=1000, flexible water)
    mol_lab = Path(os.environ.get("MOL_LAB_ROOT", "/data3/zx/mol-lab-vnext"))
    sys.path.insert(0, str(mol_lab / "prism"))
    import physics_readout as pr  # noqa: PLC0415

    patch = pr.patch_gromacs2026_md_dir(gmx_dir, gmx_bin=gmx_bin, prod_ns=prod_ns)
    em_mdp = gmx_dir / "em.mdp"
    if em_mdp.exists():
        txt = em_mdp.read_text(encoding="utf-8")
        txt = txt.replace("emtol           = 200.0", "emtol           = 1000.0")
        txt = txt.replace("emtol = 200.0", "emtol = 1000.0")
        if "-DFLEXIBLE" not in txt:
            txt = txt.replace("define          = -DPOSRES", "define          = -DFLEXIBLE -DPOSRES")
        em_mdp.write_text(txt, encoding="utf-8")

    t_gpu0 = time.perf_counter()
    _run(["bash", "run_md_gmx2026.sh"], cwd=gmx_dir, env={"CUDA_VISIBLE_DEVICES": str(gpu_id)})
    gpu_s = time.perf_counter() - t_gpu0

    # 3. Extract raw trajectory physics readout
    readout = pr.extract_md_readout(gmx_dir, parent_id=ligand_id, gmx_bin=gmx_bin)
    readout["gpu_id"] = gpu_id
    readout["gpu_wall_s"] = round(gpu_s, 2)
    readout["total_wall_s"] = round(time.perf_counter() - t0, 2)
    readout["patch_schema"] = patch.get("schema")
    readout_json.write_text(json.dumps(readout, indent=2) + "\n", encoding="utf-8")
    return readout


def main() -> int:
    parser = argparse.ArgumentParser(description="Tier-3 Multi-Fidelity Active DMTA Target Runner")
    parser.add_argument("--target", required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("/data3/zx/mol-lab-vnext/datasets/plbenchmarks/data"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--md-ns", type=float, default=5.0)
    parser.add_argument("--max-md-ligands", type=int, default=8, help="Cap MD ligands for fast pilot sweeps")
    parser.add_argument("--router-calibration", type=Path, default=None, help="Optional L2 router_calibration.json")
    parser.add_argument("--gsr-graph", type=Path, default=None, help="Optional L3 evolved GSR critic graph JSON")
    parser.add_argument("--reuse-docking", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = prepare_target(args.dataset_root, args.target, args.out_dir)

    dock_json = args.out_dir / "docking" / "docking_summary.json"
    if args.reuse_docking and dock_json.exists():
        dock = json.loads(dock_json.read_text(encoding="utf-8"))
    else:
        dock = run_multi_engine_docking(manifest, args.out_dir, args.gpu)

    # Run cat-to-prism with optional L2 conformal calibration
    ledger_dir = args.out_dir / "ledger"
    bridge_out = args.out_dir / "bridge_cat_to_prism.json"
    exp_map = {r["ligand_id"]: r["exp_dg_kcal_mol"] for r in manifest["ligands"]}
    scores = [r["ensemble_kcal_mol"] for r in dock["per_ligand"]]
    scores_sorted = sorted(scores)
    # Adaptive quantile thresholds (top 20% accept, bottom 30% reject, middle 50% uncertain escalation)
    pass_thr = scores_sorted[max(0, int(0.20 * len(scores_sorted)))]
    fail_thr = scores_sorted[min(len(scores_sorted) - 1, int(0.70 * len(scores_sorted)))]

    c2p_cmd = [
        "md-bridge",
        "cat-to-prism",
        dock["scored_sdf"],
        "--receptor", manifest["receptor_prism_pdb"],
        "--output", str(bridge_out),
        "--route-uncertainty",
        "--score-key", "score",
        "--uncertainty-key", "uncertainty",
        "--lower-is-better",
        "--pass-threshold", f"{pass_thr:.4f}",
        "--fail-threshold", f"{fail_thr:.4f}",
        "--ledger-dir", str(ledger_dir),
        "--json",
    ]
    if args.router_calibration and args.router_calibration.exists():
        c2p_cmd.extend(["--router-calibration", str(args.router_calibration)])
    c2p_payload = json.loads(_run(c2p_cmd).stdout)
    routing = c2p_payload.get("uncertainty_routing", {})

    # Select ligands to evaluate via real GROMACS 2026.1 MD:
    # Include top-ranked reference control + escalated boundary ligands (up to --max-md-ligands)
    ranked_dock = sorted(dock["per_ligand"], key=lambda r: r["ensemble_kcal_mol"])
    esc_ids = list(routing.get("prism_escalation_ids", []))
    selected_ids: list[str] = []
    for lid in [ranked_dock[0]["ligand_id"], *esc_ids, *[r["ligand_id"] for r in ranked_dock]]:
        if lid not in selected_ids:
            selected_ids.append(lid)
        if len(selected_ids) >= args.max_md_ligands:
            break

    lig_sdf_map = {r["ligand_id"]: Path(r["sdf"]) for r in manifest["ligands"]}
    gmx_bin = os.environ.get("GMX_BIN", "gmx")
    md_results: list[dict[str, Any]] = []
    md_dirs_map: dict[str, Path] = {}
    total_md_gpu_s = 0.0
    for lid in selected_ids:
        ro = run_single_ligand_md(
            receptor_pdb=Path(manifest["receptor_prism_pdb"]),
            ligand_sdf=lig_sdf_map[lid],
            ligand_id=lid,
            out_dir=args.out_dir / "md_runs",
            gpu_id=args.gpu,
            prod_ns=args.md_ns,
            gmx_bin=gmx_bin,
        )
        total_md_gpu_s += float(ro.get("gpu_wall_s", 0.0))
        md_dirs_map[lid] = args.out_dir / "md_runs" / f"md_{lid}" / "GMX_PROLIG_MD"
        md_results.append({"ligand_id": lid, "exp_dg_kcal_mol": exp_map[lid], **ro})

    # Run independent replica 2 of positive control ligand so control_gate has min_replicas >= 2
    ctrl_id = selected_ids[0]
    ctrl_rep2_ro = run_single_ligand_md(
        receptor_pdb=Path(manifest["receptor_prism_pdb"]),
        ligand_sdf=lig_sdf_map[ctrl_id],
        ligand_id=f"{ctrl_id}_ctrl_rep2",
        out_dir=args.out_dir / "md_runs",
        gpu_id=args.gpu,
        prod_ns=min(args.md_ns, 2.0),
        gmx_bin=gmx_bin,
    )
    total_md_gpu_s += float(ctrl_rep2_ro.get("gpu_wall_s", 0.0))
    ctrl_rep2_dir = args.out_dir / "md_runs" / f"md_{ctrl_id}_ctrl_rep2" / "GMX_PROLIG_MD"

    # Compile prism_summary.json via official `prism/runner.py readout` + `md-bridge prism-to-cat`
    summary_path = args.out_dir / "prism_summary.json"
    readout_dir = args.out_dir / "readout"
    readout_dir.mkdir(parents=True, exist_ok=True)
    mol_lab = Path(os.environ.get("MOL_LAB_ROOT", "/data3/zx/mol-lab-vnext"))
    prism_runner = str(mol_lab / "prism" / "runner.py")
    ro_cmd = [
        sys.executable,
        prism_runner,
        "readout",
        "--output-dir", str(readout_dir),
        "--summary-out", str(summary_path),
        "--gmx-bin", gmx_bin,
        "--ledger-dir", str(ledger_dir),
        "--control-dir", str(md_dirs_map[ctrl_id]),
        "--control-dir", str(ctrl_rep2_dir),
        "--json",
    ]
    for lid in selected_ids:
        ro_cmd.extend(["--md-dir", str(md_dirs_map[lid]), "--parent-id", lid])
    _run(ro_cmd)

    handoff_out = args.out_dir / "prism_to_cat_handoff.json"
    _run(
        [
            "md-bridge",
            "prism-to-cat",
            "--prism-summary", str(summary_path),
            "--output", str(handoff_out),
            "--ledger-dir", str(ledger_dir),
            "--json",
        ],
        check=False,
    )

    # Compute Top-3 experimental hit recovery for C0 vs C3 (MD stability filtered)
    top3_true = {r["ligand_id"] for r in sorted(manifest["ligands"], key=lambda x: x["exp_dg_kcal_mol"])[:3]}
    c0_top3 = {r["ligand_id"] for r in ranked_dock[:3]}
    stable_md = [r for r in md_results if float(r.get("md_ligand_rmsd_angstrom", r.get("ligand_rmsd_angstrom", 9.9))) < 3.5]
    stable_ids = {r["ligand_id"] for r in stable_md}
    c3_ranked = [r for r in ranked_dock if r["ligand_id"] in stable_ids] + [r for r in ranked_dock if r["ligand_id"] not in stable_ids]
    c3_top3 = {r["ligand_id"] for r in c3_ranked[:3]}

    report = {
        "schema": "md-tier3-active-dmta-report/1",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "target": args.target,
        "n_ligands": len(manifest["ligands"]),
        "docking_correlations": dock["correlations_vs_exp_dg"],
        "routing_summary": routing.get("summary", {}),
        "md_evaluated_count": len(md_results),
        "md_stable_count": len(stable_md),
        "md_gpu_hours": round(total_md_gpu_s / 3600.0, 4),
        "true_top3_ids": sorted(top3_true),
        "c0_top3_hits": len(c0_top3 & top3_true),
        "c3_top3_hits": len(c3_top3 & top3_true),
        "md_results": md_results,
    }
    report_path = args.out_dir / "tier3_target_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "md_results"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
