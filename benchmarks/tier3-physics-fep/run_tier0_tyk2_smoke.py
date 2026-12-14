#!/usr/bin/env python3
"""Tier-0 Live Full-Stack Real-Physics Smoke & Throughput Calibration Driver.

Runs on real OpenFF protein-ligand-benchmark targets (default: TYK2 / 4GIH):
  1. Target & explicit-H 3D ligand extraction + experimental dG (kcal/mol) parsing.
  2. Multi-engine GPU docking & scoring: UniDock 1.2.0 + GNINA 1.3.3 + PoseBusters.
  3. Live `md-bridge cat-to-prism --route-uncertainty` preflight & 3-Zone routing into WorkspaceLedger.
  4. Detached GPU PRISM 1.2.0 + GROMACS 2026.1 CUDA MD (positive crystal control) & RBFE FEP edge.
  5. Optional post-run `prism/runner.py readout` -> `md-bridge prism-to-cat` -> `md-evo physics-rsi`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml
from rdkit import Chem
from scipy.stats import kendalltau, spearmanr

RT_KCAL = 0.0019872042586408316 * 298.15  # 0.592485 kcal/mol at 298.15 K
UNIT_SCALE = {"m": 1.0, "mm": 1e-3, "um": 1e-6, "nm": 1e-9, "pm": 1e-12}


def _run(cmd: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    proc = subprocess.run(cmd, env=merged, cwd=str(cwd) if cwd else None, text=True, capture_output=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}")
    return proc


def prepare_target(dataset_root: Path, target: str, out_dir: Path) -> dict[str, Any]:
    tdir = dataset_root / target
    lig_meta = yaml.safe_load((tdir / "00_data" / "ligands.yml").read_text(encoding="utf-8"))
    pdb_src = tdir / "01_protein" / "crd" / "protein.pdb"
    sdf_src = tdir / "02_ligands" / "ligands.sdf"

    lig_dir = out_dir / "ligands"
    dock_dir = out_dir / "docking"
    lig_dir.mkdir(parents=True, exist_ok=True)
    dock_dir.mkdir(parents=True, exist_ok=True)

    # Clean receptor PDBs:
    # - receptor_nowat.pdb: strip waters + Maestro ACE/NME caps (for docking & clean amber14sb termini)
    # - receptor_prism.pdb: pure standard protein ATOMs + structural metals (no orphan HETATM ACE/NME after TER)
    rec_nowat = dock_dir / "receptor_nowat.pdb"
    rec_prism = out_dir / "receptor_prism.pdb"
    hets: set[str] = set()
    atom_count = 0
    with pdb_src.open("r", encoding="utf-8") as fin, rec_nowat.open("w", encoding="utf-8") as fout_d, rec_prism.open("w", encoding="utf-8") as fout_p:
        for ln in fin:
            if ln.startswith("ATOM"):
                res = ln[17:20].strip()
                if res in {"ACE", "NME"}:
                    continue
                atom_count += 1
                fout_d.write(ln)
                fout_p.write(ln)
            elif ln.startswith("HETATM"):
                res = ln[17:20].strip()
                hets.add(res)
                if res not in {"HOH", "WAT", "ACE", "NME"}:
                    fout_d.write(ln)
                    fout_p.write(ln)
            elif ln.startswith(("TER", "END")):
                fout_d.write(ln)
                fout_p.write(ln)

    suppl = Chem.SDMolSupplier(str(sdf_src), removeHs=False)
    rows: list[dict[str, Any]] = []
    xs, ys, zs = [], [], []
    for mol in suppl:
        if mol is None:
            continue
        name = mol.GetProp("_Name").strip()
        meta = lig_meta.get(name, {})
        meas = meta.get("measurement", {})
        val = float(meas["value"])
        unit = str(meas.get("unit", "uM")).lower()
        dg_exp = RT_KCAL * math.log(val * UNIT_SCALE.get(unit, 1e-6))

        # Ensure explicit hydrogens and valid title
        if sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 1) == 0:
            mol = Chem.AddHs(mol, addCoords=True)
        mol.SetProp("_Name", name)
        sdf_path = lig_dir / f"{name}.sdf"
        writer = Chem.SDWriter(str(sdf_path))
        writer.write(mol)
        writer.close()

        conf = mol.GetConformer()
        for idx in range(mol.GetNumAtoms()):
            pos = conf.GetAtomPosition(idx)
            xs.append(pos.x)
            ys.append(pos.y)
            zs.append(pos.z)

        rows.append(
            {
                "ligand_id": name,
                "smiles": Chem.MolToSmiles(Chem.RemoveHs(mol)),
                "exp_val": val,
                "exp_unit": unit,
                "exp_dg_kcal_mol": round(dg_exp, 4),
                "num_atoms": mol.GetNumAtoms(),
                "num_h": sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 1),
                "sdf": str(sdf_path),
            }
        )

    center = [
        round(sum(xs) / len(xs), 3),
        round(sum(ys) / len(ys), 3),
        round(sum(zs) / len(zs), 3),
    ]
    box_size = [
        round(max(20.0, (max(xs) - min(xs)) + 10.0), 2),
        round(max(20.0, (max(ys) - min(ys)) + 10.0), 2),
        round(max(20.0, (max(zs) - min(zs)) + 10.0), 2),
    ]

    manifest = {
        "target": target,
        "pdb_full": str(pdb_src),
        "receptor_prism_pdb": str(rec_prism),
        "receptor_nowat_pdb": str(rec_nowat),
        "atom_count": atom_count,
        "hetatms": sorted(hets),
        "pocket_center": center,
        "box_size": box_size,
        "ligands": rows,
    }
    (out_dir / f"{target}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def run_multi_engine_docking(manifest: dict[str, Any], out_dir: Path, gpu_id: int) -> dict[str, Any]:
    dock_dir = out_dir / "docking"
    ud_in = dock_dir / "unidock_in"
    ud_out = dock_dir / "unidock_out"
    gn_out = dock_dir / "gnina_out"
    for d in (ud_in, ud_out, gn_out):
        d.mkdir(parents=True, exist_ok=True)

    rec_pdb = Path(manifest["receptor_nowat_pdb"])
    rec_pdbqt = dock_dir / "receptor.pdbqt"
    t0 = time.perf_counter()
    # Prepare receptor PDBQT via obabel (-xr rigid receptor)
    _run(["obabel", str(rec_pdb), "-O", str(rec_pdbqt), "-xr"])

    # Convert ligands to PDBQT via obabel (preserves explicit 3D coords/H)
    lig_pdbqts: list[Path] = []
    for row in manifest["ligands"]:
        lid = row["ligand_id"]
        lp = ud_in / f"{lid}.pdbqt"
        _run(["obabel", row["sdf"], "-O", str(lp)])
        lig_pdbqts.append(lp)

    gpu_env = {"CUDA_VISIBLE_DEVICES": str(gpu_id)}
    cx, cy, cz = manifest["pocket_center"]
    sx, sy, sz = manifest["box_size"]

    # 1. UniDock 1.2.0 batch GPU docking
    t_ud0 = time.perf_counter()
    unidock_bin = os.environ.get("UNIDOCK_BIN", "unidock")
    index_file = dock_dir / "unidock_ligands.txt"
    index_file.write_text("\n".join(str(p) for p in lig_pdbqts) + "\n", encoding="utf-8")
    _run(
        [
            unidock_bin,
            "--receptor", str(rec_pdbqt),
            "--ligand_index", str(index_file),
            "--center_x", str(cx),
            "--center_y", str(cy),
            "--center_z", str(cz),
            "--size_x", str(sx),
            "--size_y", str(sy),
            "--size_z", str(sz),
            "--exhaustiveness", "128",
            "--num_modes", "3",
            "--dir", str(ud_out),
            "--seed", "42",
        ],
        env=gpu_env,
    )
    ud_wall_s = time.perf_counter() - t_ud0

    # Parse UniDock top affinity + convert docked poses back to explicit-H SDF
    unidock_scores: dict[str, float] = {}
    docked_sdfs: dict[str, Path] = {}
    for row in manifest["ligands"]:
        lid = row["ligand_id"]
        out_pdbqt = ud_out / f"{lid}_out.pdbqt"
        if not out_pdbqt.exists():
            candidates = list(ud_out.glob(f"{lid}*.pdbqt"))
            out_pdbqt = candidates[0] if candidates else out_pdbqt
        score = math.nan
        if out_pdbqt.exists():
            for ln in out_pdbqt.read_text(encoding="utf-8", errors="ignore").splitlines():
                m = re.search(r"REMARK\s+VINA\s+RESULT:\s*([-+0-9.]+)", ln)
                if m:
                    score = float(m.group(1))
                    break
            # Convert top model to SDF
            top_sdf = ud_out / f"{lid}_top.sdf"
            _run(["obabel", str(out_pdbqt), "-O", str(top_sdf), "-f", "1", "-l", "1", "-h"])
            docked_sdfs[lid] = top_sdf
        unidock_scores[lid] = score

    # 2. GNINA 1.3.3 GPU CNN docking & rescoring
    t_gn0 = time.perf_counter()
    gnina_bin = os.environ.get("GNINA_BIN", "gnina")
    gnina_aff: dict[str, float] = {}
    gnina_cnn_aff: dict[str, float] = {}
    gnina_cnn_score: dict[str, float] = {}
    for row in manifest["ligands"]:
        lid = row["ligand_id"]
        gn_sdf = gn_out / f"{lid}_gnina.sdf"
        proc = _run(
            [
                gnina_bin,
                "-r", str(rec_pdb),
                "-l", row["sdf"],
                "--center_x", str(cx),
                "--center_y", str(cy),
                "--center_z", str(cz),
                "--size_x", str(sx),
                "--size_y", str(sy),
                "--size_z", str(sz),
                "--exhaustiveness", "8",
                "--num_modes", "3",
                "--seed", "42",
                "--device", "0",
                "-o", str(gn_sdf),
            ],
            env=gpu_env,
        )
        # Parse top mode from GNINA SDF properties
        suppl = Chem.SDMolSupplier(str(gn_sdf), removeHs=False)
        mol0 = suppl[0] if len(suppl) > 0 else None
        if mol0 is not None:
            gnina_aff[lid] = float(mol0.GetProp("minimizedAffinity")) if mol0.HasProp("minimizedAffinity") else math.nan
            gnina_cnn_aff[lid] = float(mol0.GetProp("CNNaffinity")) if mol0.HasProp("CNNaffinity") else math.nan
            gnina_cnn_score[lid] = float(mol0.GetProp("CNNscore")) if mol0.HasProp("CNNscore") else math.nan
        else:
            gnina_aff[lid] = math.nan
            gnina_cnn_aff[lid] = math.nan
            gnina_cnn_score[lid] = math.nan
    gn_wall_s = time.perf_counter() - t_gn0

    # 3. PoseBusters physical validity check on GNINA docked poses
    pb_pass: dict[str, bool] = {}
    bust_bin = shutil.which("bust")
    for row in manifest["ligands"]:
        lid = row["ligand_id"]
        gn_sdf = gn_out / f"{lid}_gnina.sdf"
        if bust_bin and gn_sdf.exists():
            # Extract mode 1 for clean single-pose PB check
            m1 = gn_out / f"{lid}_gnina_top1.sdf"
            s = Chem.SDMolSupplier(str(gn_sdf), removeHs=False)
            if len(s) > 0 and s[0] is not None:
                m0 = s[0]
                if sum(1 for a in m0.GetAtoms() if a.GetAtomicNum() == 1) == 0:
                    m0 = Chem.AddHs(m0, addCoords=True)
                w = Chem.SDWriter(str(m1))
                w.write(m0)
                w.close()
                p = _run([bust_bin, str(m1), "-p", str(rec_pdb), "--outfmt", "csv"], check=False)
                # Parse CSV header + row: all True except file/molecule columns
                lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
                if len(lines) >= 2:
                    vals = [v.strip().lower() for v in lines[1].split(",")[2:]]
                    pb_pass[lid] = all(v == "true" for v in vals if v in {"true", "false"})
                else:
                    pb_pass[lid] = False
            else:
                pb_pass[lid] = False
        else:
            pb_pass[lid] = False

    # 4. Build combined explicit-H scored SDF for `md-bridge cat-to-prism --route-uncertainty`
    scored_sdf = dock_dir / f"{manifest['target']}_scored_3d_h.sdf"
    writer = Chem.SDWriter(str(scored_sdf))
    per_lig: list[dict[str, Any]] = []
    for row in manifest["ligands"]:
        lid = row["ligand_id"]
        u_s = unidock_scores.get(lid, math.nan)
        g_s = gnina_aff.get(lid, math.nan)
        # Convert GNINA CNNaffinity (pK units, higher better) to approximate kcal/mol (-1.364 * pK)
        c_aff = gnina_cnn_aff.get(lid, math.nan)
        c_kcal = -1.364 * c_aff if math.isfinite(c_aff) else math.nan
        samples = [x for x in (u_s, g_s, c_kcal) if math.isfinite(x)]
        mean_score = sum(samples) / len(samples) if samples else math.nan
        # Ensemble uncertainty = sample std across engines (kcal/mol)
        if len(samples) >= 2:
            var = sum((x - mean_score) ** 2 for x in samples) / (len(samples) - 1)
            unc = math.sqrt(var)
        else:
            unc = 1.0

        # Attach metadata to explicit-H 3D crystal-aligned/GNINA pose
        mol = Chem.SDMolSupplier(row["sdf"], removeHs=False)[0]
        mol.SetProp("_Name", lid)
        mol.SetProp("parent_id", lid)
        mol.SetProp("smiles", row["smiles"])
        mol.SetProp("score", f"{mean_score:.4f}")
        mol.SetProp("uncertainty", f"{unc:.4f}")
        mol.SetProp("unidock_kcal_mol", f"{u_s:.4f}")
        mol.SetProp("gnina_vina_kcal_mol", f"{g_s:.4f}")
        mol.SetProp("gnina_cnn_affinity", f"{c_aff:.4f}")
        mol.SetProp("gnina_cnn_score", f"{gnina_cnn_score.get(lid, math.nan):.4f}")
        mol.SetProp("posebusters_pass", str(pb_pass.get(lid, False)))
        mol.SetProp("protonation_state_id", "neutral_ph74")
        mol.SetProp("pose_cluster", "hinge_canon")
        writer.write(mol)

        per_lig.append(
            {
                "ligand_id": lid,
                "exp_dg_kcal_mol": row["exp_dg_kcal_mol"],
                "unidock_kcal_mol": round(u_s, 3),
                "gnina_vina_kcal_mol": round(g_s, 3),
                "gnina_cnn_affinity": round(c_aff, 3),
                "gnina_cnn_score": round(gnina_cnn_score.get(lid, math.nan), 3),
                "ensemble_kcal_mol": round(mean_score, 3),
                "ensemble_uncertainty": round(unc, 3),
                "posebusters_pass": pb_pass.get(lid, False),
            }
        )
    writer.close()

    exps = [r["exp_dg_kcal_mol"] for r in per_lig]
    u_vals = [r["unidock_kcal_mol"] for r in per_lig]
    g_vals = [r["gnina_vina_kcal_mol"] for r in per_lig]
    c_vals = [-r["gnina_cnn_affinity"] for r in per_lig]  # negate so lower = stronger binding
    e_vals = [r["ensemble_kcal_mol"] for r in per_lig]

    def _corr(a: list[float], b: list[float]) -> dict[str, float]:
        rho, _ = spearmanr(a, b)
        tau, _ = kendalltau(a, b)
        return {"spearman_rho": round(float(rho), 4), "kendall_tau": round(float(tau), 4)}

    n = len(per_lig)
    summary = {
        "n_ligands": n,
        "gpu_id": gpu_id,
        "unidock_wall_s": round(ud_wall_s, 2),
        "unidock_ligands_per_min": round(n / max(ud_wall_s, 0.01) * 60.0, 1),
        "gnina_wall_s": round(gn_wall_s, 2),
        "gnina_ligands_per_min": round(n / max(gn_wall_s, 0.01) * 60.0, 1),
        "total_docking_wall_s": round(time.perf_counter() - t0, 2),
        "posebusters_pass_count": sum(1 for r in per_lig if r["posebusters_pass"]),
        "posebusters_pass_rate": round(sum(1 for r in per_lig if r["posebusters_pass"]) / max(n, 1), 4),
        "correlations_vs_exp_dg": {
            "unidock": _corr(u_vals, exps),
            "gnina_vina": _corr(g_vals, exps),
            "gnina_cnn": _corr(c_vals, exps),
            "ensemble": _corr(e_vals, exps),
        },
        "scored_sdf": str(scored_sdf),
        "per_ligand": per_lig,
    }
    (dock_dir / "docking_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_cat_to_prism_bridge(manifest: dict[str, Any], dock_summary: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    ledger_dir = out_dir / "ledger"
    bridge_out = out_dir / "bridge_cat_to_prism.json"
    proc = _run(
        [
            "md-bridge",
            "cat-to-prism",
            dock_summary["scored_sdf"],
            "--receptor", manifest["pdb_full"],
            "--output", str(bridge_out),
            "--route-uncertainty",
            "--score-key", "score",
            "--uncertainty-key", "uncertainty",
            "--lower-is-better",
            "--pass-threshold", "-9.2",
            "--fail-threshold", "-7.5",
            "--ledger-dir", str(ledger_dir),
            "--json",
        ]
    )
    payload = json.loads(proc.stdout)
    (out_dir / "cat_to_prism_stdout.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def launch_prism_physics(
    manifest: dict[str, Any],
    out_dir: Path,
    *,
    gpu_md: int,
    gpu_fep: int,
    ref_lig: str,
    mut_lig: str,
    md_ns: float,
    fep_ns: float,
    fep_windows: int,
    wait_jobs: bool,
) -> dict[str, Any]:
    root = Path(os.environ.get("MOL_LAB_ROOT", "/data3/zx/mol-lab-vnext"))
    prism_runner = str(root / "prism" / "runner.py")
    gmx_bin = os.environ.get("GMX_BIN", "gmx")
    ledger_dir = out_dir / "ledger"
    jobs_dir = out_dir / "jobs"
    gpu_state = out_dir / "gpu_leases"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    gpu_state.mkdir(parents=True, exist_ok=True)

    lig_map = {r["ligand_id"]: r["sdf"] for r in manifest["ligands"]}
    ref_sdf = lig_map[ref_lig]
    mut_sdf = lig_map[mut_lig]

    md_dir = out_dir / f"prism_md_{ref_lig}"
    fep_dir = out_dir / f"prism_fep_{ref_lig}_to_{mut_lig}"

    md_cmd = [
        sys.executable,
        prism_runner,
        "md",
        "--protein", manifest["receptor_prism_pdb"],
        "--ligand", ref_sdf,
        "--parent-id", ref_lig,
        "--ligand-ff", "gaff2",
        "--output-dir", str(md_dir),
        "--jobs-dir", str(jobs_dir),
        "--gpu-pool", str(gpu_md),
        "--gpu-state-dir", str(gpu_state),
        "--harden-gmx2026",
        "--execute-driver",
        "--prod-ns", str(md_ns),
        "--gmx-bin", gmx_bin,
        "--ledger-dir", str(ledger_dir),
        "--json",
    ]
    if wait_jobs:
        md_cmd.extend(["--wait", "--wait-timeout", "3600"])

    fep_cmd = [
        sys.executable,
        prism_runner,
        "fep",
        "--protein", manifest["receptor_prism_pdb"],
        "--reference", ref_sdf,
        "--mutant", mut_sdf,
        "--from-id", ref_lig,
        "--to-id", mut_lig,
        "--ligand-ff", "gaff2",
        "--lambda-windows", str(fep_windows),
        "--output-dir", str(fep_dir),
        "--jobs-dir", str(jobs_dir),
        "--gpu-pool", str(gpu_fep),
        "--gpu-state-dir", str(gpu_state),
        "--harden-gmx2026",
        "--execute-driver",
        "--prod-ns", str(fep_ns),
        "--gmx-bin", gmx_bin,
        "--ledger-dir", str(ledger_dir),
        "--json",
    ]
    if wait_jobs:
        fep_cmd.extend(["--wait", "--wait-timeout", "7200"])

    md_proc = _run(md_cmd)
    fep_proc = _run(fep_cmd)
    receipt = {
        "md_receipt": json.loads(md_proc.stdout),
        "fep_receipt": json.loads(fep_proc.stdout),
    }
    (out_dir / "prism_launch_receipts.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description="Tier-0 Live Full-Stack Real-Physics Smoke & Calibration")
    parser.add_argument("--target", default="tyk2")
    parser.add_argument("--dataset-root", type=Path, default=Path("/data3/zx/mol-lab-vnext/datasets/plbenchmarks/data"))
    parser.add_argument("--out-dir", type=Path, default=Path("/data3/zx/mol-lab-vnext/runs/tier0_tyk2_smoke"))
    parser.add_argument("--gpu-dock", type=int, default=2)
    parser.add_argument("--gpu-md", type=int, default=2)
    parser.add_argument("--gpu-fep", type=int, default=3)
    parser.add_argument("--ref-lig", default="lig_ejm_31")
    parser.add_argument("--mut-lig", default="lig_ejm_42")
    parser.add_argument("--md-ns", type=float, default=2.0)
    parser.add_argument("--fep-ns", type=float, default=0.5)
    parser.add_argument("--fep-windows", type=int, default=11)
    parser.add_argument("--reuse-docking", action="store_true")
    parser.add_argument("--skip-physics", action="store_true")
    parser.add_argument("--wait-physics", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = prepare_target(args.dataset_root, args.target, args.out_dir)
    print(f"[1/4] Prepared {manifest['target']}: {len(manifest['ligands'])} explicit-H 3D ligands, center={manifest['pocket_center']}", flush=True)

    dock_json = args.out_dir / "docking" / "docking_summary.json"
    if args.reuse_docking and dock_json.exists():
        dock = json.loads(dock_json.read_text(encoding="utf-8"))
    else:
        dock = run_multi_engine_docking(manifest, args.out_dir, args.gpu_dock)
    print(
        f"[2/4] Docking done on GPU {args.gpu_dock}: "
        f"UniDock={dock['unidock_wall_s']}s ({dock['unidock_ligands_per_min']} lig/min), "
        f"GNINA={dock['gnina_wall_s']}s ({dock['gnina_ligands_per_min']} lig/min), "
        f"PB-valid={dock['posebusters_pass_count']}/{dock['n_ligands']}, "
        f"corr={dock['correlations_vs_exp_dg']}",
        flush=True,
    )

    bridge = run_cat_to_prism_bridge(manifest, dock, args.out_dir)
    zones = bridge.get("uncertainty_routing", {}).get("zone_counts", bridge.get("uncertainty_routing", {}).get("counts", {}))
    print(f"[3/4] md-bridge cat-to-prism ok={bridge.get('ok')} accepted={bridge.get('accepted_count')} zones={zones}", flush=True)

    if not args.skip_physics:
        phys = launch_prism_physics(
            manifest,
            args.out_dir,
            gpu_md=args.gpu_md,
            gpu_fep=args.gpu_fep,
            ref_lig=args.ref_lig,
            mut_lig=args.mut_lig,
            md_ns=args.md_ns,
            fep_ns=args.fep_ns,
            fep_windows=args.fep_windows,
            wait_jobs=args.wait_physics,
        )
        print(
            f"[4/4] Launched PRISM detached jobs: "
            f"MD={phys['md_receipt'].get('status')} (gpu {args.gpu_md}) | "
            f"FEP={phys['fep_receipt'].get('status')} (gpu {args.gpu_fep})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
