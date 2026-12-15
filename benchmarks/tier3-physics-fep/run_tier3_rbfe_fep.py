#!/usr/bin/env python3
"""Tier-3 Closed-Cycle Alchemical RBFE FEP Runner (PRISM + GROMACS 2026.1 + MBAR_alchemlyb).

For any OpenForceField PLBenchmarks target (Group A or Group B):
  1. Loads `03_edges/kartograf_mapper_lomap_network_no_element_changes.yml` and selects a
     closed 3-edge thermodynamic cycle (triangle A -> B -> C -> A) with maximum experimental
     affinity span (delta-delta-G dynamic range).
  2. Converts explicit-H 3D SDFs -> `.mol2` via `obabel`, runs `prism --fep` with GAFF2+AM1-BCC.
  3. Applies verified Blackwell sm_120 & MD stability patches:
       - `enforce_invariant_dummy_masses` (prevents 12.011 Da vs 1.008 Da dummy H mass drift)
       - `dt = 0.001` (exact stability with `constraints = none`), `pcoupl = C-rescale`,
         `nsteps = int(window_ns * 1_000_000)`
       - `-nb gpu -bonded cpu -update cpu -pme gpu -pin off` (zero CUDA #700/#717 on Blackwell)
  4. Runs 11-window unbound + bound alchemical trajectories on the assigned GPU.
  5. Evaluates each edge via `prism/runner.py readout` (`MBAR_alchemlyb`, phase-space overlap
     matrix, forward/backward hysteresis) and computes:
       - Per-edge `ddg_mbar` vs `ddg_exp`, unsigned error `|ddg_mbar - ddg_exp|`
       - Exact thermodynamic cycle-closure error: `|ddg(A->B) + ddg(B->C) + ddg(C->A)|`
       - L0 quarantine gate (`hysteresis <= 1.5 kcal/mol`, `min_overlap >= 0.03`, `converged`)
  6. Commits results to `WorkspaceLedger` + `md-bridge prism-to-cat`.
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


def _run(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    check: bool = True,
    log_path: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, text=True, capture_output=True, env=env, cwd=str(cwd) if cwd else None)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(f"$ {' '.join(cmd)}\n\n=== STDOUT ===\n{proc.stdout}\n\n=== STDERR ===\n{proc.stderr}\n", encoding="utf-8")
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout[-1200:]}\nSTDERR:\n{proc.stderr[-1200:]}"
        )
    return proc


def _load_target_data(data_root: Path, target: str) -> tuple[Path, dict[str, float], list[tuple[str, str, float]]]:
    tdirs = sorted(data_root.glob(f"*{target}*"))
    if not tdirs:
        raise FileNotFoundError(f"Target {target!r} not found in {data_root}")
    tdir = tdirs[0]

    lig_yml = yaml.safe_load((tdir / "00_data" / "ligands.yml").read_text(encoding="utf-8"))
    exp_dg: dict[str, float] = {}
    for k, v in (lig_yml or {}).items():
        if not isinstance(v, dict):
            continue
        lid = str(v.get("name", k))
        meas = v.get("measurement") or {}
        val = meas.get("value")
        unit = str(meas.get("unit", "uM")).strip().lower()
        if val is None:
            continue
        val_f = float(val)
        if unit in {"nm", "nanomolar"}:
            molar = val_f * 1e-9
        elif unit in {"um", "µm", "micromolar"}:
            molar = val_f * 1e-6
        elif unit in {"mm", "millimolar"}:
            molar = val_f * 1e-3
        elif unit in {"m", "molar"}:
            molar = val_f
        elif "kcal" in unit:
            exp_dg[lid] = val_f
            continue
        else:
            molar = val_f * 1e-6
        if molar > 0:
            exp_dg[lid] = 0.00198720425864083 * 298.15 * math.log(molar)

    edge_file = None
    for cand in (
        "kartograf_mapper_lomap_network_no_element_changes.yml",
        "lomap_mapper_lomap_network.yml",
        "kartograf_mapper_lomap_network.yml",
    ):
        p = tdir / "03_edges" / cand
        if p.exists():
            edge_file = p
            break
    if edge_file is None:
        raise FileNotFoundError(f"No LOMAP/Kartograf edge network found under {tdir / '03_edges'}")

    edata = yaml.safe_load(edge_file.read_text(encoding="utf-8"))
    edges_raw = edata.get("edges", edata) if isinstance(edata, dict) else edata
    edges: list[tuple[str, str, float]] = []
    if isinstance(edges_raw, dict):
        for v in edges_raw.values():
            if isinstance(v, dict):
                a, b = v.get("ligand_a"), v.get("ligand_b")
                sc = v.get("score")
                sc_v = float(sc.get("value", 0.5)) if isinstance(sc, dict) else float(sc or 0.5)
                if a and b:
                    edges.append((str(a), str(b), sc_v))
    return tdir, exp_dg, edges


def _select_best_triangle(
    exp_dg: dict[str, float],
    edges: list[tuple[str, str, float]],
) -> list[tuple[str, str]]:
    adj: dict[str, dict[str, float]] = {}
    for a, b, sc in edges:
        if a not in exp_dg or b not in exp_dg:
            continue
        adj.setdefault(a, {})[b] = sc
        adj.setdefault(b, {})[a] = sc

    best_tri: tuple[float, tuple[str, str, str]] | None = None
    for a in sorted(adj):
        for b in sorted(adj[a]):
            if b <= a:
                continue
            for c in sorted(set(adj[a]) & set(adj[b])):
                if c <= b:
                    continue
                min_sc = min(adj[a][b], adj[b][c], adj[a][c])
                span = max(exp_dg[a], exp_dg[b], exp_dg[c]) - min(exp_dg[a], exp_dg[b], exp_dg[c])
                # Prefer high LOMAP similarity (>= 0.5) AND nontrivial experimental ΔΔG span
                rank_score = min_sc * 2.0 + min(span, 3.0) * 0.5
                if best_tri is None or rank_score > best_tri[0]:
                    best_tri = (rank_score, (a, b, c))

    if best_tri is None:
        raise RuntimeError("No closed triangle found in edge network with experimental dG values.")
    a, b, c = best_tri[1]
    return [(a, b), (b, c), (c, a)]


def _strip_caps_pdb(src_pdb: Path, dst_pdb: Path) -> None:
    lines = []
    for ln in src_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")) and ln[17:20].strip() in {"ACE", "NME", "NMA"}:
            continue
        lines.append(ln)
    dst_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _extract_ligand_files(ligands_sdf: Path, lig_id: str, out_dir: Path) -> tuple[Path, Path]:
    from rdkit import Chem

    suppl = Chem.SDMolSupplier(str(ligands_sdf), removeHs=False, sanitize=False)
    target_mol = None
    for m in suppl:
        if m is None:
            continue
        name = m.GetProp("_Name").strip() if m.HasProp("_Name") else ""
        if name == lig_id:
            target_mol = m
            break
    if target_mol is None:
        raise KeyError(f"Ligand {lig_id!r} not found in {ligands_sdf}")

    sdf_path = out_dir / f"{lig_id}.sdf"
    w = Chem.SDWriter(str(sdf_path))
    w.write(target_mol)
    w.close()

    mol2_path = out_dir / f"{lig_id}.mol2"
    if not mol2_path.is_file():
        _run(["obabel", str(sdf_path), "-O", str(mol2_path)])
    return sdf_path, mol2_path


def _extract_ligand_mol2(ligands_sdf: Path, lig_id: str, out_dir: Path) -> Path:
    _, mol2_path = _extract_ligand_files(ligands_sdf, lig_id, out_dir)
    return mol2_path


def _prepare_cofactor_file(tdir: Path, out_dir: Path, *, prefer_sdf: bool = False) -> Path | None:
    """Detect optional target cofactor (e.g. EG5 ADP in 01_protein/crd/cofactor.sdf)."""
    crd = tdir / "01_protein" / "crd"
    for cand_name in ("cofactor.sdf", "cofactor.mol2"):
        src = crd / cand_name
        if not src.is_file():
            continue
        if src.suffix.lower() == ".mol2":
            return src
        if prefer_sdf:
            return src
        dst_mol2 = out_dir / "cofactor.mol2"
        if not dst_mol2.is_file():
            _run(["obabel", str(src), "-O", str(dst_mol2)])
        return dst_mol2
    return None


def _patch_fep_for_blackwell(
    fep_root: Path,
    *,
    window_ns: float,
    n_windows: int,
    omp_threads: int,
    hmr: bool = True,
    cutoff_nm: float = 1.0,
    nstdhdl: int = 250,
    parallel_windows: int = 1,
    vdw_potential_switch: bool = True,
    adaptive_windows: bool = False,
    schedule_mode: str = "scurve",
) -> dict[str, Any]:
    """Delegate FEP hardware hardening & Blackwell sm_120 acceleration natively to MolDarwin PRISM."""
    mol_lab = Path(os.environ.get("MOL_LAB_ROOT", "/data3/zx/mol-lab-vnext"))
    if str(mol_lab) not in sys.path:
        sys.path.insert(0, str(mol_lab))
    from prism.physics_readout import patch_prism_fep_for_hardware

    return patch_prism_fep_for_hardware(
        fep_root,
        prod_ns=window_ns,
        n_windows=n_windows,
        omp_threads=omp_threads,
        unbound_on_cpu=False,
        hmr=hmr,
        min_cutoff_nm=cutoff_nm,
        nstdhdl=nstdhdl,
        bonded_gpu=False,
        parallel_windows=parallel_windows,
        vdw_potential_switch=vdw_potential_switch,
        adaptive_windows=adaptive_windows,
        schedule_mode=schedule_mode,
    )


def run_fep_edge(
    *,
    receptor_pdb: Path,
    lig_a_id: str,
    lig_a_mol2: Path,
    lig_b_id: str,
    lig_b_mol2: Path,
    edge_dir: Path,
    gpu_id: int,
    gpu_ids: list[int] | None = None,
    window_ns: float,
    n_windows: int,
    omp_threads: int,
    mol_lab: Path,
    ledger_dir: Path,
    exp_ddg: float,
    parallel_legs: bool = False,
    hmr: bool = True,
    cutoff_nm: float = 1.0,
    nstdhdl: int = 250,
    parallel_windows: int = 3,
    ff_cache_dir: Path | None = None,
    lff: str = "gaff2",
    charge_strategy: str = "none",
    crystal_water: str = "pocket",
    cofactor_path: Path | None = None,
    vdw_potential_switch: bool = True,
    adaptive_windows: bool = False,
    schedule_mode: str = "scurve",
    verify_protonation_ph: float | None = 7.4,
) -> dict[str, Any]:
    edge_dir.mkdir(parents=True, exist_ok=True)
    fep_root = edge_dir / "GMX_PROLIG_FEP"
    t0 = time.monotonic()

    # Fast-path resume: if this edge already completed with a converged summary,
    # reuse it directly without touching its MDPs/ITPs or re-running GROMACS.
    summary_out = edge_dir / "prism_fep_summary.json"
    if summary_out.is_file():
        try:
            existing_summary = json.loads(summary_out.read_text(encoding="utf-8"))
            existing_entries = (
                existing_summary.get("fep_results")
                or existing_summary.get("fep")
                or existing_summary.get("results")
                or existing_summary.get("records")
                or []
            )
            rec0 = existing_entries[0] if isinstance(existing_entries, list) and existing_entries else existing_summary
            if bool(rec0.get("converged", False)) and (
                rec0.get("ddg_kcal_mol", rec0.get("delta_delta_g_kcal_mol")) is not None
            ):
                ddg_pred = rec0.get("ddg_kcal_mol", rec0.get("delta_delta_g_kcal_mol"))
                ddg_err = rec0.get("ddg_err_kcal_mol", rec0.get("ddg_std_kcal_mol"))
                hyst = rec0.get("hysteresis_kcal_mol")
                overlap = rec0.get("min_phase_space_overlap", rec0.get("phase_space_overlap"))
                topo_audit = rec0.get("topology_l0_audit")
                topo_ok = True if not isinstance(topo_audit, dict) else bool(topo_audit.get("passed", True))
                abs_err = round(abs(float(ddg_pred) - exp_ddg), 4)
                l0_pass = (
                    topo_ok
                    and (hyst is None or float(hyst) <= 1.5)
                    and (overlap is None or float(overlap) >= 0.03)
                )
                return {
                    "edge": f"{lig_a_id}->{lig_b_id}",
                    "from_id": lig_a_id,
                    "to_id": lig_b_id,
                    "exp_ddg_kcal_mol": round(exp_ddg, 4),
                    "pred_ddg_kcal_mol": round(float(ddg_pred), 4),
                    "pred_ddg_err_kcal_mol": round(float(ddg_err), 4) if ddg_err is not None else None,
                    "abs_error_kcal_mol": abs_err,
                    "hysteresis_kcal_mol": hyst,
                    "min_phase_space_overlap": overlap,
                    "topology_l0_passed": topo_ok,
                    "topology_l0_audit": topo_audit,
                    "converged": True,
                    "l0_passed": l0_pass,
                    "wall_s": 0.0,
                    "resumed_from_summary": True,
                    "summary_path": str(summary_out),
                }
        except Exception:
            pass

    gpu_pool = [int(g) for g in gpu_ids] if gpu_ids else [int(gpu_id)]
    primary_gpu = gpu_pool[0]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(primary_gpu)
    env["PRISM_TARGET_GPU_ID"] = str(primary_gpu)
    env["PRISM_GPU_IDS"] = ",".join(str(g) for g in gpu_pool)
    env["PRISM_GPU_ID"] = "0"
    env["PRISM_NUM_GPUS"] = str(len(gpu_pool))
    env["PRISM_PARALLEL_WINDOWS"] = str(max(1, int(parallel_windows)))
    env["PRISM_OMP_THREADS"] = str(omp_threads)
    env["PRISM_MDRUN_UPDATE_MODE"] = "cpu"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if ff_cache_dir is not None:
        env["PRISM_LIGAND_FF_CACHE"] = str(ff_cache_dir)

    # Pre-flight L0+ edge audit (protonation consistency + complexity/bridge suggestion + 5 A water proximity)
    protonation_audit: dict[str, Any] | None = None
    preflight_audit: dict[str, Any] | None = None
    try:
        from prism.physics_readout import preflight_fep_edge_and_suggest_bridge

        preflight_audit = preflight_fep_edge_and_suggest_bridge(
            lig_a_mol2,
            lig_b_mol2,
            from_id=lig_a_id,
            to_id=lig_b_id,
            receptor_pdb=receptor_pdb,
            cofactor_path=cofactor_path,
        )
    except Exception:
        preflight_audit = None
    if verify_protonation_ph is not None:
        try:
            prism_pkg = str(mol_lab / "prism")
            if prism_pkg not in sys.path:
                sys.path.insert(0, prism_pkg)
            from prism.fep.modeling.protonation import audit_fep_pair_protonation

            protonation_audit = audit_fep_pair_protonation(
                lig_a_mol2, lig_b_mol2, ph=float(verify_protonation_ph)
            )
        except Exception:
            protonation_audit = None

    # Step 1: Build PRISM FEP scaffold (skip if already built; cap OpenMP during sqm/antechamber)
    if not (fep_root / "bound" / "repeat1" / "run_prod_standard.sh").exists():
        build_env = dict(env)
        build_env["OMP_NUM_THREADS"] = "2"
        prism_cmd = [
            "prism",
            str(receptor_pdb),
            str(lig_a_mol2),
            "--fep",
            "--mutant", str(lig_b_mol2),
            "-o", str(edge_dir),
            "-lff", str(lff),
            "--charge-strategy", str(charge_strategy),
            "--crystal-water", str(crystal_water),
        ]
        if cofactor_path is not None and cofactor_path.is_file():
            prism_cmd.extend(["--cofactor", str(cofactor_path)])
        _run(
            prism_cmd,
            env=build_env,
            log_path=edge_dir / "prism_fep_build.log",
        )

    active_cutoff = float(cutoff_nm)
    patch_info = _patch_fep_for_blackwell(
        fep_root,
        window_ns=window_ns,
        n_windows=n_windows,
        omp_threads=omp_threads,
        hmr=hmr,
        cutoff_nm=active_cutoff,
        nstdhdl=nstdhdl,
        parallel_windows=parallel_windows,
        vdw_potential_switch=vdw_potential_switch,
        adaptive_windows=adaptive_windows,
        schedule_mode=schedule_mode,
    )
    eff_n_windows = int(patch_info.get("n_windows", n_windows))

    # Step 2: Run legs cleanly with automatic cutoff escalation (1.0 -> 1.2 -> 1.4 nm)
    # only if an extra-large ligand triggers a grompp excluded-atom > cutoff error.
    import concurrent.futures

    def _run_leg(leg: str) -> None:
        nonlocal patch_info, active_cutoff
        leg_dir = fep_root / leg / "repeat1"
        done_xvg = [
            p for p in leg_dir.glob("window_*/prod.log")
            if "Finished mdrun" in p.read_text(encoding="utf-8", errors="ignore")
        ]
        if len(done_xvg) < eff_n_windows:
            leg_env = dict(env)
            if leg == "unbound" and patch_info.get("unbound_on_cpu"):
                leg_env["CUDA_VISIBLE_DEVICES"] = ""
                leg_env["PRISM_TARGET_GPU_ID"] = ""
            for next_cutoff in (active_cutoff, 1.2, 1.4):
                if next_cutoff > active_cutoff:
                    active_cutoff = next_cutoff
                    patch_info = _patch_fep_for_blackwell(
                        fep_root,
                        window_ns=window_ns,
                        n_windows=eff_n_windows,
                        omp_threads=omp_threads,
                        hmr=hmr,
                        cutoff_nm=active_cutoff,
                        nstdhdl=nstdhdl,
                        parallel_windows=parallel_windows,
                        vdw_potential_switch=vdw_potential_switch,
                        adaptive_windows=False,
                        schedule_mode=schedule_mode,
                    )
                try:
                    if not (leg_dir / "build" / "npt.gro").exists() and (leg_dir / "run_build_equil.sh").exists():
                        _run(
                            ["bash", str(leg_dir / "run_build_equil.sh")],
                            env=leg_env,
                            cwd=leg_dir,
                            log_path=edge_dir / f"fep_{leg}_equil.log",
                        )
                    prod_env = dict(leg_env)
                    if len(gpu_pool) > 1 and not (leg == "unbound" and patch_info.get("unbound_on_cpu")):
                        prod_env.pop("CUDA_VISIBLE_DEVICES", None)
                    _run(
                        ["bash", str(leg_dir / "run_prod_standard.sh")],
                        env=prod_env,
                        cwd=leg_dir,
                        log_path=edge_dir / f"fep_{leg}_run.log",
                    )
                    break
                except RuntimeError as exc:
                    err_txt = str(exc).lower()
                    if "excluded" in err_txt and "half the shortest box" not in err_txt and next_cutoff < 1.4:
                        continue
                    raise

    if parallel_legs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(_run_leg, leg) for leg in ("unbound", "bound")]
            for fut in futs:
                fut.result()
    else:
        for leg in ("unbound", "bound"):
            _run_leg(leg)

    # Step 3: Official PRISM MBAR_alchemlyb readout + ledger commit
    ro_dir = edge_dir / "readout"
    ro_dir.mkdir(parents=True, exist_ok=True)
    summary_out = edge_dir / "prism_fep_summary.json"
    prism_runner = str(mol_lab / "prism" / "runner.py")
    gmx_bin = env.get("GMX_BIN", shutil.which("gmx") or "gmx")
    _run(
        [
            sys.executable,
            prism_runner,
            "readout",
            "--output-dir", str(ro_dir),
            "--summary-out", str(summary_out),
            "--gmx-bin", gmx_bin,
            "--ledger-dir", str(ledger_dir),
            "--fep-dir", str(fep_root),
            "--from-id", lig_a_id,
            "--to-id", lig_b_id,
            "--json",
        ],
        env=env,
        log_path=edge_dir / "prism_fep_readout.log",
    )

    summary = json.loads(summary_out.read_text(encoding="utf-8"))
    fep_entries = (
        summary.get("fep_results")
        or summary.get("fep")
        or summary.get("results")
        or summary.get("records")
        or []
    )
    rec = fep_entries[0] if isinstance(fep_entries, list) and fep_entries else summary
    ddg_pred = rec.get("ddg_kcal_mol", rec.get("delta_delta_g_kcal_mol"))
    ddg_err = rec.get("ddg_err_kcal_mol", rec.get("ddg_std_kcal_mol"))
    hyst = rec.get("hysteresis_kcal_mol")
    overlap = rec.get("min_phase_space_overlap", rec.get("phase_space_overlap"))
    converged = bool(rec.get("converged", False))
    topo_audit = rec.get("topology_l0_audit")
    topo_ok = True if not isinstance(topo_audit, dict) else bool(topo_audit.get("passed", True))

    abs_err = round(abs(float(ddg_pred) - exp_ddg), 4) if ddg_pred is not None else None
    l0_pass = (
        converged
        and topo_ok
        and (hyst is None or float(hyst) <= 1.5)
        and (overlap is None or float(overlap) >= 0.03)
    )

    from prism.physics_readout import audit_fep_physics_l0_plus, record_fep_calibration_to_ledger

    l0_plus_audit = audit_fep_physics_l0_plus(
        edge_dir,
        expected_cofactor=bool(cofactor_path is not None),
    )

    edge_payload = {
        "edge": f"{lig_a_id}->{lig_b_id}",
        "from_id": lig_a_id,
        "to_id": lig_b_id,
        "exp_ddg_kcal_mol": round(exp_ddg, 4),
        "pred_ddg_kcal_mol": round(float(ddg_pred), 4) if ddg_pred is not None else None,
        "pred_ddg_err_kcal_mol": round(float(ddg_err), 4) if ddg_err is not None else None,
        "abs_error_kcal_mol": abs_err,
        "hysteresis_kcal_mol": hyst,
        "min_phase_space_overlap": overlap,
        "topology_l0_passed": topo_ok,
        "topology_l0_audit": topo_audit,
        "physics_l0_plus_audit": l0_plus_audit,
        "preflight_audit": preflight_audit,
        "protonation_audit": protonation_audit,
        "converged": converged,
        "l0_passed": l0_pass,
        "n_windows_used": eff_n_windows,
        "gpu_pool": gpu_pool,
        "schedule_mode": schedule_mode,
        "wall_s": round(time.monotonic() - t0, 2),
        "patch_info": patch_info,
        "summary_path": str(summary_out),
    }
    try:
        edge_payload["ledger_calibration"] = record_fep_calibration_to_ledger(
            ledger_dir,
            edge_payload,
            protonation_audit=protonation_audit,
            preflight_audit=preflight_audit,
        )
    except Exception:
        pass
    return edge_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Tier-3 Closed-Cycle Alchemical RBFE FEP Runner")
    parser.add_argument("--target", required=True)
    vault_default = Path(os.environ.get("MOL_LAB_VAULT_ROOT", "/data3/zx/mol-lab-vault"))
    data_default = (
        vault_default / "datasets/plbenchmarks/data"
        if (vault_default / "datasets/plbenchmarks/data").exists()
        else Path("/data3/zx/mol-lab-vnext/datasets/plbenchmarks/data")
    )
    parser.add_argument("--data-root", type=Path, default=data_default)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--gpus", type=str, default=None, help="Optional comma-separated GPU pool for a single edge (e.g. '0,1,2')")
    parser.add_argument("--window-ns", type=float, default=0.5, help="Production time per lambda window (ns)")
    parser.add_argument("--n-windows", type=int, default=21, help="Coupled soft-core lambda windows (default 21 => dLambda=0.05)")
    parser.add_argument("--max-edges", type=int, default=None, help="Optional edge cap (e.g. 1 for smoke test)")
    parser.add_argument("--omp-threads", type=int, default=4)
    parser.add_argument("--parallel-windows", type=int, default=3, help="Concurrent lambda windows per GPU (default 3 on >=48 GB GPUs)")
    parser.add_argument("--cutoff-nm", type=float, default=1.0, help="Initial nonbonded cutoff (auto-escalates 1.0->1.2->1.4 on grompp exclusion error)")
    parser.add_argument("--nstdhdl", type=int, default=250, help="dH/dlambda stride during production (default 250 = 1.0 ps at 4 fs)")
    parser.add_argument("--no-hmr", action="store_true", help="Disable HMR 4 fs and revert to 2 fs integration")
    parser.add_argument("--lff", choices=["gaff2", "openff"], default="gaff2", help="Ligand force field (gaff2 or openff Sage 2.2 + NAGL)")
    parser.add_argument("--charge-strategy", choices=["none", "mean", "ref", "mut"], default="none", help="Hybrid common-atom charge strategy (default: none)")
    parser.add_argument("--crystal-water", choices=["pocket", "all", "none"], default="pocket", help="Crystal water retention policy (default: pocket)")
    parser.add_argument("--schedule-mode", choices=["scurve", "blended_scurve", "cosine", "linear"], default="scurve", help="Lambda spacing distribution (default: scurve)")
    parser.add_argument("--verify-protonation-ph", type=float, default=7.4, help="Physiological pH for Dimorphite-DL protonation audit (default: 7.4)")
    parser.add_argument("--adaptive-windows", action="store_true", help="Adapt lambda window count (12/16/21/24) to perturbation size")
    parser.add_argument("--no-potential-switch", action="store_true", help="Disable LJ Potential-switch modifier")
    parser.add_argument("--no-cofactor", action="store_true", help="Skip automatic target cofactor.sdf inclusion")
    parser.add_argument("--parallel-legs", action="store_true", help="Run unbound and bound legs concurrently on the same GPU (best for <=2 GPUs)")
    parser.add_argument("--edges", nargs="*", help="Optional explicit edges A:B B:C C:A")
    args = parser.parse_args()

    mol_lab = Path(os.environ.get("MOL_LAB_ROOT", "/data3/zx/mol-lab-vnext"))
    if str(mol_lab) not in sys.path:
        sys.path.insert(0, str(mol_lab))
    tdir, exp_dg, all_edges = _load_target_data(args.data_root, args.target)

    if args.edges:
        chosen = [tuple(e.split(":", 1)) for e in args.edges]
    else:
        chosen = _select_best_triangle(exp_dg, all_edges)
    if args.max_edges is not None:
        chosen = chosen[: args.max_edges]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prep_dir = args.out_dir / "prep"
    prep_dir.mkdir(parents=True, exist_ok=True)
    ledger_dir = args.out_dir / "ledger"
    ledger_dir.mkdir(parents=True, exist_ok=True)

    receptor_pdb = prep_dir / "receptor_prism.pdb"
    _strip_caps_pdb(tdir / "01_protein" / "crd" / "protein.pdb", receptor_pdb)

    ligands_sdf = tdir / "02_ligands" / "ligands.sdf"
    needed_ligs = sorted({x for a, b in chosen for x in (a, b)})
    prefer_sdf = args.lff == "openff"
    lig_file_map: dict[str, Path] = {}
    for lid in needed_ligs:
        sdf_p, mol2_p = _extract_ligand_files(ligands_sdf, lid, prep_dir)
        lig_file_map[lid] = sdf_p if prefer_sdf else mol2_p

    cofactor_path = None if args.no_cofactor else _prepare_cofactor_file(tdir, prep_dir, prefer_sdf=prefer_sdf)

    gpu_pool = (
        [int(tok.strip()) for tok in args.gpus.split(",") if tok.strip()]
        if args.gpus
        else [int(args.gpu)]
    )
    ff_cache_dir = prep_dir / "_ligand_ff_cache"
    results: list[dict[str, Any]] = []
    for lig_a, lig_b in chosen:
        exp_ddg = exp_dg[lig_b] - exp_dg[lig_a]
        res = run_fep_edge(
            receptor_pdb=receptor_pdb,
            lig_a_id=lig_a,
            lig_a_mol2=lig_file_map[lig_a],
            lig_b_id=lig_b,
            lig_b_mol2=lig_file_map[lig_b],
            edge_dir=args.out_dir / f"edge_{lig_a}_to_{lig_b}",
            gpu_id=gpu_pool[0],
            gpu_ids=gpu_pool,
            window_ns=args.window_ns,
            n_windows=args.n_windows,
            omp_threads=args.omp_threads,
            mol_lab=mol_lab,
            ledger_dir=ledger_dir,
            exp_ddg=exp_ddg,
            parallel_legs=bool(args.parallel_legs),
            hmr=not bool(args.no_hmr),
            cutoff_nm=float(args.cutoff_nm),
            nstdhdl=int(args.nstdhdl),
            parallel_windows=int(args.parallel_windows),
            ff_cache_dir=ff_cache_dir,
            lff=args.lff,
            charge_strategy=args.charge_strategy,
            crystal_water=args.crystal_water,
            cofactor_path=cofactor_path,
            vdw_potential_switch=not bool(args.no_potential_switch),
            adaptive_windows=bool(args.adaptive_windows),
            schedule_mode=args.schedule_mode,
            verify_protonation_ph=args.verify_protonation_ph,
        )
        results.append(res)

    # Thermodynamic cycle closure check if 3-edge cycle A->B->C->A + weighted MLE reconciliation
    cycle_closure = None
    if len(results) == 3 and all(r["pred_ddg_kcal_mol"] is not None for r in results):
        if results[0]["to_id"] == results[1]["from_id"] and results[1]["to_id"] == results[2]["from_id"] and results[2]["to_id"] == results[0]["from_id"]:
            cycle_closure = round(abs(sum(float(r["pred_ddg_kcal_mol"]) for r in results)), 4)

    from prism.physics_readout import solve_cycle_closure_mle

    mle_summary = solve_cycle_closure_mle(results)
    mle_edge_map = {e["edge"]: e["mle_ddg_kcal_mol"] for e in mle_summary.get("edges", [])}
    mle_abs_errs = [
        abs(float(mle_edge_map[r["edge"]]) - float(r["exp_ddg_kcal_mol"]))
        for r in results
        if r["edge"] in mle_edge_map and r.get("exp_ddg_kcal_mol") is not None
    ]
    mle_mue = round(sum(mle_abs_errs) / len(mle_abs_errs), 4) if mle_abs_errs else None
    mle_rmse = round(math.sqrt(sum(e * e for e in mle_abs_errs) / len(mle_abs_errs)), 4) if mle_abs_errs else None

    abs_errs = [float(r["abs_error_kcal_mol"]) for r in results if r["abs_error_kcal_mol"] is not None]
    mue = round(sum(abs_errs) / len(abs_errs), 4) if abs_errs else None
    rmse = round(math.sqrt(sum(e * e for e in abs_errs) / len(abs_errs)), 4) if abs_errs else None

    report = {
        "schema": "md-tier3-rbfe-cycle-report/1",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "target": args.target,
        "lff": args.lff,
        "charge_strategy": args.charge_strategy,
        "crystal_water": args.crystal_water,
        "cofactor": str(cofactor_path) if cofactor_path else None,
        "window_ns": args.window_ns,
        "n_windows": args.n_windows,
        "adaptive_windows": bool(args.adaptive_windows),
        "n_edges": len(results),
        "n_l0_passed": sum(1 for r in results if r["l0_passed"]),
        "mue_kcal_mol": mue,
        "rmse_kcal_mol": rmse,
        "mle_mue_kcal_mol": mle_mue,
        "mle_rmse_kcal_mol": mle_rmse,
        "cycle_closure_error_kcal_mol": cycle_closure,
        "cycle_closure_mle": mle_summary,
        "total_gpu_hours": round(sum(r["wall_s"] for r in results) / 3600.0, 4),
        "edges": results,
    }
    out_path = args.out_dir / "tier3_rbfe_cycle_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
