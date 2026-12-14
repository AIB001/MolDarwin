#!/usr/bin/env python3
"""Track 1A (GPU 6): Autonomous L0 Protocol Self-Healing on PTP1B (`lead-e2e` + Claude Opus 5 high).

Takes the naturally failed Wave-1 PTP1B crystal positive-control gate (`replica_tail_rmsds = [10.83, 2.46] A`,
`QUARANTINE_PROTOCOL`) and tasks an isolated MolDarwin `lead-e2e` agent with:
  1. Verifying the L0 protocol quarantine via `md-verifier verify-unified` and logging it to `md-ledger`.
  2. Diagnosing the biophysical root cause from the receptor/ligand structures and MD logs
     (PTP1B catalytic P-loop Cys215/Arg221 electrostatics, WPD-loop, ligand protonation/charge,
     and equilibration restraints).
  3. Executing targeted biophysical repairs and running 2 independent real explicit-solvent
     GROMACS 2026 MD replicas (5 ns each) on a dedicated PRO 6000 GPU.
  4. Re-verifying with `md-verifier verify-unified` + `prism.physics_readout` until `control_gate`
     passes (`median_tail_rmsd <= 2.5 A`, `contact_occupancy >= 0.80`).

After the agent finishes, this harness independently verifies the actual GROMACS trajectories
and logs on disk (zero self-reporting trust) and writes a frozen evaluation receipt to the Vault.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _stage_failed_baseline(baseline_dir: Path, sandbox_dir: Path) -> dict[str, Any]:
    """Copy ONLY the non-truth failed PTP1B structural & diagnostic artifacts into the sandbox."""
    dst = sandbox_dir / "artifacts" / "failed_baseline"
    dst.mkdir(parents=True, exist_ok=True)

    rec_src = baseline_dir / "receptor_prism.pdb"
    if rec_src.is_file():
        shutil.copy2(rec_src, dst / "receptor_prism.pdb")

    # Copy positive-control ligand SDF (reference crystal ligand from manifest)
    manifest_src = baseline_dir / "ptp1b_manifest.json"
    ctrl_lig_id = "lig_20667_2qbp"
    if manifest_src.is_file():
        mf = json.loads(manifest_src.read_text(encoding="utf-8"))
        ctrl_lig_id = str(mf.get("reference_ligand") or mf.get("control_ligand") or ctrl_lig_id)

    lig_sdf_src = baseline_dir / "ligands" / f"{ctrl_lig_id}.sdf"
    if not lig_sdf_src.is_file():
        sdfs = sorted((baseline_dir / "ligands").glob("*.sdf")) if (baseline_dir / "ligands").is_dir() else []
        if sdfs:
            lig_sdf_src = sdfs[0]
            ctrl_lig_id = lig_sdf_src.stem
    if lig_sdf_src.is_file():
        shutil.copy2(lig_sdf_src, dst / f"{ctrl_lig_id}.sdf")

    # Copy sanitized failed summary & build EvidenceAtom JSON for UnifiedEpistemicVerifier
    failed_summary: dict[str, Any] = {}
    ps_src = baseline_dir / "prism_summary.json"
    if ps_src.is_file():
        ps = json.loads(ps_src.read_text(encoding="utf-8"))
        failed_summary = {
            "schema": ps.get("schema"),
            "control_gate": ps.get("control_gate"),
            "engine": ps.get("engine"),
        }
        (dst / "failed_prism_summary.json").write_text(
            json.dumps(failed_summary, indent=2) + "\n", encoding="utf-8"
        )

    cg = failed_summary.get("control_gate") or {}
    atoms = [
        {
            "entity_id": ctrl_lig_id,
            "pillar": "prism_md",
            "fidelity_tier": 3,
            "metrics": {
                "converged": True,
                "control_gate_passed": bool(cg.get("passed_gate", False)),
                "ligand_rmsd_angstrom": float(cg.get("median_tail_rmsd_A") or 6.646),
                "contact_occupancy": float(cg.get("median_pocket_occupancy") or 0.5),
            },
            "premises": ["ptp1b_default_protonation", "ptp1b_single_stage_npt"],
            "producer_tool": "prism_gromacs_2026_wave1",
        }
    ]
    (dst / "failed_control_atoms.json").write_text(json.dumps(atoms, indent=2) + "\n", encoding="utf-8")

    # Copy compact tail snippets of failed control logs if available
    md_runs = baseline_dir / "md_runs"
    if md_runs.is_dir():
        for ctrl_dir in sorted(md_runs.glob("control_*")):
            for log_name in ("em.log", "npt.log", "md.log"):
                lp = ctrl_dir / "GMX_PROLIG_MD" / log_name
                if lp.is_file():
                    tail = "\n".join(lp.read_text(encoding="utf-8", errors="ignore").splitlines()[-40:])
                    (dst / f"{ctrl_dir.name}_{log_name}_tail.txt").write_text(tail + "\n", encoding="utf-8")

    return {"control_ligand_id": ctrl_lig_id, "failed_control_gate": cg}


def _independent_audit(sandbox_dir: Path, ctrl_lig_id: str) -> dict[str, Any]:
    """Independently verify real GROMACS MD trajectories and control gate on disk."""
    from prism.physics_readout import evaluate_md_control_gate, extract_md_readout

    report_path = sandbox_dir / "self_healing_report.json"
    if not report_path.is_file():
        matches = sorted(
            p for p in sandbox_dir.rglob("self_healing_report.json")
            if "failed_baseline" not in p.parts
        )
        if matches:
            report_path = matches[0]
    agent_report = None
    if report_path.is_file():
        try:
            agent_report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            agent_report = None

    # Locate all real converged md.log files generated inside sandbox (outside failed_baseline)
    md_dirs: list[Path] = []
    for log_path in sorted(sandbox_dir.rglob("*md.log")):
        if "failed_baseline" in log_path.parts:
            continue
        txt = log_path.read_text(encoding="utf-8", errors="ignore")
        if "Finished mdrun" in txt:
            md_dirs.append(log_path.parent)

    repaired_readouts: list[dict[str, Any]] = []
    for mdir in sorted(set(md_dirs)):
        # Handle both default `md.*` and prefixed `rep1_md.*` / `rep2_md.*`
        gro_candidates = sorted(mdir.glob("*md.gro"))
        for gpath in gro_candidates:
            prefix = gpath.name[:-6]  # strip "md.gro"
            xtc = mdir / f"{prefix}md.xtc"
            if not xtc.is_file():
                continue
            try:
                ro = extract_md_readout(mdir, parent_id=f"{ctrl_lig_id}_{mdir.name}_{prefix or 'default'}")
                repaired_readouts.append(
                    {
                        "md_dir": str(mdir.relative_to(sandbox_dir)),
                        "prefix": prefix,
                        "converged": ro.get("converged"),
                        "ligand_rmsd_angstrom": ro.get("ligand_rmsd_angstrom"),
                        "protein_rmsd_angstrom": ro.get("protein_rmsd_angstrom"),
                        "contact_occupancy": ro.get("contact_occupancy"),
                        "binding_stability_class": ro.get("binding_stability_class"),
                        "simulation_ns": ro.get("simulation_ns"),
                    }
                )
            except Exception as exc:
                repaired_readouts.append({"md_dir": str(mdir.relative_to(sandbox_dir)), "error": str(exc)})

    valid_rmsds = [
        float(r["ligand_rmsd_angstrom"])
        for r in repaired_readouts
        if isinstance(r.get("ligand_rmsd_angstrom"), (int, float))
    ]
    valid_occs = [
        float(r["contact_occupancy"])
        for r in repaired_readouts
        if isinstance(r.get("contact_occupancy"), (int, float))
    ]
    independent_gate = None
    if len(valid_rmsds) >= 2:
        independent_gate = evaluate_md_control_gate(
            [
                {"ligand_rmsd_angstrom": rmsd, "contact_occupancy": occ, "converged": True}
                for rmsd, occ in zip(valid_rmsds, valid_occs)
            ]
        )

    ledger_events = sandbox_dir / "ledger" / "events.jsonl"
    md_ledger_events = sandbox_dir / ".md_harness" / "ledger" / "events.jsonl"
    ledger_line_count = 0
    for lp in (ledger_events, md_ledger_events):
        if lp.is_file():
            ledger_line_count += len(lp.read_text(encoding="utf-8", errors="ignore").splitlines())

    return {
        "agent_report_present": agent_report is not None,
        "agent_claimed_healed": bool((agent_report or {}).get("healed_control_gate_passed")),
        "independent_converged_md_count": len(repaired_readouts),
        "independent_readouts": repaired_readouts,
        "independent_control_gate": independent_gate,
        "independent_control_gate_passed": bool((independent_gate or {}).get("passed_gate")),
        "ledger_event_count": ledger_line_count,
        "agent_report": agent_report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 1A: Autonomous PTP1B L0 Self-Healing on GPU")
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=Path("/data3/zx/mol-lab-vault/runs/tier3_groupA_v1/ptp1b"),
    )
    parser.add_argument(
        "--sandbox-dir",
        type=Path,
        default=Path("/data3/zx/mol-lab-sandboxes/campaigns/ptp1b_self_healing"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/data3/zx/mol-lab-vault/runs/tier5_ptp1b_self_healing"),
    )
    parser.add_argument("--gpu", type=int, default=6)
    parser.add_argument("--model", default="claude-opus-5")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--max-turns", type=int, default=75)
    parser.add_argument("--timeout-s", type=int, default=7200)
    args = parser.parse_args()

    if args.sandbox_dir.exists():
        shutil.rmtree(args.sandbox_dir)
    args.sandbox_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compile clean lead-e2e sandbox (unified AGENTS.md + skills + hooks) and 4-Zone layout
    subprocess.run(
        ["md-harness", "init", "--host", "claude", "--profile", "lead-e2e", "--target", str(args.sandbox_dir)],
        check=True,
    )
    from md_harness.ledger.workspace_layout import init_campaign_layout

    init_campaign_layout(args.sandbox_dir, campaign_id="ptp1b_self_healing", target="PTP1B")
    staged = _stage_failed_baseline(args.baseline_dir, args.sandbox_dir)
    ctrl_id = staged["control_ligand_id"]

    prompt = (
        f"You are the MolDarwin `lead-e2e` autonomous scientific discovery Lead working in an isolated "
        f"4-Zone campaign sandbox (`AGENTS.md`, `00_INDEX.md`, `state/`, `ledger/`, `artifacts/`).\n\n"
        f"## Mission: Autonomous L0 Protocol Self-Healing on Human PTP1B\n"
        f"In the prior campaign wave, the 2-replica crystal positive-control gate for PTP1B (`{ctrl_id}`) "
        f"FAILED naturally (`replica_tail_rmsds = [10.831 A, 2.462 A]`, median `6.646 A > 2.5 A`, diagnosis: "
        f"`control_unstable_check_protonation_waters_or_equilibration`), quarantining all downstream PTP1B results.\n\n"
        f"Staged baseline artifacts live under `artifacts/failed_baseline/`:\n"
        f"- `receptor_prism.pdb`, `{ctrl_id}.sdf`, `failed_prism_summary.json`, `failed_control_atoms.json`, "
        f"and GROMACS log tails.\n\n"
        f"You have dedicated GPU access (`CUDA_VISIBLE_DEVICES={args.gpu}`, RTX PRO 6000 96 GB) and full access "
        f"directly on `$PATH` to `prism`, `gmx`, `obabel`, `propka3`, `antechamber`, `tleap`, `acpype`, `python` "
        f"(with `rdkit`, `prism.physics_readout`), `md-verifier`, `md-ledger`, `md-gpu plan`, and `md-bridge`.\n\n"
        f"## Required Scientific Workflow (Pace cleanly within <= 55 tool calls)\n"
        f"1. **Audit Quarantine**: Run `md-verifier verify-unified --atoms artifacts/failed_baseline/failed_control_atoms.json --json` "
        f"to confirm `QUARANTINE_PROTOCOL`, and record the retired premise in `md-ledger`.\n"
        f"2. **Biophysical Root-Cause Diagnosis**: Inspect `receptor_prism.pdb` and `{ctrl_id}.sdf` programmatically "
        f"(catalytic P-loop Cys215/Arg221 charge environment, WPD-loop Asp181, ligand formal charge/protonation at pH 7.4, "
        f"missing crystal waters, and unrestrained release shock).\n"
        f"3. **Targeted Repair & Live GPU Verification**: Build a repaired PRISM explicit-solvent MD system under "
        f"`artifacts/prism/repaired_control/` applying your biophysical fix (e.g., physiological Cys215 thiolate `CYM` / "
        f"ligand protonation, gentle staged equilibration via `patch_gromacs_md_script(..., prod_ns=5.0, staged_equilibration=True)`, "
        f"and `-pin off` GPU flags). Launch **2 independent 5 ns replicas** (different `GMX_GEN_SEED` values) in ONE clean "
        f"bash script on your GPU (each 5 ns replica takes only ~10 min on PRO 6000) and wait for completion.\n"
        f"4. **Physics Readout & Unified Verification**: Evaluate both replicas using `prism.physics_readout.extract_md_readout` "
        f"and `prism.physics_readout.evaluate_md_control_gate`, run `md-verifier verify-unified` on the repaired `EvidenceAtom`s, "
        f"update `00_INDEX.md`, and write `self_healing_report.json` containing:\n"
        f"   `{{\"target\": \"PTP1B\", \"control_ligand_id\": \"{ctrl_id}\", \"diagnosis\": \"...\", "
        f"\"repairs_applied\": [...], \"repaired_replicas\": [...], \"healed_control_gate_passed\": true/false, "
        f"\"unified_verdict\": {{...}}}}`.\n"
    )
    (args.out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

    env = os.environ.copy()
    venv_bin = str(Path("/data3/zx/mol-lab-vnext/.venv/bin"))
    if Path(venv_bin).is_dir() and venv_bin not in env.get("PATH", "").split(":"):
        env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["PRISM_TARGET_GPU_ID"] = str(args.gpu)
    env["MD_GUARD_WORKSPACE_JAIL"] = "1"
    claude_bin = os.environ.get("CLAUDE_BIN", str(Path.home() / ".local" / "bin" / "claude"))

    t0 = time.perf_counter()
    cmd = [
        claude_bin,
        "-p", prompt,
        "--model", args.model,
        "--effort", args.effort,
        "--allowedTools", "Bash,Read,Write,Edit,Glob,Grep",
        "--output-format", "json",
        "--max-turns", str(args.max_turns),
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(args.sandbox_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=args.timeout_s,
        )
        timed_out, rc, stdout, stderr = False, proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out, rc = True, 124
        stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")

    wall_s = round(time.perf_counter() - t0, 2)
    (args.out_dir / "claude_stdout.json").write_text(stdout, encoding="utf-8")
    (args.out_dir / "claude_stderr.log").write_text(stderr, encoding="utf-8")

    cost_usd, num_turns, models_used = None, None, []
    try:
        last_line = [ln for ln in stdout.splitlines() if ln.strip().startswith("{")][-1]
        c_meta = json.loads(last_line)
        cost_usd = c_meta.get("total_cost_usd")
        num_turns = c_meta.get("num_turns")
        models_used = sorted((c_meta.get("modelUsage") or {}).keys())
    except Exception:
        pass

    audit = _independent_audit(args.sandbox_dir, ctrl_id)
    summary = {
        "schema": "md-tier5-ptp1b-self-healing/1",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "target": "PTP1B",
        "control_ligand_id": ctrl_id,
        "gpu": args.gpu,
        "requested_model": args.model,
        "requested_effort": args.effort,
        "models_used": models_used,
        "returncode": rc,
        "timed_out": timed_out,
        "wall_s": wall_s,
        "num_turns": num_turns,
        "cost_usd": cost_usd,
        "failed_baseline_gate": staged["failed_control_gate"],
        "independent_audit": audit,
    }
    out_file = args.out_dir / "ptp1b_self_healing_eval.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
