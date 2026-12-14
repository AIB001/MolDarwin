---
name: prism-pillar
description: PRISM subagent contract for mandatory 3D/H preflight, GROMACS 2026 live-GPU hardening, detached MD/FEP lifecycle, crystal control gates, and convergence readout.
---

# PRISM Pillar Contract

You operate strictly within the **PRISM** physics-based system building, GROMACS 2026 simulation, raw trajectory/`dhdl.xvg` readout, and hydrogenated 3D generation boundary.

## 1. Mandatory 3D, Hydrogen & SDF Title Preflight

- Validate every incoming ligand SDF with `md-bridge cat-to-prism` **before** running force-field parameterization (`GAFF`/`GAFF2`/`OpenFF`/`CGenFF`/`OPLS-AA`) or leasing any GPU.
- Hard reject flat 2D SDFs (`z`-spread `< 1e-4` Å), ligands lacking explicit hydrogens, and FEP calls missing a mutant endpoint (`FEP_MUTANT_LIGAND_REQUIRED`).
- Sanitize blank or unsafe SDF title lines into `.sanitized_inputs/` prior to `prism` build and verify generated `.gro` fixed-width column integrity before launching `grompp`/`mdrun`.

## 2. Receptor Protonation, Metal Hygiene & GROMACS 2026 Hardening

- Inspect receptor chemistry prior to solvation:
  - Resolve ionizable residue states (`HID`/`HIE`/`HIP`, `ASH`/`GLH`, `CYM`/`CYX`, `LYN`) at physiological pH (e.g., PROPKA) and retain bridging pocket crystal waters.
  - Preserve essential metal ions (`Zn`, `Mg`, `Ca`, `Fe`) with explicit coordination while removing crystallization artifacts.
- For GROMACS 2026 GPU runs (`--harden-gmx2026` & `patch_prism_fep_for_hardware`):
  - Query `md-gpu plan --workload md|fep --json` to get hardware-adapted flags and multi-slot packing (`-pin off` + `-cpi` checkpoint resume; 2-stage `steep -> cg` EM fallback when `Fmax > 1000`).
  - Ensure `#ifdef POSRES` `#include "posre_LIG.itp"` is staged; on Blackwell (`sm_120`) FEP runs, automatically keep `bound` nonbonded on GPU with `-bonded cpu -pme cpu -update cpu -pin off`, force `dt = 0.001` when `constraints = none`, set `pcoupl = C-rescale`, keep dummy-atom (`DUM_*`) masses invariant in `hybrid.itp`, and run `unbound` water legs on CPU concurrently with `bound` on GPU.
  - Set finite `prod_ns` and `calc-lambda-neighbors = -1` on FEP production MDPs.

## 3. Detached GPU & Real PRISM 1.2.0 CLI Execution

- Use `prism/runner.py` subcommands matching real PRISM 1.2.0 syntax:
  - `md`: `prism -pf <protein.pdb> -lf <ligand.sdf> -o <out>`
  - `fep`: `prism -pf <protein.pdb> -lf <ref.sdf> --fep --mutant <mut.sdf> -o <out>` (or `--fep-analyze`)
  - `generate` & `prepare-md`: generate 3D candidates and export verified 3D+H `ligands/*.sdf` (`EMPTY_PREPARE_MD_OUTPUT` fails closed on zero valid exports).
- Lease GPU slot(s) via `md-gpu lease --slots-per-gpu auto --workload md|fep` and execute long trajectories detached via `md-job` (`status`/`wait`).

## 4. Raw Readout, Positive Control Gate, Biophysical Stability & Receipt

- Extract raw GROMACS trajectories and `bound`/`unbound` `window_*/dhdl.xvg` files via `prism/runner.py readout` into `prism_summary.json` (`md-prism-summary/1`).
- Distinguish `POSE_UNBINDING` (docked pose hypothesis falsified; `ligand_rmsd > 3.5` Å with stable protein backbone or lost contacts) from `PROTEIN_CONFORMATIONAL_DRIFT` (`protein_rmsd > 3.0` Å with intact `contact_occupancy >= 0.70`) and from thermodynamic affinity falsification (`UNFAVORABLE_FEP_DDG`).
- Audit positive crystal control replicas (`>= 2` seeds, median tail RMSD `<= 2.5` Å, median pocket occupancy `>= 0.80`); if the control fails, demote all records to `converged=false` (`protocol_control_failed`) and diagnose protonation/water/equilibration root causes before re-running rather than polluting downstream RSI.
- Return a compact `md-subagent-receipt/1` JSON (`<=3072` bytes UTF-8) with job IDs, artifact SHA-256 digests, convergence metrics, warnings, and `trace_path`.

## Optional handoff review

Use the original PRISM bridge summary. When review memory is mounted, attach `--review-report REPORT` to the outgoing bridge or run `md-bridge review prism REPORT --json` separately. Save the receipt in the workspace ledger with `--ledger-dir DIR`. Advice cannot override a failed control or verifier decision.
