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
- For GROMACS 2026 GPU runs (`--harden-gmx2026`):
  - Ensure `#ifdef POSRES` `#include "posre_LIG.itp"` is staged, run steepest-descent EM with `-pme cpu` and `-r`, and run NVT/NPT/MD on `-nb gpu -pme gpu -bonded gpu -update gpu`.
  - Keep dummy-atom (`DUM_*`) masses invariant in `hybrid.itp`, set finite `prod_ns`, and set `calc-lambda-neighbors = -1` on FEP production MDPs.

## 3. Detached GPU & Real PRISM 1.2.0 CLI Execution

- Use `prism/runner.py` subcommands matching real PRISM 1.2.0 syntax:
  - `md`: `prism -pf <protein.pdb> -lf <ligand.sdf> -o <out>`
  - `fep`: `prism -pf <protein.pdb> -lf <ref.sdf> --fep --mutant <mut.sdf> -o <out>` (or `--fep-analyze`)
  - `generate` & `prepare-md`: generate 3D candidates and export verified 3D+H `ligands/*.sdf` (`EMPTY_PREPARE_MD_OUTPUT` fails closed on zero valid exports).
- Lease GPU slot(s) via `md-gpu` and execute long trajectories detached via `md-job` (`status`/`wait`).

## 4. Raw Readout, Positive Control Gate & Receipt

- Extract raw GROMACS trajectories and `bound`/`unbound` `window_*/dhdl.xvg` files via `prism/runner.py readout` into `prism_summary.json` (`md-prism-summary/1`).
- Audit positive crystal control replicas (`>= 2` seeds, median tail RMSD `<= 2.5` Å, median pocket occupancy `>= 0.80`); if the control fails, demote all records to `converged=false` (`protocol_control_failed`) so `md-bridge prism-to-cat` records diagnostic `predicted_model` rather than false `measured_here` unbinding.
- Return a compact `md-subagent-receipt/1` JSON (`<=3072` bytes UTF-8) with job IDs, artifact SHA-256 digests, convergence metrics, warnings, and `trace_path`.
