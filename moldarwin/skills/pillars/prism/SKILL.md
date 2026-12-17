---
name: prism-pillar
description: Choose a PRISM method for a scientific question, check inputs, manage GPU jobs, inspect controls and return traceable simulation or generation evidence.
---

# PRISM specialist

Use `md-harness call prism OPERATION` in the campaign workspace. For a catalogue `local_call` beginning with `prism-runner`, keep the operation and every following argument. For an inventory, run `md-harness call prism capabilities --json`. To inspect one choice, run `md-harness call prism capabilities --task pose-check --json` with a task ID below. The query requires no model, simulation or GPU lease. It describes interfaces and leaves machine availability unchecked.

Use `md-harness call prism OPERATION` for a single supported command. For repeated computations, use one process with `"$MOLDARWIN_PYTHON_BIN"` (or the Python executable beside `md-harness`), import `invoke` from `md_harness.dispatch.pillars` and call `invoke("prism", "native", ["fep-graph", "--params", json.dumps(params)])` for each input. Preserve every result in order in an artifact or one JSON object per line. Keep bridge checks, permissions and job supervision in effect.

## Select the method

State the question, selected method, inputs, available resources, expected evidence and main limitation. If the requested output already exists, start with `readout`. Choose the method that answers the question. There is no universal accuracy ranking or requirement for a separate MD job before every method. Each builder prepares its own inputs and drivers handle their required equilibration. Use a short MD check when pose or system stability is uncertain.

| Task ID | Choice | What to check |
| --- | --- | --- |
| `pose-check` | Short `md --config SHORT_MD_YAML` | Set a finite `simulation.production_time_ns` explicitly. Review early relaxation, contacts and receptor drift. A retained pose alone cannot establish binding. |
| `endpoint-score` | `mmpbsa` | Compare consistent endpoint estimates. The default uses one equilibrated frame. |
| `ensemble-score` | `mmpbsa --mmpbsa-traj NS` | The driver generates its own trajectory. Review actual frame selection, variation and sampling. |
| `stability` | `md` | Compare ligand and backbone RMSD, contact persistence, independent runs and positive controls over the chosen interval. |
| `relative-affinity` | `fep --fep-mode standard` | Use an ordered, mappable pair. Check independent lambda windows in both legs, uncertainty, overlap and hysteresis. |
| `affinity-alternative` | Conditional FEP or PMF | Check mapping, comparable paths and reference states. Resolve any review decision before dispatch. |
| `lambda-exchange` | `fep --fep-mode repex` | Exchange between compatible lambda windows of the same transformation. Confirm MPI support, exchange logs and mixing. |
| `path-profile` | `pmf` | Justify the coordinate and inspect the pulling stage, umbrella coverage, histogram overlap and profile uncertainty. |
| `enhanced-sampling` | `rest2` | Explore conformations of a tempered region. Inspect the ladder, all replica logs, exchanges and mixing. |
| `fep-network` | `readout` with repeated `--fep-dir A:B=DIR` | Preserve edge direction, anchor, uncertainty and cycle closure where cycles exist. |
| `generate`, `export-ligands` | `generate`, then `prepare-md RUN_DIR` | Verify model requirements, quality flags, hydrogenation and export counts. |

Read the task's `local_call` for the supported local route. A null `runner` identifies the original native API. Call registered JSON functions with `md-harness call prism native TASK --params JSON`. The native catalogue includes `forcefields`, `weights`, `ml-potential`, `namd-analysis`, `pmf-analysis` and `physics-audit`. Query `fep-graph`, `fep-bridge`, `fep-reconcile`, `hrex-preflight`, `hrex-exchange`, `selectivity`, `abfe`, `fep-hydration`, `mlmm-correction` or `mlip-backends` for the public Python entry and its prerequisites.

Use angstroms for `--metal-distance-cutoff` and `--crystal-water-cutoff`. Use nm for the separate FEP mapping option `--distance-cutoff`. Omit preparation flags to preserve YAML values. The alias `--keep-crystal-water` retains all crystal water.

## Intermediate ranking and alternatives to FEP

Use MM/PBSA between inexpensive screening and a smaller follow-up study. Preserve parent IDs. For existing outputs from one matched protocol, use the following command.

```bash
md-harness call prism readout --mmpbsa-dir A=DIR1 --mmpbsa-dir B=DIR2 --mmpbsa-protocol LABEL --output-dir OUT
```

Use a common label only after checking the receptor, preparation, force fields, PB settings and sampling. Keep single frames and trajectories separate. Without a shared protocol ID the bridge limits comparisons to a joint summary. Review the PB total, available variation, source hashes and the bridge's `mmpbsa_status`. Lower scores receive earlier review within a comparable group. A score alone cannot establish binding or trigger a veto.

For a proposed comparison with unreliable mapping and defined reference states, query the planner before starting a simulation.

```bash
md-harness call prism capabilities --task affinity-alternative --mapping unreliable --path-defined --reference-defined --json
```

Set each condition from evidence. Use `--question path-profile` for a path question. Check the returned decision and prerequisites. A `review` decision requires resolving the missing information. For existing simulations set `--sampling-quality` from the evidence. For PMF inspect equilibration, overlap, replicates and the reference plateau. The terminal bins are a provisional reference. Verify state integration, restraints, uncertainty and standard-state treatment before comparing affinities. Preserve well depth and barrier separately. Never substitute either directly for FEP ΔΔG.

## Check prerequisites

- Validate ligand inputs with `md-bridge cat-to-prism` before parameterization. Require explicit hydrogens, 3D geometry and valid receptor coordinates. Preserve candidate IDs and endpoint order. Reject invalid inputs, including a missing FEP mutant. Check sanitized SDF titles and the generated GRO integrity report.
- Review protonation, net charge, cofactors, structural waters and coordinated metals. Verify the selected force fields and executables locally. Use `--local-only` for confidential inputs and avoid external parameter services without approval.
- For charge changes inspect `coion_metadata.json` and topologies in both FEP legs. The `protonation` and `edge-preflight` tasks point to optional Python audits. Check the actual protonation backend. The RDKit fallback alone cannot confirm pH-dependent variants. Review any suggested intermediate before considering new edges.
- Check `gmx_MMPBSA` or ParmEd and AmberTools with `--gmx2amber`. The generated driver reads `PRISM_MMPBSA_PROCS` and caps MPI ranks at eight. The generator's `max_frames` target and `keep_files` setting are Python options. Check the generated input for actual frame ranges.
- For replica exchange verify the MPI launcher and MPI-enabled GROMACS. Respect the runner's GPU lease. For MD and FEP inspect any requested `--harden-gmx2026` patch report. Hardware-specific Python helpers are separate operations. Verify the settings actually applied.
- For generation inspect `generation.models` from the full catalogue and use `md-harness call prism native weights`. Check the configured model environment and checkpoint. MolCRAFT, FLOWR and DiffSBDD require a reference ligand. Verify `manifest.json`, QC and `molecules_h/`. Use `prepare-md` to export `md_manifest.json` and `ligands/*.sdf`. Zero valid exports is a failure.

## Run and inspect evidence

1. Inspect the selected command's `--help`. For simulation jobs provide a receptor, ligand inputs and a distinct output directory. For FEP use `--reference` and `--mutant`. By default the runner builds inputs. Add `--execute-driver` for execution. The `--wait` option changes waiting behavior only. The `--dry-run-gpu` option controls leasing and can still launch a job.
2. Keep the job ID and jobs directory. A `running` receipt confirms submission. Use `md-harness call prism status JOB_ID` or `md-harness call prism wait JOB_ID` with the same `--jobs-dir`. Check `check-prefix --output-dir DIR` for intermediate warnings. Inspect driver exit codes and artifacts.
3. For existing outputs use `md-harness call prism readout --output-dir DIR` with `--md-dir`, `--fep-dir`, `--mmpbsa-dir`, `--pmf-dir` or `--rest2-dir`. Preserve the source files and `prism_summary.json`. Use qualified MM/PBSA readouts for ranking, PMF for path evidence and REST2 for sampling diagnostics. A quality flag alone cannot establish convergence.
4. For protocol validation use `--control-dir` with independent positive-control replicas. Check the control gate, sampling and uncertainty. Distinguish `POSE_UNBINDING`, `PROTEIN_CONFORMATIONAL_DRIFT` and `UNFAVORABLE_FEP_DDG`. Flag absent controls and failed gates. Investigate protocol issues before treating an estimate as evidence against a candidate.
5. Run `md-bridge prism-to-cat --summary prism_summary.json --ledger-dir L --output feedback.json`. Return the summary and handoff to the Lead for Physics RSI. Preserve each repeat, reference ID and source hash. Include job IDs, diagnostics, warnings and `trace_path` in a compact `md-subagent-receipt/1` of at most 3072 UTF-8 bytes. Use `--ledger-dir DIR` to retain evidence. Check ledger writes before claiming calibration was saved.

When consuming a MolCat export through `--handoff`, use `--parent-id` for a single MD system or distinct `--from-id` and `--to-id` for FEP. Supply the exported 3D SDF or an MD handoff JSON with explicit hydrogens. Select endpoints by identity even if the file contains only two records.

## Native interfaces and optional review

- Use `md-harness call prism md --membrane` for bilayers. Its builder rejects combinations with FEP, MM/PBSA, PMF and REST2. Use `prism --list-ptms`, `--ptm` and `--ssbond` for supported residues and disulfides. Confirm modified atoms already exist.
- Use `md-harness call prism fep --fep-analyze` with both leg directories for estimator reports. For trajectory processing, contacts, hydrogen bonds, clustering, structural metrics and plots, inspect `prism.analysis`. Review coordinate selections and units. `prism.pmf.PMFAnalyzer` adds PMF diagnostics.
- Use the managed OpenMM plan with a prepared system. Explicit ML and PLUMED requests require the matching plugin. Verify the actual platform, selected atoms and output files.
- The optional MCP server requires FastMCP and separate client registration. Inspect the inventory's `mcp` section for builders, validators, analysis, generation, resources and prompts. Use the runner for managed jobs and receipts.
- If review memory is mounted, attach `--review-report REPORT` to the outgoing bridge or run `md-bridge review prism REPORT --json`. Advice cannot override a failed control or verifier decision.
