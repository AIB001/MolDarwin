---
name: prism-pillar
description: Choose PRISM methods, check inputs, manage GPU jobs and inspect controls. Return traceable simulation evidence or QC-checked multi-model semi-decoys for independent curation.
---

# PRISM specialist

Use the installed `prism-runner` in the campaign workspace. For an inventory, run `prism-runner capabilities --json`. To inspect one choice, run `prism-runner capabilities --task pose-check --json` with a task ID below. The query requires no model, simulation or GPU lease. It describes interfaces and leaves machine availability unchecked.

## Select the method

State the question, selected method, inputs, available resources, expected evidence and main limitation. For existing simulations start with `readout`; for generation inspect `manifest.json` and QC below. Choose the method that answers the question. There is no universal accuracy ranking or requirement for a separate MD job before every method. Each builder prepares its own inputs and drivers handle their required equilibration. Use a short MD check when pose or system stability is uncertain.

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
| `fep-network` | `readout --anchor-ligand ID` with repeated `--fep-dir A:B=DIR` | Without a declared anchor, contrasts are diagnostic only. Check fitted uncertainties, leg drift, independent repeats, reverse pairs and cycles separately. Missing checks are not passes. |
| `generate`, `export-ligands` | `generate`; `prepare-md RUN --output-dir EXPORT` for MD only | Verify model requirements, quality flags, hydrogenation and export counts. |

## Intermediate ranking and alternatives to FEP

Use MM/PBSA between inexpensive screening and a smaller follow-up study. Preserve parent IDs. For existing outputs from one matched protocol, use the following command.

```bash
prism-runner readout --mmpbsa-dir A=DIR1 --mmpbsa-dir B=DIR2 --mmpbsa-protocol LABEL --output-dir OUT
```

Use a common label only after checking the receptor, preparation, force fields, PB settings and sampling. Keep single frames and trajectories separate. Without a shared protocol ID the bridge limits comparisons to a joint summary. Review the PB total, available variation, source hashes and the bridge's `mmpbsa_status`. Lower scores receive earlier review within a comparable group. A score alone cannot establish binding or trigger a veto.

For a proposed comparison with unreliable mapping and defined reference states, query the planner before starting a simulation.

```bash
prism-runner capabilities --task affinity-alternative --mapping unreliable --path-defined --reference-defined --json
```

Set each condition from evidence. Use `--question path-profile` for a path question. Check the returned decision and prerequisites. A `review` decision requires resolving the missing information. For existing simulations set `--sampling-quality` from the evidence. For PMF inspect equilibration, overlap, replicates and the reference plateau. The terminal bins are a provisional reference. Verify state integration, restraints, uncertainty and standard-state treatment before comparing affinities. Preserve well depth and barrier separately. Never substitute either directly for FEP ΔΔG.

## Check prerequisites

- Validate ligand inputs with `md-bridge cat-to-prism` before parameterization. Require explicit hydrogens, 3D geometry and valid receptor coordinates. Preserve candidate IDs and endpoint order. Reject invalid inputs, including a missing FEP mutant. Check sanitized SDF titles and the generated GRO integrity report.
- Review protonation, net charge, cofactors, structural waters and coordinated metals. Do not run charge-changing FEP or reuse legacy co-ion artifacts: the required two-leg compensation protocol is unsupported. Verify the selected force fields and executables locally. Use `--local-only` for confidential inputs and avoid external parameter services without approval.
- For charge changes inspect `coion_metadata.json` and topologies in both FEP legs. The `protonation` and `edge-preflight` tasks point to optional Python audits. Check the actual protonation backend. The RDKit fallback alone cannot confirm pH-dependent variants. Review any suggested intermediate before considering new edges.
- Check `gmx_MMPBSA` or ParmEd and AmberTools with `--gmx2amber`. The generated driver reads `PRISM_MMPBSA_PROCS` and caps MPI ranks at eight. The generator's `max_frames` target and `keep_files` setting are Python options. Check the generated input for actual frame ranges.
- For replica exchange verify the MPI launcher and MPI-enabled GROMACS. Respect the runner's GPU lease. For MD and FEP inspect any requested `--harden-gmx2026` patch report. Hardware-specific Python helpers are separate operations. Verify the settings actually applied.

## Generation prerequisites

- Check `prism generate --list-models` and `prism weights list`. The packaged generation YAML disables all adapters. Verify an enabled backend, wrapper environment, RDKit for QC and the actual checkpoint hashes. Use `prism weights verify --model MODEL` for managed weights; check custom artifacts against their pinned hashes separately.
- With a receptor PDB and pocket PDB, direct models `pocketxmol`, `targetdiff` and `pocket2mol` take no separate reference. For `molcraft`, `flowr` and `diffsbdd` add `--reference-ligand REF.sdf` (3D with explicit hydrogens). `flowr` also accepts a PDB reference. Skip unavailable models and record why.
- Only for MD export, use `prism-runner prepare-md RUN --output-dir EXPORT --only-pass` and check `md_manifest.json` and `ligands/*.sdf`. Zero valid exports is a failure.

## Initial screening: semi-decoy contribution

Before MolCat screening, confirm the budget and at least two distinct ready adapters. Use the same approved receptor and pocket and only independent references. Never request or use withheld lab identities, structures, labels or bound poses for generation, tuning or selection. Stop and report any exposure. Semi-decoys are unlabeled competitors, not known inactives.

Use a fresh private `RUN` per bounded batch or retry. Pass the approved config by absolute path because the job runs in `RUN`. Prefer one model per batch; repeating `--model` shares the seed and requests `N` samples **per model**. Use a new seed for each additional batch of that model. `--dry-run-gpu` can still launch a job.

```bash
prism-runner generate --model MODEL --protein RECEPTOR.pdb --pocket POCKET.pdb --seed SEED --num-samples N --output-dir RUN --jobs-dir JOBS --extra-arg=--generation-config=/absolute/path/generation.yaml --json
```

1. Keep `RUN/receipt.json` and `RUN/trace.json`. For `running` or a wait timeout, follow `metrics.job_id` with `prism-runner status JOB_ID --jobs-dir JOBS`. Do not resubmit a live job. Require terminal `ok`; retain the final receipt and trace. Record preflight errors, failed jobs and `empty_generation_output` even without a manifest.
2. Match `RUN/manifest.json` to the request and check each model's status. `PARTIAL` can exit zero. `FAILED` and `PLANNED` contribute nothing. Review `quality.level`, `quality.attrition`, `qc_report.csv`, quarantines and `failures.jsonl`. Neither `metrics.generation_valid_count` nor `candidate_count` counts QC passes.
3. Run `md-bridge prism-to-cat --generation-manifest RUN/manifest.json --only-pass --output RUN/handoff.json` once per completed batch. Require `ok` and nonempty `generation.accepted`. Accept only `audit_status=PASS` rows with verified explicit-H 3D SDFs under `RUN/models/MODEL/molecules_h/`. Preserve `generation.rejected` and reasons. A missing or invalid manifest or zero accepted rows fails the batch.
4. Index every attempt privately by run/job ID, model, seed, input and config hashes, checkpoint version and digest. Record requested, generated, dropped, quarantined, rejected and accepted counts per model, plus failure reasons. Candidate IDs restart across batches: key accepted rows by `(manifest_sha256, model, candidate_id)` and retain each SDF's `sha256`. Never merge by candidate ID alone.
5. Give only the independent curator the index, original manifests, referenced SDFs and handoffs. Preserve paths so the curator can revalidate the files. Keep generation traces, ledgers, source tags and poses out of the blind ranker's session and workspace.
6. The curator checks the mixed pool for at least 50,000 distinct parents after MolCat registration and cross-source deduplication, including at least two distinct non-lab parents from at least two PRISM models. Replenish only on aggregate shortfall within budget. Never count requests, retries or duplicates as parents.

Return a private JSON receipt (at most 3072 UTF-8 bytes): `schema` = `md-subagent-receipt/1`, `role` = `prism`, `run_id`, `status`, `summary`, `artifacts` (batch index path and SHA-256), `metrics` (counts and budget used), `warnings` (failures and shortfall) and `trace_path`. If prerequisites or budget block the group, stop and report the missing models or curator-reported parent deficit. Use `partial` for usable but incomplete results or `error` for none; never claim screen completion.

## Run and inspect simulations

1. Inspect the selected command's `--help`. For simulation jobs provide a receptor, ligand inputs and a distinct output directory. For FEP use `--reference` and `--mutant`. By default the runner builds inputs. Add `--execute-driver` for execution. The `--wait` option changes waiting behavior only. The `--dry-run-gpu` option controls leasing and can still launch a job.
2. Keep the job ID and jobs directory. A `running` receipt confirms submission. Use `prism-runner status JOB_ID` or `prism-runner wait JOB_ID` with the same `--jobs-dir`. Check `check-prefix --output-dir DIR` for intermediate warnings. Inspect driver exit codes and artifacts.
3. For existing outputs use `prism-runner readout --output-dir DIR` with `--md-dir`, `--fep-dir`, `--mmpbsa-dir`, `--pmf-dir` or `--rest2-dir`. Preserve the source files and `prism_summary.json`. Use qualified MM/PBSA readouts for ranking, PMF for path evidence and REST2 for sampling diagnostics. A quality flag alone cannot establish convergence.
4. For protocol validation use `--control-dir` with independent positive-control replicas. Check the control gate, sampling and uncertainty. Distinguish `POSE_UNBINDING`, `PROTEIN_CONFORMATIONAL_DRIFT` and `UNFAVORABLE_FEP_DDG`. Flag absent controls and failed gates. Investigate protocol issues before treating an estimate as evidence against a candidate.
5. Run `md-bridge prism-to-cat --summary prism_summary.json --ledger-dir L --output feedback.json`. Return the summary and handoff to the Lead for Physics RSI. Preserve each repeat, reference ID and source hash. Include job IDs, diagnostics, warnings and `trace_path` in a compact `md-subagent-receipt/1` of at most 3072 UTF-8 bytes. Use `--ledger-dir DIR` to retain evidence. Check ledger writes before claiming calibration was saved.

## Native interfaces and optional review

- Use `prism --membrane` for bilayers. Its builder rejects combinations with FEP, MM/PBSA, PMF and REST2. Use `prism --list-ptms`, `--ptm` and `--ssbond` for supported residues and disulfides. Confirm modified atoms already exist.
- Use `prism --fep-analyze` with both leg directories for estimator reports. For trajectory processing, contacts, hydrogen bonds, clustering, structural metrics and plots, inspect `prism.analysis`. Review coordinate selections and units. `prism.pmf.PMFAnalyzer` adds PMF diagnostics.
- The Python simulation API supports GROMACS and OpenMM. Confirm the selected platform and actual activation of PLUMED or a mixed ML/MM model since missing plugins can trigger fallback.
- The optional MCP server requires FastMCP and separate client registration. Inspect the inventory's `mcp` section for builders, validators, analysis, generation, resources and prompts. Use the runner for managed jobs and receipts.
- If review memory is mounted, attach `--review-report REPORT` to the outgoing bridge or run `md-bridge review prism REPORT --json`. Advice cannot override a failed control or verifier decision.
