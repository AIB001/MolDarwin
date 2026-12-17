# PRISM simulation and readout

`prism` is the native system builder. The [MolDarwin runner](prism/runner.py) adds input validation, GPU leasing, job tracking and bounded receipts. Install both packages from the repository root to use the runner.

```bash
python -m pip install -e ./prism -e ./moldarwin
prism-runner capabilities
prism-runner capabilities --task pose-check --json
prism-runner --help
```

The source checkout also supports `python prism/runner.py capabilities`. Use the installed command from an external campaign workspace. Check the dependencies for the selected method, including the simulation engine, force fields and any optional plugins. The capability list describes interfaces. Scientific validity depends on the inputs, controls and observed diagnostics.

## Choose by question

Use `prism-runner capabilities --task TASK --json` or `prism.runner.capabilities(task=TASK)` to return a choice with prerequisites, evidence and limitations. The query starts no job. The full catalog lists all task IDs under `tasks`. The `args` field contains method-specific options with placeholders where the caller must supply a value. Add the required input and output arguments from the command's help.

| Task | Question | Choice |
| --- | --- | --- |
| `pose-check` | Does the pose change during early relaxation? | Short MD with an explicit duration in `simulation.production_time_ns` via `--config`. Review ligand motion relative to receptor drift. |
| `endpoint-score`, `ensemble-score` | How should I rank a group for follow-up? | MM/PBSA provides intermediate ranking within a common protocol. Check the sampling mode and frame count. |
| `stability` | Do contacts persist across time and repeats? | MD with independent repeats and appropriate controls. |
| `relative-affinity` | What is the relative free energy change for a mapped pair? | FEP standard with independent lambda windows. Preserve endpoint direction. |
| `affinity-alternative` | Can a path-based comparison help when mapping fails? | Query the mapping, reaction coordinate, reference states and sampling conditions below. |
| `lambda-exchange` | Would exchange across FEP windows help assess mixing? | FEP repex with MPI-enabled GROMACS. Examine exchange records and sampling across windows. |
| `path-profile` | How does free energy vary along a justified coordinate? | PMF with pulling, umbrella windows and WHAM diagnostics. |
| `enhanced-sampling` | Which conformations does a selected solute region explore? | REST2 with an appropriate replica ladder. Check exchange and mixing. |
| `readout`, `fep-network` | Are existing results consistent? | Inspect raw results, controls, uncertainty and cycle closure where available. |

These methods answer different questions. A separate MD job can help when a pose is uncertain. Each simulation builder can also start directly from its required inputs and handle its own equilibration. Use the existing raw outputs when the task is analysis.

### Choose between FEP, PMF and review

```bash
prism-runner capabilities --task affinity-alternative --mapping reliable --json
prism-runner capabilities --task affinity-alternative --mapping unreliable --path-defined --reference-defined --json
prism-runner capabilities --task affinity-alternative --mapping unreliable --path-defined --sampling-quality insufficient --json
```

These queries return `decision` values of `fep`, `pmf` and `review`, respectively. Calling the task without conditions returns `guidance`. The default question is `relative-affinity`. A reliable mapping supports FEP. When mapping is unreliable, PMF requires a justified reaction coordinate and comparable bound and unbound states for each ligand. An unknown mapping calls for review. For a profile alone, choose `--question path-profile --path-defined`.

The default `--sampling-quality planned` describes a proposed job. For existing data, use `adequate`, `insufficient` or `unknown` after inspecting sampling, repeat agreement and uncertainty. The last two choices trigger review. The selector uses the conditions you supply and does not inspect simulation files.

Check PMF window overlap and equilibration. The readout reports the profile span and, when bins follow the minimum, the well depth relative to the sampled tail and the barrier after the minimum. The sampled tail may still be bound. An affinity comparison requires validated reference states, integration over comparable states, restraint and standard-state corrections and uncertainty estimates. Never substitute a raw PMF span, well depth or barrier for an FEP ΔΔG.

## Choose the interface

| Runner command | Use | Important options |
| --- | --- | --- |
| `md` | Explicit-solvent molecular dynamics | `--protein`, `--ligand`, `--output-dir` |
| `fep` | Relative binding free energy | `--reference` and `--mutant` identify ordered endpoints. Choose `--fep-mode standard` for independent windows or `--fep-mode repex` for lambda replica exchange. |
| `mmpbsa` | Single-frame MM/PBSA by default | `--mmpbsa-traj NS` selects a production trajectory. `--gmx2amber` selects ParmEd and AmberTools MMPBSA.py. The runner accepts `--mmpbsa-protocol LABEL` for comparable runs. |
| `pmf` | Pulling and umbrella sampling | `--umbrella-time` is in ns per window. `--umbrella-spacing` is in nm. |
| `rest2` | Replica exchange with solute tempering | `--replica-number`, `--t-ref`, `--t-max` and `--rest2-cutoff` describe the replica ladder and selection. |
| `generate`, `prepare-md` | Generate candidates and export hydrogenated 3D ligands | Run `prepare-md RUN_DIR --output-dir DIR` on a finished generation run. |
| `check-prefix` | Inspect an intermediate simulation stage | `--output-dir DIR`, optional `--stage` |
| `status`, `wait` | Monitor an existing job | Pass the job ID and reuse the original `--jobs-dir`. |
| `readout` | Inspect completed output files | Choose method-specific input directories and set `--output-dir`. |
| `native fep-graph` | Plan a graph from ligand IDs and candidate edges | `--params JSON` accepts `ligands`, `pairwise_scores`, `edge_budget` and other planner arguments. |
| `capabilities` | Inspect the available entry points | Use the selected subcommand's `--help` for its arguments. |

For repeated plans, call `prism.runner.invoke(["native", "fep-graph", "--params", json.dumps(params)])` in the same Python interpreter. Supplying pair scores avoids automatic mapping. Importing PRISM and planning from supplied edges leaves `OMP_NUM_THREADS` unchanged. Set the thread budget before starting parallel analysis workers. Planning does not start simulations or establish convergence.

The native builder selects the three specialized methods with `prism --mmpbsa`, `prism --pmf` or `prism --rest2`. The corresponding runner commands accept the same method-specific option names. Validate ligand geometry and explicit hydrogens before parameterization.

For MM/PBSA, verify `gmx_MMPBSA` or the ParmEd and AmberTools backend. The generated script accepts `PRISM_MMPBSA_PROCS` for MPI execution, capped at eight ranks with serial fallback. In Python, `MMPBSAGenerator.generate_input(max_frames=100, keep_files=0)` controls a target frame count and scratch retention. Check the generated input for actual frame ranges. These keywords belong to the Python generator.

### Compare MM/PBSA results

Use one protocol label only for runs with matched receptor preparation, force fields, backend, parameters and sampling. The label applies to every MM/PBSA directory in the same readout. Use separate readouts for incompatible groups.

```bash
prism-runner mmpbsa --protein receptor.pdb --ligand A.sdf --output-dir work/A --mmpbsa-protocol seriesA --execute-driver --wait
prism-runner readout --mmpbsa-dir A=work/A --mmpbsa-dir B=work/B --mmpbsa-protocol seriesA --output-dir reports
```

The second command assumes both jobs have completed. In `prism_summary.json`, inspect each record's `metadata.mmpbsa_protocol`, `sampling`, `trajectory_ns`, `backend` and `artifacts` with SHA-256 hashes. A native driver header describes planned sampling. A standalone energy file leaves sampling `unknown`.

Without a label, a managed run can derive a protocol identifier from receptor and configuration contents, force fields, backend, sampling, generated simulation parameters, MM/PBSA input and driver. This requires complete inputs, a recognized native driver and no extra builder arguments. Standalone readout leaves an unspecified protocol unlabeled. Limit those comparisons to compatible records within one summary. MM/PBSA retains `diagnostic_only` for ranking and cannot independently establish affinity or reject a candidate.

### Review FEP inputs

Review the structure mapping, charge and protonation before accepting an edge. The native leg writer checks charge changes and may add alchemical co-ions. Inspect both topologies and each `coion_metadata.json` when applicable. Optional Python checks include `prism.fep.modeling.protonation.audit_fep_pair_protonation` and `prism.physics_readout.preflight_fep_edge_and_suggest_bridge`. Check the reported backend because an RDKit fallback lacks Dimorphite-DL pH enumeration. Review any suggested intermediate independently.

## Build, execute and monitor

Replica exchange uses `gmx_mpi` and `mpirun` on PATH. For a custom installation, set `PRISM_GMX_MPI` and `PRISM_MPIRUN` to absolute executable paths before preflight and execution. An invalid explicit path fails the lookup.

The simulation commands prepare systems by default. To run the generated driver in the same detached job, add `--execute-driver`. Use `--wait --execute-driver` when the caller can wait through execution. The `--wait` option alone waits for preparation.

```bash
prism-runner mmpbsa --protein receptor.pdb --ligand ligand.sdf --output-dir work/pbsa
prism-runner pmf --protein receptor.pdb --ligand ligand.sdf --output-dir work/pmf --jobs-dir jobs --execute-driver
```

The first example only builds inputs. The second submits a job that also runs the driver. A `running` receipt and exit code 0 confirm submission. Save the returned job ID, then use `prism-runner status JOB_ID --jobs-dir jobs` or `prism-runner wait JOB_ID --jobs-dir jobs`. Check the final job status and its artifacts before interpreting any result.

Use the runner's GPU lease for managed jobs. Native standard FEP scripts also support a device pool via `PRISM_GPU_IDS` and concurrent windows via `PRISM_PARALLEL_WINDOWS`. Check the actual allocation and logs. The runner's `--dry-run-gpu` flag affects leasing only and can still launch a job.

A completed driver must produce readable method output. A missing result or failed quality check returns an error. On inspection, the runner verifies the summary hash and the recorded hashes of the specialized source files. Keep each job in its own output directory. The runner refuses to rebuild over an existing MM/PBSA result.

## Review the evidence

Use `prism-runner readout --output-dir reports --pmf-dir candidateA=work/pmf` after the method has completed. Each specialized directory accepts `[ID=]DIR`. Keep the original compound ID when moving results across pillars.

| Input | Evidence to inspect |
| --- | --- |
| `--mmpbsa-dir` | The energy estimate in `FINAL_RESULTS_MMPBSA.dat`, units and sampling mode |
| `--pmf-dir` | The profile in `umbrella/pmf.xvg` and window coverage in `umbrella/histo.xvg` |
| `--rest2-dir` | Complete `replica_*/prod.log` files, exchange attempts and accepted swaps |

These method records are diagnostic only. A passing file check cannot establish convergence or experimental binding. For MD and FEP, use `--md-dir`, `--fep-dir` and appropriate `--control-dir` inputs. Preserve the resulting `prism_summary.json`, job receipt and raw evidence.

To pass a summary into the next MolCat screen, run `md-bridge prism-to-cat --summary prism_summary.json --output feedback.json` and add `--prism-feedback feedback.json` to `molcat init-cascade`. Inspect the applied and skipped overrides. Failed controls and insufficient sampling stay visible for review and cannot retire a candidate.

The [physics readout module](prism/physics_readout.py) supports GROMACS 2026 hardware adjustments through `patch_prism_fep_for_hardware`. Check the applied settings for the target hardware, including soft-core lambda schedules, dummy atom masses, time step, pressure coupling, GPU assignment and checkpoint resumption. The minimization fallback switches from steepest descent to conjugate gradients if needed.

Review the two-replica crystal control and distinguish backbone drift, pose unbinding and contact loss. FEP diagnostics include BAR, TI, MBAR, phase-space overlap, hysteresis and network cycle closure. Review those diagnostics before assigning confidence to an estimate.

For network readout, repeat `--fep-dir A:B=DIR` for each edge and choose `--anchor-ligand ID`. Keep the original direction and units. For a separate HTML report use `prism --fep-analyze --bound-dir BOUND --unbound-dir UNBOUND`. The alchemlyb backend offers MBAR, BAR and TI. The GROMACS backend supports BAR. With `prism-runner fep --fep-analyze`, forward each native directory via `--extra-arg=--bound-dir=BOUND` and `--extra-arg=--unbound-dir=UNBOUND`. Analysis uses completed leg data.

## Protein preparation and interface discovery

`prism capabilities --json` and `prism-runner capabilities --json` expose the same inventory. Tasks with `interface=python` and a null runner point to public Python functions. They include graph planning, intermediate structures, replica exchange inspection, selectivity, absolute binding terms, hydration and ML/MM corrections. Use `prism capabilities --task fep-graph --json` to look up a specific entry point.

Native and managed MD, FEP, PMF, REST2 and MM/PBSA builds accept `--ion-mode`, `--metal-distance-cutoff`, `--crystal-water`, `--crystal-water-cutoff`, `--no-remove-artifacts` and `--nterm-met`. Metal and pocket-water distances are in angstroms. The FEP atom mapping option `--distance-cutoff` uses nm. The default water policy is `pocket`. The alias `--keep-crystal-water` selects `all`. Explicit preparation options override the corresponding YAML values even if they equal the defaults. The existing `prism_config.yaml` records a preparation fingerprint. Use a fresh directory when cached inputs or preparation settings cannot be verified.

## Additional native and Python capabilities

- **Membranes and post-translational modifications.** The native builder accepts `--membrane` and repeatable `--ptm CHAIN:RESID:CODE[:CHARGE]`. Use `prism --list-ptms` to inspect supported codes. Input structures must already contain the modified atoms. The builder rejects combinations of membrane mode with FEP, MM/PBSA, PMF or REST2.
- **OpenMM and PLUMED.** The Python API exposes `prism.sim.model(gmx_dir).run(engine="openmm", plumed="plumed.dat")`. OpenMM requires its own installation. PLUMED biasing additionally requires `openmm-plumed`. The backend may skip a missing plugin, so confirm that the bias was applied in the run log.
- **Hybrid ML/MM.** OpenMM accepts `ml_potential` with `openmm-ml`. Verify that the ligand region was recognized and the mixed system created. Missing plugins or atoms can lead to a classical run.
- **Force fields.** Check `prism --list-forcefields` and local parameters. The native CLI supports Gaussian RESP and precomputed charges. Confirm permission before using an external service. For managed confidential jobs use `--local-only`.
- **Generation.** `prism generate --list-models` lists Pocket2Mol, TargetDiff and PocketXMol for direct generation, and MolCRAFT, FLOWR and DiffSBDD for reference-guided generation. Check model environments and checkpoints with `prism weights list` and `prism weights verify`. Review QC and hydrogenated outputs before exporting through `prepare-md`.
- **Analysis.** `prism.analysis` covers trajectory processing, contacts, distances, hydrogen bonds, RMSD and RMSF, clustering, solvent accessibility, dihedrals, plots and HTML reports. `prism.pmf.PMFAnalyzer` adds pulling and window diagnostics. `prism.analysis.calc.NAMDFEPAnalyzer` reads existing NAMD FEP results.
- **MCP.** Install `prism-md[mcp]` and configure the stdio client with `prism-mcp` or `python -m prism.mcp_server`. The `prism_capabilities` tool returns the current inventory, including the registered tools, resources and prompts. Use the runner for managed execution, FEP and bounded receipts.
