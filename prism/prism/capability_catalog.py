"""Describe PRISM entry points without importing engines or starting jobs."""

from __future__ import annotations

from typing import Any

from .forcefield.registry import iter_forcefield_specs
from .generation.registry import model_capabilities
from .preparation_options import FLAGS


def _simulations(drivers: dict, options: dict) -> dict[str, dict]:
    methods = {
        "md": {
            "drivers": ["localrun.sh", "run_md_gmx2026.sh"],
            "options": ["--config", "--harden-gmx2026", "--prod-ns"],
            "requires": ["A defined sampling duration and replicate plan"],
            "evidence": "trajectory",
            "artifacts": ["trajectory and topology", "run log", "backbone and ligand RMSD", "contact occupancy"],
        },
        "fep": {
            "native_flag": "--fep",
            "drivers": ["run_fep.sh"],
            "options": [
                "--reference",
                "--mutant",
                "--fep-mode",
                "--config",
                "--fep-config",
                "--cofactor",
                "--lambda-strategy",
                "--lambda-distribution",
                "--softcore",
                "--gapsys-scale-q",
                "--charge-cutoff",
                "--charge-reception",
                "--recharge-hydrogen",
                "--temperature",
                "--pressure",
                "--dt",
                "--nvt-ps",
                "--npt-ps",
                "--traj-interval",
                "--energy-interval",
                "--lambda-windows",
                "--distance-cutoff",
                "--charge-strategy",
                "--harden-gmx2026",
                "--prod-ns",
            ],
            "modes": ["standard", "repex"],
            "mode_flag": "--fep-mode",
            "repex": "Lambda replica exchange across windows of the same transformation, distinct from REST2.",
            "requires": ["Ordered reference and mutant with compatible mapping and reviewed charge states"],
            "native_build": "LegWriter checks hybrid charge changes for alchemical co-ion placement.",
            "native_environment": ["PRISM_GPU_IDS", "PRISM_PARALLEL_WINDOWS"],
            "evidence": "relative_free_energy",
            "artifacts": [
                "bound and unbound window dhdl.xvg files",
                "endpoint order, estimator, units and uncertainty",
                "overlap, hysteresis and repeat agreement",
                "cycle closure where the network contains cycles",
                "coion_metadata.json and topology in both legs when co-ions are applied",
            ],
        },
        "mmpbsa": {
            "requires": ["gmx_MMPBSA or ParmEd and AmberTools MMPBSA.py with --gmx2amber"],
            "cost_tier": "intermediate",
            "score_role": "triage",
            "ranking": "The bridge ranks the MolCat shortlist within a matched receptor, parameter and sampling protocol.",
            "protocol_option": "--mmpbsa-protocol",
            "native_environment": {"PRISM_MMPBSA_PROCS": "MPI ranks capped at 8, serial fallback without MPI tools."},
            "python_options": {
                "entry": "prism.mmpbsa.MMPBSAGenerator.generate_input",
                "max_frames": 100,
                "keep_files": 0,
            },
            "artifacts": [
                "FINAL_RESULTS_MMPBSA.dat",
                "PB DELTA TOTAL in kcal/mol",
                "sampling mode and frame count",
                "source hashes and protocol identity for cross-summary comparisons",
            ],
        },
        "pmf": {
            "requires": ["A justified pulling coordinate and window coverage", "gmx wham"],
            "artifacts": [
                "umbrella/pmf.xvg",
                "umbrella/histo.xvg",
                "coordinate definition and adjacent window overlap",
                "profile span, tail-relative well depth and barrier when available",
            ],
        },
        "rest2": {
            "requires": ["A defined tempered region and replica ladder", "MPI launcher and MPI-enabled GROMACS"],
            "artifacts": [
                "temperature_ladder.txt",
                "all replica_*/prod.log files",
                "exchange events, swaps and mixing",
            ],
        },
    }
    for name, spec in methods.items():
        spec.update(runner=name, readout=f"--{name}-dir", result_type=f"prism_{name}")
        if name in drivers:
            spec.update(
                native_flag="--" + name,
                drivers=list(drivers[name]),
                options=["--" + key.replace("_", "-") for key in options[name]],
                evidence="diagnostic_only",
            )
        spec["options"].extend((*FLAGS, "--keep-crystal-water"))
        spec["distance_units"] = {"--metal-distance-cutoff": "angstrom", "--crystal-water-cutoff": "angstrom"}
    methods["fep"]["distance_units"]["--distance-cutoff"] = "nm"
    methods["mmpbsa"]["options"].append("--mmpbsa-protocol")
    return methods


# These public APIs are importable independently of managed jobs. Keep names as
# strings so discovery also works in a minimal installation without the engines.
_FEP_APIS = {
    "fep-graph": (
        "modeling", "plan_optimal_perturbation_graph", "Plan a perturbation graph.",
        "Ligand identities and pair scores or RDKit inputs", "Proposed edges and connectivity",
        "Review each mapping before scheduling an edge.",
    ),
    "fep-bridge": (
        "modeling", "generate_3d_bridge_molecule", "Propose a structural intermediate.",
        "Two 3D SDF inputs, output path and RDKit", "Intermediate SDF and placement diagnostics",
        "A candidate structure needs independent review.",
    ),
    "fep-reconcile": (
        "modeling", "reconcile_bridge_split_edges", "Reconcile paths through virtual intermediates.",
        "Directed edges, uncertainties and intermediate IDs", "Reconciled differences and covariance",
        "Preserve endpoints and shared-edge covariance.",
    ),
    "hrex-preflight": (
        "modeling", "detect_gmx_mpi_capabilities", "Inspect replica-exchange prerequisites.",
        "Local MPI launcher and GROMACS", "Detected executables and MPI capabilities",
        "Execution still requires a resource allocation.",
    ),
    "hrex-exchange": (
        "modeling", "parse_hrex_exchange_log", "Inspect exchange events.",
        "Replica-exchange log", "Exchange statistics",
        "Exchange statistics alone cannot establish convergence.",
    ),
    "selectivity": (
        "modeling", "analyze_dual_target_selectivity_network", "Compare two target networks.",
        "Aligned on-target and off-target edge sets", "Selectivity estimates and uncertainties",
        "Use the same ligand identities and conventions on both targets.",
    ),
    "abfe": (
        "modeling", "compute_abfe_binding_free_energy", "Combine absolute binding terms.",
        "Complex and solvent decoupling terms, uncertainties and Boresch restraints",
        "Corrected absolute free energy and uncertainty", "This calculator cannot launch ABFE sampling.",
    ),
    "fep-hydration": (
        "analysis", "analyze_fep_edge_hydration", "Compare endpoint pocket waters.",
        "A bound edge directory and repeat ID", "Water counts and displacement flags",
        "Hydration is a diagnostic only.",
    ),
    "mlmm-correction": (
        "analysis", "apply_mlmm_rbfe_correction", "Evaluate an endpoint correction.",
        "MM estimate, uncertainty and endpoint corrections", "Correction and reliability flags",
        "Check effective sample sizes and whether the method fell back to MM.",
    ),
    "mlip-backends": (
        "analysis", "list_mlip_backends", "List native reweighting backends.",
        "The PRISM analysis module", "Registered ML potential backends",
        "Check model weights and runtime dependencies separately.",
    ),
}


def native_tasks() -> tuple[str, ...]:
    from .native_calls import ADAPTERS

    return (*_FEP_APIS, "protonation", "edge-preflight", "physics-audit",
            *(name.replace("_", "-") for name in ADAPTERS))


def invoke_native(task: str, params: dict[str, Any]) -> dict[str, Any]:
    """Bind JSON arguments to the registered native callable."""
    from .native_calls import invoke

    if task not in native_tasks() or not isinstance(params, dict):
        raise ValueError("Choose a registered native task and a JSON object of parameters")
    method = task if task in _FEP_APIS else task.replace("-", "_")
    return invoke(method, params, _native_interfaces()[method])


def _native_interfaces() -> dict[str, dict]:
    return {
        **{
            task: {
                "interface": "python",
                "entry": f"prism.fep.{module}.{function}",
                "requires": [requires],
                "artifacts": [artifact],
            }
            for task, (module, function, _, requires, artifact, _) in _FEP_APIS.items()
        },
        "membrane": {
            "entry": "--membrane",
            "interface": "cli",
            "incompatible": ["pmf", "rest2", "mmpbsa", "fep"],
            "requires": ["Membrane orientation", "compatible lipid, force field and solvation route"],
            "artifacts": ["membrane system topology", "orientation and lipid composition checks"],
        },
        "ptm": {
            "entry": "--ptm",
            "interface": "cli",
            "options": ["--list-ptms", "--ssbond", "--phospho-ff"],
            "requires": ["Supported modification code, modified atoms in the input and compatible parameters"],
            "artifacts": ["staged residue identities, bonds and charges"],
        },
        "forcefields": {
            "entry": "--list-forcefields",
            "interface": "cli",
            "options": ["--install-forcefields", "--forcefield-path", "--gaussian", "--respfile"],
            "ligand_choices": [spec.key for spec in iter_forcefield_specs()],
            "ligand_aliases": {alias: spec.key for spec in iter_forcefield_specs() for alias in spec.aliases},
            "local_probe": "prism --list-ligand-forcefields",
            "requires": [
                "Local parameters or an approved external service",
                "Gaussian and AmberTools for new RESP fits",
            ],
            "artifacts": ["parameter provenance, force field versions, topology and net charge"],
        },
        "openmm": {
            "entry": "prism.sim.model(gmx_dir).run(engine='openmm')",
            "interface": "python",
            "requires": ["OpenMM and prepared GROMACS system files"],
            "artifacts": ["actual platform, stage logs and trajectory"],
        },
        "plumed": {
            "entry": "prism.sim.openmmsim.OpenMMSimulator.run(plumed=...)",
            "interface": "python",
            "dependency": "openmm-plumed",
            "requires": ["OpenMM, openmm-plumed and bias definition"],
            "artifacts": ["log confirming the bias was added", "bias output"],
        },
        "ml_potential": {
            "entry": "prism.sim.openmmsim.OpenMMSimulator.run(ml_potential=...)",
            "interface": "python",
            "requires": ["OpenMM, openmm-ml, model and recognized ligand region"],
            "artifacts": ["selected atoms and confirmation that a mixed system was created"],
        },
        "trajectory_analysis": {
            "entry": "prism.analysis.analyze_and_visualize",
            "interface": "python",
            "features": [
                "trajectory processing",
                "contacts",
                "distances",
                "hydrogen bonds",
                "RMSD/RMSF",
                "clustering",
                "SASA",
                "dihedrals",
                "structural analysis",
                "plots and HTML reports",
            ],
            "requires": ["Matching trajectory and topology", "analysis dependencies"],
            "artifacts": ["atom selections, time ranges, units and exported tables"],
        },
        "namd_analysis": {
            "entry": "prism.analysis.calc.NAMDFEPAnalyzer",
            "interface": "python",
            "requires": ["Existing NAMD FEP outputs"],
            "artifacts": ["decomposition and convergence data"],
        },
        "pmf_analysis": {
            "entry": "prism.pmf.PMFAnalyzer",
            "interface": "python",
            "requires": ["Completed pulling and umbrella outputs"],
            "artifacts": ["window validation, histogram overlap and block convergence report"],
        },
        "physics_audit": {
            "entry": "prism.physics_readout",
            "interface": "python",
            "features": [
                "verify_sdf_matches_gro",
                "audit_hybrid_topology_l0",
                "audit_fep_physics_l0_plus",
                "patch_standard_md_for_hardware",
                "patch_prism_fep_for_hardware",
                "recommend_fep_windows",
                "solve_cycle_closure_mle",
                "plan_adaptive_fep_refinement",
            ],
            "requires": ["Relevant inputs, existing topologies or completed edge records"],
            "artifacts": ["validation findings, patch reports or proposed follow-up windows"],
        },
        "protonation": {
            "entry": "prism.fep.modeling.protonation.audit_fep_pair_protonation",
            "interface": "python",
            "features": ["audit_ligand_protonation_ph", "audit_fep_pair_protonation"],
            "requires": ["RDKit and Dimorphite-DL for pH-dependent variants"],
            "artifacts": ["actual backend, charge mismatches, candidate variants and warnings"],
        },
        "edge_preflight": {
            "entry": "prism.physics_readout.preflight_fep_edge_and_suggest_bridge",
            "interface": "python",
            "requires": ["RDKit, ligand pair and relevant structural context"],
            "artifacts": ["mapping complexity, charge change, nearby water or cofactor flags and bridge suggestion"],
        },
        "weights": {
            "entry": "prism weights",
            "interface": "cli",
            "commands": ["list", "path", "verify", "download"],
            "requires": ["Model storage", "network access for downloads only"],
            "artifacts": ["checkpoint paths and verification results"],
        },
    }


def _mcp_inventory() -> dict:
    from .mcp import inventory

    return {
        **inventory(),
        "limitations": "MCP builders prepare systems. Use the runner for managed execution, FEP and receipts.",
    }


def _affinity_selection(tasks: dict, conditions: dict) -> dict[str, Any]:
    """Choose a planning route from supplied constraints without accepting any measurement."""
    relative = "relative-affinity"
    question = conditions.get("question", relative)
    mapping = conditions.get("mapping", "unknown")
    sampling = conditions.get("sampling_quality", "planned")
    path = conditions.get("path_defined", False)
    reference = conditions.get("reference_defined", False)
    if question not in (relative, "path-profile") or mapping not in ("reliable", "unreliable", "unknown"):
        raise ValueError("Invalid affinity question or mapping")
    if sampling not in ("planned", "adequate", "insufficient", "unknown"):
        raise ValueError("Invalid sampling quality")
    if type(path) is not bool or type(reference) is not bool:
        raise ValueError("Path and reference conditions must be boolean")
    guide = tasks["affinity-alternative"]
    route = None
    if sampling in ("unknown", "insufficient"):
        reason = "Resolve sampling gaps or uncertainty before using these results."
    elif question == "path-profile":
        if path:
            route = question
            reason = "A justified coordinate supports a path profile without an affinity claim."
        else:
            reason = "Define and justify the reaction coordinate before choosing umbrella windows."
    elif mapping == "reliable":
        route = relative
        reason = "An ordered pair with a reliable mapping supports relative FEP."
    elif mapping == "unknown":
        reason = "Assess whether the ordered pair admits a reliable mapping."
    elif path and reference:
        route = "affinity-alternative"
        reason = "Mapping is unreliable and matched paths and reference states support a PMF comparison."
    else:
        reason = "PMF for affinity requires a defensible coordinate and comparable bound and unbound reference states."

    if route:
        choice = tasks[route].copy()
        choice["decision"] = choice["method"]
    else:
        choice = {
            "schema": guide["schema"],
            "decision": "review",
            "method": None,
            "interface": "review",
            "runner": None,
            "entry": None,
            "args": [],
            "scenario": tasks[question]["scenario"],
            "requires": [reason],
            "evidence": [],
            "limitations": "No method selected.",
        }
    choice.update(
        task=guide["task"],
        reason=reason,
        decision_rules=guide["decision_rules"],
        conditions={
            "question": question,
            "mapping": mapping,
            "path_defined": path,
            "reference_defined": reference,
            "sampling_quality": sampling,
        },
    )
    return choice


def build_catalog(drivers: dict, options: dict, task: str | None = None, **conditions: Any) -> dict[str, Any]:
    """Return all interfaces or one task choice. Never probe a machine or launch an engine."""
    methods = _simulations(drivers, options)
    native = _native_interfaces()
    common = [
        "Validated receptor PDB and explicit-hydrogen 3D ligand inputs",
        "Available force fields, parameterization tools and GROMACS",
        "md-harness and a resource plan for supervised jobs",
    ]
    tasks: dict[str, dict] = {}

    callable_tasks = frozenset(native_tasks())

    def route(
        name: str,
        method: str,
        scenario: str,
        limitations: str,
        *,
        args: tuple[str, ...] = (),
        requires: tuple[str, ...] = (),
        evidence: tuple[str, ...] = (),
    ) -> None:
        spec = methods.get(method) or native.get(method, {})
        simulation = method in methods
        runner = None if method in native else method
        entry = spec.get("entry", f"prism-runner {method}")
        if spec.get("interface") == "cli" and entry.startswith("--"):
            entry = f"prism {entry}"
        tasks[name] = {
            "schema": "md-prism-selection/1",
            "task": name,
            "method": method,
            "interface": spec.get("interface", "runner"),
            "runner": runner,
            "entry": entry,
            "args": list(args),
            "scenario": scenario,
            "requires": (common if simulation else []) + spec.get("requires", []) + list(requires),
            "evidence": spec.get("artifacts", []) + list(evidence),
            "limitations": limitations,
        }
        if name in callable_tasks:
            tasks[name]["local_call"] = ["prism-runner", "native", name, "--params", "<JSON object>"]
        elif method in {"membrane", "ptm"}:
            tasks[name]["local_call"] = ["prism-runner", "md", "--" + method]
        elif method in {"openmm", "plumed", "ml_potential"}:
            params = {"plumed": '{"plumed":"<input file>"}', "ml_potential": '{"ml_potential":"<model>"}'}
            tasks[name]["local_call"] = ["prism-runner", "openmm", "--gmx-dir", "<prepared system>",
                                         "--output-dir", "<job directory>", "--params", params.get(method, "{}")]
        elif runner:
            tasks[name]["local_call"] = ["prism-runner", runner, *args]
        if simulation:
            tasks[name].update(readout=spec["readout"], execution="Build only by default. Add --execute-driver to run.")
        if method == "mmpbsa":
            tasks[name].update({k: spec[k] for k in ("cost_tier", "score_role", "protocol_option", "ranking")})

    route(
        "pose-check",
        "md",
        "Check early pose loss or relaxation with short MD.",
        "A short observation cannot establish binding or long-term stability.",
        args=("--config", "SHORT_MD_YAML"),
        requires=("Set simulation.production_time_ns in the YAML.",),
    )
    route(
        "endpoint-score",
        "mmpbsa",
        "Use endpoint energies for intermediate ranking within one comparable protocol.",
        "The default is one equilibrated frame. Use --mmpbsa-traj NS for an internal trajectory. Report sampling limits.",
    )
    route(
        "ensemble-score",
        "mmpbsa",
        "Compare endpoint energies over sampled frames.",
        "Review the actual frame selection and variation across frames.",
        args=("--mmpbsa-traj", "NS"),
    )
    route(
        "stability",
        "md",
        "Assess persistent contacts, pose retention and receptor motion over time.",
        "Separate receptor drift from pose loss and check sampling across independent runs.",
        evidence=("independent repeats and matched positive controls",),
    )
    route(
        "relative-affinity",
        "fep",
        "Estimate the ordered relative affinity change for a mapped pair.",
        "Standard mode samples independent lambda windows. Poor overlap or uncertain mapping limits interpretation.",
        args=("--fep-mode", "standard"),
    )
    route(
        "lambda-exchange",
        "fep",
        "Use replica exchange between FEP windows to examine mixing.",
        "Exchange requires compatible windows. Verify mixing before interpreting the relative estimate.",
        args=("--fep-mode", "repex"),
        requires=("MPI launcher and MPI-enabled GROMACS",),
        evidence=("exchange logs and replica movement across windows",),
    )
    route(
        "path-profile",
        "pmf",
        "Estimate a profile along a specified coordinate.",
        "The profile depends on the path and sampling. A barrier alone does not determine affinity.",
    )
    route(
        "affinity-alternative",
        "pmf",
        "Consider PMF when relative FEP lacks a reliable mapping and comparable physical paths are available.",
        "The runner reports a diagnostic profile. A PMF span or barrier cannot be used as an FEP delta-delta G.",
        requires=("Consistent bound and unbound reference states for each ligand",),
        evidence=(
            "Window equilibration, overlap, repeat sampling and uncertainty",
            "Comparable state integration, restraint and standard-state corrections before any affinity comparison",
        ),
    )
    tasks["affinity-alternative"].update(
        decision="guidance",
        condition_options={
            "--question": ["relative-affinity", "path-profile"],
            "--mapping": ["reliable", "unreliable", "unknown"],
            "--path-defined": "A justified coordinate is available.",
            "--reference-defined": "The bound and unbound reference states are defined.",
            "--sampling-quality": ["planned", "adequate", "insufficient", "unknown"],
        },
        decision_rules=[
            "For a relative affinity question with a reliable mapping use FEP.",
            "For unreliable mapping require both a justified path and reference states before considering PMF.",
            "A path profile alone needs a justified path and carries no affinity claim.",
            "Review unknown mappings for relative affinity and any insufficient or unknown sampling quality.",
        ],
    )
    route(
        "enhanced-sampling",
        "rest2",
        "Explore conformations of a selected solute region.",
        "Exchange acceptance alone cannot establish equilibrium or a binding free energy.",
    )
    route(
        "generate",
        "generate",
        "Generate 3D candidate structures from a pocket.",
        "Review quarantined outputs and hydrogens before handoff.",
        requires=("Configured adapter, checkpoint, receptor, pocket and any required reference ligand",),
        evidence=("generation manifest", "QC results", "valid molecules_h/ outputs"),
    )
    route(
        "export-ligands",
        "prepare-md",
        "Export hydrogenated 3D ligands from a finished generation run.",
        "Zero valid exports is a failure.",
        requires=("Completed generation run directory",),
        evidence=("export manifest and ligands/*.sdf",),
    )
    route(
        "readout",
        "readout",
        "Inspect existing outputs without rerunning simulations.",
        "Missing controls or diagnostics limit interpretation.",
        requires=("Raw method files and IDs",),
        evidence=("prism_summary.json, source hashes and control status",),
    )
    route(
        "fep-network",
        "readout",
        "Assess consistency across existing FEP edges.",
        "Cycle closure can only be evaluated on cycles.",
        args=("--fep-dir", "EDGE", "--anchor-ligand", "ID"),
        requires=("Ordered edge IDs, raw outputs from both legs and consistent units",),
        evidence=("prism_summary.json, uncertainty and cycle closure where available",),
    )
    route(
        "protonation",
        "protonation",
        "Review pH-dependent protonation choices before FEP.",
        "An RDKit fallback reports the input state without a Dimorphite-DL audit.",
    )
    route(
        "edge-preflight",
        "edge_preflight",
        "Review a proposed FEP edge and possible intermediate.",
        "Inspect any proposed intermediate separately. This check launches no simulations.",
    )
    route(
        "trajectory-analysis",
        "trajectory_analysis",
        "Analyze trajectory features and compare systems.",
        "Review alignment, selection and time ranges across systems.",
    )
    route(
        "membrane",
        "membrane",
        "Prepare a bilayer system.",
        "The membrane builder rejects FEP, MM/PBSA, PMF and REST2 combinations.",
    )
    route(
        "ptm",
        "ptm",
        "Stage supported post-translational modifications or disulfides.",
        "Verify the modified atoms are present before staging.",
    )
    route(
        "openmm",
        "openmm",
        "Run prepared MD inputs with the OpenMM Python backend.",
        "Verify the actual platform and selected stages.",
    )
    route(
        "plumed",
        "plumed",
        "Apply an explicit PLUMED bias with OpenMM.",
        "Requires openmm-plumed and an explicit bias input file.",
    )

    route(
        "forcefields", "forcefields", "Inspect protein and ligand force fields.",
        "Use prism --list-ligand-forcefields for the local ligand generator inventory.",
    )
    route(
        "weights", "weights", "Inspect generation model weights.",
        "Use list, path or verify locally. Download requires network access.",
    )
    route(
        "ml-potential", "ml_potential", "Request a ligand ML potential in OpenMM.",
        "Requires openmm-ml, an explicit model and a recognized ligand region.",
    )
    route(
        "namd-analysis", "namd_analysis", "Inspect NAMD free energy outputs.",
        "Requires existing NAMD files and the analysis dependencies.",
    )
    route(
        "pmf-analysis", "pmf_analysis", "Inspect PMF windows through the native Python API.",
        "Review the reference state, coverage and overlap before interpreting a profile.",
    )
    route(
        "physics-audit", "physics_audit", "Locate native checks for prepared systems and edge inputs.",
        "Use the documented function for the intended check. Hardware patch functions modify files.",
    )
    for name, (_, _, scenario, _, _, limitation) in _FEP_APIS.items():
        route(name, name, scenario, limitation)

    if conditions:
        if task != "affinity-alternative" or set(conditions) - {
            "question",
            "mapping",
            "path_defined",
            "reference_defined",
            "sampling_quality",
        }:
            raise ValueError("Conditional selection requires --task affinity-alternative and supported conditions")
        return _affinity_selection(tasks, conditions)
    if task is not None:
        if task not in tasks:
            raise ValueError(f"Unknown PRISM task {task!r}. Choose from {', '.join(tasks)}")
        return tasks[task]
    models = model_capabilities()
    return {
        "schema": "md-prism-capabilities/1",
        "scope": "Registered interfaces only. Check local executables, dependencies and data before use.",
        "methods": methods,
        "runner_commands": {
            **{name: "Build inputs or execute the method driver with --execute-driver." for name in methods},
            "capabilities": "List interfaces or request a task with --task.",
            "native": "Call a registered local function with a JSON object of parameters.",
            "openmm": "Plan on a prepared system or submit using --execute-driver.",
            "generate": "Check model commands with --dry-run or submit a supervised generation job.",
            "prepare-md": "Export hydrogenated 3D inputs from a finished generation run.",
            "check-prefix": "Inspect intermediate logs and metrics for a selected stage.",
            "readout": "Compile method records, control checks and FEP network diagnostics.",
            "status": "Inspect a tracked job and recorded evidence.",
            "wait": "Wait for a tracked job with a timeout.",
        },
        "tasks": tasks,
        "generation": {
            "direct": [key for key, spec in models.items() if spec["generation_mode"] == "direct"],
            "reference_guided": [key for key, spec in models.items() if spec["generation_mode"] == "reference_guided"],
            "models": models,
            "native_discovery": "prism generate --list-models",
            "local_probe": "prism generate --list-models --json --generation-config CONFIG",
            "options": ["--generation-config", "--device", "--pocket-kind", "--qc", "--resume", "--overwrite", "--dry-run"],
        },
        "fep_analysis": {
            "entry": "prism --fep-analyze --bound-dir BOUND --unbound-dir UNBOUND",
            "runner": "fep --fep-analyze",
            "forwarded_args": ["--extra-arg=--bound-dir=BOUND", "--extra-arg=--unbound-dir=UNBOUND"],
            "backends": {"alchemlyb": ["MBAR", "BAR", "TI"], "gmx_bar": ["BAR"]},
            "artifacts": ["HTML report", "optional JSON"],
        },
        "native_only": native,
        "mcp": _mcp_inventory(),
    }
