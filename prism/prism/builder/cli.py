#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PRISM Builder CLI - Command-line interface for PRISMBuilder

This module contains the main() function and argparse setup.
Extracted from the original monolithic builder.py for maintainability.
"""

import os
import re
import sys
import argparse
from contextlib import ExitStack

from .core import PRISMBuilder
from .. import preparation_options, system_options
from ..fep.naming import generate_fep_system_name
from ..forcefield.registry import iter_forcefield_specs, normalize_forcefield_name


def _ligand_forcefield(value):
    try:
        return normalize_forcefield_name(value)
    except KeyError as exc:
        raise argparse.ArgumentTypeError(f"Unknown ligand force field: {value}") from exc


def _slug_case_token(value: str) -> str:
    token = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower())
    token = re.sub(r"_+", "_", token).strip("_")
    return token or "case"


def _default_fep_output_dir(forcefield: str, ligand_forcefield: str) -> str:
    return generate_fep_system_name(forcefield, ligand_forcefield)


def main():
    """Keep transient configuration alive only for the duration of the build."""
    with ExitStack() as resources:
        return _main(resources)


def _main(resources):
    if "--fep-analyze" in sys.argv[1:]:
        from ..fep.analysis.cli import main as fep_analyze_main

        forwarded_argv = [arg for arg in sys.argv[1:] if arg != "--fep-analyze"]
        return fep_analyze_main(forwarded_argv)

    parser = argparse.ArgumentParser(
        description="PRISM Builder - Build protein-ligand systems for GROMACS with multiple force field support",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  # Using GAFF force field with defaults (amber99sb, tip3p)
  prism protein.pdb ligand.mol2 -o output_dir

  # Using GAFF2 force field (improved version of GAFF)
  prism protein.pdb ligand.mol2 -o output_dir --ligand-forcefield gaff2

  # Multiple ligands (options must come AFTER all ligand files)
  prism protein.pdb ligand1.mol2 ligand2.mol2 -o output_dir -lff openff -ff amber14sb

  # Multiple ligands (alternative: use flags for more flexibility)
  prism -pf protein.pdb -lf ligand1.mol2 -lf ligand2.mol2 -o output_dir -lff gaff -ff amber14sb

  # Using OpenFF force field with specific protein force field
  prism protein.pdb ligand.sdf -o output_dir --ligand-forcefield openff --forcefield amber14sb

  # Using OPLS-AA force field (via LigParGen server, requires internet)
  prism protein.pdb ligand.mol2 -o output_dir --forcefield oplsaa --ligand-forcefield opls

  # Using CGenFF force field (requires web-downloaded files)
  # Single ligand:
  prism protein.pdb dummy.mol2 -o output_dir --forcefield charmm36-jul2022 --ligand-forcefield cgenff --forcefield-path /path/to/cgenff_files
  # Multiple ligands (specify one --forcefield-path per ligand):
  prism -pf protein.pdb -lf ligand1.mol2 -lf ligand2.mol2 -o output_dir --forcefield charmm36-jul2022 --ligand-forcefield cgenff -ffp /path/to/cgenff1 -ffp /path/to/cgenff2

  # Using SwissParam force fields (via SwissParam server, requires internet)
  prism protein.pdb ligand.mol2 -o output_dir --forcefield charmm36-jul2022 --ligand-forcefield mmff    # MMFF-based
  prism protein.pdb ligand.mol2 -o output_dir --forcefield charmm36-jul2022 --ligand-forcefield match   # MATCH
  prism protein.pdb ligand.mol2 -o output_dir --forcefield charmm36-jul2022 --ligand-forcefield hybrid  # Hybrid MMFF-based-MATCH

  # With custom configuration file
  prism protein.pdb ligand.mol2 -o output_dir --config config.yaml

  # Override specific parameters
  prism protein.pdb ligand.mol2 -o output_dir --forcefield amber99sb-ildn --water tip4p --temperature 300

  # Export default configuration template
  prism --export-config my_config.yaml

  # List available force fields
  prism --list-forcefields
        """,
    )

    # Positional arguments (must come before options, or use flags instead)
    parser.add_argument("protein", nargs="?", help="Path to protein PDB file")
    parser.add_argument(
        "ligands",
        nargs="*",
        help="Path(s) to ligand file(s) (MOL2/SDF). For multiple ligands, put all files before options or use --ligand-file flag",
    )

    # Alternative way to specify input files
    parser.add_argument("--protein-file", "-pf", help="Path to protein PDB file (alternative to positional)")
    parser.add_argument(
        "--ligand-file", "-lf", action="append", help="Path to ligand file (can be specified multiple times)"
    )

    # Basic options
    basic = parser.add_argument_group("Basic options")
    basic.add_argument("--output", "-o", default="prism_output", help="Output directory (default: prism_output)")
    basic.add_argument("--config", "-c", help="Path to configuration YAML file")
    basic.add_argument("--overwrite", "-f", action="store_true", help="Overwrite existing files")

    # Force field options
    ff_group = parser.add_argument_group("Force field options")
    ff_group.add_argument(
        "--forcefield",
        "-ff",
        type=str,
        default=None,
        help="Protein force field name (default: amber99sb; membrane mode: amber14sb)",
    )
    ff_group.add_argument(
        "--water", "-w", type=str, default=None, help="Water model name (default: auto-detect from force field)"
    )
    ff_group.add_argument(
        "--ligand-forcefield",
        "-lff",
        type=_ligand_forcefield,
        choices=[spec.key for spec in iter_forcefield_specs()],
        default="gaff",
        help="Ligand force field. OPLS uses LigParGen. MMFF, MATCH and hybrid use SwissParam.",
    )
    ff_group.add_argument(
        "--ligand-number",
        "-n",
        type=int,
        default=None,
        help="Number of ligands (default: auto-detect from input files)",
    )
    ff_group.add_argument(
        "--ligand-charge", type=int, default=None, help="Net charge for ligand backends using the configured charge"
    )
    ff_group.add_argument(
        "--forcefield-path",
        "-ffp",
        type=str,
        action="append",
        default=None,
        help="One directory per ligand, then the FEP mutant. Required for CGenFF and CHARMM-GUI. RTF can use colocated RTF/PRM/PDB files.",
    )
    ff_group.add_argument(
        "--nter",
        type=str,
        default=None,
        help="N-terminal type for pdb2gmx (e.g., 'NH3+' for CHARMM36). Default: auto-select. Use when force field requires specific terminus.",
    )
    ff_group.add_argument(
        "--cter",
        type=str,
        default=None,
        help="C-terminal type for pdb2gmx (e.g., 'COO-' for CHARMM36). Default: auto-select. Use when force field requires specific terminus.",
    )

    # Gaussian RESP charge options
    gaussian_group = parser.add_argument_group("Gaussian RESP charge options")
    gaussian_group.add_argument(
        "--gaussian",
        "-g",
        choices=["hf", "dft"],
        default=None,
        help="Enable Gaussian RESP charge calculation: 'hf' (HF/6-31G*) or 'dft' (B3LYP/6-31G*). Default: disabled (uses AM1-BCC)",
    )
    gaussian_group.add_argument(
        "--isopt",
        choices=["true", "false"],
        default="false",
        help="Perform geometry optimization before ESP calculation (default: false)",
    )
    gaussian_group.add_argument(
        "--respfile",
        "-rf",
        action="append",
        default=None,
        help="Existing RESP mol2. Repeat in ligand order, with the FEP mutant last.",
    )
    gaussian_group.add_argument(
        "--nproc", type=int, default=16, help="Number of processors for Gaussian calculation (default: 16)"
    )
    gaussian_group.add_argument(
        "--mem", type=str, default="4GB", help="Memory allocation for Gaussian calculation (default: 4GB)"
    )

    # Box options
    box_group = parser.add_argument_group("Box options")
    box_group.add_argument(
        "--box-distance", "-d", type=float, default=1.2, help="Distance from protein to box edge in nm (default: 1.2)"
    )
    box_group.add_argument(
        "--box-shape",
        "-bs",
        choices=["cubic", "dodecahedron", "octahedron"],
        default="dodecahedron",
        help="Box shape (default: dodecahedron)",
    )
    box_group.add_argument("--no-center", action="store_true", help="Don't center protein in box")

    # Simulation parameters
    sim_group = parser.add_argument_group("Simulation parameters")
    sim_group.add_argument("--temperature", "-t", type=float, default=310, help="Temperature in K (default: 310)")
    sim_group.add_argument("--pressure", "-p", type=float, default=1.0, help="Pressure in bar (default: 1.0)")
    sim_group.add_argument("--pH", type=float, default=7.0, help="pH for protonation states (default: 7.0)")
    sim_group.add_argument(
        "--protonation",
        "-proton",
        choices=["gromacs", "propka"],
        default="gromacs",
        help="Protonation method: 'gromacs' (default) or 'propka' (pKa-based ionizable residue protonation)",
    )
    sim_group.add_argument("--production-ns", type=float, default=500, help="Production time in ns (default: MD 500, FEP 2 per window)")
    sim_group.add_argument("--dt", type=float, default=0.002, help="Time step in ps (default: 0.002)")
    sim_group.add_argument("--nvt-ps", type=float, default=500, help="NVT equilibration time in ps (default: 500)")
    sim_group.add_argument("--npt-ps", type=float, default=500, help="NPT equilibration time in ps (default: 500)")

    # Ion options
    ion_group = parser.add_argument_group("Ion options")
    ion_group.add_argument("--no-neutralize", action="store_true", help="Don't neutralize the system")
    ion_group.add_argument(
        "--salt-concentration", "-sc", type=float, default=0.15, help="Salt concentration in M (default: 0.15)"
    )
    ion_group.add_argument("--positive-ion", "-pion", default="NA", help="Positive ion type (default: NA)")
    ion_group.add_argument("--negative-ion", "-nion", default="CL", help="Negative ion type (default: CL)")

    # Protein preparation options
    preparation_options.add_options(parser)

    system_options.add_ptm(parser)

    # Energy minimization
    em_group = parser.add_argument_group("Energy minimization")
    em_group.add_argument(
        "--em-tolerance", type=float, default=200.0, help="Energy minimization tolerance in kJ/mol/nm (default: 200.0)"
    )
    em_group.add_argument("--em-steps", type=int, default=10000, help="Maximum EM steps (default: 10000)")

    # Output options
    out_group = parser.add_argument_group("Output options")
    out_group.add_argument(
        "--traj-interval", type=float, default=500, help="Trajectory output interval in ps (default: 500)"
    )
    out_group.add_argument(
        "--energy-interval", type=float, default=10, help="Energy output interval in ps (default: 10)"
    )
    out_group.add_argument("--no-compressed", action="store_true", help="Don't use compressed trajectory format")

    # Utility options
    util_group = parser.add_argument_group("Utility options")
    util_group.add_argument("--list-forcefields", action="store_true", help="List available force fields and exit")
    util_group.add_argument(
        "--install-forcefields",
        action="store_true",
        help="Install additional force fields from PRISM configs to GROMACS",
    )
    util_group.add_argument("--export-config", metavar="FILE", help="Export default configuration to file and exit")
    util_group.add_argument(
        "--gmx-command", default=None, help="GROMACS command to use (auto-detected if not specified)"
    )
    util_group.add_argument(
        "--add",
        metavar="MODULE",
        help="Add a module to PRISM. Use 'prism --add cadd-agent' to set up the CADD-Agent pipeline: "
        "auto-detect MCP servers (chemblfind, MolScope, autodock, PRISM), "
        "configure ~/.claude/settings.json and ~/.claude/CLAUDE.md.",
    )

    # MM/PBSA options
    mmpbsa_group = parser.add_argument_group("MM/PBSA options")
    mmpbsa_group.add_argument(
        "--mmpbsa",
        "-pbsa",
        action="store_true",
        help="Enable MM/PBSA mode. Default: single-frame (EM->NVT->NPT->gmx_MMPBSA, "
        "no production MD). Use --mmpbsa-traj for trajectory-based mode. "
        "Output goes to GMX_PROLIG_MMPBSA/ with mmpbsa_run.sh script.",
    )
    mmpbsa_group.add_argument(
        "--mmpbsa-traj",
        type=float,
        default=None,
        metavar="NS",
        help="Use trajectory-based MM/PBSA with specified production MD length (ns). "
        "Requires --mmpbsa. Default without this flag: single-frame MM/PBSA "
        "(no production MD). Analysis interval defaults to ~1 ns.",
    )
    mmpbsa_group.add_argument(
        "--gmx2amber",
        action="store_true",
        help="Use parmed + AMBER MMPBSA.py instead of gmx_MMPBSA. "
        "Requires AmberTools with parmed. No gmx_MMPBSA needed.",
    )

    # PMF (Steered MD) options
    pmf_group = parser.add_argument_group("PMF (Steered MD) options")
    pmf_group.add_argument(
        "--pmf",
        action="store_true",
        help="Enable PMF mode: build system for steered MD and PMF calculations. "
        "Aligns pull vector to Z-axis and extends box in Z direction.",
    )
    pmf_group.add_argument(
        "--pull-vector",
        "-pullvec",
        type=int,
        nargs=2,
        metavar=("PROT_ATOM", "LIG_ATOM"),
        help="Custom pull vector defined by atom indices: protein atom -> ligand atom. "
        "Default: pocket centroid -> ligand centroid (4A cutoff)",
    )
    pmf_group.add_argument(
        "--pull-mode",
        type=str,
        default="pocket",
        choices=["pocket", "whole_protein"],
        help="Pull direction optimization mode. "
        "'pocket': maximize clearance from binding pocket (default). "
        "'whole_protein': minimize cumulative collisions with all protein atoms along exit path.",
    )
    pmf_group.add_argument(
        "--box-extension",
        "-boxext",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=[0.0, 0.0, 2.0],
        help="Box extension in X, Y, Z directions (nm) for PMF mode. "
        "Default: 0.0 0.0 2.0 (extends Z by 2 nm for pulling space)",
    )
    pmf_group.add_argument(
        "--umbrella-time", type=float, default=10.0, help="Simulation time per umbrella window in ns (default: 10.0)"
    )
    pmf_group.add_argument(
        "--umbrella-spacing", type=float, default=0.05, help="Spacing between umbrella windows in nm (default: 0.05)"
    )
    pmf_group.add_argument(
        "--wham-begin", type=int, default=1000, help="Time in ps to discard for WHAM equilibration (default: 1000)"
    )
    pmf_group.add_argument(
        "--wham-bootstrap",
        type=int,
        default=200,
        help="Number of bootstrap iterations for WHAM error estimation (default: 200)",
    )

    # REST2 (Replica Exchange Solute Tempering) options
    rest2_group = parser.add_argument_group("REST2 (Replica Exchange Solute Tempering) options")
    rest2_group.add_argument(
        "--rest2",
        action="store_true",
        help="Enable REST2 mode: build MD system then generate REST2 replica exchange setup",
    )
    rest2_group.add_argument("--t-ref", type=float, default=310.0, help="Reference temperature in K (default: 310)")
    rest2_group.add_argument(
        "--t-max", type=float, default=450.0, help="Maximum effective temperature in K (default: 450)"
    )
    rest2_group.add_argument("--replica-number", type=int, default=16, help="Number of REST2 replicas (default: 16)")
    rest2_group.add_argument(
        "--rest2-cutoff", type=float, default=0.5, help="Pocket detection cutoff in nm for REST2 (default: 0.5)"
    )

    system_options.add_membrane(parser)

    # FEP (Free Energy Perturbation) options
    fep_group = parser.add_argument_group("FEP (Free Energy Perturbation) options")
    fep_group.add_argument(
        "--fep",
        action="store_true",
        help="Enable FEP mode for relative binding free energy calculations between reference and mutant ligands",
    )
    fep_group.add_argument(
        "--mutant",
        "-mut",
        type=str,
        default=None,
        help="Mutant ligand file for FEP calculations (required when --fep is enabled)",
    )
    fep_group.add_argument("--fep-config", type=str, default=None, help="Path to FEP configuration YAML file")
    fep_group.add_argument(
        "--distance-cutoff",
        type=preparation_options.cutoff,
        default=None,
        help="Distance cutoff for atom mapping in nm (default: 0.08, i.e. 0.8 A)",
    )
    fep_group.add_argument("--charge-cutoff", type=float, help="Charge difference cutoff in elementary charges")
    fep_group.add_argument("--charge-reception", choices=["unique", "surround", "none"], default=None)
    fep_group.add_argument("--recharge-hydrogen", action="store_true", default=None, help="Allow hydrogen charge recipients")
    fep_group.add_argument(
        "--charge-strategy",
        choices=["none", "ref", "mut", "mean"],
        default=None,
        help="Charge strategy for common atoms: none (exact qA->qB interpolation, default), ref, mut, or mean",
    )
    fep_group.add_argument(
        "--cofactor",
        action="append",
        default=None,
        help="Non-perturbed cofactor ligand file(s) (MOL2/SDF) included in bound leg only (repeatable)",
    )
    fep_group.add_argument(
        "--lambda-windows", type=int, default=None, help="Number of lambda windows for FEP calculations (default: 11)"
    )

    fep_group.add_argument("--lambda-strategy", choices=["coupled", "decoupled", "custom"])
    fep_group.add_argument("--lambda-distribution",
                           choices=["linear", "nonlinear", "scurve", "cosine", "blended_scurve", "quadratic"])
    fep_group.add_argument("--softcore", choices=["beutler", "gapsys"])
    fep_group.add_argument("--gapsys-scale-q", type=float, help="Gapsys Coulomb scale in nm/e^2")

    raw_cli_args = sys.argv[1:]
    args = parser.parse_args(raw_cli_args)

    # Reparse with action defaults suppressed to learn which destinations were
    # explicitly supplied. Delegating this to argparse keeps detection aligned
    # with all syntax argparse accepts, including short-option clusters,
    # attached values, ``-alias=value``, and the ``--`` positional terminator.
    action_defaults = [(action, action.default) for action in parser._actions]
    try:
        for action, _default in action_defaults:
            action.default = argparse.SUPPRESS
        explicit_args = parser.parse_args(raw_cli_args)
    finally:
        for action, default in action_defaults:
            action.default = default
    explicit_destinations = frozenset(vars(explicit_args))

    def _cli_option_provided(*option_names):
        """Whether argparse saw any alias for an option explicitly supplied."""
        return any(
            parser._option_string_actions[option_name].dest in explicit_destinations for option_name in option_names
        )

    config_file_data = {}
    if args.config:
        import yaml

        try:
            with open(args.config, "r", encoding="utf-8") as config_handle:
                loaded_config = yaml.safe_load(config_handle)
                config_file_data = {} if loaded_config is None else loaded_config
        except (OSError, yaml.YAMLError) as exc:
            parser.error(f"Unable to read configuration file '{args.config}': {exc}")
        if not isinstance(config_file_data, dict):
            parser.error("The configuration file must contain a top-level YAML mapping.")

    def _yaml_mapping(section_name):
        value = config_file_data.get(section_name, {})
        if value is None:
            return {}
        if not isinstance(value, dict):
            parser.error(f"The YAML '{section_name}' section must be a mapping.")
        return value

    yaml_membrane = config_file_data.get("membrane")
    if yaml_membrane is not None and not isinstance(yaml_membrane, dict):
        parser.error("The YAML 'membrane' section must be a mapping.")
    yaml_membrane = yaml_membrane or {}
    yaml_membrane_enabled = False
    if "membrane" in config_file_data and config_file_data.get("membrane") is not None:
        yaml_enabled_value = yaml_membrane.get("enabled", True)
        if type(yaml_enabled_value) is not bool:
            parser.error("Membrane enabled must be a boolean (true or false).")
        yaml_membrane_enabled = yaml_enabled_value
    effective_membrane = bool(args.membrane or yaml_membrane_enabled)

    if effective_membrane:
        yaml_forcefield = _yaml_mapping("forcefield").get("name")
        yaml_water_model = _yaml_mapping("water_model").get("name")
        yaml_simulation = _yaml_mapping("simulation")
        yaml_ions = _yaml_mapping("ions")
        unsupported_yaml_controls = [
            f"{section}.{key}"
            for section, keys in (
                (
                    "simulation",
                    (
                        "pressure",
                        "dt",
                        "equilibration_nvt_time_ps",
                        "equilibration_npt_time_ps",
                        "nvt_ps",
                        "npt_ps",
                    ),
                ),
                ("box", ("distance", "shape", "center")),
                (
                    "energy_minimization",
                    ("emtol", "nsteps", "em_tolerance", "em_steps"),
                ),
            )
            for key in keys
            if key in _yaml_mapping(section)
        ]
        if unsupported_yaml_controls:
            parser.error(
                "Membrane mode does not consume these generic soluble-system YAML controls: "
                + ", ".join(unsupported_yaml_controls)
                + ". Configure only supported fields under the membrane section."
            )
    else:
        yaml_forcefield = None
        yaml_water_model = None
        yaml_simulation = {}
        yaml_ions = {}

    nested_membrane_forcefield = (
        yaml_membrane.get("protein_forcefield", yaml_membrane.get("forcefield")) if effective_membrane else None
    )
    nested_membrane_water = yaml_membrane.get("water_model", yaml_membrane.get("water")) if effective_membrane else None

    if args.forcefield is None:
        configured_forcefield = yaml_forcefield if yaml_forcefield is not None else nested_membrane_forcefield
        if configured_forcefield is not None and (
            not isinstance(configured_forcefield, str) or not configured_forcefield.strip()
        ):
            parser.error("Configured protein force field must be a non-empty string.")
        args.forcefield = (
            configured_forcefield
            if configured_forcefield is not None
            else ("amber14sb" if effective_membrane else "amber99sb")
        )
    if effective_membrane and args.water is None:
        configured_water = yaml_water_model if yaml_water_model is not None else nested_membrane_water
        if configured_water is not None and (not isinstance(configured_water, str) or not configured_water.strip()):
            parser.error("Configured water model must be a non-empty string.")
        args.water = configured_water if configured_water is not None else "tip3p"

    membrane_temperature = (
        args.temperature
        if _cli_option_provided("--temperature", "-t")
        else yaml_simulation.get("temperature", args.temperature)
    )
    membrane_production_ns = (
        args.production_ns
        if _cli_option_provided("--production-ns")
        else yaml_simulation.get("production_time_ns", yaml_simulation.get("production_ns", args.production_ns))
    )
    membrane_salt_concentration = (
        args.salt_concentration
        if _cli_option_provided("--salt-concentration", "-sc")
        else yaml_ions.get("concentration", args.salt_concentration)
    )
    membrane_positive_ion = (
        args.positive_ion
        if _cli_option_provided("--positive-ion", "-pion")
        else yaml_ions.get("positive_ion", args.positive_ion)
    )
    membrane_negative_ion = (
        args.negative_ion
        if _cli_option_provided("--negative-ion", "-nion")
        else yaml_ions.get("negative_ion", args.negative_ion)
    )

    # Handle --export-config option
    if args.export_config:
        from importlib.resources import files

        default_config = files("prism").joinpath("configs").joinpath("default_config.yaml").read_text(encoding="utf-8")
        with open(args.export_config, "w") as f:
            f.write(default_config)
        print(f"Default configuration exported to: {args.export_config}")
        sys.exit(0)

    # Handle --install-forcefields option
    if args.install_forcefields:
        try:
            from ..utils.forcefield_installer import ForceFieldInstaller

            installer = ForceFieldInstaller()
            installer.install_forcefields_interactive()
        except Exception as e:
            print(f"Error installing force fields: {e}")
            import traceback

            traceback.print_exc()
        sys.exit(0)

    # Handle --add option
    if args.add:
        if args.add == "cadd-agent":
            from ..cadd_setup import setup_cadd_agent

            setup_cadd_agent()
        else:
            print("Unknown module: '{}'. Available modules: cadd-agent".format(args.add))
        sys.exit(0)

    # Handle --list-ptms option
    if getattr(args, "list_ptms", False):
        from ..ptm import iter_ptm_defs

        print("\nSupported post-translational modifications (CCD code -> details):\n")
        print(f"  {'CODE':<6}{'NAME':<28}{'PARENT':<8}{'CHARMM36':<10}{'AMBER':<14}{'STATUS'}")
        print("  " + "-" * 78)
        for d in iter_ptm_defs():
            charmm = d.charmm_resname or "-"
            amber = d.amber_resname or "-"
            status = "ok" if d.validated else "custom params needed"
            print(f"  {d.code:<6}{d.name:<28}{d.parent:<8}{charmm:<10}{amber:<14}{status}")
        print("\nDisulfides: use --ssbond auto (native pdb2gmx, no parameters needed).")
        print("Usage: --ptm CHAIN:RESID:CODE[:CHARGE]   e.g. --ptm A:145:SEP --ptm A:32:TPO:-1")
        sys.exit(0)

    # Handle --list-forcefields option
    if args.list_forcefields:
        try:
            from ..utils.environment import GromacsEnvironment

            env = GromacsEnvironment()
            print("\nAvailable force fields:")
            for ff in env.list_force_fields():
                print(f"  - {ff}")

            # Show water models for default force field
            default_ff_idx = env.get_force_field_index("amber99sb")
            if default_ff_idx:
                print(f"\nWater models for amber99sb:")
                for wm in env.list_water_models(default_ff_idx):
                    print(f"  - {wm}")

            print("\nNote: Water models vary by force field. Specify a force field to see its water models.")
        except Exception as e:
            print(f"Error detecting force fields: {e}")
        sys.exit(0)

    # Check required arguments - handle alternative input methods
    protein_path = args.protein or args.protein_file

    # Collect ligand paths from both positional and flag arguments
    ligand_paths = []
    if args.ligands:  # Positional ligands
        ligand_paths.extend(args.ligands)
    if args.ligand_file:  # Flag-based ligands (can be specified multiple times)
        ligand_paths.extend(args.ligand_file)
    if getattr(args, "cofactor", None):  # Non-perturbed bound-leg cofactors appended after primary ligand
        ligand_paths.extend(args.cofactor)

    if not protein_path:
        parser.error("Protein file is required. Use positional argument or --protein-file flag")

    # Protein-only builds are valid when a membrane or a PTM/disulfide
    # modification is requested (both build a protein-only system that does
    # not need a ligand).
    effective_ptm = bool(args.ptm or args.ssbond or (config_file_data.get("ptm") is not None))
    if not ligand_paths and not effective_membrane and not effective_ptm:
        parser.error(
            "At least one ligand file is required. Provide ligand path(s) as positional "
            "arguments or use --ligand-file flag (protein-only builds require --membrane "
            "or a --ptm/--ssbond modification)."
        )

    # Membrane mode embeds a -lf/--ligand-file ligand by parameterizing it with
    # GAFF/GAFF2 and feeding the resulting AMBER frcmod/lib to PACKMOL-Memgen's
    # --ligand_param.  Two combinations genuinely cannot work; catching them here
    # turns a mid-build failure (minutes in, after packing has started) into an
    # immediate usage error.
    if effective_membrane and ligand_paths:
        from .workflow import WorkflowMixin

        if len(ligand_paths) > 1:
            parser.error(
                f"Membrane mode embeds a single ligand, but {len(ligand_paths)} were given. "
                "PACKMOL-Memgen's --ligand_param takes one FRCMOD:LIB pair, so the extra "
                "ligands could only be dropped silently."
            )
        if args.ligand_forcefield not in WorkflowMixin.MEMBRANE_LIGAND_FORCEFIELDS:
            supported = " or ".join(f"--ligand-forcefield {ff}" for ff in WorkflowMixin.MEMBRANE_LIGAND_FORCEFIELDS)
            parser.error(
                f"Membrane mode cannot embed a ligand parameterized with "
                f"'{args.ligand_forcefield}': the bilayer is built in AMBER, so the ligand needs "
                f"AMBER-side parameters. Use {supported}."
            )

    if effective_membrane and any((args.pmf, args.rest2, args.mmpbsa, args.fep)):
        parser.error("--membrane cannot be combined with --pmf, --rest2, --mmpbsa, or --fep.")

    if effective_membrane:
        unsupported_membrane_options = [
            option
            for option, aliases in (
                ("box distance", ("--box-distance", "-d")),
                ("box shape", ("--box-shape", "-bs")),
                ("pressure", ("--pressure", "-p")),
                ("time step", ("--dt",)),
                ("NVT duration", ("--nvt-ps",)),
                ("NPT duration", ("--npt-ps",)),
                ("energy-minimization tolerance", ("--em-tolerance",)),
                ("energy-minimization steps", ("--em-steps",)),
            )
            if _cli_option_provided(*aliases)
        ]
        if unsupported_membrane_options:
            parser.error(
                "Membrane mode uses a validated fixed protocol for "
                + ", ".join(unsupported_membrane_options)
                + "; these generic soluble-system options are not yet configurable."
            )

    # Validate ligand number
    actual_ligand_count = len(ligand_paths)
    if args.ligand_number is not None:
        if args.ligand_number != actual_ligand_count:
            parser.error(
                f"--ligand-number (-n) specified {args.ligand_number} but {actual_ligand_count} ligand file(s) provided"
            )

    # Validate --mmpbsa-traj requires --mmpbsa
    if args.mmpbsa_traj is not None and not args.mmpbsa:
        parser.error("--mmpbsa-traj requires --mmpbsa to be enabled")

    # Validate --gmx2amber requires --mmpbsa
    if args.gmx2amber and not args.mmpbsa:
        parser.error("--gmx2amber requires --mmpbsa to be enabled")

    # Update args to use resolved paths
    args.protein = protein_path
    args.ligands = ligand_paths
    args.ligand_number = actual_ligand_count

    # Build kwargs from command-line arguments
    kwargs = {}

    # Process command-line overrides for config
    config_overrides = {}

    # General overrides
    if args.gmx_command:
        config_overrides.setdefault("general", {})["gmx_command"] = args.gmx_command

    # Box overrides
    if args.box_distance != 1.2:
        config_overrides.setdefault("box", {})["distance"] = args.box_distance
    if args.box_shape != "dodecahedron":
        config_overrides.setdefault("box", {})["shape"] = args.box_shape
    if args.no_center:
        config_overrides.setdefault("box", {})["center"] = False
    preparation = preparation_options.overrides(args)
    if preparation:
        config_overrides["protein_preparation"] = preparation

    # Simulation overrides
    if args.temperature != 310:
        config_overrides.setdefault("simulation", {})["temperature"] = args.temperature
    if args.pressure != 1.0:
        config_overrides.setdefault("simulation", {})["pressure"] = args.pressure
    if args.pH != 7.0:
        config_overrides.setdefault("simulation", {})["pH"] = args.pH
    if args.protonation != "gromacs":
        config_overrides.setdefault("protonation", {})["method"] = args.protonation
    if args.production_ns != 500:
        config_overrides.setdefault("simulation", {})["production_time_ns"] = args.production_ns
    if args.dt != 0.002:
        config_overrides.setdefault("simulation", {})["dt"] = args.dt
    if args.nvt_ps != 500:
        config_overrides.setdefault("simulation", {})["equilibration_nvt_time_ps"] = args.nvt_ps
    if args.npt_ps != 500:
        config_overrides.setdefault("simulation", {})["equilibration_npt_time_ps"] = args.npt_ps
    if args.ligand_charge is not None:
        config_overrides.setdefault("simulation", {})["ligand_charge"] = args.ligand_charge

    # Ion overrides
    if args.no_neutralize:
        config_overrides.setdefault("ions", {})["neutral"] = False
    if args.salt_concentration != 0.15:
        config_overrides.setdefault("ions", {})["concentration"] = args.salt_concentration
    if args.positive_ion != "NA":
        config_overrides.setdefault("ions", {})["positive_ion"] = args.positive_ion
    if args.negative_ion != "CL":
        config_overrides.setdefault("ions", {})["negative_ion"] = args.negative_ion

    # Energy minimization overrides
    if args.em_tolerance != 200.0:
        config_overrides.setdefault("energy_minimization", {})["emtol"] = args.em_tolerance
    if args.em_steps != 10000:
        config_overrides.setdefault("energy_minimization", {})["nsteps"] = args.em_steps

    # Output overrides
    if args.traj_interval != 500:
        config_overrides.setdefault("output", {})["trajectory_interval_ps"] = args.traj_interval
    if args.energy_interval != 10:
        config_overrides.setdefault("output", {})["energy_interval_ps"] = args.energy_interval
    if args.no_compressed:
        config_overrides.setdefault("output", {})["compressed_trajectory"] = False

    # PMF/Umbrella overrides
    if args.pmf:
        pmf_overrides = {}
        if args.umbrella_time != 10.0:
            pmf_overrides["umbrella_time_ns"] = args.umbrella_time
        if args.umbrella_spacing != 0.05:
            pmf_overrides["umbrella_spacing"] = args.umbrella_spacing
        if args.wham_begin != 1000:
            pmf_overrides["wham_begin"] = args.wham_begin
        if args.wham_bootstrap != 200:
            pmf_overrides["wham_bootstrap"] = args.wham_bootstrap
        if pmf_overrides:
            config_overrides.setdefault("pmf", {}).update(pmf_overrides)

    # In membrane mode, explicit CLI values must also replace YAML when they
    # equal argparse's defaults.  Limit this precedence fix to values that the
    # membrane pipeline actually consumes.
    if effective_membrane:
        if _cli_option_provided("--forcefield", "-ff"):
            config_overrides.setdefault("forcefield", {})["name"] = args.forcefield
        if _cli_option_provided("--water", "-w"):
            config_overrides.setdefault("water_model", {})["name"] = args.water
        if _cli_option_provided("--temperature", "-t"):
            config_overrides.setdefault("simulation", {})["temperature"] = args.temperature
        if _cli_option_provided("--production-ns"):
            config_overrides.setdefault("simulation", {})["production_time_ns"] = args.production_ns
        if _cli_option_provided("--salt-concentration", "-sc"):
            config_overrides.setdefault("ions", {})["concentration"] = args.salt_concentration
        if _cli_option_provided("--positive-ion", "-pion"):
            config_overrides.setdefault("ions", {})["positive_ion"] = args.positive_ion
        if _cli_option_provided("--negative-ion", "-nion"):
            config_overrides.setdefault("ions", {})["negative_ion"] = args.negative_ion

    if args.fep:
        # Explicit flags, even when equal to MD defaults, take precedence over fep.yaml.
        overrides = {}
        for group, field, arg in (
            ("simulation", "production_time_ns", "production_ns"),
            ("simulation", "equilibration_nvt_time_ps", "nvt_ps"),
            ("simulation", "equilibration_npt_time_ps", "npt_ps"),
            ("simulation", "dt", "dt"), ("simulation", "pressure", "pressure"),
            ("simulation", "temperature", "temperature"), ("simulation", "pH", "pH"),
            ("output", "trajectory_interval_ps", "traj_interval"),
            ("output", "energy_interval_ps", "energy_interval"),
        ):
            if arg in explicit_destinations:
                overrides.setdefault(group, {})[field] = getattr(args, arg)
        if preparation:
            overrides["protein_preparation"] = preparation
        if overrides:
            kwargs["fep_overrides"] = overrides

    # Save config overrides if any
    if config_overrides:
        # Create temporary config file with overrides
        import tempfile
        import yaml

        # Merge against the same parsed input used for option precedence.
        base_config = dict(config_file_data)
        for key, value in config_overrides.items():
            base_config[key] = {**_yaml_mapping(key), **value}

        directory = resources.enter_context(tempfile.TemporaryDirectory(prefix="prism-config-"))
        kwargs["config_path"] = os.path.join(directory, "build.yaml")
        with open(kwargs["config_path"], "w", encoding="utf-8") as handle:
            yaml.safe_dump(base_config, handle, default_flow_style=False)
    elif args.config:
        kwargs["config_path"] = args.config

    if args.fep and args.output == "prism_output":
        args.output = _default_fep_output_dir(args.forcefield, args.ligand_forcefield)

    # Build PTM configuration. Explicit --ptm/--ssbond retains the original
    # all-CLI behavior; --phospho-ff may independently override YAML PTM data.
    ptm_config = None
    yaml_ptm = config_file_data.get("ptm")
    if yaml_ptm is not None and not isinstance(yaml_ptm, dict):
        parser.error("The YAML 'ptm' section must be a mapping.")
    cli_ptm_fields = bool(getattr(args, "ptm", None) or getattr(args, "ssbond", None))
    phospho_override = _cli_option_provided("--phospho-ff")
    if cli_ptm_fields or (yaml_ptm is not None and phospho_override):
        from ..ptm import PTMConfig, parse_ptm_cli, parse_ptm_yaml

        try:
            yaml_ptm_config = parse_ptm_yaml(yaml_ptm)
            cli_ptm_config = parse_ptm_cli(args.ptm, args.ssbond, args.phospho_ff)
            ptm_config = PTMConfig(
                requests=cli_ptm_config.requests if cli_ptm_fields else yaml_ptm_config.requests,
                disulfides=cli_ptm_config.disulfides if cli_ptm_fields else yaml_ptm_config.disulfides,
                amber_phospho_ff=(args.phospho_ff if phospho_override else yaml_ptm_config.amber_phospho_ff),
            )
        except ValueError as exc:
            parser.error(str(exc))

    # Build one effective membrane configuration from YAML plus explicit CLI
    # overrides. argparse defaults are deliberately not copied over YAML: only
    # options present in raw_cli_args replace configured values.
    membrane_config = None
    if effective_membrane:
        from ..membrane import parse_membrane_yaml

        membrane_values = dict(yaml_membrane)
        membrane_values["enabled"] = True

        if args.lipid is not None:
            membrane_values["lipids"] = args.lipid
        if args.lipid_ratio is not None:
            membrane_values["ratio"] = args.lipid_ratio
        if _cli_option_provided("--membrane-orient"):
            membrane_values["orient"] = args.membrane_orient
        if _cli_option_provided("--membrane-pdbid"):
            membrane_values["pdb_id"] = args.membrane_pdbid
        if _cli_option_provided("--lipid-ff"):
            membrane_values["lipid_ff"] = args.lipid_ff
        # The two independent route axes: who builds the lipids, who places the
        # water.  Both were reachable only as YAML keys, which made the fast
        # route cost a hand-written config file.  Contradictory combinations
        # (patch + packmol solvation) are not re-checked here -- MembraneConfig
        # owns that rule, and parse_membrane_yaml below turns it into a
        # parser.error, so there is exactly one statement of it.
        if _cli_option_provided("--membrane-bilayer"):
            membrane_values["bilayer_source"] = args.membrane_bilayer
        if _cli_option_provided("--membrane-solvate"):
            membrane_values["solvate"] = args.membrane_solvate
        if _cli_option_provided("--membrane-no-validate-orientation"):
            # The flag is worded negatively; the config field is positive.
            membrane_values["validate_orientation"] = not args.membrane_no_validate_orientation
        if _cli_option_provided("--membrane-center-tolerance"):
            membrane_values["center_tolerance"] = args.membrane_center_tolerance
        if _cli_option_provided("--membrane-posres-bb"):
            membrane_values["posres_fc_backbone"] = args.membrane_posres_bb
        if _cli_option_provided("--membrane-posres-sc"):
            membrane_values["posres_fc_sidechain"] = args.membrane_posres_sc
        if _cli_option_provided("--membrane-posres-lipid"):
            membrane_values["posres_fc_lipid"] = args.membrane_posres_lipid
        if _cli_option_provided("--membrane-ligand-resname"):
            membrane_values["ligand_resname"] = args.membrane_ligand_resname

        # gaff2 is DERIVED from --ligand-forcefield, never configured on its own:
        # it selects the leaprc that PACKMOL-Memgen sources for the ligand, so it
        # must name the same GAFF generation that actually produced the ligand
        # parameters.  A mismatch is silent rather than fatal -- all 83 GAFF atom
        # types are a strict subset of GAFF2's 100 with identical masses, so tleap
        # reads the wrong leaprc without a single warning and only the force
        # constants change (aromatic ca-ca k = 461.1 in gaff.dat vs 354.25 in
        # gaff2.dat: a 23% error).  Deriving here also corrects MembraneConfig's
        # standalone ``gaff2 = True`` default, which contradicts PRISM's own -lff
        # default of plain ``gaff``.  Non-GAFF ligand force fields select neither
        # and leave PACKMOL-Memgen on its documented leaprc.gaff default.
        derived_gaff2 = args.ligand_forcefield == "gaff2"
        # A YAML ``gaff2:`` key cannot be honored as an independent setting -- it
        # would silently contradict the selection above.  Reject the contradiction
        # instead of picking a winner, and keep the boolean type check that
        # overwriting the key would otherwise bypass.
        if "gaff2" in membrane_values:
            yaml_gaff2 = membrane_values["gaff2"]
            if type(yaml_gaff2) is not bool:
                parser.error("Membrane gaff2 must be a boolean (true or false).")
            if yaml_gaff2 != derived_gaff2:
                parser.error(
                    f"Membrane gaff2={yaml_gaff2} contradicts --ligand-forcefield "
                    f"'{args.ligand_forcefield}'; the ligand force field decides which GAFF "
                    "generation is used. Select '-lff gaff2' or '-lff gaff' instead of setting "
                    "membrane.gaff2."
                )
        membrane_values["gaff2"] = derived_gaff2

        if _cli_option_provided("--temperature", "-t"):
            membrane_values["temperature"] = args.temperature
        if _cli_option_provided("--production-ns"):
            membrane_values["production_ns"] = args.production_ns
        if "salt_concentration" not in membrane_values or _cli_option_provided("--salt-concentration", "-sc"):
            membrane_values["salt_concentration"] = membrane_salt_concentration
        if "positive_ion" not in membrane_values or _cli_option_provided("--positive-ion", "-pion"):
            membrane_values["positive_ion"] = membrane_positive_ion
        if "negative_ion" not in membrane_values or _cli_option_provided("--negative-ion", "-nion"):
            membrane_values["negative_ion"] = membrane_negative_ion

        # PACKMOL-Memgen must use the same resolved global protein/water pair
        # that PRISMBuilder reports. These values already honor explicit CLI,
        # top-level YAML, membrane YAML, then mode defaults in that order.
        membrane_values["protein_forcefield"] = args.forcefield
        membrane_values["water_model"] = args.water

        try:
            membrane_config = parse_membrane_yaml(
                membrane_values,
                temperature=membrane_temperature,
                production_ns=membrane_production_ns,
            )
        except ValueError as exc:
            parser.error(str(exc))

    # Create and run PRISM Builder
    builder = PRISMBuilder(
        args.protein,
        args.ligands,  # Now a list of ligand paths
        args.output,
        ligand_forcefield=args.ligand_forcefield,
        forcefield=args.forcefield,
        water_model=args.water,
        overwrite=args.overwrite,
        forcefield_path=args.forcefield_path,
        nter=args.nter,  # N-terminal type
        cter=args.cter,  # C-terminal type
        gaussian_method=args.gaussian,  # Gaussian RESP method (hf/dft)
        do_optimization=(args.isopt == "true"),  # Geometry optimization
        resp_files=args.respfile,  # Existing RESP mol2 files
        gaussian_nproc=args.nproc,  # Gaussian processors
        gaussian_mem=args.mem,  # Gaussian memory
        pmf_mode=args.pmf,  # PMF mode flag
        pullvec=tuple(args.pull_vector) if args.pull_vector else None,  # Pull vector atom indices
        pull_mode=args.pull_mode,  # Pull direction optimization mode (pocket/whole_protein)
        box_extension=tuple(args.box_extension) if args.box_extension else None,  # Box extension (X,Y,Z)
        rest2_mode=args.rest2,  # REST2 mode flag
        t_ref=args.t_ref,  # REST2 reference temperature
        t_max=args.t_max,  # REST2 max effective temperature
        n_replicas=args.replica_number,  # REST2 number of replicas
        rest2_cutoff=args.rest2_cutoff,  # REST2 pocket detection cutoff
        mmpbsa_mode=args.mmpbsa,  # MMPBSA mode flag
        mmpbsa_traj_ns=args.mmpbsa_traj if args.mmpbsa else None,  # Trajectory-based MMPBSA length (ns)
        gmx2amber=args.gmx2amber if args.mmpbsa else False,  # AMBER MMPBSA.py backend
        fep_mode=args.fep if hasattr(args, "fep") else False,  # FEP mode flag
        mutant_ligand=args.mutant if hasattr(args, "mutant") else None,  # Mutant ligand for FEP
        fep_config=args.fep_config if hasattr(args, "fep_config") else None,  # FEP config file
        distance_cutoff=args.distance_cutoff if hasattr(args, "distance_cutoff") else 0.08,  # Atom mapping cutoff
        charge_cutoff=getattr(args, "charge_cutoff", None),
        charge_strategy=getattr(args, "charge_strategy", "none"),
        charge_reception=getattr(args, "charge_reception", "surround"),
        recharge_hydrogen=getattr(args, "recharge_hydrogen", False),
        lambda_windows=getattr(args, "lambda_windows", None),
        lambda_strategy=getattr(args, "lambda_strategy", None),
        lambda_distribution=getattr(args, "lambda_distribution", None),
        softcore=getattr(args, "softcore", None),
        gapsys_scale_q=getattr(args, "gapsys_scale_q", None),
        ptm_config=ptm_config,  # Post-translational modifications / disulfides
        membrane_config=membrane_config,  # Membrane protein build
        **kwargs,
    )

    builder.run()
