"""Shared native builder options for membrane and modified protein systems."""

# The membrane option sets are imported, never restated.  ``prism/__init__.py``
# already imports ``prism.membrane`` eagerly, so this costs nothing at startup,
# and it means a route this CLI has never heard of becomes selectable the moment
# ``prism.membrane.config`` learns it -- a hand-copied ``choices=[...]`` is
# exactly the kind of duplicate that drifts out of sync with its source.
from .membrane.config import (
    BILAYER_SOURCES,
    ORIENTATION_METHODS,
    SOLVATE_MODES,
    membrane_defaults,
)

# Per-choice help for the two independent membrane route selectors and for the
# orientation source.  Only the prose lives here, keyed by the name it describes:
# whether a name is *offered* is decided by the imported sets above, so a set
# that grows a member still renders complete help, and one that loses a member
# drops the stale sentence along with the choice.
#
# The two route axes are easy to confuse, so each string says which of the two it
# belongs to: ``bilayer_source`` is about the LIPIDS, ``solvate`` about the WATER.
_BILAYER_SOURCE_HELP = {
    "packmol": (
        "'packmol' packs lipids around the solute from single lipid conformers -- validated, "
        "slower, and the only option for a lipid with no bundled patch."
    ),
    "patch": (
        "'patch' tiles a bundled pre-equilibrated Lipid21 bilayer in the membrane plane and "
        "deletes the lipids the solute overlaps: 75 s against >600 s measured on a class-C "
        "GPCR homodimer, where the packmol wet pack never finished at all. It produces a "
        "water-free system, so it requires --membrane-solvate gromacs (or auto)."
    ),
    "auto": (
        "'auto' tiles a patch when this composition has one bundled and nothing rules it out, "
        "and otherwise packs with packmol -- it never turns a request packmol could have built "
        "into one that fails."
    ),
}

_SOLVATE_MODE_HELP = {
    "packmol": (
        "'packmol' lets PACKMOL-Memgen place water and ions in the same run that packs the "
        "lipids -- the validated route, and the step that stops finishing on a large system, "
        "because it is placing ~10^5 molecules instead of ~10^2."
    ),
    "gromacs": (
        "'gromacs' packs dry and then runs gmx solvate plus gmx genion, with an inflated "
        "carbon radius and a geometric purge of the water that still lands in the hydrophobic "
        "core."
    ),
    "auto": (
        "'auto' takes gromacs only when the projected water count makes the wet pack "
        "impractical, and packmol otherwise."
    ),
}

_ORIENT_METHOD_HELP = {
    "auto": (
        "'auto' measures the input against the bilayer frame and runs MEMEMBED only when the "
        "structure is not already membrane-framed, so an unoriented PDB needs no extra flag "
        "and a frame you prepared deliberately is left untouched. It fails closed: if MEMEMBED "
        "is needed and not installed, the build stops instead of packing an unoriented solute."
    ),
    "preoriented": ("'preoriented' trusts the input frame as given."),
    "memembed": (
        "'memembed' orients the structure with MEMEMBED. PRISM runs the binary itself -- "
        "PACKMOL-Memgen orients nothing -- which is what lets the fast route start from an "
        "unoriented structure."
    ),
    "opm": ("'opm' fetches an already-oriented structure from OPM by PDB id (--membrane-pdbid)."),
    "ppm": (
        "'ppm' is recognised but not automated: run the PPM server or the standalone 'immers' "
        "binary yourself and pass its output as preoriented."
    ),
}


def _ordered_choices(allowed, preferred):
    """Render an unordered config set as a stable argparse ``choices`` list.

    The option sets in :mod:`prism.membrane.config` are ``set`` literals and
    ``str`` hashing is randomised per process, so iterating one straight into
    ``choices`` would reshuffle ``--help`` between runs.  ``preferred`` fixes the
    order of the names this module has prose for; anything the config grows later
    is appended sorted rather than dropped, so an unknown-to-here backend is
    still selectable (and still visible) without editing this file.
    """
    ordered = [name for name in preferred if name in allowed]
    ordered.extend(sorted(str(name) for name in allowed if name not in preferred))
    return ordered


def _describe_choices(allowed, descriptions):
    """Join the per-choice prose for the choices this config actually offers."""
    return " ".join(text for name, text in descriptions.items() if name in allowed)


def add_ptm(parser, *, discovery=True):
    # Post-translational modification (PTM) options
    ptm_group = parser.add_argument_group("Post-translational modifications (PTM)")
    ptm_group.add_argument(
        "--ptm",
        action="append",
        default=None,
        metavar="CHAIN:RESID:CODE[:CHARGE]",
        help="Mark a residue as a PTM by wwPDB CCD code (repeatable). "
        "Examples: --ptm A:145:SEP (phosphoserine), --ptm A:32:TPO:-1 (monoanionic). "
        "CHARMM36 builds these directly; AMBER phospho uses the tleap+phosaa route. "
        "Run --list-ptms to see supported codes. The modified atoms must be present in the input PDB.",
    )
    ptm_group.add_argument(
        "--ssbond",
        choices=["auto", "none"],
        default=None,
        help="Disulfide handling: auto (detect SG-SG pairs and form bonds) or none. "
        "Enabling any PTM/ssbond option activates the PTM staging step.",
    )
    ptm_group.add_argument(
        "--phospho-ff",
        choices=["phosaa19SB", "phosaa14SB", "phosaa10"],
        default="phosaa19SB",
        help="AMBER phosphorylation parameter set for the tleap route (default: phosaa19SB)",
    )
    if discovery:
        ptm_group.add_argument("--list-ptms", action="store_true", help="List supported PTM codes and exit")

    return ptm_group


def add_membrane(parser):
    # Membrane protein options
    #
    # Defaults are read from MembraneConfig rather than repeated here: argparse's
    # own defaults for these flags are inert (every one is applied only when
    # _cli_option_provided says it was typed), so a hardcoded "(default: ...)" in
    # help text is a claim this file cannot keep true when the config changes its
    # mind about the default route.
    membrane_field_defaults = membrane_defaults()
    memb_group = parser.add_argument_group("Membrane protein options")
    memb_group.add_argument(
        "--membrane",
        action="store_true",
        help="Build an all-atom protein-in-bilayer system with a semiisotropic membrane "
        "equilibration protocol. Output in GMX_PROLIG_MEMB/. The bilayer is packed by "
        "PACKMOL-Memgen or tiled from a bundled pre-equilibrated patch (--membrane-bilayer), "
        "then converted to GROMACS. A ligand is embedded alongside the protein by passing it "
        "with -lf/--ligand-file, which PRISM parameterizes with GAFF/GAFF2 itself; pre-built "
        "AMBER parameters can still be supplied through the YAML membrane keys ligand_frcmod "
        "+ ligand_lib.",
    )
    memb_group.add_argument(
        "--lipid",
        action="append",
        default=None,
        metavar="LIPID",
        help="Lipid type for the bilayer (repeatable for mixtures), e.g. --lipid POPC --lipid CHL1. Default: POPC",
    )
    memb_group.add_argument(
        "--lipid-ratio",
        type=int,
        action="append",
        default=None,
        metavar="N",
        help="Molar ratio per lipid (parallel to --lipid), e.g. --lipid POPC --lipid CHL1 --lipid-ratio 10 --lipid-ratio 1",
    )
    memb_group.add_argument(
        "--lipid-ff",
        choices=["lipid17", "lipid21"],
        default="lipid21",
        help="Lipid force field for automated membrane parameterization (default: lipid21).",
    )
    memb_group.add_argument(
        "--membrane-bilayer",
        choices=_ordered_choices(BILAYER_SOURCES, tuple(_BILAYER_SOURCE_HELP)),
        default=None,
        help="Which backend builds the BILAYER -- this flag is about the LIPIDS; "
        "--membrane-solvate is the separate question of who places the WATER. "
        + _describe_choices(BILAYER_SOURCES, _BILAYER_SOURCE_HELP)
        + f" Default: {membrane_field_defaults['bilayer_source']}. Overrides membrane.bilayer_source "
        "in the --config YAML; omit it to keep the configured value.",
    )
    memb_group.add_argument(
        "--membrane-solvate",
        choices=_ordered_choices(SOLVATE_MODES, tuple(_SOLVATE_MODE_HELP)),
        default=None,
        help="Which backend places the WATER and ions -- this flag is about the WATER; "
        "--membrane-bilayer is the separate question of who builds the LIPIDS. "
        + _describe_choices(SOLVATE_MODES, _SOLVATE_MODE_HELP)
        + f" Default: {membrane_field_defaults['solvate']}. Overrides membrane.solvate in the "
        "--config YAML; omit it to keep the configured value.",
    )
    memb_group.add_argument(
        "--membrane-orient",
        choices=_ordered_choices(ORIENTATION_METHODS, tuple(_ORIENT_METHOD_HELP)),
        default=None,
        help="Membrane-normal orientation source. The bilayer is always built centred on "
        "z = 0 and the solute is never moved to meet it, so this decides whether the "
        "structure arrives membrane-framed. "
        + _describe_choices(ORIENTATION_METHODS, _ORIENT_METHOD_HELP)
        + f" Default: {membrane_field_defaults['orient']}.",
    )
    memb_group.add_argument(
        "--membrane-pdbid",
        default=None,
        help="PDB id to fetch a pre-oriented structure from OPM (with --membrane-orient opm)",
    )
    memb_group.add_argument(
        "--membrane-no-validate-orientation",
        action="store_true",
        help="Skip the pre-pack check that a 'preoriented' input really is membrane-framed. "
        "BOTH bilayer routes ALWAYS build the bilayer centred on z=0 and leave the solute at "
        "its input coordinates -- neither moves the protein to meet the membrane. So a structure "
        "that is not membrane-framed (a raw crystallographic PDB, an OPM/PPM model that was "
        "later re-centred, anything whose z origin is not the bilayer midplane) gets packed "
        "OUTSIDE the membrane, and the build still succeeds: you end up with a solvated protein "
        "sitting next to a bilayer rather than inside it. The check measures the median z of the "
        "membrane-spanning region against z=0. Disable this only if you have already validated "
        "your own frame of reference.",
    )
    memb_group.add_argument(
        "--membrane-center-tolerance",
        type=float,
        default=15.0,
        metavar="ANGSTROM",
        help="How far (Angstrom) the membrane-spanning region of a 'preoriented' input may sit "
        "from the z=0 bilayer midplane before the orientation check rejects it (default: 15.0). "
        "Raise it for an unusually thick or strongly asymmetric bilayer. Has no effect together "
        "with --membrane-no-validate-orientation.",
    )
    memb_group.add_argument(
        "--membrane-posres-bb",
        type=float,
        default=1000.0,
        metavar="FC",
        help="Position-restraint force constant on protein backbone atoms in kJ/mol/nm^2 for the "
        "staged membrane equilibration (default: 1000). This is the full-strength value applied "
        "in the first restrained stage; later stages scale it down and production runs "
        "unrestrained. Lower it to let the fold relax sooner, raise it to hold a fragile or "
        "low-resolution model in place while the lipids anneal around it.",
    )
    memb_group.add_argument(
        "--membrane-posres-sc",
        type=float,
        default=500.0,
        metavar="FC",
        help="Position-restraint force constant on protein side-chain atoms in kJ/mol/nm^2 for "
        "the staged membrane equilibration (default: 500). Deliberately weaker than the backbone "
        "so side chains can settle into the lipid packing while the fold itself stays put.",
    )
    memb_group.add_argument(
        "--membrane-posres-lipid",
        type=float,
        default=1000.0,
        metavar="FC",
        help="Position-restraint force constant on lipid headgroups in kJ/mol/nm^2 during the "
        "restrained equilibration stages (default: 1000). Keeps the freshly packed bilayer flat "
        "while water and ions equilibrate around it; the lipids are released one stage before the "
        "protein backbone. Pass 0 to leave the lipids free from the start.",
    )
    memb_group.add_argument(
        "--membrane-ligand-resname",
        default="LIG",
        metavar="RESNAME",
        help="Residue name of a ligand embedded in the bilayer alongside the protein "
        "(default: LIG). It names the unit PRISM writes when it parameterizes a "
        "-lf/--ligand-file ligand for this build, so on that path the flag renames the ligand "
        "residue in the finished system. With pre-built AMBER parameters supplied through the "
        "YAML membrane keys ligand_frcmod/ligand_lib it is a lookup key instead, and must match "
        "the unit name inside that .lib.",
    )

    return memb_group


def add_managed_options(parser):
    """Retain native choices and repeatability while preserving omitted YAML values."""
    names = []
    for group in (add_ptm(parser, discovery=False), add_membrane(parser)):
        for option in group._group_actions:
            option.default = None
            names.append((option.dest, option.option_strings[0]))
    parser.set_defaults(system_options=tuple(names))


def forwarded_args(args):
    for name, flag in getattr(args, "system_options", ()):
        value = getattr(args, name, None)
        if value is None:
            continue
        for entry in value if isinstance(value, list) else [value]:
            yield flag
            if entry is not True:
                yield str(entry)
