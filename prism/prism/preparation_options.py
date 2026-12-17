"""Protein preparation options shared by native, managed and MCP builders."""

from __future__ import annotations

from collections.abc import Mapping

from .fep_settings import positive


_FIELDS = {
    "ion_mode": "ion_handling_mode",
    "metal_distance_cutoff": "metal_distance_cutoff",
    "crystal_water": "keep_crystal_water",
    "crystal_water_cutoff": "crystal_water_cutoff",
    "no_remove_artifacts": "remove_crystallization_artifacts",
    "nterm_met": "nterm_met",
}
FLAGS = tuple("--" + key.replace("_", "-") for key in _FIELDS)
ION_MODES = ("smart", "keep_all", "remove_all")
WATER_MODES = ("pocket", "all", "none")
NTERM_MODES = ("keep", "drop", "auto")


def cutoff(value):
    return positive(value, "distance cutoff")


def add_options(parser):
    group = parser.add_argument_group("Protein preparation")
    group.add_argument("--ion-mode", "-im", choices=ION_MODES, help="Metal ion policy (default: smart)")
    group.add_argument(
        "--metal-distance-cutoff",
        "-dc",
        type=cutoff,
        metavar="ANGSTROM",
        help="Protein-to-metal cutoff in angstroms (default: 5.0)",
    )
    water = group.add_mutually_exclusive_group()
    water.add_argument("--crystal-water", choices=WATER_MODES, help="Water retention (default: pocket)")
    water.add_argument(
        "--keep-crystal-water",
        "-kcw",
        dest="crystal_water",
        action="store_const",
        const="all",
        help="Alias for --crystal-water all",
    )
    group.add_argument(
        "--crystal-water-cutoff",
        type=cutoff,
        metavar="ANGSTROM",
        help="Pocket-water cutoff from ligand heavy atoms in angstroms (default: 8.0)",
    )
    group.add_argument(
        "--no-remove-artifacts", "-nra", action="store_true", default=None, help="Keep crystallization artifacts"
    )
    group.add_argument("--nterm-met", choices=NTERM_MODES, help="N-terminal MET policy (default: keep)")


def forwarded_args(args):
    """Forward only explicit options so omitted values retain YAML precedence."""
    for key, flag in zip(_FIELDS, FLAGS):
        value = getattr(args, key, None)
        if value is not None and value is not False:
            yield flag
            if value is not True:
                yield str(value)


def overrides(args):
    result = {}
    for key, field in _FIELDS.items():
        value = getattr(args, key, None)
        if value is not None:
            result[field] = not value if key == "no_remove_artifacts" else value
    return normalize(result)


def normalize(source):
    """Resolve legacy keys within each layer before merging it with defaults."""
    if not isinstance(source, Mapping):
        raise ValueError("Expected a mapping for protein_preparation")
    values = dict(source)
    for alias, field in (
        ("distance_cutoff", "metal_distance_cutoff"),
        ("remove_artifacts", "remove_crystallization_artifacts"),
    ):
        if alias in values:
            values.setdefault(field, values.pop(alias))
    for key in ("metal_distance_cutoff", "crystal_water_cutoff"):
        if key in values:
            values[key] = positive(values[key], key)
    if type(values.get("keep_crystal_water")) is bool:
        values["keep_crystal_water"] = "all" if values["keep_crystal_water"] else "none"
    for key, choices in (
        ("ion_handling_mode", ION_MODES),
        ("keep_crystal_water", WATER_MODES),
        ("nterm_met", NTERM_MODES),
    ):
        if key in values and values[key] not in choices:
            raise ValueError(f"Unsupported {key}, choose from {choices}")
    if not isinstance(values.get("remove_crystallization_artifacts", True), bool):
        raise ValueError("remove_crystallization_artifacts must be a boolean")
    return values
