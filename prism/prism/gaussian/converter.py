#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MOL2 to XYZ Coordinate Converter for Gaussian Calculations

This module provides functionality to convert MOL2 files to XYZ format
for use with Gaussian quantum chemistry calculations.
"""

import os
from typing import List, Tuple, Optional

# Import color utilities
try:
    from ..utils.colors import print_success, print_info, print_warning, print_error
except ImportError:
    try:
        from prism.utils.colors import print_success, print_info, print_warning, print_error
    except ImportError:

        def print_success(x, **kwargs):
            prefix = kwargs.get("prefix", "")
            print(f"{prefix}[OK] {x}")

        def print_info(x, **kwargs):
            prefix = kwargs.get("prefix", "")
            print(f"{prefix}[INFO] {x}")

        def print_warning(x, **kwargs):
            prefix = kwargs.get("prefix", "")
            print(f"{prefix}[WARN] {x}")

        def print_error(x, **kwargs):
            prefix = kwargs.get("prefix", "")
            print(f"{prefix}[ERROR] {x}")


class CoordinateConverter:
    """
    Converter for molecular coordinate formats.

    Provides conversion between MOL2 and XYZ formats for Gaussian calculations.
    """

    # Element symbol mapping from atomic number
    ATOMIC_SYMBOLS = {
        1: "H",
        2: "He",
        3: "Li",
        4: "Be",
        5: "B",
        6: "C",
        7: "N",
        8: "O",
        9: "F",
        10: "Ne",
        11: "Na",
        12: "Mg",
        13: "Al",
        14: "Si",
        15: "P",
        16: "S",
        17: "Cl",
        18: "Ar",
        19: "K",
        20: "Ca",
        21: "Sc",
        22: "Ti",
        23: "V",
        24: "Cr",
        25: "Mn",
        26: "Fe",
        27: "Co",
        28: "Ni",
        29: "Cu",
        30: "Zn",
        31: "Ga",
        32: "Ge",
        33: "As",
        34: "Se",
        35: "Br",
        36: "Kr",
        37: "Rb",
        38: "Sr",
        39: "Y",
        40: "Zr",
        41: "Nb",
        42: "Mo",
        43: "Tc",
        44: "Ru",
        45: "Rh",
        46: "Pd",
        47: "Ag",
        48: "Cd",
        49: "In",
        50: "Sn",
        51: "Sb",
        52: "Te",
        53: "I",
        54: "Xe",
        55: "Cs",
        56: "Ba",
        57: "La",
        58: "Ce",
        59: "Pr",
        60: "Nd",
        61: "Pm",
        62: "Sm",
        63: "Eu",
        64: "Gd",
        65: "Tb",
        66: "Dy",
        67: "Ho",
        68: "Er",
        69: "Tm",
        70: "Yb",
        71: "Lu",
        72: "Hf",
        73: "Ta",
        74: "W",
        75: "Re",
        76: "Os",
        77: "Ir",
        78: "Pt",
        79: "Au",
        80: "Hg",
        81: "Tl",
        82: "Pb",
        83: "Bi",
        84: "Po",
        85: "At",
        86: "Rn",
        87: "Fr",
        88: "Ra",
        89: "Ac",
        90: "Th",
        91: "Pa",
        92: "U",
    }

    # Reverse mapping: symbol to atomic number
    SYMBOL_TO_NUMBER = {v: k for k, v in ATOMIC_SYMBOLS.items()}

    def __init__(self, verbose: bool = True):
        """
        Initialize the coordinate converter.

        Parameters
        ----------
        verbose : bool
            Whether to print progress information
        """
        self.verbose = verbose

    def parse_mol2(self, mol2_file: str) -> Tuple[List[Tuple[str, float, float, float]], List[float], str]:
        """
        Parse a MOL2 file to extract atomic coordinates and charges.

        Parameters
        ----------
        mol2_file : str
            Path to the MOL2 file

        Returns
        -------
        Tuple[List[Tuple], List[float], str]
            - List of (element, x, y, z) tuples
            - List of partial charges
            - Molecule name
        """
        from .mol2 import read_mol2

        name, records, _ = read_mol2(mol2_file, require_charges=False)
        atoms = [(a.element, *a.xyz) for a in records]
        charges = [a.charge if a.charge is not None else 0.0 for a in records]
        return atoms, charges, name

    def _extract_element(self, atom_name: str, atom_type: str) -> str:
        from .mol2 import element

        return element(atom_type)

    def write_xyz(self, atoms: List[Tuple[str, float, float, float]], xyz_file: str, comment: str = "") -> str:
        """
        Write atoms to XYZ format file.

        Parameters
        ----------
        atoms : List[Tuple]
            List of (element, x, y, z) tuples
        xyz_file : str
            Path to output XYZ file
        comment : str
            Comment line for XYZ file

        Returns
        -------
        str
            Path to the written XYZ file
        """
        with open(xyz_file, "w") as f:
            # Number of atoms
            f.write(f"{len(atoms)}\n")

            # Comment line
            f.write(f"{comment}\n")

            # Atom coordinates
            for element, x, y, z in atoms:
                f.write(f"{element:2s}  {x:14.8f}  {y:14.8f}  {z:14.8f}\n")

        return xyz_file

    def mol2_to_xyz(self, mol2_file: str, xyz_file: Optional[str] = None) -> str:
        """
        Convert MOL2 file to XYZ format.

        Parameters
        ----------
        mol2_file : str
            Path to input MOL2 file
        xyz_file : str, optional
            Path to output XYZ file. If not provided, uses same name with .xyz extension

        Returns
        -------
        str
            Path to the output XYZ file
        """
        if self.verbose:
            print_info(f"Converting MOL2 to XYZ: {mol2_file}")

        # Determine output file path
        if xyz_file is None:
            xyz_file = os.path.splitext(mol2_file)[0] + ".xyz"

        # Parse MOL2
        atoms, charges, mol_name = self.parse_mol2(mol2_file)

        if self.verbose:
            print_info(f"  Found {len(atoms)} atoms in molecule '{mol_name}'")

        # Write XYZ
        comment = f"Converted from {os.path.basename(mol2_file)} | {mol_name}"
        self.write_xyz(atoms, xyz_file, comment)

        if self.verbose:
            print_success(f"  XYZ file written: {xyz_file}")

        return xyz_file

    def get_atoms_from_mol2(self, mol2_file: str) -> List[Tuple[str, float, float, float]]:
        """
        Get atom list from MOL2 file.

        Parameters
        ----------
        mol2_file : str
            Path to MOL2 file

        Returns
        -------
        List[Tuple]
            List of (element, x, y, z) tuples
        """
        atoms, _, _ = self.parse_mol2(mol2_file)
        return atoms

    def get_charges_from_mol2(self, mol2_file: str) -> Tuple[List[float], int]:
        """
        Get partial charges and net charge from MOL2 file.

        Parameters
        ----------
        mol2_file : str
            Path to MOL2 file

        Returns
        -------
        Tuple[List[float], int]
            - List of partial charges
            - Net charge (rounded to integer)
        """
        from .mol2 import integral_charge, read_mol2

        _, records, _ = read_mol2(mol2_file)
        charges = [a.charge for a in records]
        return charges, integral_charge(charges)


def mol2_to_xyz(mol2_file: str, xyz_file: Optional[str] = None, verbose: bool = True) -> str:
    """
    Convert MOL2 file to XYZ format.

    Convenience function that wraps CoordinateConverter.mol2_to_xyz().

    Parameters
    ----------
    mol2_file : str
        Path to input MOL2 file
    xyz_file : str, optional
        Path to output XYZ file. If not provided, uses same name with .xyz extension
    verbose : bool
        Whether to print progress information

    Returns
    -------
    str
        Path to the output XYZ file

    Examples
    --------
    >>> from prism.gaussian import mol2_to_xyz
    >>> xyz_path = mol2_to_xyz("ligand.mol2")
    >>> print(f"XYZ file created: {xyz_path}")
    """
    converter = CoordinateConverter(verbose=verbose)
    return converter.mol2_to_xyz(mol2_file, xyz_file)
