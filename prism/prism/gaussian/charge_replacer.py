#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RESP Charge Replacer for GROMACS ITP Files

This module provides functionality to replace AM1-BCC charges in GROMACS ITP files
with RESP charges from Gaussian calculations.
"""

import math
import os
import re
import shutil
import tempfile
from pathlib import Path

from .mol2 import element, integral_charge, read_mol2
from ..forcefield.ligand_files import _replace_field, atom_rows
from typing import Dict, Optional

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


class RESPChargeReplacer:
    """
    Replace charges in GROMACS ITP files with RESP charges from MOL2 files.

    Require unique atom names, matching elements, complete connectivity and
    an unchanged molecular charge. Never assign by position alone.
    """

    def __init__(self, resp_mol2_path: str, verbose: bool = True):
        """
        Initialize the RESP charge replacer.

        Parameters
        ----------
        resp_mol2_path : str
            Path to RESP MOL2 file with calculated charges
        verbose : bool
            Whether to print progress information
        """
        self.resp_mol2_path = resp_mol2_path
        self.verbose = verbose
        self.charges = {}  # atom_name -> charge
        self.charges_list = []  # [(atom_name, charge), ...] in order

        # Load charges on initialization
        self.load_resp_charges()

    def load_resp_charges(self) -> Dict[str, float]:
        _, records, bonds = read_mol2(self.resp_mol2_path)
        self._by_name = {r.name.upper(): r for r in records}
        if len(self._by_name) != len(records):
            raise ValueError("Ambiguous RESP atom names")
        self._bonds = bonds
        self.charges_list = [(a.name, a.charge) for a in records]
        self.charges = dict(self.charges_list)
        return self.charges

    def _checked_mapping(self, text):
        rows = atom_rows(text)
        names = [r[4].upper() for _, r in rows]
        if len(rows) != len(self._by_name) or set(names) != set(self._by_name):
            raise ValueError("Expected a complete one-to-one RESP atom name match")
        by_id = {}
        mapped = []
        for (_, row), name in zip(rows, names):
            if len(row) not in (7, 8):
                raise ValueError("RESP replacement requires a single-state ligand topology")
            record = self._by_name[name]
            if element(row[1]) != record.element:
                raise ValueError(f"RESP element mismatch at {name}")
            by_id[int(row[0])] = record.number
            mapped.append(record.charge)
        topology = set()
        section = ""
        for line in text.splitlines():
            body = line.partition(";")[0].strip()
            if body.startswith("["):
                section = body.strip("[] ").lower()
            elif body and section in ("bonds", "constraints"):
                if body.startswith("#"):
                    raise ValueError("Conditional ligand connectivity cannot verify a RESP mapping")
                a, b = map(int, body.split()[:2])
                if a not in by_id or b not in by_id or a == b:
                    raise ValueError("Invalid topology bond in RESP mapping")
                topology.add(tuple(sorted((by_id[a], by_id[b]))))
        if self._bonds != topology or (len(rows) > 1 and not topology):
            raise ValueError("RESP molecule connectivity differs from the ligand topology")
        expected = integral_charge(float(r[6]) for _, r in rows)
        if expected != integral_charge(mapped):
            raise ValueError("RESP and topology net charges differ")
        # Correct only precision loss in a complete input. Keep equal charges
        # equal when the largest magnitude occurs on equivalent atoms.
        residual = expected - math.fsum(mapped)
        if abs(residual) > 1.e-10:
            largest = max(mapped, key=lambda q: (abs(q), q))
            count = mapped.count(largest)
            mapped = [q + residual / count if q == largest else q for q in mapped]
        return rows, mapped, expected

    def replace_itp_charges(self, itp_path: str, output_path: Optional[str] = None, backup: bool = True) -> str:
        """Transfer every charge atomically and preserve masses, comments and bond parameters."""
        src = Path(itp_path)
        dst = Path(output_path) if output_path is not None else src
        if dst.is_symlink():
            raise ValueError(f"Refusing to replace a symlink: {dst}")
        text = src.read_bytes().decode("utf-8")
        rows, mapped, expected = self._checked_mapping(text)
        lines = text.splitlines(keepends=True)
        cumulative = 0.
        for (i, _), charge in zip(rows, mapped):
            line = _replace_field(lines[i], 6, f"{charge:.12g}")
            cumulative += charge
            lines[i] = re.sub(r"(?<=;)(\s*qtot\s+)[+-]?[\d.]+(?:[eE][+-]?\d+)?",
                              lambda m: m[1] + f"{cumulative:.6f}", line)
        updated = "".join(lines)
        if abs(math.fsum(float(row[6]) for _, row in atom_rows(updated)) - expected) > 1.e-8:
            raise ValueError("Nonconserving RESP transfer")
        with tempfile.TemporaryDirectory(prefix=".resp-", dir=dst.parent) as tmp:
            staged = Path(tmp) / "parameters"
            staged.write_bytes(updated.encode("utf-8"))
            shutil.copymode(src, staged)
            if backup and dst.resolve() == src.resolve():
                saved = Path(tmp) / "old"
                shutil.copy2(src, saved)
                os.replace(saved, str(src) + ".bak")
            os.replace(staged, dst)
        if self.verbose:
            print_success(f"Replaced {len(rows)} validated charges in {dst}")
        return str(dst)


def replace_itp_charges(
    itp_path: str, resp_mol2_path: str, output_path: Optional[str] = None, backup: bool = True, verbose: bool = True
) -> str:
    """
    Replace charges in ITP file with RESP charges from MOL2 file.

    Convenience function that wraps RESPChargeReplacer.

    Parameters
    ----------
    itp_path : str
        Path to input ITP file
    resp_mol2_path : str
        Path to RESP MOL2 file with calculated charges
    output_path : str, optional
        Path for output file. If None, overwrites input file.
    backup : bool
        Whether to create backup of original file (default: True)
    verbose : bool
        Whether to print progress information

    Returns
    -------
    str
        Path to output file

    Examples
    --------
    >>> from prism.gaussian import replace_itp_charges
    >>> replace_itp_charges("LIG.itp", "ligand_resp.mol2")
    """
    replacer = RESPChargeReplacer(resp_mol2_path, verbose=verbose)
    return replacer.replace_itp_charges(itp_path, output_path, backup)
