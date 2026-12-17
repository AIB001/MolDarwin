#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
GROMACS XVG File Parser

Parses dhdl.xvg files output by GROMACS FEP calculations.
"""

from typing import Dict, List, Tuple, Union, Any
from pathlib import Path
import logging
import re
import numpy as np
import pandas as pd

from prism.energy_units import xvg_unit


def find_xvg_file(window_dir: Path) -> Path:
    """Find the XVG file for a lambda window."""
    from prism.physics_readout import _find_window_xvg

    path = _find_window_xvg(window_dir)
    if path is None:
        raise FileNotFoundError(f"No dhdl.xvg/prod.xvg file found in {window_dir}")
    return path


def leg_xvg_files(leg_dir: Path, temperature: float) -> List[Path]:
    """Require all declared windows. Both native parsers assume raw kJ/mol input."""
    from prism.physics_readout import _fep_windows, validate_work_series

    windows, planned = _fep_windows(leg_dir)
    if len(planned) < 2 or planned != set(range(len(planned))) or set(windows) != planned:
        raise FileNotFoundError(f"Incomplete or inconsistent lambda window set in {leg_dir}")
    files = [find_xvg_file(windows[index]) for index in sorted(planned)]
    for path in files:
        if xvg_unit(path, temperature).lower() != "kj/mol":
            raise ValueError(f"{path}: native GROMACS extraction requires kJ/mol")
    validate_work_series(files, temperature)
    return files


def validate_repeat_series(bound: List[Path], unbound: List[Path], temperature: float) -> None:
    """Check ordered repeat identities and unique measurements before caching or fitting."""
    from prism.fep_repeats import validate_pairs, verify_series

    validate_pairs(bound, unbound)
    if len(bound) > 1:
        verify_series([leg_xvg_files(directory, temperature) for side in (bound, unbound) for directory in side])


def parse_leg_data(
    leg_dir: Path,
    leg_name: str,
    estimator_name: str,
    temperature: float,
    gmx_module: Any,
    logger: logging.Logger,
) -> List[pd.DataFrame]:
    """Parse all lambda-window XVG files for one leg."""
    files = leg_xvg_files(leg_dir, temperature)
    logger.info(f"Found {len(files)} lambda windows in {leg_name} leg")
    datasets: List[pd.DataFrame] = []
    for xvg_file in files:
        try:
            if estimator_name == "TI":
                df = gmx_module.extract_dHdl(str(xvg_file), T=temperature)
            else:
                df = gmx_module.extract_u_nk(str(xvg_file), T=temperature)
            datasets.append(df)
            logger.debug(f"Parsed {xvg_file}: {len(df)} frames")
        except Exception as exc:
            logger.error(f"Error parsing {xvg_file}: {exc}")
            raise

    if not datasets:
        raise FileNotFoundError(f"No valid dhdl.xvg files found in {leg_dir}")

    return datasets


class XVGParser:
    """
    GROMACS XVG file parser

    Parses dhdl.xvg files containing dH/dλ values from FEP simulations.

    Notes
    -----
    XVG file format:
    - Comment lines start with @, #, or ;
    - Data columns separated by whitespace
    - First column is usually time (ps), subsequent columns are dH/dλ for different λ windows
    - Legend information in @ s{} legend comments
    """

    def __init__(self):
        self.data = None
        self.metadata = {}
        self._raw_data = None
        self._source = None

    def parse(self, xvg_file: Union[str, Path]) -> Dict:
        """
        Parse GROMACS XVG file

        Parameters
        ----------
        xvg_file : Union[str, Path]
            Path to dhdl.xvg file

        Returns
        -------
        Dict
            Parsed data containing:
            - 'time': Time values (ps)
            - 'dhdl': Dictionary of dH/dλ values for each λ
            - 'lambdas': List of λ values
            - 'metadata': File metadata (title, legend, etc.)

        Raises
        ------
        FileNotFoundError
            If xvg_file doesn't exist
        ValueError
            If file format is invalid
        """
        self._source = None
        self.data = None
        xvg_file = Path(xvg_file)
        if not xvg_file.exists():
            raise FileNotFoundError(f"XVG file not found: {xvg_file}")

        with open(xvg_file, "r") as f:
            lines = f.readlines()

        # Extract metadata and data
        metadata_lines, data_lines = self._split_metadata_data(lines)
        self.metadata = self._extract_metadata(metadata_lines)

        # Parse data section
        self._raw_data = self._parse_data_section(data_lines)

        # Organize by lambda
        self.data = self._organize_by_lambda(self._raw_data)
        self._source = xvg_file.resolve()

        return self.data

    def _split_metadata_data(self, lines: List[str]) -> Tuple[List[str], List[str]]:
        """
        Split file into metadata and data sections

        Parameters
        ----------
        lines : List[str]
            All file lines

        Returns
        -------
        Tuple[List[str], List[str]]
            (metadata_lines, data_lines)
        """
        metadata_lines = []
        data_lines = []

        in_data = False
        for line in lines:
            stripped = line.strip()
            # Skip empty lines
            if not stripped:
                continue

            # Check if we're in data section
            # Data lines start with a number (possibly negative)
            if stripped[0].isdigit() or stripped[0] == "-":
                in_data = True

            if in_data:
                data_lines.append(line)
            else:
                metadata_lines.append(line)

        return metadata_lines, data_lines

    def _extract_metadata(self, lines: List[str]) -> Dict:
        """
        Extract metadata from XVG file header

        Parameters
        ----------
        lines : List[str]
            File lines (excluding data section)

        Returns
        -------
        Dict
            Metadata dictionary with keys like 'title', 'xaxis', 'yaxis', 'legend'
        """
        metadata = {"title": "", "xaxis": "", "yaxis": "", "legend": []}

        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith(";"):
                continue

            if stripped.startswith("@"):
                parts = stripped[1:].strip().split(maxsplit=1)
                if len(parts) < 2:
                    continue

                key, value = parts
                key = key.strip().lower()

                if key == "title":
                    metadata["title"] = value
                elif key == "xaxis":
                    metadata["xaxis"] = value
                elif key == "yaxis":
                    metadata["yaxis"] = value
                elif key == "subtitle":
                    metadata["subtitle"] = value
                elif key.startswith("s") and key[1:].isdigit():
                    index = int(key[1:])
                    while len(metadata["legend"]) <= index:
                        metadata["legend"].append("")
                    metadata["legend"][index] = value

        return metadata

    def _parse_data_section(self, lines: List[str]) -> np.ndarray:
        """
        Parse numerical data section

        Parameters
        ----------
        lines : List[str]
            Data lines (numerical values only)

        Returns
        -------
        np.ndarray
            2D array of shape (n_timesteps, n_observables)

        Raises
        ------
        ValueError
            If data format is invalid
        """
        if not lines:
            raise ValueError("No data lines found in XVG file")

        data = []
        for line in lines:
            # Split by whitespace and convert to float
            try:
                values = [float(x) for x in line.strip().split()]
                if values:  # Skip empty lines
                    data.append(values)
            except ValueError as e:
                raise ValueError(f"Invalid data line: {line}") from e

        if not data:
            raise ValueError("No valid data found in XVG file")

        # Ensure all rows have same number of columns
        n_cols = len(data[0])
        for i, row in enumerate(data):
            if len(row) != n_cols:
                raise ValueError(f"Inconsistent column count at line {i}: {len(row)} vs {n_cols}")

        return np.array(data)

    def _organize_by_lambda(self, data: np.ndarray) -> Dict:
        """
        Organize parsed data by lambda values

        Parameters
        ----------
        data : np.ndarray
            Raw data array [time, col1, col2, ...]

        Returns
        -------
        Dict
            Organized data with time, dhdl by lambda, lambdas, metadata
        """
        if data.shape[1] < 2:
            raise ValueError("XVG needs a time column and a derivative column")
        # Preserve every derivative component of a multidimensional GROMACS state.
        indices, lambdas = [], []
        for i, label in enumerate(self.metadata["legend"], 1):
            if "dh/d" not in label.lower():
                continue
            if i >= data.shape[1]:
                raise ValueError("XVG derivative legend has no corresponding data column")
            match = re.search(r"=\s*([+\-.\deE]+)", label)
            indices.append(i)
            lambdas.append(float(match[1]) if match else 0.0)
        if not indices:
            if self.metadata["legend"]:
                raise ValueError("No dH/dlambda column found in XVG legend")
            indices, lambdas = [1], [0.0]
        key = lambdas[0] if len(indices) == 1 else tuple(lambdas)
        gradients = data[:, indices[0]] if len(indices) == 1 else data[:, indices]
        return {
            "time": data[:, 0],
            "dhdl": {key: gradients},
            "lambdas": lambdas,
            "metadata": self.metadata,
        }

    def to_alchemlyb_dataframe(self, temperature: float = 310.0, *, _temperature: float | None = None) -> pd.DataFrame:
        """Reparse the source as reduced dH/dλ with its complete lambda-state index."""
        if self._source is None:
            raise ValueError("No data loaded. Call parse() first.")
        from alchemlyb.parsing.gmx import extract_dHdl

        if _temperature is not None:
            temperature = _temperature
        if xvg_unit(self._source, temperature).lower() != "kj/mol":
            raise ValueError("GROMACS extraction requires kJ/mol")
        return extract_dHdl(str(self._source), T=temperature)
