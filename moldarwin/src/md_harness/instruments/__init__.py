"""Stateless atomic scientific instruments for the MolDarwin thin harness.

All 3D geometry, pocket cavity analysis, interaction fingerprinting, Kabsch
alignment, Boltz-2 spec serialization, scorecard math, and isolated classifier
validation run in pure Python 3.10+ stdlib. Optional RDKit-backed subcommands
load RDKit lazily and emit structured ``MISSING_DEPENDENCY`` JSON when absent.
"""

from __future__ import annotations

__all__ = [
    "chem",
    "complex",
    "fragment",
    "pocket",
    "sar",
]
