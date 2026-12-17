"""Read and compare the flat GROMACS topology fragments written by PRISM."""

from __future__ import annotations

from pathlib import Path


def records(path: Path):
    """Yield source offsets, section names and fields, without expanding directives."""
    section = ""
    for i, line in enumerate(path.read_text().splitlines()):
        row = line.partition(";")[0].strip()
        if row.startswith("["):
            section = row.strip("[] ").strip().lower()
        elif row and not row.startswith("#"):
            yield i, section, row.split()


def ordered_interactions(text: str) -> str:
    """Stabilize independent OpenFF pair and torsion rows across hash seeds.

    Keep the exact order of atoms within each interaction and preserve every
    Fourier term, including duplicates. Never reorder across directives,
    comments, blank lines or section boundaries.
    """
    ending = "" if text.endswith(("\n", "\r")) else "\n"
    result, batch = [], []
    section = ""
    for row in (text + ending).splitlines(keepends=True):
        raw = row.strip()
        if raw.startswith("["):
            section = raw.partition(";")[0].strip("[] ").strip().lower()
        if section in {"pairs", "dihedrals"} and raw and raw[0].isdigit() and ";" not in raw:
            batch.append(row)
            continue
        result.extend(sorted(batch))
        batch.clear()
        result.append(row)
    result.extend(sorted(batch))
    return "".join(result).removesuffix(ending)
