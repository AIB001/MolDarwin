"""Solvent identifiers and geometry shared by GROMACS preparation and hybrid legs."""

from __future__ import annotations

import math
import re
from pathlib import Path


def coordinates(path: Path):
    """Parse a single standard-width GRO snapshot without dropping unreadable atoms."""
    lines = path.read_text().splitlines()
    if len(lines) < 4 or int(lines[1]) != len(lines) - 3:
        raise ValueError(f"Invalid GRO atom count in {path}")
    result = []
    for index, row in enumerate(lines[2:-1], 1):
        if len(row) < 44:
            raise ValueError(f"Incomplete GRO atom {index} in {path}")
        x, y, z = (float(row[start:start + 8]) for start in (20, 28, 36))
        if not all(map(math.isfinite, (x, y, z))):
            raise ValueError(f"Invalid GRO position {index} in {path}")
        result.append(dict(line=row, resnr=int(row[:5]), resname=row[5:10].strip(),
                           atomname=row[10:15].strip(), atomnr=int(row[15:20]), x=x, y=y, z=z))
    return lines[0], result, lines[-1]


def molecule_rows(top: Path, name: str):
    """Find each molecule count in file order, retaining adjacent blocks separately."""
    active = False
    rows = []
    for offset, line in enumerate(top.read_text().splitlines()):
        s = line.partition(";")[0].strip()
        if s.startswith("["):
            active = s.strip("[] ").strip().lower() == "molecules"
        elif active and s and not s.startswith("#"):
            fields = s.split()
            if fields[0] == name:
                if len(fields) != 2 or int(fields[1]) < 0:
                    raise ValueError(f"Invalid {name} molecule count in {top}")
                rows.append((offset, int(fields[1])))
    return rows


def waters(atoms, *, include_crystal_names: bool = False):
    """Return whole three-, four- or five-site waters in coordinate order."""
    names = {"SOL", "HOH", "WAT"} if include_crystal_names else {"SOL"}
    runs: list[list[int]] = []
    previous = None
    for i, atom in enumerate(atoms):
        if atom["resname"] not in names:
            previous = None
            continue
        label = atom["resname"], atom["resnr"]
        element = atom["atomname"].lstrip("0123456789").upper()[:1]
        if label != previous or element == "O":
            runs.append([])
        runs[-1].append(i)
        previous = label
    for run in runs:
        sites = [atoms[i]["atomname"].lstrip("0123456789").upper()[:1] for i in run]
        if not (3 <= len(run) <= 5 and sites[0] == "O" and sites.count("O") == 1 and sites.count("H") == 2):
            raise ValueError(f"Invalid solvent molecule at atom {run[0] + 1}")
    return runs


def water_blocks(atoms, top: Path, *, include_crystal_names: bool = False):
    """Map each water to its declared block even when GRO residue numbers wrap."""
    molecules = waters(atoms, include_crystal_names=include_crystal_names)
    blocks = molecule_rows(top, "SOL")
    if sum(n for _, n in blocks) != len(molecules):
        raise ValueError(f"Solvent count mismatch between coordinates and {top}")
    result = []
    offset = 0
    for block, (_, size) in enumerate(blocks):
        section = molecules[offset:offset + size]
        if section and section[-1][-1] - section[0][0] + 1 != sum(map(len, section)):
            raise ValueError(f"Non-contiguous SOL block in {top}")
        result.extend((block, ids) for ids in section)
        offset += size
    return result


def update_counts(top: Path, name: str, losses: dict[int, int], total: int) -> None:
    """Apply verified per-block changes without moving a loss to an unrelated block."""
    if total == 0:
        return
    entries = molecule_rows(top, name)
    if not losses and len(entries) == 1:
        losses = {0: total}
    if total < 0 or sum(losses.values()) != total or any(b < 0 or b >= len(entries) for b in losses):
        raise ValueError(f"Unresolved {name} removal in {top}")
    lines = top.read_text().splitlines()
    for b in sorted(losses, reverse=True):
        index, n = entries[b]
        remaining = n - losses[b]
        if remaining < 0 or remaining > n:
            raise ValueError(f"Invalid {name} decrement for block {b} in {top}")
        if remaining:
            lines[index] = re.sub(r"^(\s*" + re.escape(name) + r"\s+)\d+", rf"\g<1>{remaining}", lines[index])
        else:
            del lines[index]
    top.write_text("\n".join(lines) + "\n")


def oxygen_clashes(water, heavy, box: str, cutoff_nm: float):
    """Use the oxygen site, with periodic images in a reduced triclinic cell."""
    cell = list(map(float, box.split()))
    if len(cell) not in (3, 9) or not all(map(math.isfinite, cell)):
        raise ValueError("Invalid GROMACS solvent box")
    ax, by, cz = cell[:3]
    if not 0 < cutoff_nm < 0.5 * min(ax, by, cz):
        raise ValueError("Invalid solvent clash cutoff or unit cell")
    if len(cell) == 9 and (cell[3] or cell[4] or cell[6]):
        raise ValueError("Unsupported GROMACS box orientation")
    bx, cx, cy = (cell[5], cell[7], cell[8]) if len(cell) == 9 else (0., 0., 0.)
    # For a cutoff below half every diagonal, at most one c, b and a
    # translation in that order can bring a point within the cutoff.
    for atom in heavy:
        dz = water["z"] - atom["z"]
        k = round(dz / cz)
        dz -= k * cz
        if abs(dz) >= cutoff_nm:
            continue
        dy = water["y"] - atom["y"] - k * cy
        j = round(dy / by)
        dy -= j * by
        if abs(dy) >= cutoff_nm:
            continue
        dx = water["x"] - atom["x"] - k * cx - j * bx
        dx -= round(dx / ax) * ax
        if dx * dx + dy * dy + dz * dz < cutoff_nm * cutoff_nm:
            return True
    return False


def bulk_ion_inputs(gro: Path, top: Path, index: Path, *, seed=None, protected=0):
    """Write a genion group containing bulk waters only, using GRO positions as indices."""
    import hashlib

    _, atoms, box = coordinates(gro)
    groups = water_blocks(atoms, top, include_crystal_names=True)
    if not groups:
        raise ValueError("Cannot place ions without bulk water")
    # The solvation operation appends the solvent. Some installations
    # combine adjacent SOL entries, others retain separate ones.
    offset = next(i for i, (block, _) in enumerate(groups) if block == groups[-1][0])
    protected = max(protected, offset)
    selected = [j + 1 for _, ids in groups[protected:] for j in ids]
    if not selected or selected[-1] - selected[0] + 1 != len(selected):
        raise ValueError("A contiguous bulk water group is required for ion placement")
    if seed is None:
        h = hashlib.sha256(box.encode())
        for atom in atoms:
            h.update(atom["line"][:44].encode())
        seed = 1 + int.from_bytes(h.digest()[:4], "big") % 2147483646
    if type(seed) is not int or not 1 <= seed <= 2147483647:
        raise ValueError("ions.seed must be a positive 32-bit integer")
    with index.open("w") as stream:
        # genion -p matches the group name to the solvent molecule type.
        stream.write("[ SOL ]\n")
        for i in range(0, len(selected), 15):
            stream.write(" ".join(map(str, selected[i:i + 15])) + "\n")
    return seed, [tuple(atoms[ids[0]][k] for k in "xyz") for _, ids in groups[:protected]]


def check_ion_output(gro: Path, top: Path, protected, names):
    """Check molecule counts and retained crystal waters against genion coordinates."""
    _, atoms, _ = coordinates(gro)
    groups = water_blocks(atoms, top, include_crystal_names=True)
    if len(groups) < len(protected):
        raise ValueError("Ion placement lost a retained water")
    for (_, ids), original in zip(groups, protected):
        if math.dist(tuple(atoms[ids[0]][k] for k in "xyz"), original) > .001:
            raise ValueError("Ion placement moved or replaced a retained water")
    for name in names:
        expected = sum(n for _, n in molecule_rows(top, name))
        observed = sum(a["resname"] == name for a in atoms)
        if observed != expected:
            raise ValueError(f"Topology and coordinates disagree for {name}: {expected} vs {observed}")
