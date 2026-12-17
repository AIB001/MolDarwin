"""Shared pure-Python 3D structure parsers, vector math, Kabsch RMSD, and JSON helpers."""

from __future__ import annotations

import importlib
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

Vec3 = tuple[float, float, float]

SOLVENT_RESNAMES: frozenset[str] = frozenset(
    {
        "HOH",
        "WAT",
        "DOD",
        "TIP",
        "TP3",
        "SOL",
        "DMS",
        "DMSO",
        "EDO",
        "GOL",
        "PEG",
        "SO4",
        "PO4",
        "ACT",
        "FMT",
        "CL",
        "NA",
        "K",
        "BR",
        "IOD",
    }
)

METAL_ELEMENTS: frozenset[str] = frozenset(
    {"ZN", "MG", "FE", "MN", "CA", "CU", "CO", "NI", "MO", "V", "CD", "HG", "PT", "RU", "SR", "BA"}
)

COFACTOR_RESNAMES: frozenset[str] = frozenset(
    {
        "HEM",
        "HEC",
        "NAD",
        "NAP",
        "NDP",
        "NAI",
        "FAD",
        "FMN",
        "PLP",
        "SAM",
        "SAH",
        "ATP",
        "ADP",
        "AMP",
        "GTP",
        "GDP",
        "COA",
        "THP",
        "B12",
    }
)

TWO_LETTER_ELEMENTS: frozenset[str] = frozenset(
    {
        "CL",
        "BR",
        "ZN",
        "MG",
        "FE",
        "MN",
        "CA",
        "CU",
        "CO",
        "NI",
        "NA",
        "SE",
        "SI",
        "AL",
        "AS",
        "MO",
        "CD",
        "HG",
        "PT",
        "RU",
        "SR",
        "BA",
        "LI",
        "BE",
        "TI",
        "CR",
        "GA",
        "GE",
        "PD",
        "AG",
        "SN",
        "SB",
        "TE",
        "AU",
        "PB",
    }
)

AA3_TO_1: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "ASH": "D",
    "CYS": "C",
    "CYX": "C",
    "CYM": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLH": "E",
    "GLY": "G",
    "HIS": "H",
    "HID": "H",
    "HIE": "H",
    "HIP": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "LYN": "K",
    "MET": "M",
    "MSE": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "SEC": "U",
    "PYL": "O",
}

COVALENT_RADII: dict[str, float] = {
    "H": 0.31,
    "B": 0.84,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "P": 1.07,
    "S": 1.05,
    "CL": 1.02,
    "BR": 1.20,
    "I": 1.39,
    "SI": 1.11,
    "SE": 1.20,
}

# Standard protein aromatic ring atom sets (split TRP into 5- and 6-membered rings for exact stacking)
PROTEIN_AROMATIC_RINGS: dict[str, tuple[tuple[str, ...], ...]] = {
    "PHE": (("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),),
    "TYR": (("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),),
    "TRP": (
        ("CG", "CD1", "NE1", "CE2", "CD2"),
        ("CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3"),
    ),
    "HIS": (("CG", "ND1", "CE1", "NE2", "CD2"),),
    "HID": (("CG", "ND1", "CE1", "NE2", "CD2"),),
    "HIE": (("CG", "ND1", "CE1", "NE2", "CD2"),),
    "HIP": (("CG", "ND1", "CE1", "NE2", "CD2"),),
}

STANDARD_VALENCE: dict[str, int] = {
    "C": 4,
    "N": 3,
    "O": 2,
    "S": 2,
    "P": 3,
    "F": 1,
    "CL": 1,
    "BR": 1,
    "I": 1,
    "B": 3,
    "SI": 4,
}


@dataclass(slots=True)
class AtomRecord:
    """Single 3D atom parsed from PDB, mmCIF, or SDF."""

    serial: int
    name: str
    resname: str
    chain: str
    resseq: int
    element: str
    xyz: Vec3
    is_hetatm: bool = False
    formal_charge: int = 0
    occupancy: float = 1.0
    bfactor: float = 0.0
    altloc: str = ""

    @property
    def res_id(self) -> str:
        return f"{self.chain}:{self.resname}{self.resseq}"

    @property
    def is_hydrogen(self) -> bool:
        return self.element in ("H", "D")


@dataclass(slots=True)
class BondRecord:
    """Covalent bond between 0-based atom indices."""

    a1: int
    a2: int
    order: int = 1


@dataclass(slots=True)
class MolRecord:
    """Molecule container parsed from SDF/MOL or extracted from PDB/mmCIF."""

    name: str
    atoms: list[AtomRecord] = field(default_factory=list)
    bonds: list[BondRecord] = field(default_factory=list)
    properties: dict[str, str] = field(default_factory=dict)

    def heavy_indices(self) -> list[int]:
        return [i for i, a in enumerate(self.atoms) if not a.is_hydrogen]

    def heavy_atoms(self) -> list[AtomRecord]:
        return [a for a in self.atoms if not a.is_hydrogen]


# ---------------------------------------------------------------------------
# Pure-Python 3D vector & linear algebra
# ---------------------------------------------------------------------------


def v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_norm_sq(a: Vec3) -> float:
    return a[0] * a[0] + a[1] * a[1] + a[2] * a[2]


def v_norm(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_dist_sq(a: Vec3, b: Vec3) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return dx * dx + dy * dy + dz * dz


def v_dist(a: Vec3, b: Vec3) -> float:
    return math.sqrt(v_dist_sq(a, b))


def v_unit(a: Vec3, eps: float = 1e-12) -> Vec3 | None:
    n = v_norm(a)
    if n <= eps:
        return None
    inv = 1.0 / n
    return (a[0] * inv, a[1] * inv, a[2] * inv)


def v_angle_deg(a: Vec3, b: Vec3) -> float:
    na = v_norm(a)
    nb = v_norm(b)
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    cos_t = max(-1.0, min(1.0, v_dot(a, b) / (na * nb)))
    return math.degrees(math.acos(cos_t))


def v_centroid(points: Sequence[Vec3]) -> Vec3:
    if not points:
        raise ValueError("Cannot compute centroid of empty point set")
    n = float(len(points))
    sx = sum(p[0] for p in points)
    sy = sum(p[1] for p in points)
    sz = sum(p[2] for p in points)
    return (sx / n, sy / n, sz / n)


def mat3_vec(m: Sequence[Sequence[float]], v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def mat3_det(m: Sequence[Sequence[float]]) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def jacobi_symmetric_eigen(
    matrix: Sequence[Sequence[float]],
    *,
    max_iter: int = 100,
    tol: float = 1e-14,
) -> tuple[list[float], list[list[float]]]:
    """Exact pure-Python Jacobi eigensolver for small real symmetric matrices.

    Returns ``(eigenvalues, eigenvectors)`` sorted descending by eigenvalue,
    where ``eigenvectors[i]`` is the unit eigenvector corresponding to
    ``eigenvalues[i]``.
    """
    n = len(matrix)
    if n == 0:
        return [], []
    a = [[float(matrix[i][j]) for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_iter * n * n):
        # Find largest off-diagonal entry
        p = 0
        q = 1 if n > 1 else 0
        max_val = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                val = abs(a[i][j])
                if val > max_val:
                    max_val = val
                    p, q = i, j
        if max_val <= tol:
            break

        apq = a[p][q]
        tau = (a[q][q] - a[p][p]) / (2.0 * apq)
        if tau >= 0.0:
            t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
        else:
            t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c

        a[p][p] -= t * apq
        a[q][q] += t * apq
        a[p][q] = 0.0
        a[q][p] = 0.0

        for k in range(n):
            if k != p and k != q:
                akp = a[k][p]
                akq = a[k][q]
                a[k][p] = a[p][k] = c * akp - s * akq
                a[k][q] = a[q][k] = s * akp + c * akq

        for k in range(n):
            vkp = v[k][p]
            vkq = v[k][q]
            v[k][p] = c * vkp - s * vkq
            v[k][q] = s * vkp + c * vkq

    pairs = []
    for col in range(n):
        vec = [v[row][col] for row in range(n)]
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0.0:
            vec = [x / norm for x in vec]
        pairs.append((a[col][col], vec))
    pairs.sort(key=lambda item: item[0], reverse=True)
    return [p[0] for p in pairs], [p[1] for p in pairs]


def fit_plane(points: Sequence[Vec3]) -> tuple[Vec3, Vec3, float]:
    """Fit best-fit plane to 3D points via 3x3 covariance Jacobi eigen-decomposition.

    Returns ``(centroid, unit_normal, rms_out_of_plane_A)``.
    """
    if len(points) < 3:
        raise ValueError("Need at least 3 points to fit a plane")
    ctr = v_centroid(points)
    cov = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for p in points:
        dx = p[0] - ctr[0]
        dy = p[1] - ctr[1]
        dz = p[2] - ctr[2]
        cov[0][0] += dx * dx
        cov[0][1] += dx * dy
        cov[0][2] += dx * dz
        cov[1][1] += dy * dy
        cov[1][2] += dy * dz
        cov[2][2] += dz * dz
    cov[1][0] = cov[0][1]
    cov[2][0] = cov[0][2]
    cov[2][1] = cov[1][2]

    evals, evecs = jacobi_symmetric_eigen(cov)
    normal_vec = evecs[-1]
    normal: Vec3 = (normal_vec[0], normal_vec[1], normal_vec[2])
    min_eval = max(0.0, evals[-1])
    rms = math.sqrt(min_eval / len(points))
    return ctr, normal, rms


def kabsch_align(mobile: Sequence[Vec3], target: Sequence[Vec3]) -> dict[str, Any]:
    """Exact pure-Python 3D Kabsch rigid superposition using Horn's 4x4 quaternion method.

    Finds the proper rotation ``R`` (``det(R) = +1``) and translation ``t`` minimizing
    ``sum_i || R * mobile[i] + t - target[i] ||^2`` without requiring numpy or scipy.
    """
    n = len(mobile)
    if n == 0 or n != len(target):
        raise ValueError(f"Point lists must be non-empty and equal length (got {n} vs {len(target)})")

    inplace_rmsd = math.sqrt(sum(v_dist_sq(p, q) for p, q in zip(mobile, target, strict=True)) / n)
    c_mob = v_centroid(mobile)
    c_tgt = v_centroid(target)
    centroid_dist = v_dist(c_mob, c_tgt)

    if n == 1:
        r_mat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        t_vec = v_sub(c_tgt, c_mob)
        return {
            "n_atoms": 1,
            "inplace_rmsd_A": round(inplace_rmsd, 6),
            "kabsch_rmsd_A": 0.0,
            "centroid_distance_A": round(centroid_dist, 6),
            "rotation": r_mat,
            "translation": [round(t_vec[0], 6), round(t_vec[1], 6), round(t_vec[2], 6)],
            "aligned": [c_tgt],
        }

    # Cross-covariance S[a][b] = sum_i p_centered[i][a] * q_centered[i][b]
    sxx = sxy = sxz = 0.0
    syx = syy = syz = 0.0
    szx = szy = szz = 0.0
    for p, q in zip(mobile, target, strict=True):
        px, py, pz = p[0] - c_mob[0], p[1] - c_mob[1], p[2] - c_mob[2]
        qx, qy, qz = q[0] - c_tgt[0], q[1] - c_tgt[1], q[2] - c_tgt[2]
        sxx += px * qx
        sxy += px * qy
        sxz += px * qz
        syx += py * qx
        syy += py * qy
        syz += py * qz
        szx += pz * qx
        szy += pz * qy
        szz += pz * qz

    # Horn's 4x4 symmetric Davenport matrix N whose largest eigenvector is optimal unit quaternion
    n_mat = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, sxz + szx],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, sxz + szx, syz + szy, -sxx - syy + szz],
    ]
    _, evecs = jacobi_symmetric_eigen(n_mat)
    w, x, y, z = evecs[0]

    r_mat = [
        [
            w * w + x * x - y * y - z * z,
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            w * w - x * x + y * y - z * z,
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            w * w - x * x - y * y + z * z,
        ],
    ]
    t_vec = v_sub(c_tgt, mat3_vec(r_mat, c_mob))
    aligned = [v_add(mat3_vec(r_mat, p), t_vec) for p in mobile]
    kabsch_rmsd = math.sqrt(sum(v_dist_sq(a, q) for a, q in zip(aligned, target, strict=True)) / n)
    if kabsch_rmsd < 1e-12:
        kabsch_rmsd = 0.0

    return {
        "n_atoms": n,
        "inplace_rmsd_A": round(inplace_rmsd, 6),
        "kabsch_rmsd_A": round(kabsch_rmsd, 6),
        "centroid_distance_A": round(centroid_dist, 6),
        "rotation": [[round(val, 8) for val in row] for row in r_mat],
        "translation": [round(t_vec[0], 6), round(t_vec[1], 6), round(t_vec[2], 6)],
        "aligned": aligned,
    }


# ---------------------------------------------------------------------------
# Fast 3D spatial hashing grid (pure Python)
# ---------------------------------------------------------------------------


class SpatialGrid:
    """Uniform 3D voxel hash grid for sub-second radius queries in pure Python."""

    def __init__(self, coords: Sequence[Vec3], cell_size: float = 4.5) -> None:
        self.cell_size = max(float(cell_size), 0.5)
        self._inv = 1.0 / self.cell_size
        self.coords = list(coords)
        cells: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        inv = self._inv
        for idx, (x, y, z) in enumerate(self.coords):
            cells[(math.floor(x * inv), math.floor(y * inv), math.floor(z * inv))].append(idx)
        self._cells = dict(cells)

    def _cell_range(self, point: Vec3, radius: float) -> tuple[range, range, range]:
        inv = self._inv
        x, y, z = point
        rx0 = math.floor((x - radius) * inv)
        rx1 = math.floor((x + radius) * inv)
        ry0 = math.floor((y - radius) * inv)
        ry1 = math.floor((y + radius) * inv)
        rz0 = math.floor((z - radius) * inv)
        rz1 = math.floor((z + radius) * inv)
        return range(rx0, rx1 + 1), range(ry0, ry1 + 1), range(rz0, rz1 + 1)

    def query_radius(self, point: Vec3, radius: float) -> list[tuple[int, float]]:
        """Return ``[(index, distance_A), ...]`` for all points within ``radius``."""
        r2 = radius * radius
        px, py, pz = point
        xr, yr, zr = self._cell_range(point, radius)
        cells = self._cells
        coords = self.coords
        hits: list[tuple[int, float]] = []
        for cx in xr:
            for cy in yr:
                for cz in zr:
                    bucket = cells.get((cx, cy, cz))
                    if not bucket:
                        continue
                    for idx in bucket:
                        qx, qy, qz = coords[idx]
                        dx = px - qx
                        dy = py - qy
                        dz = pz - qz
                        d2 = dx * dx + dy * dy + dz * dz
                        if d2 <= r2:
                            hits.append((idx, math.sqrt(d2)))
        return hits

    def count_within(self, point: Vec3, radius: float) -> int:
        r2 = radius * radius
        px, py, pz = point
        xr, yr, zr = self._cell_range(point, radius)
        cells = self._cells
        coords = self.coords
        cnt = 0
        for cx in xr:
            for cy in yr:
                for cz in zr:
                    bucket = cells.get((cx, cy, cz))
                    if not bucket:
                        continue
                    for idx in bucket:
                        qx, qy, qz = coords[idx]
                        dx = px - qx
                        dy = py - qy
                        dz = pz - qz
                        if dx * dx + dy * dy + dz * dz <= r2:
                            cnt += 1
        return cnt

    def min_distance(self, point: Vec3, max_radius: float) -> tuple[float, int | None]:
        """Return ``(min_dist, nearest_idx)`` within ``max_radius`` (or ``(inf, None)``)."""
        best_d2 = max_radius * max_radius
        best_idx: int | None = None
        px, py, pz = point
        xr, yr, zr = self._cell_range(point, max_radius)
        cells = self._cells
        coords = self.coords
        for cx in xr:
            for cy in yr:
                for cz in zr:
                    bucket = cells.get((cx, cy, cz))
                    if not bucket:
                        continue
                    for idx in bucket:
                        qx, qy, qz = coords[idx]
                        dx = px - qx
                        dy = py - qy
                        dz = pz - qz
                        d2 = dx * dx + dy * dy + dz * dz
                        if d2 <= best_d2:
                            best_d2 = d2
                            best_idx = idx
        if best_idx is None:
            return float("inf"), None
        return math.sqrt(best_d2), best_idx


# ---------------------------------------------------------------------------
# Pure-Python PDB, mmCIF, and SDF/MOL parsers
# ---------------------------------------------------------------------------


def _infer_element(raw_elem: str, atom_name: str, is_hetatm: bool, resname: str) -> str:
    elem = re.sub(r"[^A-Za-z]", "", raw_elem).upper()
    if elem:
        if len(elem) >= 2 and elem[:2] in TWO_LETTER_ELEMENTS:
            return elem[:2]
        return elem[0]

    cleaned = re.sub(r"[^A-Za-z]", "", atom_name).upper()
    if not cleaned:
        return "C"
    # In ATOM records, CA/CD/CE/CG/CB/CZ/ND/NE/NZ/OD/OE/OG/SG/SD start with C/N/O/S
    if not is_hetatm:
        if cleaned.startswith("H"):
            return "H"
        if cleaned == "SE" and resname == "MSE":
            return "SE"
        return cleaned[0]

    # HETATM records may encode 2-letter metals/halogens in atom name
    if len(cleaned) >= 2 and cleaned[:2] in TWO_LETTER_ELEMENTS:
        return cleaned[:2]
    if resname in METAL_ELEMENTS:
        return resname
    return cleaned[0]


def parse_pdb(path: str | Path, *, first_model_only: bool = True) -> list[AtomRecord]:
    """Parse ATOM and HETATM records from a PDB file in pure Python."""
    p = Path(path)
    atoms: list[AtomRecord] = []
    seen_alt: set[tuple[str, int, str, str, bool]] = set()
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if first_model_only and line.startswith("ENDMDL") and atoms:
            break
        if len(line) < 54:
            continue
        rec = line[:6].strip()
        if rec not in ("ATOM", "HETATM"):
            continue
        is_het = rec == "HETATM"
        altloc = line[16:17].strip()
        atom_name = line[12:16].strip().upper()
        resname = line[17:20].strip().upper()
        chain = line[21:22].strip() or "A"
        try:
            serial = int(line[6:11].strip() or str(len(atoms) + 1))
        except ValueError:
            serial = len(atoms) + 1
        try:
            resseq = int(line[22:26].strip())
        except ValueError:
            resseq = 0
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        occ = 1.0
        bfac = 0.0
        if len(line) >= 60:
            try:
                occ = float(line[54:60].strip() or "1.0")
            except ValueError:
                occ = 1.0
        if len(line) >= 66:
            try:
                bfac = float(line[60:66].strip() or "0.0")
            except ValueError:
                bfac = 0.0
        raw_elem = line[76:78].strip() if len(line) >= 78 else ""
        elem = _infer_element(raw_elem, atom_name, is_het, resname)

        # Deduplicate altlocs (keep blank or first encountered altloc, preferring A)
        key = (chain, resseq, resname, atom_name, is_het)
        if altloc and altloc != "A" and key in seen_alt:
            continue
        if key in seen_alt and altloc:
            continue
        seen_alt.add(key)

        # Optional charge column 79-80 (e.g. "2+", "1-", "+1", "-1")
        charge = 0
        if len(line) >= 80:
            chg_str = line[78:80].strip()
            if chg_str:
                m = re.match(r"^(\d)([+-])$", chg_str)
                if m:
                    charge = int(m.group(1)) * (1 if m.group(2) == "+" else -1)
                else:
                    m2 = re.match(r"^([+-])(\d)$", chg_str)
                    if m2:
                        charge = int(m2.group(2)) * (1 if m2.group(1) == "+" else -1)

        atoms.append(
            AtomRecord(
                serial=serial,
                name=atom_name,
                resname=resname,
                chain=chain,
                resseq=resseq,
                element=elem,
                xyz=(x, y, z),
                is_hetatm=is_het,
                formal_charge=charge,
                occupancy=occ,
                bfactor=bfac,
                altloc=altloc,
            )
        )
    return atoms


def _tokenize_cif_line(line: str) -> list[str]:
    """Tokenize a single mmCIF data row supporting single/double quoted strings."""
    tokens: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n or line[i] == "#":
            break
        if line[i] in ("'", '"'):
            quote = line[i]
            i += 1
            start = i
            while i < n and not (line[i] == quote and (i + 1 == n or line[i + 1].isspace())):
                i += 1
            tokens.append(line[start:i])
            if i < n and line[i] == quote:
                i += 1
        else:
            start = i
            while i < n and not line[i].isspace():
                i += 1
            tokens.append(line[start:i])
    return tokens


def parse_mmcif(path: str | Path, *, first_model_only: bool = True) -> list[AtomRecord]:
    """Parse ``_atom_site`` loop records from an mmCIF file in pure Python."""
    p = Path(path)
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    atoms: list[AtomRecord] = []
    i = 0
    n = len(lines)
    first_model: str | None = None
    seen_alt: set[tuple[str, int, str, str, bool]] = set()

    while i < n:
        stripped = lines[i].strip()
        if stripped != "loop_":
            i += 1
            continue
        i += 1
        cols: list[str] = []
        while i < n and lines[i].strip().startswith("_"):
            cols.append(lines[i].strip().split()[0])
            i += 1
        if not cols or not any(c.startswith("_atom_site.") for c in cols):
            continue

        col_idx = {c: idx for idx, c in enumerate(cols)}
        ncols = len(cols)
        row_tokens: list[str] = []
        while i < n:
            s = lines[i].strip()
            if not s or s.startswith("#"):
                i += 1
                continue
            if s == "loop_" or s.startswith("_") or s.startswith("data_") or s.startswith("save_"):
                break
            row_tokens.extend(_tokenize_cif_line(s))
            i += 1
            while len(row_tokens) >= ncols:
                row = row_tokens[:ncols]
                row_tokens = row_tokens[ncols:]

                def _get(
                    primary: str,
                    fallback: str | None = None,
                    default: str = "",
                    _row: list[str] = row,
                    _cidx: dict[str, int] = col_idx,
                ) -> str:
                    for key in (primary, fallback):
                        if key and key in _cidx:
                            val = _row[_cidx[key]]
                            if val not in (".", "?"):
                                return val
                    return default

                model_num = _get("_atom_site.pdbx_PDB_model_num", default="1")
                if first_model is None:
                    first_model = model_num
                elif first_model_only and model_num != first_model:
                    continue

                rec = _get("_atom_site.group_PDB", default="ATOM").upper()
                if rec not in ("ATOM", "HETATM"):
                    continue
                is_het = rec == "HETATM"
                atom_name = _get("_atom_site.auth_atom_id", "_atom_site.label_atom_id").upper()
                resname = _get("_atom_site.auth_comp_id", "_atom_site.label_comp_id").upper()
                chain = _get("_atom_site.auth_asym_id", "_atom_site.label_asym_id", default="A") or "A"
                altloc = _get("_atom_site.label_alt_id", default="")
                try:
                    serial = int(_get("_atom_site.id", default=str(len(atoms) + 1)))
                except ValueError:
                    serial = len(atoms) + 1
                try:
                    resseq = int(_get("_atom_site.auth_seq_id", "_atom_site.label_seq_id", default="0"))
                except ValueError:
                    resseq = 0
                try:
                    x = float(_get("_atom_site.Cartn_x"))
                    y = float(_get("_atom_site.Cartn_y"))
                    z = float(_get("_atom_site.Cartn_z"))
                except ValueError:
                    continue
                try:
                    occ = float(_get("_atom_site.occupancy", default="1.0"))
                except ValueError:
                    occ = 1.0
                try:
                    bfac = float(_get("_atom_site.B_iso_or_equiv", default="0.0"))
                except ValueError:
                    bfac = 0.0
                raw_elem = _get("_atom_site.type_symbol", default="")
                elem = _infer_element(raw_elem, atom_name, is_het, resname)

                key = (chain, resseq, resname, atom_name, is_het)
                if altloc and altloc != "A" and key in seen_alt:
                    continue
                if key in seen_alt and altloc:
                    continue
                seen_alt.add(key)

                charge = 0
                raw_chg = _get("_atom_site.pdbx_formal_charge", default="")
                if raw_chg:
                    try:
                        charge = int(raw_chg)
                    except ValueError:
                        charge = 0

                atoms.append(
                    AtomRecord(
                        serial=serial,
                        name=atom_name,
                        resname=resname,
                        chain=chain,
                        resseq=resseq,
                        element=elem,
                        xyz=(x, y, z),
                        is_hetatm=is_het,
                        formal_charge=charge,
                        occupancy=occ,
                        bfactor=bfac,
                        altloc=altloc,
                    )
                )
        break
    return atoms


def parse_structure(path: str | Path, *, first_model_only: bool = True) -> list[AtomRecord]:
    """Parse PDB or mmCIF structure file into a unified list of ``AtomRecord``."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".cif", ".mmcif"):
        return parse_mmcif(p, first_model_only=first_model_only)
    return parse_pdb(p, first_model_only=first_model_only)


def _v2000_charge_code(code: int) -> int:
    mapping = {0: 0, 1: 3, 2: 2, 3: 1, 4: 0, 5: -1, 6: -2, 7: -3}
    return mapping.get(code, 0)


def _parse_single_molblock(block: str) -> MolRecord | None:
    lines = block.splitlines()
    if len(lines) < 4:
        return None
    title = lines[0].strip()
    counts_idx = 3
    if "V2000" not in lines[3] and "V3000" not in lines[3]:
        for probe in range(min(6, len(lines))):
            if "V2000" in lines[probe] or "V3000" in lines[probe]:
                counts_idx = probe
                break
    counts_line = lines[counts_idx]
    is_v3000 = "V3000" in counts_line

    atoms: list[AtomRecord] = []
    bonds: list[BondRecord] = []
    props: dict[str, str] = {}

    if is_v3000:
        in_atoms = False
        in_bonds = False
        for ln in lines[counts_idx + 1 :]:
            s = ln.strip()
            if s.startswith("M  V30 BEGIN ATOM"):
                in_atoms = True
                continue
            if s.startswith("M  V30 END ATOM"):
                in_atoms = False
                continue
            if s.startswith("M  V30 BEGIN BOND"):
                in_bonds = True
                continue
            if s.startswith("M  V30 END BOND"):
                in_bonds = False
                continue
            if in_atoms and s.startswith("M  V30 "):
                parts = s[7:].split()
                if len(parts) >= 5:
                    serial = int(parts[0])
                    elem = re.sub(r"[^A-Za-z]", "", parts[1]).upper() or "C"
                    if len(elem) >= 2 and elem[:2] in TWO_LETTER_ELEMENTS:
                        elem = elem[:2]
                    else:
                        elem = elem[0]
                    x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
                    chg = 0
                    for tok in parts[5:]:
                        if tok.startswith("CHG="):
                            try:
                                chg = int(tok.split("=", 1)[1])
                            except ValueError:
                                chg = 0
                    atoms.append(
                        AtomRecord(
                            serial=serial,
                            name=f"{elem}{serial}",
                            resname="LIG",
                            chain="L",
                            resseq=1,
                            element=elem,
                            xyz=(x, y, z),
                            is_hetatm=True,
                            formal_charge=chg,
                        )
                    )
            elif in_bonds and s.startswith("M  V30 "):
                parts = s[7:].split()
                if len(parts) >= 4:
                    order = int(parts[1])
                    a1 = int(parts[2]) - 1
                    a2 = int(parts[3]) - 1
                    bonds.append(BondRecord(a1=a1, a2=a2, order=order))
    else:
        try:
            n_atoms = int(counts_line[0:3].strip())
            n_bonds = int(counts_line[3:6].strip())
        except ValueError:
            parts = counts_line.split()
            if len(parts) < 2:
                return None
            n_atoms = int(parts[0])
            n_bonds = int(parts[1])

        if len(lines) < counts_idx + 1 + n_atoms + n_bonds:
            return None

        for idx in range(n_atoms):
            ln = lines[counts_idx + 1 + idx]
            try:
                x = float(ln[0:10].strip())
                y = float(ln[10:20].strip())
                z = float(ln[20:30].strip())
                raw_elem = ln[31:34].strip()
                chg_code = int(ln[36:39].strip()) if len(ln) >= 39 and ln[36:39].strip() else 0
            except ValueError:
                parts = ln.split()
                if len(parts) < 4:
                    continue
                x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                raw_elem = parts[3]
                chg_code = 0
            elem = re.sub(r"[^A-Za-z]", "", raw_elem).upper() or "C"
            if len(elem) >= 2 and elem[:2] in TWO_LETTER_ELEMENTS:
                elem = elem[:2]
            else:
                elem = elem[0]
            atoms.append(
                AtomRecord(
                    serial=idx + 1,
                    name=f"{elem}{idx + 1}",
                    resname="LIG",
                    chain="L",
                    resseq=1,
                    element=elem,
                    xyz=(x, y, z),
                    is_hetatm=True,
                    formal_charge=_v2000_charge_code(chg_code),
                )
            )

        bond_start = counts_idx + 1 + n_atoms
        for idx in range(n_bonds):
            ln = lines[bond_start + idx]
            try:
                a1 = int(ln[0:3].strip()) - 1
                a2 = int(ln[3:6].strip()) - 1
                order = int(ln[6:9].strip())
            except ValueError:
                parts = ln.split()
                if len(parts) < 3:
                    continue
                a1, a2, order = int(parts[0]) - 1, int(parts[1]) - 1, int(parts[2])
            if 0 <= a1 < len(atoms) and 0 <= a2 < len(atoms):
                bonds.append(BondRecord(a1=a1, a2=a2, order=order))

        # Parse M  CHG lines (override header charge codes per V2000 spec)
        m_chg_seen = False
        for ln in lines[bond_start + n_bonds :]:
            if ln.startswith("M  END"):
                break
            if ln.startswith("M  CHG"):
                if not m_chg_seen:
                    for a in atoms:
                        a.formal_charge = 0
                    m_chg_seen = True
                parts = ln.split()
                try:
                    count = int(parts[2])
                except (IndexError, ValueError):
                    continue
                for k in range(count):
                    try:
                        a_idx = int(parts[3 + 2 * k]) - 1
                        chg = int(parts[4 + 2 * k])
                        if 0 <= a_idx < len(atoms):
                            atoms[a_idx].formal_charge = chg
                    except (IndexError, ValueError):
                        break

    # Parse SD tags (> <NAME>)
    m_end_idx = None
    for idx, ln in enumerate(lines):
        if ln.strip() == "M  END":
            m_end_idx = idx
            break
    if m_end_idx is not None:
        i = m_end_idx + 1
        while i < len(lines):
            ln = lines[i].strip()
            if ln.startswith(">"):
                m = re.search(r"<([^>]+)>", ln)
                if m:
                    key = m.group(1).strip()
                    vals: list[str] = []
                    i += 1
                    while i < len(lines) and lines[i].strip() != "":
                        vals.append(lines[i].strip())
                        i += 1
                    props[key] = "\n".join(vals)
                    continue
            i += 1

    if not atoms:
        return None
    return MolRecord(name=title or "mol", atoms=atoms, bonds=bonds, properties=props)


def parse_sdf(path: str | Path) -> list[MolRecord]:
    """Parse one or more molecules from an SDF or MOL file (V2000 & V3000)."""
    text = Path(path).read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    blocks = text.split("$$$$")
    mols: list[MolRecord] = []
    for idx, block in enumerate(blocks):
        if not block.strip():
            continue
        cleaned = block[1:] if (idx > 0 and block.startswith("\n")) else block
        mol = _parse_single_molblock(cleaned)
        if mol is not None:
            mols.append(mol)
    return mols


def parse_ligand_file(
    path: str | Path,
    *,
    resname: str | None = None,
    chain: str | None = None,
) -> MolRecord:
    """Load a ligand molecule from SDF/MOL, PDB, or mmCIF."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".sdf", ".mol"):
        mols = parse_sdf(p)
        if not mols:
            raise ValueError(f"No valid molecules parsed from {p}")
        return mols[0]

    atoms = parse_structure(p)
    het = [
        a
        for a in atoms
        if a.is_hetatm
        and a.resname not in SOLVENT_RESNAMES
        and a.element not in METAL_ELEMENTS
        and (resname is None or a.resname == resname.upper())
        and (chain is None or a.chain == chain)
    ]
    if not het:
        # Fallback: single-ligand PDBs sometimes use ATOM records
        het = [
            a
            for a in atoms
            if a.resname not in SOLVENT_RESNAMES
            and (resname is None or a.resname == resname.upper())
            and (chain is None or a.chain == chain)
        ]
    if not het:
        raise ValueError(f"No ligand atoms found in {p}")
    bonds = infer_bonds_by_distance(het)
    return MolRecord(name=p.stem, atoms=het, bonds=bonds)


def infer_bonds_by_distance(atoms: Sequence[AtomRecord], *, tolerance: float = 0.45) -> list[BondRecord]:
    """Infer covalent bonds from 3D coordinates using covalent radii."""
    if not atoms:
        return []
    coords = [a.xyz for a in atoms]
    grid = SpatialGrid(coords, cell_size=2.5)
    bonds: list[BondRecord] = []
    seen: set[tuple[int, int]] = set()
    for i, a1 in enumerate(atoms):
        r1 = COVALENT_RADII.get(a1.element, 0.77)
        for j, d in grid.query_radius(a1.xyz, r1 + 1.5 + tolerance):
            if j <= i:
                continue
            r2 = COVALENT_RADII.get(atoms[j].element, 0.77)
            if 0.4 <= d <= (r1 + r2 + tolerance):
                pair = (i, j)
                if pair not in seen:
                    seen.add(pair)
                    bonds.append(BondRecord(a1=i, a2=j, order=1))
    return bonds


def build_adjacency(n_atoms: int, bonds: Sequence[BondRecord]) -> dict[int, list[tuple[int, int]]]:
    """Build adjacency map ``atom_idx -> [(neighbor_idx, bond_order), ...]``."""
    adj: dict[int, list[tuple[int, int]]] = {i: [] for i in range(n_atoms)}
    for b in bonds:
        if 0 <= b.a1 < n_atoms and 0 <= b.a2 < n_atoms:
            adj[b.a1].append((b.a2, b.order))
            adj[b.a2].append((b.a1, b.order))
    return adj


def find_planar_rings(
    atoms: Sequence[AtomRecord],
    bonds: Sequence[BondRecord],
    *,
    max_planarity_rms: float = 0.12,
) -> list[dict[str, Any]]:
    """Detect planar 5- and 6-membered heavy-atom rings in pure Python."""
    heavy_set = {i for i, a in enumerate(atoms) if not a.is_hydrogen}
    adj: dict[int, set[int]] = defaultdict(set)
    bond_orders: dict[tuple[int, int], int] = {}
    for b in bonds:
        if b.a1 in heavy_set and b.a2 in heavy_set:
            adj[b.a1].add(b.a2)
            adj[b.a2].add(b.a1)
            key = (min(b.a1, b.a2), max(b.a1, b.a2))
            bond_orders[key] = b.order

    rings_seen: set[frozenset[int]] = set()
    rings_out: list[dict[str, Any]] = []

    for start in sorted(adj):
        stack: list[tuple[int, list[int]]] = [(start, [start])]
        while stack:
            curr, path = stack.pop()
            plen = len(path)
            for nbr in adj[curr]:
                if nbr == start and plen in (5, 6):
                    rset = frozenset(path)
                    if rset not in rings_seen:
                        rings_seen.add(rset)
                        pts = [atoms[idx].xyz for idx in path]
                        ctr, normal, rms = fit_plane(pts)
                        orders = [
                            bond_orders.get((min(path[k], path[(k + 1) % plen]), max(path[k], path[(k + 1) % plen])), 1)
                            for k in range(plen)
                        ]
                        is_arom_marked = any(o == 4 for o in orders)
                        if is_arom_marked or rms <= max_planarity_rms:
                            rings_out.append(
                                {
                                    "atom_indices": sorted(path),
                                    "size": plen,
                                    "center": ctr,
                                    "normal": normal,
                                    "planarity_rms_A": round(rms, 5),
                                    "aromatic_bonds": is_arom_marked,
                                }
                            )
                elif nbr > start and nbr not in path and plen < 6:
                    stack.append((nbr, [*path, nbr]))
    return rings_out


def extract_pdb_sequences(path: str | Path) -> dict[str, str]:
    """Extract 1-letter amino acid sequences per polymer chain from PDB or mmCIF."""
    atoms = parse_structure(path)
    chain_residues: dict[str, dict[int, str]] = defaultdict(dict)
    for a in atoms:
        if a.is_hetatm and a.resname != "MSE":
            continue
        aa1 = AA3_TO_1.get(a.resname)
        if aa1 is not None and a.resseq not in chain_residues[a.chain]:
            chain_residues[a.chain][a.resseq] = aa1
    sequences: dict[str, str] = {}
    for ch in sorted(chain_residues):
        seq = "".join(chain_residues[ch][r] for r in sorted(chain_residues[ch]))
        if seq:
            sequences[ch] = seq
    return sequences


# ---------------------------------------------------------------------------
# Pure-Python heavy-atom subgraph isomorphism for pose-RMSD matching
# ---------------------------------------------------------------------------


def find_subgraph_mappings(
    frag_atoms: Sequence[AtomRecord],
    frag_bonds: Sequence[BondRecord],
    cand_atoms: Sequence[AtomRecord],
    cand_bonds: Sequence[BondRecord],
    *,
    max_mappings: int = 64,
) -> list[list[tuple[int, int]]]:
    """Find element- and connectivity-preserving heavy-atom subgraph mappings.

    Returns up to ``max_mappings`` lists of ``(frag_atom_idx, cand_atom_idx)``
    where indices refer to positions in ``frag_atoms`` and ``cand_atoms``.
    """
    f_heavy = [i for i, a in enumerate(frag_atoms) if not a.is_hydrogen]
    c_heavy = [i for i, a in enumerate(cand_atoms) if not a.is_hydrogen]
    if not f_heavy or len(f_heavy) > len(c_heavy):
        return []

    f_set = set(f_heavy)
    c_set = set(c_heavy)
    f_adj: dict[int, set[int]] = {i: set() for i in f_heavy}
    c_adj: dict[int, set[int]] = {i: set() for i in c_heavy}
    for b in frag_bonds:
        if b.a1 in f_set and b.a2 in f_set:
            f_adj[b.a1].add(b.a2)
            f_adj[b.a2].add(b.a1)
    for b in cand_bonds:
        if b.a1 in c_set and b.a2 in c_set:
            c_adj[b.a1].add(b.a2)
            c_adj[b.a2].add(b.a1)

    # Order fragment atoms via BFS from highest-degree rarest-element atom
    elem_counts: dict[str, int] = defaultdict(int)
    for ci in c_heavy:
        elem_counts[cand_atoms[ci].element] += 1

    unvisited = set(f_heavy)
    order: list[int] = []
    while unvisited:
        seed = min(
            unvisited,
            key=lambda fi: (elem_counts.get(frag_atoms[fi].element, 9999), -len(f_adj[fi]), fi),
        )
        queue = [seed]
        unvisited.remove(seed)
        while queue:
            u = queue.pop(0)
            order.append(u)
            for v in sorted(f_adj[u], key=lambda x: (-len(f_adj[x]), x)):
                if v in unvisited:
                    unvisited.remove(v)
                    queue.append(v)

    # Pre-filter compatible candidate atoms per fragment atom
    compat: dict[int, list[int]] = {}
    for fi in order:
        felem = frag_atoms[fi].element
        fdeg = len(f_adj[fi])
        cands = [
            ci
            for ci in c_heavy
            if cand_atoms[ci].element == felem and len(c_adj[ci]) >= fdeg
        ]
        if not cands:
            return []
        compat[fi] = cands

    # Precompute already-placed fragment neighbors for each depth
    placed_nbrs: list[list[int]] = []
    seen_so_far: set[int] = set()
    for fi in order:
        placed_nbrs.append([nb for nb in f_adj[fi] if nb in seen_so_far])
        seen_so_far.add(fi)

    mappings: list[list[tuple[int, int]]] = []
    mapping: dict[int, int] = {}
    used_c: set[int] = set()
    nodes_budget = 25000

    def backtrack(depth: int) -> None:
        nonlocal nodes_budget
        if len(mappings) >= max_mappings or nodes_budget <= 0:
            return
        if depth == len(order):
            mappings.append([(fi, mapping[fi]) for fi in f_heavy])
            return
        nodes_budget -= 1
        fi = order[depth]
        req_nbrs = placed_nbrs[depth]
        if req_nbrs:
            # Intersect candidate neighbor sets of mapped fragment neighbors
            first_c = mapping[req_nbrs[0]]
            pool = [ci for ci in c_adj[first_c] if ci in compat[fi] and ci not in used_c]
            for prev_f in req_nbrs[1:]:
                prev_c = mapping[prev_f]
                pool = [ci for ci in pool if ci in c_adj[prev_c]]
        else:
            pool = [ci for ci in compat[fi] if ci not in used_c]

        for ci in pool:
            mapping[fi] = ci
            used_c.add(ci)
            backtrack(depth + 1)
            used_c.remove(ci)
            del mapping[fi]
            if len(mappings) >= max_mappings or nodes_budget <= 0:
                return

    backtrack(0)
    return mappings


# ---------------------------------------------------------------------------
# Lazy RDKit loader & deterministic JSON emission
# ---------------------------------------------------------------------------


def try_import_rdkit() -> dict[str, Any] | None:
    """Lazily import RDKit modules if available; returns ``None`` if not installed."""
    try:
        chem = importlib.import_module("rdkit.Chem")
        allchem = importlib.import_module("rdkit.Chem.AllChem")
        descriptors = importlib.import_module("rdkit.Chem.Descriptors")
        datastructs = importlib.import_module("rdkit.DataStructs")
        rdmoldesc = importlib.import_module("rdkit.Chem.rdMolDescriptors")
        murcko = importlib.import_module("rdkit.Chem.Scaffolds.MurckoScaffold")
        filtercat = importlib.import_module("rdkit.Chem.FilterCatalog")
        rdlogger = importlib.import_module("rdkit.RDLogger")
        rdlogger.DisableLog("rdApp.*")
        try:
            rdfmcs = importlib.import_module("rdkit.Chem.rdFMCS")
        except Exception:
            rdfmcs = None
        try:
            rdmolalign = importlib.import_module("rdkit.Chem.rdMolAlign")
        except Exception:
            rdmolalign = None
        return {
            "Chem": chem,
            "AllChem": allchem,
            "Descriptors": descriptors,
            "DataStructs": datastructs,
            "rdMolDescriptors": rdmoldesc,
            "MurckoScaffold": murcko,
            "FilterCatalog": filtercat,
            "rdFMCS": rdfmcs,
            "rdMolAlign": rdmolalign,
        }
    except Exception:
        return None


def rdkit_mol_to_mol_record(mol: Any, *, name: str = "LIG") -> MolRecord:
    """Convert an RDKit 3D Mol (with conformer) to a pure-Python MolRecord."""
    conf = mol.GetConformer()
    atoms: list[AtomRecord] = []
    for idx in range(mol.GetNumAtoms()):
        at = mol.GetAtomWithIdx(idx)
        pos = conf.GetAtomPosition(idx)
        elem = at.GetSymbol().upper()
        atoms.append(
            AtomRecord(
                serial=idx + 1,
                name=f"{elem}{idx + 1}",
                resname="LIG",
                chain="Z",
                resseq=1,
                element=elem,
                xyz=(float(pos.x), float(pos.y), float(pos.z)),
                is_hetatm=True,
                formal_charge=int(at.GetFormalCharge()),
            )
        )
    bonds: list[BondRecord] = []
    for b in mol.GetBonds():
        bt = b.GetBondTypeAsDouble()
        order = 4 if b.GetIsAromatic() else max(1, int(round(bt)))
        bonds.append(BondRecord(a1=int(b.GetBeginAtomIdx()), a2=int(b.GetEndAtomIdx()), order=order))
    return MolRecord(name=name, atoms=atoms, bonds=bonds)


def missing_dependency_payload(
    *,
    package: str = "rdkit",
    command: str,
    detail: str | None = None,
) -> dict[str, Any]:
    """Return canonical structured JSON error for missing optional dependencies."""
    return {
        "ok": False,
        "error": "MISSING_DEPENDENCY",
        "package": package,
        "command": command,
        "detail": detail or f"Optional dependency '{package}' is required for '{command}'.",
    }


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def emit_json(payload: dict[str, Any], *, compact: bool = False) -> None:
    """Write deterministic JSON to stdout (ignoring downstream BrokenPipeError cleanly)."""
    clean = _sanitize_json(payload)
    if compact:
        text = json.dumps(clean, separators=(",", ":"), ensure_ascii=False)
    else:
        text = json.dumps(clean, indent=2, ensure_ascii=False)
    try:
        sys.stdout.write(text + "\n")
        sys.stdout.flush()
    except BrokenPipeError:
        pass


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp (Python 3.10+ compatible)."""
    return datetime.now(timezone.utc).isoformat()


def parse_xyz_csv(text: str) -> Vec3:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 'x,y,z' coordinate triple, got {text!r}")
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def parse_smiles_lines(path: str | Path) -> list[tuple[str, str | None]]:
    """Read SMILES (and optional 2nd column label/scaffold) from .smi/.txt/.csv/.tsv/.json."""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    if p.suffix.lower() == ".json":
        data = json.loads(text)
        rows: list[tuple[str, str | None]] = []
        if isinstance(data, list):
            for item in data:
                if isinstance(item, str):
                    rows.append((item.strip(), None))
                elif isinstance(item, dict) and item.get("smiles"):
                    scaf = item.get("scaffold")
                    rows.append((str(item["smiles"]).strip(), str(scaf) if scaf else None))
        return rows

    rows = []
    delimiter = "," if p.suffix.lower() == ".csv" else ("\t" if p.suffix.lower() == ".tsv" else None)
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = [c.strip() for c in s.split(delimiter)] if delimiter else s.split()
        if not parts:
            continue
        if parts[0].lower() in ("smiles", "smi", "canonical_smiles"):
            continue
        extra = parts[1] if len(parts) > 1 and parts[1] else None
        rows.append((parts[0], extra))
    return rows


def unique_preserve(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
