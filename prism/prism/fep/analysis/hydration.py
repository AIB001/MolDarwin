"""Buried Pocket Water Hydration, Bridging-Water Occupancy & Endpoint Displacement Diagnostics.

Detects conserved and kinetically trapped water sites inside protein-ligand binding pockets
across MD trajectories or FEP lambda windows without mandatory third-party dependencies:
  - Parses single- or multi-frame `.gro` files (and optional `.xtc` trajectories via lazy MDAnalysis)
  - Wraps water oxygens under exact orthorhombic AND general triclinic/rhombic-dodecahedron
    periodic minimum-image convention around ligand heavy COM
  - Applies exact Kabsch rotational + translational alignment to frame 0 so pocket water clusters
    remain sharp under receptor tumbling on multi-ns trajectories
  - Clusters conserved hydration sites in aligned ligand-local coordinates
  - Measures per-site occupancy, protein-ligand bridging H-bond fraction, spatial RMSF / B-factor proxy,
    and contiguous residence length
  - Compares FEP endpoint windows (`window_00` State A vs `window_last` State B) to flag
    changes in nearby water counts that merit further sampling.

Pure Python 3.10+ stdlib at import time.
"""

from __future__ import annotations

import importlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HYDRATION_DIAGNOSTICS_SCHEMA = "md-prism-hydration-diagnostics/1"
FEP_HYDRATION_AUDIT_SCHEMA = "md-prism-fep-hydration-audit/1"

_WATER_RESNAMES = frozenset({"SOL", "HOH", "WAT", "TIP3", "TIP3P", "TIP4P", "SPC", "SPCE"})
_POLAR_ELEMENT_PREFIXES = ("N", "O", "S", "F")
_PROTEIN_RESNAMES = frozenset(
    {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        "ASH", "CYM", "CYX", "GLH", "HID", "HIE", "HIP", "HSD", "HSE", "HSP",
        "LYN", "MSE", "SEP", "TPO", "PTR",
    }
)


_NON_HYDROGEN_H_ELEMENTS = frozenset({"HE", "HF", "HG", "HO", "HS"})


def _is_hydrogen_atom(atom_name: str) -> bool:
    cleaned = "".join(ch for ch in atom_name.strip().upper() if ch.isalpha())
    if not cleaned:
        return False
    return cleaned.startswith("H") and cleaned not in _NON_HYDROGEN_H_ELEMENTS


def _is_polar_heavy(atom_name: str) -> bool:
    cleaned = "".join(ch for ch in atom_name.strip().upper() if ch.isalpha())
    if not cleaned or _is_hydrogen_atom(atom_name):
        return False
    return cleaned[0] in _POLAR_ELEMENT_PREFIXES


def _min_image_delta(dx: float, box_len: float | None) -> float:
    if box_len is None or box_len <= 1e-6:
        return dx
    return dx - box_len * round(dx / box_len)


def _invert_3x3(
    v1: tuple[float, float, float],
    v2: tuple[float, float, float],
    v3: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] | None:
    """Invert 3x3 column matrix M = [v1, v2, v3] so s = M^{-1} * dr gives fractional coordinates."""
    a00, a10, a20 = v1
    a01, a11, a21 = v2
    a02, a12, a22 = v3
    c00 = a11 * a22 - a12 * a21
    c01 = -(a10 * a22 - a12 * a20)
    c02 = a10 * a21 - a11 * a20
    det = a00 * c00 + a01 * c01 + a02 * c02
    if not math.isfinite(det) or abs(det) < 1e-9:
        return None
    inv_det = 1.0 / det
    c10 = -(a01 * a22 - a02 * a21)
    c11 = a00 * a22 - a02 * a20
    c12 = -(a00 * a21 - a01 * a20)
    c20 = a01 * a12 - a02 * a11
    c21 = -(a00 * a12 - a02 * a10)
    c22 = a00 * a11 - a01 * a10
    # Rows of M^{-1} = adj(M) / det = transpose(cofactor) / det
    return (
        (c00 * inv_det, c10 * inv_det, c20 * inv_det),
        (c01 * inv_det, c11 * inv_det, c21 * inv_det),
        (c02 * inv_det, c12 * inv_det, c22 * inv_det),
    )


def _prepare_triclinic_box(
    box_vectors_A: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] | None,
) -> tuple[
    tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
] | None:
    if box_vectors_A is None:
        return None
    v1, v2, v3 = box_vectors_A
    # Check if purely orthorhombic (fast path handled by box_A)
    off_diag = abs(v1[1]) + abs(v1[2]) + abs(v2[0]) + abs(v2[2]) + abs(v3[0]) + abs(v3[1])
    if off_diag <= 1e-6:
        return None
    inv = _invert_3x3(v1, v2, v3)
    if inv is None:
        return None
    return (box_vectors_A, inv)


def _wrap_point_to_ref(
    pt: tuple[float, float, float],
    ref: tuple[float, float, float],
    box_A: tuple[float, float, float] | None,
    triclinic_prep: tuple[
        tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
        tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    ]
    | None = None,
) -> tuple[float, float, float]:
    if triclinic_prep is not None:
        (v1, v2, v3), (r0, r1, r2) = triclinic_prep
        dx = pt[0] - ref[0]
        dy = pt[1] - ref[1]
        dz = pt[2] - ref[2]
        # Fractional coordinates in lattice basis [v1, v2, v3]
        s0 = r0[0] * dx + r0[1] * dy + r0[2] * dz
        s1 = r1[0] * dx + r1[1] * dy + r1[2] * dz
        s2 = r2[0] * dx + r2[1] * dy + r2[2] * dz
        f0 = s0 - round(s0)
        f1 = s1 - round(s1)
        f2 = s2 - round(s2)
        base_x = f0 * v1[0] + f1 * v2[0] + f2 * v3[0]
        base_y = f0 * v1[1] + f1 * v2[1] + f2 * v3[1]
        base_z = f0 * v1[2] + f1 * v2[2] + f2 * v3[2]
        best_x, best_y, best_z = base_x, base_y, base_z
        best_d2 = base_x * base_x + base_y * base_y + base_z * base_z
        # Exact Voronoi minimum-image search across the 26 adjacent lattice cells (needed for
        # rhombic dodecahedron / acute triclinic boxes where fractional rounding can miss by 1 cell).
        for n1 in (-1, 0, 1):
            vx1, vy1, vz1 = base_x + n1 * v1[0], base_y + n1 * v1[1], base_z + n1 * v1[2]
            for n2 in (-1, 0, 1):
                vx2, vy2, vz2 = vx1 + n2 * v2[0], vy1 + n2 * v2[1], vz1 + n2 * v2[2]
                for n3 in (-1, 0, 1):
                    if n1 == 0 and n2 == 0 and n3 == 0:
                        continue
                    cx = vx2 + n3 * v3[0]
                    cy = vy2 + n3 * v3[1]
                    cz = vz2 + n3 * v3[2]
                    d2 = cx * cx + cy * cy + cz * cz
                    if d2 < best_d2:
                        best_d2 = d2
                        best_x, best_y, best_z = cx, cy, cz
        return (ref[0] + best_x, ref[1] + best_y, ref[2] + best_z)

    if box_A is None:
        return pt
    return (
        ref[0] + _min_image_delta(pt[0] - ref[0], box_A[0]),
        ref[1] + _min_image_delta(pt[1] - ref[1], box_A[1]),
        ref[2] + _min_image_delta(pt[2] - ref[2], box_A[2]),
    )


def _dist_sq(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


_Mat3 = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
_IDENTITY_3X3: _Mat3 = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


def _vec3_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec3_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _mat3_vec_mul(m: _Mat3, v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _mat3_det(m: _Mat3) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _jacobi_eigen_sym3x3(
    sym_mat: list[list[float]],
    *,
    max_sweeps: int = 32,
) -> tuple[list[float], list[tuple[float, float, float]]]:
    """Exact pure-Python cyclic Jacobi eigendecomposition of a 3x3 real symmetric matrix.

    Returns eigenvalues sorted descending and right-handed orthonormal eigenvector columns
    (det(V) = +1).
    """
    a = [[float(sym_mat[r][c]) for c in range(3)] for r in range(3)]
    v = [[1.0 if r == c else 0.0 for c in range(3)] for r in range(3)]

    for _ in range(max_sweeps):
        # Find largest off-diagonal element
        p, q = 0, 1
        max_off = abs(a[0][1])
        for r, c in ((0, 2), (1, 2)):
            val = abs(a[r][c])
            if val > max_off:
                max_off = val
                p, q = r, c
        if max_off <= 1e-14:
            break

        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        tau = (aqq - app) / (2.0 * apq)
        t = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
        c = 1.0 / math.hypot(1.0, t)
        s = t * c

        a[p][p] = app - t * apq
        a[q][q] = aqq + t * apq
        a[p][q] = 0.0
        a[q][p] = 0.0
        for r in range(3):
            if r == p or r == q:
                continue
            arp, arq = a[r][p], a[r][q]
            a[r][p] = a[p][r] = c * arp - s * arq
            a[r][q] = a[q][r] = s * arp + c * arq
        for r in range(3):
            vrp, vrq = v[r][p], v[r][q]
            v[r][p] = c * vrp - s * vrq
            v[r][q] = s * vrp + c * vrq

    order = sorted(range(3), key=lambda k: a[k][k], reverse=True)
    evals = [a[k][k] for k in order]
    evecs: list[tuple[float, float, float]] = [(v[0][k], v[1][k], v[2][k]) for k in order]

    # Enforce right-handed basis det([v0, v1, v2]) = +1
    if _vec3_dot(_vec3_cross(evecs[0], evecs[1]), evecs[2]) < 0.0:
        evecs[2] = (-evecs[2][0], -evecs[2][1], -evecs[2][2])
    return evals, evecs


def _kabsch_rotation_matrix(
    mobile_centered: Sequence[tuple[float, float, float]],
    ref_centered: Sequence[tuple[float, float, float]],
) -> tuple[_Mat3, float, bool]:
    """Compute exact optimal proper rotation R in SO(3) mapping mobile_centered -> ref_centered.

    Handles full-rank 3D geometries, reflections (enforcing det(R) = +1), and planar (rank-2)
    aromatic ligands cleanly in pure Python. Falls back to identity for collinear/degenerate inputs.
    """
    n = len(mobile_centered)
    if n < 3 or n != len(ref_centered):
        return _IDENTITY_3X3, 0.0, False

    # Cross-covariance H = sum_k p_k q_k^T (p = mobile, q = ref)
    h = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for p, q in zip(mobile_centered, ref_centered, strict=True):
        h[0][0] += p[0] * q[0]
        h[0][1] += p[0] * q[1]
        h[0][2] += p[0] * q[2]
        h[1][0] += p[1] * q[0]
        h[1][1] += p[1] * q[1]
        h[1][2] += p[1] * q[2]
        h[2][0] += p[2] * q[0]
        h[2][1] += p[2] * q[1]
        h[2][2] += p[2] * q[2]

    # S = H^T H = V Sigma^2 V^T
    s_mat = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for i in range(3):
        for j in range(3):
            s_mat[i][j] = h[0][i] * h[0][j] + h[1][i] * h[1][j] + h[2][i] * h[2][j]

    evals, v_cols = _jacobi_eigen_sym3x3(s_mat)
    # Need at least rank-2 non-collinear anchor atoms to uniquely determine 3D rotation
    if evals[0] <= 1e-12 or evals[1] <= 1e-12:
        raw_msd = sum(_dist_sq(p, q) for p, q in zip(mobile_centered, ref_centered, strict=True)) / float(n)
        return _IDENTITY_3X3, math.sqrt(max(0.0, raw_msd)), False

    h_tuple: _Mat3 = (
        (h[0][0], h[0][1], h[0][2]),
        (h[1][0], h[1][1], h[1][2]),
        (h[2][0], h[2][1], h[2][2]),
    )
    hv0 = _mat3_vec_mul(h_tuple, v_cols[0])
    n0 = math.sqrt(max(0.0, _vec3_dot(hv0, hv0)))
    if n0 <= 1e-10:
        return _IDENTITY_3X3, 0.0, False
    u0 = (hv0[0] / n0, hv0[1] / n0, hv0[2] / n0)

    hv1_raw = _mat3_vec_mul(h_tuple, v_cols[1])
    proj = _vec3_dot(u0, hv1_raw)
    hv1 = (hv1_raw[0] - proj * u0[0], hv1_raw[1] - proj * u0[1], hv1_raw[2] - proj * u0[2])
    n1 = math.sqrt(max(0.0, _vec3_dot(hv1, hv1)))
    if n1 <= 1e-10:
        return _IDENTITY_3X3, 0.0, False
    u1 = (hv1[0] / n1, hv1[1] / n1, hv1[2] / n1)
    # Right-handed U (u2 = u0 x u1) with right-handed V automatically yields proper R = V diag(1,1,d) U_raw^T
    u2 = _vec3_cross(u0, u1)

    v0, v1, v2 = v_cols
    rot: _Mat3 = (
        (
            v0[0] * u0[0] + v1[0] * u1[0] + v2[0] * u2[0],
            v0[0] * u0[1] + v1[0] * u1[1] + v2[0] * u2[1],
            v0[0] * u0[2] + v1[0] * u1[2] + v2[0] * u2[2],
        ),
        (
            v0[1] * u0[0] + v1[1] * u1[0] + v2[1] * u2[0],
            v0[1] * u0[1] + v1[1] * u1[1] + v2[1] * u2[1],
            v0[1] * u0[2] + v1[1] * u1[2] + v2[1] * u2[2],
        ),
        (
            v0[2] * u0[0] + v1[2] * u1[0] + v2[2] * u2[0],
            v0[2] * u0[1] + v1[2] * u1[1] + v2[2] * u2[1],
            v0[2] * u0[2] + v1[2] * u1[2] + v2[2] * u2[2],
        ),
    )
    if not all(math.isfinite(val) for row in rot for val in row) or abs(_mat3_det(rot) - 1.0) > 1e-4:
        return _IDENTITY_3X3, 0.0, False

    msd = sum(
        _dist_sq(_mat3_vec_mul(rot, p), q) for p, q in zip(mobile_centered, ref_centered, strict=True)
    ) / float(n)
    return rot, math.sqrt(max(0.0, msd)), True


_AtomMask = list[tuple[str, bool]]


def _active_ligand_atom(mask: _AtomMask | None, index: int, name: str) -> bool:
    if mask is None:
        return not name.upper().startswith("DUM")
    if index >= len(mask) or mask[index][0][:5] != name:
        raise ValueError(f"Hybrid atom order mismatch at ligand atom {index + 1} ({name})")
    return mask[index][1]


def parse_gro_hydration_frames(
    gro_path: str | Path,
    *,
    ligand_resnames: Sequence[str] = ("HYB", "LIG", "LIG_1"),
    ligand_mask: _AtomMask | None = None,
) -> list[dict[str, Any]]:
    """Parse one or more frames from a GROMACS `.gro` file into Angstrom coordinates."""
    path = Path(gro_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"GRO file not found: {path}")

    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    while raw_lines and not raw_lines[-1].strip():
        raw_lines.pop()
    if len(raw_lines) < 3:
        return []

    lig_set = {str(r).strip().upper() for r in ligand_resnames}
    frames: list[dict[str, Any]] = []
    pos = 0
    total = len(raw_lines)

    while pos + 2 < total:
        title = raw_lines[pos]
        try:
            n_atoms = int(raw_lines[pos + 1].strip())
        except ValueError:
            break
        if n_atoms <= 0 or pos + 2 + n_atoms >= total:
            break

        box_tokens = raw_lines[pos + 2 + n_atoms].split()
        box_A: tuple[float, float, float] | None = None
        box_vectors_A: (
            tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] | None
        ) = None
        if len(box_tokens) >= 3:
            try:
                bx, by, bz = float(box_tokens[0]) * 10.0, float(box_tokens[1]) * 10.0, float(box_tokens[2]) * 10.0
                if bx > 0.0 and by > 0.0 and bz > 0.0:
                    box_A = (bx, by, bz)
                    if len(box_tokens) >= 9:
                        # GROMACS .gro box order: v1(x) v2(y) v3(z) v1(y) v1(z) v2(x) v2(z) v3(x) v3(y)
                        v1y = float(box_tokens[3]) * 10.0
                        v1z = float(box_tokens[4]) * 10.0
                        v2x = float(box_tokens[5]) * 10.0
                        v2z = float(box_tokens[6]) * 10.0
                        v3x = float(box_tokens[7]) * 10.0
                        v3y = float(box_tokens[8]) * 10.0
                        box_vectors_A = ((bx, v1y, v1z), (v2x, by, v2z), (v3x, v3y, bz))
                    else:
                        box_vectors_A = ((bx, 0.0, 0.0), (0.0, by, 0.0), (0.0, 0.0, bz))
            except ValueError:
                box_A = None
                box_vectors_A = None

        lig_heavy: list[tuple[float, float, float]] = []
        lig_polar: list[tuple[float, float, float]] = []
        prot_polar: list[tuple[float, float, float]] = []
        water_oxygens: list[tuple[int, tuple[float, float, float]]] = []

        ligand_index = 0
        for line in raw_lines[pos + 2 : pos + 2 + n_atoms]:
            if len(line) < 44:
                continue
            try:
                resnum = int(line[0:5].strip())
                resname = line[5:10].strip().upper()
                aname = line[10:15].strip()
                x = float(line[20:28]) * 10.0
                y = float(line[28:36]) * 10.0
                z = float(line[36:44]) * 10.0
            except ValueError:
                continue
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                continue

            pt = (x, y, z)
            if resname in lig_set:
                active = _active_ligand_atom(ligand_mask, ligand_index, aname)
                ligand_index += 1
                if active and not _is_hydrogen_atom(aname):
                    lig_heavy.append(pt)
                    if _is_polar_heavy(aname):
                        lig_polar.append(pt)
            elif resname in _WATER_RESNAMES:
                if aname.upper().startswith("O"):
                    water_oxygens.append((resnum, pt))
            elif resname in _PROTEIN_RESNAMES:
                if _is_polar_heavy(aname):
                    prot_polar.append(pt)

        if ligand_mask is not None and ligand_index != len(ligand_mask):
            raise ValueError("GRO ligand atom count differs from hybrid topology")
        frames.append(
            {
                "title": title.strip(),
                "box_A": box_A,
                "box_vectors_A": box_vectors_A,
                "ligand_heavy_A": lig_heavy,
                "ligand_polar_A": lig_polar,
                "protein_polar_A": prot_polar,
                "water_oxygens_A": water_oxygens,
            }
        )
        pos += n_atoms + 3

    return frames


def parse_xtc_hydration_frames(
    topology_path: str | Path,
    xtc_path: str | Path,
    *,
    ligand_resnames: Sequence[str] = ("HYB", "LIG", "LIG_1"),
    ligand_mask: _AtomMask | None = None,
    stride: int = 1,
    max_frames: int = 200,
    pocket_cutoff_A: float | None = None,
) -> list[dict[str, Any]]:
    """Lazily parse a GROMACS `.xtc`/`.trr` trajectory via MDAnalysis (preserving triclinic boxes)."""
    mda = importlib.import_module("MDAnalysis")
    top_p = Path(topology_path).expanduser().resolve()
    traj_p = Path(xtc_path).expanduser().resolve()
    if not top_p.is_file():
        raise FileNotFoundError(f"Topology file not found: {top_p}")
    if not traj_p.is_file():
        raise FileNotFoundError(f"Trajectory file not found: {traj_p}")

    u = mda.Universe(str(top_p), str(traj_p))
    lig_set = {str(r).strip().upper() for r in ligand_resnames}

    lig_heavy_idx: list[int] = []
    lig_polar_idx: list[int] = []
    prot_polar_idx: list[int] = []
    water_o_meta: list[tuple[int, int]] = []  # (atom_idx, resid)

    ligand_index = 0
    for atom in u.atoms:
        rname = str(atom.resname).strip().upper()
        aname = str(atom.name).strip()
        if rname in lig_set:
            active = _active_ligand_atom(ligand_mask, ligand_index, aname)
            ligand_index += 1
            if active and not _is_hydrogen_atom(aname):
                lig_heavy_idx.append(int(atom.index))
                if _is_polar_heavy(aname):
                    lig_polar_idx.append(int(atom.index))
        elif rname in _WATER_RESNAMES:
            if aname.upper().startswith("O"):
                water_o_meta.append((int(atom.index), int(atom.resid)))
        elif rname in _PROTEIN_RESNAMES:
            if _is_polar_heavy(aname):
                prot_polar_idx.append(int(atom.index))

    if ligand_mask is not None and ligand_index != len(ligand_mask):
        raise ValueError("Trajectory ligand atom count differs from hybrid topology")
    if pocket_cutoff_A is not None:
        # Keep only a thin shell around the ligand in memory for each sampled XTC frame.
        from MDAnalysis.lib.distances import capped_distance

        water_indices = [index for index, _ in water_o_meta]
    n_total = len(u.trajectory)
    eff_stride = max(1, int(stride))
    if max_frames > 0 and n_total > max_frames * eff_stride:
        eff_stride = max(eff_stride, int(math.ceil(n_total / float(max_frames))))

    frames: list[dict[str, Any]] = []
    for ts in u.trajectory[::eff_stride]:
        pos = ts.positions  # Angstroms in MDAnalysis
        box_A: tuple[float, float, float] | None = None
        box_vectors_A: (
            tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] | None
        ) = None
        tri = getattr(ts, "triclinic_dimensions", None)
        if tri is not None:
            v1 = (float(tri[0][0]), float(tri[0][1]), float(tri[0][2]))
            v2 = (float(tri[1][0]), float(tri[1][1]), float(tri[1][2]))
            v3 = (float(tri[2][0]), float(tri[2][1]), float(tri[2][2]))
            if v1[0] > 0.0 and v2[1] > 0.0 and v3[2] > 0.0:
                box_A = (v1[0], v2[1], v3[2])
                box_vectors_A = (v1, v2, v3)
        selected = water_o_meta
        if pocket_cutoff_A is not None:
            if not box_A or not lig_heavy_idx or not water_indices:
                raise ValueError("Invalid periodic ligand-water trajectory")
            pairs = capped_distance(
                pos[lig_heavy_idx], pos[water_indices], max_cutoff=pocket_cutoff_A + 0.02,
                box=ts.dimensions, return_distances=False,
            )
            selected = [water_o_meta[j] for j in sorted(set(pairs[:, 1]))]
        frames.append(
            {
                "title": f"xtc t={float(getattr(ts, 'time', 0.0)):.2f} ps",
                "box_A": box_A,
                "box_vectors_A": box_vectors_A,
                "ligand_heavy_A": [(float(pos[i][0]), float(pos[i][1]), float(pos[i][2])) for i in lig_heavy_idx],
                "ligand_polar_A": [(float(pos[i][0]), float(pos[i][1]), float(pos[i][2])) for i in lig_polar_idx],
                "protein_polar_A": [(float(pos[i][0]), float(pos[i][1]), float(pos[i][2])) for i in prot_polar_idx],
                "water_oxygens_A": [
                    (resnum, (float(pos[i][0]), float(pos[i][1]), float(pos[i][2])))
                    for i, resnum in selected
                ],
            }
        )
    return frames


def analyze_pocket_water_hydration(
    frames_or_paths: str | Path | Sequence[str | Path | Mapping[str, Any]],
    *,
    ligand_resnames: Sequence[str] = ("HYB", "LIG", "LIG_1"),
    pocket_cutoff_A: float = 6.0,
    cluster_radius_A: float = 1.5,
    bridge_hbond_cutoff_A: float = 3.5,
    trapped_occupancy_threshold: float = 0.70,
    trapped_rmsf_threshold_A: float = 0.85,
    frame_dt_ps: float | None = None,
    align_rotations: bool = True,
) -> dict[str, Any]:
    """Quantify conserved pocket hydration sites, bridging waters, and kinetic trapping risks.

    Parameters
    ----------
    frames_or_paths:
        Single `.gro` path, sequence of `.gro` paths, or sequence of pre-parsed frame dicts.
    pocket_cutoff_A:
        Water-oxygen to ligand heavy-atom cutoff defining the binding pocket (Angstroms).
    cluster_radius_A:
        Spatial clustering radius in aligned ligand-centered coordinates for hydration site identification.
    bridge_hbond_cutoff_A:
        Heavy-atom donor/acceptor distance cutoff defining a protein-water-ligand H-bond bridge.
    align_rotations:
        When True (default), applies exact Kabsch rotational alignment to the reference frame
        (in addition to ligand COM translation removal) so hydration site clusters remain sharp
        under receptor tumbling on multi-ns trajectories.
    """
    frames: list[dict[str, Any]] = []
    if isinstance(frames_or_paths, (str, Path)):
        frames.extend(parse_gro_hydration_frames(frames_or_paths, ligand_resnames=ligand_resnames))
    else:
        for item in frames_or_paths:
            if isinstance(item, (str, Path)):
                frames.extend(parse_gro_hydration_frames(item, ligand_resnames=ligand_resnames))
            elif isinstance(item, Mapping):
                frames.append(dict(item))
            else:
                raise TypeError(f"Unsupported frame item type: {type(item).__name__}")

    n_frames = len(frames)
    if n_frames == 0:
        return {
            "schema": HYDRATION_DIAGNOSTICS_SCHEMA,
            "ok": False,
            "error": "no_frames_available",
            "n_frames": 0,
            "mean_pocket_waters": 0.0,
            "sites": [],
            "n_conserved_sites": 0,
            "n_bridging_sites": 0,
            "n_trapped_water_risks": 0,
            "rotational_alignment": "disabled" if not align_rotations else "translation_only",
            "mean_alignment_rmsd_A": 0.0,
            "warnings": ["NO_HYDRATION_FRAMES"],
        }

    pocket_cut2 = float(pocket_cutoff_A) ** 2
    bridge_cut2 = float(bridge_hbond_cutoff_A) ** 2
    clust_cut2 = float(cluster_radius_A) ** 2

    per_frame_counts: list[int] = []
    per_frame_bridging_counts: list[int] = []
    # Each cluster tracks Kabsch-aligned ligand-relative positions (dx, dy, dz) so global
    # receptor/ligand translation AND rotation cancel across frames.
    clusters: list[dict[str, Any]] = []
    ref_lig_centered: list[tuple[float, float, float]] | None = None
    ref_prot_indices: list[int] | None = None
    ref_prot_centered: list[tuple[float, float, float]] | None = None
    ref_prot_total: int = 0
    alignment_rmsds: list[float] = []
    alignment_modes_used: set[str] = set()

    for f_idx, frame in enumerate(frames):
        lig_heavy: list[tuple[float, float, float]] = list(frame.get("ligand_heavy_A") or [])
        lig_polar: list[tuple[float, float, float]] = list(frame.get("ligand_polar_A") or [])
        prot_polar: list[tuple[float, float, float]] = list(frame.get("protein_polar_A") or [])
        waters: list[tuple[int, tuple[float, float, float]]] = list(frame.get("water_oxygens_A") or [])
        box_A = frame.get("box_A")
        tri_prep = _prepare_triclinic_box(frame.get("box_vectors_A"))

        if not lig_heavy:
            per_frame_counts.append(0)
            per_frame_bridging_counts.append(0)
            continue

        # Wrap ligand heavy atoms consistently around the first ligand atom to compute exact COM
        anchor = lig_heavy[0]
        wrapped_lig = [_wrap_point_to_ref(p, anchor, box_A, tri_prep) for p in lig_heavy]
        inv_l = 1.0 / len(wrapped_lig)
        lig_com = (
            sum(p[0] for p in wrapped_lig) * inv_l,
            sum(p[1] for p in wrapped_lig) * inv_l,
            sum(p[2] for p in wrapped_lig) * inv_l,
        )
        wrapped_lig_polar = [_wrap_point_to_ref(p, lig_com, box_A, tri_prep) for p in lig_polar]
        # Filter nearby protein polar atoms once per frame around ligand COM
        prot_near_cut2 = (float(pocket_cutoff_A) + float(bridge_hbond_cutoff_A) + 12.0) ** 2
        near_prot_polar: list[tuple[float, float, float]] = []
        near_prot_indices: list[int] = []
        for p_idx, pp in enumerate(prot_polar):
            wp = _wrap_point_to_ref(pp, lig_com, box_A, tri_prep)
            if _dist_sq(wp, lig_com) <= prot_near_cut2:
                near_prot_polar.append(wp)
                near_prot_indices.append(p_idx)

        # Compute exact Kabsch rotation R mapping current frame into reference frame 0 orientation
        rot_mat: _Mat3 = _IDENTITY_3X3
        if align_rotations:
            lig_centered = [
                (p[0] - lig_com[0], p[1] - lig_com[1], p[2] - lig_com[2]) for p in wrapped_lig
            ]
            if ref_lig_centered is None and ref_prot_indices is None:
                if len(lig_centered) >= 3 and _kabsch_rotation_matrix(lig_centered, lig_centered)[2]:
                    ref_lig_centered = lig_centered
                    alignment_modes_used.add("kabsch_ligand_heavy")
                    alignment_rmsds.append(0.0)
                elif len(near_prot_indices) >= 3:
                    inv_p = 1.0 / len(near_prot_polar)
                    p_com = (
                        sum(p[0] for p in near_prot_polar) * inv_p,
                        sum(p[1] for p in near_prot_polar) * inv_p,
                        sum(p[2] for p in near_prot_polar) * inv_p,
                    )
                    p_centered = [
                        (p[0] - p_com[0], p[1] - p_com[1], p[2] - p_com[2]) for p in near_prot_polar
                    ]
                    if _kabsch_rotation_matrix(p_centered, p_centered)[2]:
                        ref_prot_indices = near_prot_indices
                        ref_prot_centered = p_centered
                        ref_prot_total = len(prot_polar)
                        alignment_modes_used.add("kabsch_pocket_protein")
                        alignment_rmsds.append(0.0)
            elif ref_lig_centered is not None and len(lig_centered) == len(ref_lig_centered):
                rot_mat, align_rmsd, aligned_ok = _kabsch_rotation_matrix(lig_centered, ref_lig_centered)
                if aligned_ok:
                    alignment_modes_used.add("kabsch_ligand_heavy")
                    alignment_rmsds.append(align_rmsd)
            elif (
                ref_prot_indices is not None
                and ref_prot_centered is not None
                and len(prot_polar) == ref_prot_total
            ):
                mob_prot = [_wrap_point_to_ref(prot_polar[i], lig_com, box_A, tri_prep) for i in ref_prot_indices]
                inv_p = 1.0 / len(mob_prot)
                p_com = (
                    sum(p[0] for p in mob_prot) * inv_p,
                    sum(p[1] for p in mob_prot) * inv_p,
                    sum(p[2] for p in mob_prot) * inv_p,
                )
                mob_p_centered = [(p[0] - p_com[0], p[1] - p_com[1], p[2] - p_com[2]) for p in mob_prot]
                rot_mat, align_rmsd, aligned_ok = _kabsch_rotation_matrix(mob_p_centered, ref_prot_centered)
                if aligned_ok:
                    alignment_modes_used.add("kabsch_pocket_protein")
                    alignment_rmsds.append(align_rmsd)

        frame_pocket_waters = 0
        frame_bridge_waters = 0
        # Prevent two waters in the same frame from double-filling one site
        used_clusters_this_frame: set[int] = set()

        # Reject bulk solvent before the per-atom cutoff tests.
        radius = max(math.sqrt(_dist_sq(p, lig_com)) for p in wrapped_lig)
        outer2 = (radius + float(pocket_cutoff_A) + 1e-8) ** 2
        for resnum, w_raw in waters:
            w_pt = _wrap_point_to_ref(w_raw, lig_com, box_A, tri_prep)
            if _dist_sq(w_pt, lig_com) > outer2:
                continue
            if not any(_dist_sq(w_pt, lp) <= pocket_cut2 for lp in wrapped_lig):
                continue
            frame_pocket_waters += 1

            near_lig_pol = any(_dist_sq(w_pt, lp) <= bridge_cut2 for lp in wrapped_lig_polar)
            near_prot_pol = any(_dist_sq(w_pt, pp) <= bridge_cut2 for pp in near_prot_polar)
            is_bridging = bool(near_lig_pol and near_prot_pol)
            if is_bridging:
                frame_bridge_waters += 1

            rel_raw = (w_pt[0] - lig_com[0], w_pt[1] - lig_com[1], w_pt[2] - lig_com[2])
            rel = _mat3_vec_mul(rot_mat, rel_raw) if align_rotations else rel_raw
            best_c_idx: int | None = None
            best_d2 = clust_cut2
            for ci, cl in enumerate(clusters):
                if ci in used_clusters_this_frame:
                    continue
                d2 = _dist_sq(rel, cl["centroid"])
                if d2 <= best_d2:
                    best_d2 = d2
                    best_c_idx = ci

            if best_c_idx is None:
                clusters.append(
                    {
                        "centroid": rel,
                        "points": [rel],
                        "frames": [f_idx],
                        "resnums": [resnum],
                        "bridging_frames": 1 if is_bridging else 0,
                    }
                )
                used_clusters_this_frame.add(len(clusters) - 1)
            else:
                cl = clusters[best_c_idx]
                cl["points"].append(rel)
                cl["frames"].append(f_idx)
                cl["resnums"].append(resnum)
                if is_bridging:
                    cl["bridging_frames"] += 1
                n_pts = len(cl["points"])
                cl["centroid"] = (
                    sum(p[0] for p in cl["points"]) / n_pts,
                    sum(p[1] for p in cl["points"]) / n_pts,
                    sum(p[2] for p in cl["points"]) / n_pts,
                )
                used_clusters_this_frame.add(best_c_idx)

        per_frame_counts.append(frame_pocket_waters)
        per_frame_bridging_counts.append(frame_bridge_waters)

    # Summarize hydration sites
    sites: list[dict[str, Any]] = []
    for cl in clusters:
        occ_frames = sorted(set(cl["frames"]))
        occ = len(occ_frames) / float(n_frames)
        bridge_frac = cl["bridging_frames"] / float(max(1, len(occ_frames)))
        cx, cy, cz = cl["centroid"]
        msd = sum(_dist_sq(p, (cx, cy, cz)) for p in cl["points"]) / float(len(cl["points"]))
        rmsf_A = math.sqrt(max(0.0, msd))
        bfactor_A2 = (8.0 * (math.pi ** 2) / 3.0) * msd

        # Contiguous residence runs (and same-molecule exchange tracking)
        runs: list[int] = []
        run_len = 1
        for k in range(1, len(occ_frames)):
            if occ_frames[k] == occ_frames[k - 1] + 1:
                run_len += 1
            else:
                runs.append(run_len)
                run_len = 1
        runs.append(run_len)
        mean_res_frames = sum(runs) / float(len(runs))
        distinct_waters = len(set(cl["resnums"]))
        trapped_risk = bool(
            occ >= float(trapped_occupancy_threshold)
            and rmsf_A <= float(trapped_rmsf_threshold_A)
            and n_frames > 1
            and distinct_waters <= max(1, int(math.ceil(0.25 * len(occ_frames))))
        )

        site_rec: dict[str, Any] = {
            "rel_centroid_A": [round(cx, 3), round(cy, 3), round(cz, 3)],
            "occupancy": round(occ, 4),
            "occupied_frames": len(occ_frames),
            "bridging_fraction": round(bridge_frac, 4),
            "is_bridging_site": bool(occ >= 0.50 and bridge_frac >= 0.50),
            "rmsf_A": round(rmsf_A, 4),
            "b_factor_proxy_A2": round(bfactor_A2, 2),
            "mean_residence_frames": round(mean_res_frames, 3),
            "distinct_water_molecules": distinct_waters,
            "trapped_water_risk": trapped_risk,
        }
        if frame_dt_ps is not None and frame_dt_ps > 0:
            site_rec["mean_residence_ps"] = round(mean_res_frames * float(frame_dt_ps), 2)
        sites.append(site_rec)

    sites.sort(key=lambda s: (-s["occupancy"], -s["bridging_fraction"], s["rmsf_A"]))
    for s_idx, s in enumerate(sites, start=1):
        s["site_id"] = f"W{s_idx:02d}"

    conserved = [s for s in sites if s["occupancy"] >= 0.50]
    bridging = [s for s in sites if s["is_bridging_site"]]
    trapped = [s for s in sites if s["trapped_water_risk"]]

    warnings: list[str] = []
    if trapped:
        warnings.append(f"TRAPPED_POCKET_WATERS_DETECTED(count={len(trapped)})")
    if bridging:
        warnings.append(f"CONSERVED_BRIDGING_WATERS(count={len(bridging)})")

    mean_waters = sum(per_frame_counts) / float(n_frames)
    mean_bridging = sum(per_frame_bridging_counts) / float(n_frames)
    if not align_rotations:
        rot_mode = "disabled"
    elif "kabsch_ligand_heavy" in alignment_modes_used:
        rot_mode = "kabsch_ligand_heavy"
    elif "kabsch_pocket_protein" in alignment_modes_used:
        rot_mode = "kabsch_pocket_protein"
    else:
        rot_mode = "translation_only"
    mean_align_rmsd = (sum(alignment_rmsds) / float(len(alignment_rmsds))) if alignment_rmsds else 0.0
    return {
        "schema": HYDRATION_DIAGNOSTICS_SCHEMA,
        "ok": True,
        "n_frames": n_frames,
        "pocket_cutoff_A": float(pocket_cutoff_A),
        "bridge_hbond_cutoff_A": float(bridge_hbond_cutoff_A),
        "rotational_alignment": rot_mode,
        "mean_alignment_rmsd_A": round(mean_align_rmsd, 4),
        "mean_pocket_waters": round(mean_waters, 3),
        "min_pocket_waters": min(per_frame_counts),
        "max_pocket_waters": max(per_frame_counts),
        "mean_bridging_waters": round(mean_bridging, 3),
        "n_sites_total": len(sites),
        "n_conserved_sites": len(conserved),
        "n_bridging_sites": len(bridging),
        "n_trapped_water_risks": len(trapped),
        "sites": sites[:30],
        "warnings": warnings,
    }


def _hybrid_masks(root: Path) -> tuple[_AtomMask | None, _AtomMask | None]:
    """Use hybrid atom order, since GRO atom names alone cannot identify dummy states."""
    itp = root / "common" / "hybrid" / "hybrid.itp"
    if not itp.is_file():
        itp = root / "common" / "hybrid.itp"
    if not itp.is_file():
        return None, None
    masks: tuple[_AtomMask, _AtomMask] = ([], [])
    in_atoms = False
    for raw in itp.read_text(encoding="utf-8").splitlines():
        line = raw.split(";", 1)[0].strip()
        if line.startswith("["):
            in_atoms = line.strip("[] ").lower() == "atoms"
        elif in_atoms and line:
            cols = line.split()
            if len(cols) not in (8, 11) or int(cols[0]) != len(masks[0]) + 1:
                raise ValueError(f"Invalid hybrid [ atoms ] row in {itp}")
            for mask, atom_type in zip(masks, (cols[1], cols[8] if len(cols) == 11 else cols[1])):
                mask.append((cols[4], not atom_type.upper().startswith("DUM")))
    if not masks[0]:
        raise ValueError(f"No hybrid [ atoms ] in {itp}")
    return masks


def analyze_fep_edge_hydration(
    edge_dir: str | Path,
    *,
    repeat: int = 1,
    pocket_cutoff_A: float = 6.0,
    displacement_alert_delta: float = 1.5,
) -> dict[str, Any]:
    """Compare water counts at the two bound endpoints of exactly one repeat.

    Independent lambda windows cannot establish water residence, exchange or hysteresis.
    Compare comparable trajectories if both exist, otherwise use paired endpoint snapshots.
    """
    from ...physics_readout import _fep_endpoints

    ed = Path(edge_dir).expanduser().resolve()
    root = ed / "GMX_PROLIG_FEP" if (ed / "GMX_PROLIG_FEP").is_dir() else ed
    warnings: list[str] = []
    result = {
        "schema": FEP_HYDRATION_AUDIT_SCHEMA,
        "ok": False,
        "fep_dir": str(root),
        "repeat": repeat,
        "hrex_or_gcmc_recommended": False,
        "warnings": warnings,
    }
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        return {**result, "error": "invalid_repeat"}
    if any(not math.isfinite(x) or x <= 0 for x in (pocket_cutoff_A, displacement_alert_delta)):
        return {**result, "error": "invalid_hydration_threshold"}
    bound = root / "bound"
    leg = bound / f"repeat{repeat}"
    if repeat == 1 and not leg.is_dir() and any(bound.glob("window_*")):
        leg = bound
    if not leg.is_dir():
        return {**result, "error": "bound_repeat_missing"}

    try:
        endpoints = _fep_endpoints(leg)
        last = int(endpoints[-1].parent.name.split("_")[-1])
        # A partial export can omit both a production folder and its MDP. A patched
        # schedule takes precedence over the original scaffold's window count.
        mdps = list((leg / "mdps").glob("prod_*.mdp"))
        if mdps:
            for mdp in mdps:
                for line in mdp.read_text(encoding="utf-8").splitlines():
                    key, _, values = line.split(";", 1)[0].partition("=")
                    if key.strip().lower().replace("_", "-") in {"fep-lambdas", "coul-lambdas", "vdw-lambdas"}:
                        if values.strip() and len(values.split()) != last + 1:
                            raise ValueError(f"Missing or inconsistent lambda endpoint in {mdp}")
        elif (root / "fep_scaffold.json").is_file():
            scaffold = json.loads((root / "fep_scaffold.json").read_text())
            if not isinstance(scaffold, dict) or scaffold.get("lambda_windows", last + 1) != last + 1:
                raise ValueError("Missing or inconsistent scaffold endpoint")
        if not all(p.is_file() for p in endpoints) or endpoints[0].samefile(endpoints[1]):
            raise ValueError("Both distinct planned endpoint prod.gro files are required")
        masks = _hybrid_masks(root)
        if masks[0] is None:
            if (leg / "topol.top").is_file() or (root / "common" / "hybrid").is_dir():
                raise ValueError("Missing declared hybrid topology")
            warnings.append("NO_HYBRID_TOPOLOGY_DUMMY_STATUS_UNVERIFIED")
        snapshots = []
        for path, mask in zip(endpoints, masks):
            frames = parse_gro_hydration_frames(path, ligand_mask=mask)
            if (len(frames) != 1 or not frames[0]["ligand_heavy_A"] or not frames[0]["box_A"]
                    or not frames[0]["water_oxygens_A"]):
                raise ValueError(f"Invalid periodic ligand-water endpoint: {path}")
            snapshots.append(frames)
    except (OSError, ValueError, OverflowError) as exc:
        return {**result, "error": "invalid_bound_endpoints", "detail": str(exc)}

    modes = "endpoint_gro_snapshot"
    data = snapshots
    trajectories = [p.with_name("prod.xtc") for p in endpoints]
    if all(p.is_file() and p.stat().st_size for p in trajectories):
        try:
            sampled = [
                parse_xtc_hydration_frames(gro, xtc, ligand_mask=mask, pocket_cutoff_A=pocket_cutoff_A)
                for gro, xtc, mask in zip(endpoints, trajectories, masks)
            ]
            if not all(len(frames) >= 2 for frames in sampled):
                raise ValueError("Insufficient endpoint trajectory frames")
            data = sampled
            modes = "xtc_trajectory"
        except (ImportError, OSError, ValueError, RuntimeError, EOFError) as exc:
            warnings.append(f"TRAJECTORY_FALLBACK_TO_PAIRED_SNAPSHOTS({type(exc).__name__})")
    elif any(p.is_file() for p in trajectories):
        warnings.append("UNPAIRED_TRAJECTORY_USING_BOTH_SNAPSHOTS")

    a, b = (
        analyze_pocket_water_hydration(frames, pocket_cutoff_A=pocket_cutoff_A, align_rotations=False)
        for frames in data
    )
    wa, wb = a["mean_pocket_waters"], b["mean_pocket_waters"]
    ba, bb = a["mean_bridging_waters"], b["mean_bridging_waters"]
    delta = round(wb - wa, 3)
    displacement = abs(delta) >= displacement_alert_delta
    bridging_change = abs(bb - ba) >= 1.0
    if displacement:
        warnings.append(f"POCKET_WATER_COUNT_SHIFT(state_a={wa:.1f},state_b={wb:.1f},delta={delta:+.1f})")
    if bridging_change:
        warnings.append(f"BRIDGING_WATER_REORGANIZATION(state_a={ba:.1f},state_b={bb:.1f})")
    return {
        **result,
        "ok": True,
        "endpoint_source_mode": modes,
        "endpoint_windows": [p.parent.name for p in endpoints],
        "endpoint_frames": [len(frames) for frames in data],
        "dummy_status_verified": masks[0] is not None,
        "endpoint_ligand_heavy_atoms": [len(frames[0]["ligand_heavy_A"]) for frames in data],
        "endpoint_dummy_atoms_excluded": [
            sum(not active for _, active in mask) if mask is not None else None for mask in masks
        ],
        "n_windows_inspected": 2,
        "state_a_pocket_waters": wa,
        "state_b_pocket_waters": wb,
        "delta_pocket_waters": delta,
        "state_a_bridging_waters": ba,
        "state_b_bridging_waters": bb,
        "n_conserved_ladder_sites": None,
        "n_bridging_ladder_sites": None,
        "n_trapped_water_risks": None,
        "water_displacement_detected": displacement,
        "hrex_or_gcmc_recommended": displacement or bridging_change,
        "ladder_diagnostics": {"ok": False, "reason": "independent_lambda_windows"},
    }
