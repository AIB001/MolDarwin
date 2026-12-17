"""``md-pocket`` -- Pure-Python 3D receptor pocket cavity & exit-vector analyzer.

Subcommands:
  - ``cavity``: 3D sterically accessible pocket grid analysis identifying 6
    complementary pharmacophore hotspot classes (HBD, HBA, hydrophobic,
    aromatic, charged/salt-bridge, metal coordination) with steric clearance
    and spatial non-maximum deduplication (``--min-sep``).
  - ``vectors``: holo-ligand exit vectors, unobstructed growth rays, and
    hemispherical solvent exposure inside a receptor PDB/mmCIF.
"""

from __future__ import annotations

import argparse
import difflib
import math
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

from ._common import (
    AA3_TO_1,
    COFACTOR_RESNAMES,
    METAL_ELEMENTS,
    PROTEIN_AROMATIC_RINGS,
    SOLVENT_RESNAMES,
    STANDARD_VALENCE,
    AtomRecord,
    SpatialGrid,
    Vec3,
    build_adjacency,
    emit_json,
    fit_plane,
    infer_bonds_by_distance,
    kabsch_align,
    mat3_vec,
    parse_ligand_file,
    parse_structure,
    parse_xyz_csv,
    unique_preserve,
    v_add,
    v_centroid,
    v_dist,
    v_dot,
    v_norm,
    v_scale,
    v_sub,
    v_unit,
)

_HYDROPHOBIC_RES = frozenset({"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "TYR", "CYS"})
_ANION_ATOMS = frozenset({("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")})
_CATION_ATOMS = frozenset(
    {
        ("LYS", "NZ"),
        ("ARG", "NH1"),
        ("ARG", "NH2"),
        ("ARG", "NE"),
        ("HIP", "ND1"),
        ("HIP", "NE2"),
    }
)
_SC_HBD = frozenset(
    {
        ("SER", "OG"),
        ("THR", "OG1"),
        ("TYR", "OH"),
        ("TRP", "NE1"),
        ("ASN", "ND2"),
        ("GLN", "NE2"),
        ("HIS", "ND1"),
        ("HIS", "NE2"),
        ("HID", "ND1"),
        ("HIE", "NE2"),
        ("HIP", "ND1"),
        ("HIP", "NE2"),
        ("LYS", "NZ"),
        ("ARG", "NE"),
        ("ARG", "NH1"),
        ("ARG", "NH2"),
        ("CYS", "SG"),
    }
)
_SC_HBA = frozenset(
    {
        ("SER", "OG"),
        ("THR", "OG1"),
        ("TYR", "OH"),
        ("ASN", "OD1"),
        ("GLN", "OE1"),
        ("ASP", "OD1"),
        ("ASP", "OD2"),
        ("GLU", "OE1"),
        ("GLU", "OE2"),
        ("HIS", "ND1"),
        ("HIS", "NE2"),
        ("HID", "NE2"),
        ("HIE", "ND1"),
        ("CYS", "SG"),
        ("MET", "SD"),
    }
)

# 26-direction uniform unit sphere probe directions for solvent exposure
_UNIT_SPHERE_26: tuple[Vec3, ...] = tuple(
    (dx / math.sqrt(dx * dx + dy * dy + dz * dz), dy / math.sqrt(dx * dx + dy * dy + dz * dz), dz / math.sqrt(dx * dx + dy * dy + dz * dz))
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if not (dx == 0 and dy == 0 and dz == 0)
)

# 13 antipodal axis unit vectors for LIGSITE protein-solvent-protein (PSP) concavity
_AXIS_PAIRS_13: tuple[Vec3, ...] = tuple(
    (dx / math.sqrt(dx * dx + dy * dy + dz * dz), dy / math.sqrt(dx * dx + dy * dy + dz * dz), dz / math.sqrt(dx * dx + dy * dy + dz * dz))
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx > 0) or (dx == 0 and dy > 0) or (dx == 0 and dy == 0 and dz > 0)
)

_METAL_COORD_ATOMS = frozenset(
    {
        ("HIS", "NE2"),
        ("HIS", "ND1"),
        ("HID", "NE2"),
        ("HIE", "ND1"),
        ("ASP", "OD1"),
        ("ASP", "OD2"),
        ("GLU", "OE1"),
        ("GLU", "OE2"),
        ("CYS", "SG"),
    }
)


def _count_psp_events(pt: Vec3, prot_grid: SpatialGrid, *, ray_max: float = 9.5, tube_r: float = 2.4) -> int:
    """Count LIGSITE protein-solvent-protein (PSP) enclosed antipodal axes (0..13)."""
    hits = prot_grid.query_radius(pt, ray_max)
    if len(hits) < 2:
        return 0
    px, py, pz = pt
    tube_r2 = tube_r * tube_r
    coords = prot_grid.coords
    vecs = []
    for idx, _ in hits:
        ax, ay, az = coords[idx]
        vx, vy, vz = ax - px, ay - py, az - pz
        vecs.append((vx, vy, vz, vx * vx + vy * vy + vz * vz))

    psp = 0
    for ux, uy, uz in _AXIS_PAIRS_13:
        pos_hit = False
        neg_hit = False
        for vx, vy, vz, d2 in vecs:
            proj = vx * ux + vy * uy + vz * uz
            if proj > 1.5:
                if not pos_hit and (d2 - proj * proj) <= tube_r2:
                    pos_hit = True
            elif proj < -1.5:
                if not neg_hit and (d2 - proj * proj) <= tube_r2:
                    neg_hit = True
            if pos_hit and neg_hit:
                psp += 1
                break
    return psp


def _infer_unmodeled_metal_sites(
    protein: list[AtomRecord],
    prot_grid: SpatialGrid,
    center: Vec3,
    search_r: float,
) -> list[dict[str, Any]]:
    """Detect likely stripped catalytic metal-coordination triads (HIS/ASP/GLU/CYS)."""
    coord_atoms = [
        a
        for a in protein
        if (a.resname, a.name) in _METAL_COORD_ATOMS and v_dist(a.xyz, center) <= search_r + 3.0
    ]
    if len(coord_atoms) < 3:
        return []

    found: list[dict[str, Any]] = []
    used_centers: list[Vec3] = []
    for i, a in enumerate(coord_atoms):
        # Collect closest coordinating atom per distinct neighbor residue within 4.0 A
        cluster_by_res: dict[str, tuple[float, AtomRecord]] = {a.res_id: (0.0, a)}
        for j, b in enumerate(coord_atoms):
            if i == j or b.res_id == a.res_id:
                continue
            d_ab = v_dist(a.xyz, b.xyz)
            if d_ab <= 4.0:
                prev = cluster_by_res.get(b.res_id)
                if prev is None or d_ab < prev[0]:
                    cluster_by_res[b.res_id] = (d_ab, b)
        if len(cluster_by_res) < 3:
            continue
        chosen = sorted(cluster_by_res.values(), key=lambda item: item[0])[:3]
        atoms_3 = [at for _, at in chosen]
        # Require at least one HIS or CYS and all 3 pairwise distances <= 4.2 A
        if not any(at.resname in ("HIS", "HID", "HIE", "CYS") for at in atoms_3):
            continue
        if (
            v_dist(atoms_3[0].xyz, atoms_3[1].xyz) > 4.2
            or v_dist(atoms_3[0].xyz, atoms_3[2].xyz) > 4.2
            or v_dist(atoms_3[1].xyz, atoms_3[2].xyz) > 4.2
        ):
            continue
        pts = [at.xyz for at in atoms_3]
        c0 = v_centroid(pts)
        # Check tetrahedral apex offset along plane normal toward pocket-facing side
        _, normal, _ = fit_plane(pts)
        cand_ctrs = [
            c0,
            v_add(c0, v_scale(normal, 0.75)),
            v_add(c0, v_scale(normal, -0.75)),
        ]
        best_ctr: Vec3 | None = None
        best_clr = -1.0
        best_dists: list[float] = []
        for cand in cand_ctrs:
            dists = [v_dist(cand, p) for p in pts]
            if not all(1.75 <= d <= 2.55 for d in dists):
                continue
            clr, _ = prot_grid.min_distance(cand, 2.5)
            if clr >= 1.65 and clr > best_clr:
                best_clr = clr
                best_ctr = cand
                best_dists = dists
        if best_ctr is None:
            continue
        if any(v_dist(best_ctr, prev) < 3.5 for prev in used_centers):
            continue
        used_centers.append(best_ctr)
        found.append(
            {
                "xyz": [round(c, 3) for c in best_ctr],
                "coordinating_residues": sorted(at.res_id for at in atoms_3),
                "mean_coord_distance_A": round(sum(best_dists) / len(best_dists), 3),
                "note": "Likely stripped catalytic metal site; ligand coordinating atom sits ~2.0-2.2 A offset into pocket.",
            }
        )
    return found


def _gaussian_band(d: float, ideal: float, sigma: float, low: float, high: float) -> float:
    if d < low or d > high:
        return 0.0
    z = (d - ideal) / sigma
    return math.exp(-0.5 * z * z)


def _extract_receptor_features(atoms: list[AtomRecord]) -> dict[str, Any]:
    """Partition receptor atoms and precompute pharmacophore feature sites."""
    protein: list[AtomRecord] = []
    metals: list[AtomRecord] = []
    cofactors: list[AtomRecord] = []
    het_ligands: list[AtomRecord] = []
    res_atoms: dict[tuple[str, int, str], dict[str, Vec3]] = defaultdict(dict)

    for a in atoms:
        if a.is_hydrogen or a.resname in SOLVENT_RESNAMES:
            continue
        if a.is_hetatm and (a.element in METAL_ELEMENTS or a.resname in METAL_ELEMENTS):
            metals.append(a)
        elif a.is_hetatm and a.resname in COFACTOR_RESNAMES:
            cofactors.append(a)
            protein.append(a)
        elif not a.is_hetatm:
            protein.append(a)
            res_atoms[(a.chain, a.resseq, a.resname)][a.name] = a.xyz
        else:
            het_ligands.append(a)

    # Aromatic rings (exact centroid + plane normal via 3x3 Jacobi eigensolver)
    aromatic_rings: list[dict[str, Any]] = []
    for (chain, resseq, resname), amap in res_atoms.items():
        ring_defs = PROTEIN_AROMATIC_RINGS.get(resname)
        if not ring_defs:
            continue
        for ring_names in ring_defs:
            pts = [amap[an] for an in ring_names if an in amap]
            if len(pts) >= 5:
                ctr, normal, _ = fit_plane(pts)
                aromatic_rings.append(
                    {
                        "res_id": f"{chain}:{resname}{resseq}",
                        "resname": resname,
                        "center": ctr,
                        "normal": normal,
                    }
                )

    hbd_sites: list[dict[str, Any]] = []  # receptor HBD -> ligand HBA hotspot
    hba_sites: list[dict[str, Any]] = []  # receptor HBA -> ligand HBD hotspot
    cation_sites: list[dict[str, Any]] = []  # receptor cation -> ligand anion salt-bridge
    anion_sites: list[dict[str, Any]] = []  # receptor anion -> ligand cation salt-bridge
    hydrophobic_atoms: list[AtomRecord] = []

    for a in protein:
        rn, an, elem = a.resname, a.name, a.element
        amap = res_atoms.get((a.chain, a.resseq, rn), {})
        direction: Vec3 | None = None
        if an == "O" and "C" in amap:
            direction = v_unit(v_sub(a.xyz, amap["C"]))
        elif an == "N" and rn != "PRO" and "CA" in amap:
            direction = v_unit(v_sub(a.xyz, amap["CA"]))
        elif "CB" in amap and an not in ("N", "CA", "C", "O", "CB"):
            direction = v_unit(v_sub(a.xyz, amap["CB"]))

        site = {"atom": a, "xyz": a.xyz, "dir": direction, "res_id": a.res_id}
        if (rn, an) in _ANION_ATOMS:
            anion_sites.append(site)
            hba_sites.append(site)
        elif (rn, an) in _CATION_ATOMS:
            cation_sites.append(site)
            hbd_sites.append(site)
        else:
            if an in ("O", "OXT") or (rn, an) in _SC_HBA:
                hba_sites.append(site)
            if (an == "N" and rn != "PRO") or (rn, an) in _SC_HBD:
                hbd_sites.append(site)

        if (elem == "C" and an not in ("C", "CA") and rn in _HYDROPHOBIC_RES) or (
            elem == "S" and rn in ("MET", "CYS")
        ):
            hydrophobic_atoms.append(a)

    # Annotate intramolecular salt-bridged charged sidechains (neutralized pairs <= 3.8 A)
    if anion_sites and cation_sites:
        all_cat_grid = SpatialGrid([s["xyz"] for s in cation_sites], cell_size=4.0)
        all_ani_grid = SpatialGrid([s["xyz"] for s in anion_sites], cell_size=4.0)
        for s in anion_sites:
            partner = any(
                cation_sites[ci]["res_id"] != s["res_id"]
                for ci, _ in all_cat_grid.query_radius(s["xyz"], 3.8)
            )
            s["intramolecular_salt_bridged"] = partner
        for s in cation_sites:
            partner = any(
                anion_sites[ai]["res_id"] != s["res_id"]
                for ai, _ in all_ani_grid.query_radius(s["xyz"], 3.8)
            )
            s["intramolecular_salt_bridged"] = partner
    else:
        for s in anion_sites:
            s["intramolecular_salt_bridged"] = False
        for s in cation_sites:
            s["intramolecular_salt_bridged"] = False

    return {
        "protein": protein,
        "metals": metals,
        "cofactors": cofactors,
        "het_ligands": het_ligands,
        "aromatic_rings": aromatic_rings,
        "hbd_sites": hbd_sites,
        "hba_sites": hba_sites,
        "cation_sites": cation_sites,
        "anion_sites": anion_sites,
        "hydrophobic_atoms": hydrophobic_atoms,
    }


def _deduplicate_hotspots(
    candidates: list[dict[str, Any]],
    *,
    min_sep: float,
    limit: int,
    refine_radius: float = 0.0,
    prot_grid: SpatialGrid | None = None,
) -> list[dict[str, Any]]:
    """Greedy spatial NMS with optional sub-grid score-weighted centroid refinement."""
    ordered = sorted(candidates, key=lambda item: (-item["score"], item["xyz"]))
    selected: list[dict[str, Any]] = []
    min_sep_sq = min_sep * min_sep
    ref_r2 = refine_radius * refine_radius if refine_radius > 0.0 else 0.0

    for cand in ordered:
        cx, cy, cz = cand["xyz"]
        too_close = False
        for kept in selected:
            kx, ky, kz = kept["xyz"]
            dx, dy, dz = cx - kx, cy - ky, cz - kz
            if dx * dx + dy * dy + dz * dz < min_sep_sq:
                kept["cluster_size"] += 1
                too_close = True
                break
        if too_close:
            continue

        entry = dict(cand)
        entry["cluster_size"] = 1

        # Sub-grid continuous centroid refinement over same-type local peak neighborhood
        if ref_r2 > 0.0:
            peak_score = float(cand["score"])
            ctype = cand.get("type")
            score_floor = 0.65 * peak_score
            w_sum = 0.0
            rx = ry = rz = 0.0
            for nb in ordered:
                if nb.get("type") != ctype:
                    continue
                nscore = float(nb["score"])
                if nscore < score_floor:
                    break
                nx, ny, nz = nb["xyz"]
                dx, dy, dz = nx - cx, ny - cy, nz - cz
                if dx * dx + dy * dy + dz * dz <= ref_r2:
                    w = nscore * nscore
                    w_sum += w
                    rx += w * nx
                    ry += w * ny
                    rz += w * nz
            if w_sum > 0.0:
                cand_xyz: Vec3 = (rx / w_sum, ry / w_sum, rz / w_sum)
                # Keep refined coordinate only if sterically clear and still >= min_sep from kept hotspots
                sep_ok = all(
                    v_dist(cand_xyz, kept["xyz"]) >= min_sep - 1e-6 for kept in selected
                )
                clear_ok = True
                if prot_grid is not None:
                    min_clr = 1.75 if ctype == "metal_coordination" else 2.0
                    d_clr, _ = prot_grid.min_distance(cand_xyz, min_clr + 0.2)
                    clear_ok = d_clr >= min_clr
                if sep_ok and clear_ok:
                    entry["xyz"] = cand_xyz

        selected.append(entry)
        if len(selected) >= limit:
            break

    # Format coordinates cleanly for deterministic JSON
    formatted: list[dict[str, Any]] = []
    for item in selected:
        out = dict(item)
        out["xyz"] = [round(c, 3) for c in item["xyz"]]
        out["score"] = round(float(item["score"]), 4)
        out["steric_clearance_A"] = round(float(item["steric_clearance_A"]), 3)
        formatted.append(out)
    return formatted


def _filter_connected_cavity_voxels(
    raw_cavity: list[tuple[tuple[int, int, int], Vec3, float, int, float]],
    center: Vec3,
    *,
    step: float,
    center_source: str,
) -> tuple[list[tuple[Vec3, float, int, float]], int, int]:
    """Keep only 26-connected cavity component(s) anchored to the pocket center.

    Eliminates disconnected buried protein-core packing voids that are separated
    from the true binding pocket by steric protein walls.
    """
    if not raw_cavity:
        return [], 0, 0

    voxel_to_idx = {item[0]: idx for idx, item in enumerate(raw_cavity)}
    visited: set[int] = set()
    components: list[list[int]] = []
    neighbors_26 = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    for start_idx in range(len(raw_cavity)):
        if start_idx in visited:
            continue
        comp: list[int] = []
        queue: deque[int] = deque([start_idx])
        visited.add(start_idx)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            ix, iy, iz = raw_cavity[cur][0]
            for dx, dy, dz in neighbors_26:
                nb = voxel_to_idx.get((ix + dx, iy + dy, iz + dz))
                if nb is not None and nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
        components.append(comp)

    if len(components) == 1:
        kept = [(pt, min_d, b8, md) for _, pt, min_d, b8, md in raw_cavity]
        return kept, 1, 0

    if center_source == "protein_centroid":
        chosen_comps = [max(components, key=lambda c: (len(c), -min(v_dist(raw_cavity[i][1], center) for i in c)))]
    else:
        seed_r = max(3.5, 2.5 * step)
        near_comps: list[list[int]] = []
        for comp in components:
            min_cd = min(v_dist(raw_cavity[i][1], center) for i in comp)
            if min_cd <= seed_r:
                near_comps.append(comp)
        if near_comps:
            has_substantial = any(len(c) >= 4 for c in near_comps)
            chosen_comps = [
                c
                for c in near_comps
                if (not has_substantial)
                or len(c) >= 4
                or any(1.80 <= raw_cavity[i][4] <= 2.75 for i in c)
            ]
            if not chosen_comps:
                chosen_comps = near_comps
        else:
            chosen_comps = [
                min(
                    components,
                    key=lambda c: (min(v_dist(raw_cavity[i][1], center) for i in c), -len(c)),
                )
            ]

    kept_indices = {i for comp in chosen_comps for i in comp}
    kept = [
        (pt, min_d, b8, md)
        for idx, (_, pt, min_d, b8, md) in enumerate(raw_cavity)
        if idx in kept_indices
    ]
    discarded = len(raw_cavity) - len(kept)
    return kept, len(components), discarded


def analyze_pocket_cavity(
    pdb_path: str | Path,
    *,
    center: Vec3 | None = None,
    ligand_path: str | Path | None = None,
    residues: list[str] | None = None,
    radius: float = 10.0,
    padding: float = 4.0,
    spacing: float = 1.0,
    min_sep: float = 2.5,
    global_min_sep: float | None = None,
    connected_only: bool = True,
    top_per_type: int = 4,
    top_global: int = 12,
) -> dict[str, Any]:
    """Compute accessible 3D pocket cavity and 6-class pharmacophore hotspots."""
    path = Path(pdb_path).resolve()
    raw_atoms = parse_structure(path)
    feat = _extract_receptor_features(raw_atoms)
    protein: list[AtomRecord] = feat["protein"]
    metals: list[AtomRecord] = feat["metals"]
    if not protein:
        raise ValueError(f"No receptor heavy atoms parsed from {path}")

    # Resolve search box / center
    box_min: Vec3 | None = None
    box_max: Vec3 | None = None
    center_source = "explicit"
    if center is not None:
        ctr = center
    elif ligand_path is not None:
        lig = parse_ligand_file(ligand_path)
        lig_pts = [a.xyz for a in lig.heavy_atoms()]
        if not lig_pts:
            raise ValueError(f"No ligand heavy atoms found in {ligand_path}")
        ctr = v_centroid(lig_pts)
        box_min = (
            min(p[0] for p in lig_pts) - padding,
            min(p[1] for p in lig_pts) - padding,
            min(p[2] for p in lig_pts) - padding,
        )
        box_max = (
            max(p[0] for p in lig_pts) + padding,
            max(p[1] for p in lig_pts) + padding,
            max(p[2] for p in lig_pts) + padding,
        )
        center_source = f"ligand:{Path(ligand_path).name}"
    elif residues:
        wanted: set[tuple[str | None, int]] = set()
        for tok in residues:
            if ":" in tok:
                ch, num = tok.split(":", 1)
                wanted.add((ch.strip(), int("".join(c for c in num if c.isdigit() or c == "-"))))
            else:
                wanted.add((None, int("".join(c for c in tok if c.isdigit() or c == "-"))))
        sel_pts = [
            a.xyz
            for a in protein
            if (a.chain, a.resseq) in wanted or (None, a.resseq) in wanted
        ]
        if not sel_pts:
            raise ValueError(f"None of the specified residues {residues} were found in {path}")
        ctr = v_centroid(sel_pts)
        center_source = "residues"
    elif feat["het_ligands"]:
        ctr = v_centroid([a.xyz for a in feat["het_ligands"]])
        center_source = "embedded_hetatm"
    else:
        ctr = v_centroid([a.xyz for a in protein])
        center_source = "protein_centroid"

    # Build local receptor atom set within search extent + 10 A
    if box_min is not None and box_max is not None:
        search_r = max(v_dist(ctr, box_min), v_dist(ctr, box_max))
    else:
        search_r = radius

    local_protein = [a for a in protein if v_dist(a.xyz, ctr) <= search_r + 10.0]
    if not local_protein:
        return {
            "ok": False,
            "error": "NO_RECEPTOR_ATOMS_IN_REGION",
            "detail": f"No receptor atoms within {search_r + 10.0:.1f} A of center {list(ctr)}",
        }

    prot_grid = SpatialGrid([a.xyz for a in local_protein], cell_size=4.5)
    inferred_metals = (
        _infer_unmodeled_metal_sites(local_protein, prot_grid, ctr, search_r)
        if not metals
        else []
    )
    all_metal_records: list[AtomRecord] = list(metals)
    for idx_im, im in enumerate(inferred_metals, start=1):
        im_xyz = im["xyz"]
        all_metal_records.append(
            AtomRecord(
                serial=90000 + idx_im,
                name="ZN",
                resname="IMET",
                chain="M",
                resseq=idx_im,
                element="ZN",
                xyz=(float(im_xyz[0]), float(im_xyz[1]), float(im_xyz[2])),
                is_hetatm=True,
            )
        )
    metal_grid = SpatialGrid([m.xyz for m in all_metal_records], cell_size=4.0) if all_metal_records else None

    # Build feature-specific spatial grids (restricted to local region)
    local_r = search_r + 8.0
    hbd_local = [s for s in feat["hbd_sites"] if v_dist(s["xyz"], ctr) <= local_r]
    hba_local = [s for s in feat["hba_sites"] if v_dist(s["xyz"], ctr) <= local_r]
    hydro_local = [a for a in feat["hydrophobic_atoms"] if v_dist(a.xyz, ctr) <= local_r]
    arom_local = [r for r in feat["aromatic_rings"] if v_dist(r["center"], ctr) <= local_r]
    cat_local = [s for s in feat["cation_sites"] if v_dist(s["xyz"], ctr) <= local_r]
    ani_local = [s for s in feat["anion_sites"] if v_dist(s["xyz"], ctr) <= local_r]

    hbd_grid = SpatialGrid([s["xyz"] for s in hbd_local], cell_size=4.0)
    hba_grid = SpatialGrid([s["xyz"] for s in hba_local], cell_size=4.0)
    hydro_grid = SpatialGrid([a.xyz for a in hydro_local], cell_size=4.5)
    arom_grid = SpatialGrid([r["center"] for r in arom_local], cell_size=5.5)
    cat_grid = SpatialGrid([s["xyz"] for s in cat_local], cell_size=4.5)
    ani_grid = SpatialGrid([s["xyz"] for s in ani_local], cell_size=4.5)

    # Generate 3D grid points with integer lattice coordinates for 26-neighbor BFS
    step = max(float(spacing), 0.4)
    grid_points: list[tuple[tuple[int, int, int], Vec3]] = []
    if box_min is not None and box_max is not None:
        nx = int(math.floor((box_max[0] - box_min[0]) / step)) + 1
        ny = int(math.floor((box_max[1] - box_min[1]) / step)) + 1
        nz = int(math.floor((box_max[2] - box_min[2]) / step)) + 1
        for ix in range(nx):
            x = box_min[0] + ix * step
            for iy in range(ny):
                y = box_min[1] + iy * step
                for iz in range(nz):
                    z = box_min[2] + iz * step
                    grid_points.append(((ix, iy, iz), (x, y, z)))
    else:
        n_half = int(math.floor(radius / step))
        r2 = radius * radius + 1e-9
        for ix in range(-n_half, n_half + 1):
            dx = ix * step
            for iy in range(-n_half, n_half + 1):
                dy = iy * step
                if dx * dx + dy * dy > r2:
                    continue
                for iz in range(-n_half, n_half + 1):
                    dz = iz * step
                    if dx * dx + dy * dy <= r2 - dz * dz:
                        grid_points.append(((ix, iy, iz), (ctr[0] + dx, ctr[1] + dy, ctr[2] + dz)))

    # Filter cavity grid points for steric clearance + LIGSITE PSP concavity
    large_receptor = len(protein) >= 60
    steric_candidates: list[tuple[tuple[int, int, int], Vec3, float, int, float, int]] = []
    for ijk, pt in grid_points:
        min_d, _ = prot_grid.min_distance(pt, 5.6)
        metal_d = metal_grid.min_distance(pt, 3.2)[0] if metal_grid is not None else float("inf")
        # Exclude voxels colliding directly with an explicit or inferred catalytic metal ion
        if metal_d < 1.75:
            continue
        near_metal = 1.80 <= metal_d <= 2.75
        if near_metal:
            if min_d < 1.85:
                continue
        else:
            if min_d < 2.2 or min_d > 5.5:
                continue
        buried_8 = prot_grid.count_within(pt, 8.0)
        if large_receptor and not near_metal:
            buried_10 = prot_grid.count_within(pt, 10.0)
            if buried_10 < 10:
                continue
        psp = _count_psp_events(pt, prot_grid) if large_receptor else 0
        steric_candidates.append((ijk, pt, min_d, buried_8, metal_d, psp))

    # Reject exterior convex/flat solvent halos using LIGSITE PSP concavity (adaptively relaxing on shallow sites)
    psp_min_used = 0
    if large_receptor and steric_candidates:
        raw_cavity: list[tuple[tuple[int, int, int], Vec3, float, int, float]] = []
        for thresh in (3, 2, 1, 0):
            filtered = [
                (ijk, pt, min_d, b8, md)
                for ijk, pt, min_d, b8, md, psp in steric_candidates
                if psp >= thresh or (1.80 <= md <= 2.75)
            ]
            if len(filtered) >= 15 or thresh == 0:
                raw_cavity = filtered
                psp_min_used = thresh
                break
    else:
        raw_cavity = [(ijk, pt, min_d, b8, md) for ijk, pt, min_d, b8, md, _ in steric_candidates]

    psp_lookup = {pt: psp for _, pt, _, _, _, psp in steric_candidates}

    if connected_only:
        cavity_pts, comp_count, discarded_pts = _filter_connected_cavity_voxels(
            raw_cavity,
            ctr,
            step=step,
            center_source=center_source,
        )
    else:
        cavity_pts = [(pt, min_d, b8, md) for _, pt, min_d, b8, md in raw_cavity]
        comp_count = 1 if cavity_pts else 0
        discarded_pts = 0

    # Score complementary pharmacophore fields at every accessible cavity point
    raw_by_type: dict[str, list[dict[str, Any]]] = {
        "HBD": [],
        "HBA": [],
        "hydrophobic": [],
        "aromatic": [],
        "charged": [],
        "metal_coordination": [],
    }

    # Build cavity spatial grid to weight local pocket openness (demotes narrow 1-2 voxel side-cracks)
    cav_grid = SpatialGrid([c[0] for c in cavity_pts], cell_size=3.5) if cavity_pts else None
    voxel_vol = step ** 3
    cav_core_pts = [c[0] for c in cavity_pts if v_dist(c[0], ctr) <= 7.5]
    cav_core_centroid = v_centroid(cav_core_pts) if cav_core_pts else (v_centroid([c[0] for c in cavity_pts]) if cavity_pts else ctr)

    apply_radial_weight = center_source != "protein_centroid"
    for pt, min_d, buried_8, metal_d in cavity_pts:
        psp_val = psp_lookup.get(pt, 0)
        burial_factor = (1.0 + 0.03 * psp_val) if large_receptor else (1.0 + 0.01 * min(buried_8, 30))
        if apply_radial_weight:
            dist_ctr = v_dist(pt, ctr)
            radial_factor = 1.0 / (1.0 + 0.08 * max(0.0, dist_ctr - 4.0))
        else:
            radial_factor = 1.0
        if large_receptor and cav_grid is not None and not (1.80 <= metal_d <= 2.75):
            open_cnt = cav_grid.count_within(pt, 3.5)
            open_vol = open_cnt * voxel_vol
            open_factor = min(1.0, (max(open_vol, 1.0) / 60.0) ** 0.35)
        else:
            open_factor = 1.0
        spatial_weight = burial_factor * radial_factor * open_factor

        # 1. Ligand HBD hotspot (complementary to receptor HBA sites; per-residue capped to avoid multi-atom inflation)
        hba_hits = hba_grid.query_radius(pt, 3.6)
        if hba_hits:
            per_res_hba: dict[str, list[float]] = defaultdict(list)
            for idx, d in hba_hits:
                w = _gaussian_band(d, 2.9, 0.35, 2.35, 3.55)
                if w <= 0.0:
                    continue
                site = hba_local[idx]
                dir_bonus = 1.0
                if site["dir"] is not None:
                    u = v_unit(v_sub(pt, site["xyz"]))
                    if u is not None:
                        cos_a = v_dot(u, site["dir"])
                        dir_bonus = 0.65 + 0.55 * max(0.0, cos_a)
                per_res_hba[site["res_id"]].append(w * dir_bonus)
            score = 0.0
            ranked_res: list[tuple[float, str]] = []
            for rid, vals in per_res_hba.items():
                vals.sort(reverse=True)
                contrib = vals[0] + (0.35 * vals[1] if len(vals) > 1 else 0.0)
                score += contrib
                ranked_res.append((contrib, rid))
            if score >= 0.35:
                ranked_res.sort(key=lambda kv: (-kv[0], kv[1]))
                raw_by_type["HBD"].append(
                    {
                        "type": "HBD",
                        "xyz": pt,
                        "score": score * spatial_weight,
                        "steric_clearance_A": min_d,
                        "buried_8a": buried_8,
                        "nearest_residues": [rid for _, rid in ranked_res[:4]],
                    }
                )

        # 2. Ligand HBA hotspot (complementary to receptor HBD sites; per-residue capped)
        hbd_hits = hbd_grid.query_radius(pt, 3.6)
        if hbd_hits:
            per_res_hbd: dict[str, list[float]] = defaultdict(list)
            for idx, d in hbd_hits:
                w = _gaussian_band(d, 2.9, 0.35, 2.35, 3.55)
                if w <= 0.0:
                    continue
                site = hbd_local[idx]
                dir_bonus = 1.0
                if site["dir"] is not None:
                    u = v_unit(v_sub(pt, site["xyz"]))
                    if u is not None:
                        cos_a = v_dot(u, site["dir"])
                        dir_bonus = 0.65 + 0.55 * max(0.0, cos_a)
                per_res_hbd[site["res_id"]].append(w * dir_bonus)
            score = 0.0
            ranked_res = []
            for rid, vals in per_res_hbd.items():
                vals.sort(reverse=True)
                contrib = vals[0] + (0.35 * vals[1] if len(vals) > 1 else 0.0)
                score += contrib
                ranked_res.append((contrib, rid))
            if score >= 0.35:
                ranked_res.sort(key=lambda kv: (-kv[0], kv[1]))
                raw_by_type["HBA"].append(
                    {
                        "type": "HBA",
                        "xyz": pt,
                        "score": score * spatial_weight,
                        "steric_clearance_A": min_d,
                        "buried_8a": buried_8,
                        "nearest_residues": [rid for _, rid in ranked_res[:4]],
                    }
                )

        # 3. Ligand hydrophobic hotspot (soft-saturated so dense carbon walls cannot overwhelm polar/metal anchors)
        hydro_hits = hydro_grid.query_radius(pt, 4.8)
        if hydro_hits:
            raw_hydro = 0.0
            res_list = []
            for idx, d in hydro_hits:
                w = _gaussian_band(d, 3.8, 0.55, 3.1, 4.8)
                if w > 0.0:
                    raw_hydro += w
                    res_list.append(hydro_local[idx].res_id)
            score = 1.75 * (1.0 - math.exp(-0.24 * raw_hydro))
            if score >= 0.45:
                raw_by_type["hydrophobic"].append(
                    {
                        "type": "hydrophobic",
                        "xyz": pt,
                        "score": score * spatial_weight,
                        "steric_clearance_A": min_d,
                        "buried_8a": buried_8,
                        "nearest_residues": unique_preserve(res_list)[:4],
                    }
                )

        # 4. Ligand aromatic hotspot (face-to-face pi-stacking & edge-to-face T-shaped)
        arom_hits = arom_grid.query_radius(pt, 5.4)
        if arom_hits:
            score = 0.0
            res_list = []
            modes: list[str] = []
            for idx, d in arom_hits:
                ring = arom_local[idx]
                u = v_unit(v_sub(pt, ring["center"]))
                if u is None:
                    continue
                abs_cos = abs(v_dot(u, ring["normal"]))
                # Face-to-face along normal (3.4-4.3 A, |cos| > 0.65)
                face_w = _gaussian_band(d, 3.8, 0.4, 3.2, 4.4) * (1.2 if abs_cos >= 0.65 else 0.0)
                # Edge-to-face perpendicular (4.4-5.3 A, |cos| < 0.45)
                edge_w = _gaussian_band(d, 4.8, 0.45, 4.2, 5.4) * (0.85 if abs_cos <= 0.45 else 0.0)
                w = max(face_w, edge_w)
                if w > 0.0:
                    score += w
                    res_list.append(ring["res_id"])
                    modes.append("pi_face" if face_w >= edge_w else "t_edge")
            if score >= 0.35:
                raw_by_type["aromatic"].append(
                    {
                        "type": "aromatic",
                        "xyz": pt,
                        "score": score * spatial_weight,
                        "steric_clearance_A": min_d,
                        "buried_8a": buried_8,
                        "geometry_mode": modes[0] if modes else "pi_face",
                        "nearest_residues": unique_preserve(res_list)[:4],
                    }
                )

        # 5. Ligand charged / salt-bridge hotspot (strict salt-bridge gate:
        #    requires exposed, cavity-facing, intramolecularly uncompensated Asp/Glu or Arg/Lys)
        ani_hits = ani_grid.query_radius(pt, 4.0)
        cat_hits = cat_grid.query_radius(pt, 4.0)
        cat_by_res: dict[str, float] = {}
        for idx, d in ani_hits:
            site = ani_local[idx]
            if site.get("intramolecular_salt_bridged"):
                continue
            if site["dir"] is not None:
                u = v_unit(v_sub(pt, site["xyz"]))
                if u is not None and v_dot(u, site["dir"]) < 0.15:
                    continue
            w = _gaussian_band(d, 3.1, 0.45, 2.5, 4.0)
            if w > 0.0:
                rid = site["res_id"]
                cat_by_res[rid] = max(cat_by_res.get(rid, 0.0), 1.25 * w)
        ani_by_res: dict[str, float] = {}
        for idx, d in cat_hits:
            site = cat_local[idx]
            if site.get("intramolecular_salt_bridged"):
                continue
            if site["dir"] is not None:
                u = v_unit(v_sub(pt, site["xyz"]))
                if u is not None and v_dot(u, site["dir"]) < 0.15:
                    continue
            w = _gaussian_band(d, 3.1, 0.45, 2.5, 4.0)
            if w > 0.0:
                rid = site["res_id"]
                ani_by_res[rid] = max(ani_by_res.get(rid, 0.0), 1.25 * w)
        cat_score = sum(cat_by_res.values())
        ani_score = sum(ani_by_res.values())
        cat_res = [rid for rid, _ in sorted(cat_by_res.items(), key=lambda kv: (-kv[1], kv[0]))]
        ani_res = [rid for rid, _ in sorted(ani_by_res.items(), key=lambda kv: (-kv[1], kv[0]))]
        if max(cat_score, ani_score) >= 0.45:
            if cat_score >= ani_score:
                raw_by_type["charged"].append(
                    {
                        "type": "charged",
                        "ligand_polarity": "cation",
                        "salt_bridge_verified": True,
                        "xyz": pt,
                        "score": cat_score * spatial_weight,
                        "steric_clearance_A": min_d,
                        "buried_8a": buried_8,
                        "nearest_residues": unique_preserve(cat_res)[:4],
                    }
                )
            else:
                raw_by_type["charged"].append(
                    {
                        "type": "charged",
                        "ligand_polarity": "anion",
                        "salt_bridge_verified": True,
                        "xyz": pt,
                        "score": ani_score * spatial_weight,
                        "steric_clearance_A": min_d,
                        "buried_8a": buried_8,
                        "nearest_residues": unique_preserve(ani_res)[:4],
                    }
                )

        # 6. Catalytic metal coordination hotspot
        if metal_grid is not None and metal_d <= 2.75:
            m_hits = metal_grid.query_radius(pt, 2.75)
            m_score = 0.0
            m_res: list[str] = []
            for idx, d in m_hits:
                w = _gaussian_band(d, 2.15, 0.25, 1.80, 2.75)
                if w > 0.0:
                    m_score += 2.2 * w
                    m_res.append(all_metal_records[idx].res_id)
            if m_score >= 0.4:
                raw_by_type["metal_coordination"].append(
                    {
                        "type": "metal_coordination",
                        "xyz": pt,
                        "score": m_score * spatial_weight,
                        "steric_clearance_A": min(min_d, metal_d),
                        "metal_distance_A": round(metal_d, 3),
                        "buried_8a": buried_8,
                        "nearest_residues": unique_preserve(m_res)[:4],
                    }
                )

    eff_global_sep = float(global_min_sep) if global_min_sep is not None else max(float(min_sep), 3.2)
    refine_r = max(1.5 * step, 1.4)
    hotspots_by_type = {
        cls: _deduplicate_hotspots(
            cands,
            min_sep=min_sep,
            limit=top_per_type,
            refine_radius=refine_r,
            prot_grid=prot_grid,
        )
        for cls, cands in raw_by_type.items()
    }
    all_raw = [item for cands in raw_by_type.values() for item in cands]
    hotspots_global = _deduplicate_hotspots(
        all_raw,
        min_sep=eff_global_sep,
        limit=top_global,
        refine_radius=refine_r,
        prot_grid=prot_grid,
    )

    # Identify pocket-lining residues within 4.5 A of cavity points
    lining_counts: dict[str, int] = defaultdict(int)
    for pt, _, _, _ in cavity_pts:
        for idx, _ in prot_grid.query_radius(pt, 4.5):
            lining_counts[local_protein[idx].res_id] += 1
    pocket_residues = [
        res_id for res_id, _ in sorted(lining_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:30]
    ]

    # Annotate openness, distance to center, and homologous multi-chain steric conservation
    chain_consensus = _annotate_multichain_consensus(
        protein=protein,
        pocket_residues=pocket_residues,
        center=ctr,
        search_r=search_r,
        cav_grid=cav_grid,
        voxel_vol=voxel_vol,
        hotspots_global=hotspots_global,
        hotspots_by_type=hotspots_by_type,
    )

    cav_bbox = None
    if cavity_pts:
        pts_only = [c[0] for c in cavity_pts]
        cav_bbox = {
            "min": [round(min(p[k] for p in pts_only), 3) for k in range(3)],
            "max": [round(max(p[k] for p in pts_only), 3) for k in range(3)],
        }

    exposed_ani = sorted({s["res_id"] for s in ani_local if not s.get("intramolecular_salt_bridged")})
    neutralized_ani = sorted({s["res_id"] for s in ani_local if s.get("intramolecular_salt_bridged")})
    exposed_cat = sorted({s["res_id"] for s in cat_local if not s.get("intramolecular_salt_bridged")})
    neutralized_cat = sorted({s["res_id"] for s in cat_local if s.get("intramolecular_salt_bridged")})

    return {
        "ok": True,
        "schema": "md-pocket-cavity/1",
        "pdb": str(path),
        "center_source": center_source,
        "center": [round(c, 3) for c in ctr],
        "cavity_core_centroid": [round(c, 3) for c in cav_core_centroid],
        "radius_A": round(search_r, 3),
        "spacing_A": round(step, 3),
        "min_separation_A": round(min_sep, 3),
        "global_min_separation_A": round(eff_global_sep, 3),
        "connected_cavity_only": connected_only,
        "psp_concavity_min": psp_min_used,
        "cavity_components_found": comp_count,
        "discarded_disconnected_points": discarded_pts,
        "grid_points_evaluated": len(grid_points),
        "cavity_point_count": len(cavity_pts),
        "approx_volume_A3": round(len(cavity_pts) * (step**3), 2),
        "cavity_bbox": cav_bbox,
        "chain_consensus": chain_consensus,
        "salt_bridge_gate_summary": {
            "uncompensated_receptor_anions": exposed_ani,
            "neutralized_receptor_anions": neutralized_ani,
            "uncompensated_receptor_cations": exposed_cat,
            "neutralized_receptor_cations": neutralized_cat,
        },
        "metals_detected": [
            {"res_id": m.res_id, "element": m.element, "xyz": [round(c, 3) for c in m.xyz]}
            for m in metals
            if v_dist(m.xyz, ctr) <= search_r + 5.0
        ],
        "inferred_unmodeled_metal_sites": inferred_metals,
        "pocket_residues": pocket_residues,
        "hotspot_counts": {k: len(v) for k, v in hotspots_by_type.items()},
        "hotspots_by_type": hotspots_by_type,
        "hotspots_global": hotspots_global,
    }


def _annotate_multichain_consensus(
    *,
    protein: list[AtomRecord],
    pocket_residues: list[str],
    center: Vec3,
    search_r: float,
    cav_grid: SpatialGrid | None,
    voxel_vol: float,
    hotspots_global: list[dict[str, Any]],
    hotspots_by_type: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Check hotspot steric accessibility across homologous chains in multi-copy PDBs."""
    all_hs = list(hotspots_global) + [h for items in hotspots_by_type.values() for h in items]
    for hs in all_hs:
        pt = (float(hs["xyz"][0]), float(hs["xyz"][1]), float(hs["xyz"][2]))
        hs["dist_to_center_A"] = round(v_dist(pt, center), 3)
        if cav_grid is not None:
            hs["local_cavity_vol_3_5A"] = round(cav_grid.count_within(pt, 3.5) * voxel_vol, 1)

    chain_counts = Counter(rid.split(":", 1)[0] for rid in pocket_residues if ":" in rid)
    primary_chain = chain_counts.most_common(1)[0][0] if chain_counts else (protein[0].chain if protein else "A")

    # Group polymer C-alpha sequences and atoms by chain
    ca_by_chain: dict[str, list[tuple[int, str, Vec3]]] = defaultdict(list)
    seen_ca: set[tuple[str, int]] = set()
    atoms_by_chain: dict[str, list[AtomRecord]] = defaultdict(list)
    for a in protein:
        atoms_by_chain[a.chain].append(a)
        if a.name == "CA" and a.resname in AA3_TO_1 and (a.chain, a.resseq) not in seen_ca:
            seen_ca.add((a.chain, a.resseq))
            ca_by_chain[a.chain].append((a.resseq, AA3_TO_1[a.resname], a.xyz))

    prim_ca = ca_by_chain.get(primary_chain, [])
    prim_seq = "".join(aa for _, aa, _ in prim_ca)
    if len(prim_seq) < 15 or len(ca_by_chain) < 2:
        return {"primary_chain": primary_chain, "homologous_chains": [primary_chain], "copy_count": 1}

    hom_grids: list[tuple[str, SpatialGrid, float]] = []
    for ch, c_ca in sorted(ca_by_chain.items()):
        if ch == primary_chain or len(c_ca) < 15:
            continue
        c_seq = "".join(aa for _, aa, _ in c_ca)
        if min(len(prim_seq), len(c_seq)) / max(len(prim_seq), len(c_seq)) < 0.80:
            continue
        sm = difflib.SequenceMatcher(None, prim_seq, c_seq, autojunk=False)
        if sm.ratio() < 0.85:
            continue
        all_pairs: list[tuple[Vec3, Vec3]] = []
        pocket_pairs: list[tuple[Vec3, Vec3]] = []
        for blk in sm.get_matching_blocks():
            for off in range(blk.size):
                p_xyz = prim_ca[blk.a + off][2]
                c_xyz = c_ca[blk.b + off][2]
                all_pairs.append((c_xyz, p_xyz))
                if v_dist(p_xyz, center) <= search_r + 6.0:
                    pocket_pairs.append((c_xyz, p_xyz))
        chosen = pocket_pairs if len(pocket_pairs) >= 8 else all_pairs
        if len(chosen) < 6:
            continue
        align = kabsch_align([p[0] for p in chosen], [p[1] for p in chosen])
        r_mat = align["rotation"]
        t_vec = tuple(align["translation"])
        aligned_pts = []
        for a in atoms_by_chain[ch]:
            tx = v_add(mat3_vec(r_mat, a.xyz), t_vec)
            if v_dist(tx, center) <= search_r + 6.0:
                aligned_pts.append(tx)
        if aligned_pts:
            hom_grids.append((ch, SpatialGrid(aligned_pts, cell_size=4.0), float(align["kabsch_rmsd_A"])))

    hom_chains = [primary_chain] + [ch for ch, _, _ in hom_grids]
    n_copies = len(hom_chains)
    if n_copies > 1:
        for hs in all_hs:
            pt = (float(hs["xyz"][0]), float(hs["xyz"][1]), float(hs["xyz"][2]))
            clr_req = 1.65 if hs.get("type") == "metal_coordination" else 1.90
            ok_copies = 1
            for _, hgrid, _ in hom_grids:
                d_copy, _ = hgrid.min_distance(pt, clr_req + 0.5)
                if d_copy >= clr_req:
                    ok_copies += 1
            hs["conserved_in_copies"] = ok_copies
            hs["copy_fraction"] = round(ok_copies / n_copies, 3)

    return {
        "primary_chain": primary_chain,
        "homologous_chains": hom_chains,
        "copy_count": n_copies,
        "aligned_copy_ca_rmsds_A": {ch: round(rmsd, 3) for ch, _, rmsd in hom_grids},
    }


def _compute_exit_vectors_for_mol(
    atoms: list[AtomRecord],
    bonds: list[Any],
) -> list[dict[str, Any]]:
    """Infer outward exit vectors on heavy atoms from explicit Hs or heavy-neighbor valence."""
    adj = build_adjacency(len(atoms), bonds)
    sites: list[dict[str, Any]] = []

    for idx, atom in enumerate(atoms):
        if atom.is_hydrogen:
            continue
        nbrs = adj.get(idx, [])
        h_nbrs = [nb for nb, _ in nbrs if atoms[nb].is_hydrogen]
        heavy_nbrs = [(nb, order) for nb, order in nbrs if not atoms[nb].is_hydrogen]

        vectors: list[tuple[Vec3, str]] = []
        if h_nbrs:
            for h_idx in h_nbrs:
                u = v_unit(v_sub(atoms[h_idx].xyz, atom.xyz))
                if u is not None:
                    vectors.append((u, f"explicit_H:{atoms[h_idx].name}"))
        else:
            # Estimate open valence on C/N/O/S heavy atoms
            max_val = STANDARD_VALENCE.get(atom.element, 0)
            bond_order_sum = sum(1.5 if order == 4 else float(order) for _, order in heavy_nbrs)
            open_val = max_val - bond_order_sum + atom.formal_charge
            if atom.element in ("C", "N", "O") and open_val >= 0.5 and heavy_nbrs:
                # Point opposite the mean unit vector toward bonded heavy neighbors
                sum_u = (0.0, 0.0, 0.0)
                for nb_idx, _ in heavy_nbrs:
                    u = v_unit(v_sub(atoms[nb_idx].xyz, atom.xyz))
                    if u is not None:
                        sum_u = v_add(sum_u, u)
                out_u = v_unit(v_scale(sum_u, -1.0))
                if out_u is not None:
                    vectors.append((out_u, "inferred_valence"))

        for vec, source in vectors:
            sites.append(
                {
                    "atom_index": idx,
                    "atom_name": atom.name,
                    "element": atom.element,
                    "xyz": atom.xyz,
                    "vector": vec,
                    "vector_source": source,
                    "heavy_degree": len(heavy_nbrs),
                }
            )
    return sites


def analyze_holo_vectors(
    pdb_path: str | Path,
    ligand_path: str | Path | None = None,
    *,
    ligand_resname: str | None = None,
    ligand_chain: str | None = None,
    ray_length: float = 6.0,
    clash_cutoff: float = 2.6,
) -> dict[str, Any]:
    """Compute holo-ligand exit vectors, growth clearance rays, and solvent exposure."""
    rec_path = Path(pdb_path).resolve()
    raw_rec = parse_structure(rec_path)
    feat = _extract_receptor_features(raw_rec)
    receptor_atoms = feat["protein"] + feat["metals"]
    if not receptor_atoms:
        raise ValueError(f"No receptor atoms parsed from {rec_path}")

    if ligand_path is not None:
        lig = parse_ligand_file(ligand_path, resname=ligand_resname, chain=ligand_chain)
        lig_source = str(Path(ligand_path).resolve())
    else:
        lig = parse_ligand_file(rec_path, resname=ligand_resname, chain=ligand_chain)
        lig_source = f"{rec_path} (embedded HETATM)"

    bonds = lig.bonds if lig.bonds else infer_bonds_by_distance(lig.atoms)
    heavy_lig = [a for a in lig.atoms if not a.is_hydrogen]
    if not heavy_lig:
        raise ValueError("Ligand contains zero heavy atoms")

    lig_ctr = v_centroid([a.xyz for a in heavy_lig])
    local_rec = [a for a in receptor_atoms if v_dist(a.xyz, lig_ctr) <= 20.0]
    rec_grid = SpatialGrid([a.xyz for a in local_rec], cell_size=4.5)
    lig_heavy_grid = SpatialGrid([a.xyz for a in heavy_lig], cell_size=3.0)

    # 1. Per-heavy-atom solvent exposure via 26-ray spherical occlusion
    atom_exposure: dict[int, dict[str, Any]] = {}
    exposures: list[float] = []
    pocket_res_counts: dict[str, int] = defaultdict(int)

    for idx, atom in enumerate(lig.atoms):
        if atom.is_hydrogen:
            continue
        buried_6 = rec_grid.count_within(atom.xyz, 6.0)
        buried_8 = rec_grid.count_within(atom.xyz, 8.0)
        for r_idx, _ in rec_grid.query_radius(atom.xyz, 4.5):
            pocket_res_counts[local_rec[r_idx].res_id] += 1

        open_rays = 0
        for u in _UNIT_SPHERE_26:
            blocked = False
            for step_d in (2.5, 4.0, 5.5):
                probe = v_add(atom.xyz, v_scale(u, step_d))
                d_rec, _ = rec_grid.min_distance(probe, clash_cutoff)
                if d_rec < clash_cutoff:
                    blocked = True
                    break
            if not blocked:
                open_rays += 1
        exp_frac = open_rays / len(_UNIT_SPHERE_26)
        exposures.append(exp_frac)
        if exp_frac >= 0.45:
            exposure_class = "solvent_exposed"
        elif exp_frac >= 0.15:
            exposure_class = "partially_exposed"
        else:
            exposure_class = "buried"
        atom_exposure[idx] = {
            "atom_index": idx,
            "atom_name": atom.name,
            "element": atom.element,
            "xyz": [round(c, 3) for c in atom.xyz],
            "solvent_exposure": round(exp_frac, 4),
            "exposure_class": exposure_class,
            "buried_6a": buried_6,
            "buried_8a": buried_8,
        }

    # 2. Exit-vector clearance rays
    raw_sites = _compute_exit_vectors_for_mol(lig.atoms, bonds)
    exit_vectors: list[dict[str, Any]] = []
    n_steps = max(1, int(round((ray_length - 1.5) / 0.5)) + 1)

    for site in raw_sites:
        origin = site["xyz"]
        u = site["vector"]
        unobstructed = 0.0
        min_ray_clearance = float("inf")
        first_blocker: str | None = None

        for step_i in range(n_steps):
            dist_along = 1.5 + 0.5 * step_i
            if dist_along > ray_length + 1e-9:
                break
            probe = v_add(origin, v_scale(u, dist_along))
            d_rec, r_idx = rec_grid.min_distance(probe, 8.0)
            # Also check self-ligand clash (excluding the origin atom itself)
            self_clash = False
            for h_idx, d_self in lig_heavy_grid.query_radius(probe, 1.8):
                if v_norm(v_sub(heavy_lig[h_idx].xyz, origin)) > 0.01 and d_self < 1.6:
                    self_clash = True
                    break
            if d_rec < min_ray_clearance:
                min_ray_clearance = d_rec
            if d_rec < clash_cutoff or self_clash:
                if first_blocker is None:
                    first_blocker = local_rec[r_idx].res_id if (r_idx is not None and d_rec < clash_cutoff) else "self_ligand"
                break
            unobstructed = dist_along

        exp_info = atom_exposure[site["atom_index"]]
        exit_vectors.append(
            {
                "atom_index": site["atom_index"],
                "atom_name": site["atom_name"],
                "element": site["element"],
                "xyz": [round(c, 3) for c in origin],
                "unit_vector": [round(c, 4) for c in u],
                "vector_source": site["vector_source"],
                "unobstructed_length_A": round(unobstructed, 2),
                "min_ray_clearance_A": round(min_ray_clearance, 3) if math.isfinite(min_ray_clearance) else None,
                "first_blocker": first_blocker,
                "solvent_exposure": exp_info["solvent_exposure"],
                "exposure_class": exp_info["exposure_class"],
            }
        )

    exit_vectors.sort(key=lambda item: (-item["unobstructed_length_A"], -item["solvent_exposure"], item["atom_index"]))
    buried_atoms = [info for info in atom_exposure.values() if info["exposure_class"] == "buried"]
    exposed_atoms = [info for info in atom_exposure.values() if info["exposure_class"] == "solvent_exposed"]
    pocket_residues = [
        res_id for res_id, _ in sorted(pocket_res_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:30]
    ]

    return {
        "ok": True,
        "schema": "md-pocket-vectors/1",
        "pdb": str(rec_path),
        "ligand": lig_source,
        "ligand_heavy_atoms": len(heavy_lig),
        "ray_length_A": round(ray_length, 2),
        "clash_cutoff_A": round(clash_cutoff, 2),
        "mean_solvent_exposure": round(sum(exposures) / len(exposures), 4) if exposures else 0.0,
        "exposed_atom_count": len(exposed_atoms),
        "buried_atom_count": len(buried_atoms),
        "exit_vector_count": len(exit_vectors),
        "exit_vectors": exit_vectors,
        "atom_exposure": list(atom_exposure.values()),
        "pocket_residues": pocket_residues,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-pocket",
        description="Stateless pure-Python 3D receptor pocket cavity and holo-ligand exit-vector analyzer.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_cav = sub.add_parser("cavity", help="Analyze 3D receptor pocket cavity & complementary pharmacophore hotspots.")
    p_cav.add_argument("--pdb", required=True, help="Receptor PDB or mmCIF path.")
    p_cav.add_argument("--center", default=None, help="Pocket center as 'x,y,z' in Angstroms.")
    p_cav.add_argument("--ligand", default=None, help="Reference ligand SDF/PDB defining pocket box.")
    p_cav.add_argument("--residues", default=None, help="Comma-separated pocket residues (e.g. 'A:45,A:78').")
    p_cav.add_argument("--radius", type=float, default=10.0, help="Spherical search radius in Angstroms (default: 10.0).")
    p_cav.add_argument("--padding", type=float, default=4.0, help="Padding around --ligand bounding box (default: 4.0).")
    p_cav.add_argument("--spacing", type=float, default=1.0, help="3D grid spacing in Angstroms (default: 1.0).")
    p_cav.add_argument("--min-sep", type=float, default=2.5, help="Minimum per-type hotspot separation in Angstroms (default: 2.5).")
    p_cav.add_argument("--global-min-sep", type=float, default=None, help="Minimum cross-type separation for hotspots_global (default: max(min-sep, 3.2)).")
    p_cav.add_argument("--all-cavities", action="store_true", help="Disable BFS connected-cavity filtering and evaluate all disconnected voids.")
    p_cav.add_argument("--top-per-type", type=int, default=4, help="Max hotspots per pharmacophore class (default: 4).")
    p_cav.add_argument("--top-global", type=int, default=12, help="Max deduplicated global hotspots (default: 12).")
    p_cav.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_vec = sub.add_parser("vectors", help="Compute holo-ligand exit vectors and solvent exposure.")
    p_vec.add_argument("--pdb", required=True, help="Receptor PDB or mmCIF path.")
    p_vec.add_argument("--ligand", default=None, help="Reference ligand SDF/PDB (omit if embedded as HETATM in --pdb).")
    p_vec.add_argument("--ligand-resname", default=None, help="Optional HETATM residue name filter.")
    p_vec.add_argument("--ligand-chain", default=None, help="Optional HETATM chain ID filter.")
    p_vec.add_argument("--ray-length", type=float, default=6.0, help="Exit-vector ray length in Angstroms (default: 6.0).")
    p_vec.add_argument("--clash-cutoff", type=float, default=2.6, help="Steric clash cutoff in Angstroms (default: 2.6).")
    p_vec.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.subcommand == "cavity":
            ctr = parse_xyz_csv(args.center) if args.center else None
            res_list = [r.strip() for r in args.residues.split(",") if r.strip()] if args.residues else None
            result = analyze_pocket_cavity(
                args.pdb,
                center=ctr,
                ligand_path=args.ligand,
                residues=res_list,
                radius=args.radius,
                padding=args.padding,
                spacing=args.spacing,
                min_sep=args.min_sep,
                global_min_sep=args.global_min_sep,
                connected_only=not args.all_cavities,
                top_per_type=args.top_per_type,
                top_global=args.top_global,
            )
        elif args.subcommand == "vectors":
            result = analyze_holo_vectors(
                args.pdb,
                ligand_path=args.ligand,
                ligand_resname=args.ligand_resname,
                ligand_chain=args.ligand_chain,
                ray_length=args.ray_length,
                clash_cutoff=args.clash_cutoff,
            )
        else:
            result = {"ok": False, "error": "UNKNOWN_SUBCOMMAND", "subcommand": args.subcommand}
    except Exception as exc:
        emit_json({"ok": False, "error": type(exc).__name__, "detail": str(exc)})
        return 1

    emit_json(result)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
