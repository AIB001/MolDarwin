"""``md-fragment`` -- 3D fragment geometry analyzer and constrained linker/growth enumerator.

Subcommands:
  - ``geometry``: pure-Python 3D distance, exit-vector alignment angle, and pocket
    steric clearance analysis for 1 or 2 positioned fragment SDF/PDB files.
  - ``link``: RDKit ConstrainedEmbed linker enumeration & pocket steric clash check
    between 2 positioned fragment SDFs (lazy RDKit; returns SMILES + clash metrics only).
  - ``grow``: RDKit ConstrainedEmbed single-fragment R-group growth & pocket steric
    clash check (lazy RDKit; returns SMILES + clash metrics only).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

from ._common import (
    COFACTOR_RESNAMES,
    METAL_ELEMENTS,
    SOLVENT_RESNAMES,
    STANDARD_VALENCE,
    AtomRecord,
    MolRecord,
    SpatialGrid,
    Vec3,
    build_adjacency,
    emit_json,
    infer_bonds_by_distance,
    missing_dependency_payload,
    parse_ligand_file,
    parse_smiles_lines,
    parse_structure,
    rdkit_mol_to_mol_record,
    try_import_rdkit,
    v_add,
    v_angle_deg,
    v_centroid,
    v_dist,
    v_scale,
    v_sub,
    v_unit,
)

# (linker_name, linker_smiles_with_dummies, min_gap_A, max_gap_A)
_LINKER_LIBRARY: tuple[tuple[str, str, float, float], ...] = (
    ("direct_bond", "", 1.2, 2.3),
    ("methylene", "[*:1]C[*:2]", 2.0, 3.4),
    ("ether_o", "[*:1]O[*:2]", 1.9, 3.3),
    ("amine_nh", "[*:1]N[*:2]", 1.9, 3.3),
    ("carbonyl", "[*:1]C(=O)[*:2]", 2.0, 3.4),
    ("ethylene", "[*:1]CC[*:2]", 2.8, 4.7),
    ("ch2_o", "[*:1]CO[*:2]", 2.7, 4.6),
    ("o_ch2", "[*:1]OC[*:2]", 2.7, 4.6),
    ("amide_ab", "[*:1]C(=O)N[*:2]", 2.9, 4.7),
    ("amide_ba", "[*:1]NC(=O)[*:2]", 2.9, 4.7),
    ("alkyne", "[*:1]C#C[*:2]", 3.2, 4.8),
    ("propylene", "[*:1]CCC[*:2]", 3.6, 5.9),
    ("o_ch2_ch2", "[*:1]OCC[*:2]", 3.5, 5.8),
    ("ch2_amide_ab", "[*:1]CC(=O)N[*:2]", 3.7, 6.0),
    ("urea", "[*:1]NC(=O)N[*:2]", 3.6, 5.9),
    ("sulfonamide_ab", "[*:1]S(=O)(=O)N[*:2]", 3.2, 5.3),
    ("butylene", "[*:1]CCCC[*:2]", 4.5, 7.2),
    ("meta_phenyl", "[*:1]c1cccc([*:2])c1", 4.0, 5.9),
    ("para_phenyl", "[*:1]c1ccc([*:2])cc1", 5.0, 6.9),
    ("piperazine", "[*:1]N1CCN([*:2])CC1", 4.5, 6.7),
    ("triazole_14", "[*:1]c1cn([*:2])nn1", 4.2, 6.1),
    ("pentylene", "[*:1]CCCCC[*:2]", 5.5, 8.3),
    ("benzamide_ab", "[*:1]c1ccc(C(=O)N[*:2])cc1", 6.5, 9.8),
    ("benzamide_ba", "[*:1]NC(=O)c1ccc([*:2])cc1", 6.5, 9.8),
    ("phenyl_urea_ab", "[*:1]c1ccc(NC(=O)N[*:2])cc1", 7.1, 10.6),
)

# (group_name, category, smiles_with_dummy)
_GROWTH_LIBRARY: tuple[tuple[str, str, str], ...] = (
    ("hydroxyl", "polar_cap", "[*:1]O"),
    ("methoxy", "polar_cap", "[*:1]OC"),
    ("hydroxymethyl", "polar_cap", "[*:1]CO"),
    ("carboxamide", "hbond_cap", "[*:1]C(=O)N"),
    ("methyl_amide", "hbond_cap", "[*:1]C(=O)NC"),
    ("acetamido", "hbond_cap", "[*:1]NC(=O)C"),
    ("sulfonamide", "hbond_cap", "[*:1]S(=O)(=O)N"),
    ("cyano", "polar_cap", "[*:1]C#N"),
    ("amino", "hbond_cap", "[*:1]N"),
    ("fluoro", "lipo_cap", "[*:1]F"),
    ("chloro", "lipo_cap", "[*:1]Cl"),
    ("methyl", "lipo_cap", "[*:1]C"),
    ("trifluoromethyl", "lipo_cap", "[*:1]C(F)(F)F"),
    ("cyclopropyl", "lipo_cap", "[*:1]C1CC1"),
    ("phenyl", "aryl_ring", "[*:1]c1ccccc1"),
    ("pyridyl_3", "het_ring", "[*:1]c1cccnc1"),
    ("pyridyl_4", "het_ring", "[*:1]c1ccncc1"),
    ("pyrazole", "het_ring", "[*:1]c1cn[nH]c1"),
    ("morpholine", "sat_ring", "[*:1]N1CCOCC1"),
    ("piperidine", "sat_ring", "[*:1]N1CCCCC1"),
    ("benzyl", "spacer_ring", "[*:1]Cc1ccccc1"),
    ("benzamide", "amide_ring", "[*:1]C(=O)Nc1ccccc1"),
)


def _load_receptor_heavy(pdb_path: str | Path | None) -> tuple[list[AtomRecord], SpatialGrid | None]:
    if pdb_path is None:
        return [], None
    atoms = parse_structure(pdb_path)
    rec = [
        a
        for a in atoms
        if not a.is_hydrogen
        and a.resname not in SOLVENT_RESNAMES
        and (not a.is_hetatm or a.resname in COFACTOR_RESNAMES or a.element in METAL_ELEMENTS)
    ]
    if not rec:
        return [], None
    return rec, SpatialGrid([a.xyz for a in rec], cell_size=4.5)


def _extract_attachment_sites(mol: MolRecord) -> list[dict[str, Any]]:
    """Identify substitutable heavy atoms and compute outward 3D exit unit vectors."""
    bonds = mol.bonds if mol.bonds else infer_bonds_by_distance(mol.atoms)
    adj = build_adjacency(len(mol.atoms), bonds)
    sites: list[dict[str, Any]] = []

    for idx, atom in enumerate(mol.atoms):
        if atom.is_hydrogen or atom.element not in ("C", "N", "O"):
            continue
        nbrs = adj.get(idx, [])
        h_nbrs = [nb for nb, _ in nbrs if mol.atoms[nb].is_hydrogen]
        heavy_nbrs = [(nb, order) for nb, order in nbrs if not mol.atoms[nb].is_hydrogen]

        exit_vecs: list[tuple[Vec3, str]] = []
        if h_nbrs:
            for hi in h_nbrs:
                u = v_unit(v_sub(mol.atoms[hi].xyz, atom.xyz))
                if u is not None:
                    exit_vecs.append((u, f"explicit_H:{mol.atoms[hi].name}"))
        else:
            max_val = STANDARD_VALENCE.get(atom.element, 0)
            used_val = sum(1.5 if order == 4 else float(order) for _, order in heavy_nbrs)
            open_val = max_val - used_val + atom.formal_charge
            if open_val >= 0.5 and heavy_nbrs:
                sum_u = (0.0, 0.0, 0.0)
                for nb_idx, _ in heavy_nbrs:
                    u = v_unit(v_sub(mol.atoms[nb_idx].xyz, atom.xyz))
                    if u is not None:
                        sum_u = v_add(sum_u, u)
                out_u = v_unit(v_scale(sum_u, -1.0))
                if out_u is not None:
                    exit_vecs.append((out_u, "inferred_valence"))

        # Deduplicate near-identical vectors on same atom if multiple inferred
        for u, src in exit_vecs:
            sites.append(
                {
                    "atom_index": idx,
                    "atom_name": atom.name,
                    "element": atom.element,
                    "xyz": atom.xyz,
                    "exit_vector": u,
                    "vector_source": src,
                    "heavy_degree": len(heavy_nbrs),
                }
            )
    return sites


def _measure_ray_clearance(
    origin: Vec3,
    unit_vec: Vec3,
    rec_atoms: list[AtomRecord],
    rec_grid: SpatialGrid | None,
    *,
    ray_length: float = 6.0,
    clash_cutoff: float = 2.6,
) -> dict[str, Any]:
    if rec_grid is None:
        return {
            "unobstructed_length_A": round(ray_length, 2),
            "min_clearance_A": None,
            "first_blocker": None,
        }
    unobstructed = 0.0
    min_d = float("inf")
    blocker: str | None = None
    d = 1.5
    while d <= ray_length + 1e-9:
        probe = v_add(origin, v_scale(unit_vec, d))
        dist_rec, r_idx = rec_grid.min_distance(probe, 8.0)
        if dist_rec < min_d:
            min_d = dist_rec
        if dist_rec < clash_cutoff:
            if r_idx is not None:
                blocker = rec_atoms[r_idx].res_id
            break
        unobstructed = d
        d += 0.5
    return {
        "unobstructed_length_A": round(unobstructed, 2),
        "min_clearance_A": round(min_d, 3) if math.isfinite(min_d) else None,
        "first_blocker": blocker,
    }


def _measure_bridge_clearance(
    p_a: Vec3,
    p_b: Vec3,
    rec_atoms: list[AtomRecord],
    rec_grid: SpatialGrid | None,
    *,
    clash_cutoff: float = 2.6,
) -> dict[str, Any]:
    dist = v_dist(p_a, p_b)
    if rec_grid is None:
        return {
            "min_bridge_clearance_A": None,
            "clashing_samples": 0,
            "bridge_clear": True,
            "nearest_blocker": None,
        }
    u = v_unit(v_sub(p_b, p_a))
    if u is None or dist <= 2.4:
        mid = v_scale(v_add(p_a, p_b), 0.5)
        d_rec, r_idx = rec_grid.min_distance(mid, 8.0)
        return {
            "min_bridge_clearance_A": round(d_rec, 3) if math.isfinite(d_rec) else None,
            "clashing_samples": 1 if d_rec < clash_cutoff else 0,
            "bridge_clear": d_rec >= clash_cutoff,
            "nearest_blocker": rec_atoms[r_idx].res_id if (r_idx is not None and d_rec < clash_cutoff) else None,
        }

    min_d = float("inf")
    clashes = 0
    blocker: str | None = None
    t = 1.2
    while t <= dist - 1.2 + 1e-9:
        probe = v_add(p_a, v_scale(u, t))
        d_rec, r_idx = rec_grid.min_distance(probe, 8.0)
        if d_rec < min_d:
            min_d = d_rec
            if d_rec < clash_cutoff and r_idx is not None:
                blocker = rec_atoms[r_idx].res_id
        if d_rec < clash_cutoff:
            clashes += 1
        t += 0.5

    return {
        "min_bridge_clearance_A": round(min_d, 3) if math.isfinite(min_d) else None,
        "clashing_samples": clashes,
        "bridge_clear": clashes == 0,
        "nearest_blocker": blocker,
    }


def analyze_fragment_geometry(
    frag_a_path: str | Path,
    *,
    frag_b_path: str | Path | None = None,
    pdb_path: str | Path | None = None,
    max_gap: float = 12.0,
    clash_cutoff: float = 2.6,
    top: int = 15,
) -> dict[str, Any]:
    """Pure-Python 3D geometry, angle, and exit-vector gap measurement for 1 or 2 fragments."""
    path_a = Path(frag_a_path).resolve()
    mol_a = parse_ligand_file(path_a)
    heavy_a = mol_a.heavy_atoms()
    if not heavy_a:
        raise ValueError(f"Fragment A has zero heavy atoms: {path_a}")

    rec_atoms, rec_grid = _load_receptor_heavy(pdb_path)
    sites_a = _extract_attachment_sites(mol_a)
    ctr_a = v_centroid([a.xyz for a in heavy_a])
    span_a = max(
        (v_dist(heavy_a[i].xyz, heavy_a[j].xyz) for i in range(len(heavy_a)) for j in range(i + 1, len(heavy_a))),
        default=0.0,
    )

    if frag_b_path is None:
        # Single-fragment growth geometry
        vectors: list[dict[str, Any]] = []
        for s in sites_a:
            ray = _measure_ray_clearance(s["xyz"], s["exit_vector"], rec_atoms, rec_grid, clash_cutoff=clash_cutoff)
            vectors.append(
                {
                    "atom_index": s["atom_index"],
                    "atom_name": s["atom_name"],
                    "element": s["element"],
                    "xyz": [round(c, 3) for c in s["xyz"]],
                    "exit_vector": [round(c, 4) for c in s["exit_vector"]],
                    "vector_source": s["vector_source"],
                    **ray,
                }
            )
        vectors.sort(key=lambda x: (-x["unobstructed_length_A"], x["atom_index"]))
        return {
            "ok": True,
            "schema": "md-fragment-geometry/1",
            "mode": "single_fragment",
            "pdb": str(Path(pdb_path).resolve()) if pdb_path else None,
            "frag_a": str(path_a),
            "frag_a_heavy_atoms": len(heavy_a),
            "frag_a_centroid": [round(c, 3) for c in ctr_a],
            "frag_a_span_A": round(span_a, 3),
            "attachment_site_count": len(vectors),
            "attachment_sites": vectors[:top],
        }

    # Two-fragment linking geometry
    path_b = Path(frag_b_path).resolve()
    mol_b = parse_ligand_file(path_b)
    heavy_b = mol_b.heavy_atoms()
    if not heavy_b:
        raise ValueError(f"Fragment B has zero heavy atoms: {path_b}")

    sites_b = _extract_attachment_sites(mol_b)
    ctr_b = v_centroid([a.xyz for a in heavy_b])
    centroid_dist = v_dist(ctr_a, ctr_b)
    min_heavy_dist = min(v_dist(a.xyz, b.xyz) for a in heavy_a for b in heavy_b)

    pairs: list[dict[str, Any]] = []
    for sa in sites_a:
        for sb in sites_b:
            gap = v_dist(sa["xyz"], sb["xyz"])
            if gap > max_gap or gap < 1e-6:
                continue
            ab = v_sub(sb["xyz"], sa["xyz"])
            ba = v_sub(sa["xyz"], sb["xyz"])
            angle_a = v_angle_deg(sa["exit_vector"], ab)
            angle_b = v_angle_deg(sb["exit_vector"], ba)
            conv_angle = v_angle_deg(sa["exit_vector"], v_scale(sb["exit_vector"], -1.0))
            bridge = _measure_bridge_clearance(sa["xyz"], sb["xyz"], rec_atoms, rec_grid, clash_cutoff=clash_cutoff)
            est_linker_atoms = max(0, round((gap - 1.45) / 1.35))
            angle_penalty = angle_a + angle_b
            pairs.append(
                {
                    "atom_a_index": sa["atom_index"],
                    "atom_a_name": sa["atom_name"],
                    "atom_a_element": sa["element"],
                    "atom_b_index": sb["atom_index"],
                    "atom_b_name": sb["atom_name"],
                    "atom_b_element": sb["element"],
                    "gap_distance_A": round(gap, 3),
                    "exit_angle_a_deg": round(angle_a, 2),
                    "exit_angle_b_deg": round(angle_b, 2),
                    "vector_convergence_angle_deg": round(conv_angle, 2),
                    "mean_exit_angle_deg": round(0.5 * angle_penalty, 2),
                    "approx_linker_heavy_atoms": est_linker_atoms,
                    **bridge,
                }
            )

    # Deduplicate same (atom_a_index, atom_b_index) keeping best exit vector alignment
    best_by_atom_pair: dict[tuple[int, int], dict[str, Any]] = {}
    for p in pairs:
        key = (p["atom_a_index"], p["atom_b_index"])
        prev = best_by_atom_pair.get(key)
        if prev is None or p["mean_exit_angle_deg"] < prev["mean_exit_angle_deg"]:
            best_by_atom_pair[key] = p

    ranked = sorted(
        best_by_atom_pair.values(),
        key=lambda x: (
            0 if x["bridge_clear"] else 1,
            x["mean_exit_angle_deg"],
            x["gap_distance_A"],
        ),
    )

    return {
        "ok": True,
        "schema": "md-fragment-geometry/1",
        "mode": "two_fragment",
        "pdb": str(Path(pdb_path).resolve()) if pdb_path else None,
        "frag_a": str(path_a),
        "frag_b": str(path_b),
        "frag_a_heavy_atoms": len(heavy_a),
        "frag_b_heavy_atoms": len(heavy_b),
        "frag_a_centroid": [round(c, 3) for c in ctr_a],
        "frag_b_centroid": [round(c, 3) for c in ctr_b],
        "centroid_distance_A": round(centroid_dist, 3),
        "min_heavy_atom_distance_A": round(min_heavy_dist, 3),
        "max_gap_A": round(max_gap, 2),
        "pair_count": len(ranked),
        "clear_pair_count": sum(1 for p in ranked if p["bridge_clear"]),
        "pairs": ranked[:top],
    }


def _join_with_linker_rdkit(
    rdk: dict[str, Any],
    mol_a: Any,
    idx_a: int,
    mol_b: Any,
    idx_b: int,
    linker_smi: str,
) -> Any | None:
    chem = rdk["Chem"]
    na = mol_a.GetNumAtoms()
    if not linker_smi:
        combo = chem.CombineMols(mol_a, mol_b)
        rw = chem.RWMol(combo)
        rw.AddBond(idx_a, na + idx_b, chem.BondType.SINGLE)
        out = rw.GetMol()
        try:
            chem.SanitizeMol(out)
            return out
        except Exception:
            return None

    linker = chem.MolFromSmiles(linker_smi)
    if linker is None:
        return None
    combo = chem.CombineMols(chem.CombineMols(mol_a, mol_b), linker)
    rw = chem.RWMol(combo)
    offset_l = na + mol_b.GetNumAtoms()
    d1 = d2 = None
    for atom in linker.GetAtoms():
        amap = atom.GetAtomMapNum()
        if amap == 1:
            d1 = offset_l + atom.GetIdx()
        elif amap == 2:
            d2 = offset_l + atom.GetIdx()
    if d1 is None or d2 is None:
        return None
    n1 = [nb.GetIdx() for nb in rw.GetAtomWithIdx(d1).GetNeighbors()]
    n2 = [nb.GetIdx() for nb in rw.GetAtomWithIdx(d2).GetNeighbors()]
    if len(n1) != 1 or len(n2) != 1:
        return None
    rw.AddBond(idx_a, n1[0], chem.BondType.SINGLE)
    rw.AddBond(na + idx_b, n2[0], chem.BondType.SINGLE)
    for d in sorted((d1, d2), reverse=True):
        rw.RemoveAtom(d)
    out = rw.GetMol()
    try:
        chem.SanitizeMol(out)
        return out
    except Exception:
        return None


def _attach_growth_rdkit(rdk: dict[str, Any], mol_a: Any, idx_a: int, group_smi: str) -> Any | None:
    chem = rdk["Chem"]
    grp = chem.MolFromSmiles(group_smi)
    if grp is None:
        return None
    na = mol_a.GetNumAtoms()
    combo = chem.CombineMols(mol_a, grp)
    rw = chem.RWMol(combo)
    dummy = None
    for atom in grp.GetAtoms():
        if atom.GetAtomMapNum() == 1:
            dummy = na + atom.GetIdx()
            break
    if dummy is None:
        return None
    nbrs = [nb.GetIdx() for nb in rw.GetAtomWithIdx(dummy).GetNeighbors()]
    if len(nbrs) != 1:
        return None
    rw.AddBond(idx_a, nbrs[0], chem.BondType.SINGLE)
    rw.RemoveAtom(dummy)
    out = rw.GetMol()
    try:
        chem.SanitizeMol(out)
        return out
    except Exception:
        return None


def _score_constrained_pose(
    rdk: dict[str, Any],
    cand_mol: Any,
    core_mol: Any,
    rec_grid: SpatialGrid | None,
    *,
    clash_cutoff: float,
    seed: int,
) -> dict[str, Any] | None:
    chem = rdk["Chem"]
    allchem = rdk["AllChem"]
    try:
        mol_h = chem.AddHs(cand_mol)
        embedded = allchem.ConstrainedEmbed(mol_h, core_mol, randomseed=seed)
    except Exception:
        return None
    no_h = chem.RemoveHs(embedded)
    conf = no_h.GetConformer()
    core_conf = core_mol.GetConformer()
    match = no_h.GetSubstructMatch(core_mol)
    if not match:
        return None
    sq_sum = 0.0
    for ci, mi in enumerate(match):
        p1 = core_conf.GetAtomPosition(ci)
        p2 = conf.GetAtomPosition(mi)
        sq_sum += (p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2
    core_rmsd = math.sqrt(sq_sum / len(match))

    clash_count = 0
    min_clearance = float("inf")
    if rec_grid is not None:
        core_set = set(match)
        for i in range(no_h.GetNumAtoms()):
            if i in core_set:
                continue
            p = conf.GetAtomPosition(i)
            d, _ = rec_grid.min_distance((p.x, p.y, p.z), 8.0)
            if d < min_clearance:
                min_clearance = d
            if d < clash_cutoff:
                clash_count += 1

    return {
        "smiles": chem.MolToSmiles(no_h, canonical=True),
        "core_rmsd_A": round(core_rmsd, 4),
        "clash_count": clash_count,
        "min_receptor_clearance_A": round(min_clearance, 3) if math.isfinite(min_clearance) else None,
        "clash_free": clash_count == 0,
    }


def link_fragments(
    frag_a_path: str | Path,
    frag_b_path: str | Path,
    *,
    pdb_path: str | Path | None = None,
    atom_a: int | None = None,
    atom_b: int | None = None,
    max_candidates: int = 25,
    clash_cutoff: float = 2.2,
    seed: int = 42,
) -> dict[str, Any]:
    """RDKit ConstrainedEmbed linker enumeration & pocket steric clash check (lazy RDKit)."""
    rdk = try_import_rdkit()
    if rdk is None:
        return missing_dependency_payload(
            package="rdkit",
            command="md-fragment link",
            detail="RDKit is required for ConstrainedEmbed 3D linker enumeration.",
        )

    chem = rdk["Chem"]
    mol_a = chem.SDMolSupplier(str(frag_a_path), removeHs=True, sanitize=True)[0]
    mol_b = chem.SDMolSupplier(str(frag_b_path), removeHs=True, sanitize=True)[0]
    if mol_a is None or mol_b is None:
        raise ValueError("Could not parse 3D RDKit molecules from --frag-a / --frag-b.")
    core_combo = chem.CombineMols(mol_a, mol_b)
    _, rec_grid = _load_receptor_heavy(pdb_path)

    geom = analyze_fragment_geometry(frag_a_path, frag_b_path=frag_b_path, pdb_path=pdb_path, top=5)
    target_pairs: list[tuple[int, int, float]] = []
    if atom_a is not None and atom_b is not None:
        pa = mol_a.GetConformer().GetAtomPosition(atom_a)
        pb = mol_b.GetConformer().GetAtomPosition(atom_b)
        d = math.sqrt((pa.x - pb.x) ** 2 + (pa.y - pb.y) ** 2 + (pa.z - pb.z) ** 2)
        target_pairs.append((atom_a, atom_b, d))
    else:
        for p in geom["pairs"][:3]:
            target_pairs.append((p["atom_a_index"], p["atom_b_index"], p["gap_distance_A"]))

    seen: set[str] = set()
    candidates: list[dict[str, Any]] = []
    for ia, ib, gap in target_pairs:
        for lname, lsmi, gmin, gmax in _LINKER_LIBRARY:
            if not (gmin <= gap <= gmax):
                continue
            joined = _join_with_linker_rdkit(rdk, mol_a, ia, mol_b, ib, lsmi)
            if joined is None:
                continue
            can = chem.MolToSmiles(joined, canonical=True)
            if can in seen:
                continue
            seen.add(can)
            scored = _score_constrained_pose(
                rdk, joined, core_combo, rec_grid, clash_cutoff=clash_cutoff, seed=seed
            )
            if scored is None:
                continue
            scored.update({"linker": lname, "atom_a": ia, "atom_b": ib, "gap_A": round(gap, 3)})
            candidates.append(scored)
            if len(candidates) >= max_candidates:
                break
        if len(candidates) >= max_candidates:
            break

    candidates.sort(key=lambda c: (c["clash_count"], c["core_rmsd_A"], c["smiles"]))
    return {
        "ok": True,
        "schema": "md-fragment-link/1",
        "frag_a": str(Path(frag_a_path).resolve()),
        "frag_b": str(Path(frag_b_path).resolve()),
        "pdb": str(Path(pdb_path).resolve()) if pdb_path else None,
        "candidate_count": len(candidates),
        "clash_free_count": sum(1 for c in candidates if c["clash_free"]),
        "candidates": candidates,
    }


def grow_fragment(
    frag_path: str | Path,
    *,
    pdb_path: str | Path | None = None,
    atom_idx: int | None = None,
    max_candidates: int = 25,
    clash_cutoff: float = 2.2,
    seed: int = 42,
) -> dict[str, Any]:
    """RDKit ConstrainedEmbed single-fragment growth & pocket steric clash check (lazy RDKit)."""
    rdk = try_import_rdkit()
    if rdk is None:
        return missing_dependency_payload(
            package="rdkit",
            command="md-fragment grow",
            detail="RDKit is required for ConstrainedEmbed 3D fragment growth enumeration.",
        )

    chem = rdk["Chem"]
    mol_a = chem.SDMolSupplier(str(frag_path), removeHs=True, sanitize=True)[0]
    if mol_a is None:
        raise ValueError(f"Could not parse 3D RDKit molecule from {frag_path}")
    _, rec_grid = _load_receptor_heavy(pdb_path)

    if atom_idx is not None:
        attach_indices = [atom_idx]
    else:
        geom = analyze_fragment_geometry(frag_path, pdb_path=pdb_path, top=5)
        attach_indices = list(dict.fromkeys(s["atom_index"] for s in geom["attachment_sites"][:3]))

    seen: set[str] = set()
    candidates: list[dict[str, Any]] = []
    for ia in attach_indices:
        for gname, gcat, gsmi in _GROWTH_LIBRARY:
            grown = _attach_growth_rdkit(rdk, mol_a, ia, gsmi)
            if grown is None:
                continue
            can = chem.MolToSmiles(grown, canonical=True)
            if can in seen:
                continue
            seen.add(can)
            scored = _score_constrained_pose(
                rdk, grown, mol_a, rec_grid, clash_cutoff=clash_cutoff, seed=seed
            )
            if scored is None:
                continue
            scored.update({"group": gname, "category": gcat, "atom_index": ia})
            candidates.append(scored)
            if len(candidates) >= max_candidates:
                break
        if len(candidates) >= max_candidates:
            break

    candidates.sort(key=lambda c: (c["clash_count"], c["core_rmsd_A"], c["smiles"]))
    return {
        "ok": True,
        "schema": "md-fragment-grow/1",
        "frag": str(Path(frag_path).resolve()),
        "pdb": str(Path(pdb_path).resolve()) if pdb_path else None,
        "candidate_count": len(candidates),
        "clash_free_count": sum(1 for c in candidates if c["clash_free"]),
        "candidates": candidates,
    }


def _load_rdkit_3d_frag(rdk: dict[str, Any], path: str | Path) -> Any:
    chem = rdk["Chem"]
    p = Path(path)
    suf = p.suffix.lower()
    mol = None
    if suf in (".sdf", ".mol"):
        sup = chem.SDMolSupplier(str(p), removeHs=True, sanitize=True)
        if len(sup) > 0:
            mol = sup[0]
    elif suf == ".pdb":
        mol = chem.MolFromPDBFile(str(p), removeHs=True, sanitize=True)
    if mol is None:
        raise ValueError(f"Could not parse 3D RDKit molecule from {path}")
    return mol


def _distinct_substruct_match_count(mol: Any, query: Any) -> int:
    """Count distinct heavy-atom subsets matching query (ignores automorphic permutations)."""
    matches = mol.GetSubstructMatches(query, uniquify=True)
    distinct_sets = {frozenset(m) for m in matches}
    return len(distinct_sets)


def _mmff_strain_and_relax(
    rdk: dict[str, Any],
    embedded_h: Any,
    core_heavy_indices: set[int],
) -> tuple[float | None, float | None]:
    """Relax linker/growth atoms with MMFF94s while constraining fragment core atoms; estimate strain."""
    allchem = rdk["AllChem"]
    chem = rdk["Chem"]
    try:
        props = allchem.MMFFGetMoleculeProperties(embedded_h, mmffVariant="MMFF94s")
        if props is None:
            return None, None
        ff_c = allchem.MMFFGetMoleculeForceField(embedded_h, props)
        if ff_c is None:
            return None, None
        for idx in core_heavy_indices:
            ff_c.MMFFAddPositionConstraint(idx, maxDispl=0.15, forceConstant=500.0)
        ff_c.Minimize(maxIts=200)
        e_constrained = float(ff_c.CalcEnergy())

        free_copy = chem.Mol(embedded_h)
        props_f = allchem.MMFFGetMoleculeProperties(free_copy, mmffVariant="MMFF94s")
        if props_f is None:
            return round(e_constrained, 3), None
        ff_f = allchem.MMFFGetMoleculeForceField(free_copy, props_f)
        if ff_f is None:
            return round(e_constrained, 3), None
        ff_f.Minimize(maxIts=250)
        e_free = float(ff_f.CalcEnergy())
        strain = max(0.0, e_constrained - e_free)
        return round(e_constrained, 3), round(strain, 3)
    except Exception:
        return None, None


def screen_fragment_candidates(
    frag_a_path: str | Path,
    *,
    frag_b_path: str | Path | None = None,
    pdb_path: str | Path | None = None,
    smiles_list: list[str] | None = None,
    smiles_file: str | Path | None = None,
    clash_cutoff: float = 2.2,
    max_seconds: float = 30.0,
    top: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Fast local 3D constrained pre-screening of candidate fragment-linking/growing SMILES."""
    rdk = try_import_rdkit()
    if rdk is None:
        return missing_dependency_payload(
            package="rdkit",
            command="md-fragment screen",
            detail="RDKit is required for constrained 3D fragment-anchored screening.",
        )

    from .complex import (
        _compare_ifp_sets,
        _extract_protein_aromatic_rings,
        compute_geometric_ifp_from_records,
    )

    t0 = time.monotonic()
    chem = rdk["Chem"]
    allchem = rdk["AllChem"]

    mol_a = _load_rdkit_3d_frag(rdk, frag_a_path)
    frag_mols: list[tuple[str, Any]] = [("frag_a", mol_a)]
    if frag_b_path is not None:
        mol_b = _load_rdkit_3d_frag(rdk, frag_b_path)
        frag_mols.append(("frag_b", mol_b))
        core_mol = chem.CombineMols(mol_a, mol_b)
    else:
        core_mol = mol_a

    protein: list[AtomRecord] = []
    metals: list[AtomRecord] = []
    prot_grid: SpatialGrid | None = None
    metal_grid: SpatialGrid | None = None
    prot_rings: list[dict[str, Any]] | None = None
    ref_contact_set: set[str] = set()

    if pdb_path is not None:
        raw_rec = parse_structure(pdb_path)
        protein = [
            a
            for a in raw_rec
            if not a.is_hydrogen
            and a.resname not in SOLVENT_RESNAMES
            and (not a.is_hetatm or a.resname in COFACTOR_RESNAMES)
        ]
        metals = [
            a
            for a in raw_rec
            if a.is_hetatm and (a.element in METAL_ELEMENTS or a.resname in METAL_ELEMENTS)
        ]
        if protein:
            prot_grid = SpatialGrid([a.xyz for a in protein], cell_size=4.5)
            metal_grid = SpatialGrid([m.xyz for m in metals], cell_size=3.5) if metals else None
            prot_rings = _extract_protein_aromatic_rings(protein)
            for _, fm in frag_mols:
                f_rec = rdkit_mol_to_mol_record(fm)
                f_ifp = compute_geometric_ifp_from_records(
                    protein,
                    metals,
                    f_rec,
                    prot_grid=prot_grid,
                    metal_grid=metal_grid,
                    prot_rings=prot_rings,
                )
                ref_contact_set.update(f_ifp["fingerprint"])

    raw_inputs: list[tuple[str, str | None]] = []
    for s in smiles_list or []:
        sc = s.strip()
        if sc:
            raw_inputs.append((sc, None))
    if smiles_file is not None:
        raw_inputs.extend(parse_smiles_lines(smiles_file))

    seen_can: set[str] = set()
    scored: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    timed_out = False
    evaluated = 0

    for idx_in, (raw_smi, label) in enumerate(raw_inputs):
        if time.monotonic() - t0 >= max_seconds:
            timed_out = True
            break
        cand = chem.MolFromSmiles(raw_smi)
        if cand is None:
            rejected.append({"input_smiles": raw_smi, "label": label, "reason": "INVALID_SMILES"})
            continue
        can = chem.MolToSmiles(cand, canonical=True)
        if can in seen_can:
            continue
        seen_can.add(can)
        evaluated += 1

        match_counts = {name: _distinct_substruct_match_count(cand, fm) for name, fm in frag_mols}
        if any(cnt == 0 for cnt in match_counts.values()):
            rejected.append({
                "smiles": can,
                "label": label,
                "reason": "FRAGMENT_NOT_INCORPORATED",
                "distinct_substructure_matches": match_counts,
            })
            continue
        dup_risk = any(cnt > 1 for cnt in match_counts.values())

        try:
            mol_h = chem.AddHs(cand)
            embedded = allchem.ConstrainedEmbed(mol_h, core_mol, randomseed=int(seed) + idx_in)
        except Exception:
            rejected.append({
                "smiles": can,
                "label": label,
                "reason": "CONSTRAINED_EMBED_FAILED",
                "distinct_substructure_matches": match_counts,
            })
            continue

        match_h = embedded.GetSubstructMatch(core_mol)
        if not match_h:
            rejected.append({"smiles": can, "label": label, "reason": "CORE_MATCH_LOST"})
            continue
        e_constrained, strain_kcal = _mmff_strain_and_relax(rdk, embedded, set(match_h))

        no_h = chem.RemoveHs(embedded)
        conf = no_h.GetConformer()
        core_conf = core_mol.GetConformer()
        match = no_h.GetSubstructMatch(core_mol)
        if not match:
            rejected.append({"smiles": can, "label": label, "reason": "CORE_MATCH_LOST"})
            continue
        sq_sum = 0.0
        for ci, mi in enumerate(match):
            p1 = core_conf.GetAtomPosition(ci)
            p2 = conf.GetAtomPosition(mi)
            sq_sum += (p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2
        core_rmsd = math.sqrt(sq_sum / len(match))

        clash_count = 0
        min_clearance = float("inf")
        contact_recall: float | None = None
        contact_jaccard: float | None = None
        lost_contacts: list[str] = []
        extra_contacts: list[str] = []

        if prot_grid is not None:
            core_set = set(match)
            for ai in range(no_h.GetNumAtoms()):
                if ai in core_set:
                    continue
                p = conf.GetAtomPosition(ai)
                d, _ = prot_grid.min_distance((p.x, p.y, p.z), 8.0)
                if d < min_clearance:
                    min_clearance = d
                if d < clash_cutoff:
                    clash_count += 1
            if ref_contact_set:
                c_rec = rdkit_mol_to_mol_record(no_h)
                c_ifp = compute_geometric_ifp_from_records(
                    protein,
                    metals,
                    c_rec,
                    prot_grid=prot_grid,
                    metal_grid=metal_grid,
                    prot_rings=prot_rings,
                )
                comp = _compare_ifp_sets(ref_contact_set, set(c_ifp["fingerprint"]))
                contact_recall = comp["reference_contact_recall"]
                contact_jaccard = comp["jaccard_similarity"]
                lost_contacts = comp["lost"]
                extra_contacts = comp["gained"][:8]

        passes_hard = bool(
            (not dup_risk)
            and clash_count == 0
            and core_rmsd <= 1.0
            and (strain_kcal is None or strain_kcal <= 15.0)
        )
        scored.append({
            "smiles": can,
            "label": label,
            "passes_hard_gates": passes_hard,
            "distinct_substructure_matches": match_counts,
            "duplicate_match_risk": dup_risk,
            "core_rmsd_A": round(core_rmsd, 4),
            "constrained_energy_kcal_mol": e_constrained,
            "strain_kcal_mol": strain_kcal,
            "clash_count": clash_count,
            "min_receptor_clearance_A": round(min_clearance, 3) if math.isfinite(min_clearance) else None,
            "contact_recall": contact_recall,
            "contact_jaccard": contact_jaccard,
            "lost_contacts": lost_contacts,
            "extra_contacts": extra_contacts,
        })

    scored.sort(
        key=lambda c: (
            not c["passes_hard_gates"],
            c["duplicate_match_risk"],
            c["clash_count"],
            999.0 if c["strain_kcal_mol"] is None else max(0.0, c["strain_kcal_mol"] - 10.0),
            -(c["contact_recall"] if c["contact_recall"] is not None else 0.0),
            -(c["contact_jaccard"] if c["contact_jaccard"] is not None else 0.0),
            c["core_rmsd_A"],
            c["smiles"],
        )
    )
    return {
        "ok": True,
        "schema": "md-fragment-screen/1",
        "frag_a": str(Path(frag_a_path).resolve()),
        "frag_b": str(Path(frag_b_path).resolve()) if frag_b_path else None,
        "pdb": str(Path(pdb_path).resolve()) if pdb_path else None,
        "reference_contact_count": len(ref_contact_set),
        "total_input_count": len(raw_inputs),
        "evaluated_count": evaluated,
        "scored_count": len(scored),
        "passing_hard_gates_count": sum(1 for c in scored if c["passes_hard_gates"]),
        "rejected_count": len(rejected),
        "timed_out": timed_out,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "candidates": scored[: max(1, int(top))],
        "rejected": rejected[:20],
    }


def check_fragment_incorporation(
    frag_paths: list[str | Path],
    *,
    smiles_list: list[str] | None = None,
    smiles_file: str | Path | None = None,
) -> dict[str, Any]:
    """Fast 2D substructure check verifying exact fragment incorporation & duplicate-match risk."""
    rdk = try_import_rdkit()
    if rdk is None:
        return missing_dependency_payload(
            package="rdkit",
            command="md-fragment check-incorporation",
            detail="RDKit is required for substructure fragment incorporation verification.",
        )

    chem = rdk["Chem"]
    if not frag_paths:
        raise ValueError("Provide at least one fragment SDF/PDB path.")
    frag_mols = [(Path(fp).name, _load_rdkit_3d_frag(rdk, fp)) for fp in frag_paths]

    raw_inputs: list[tuple[str, str | None]] = []
    for s in smiles_list or []:
        sc = s.strip()
        if sc:
            raw_inputs.append((sc, None))
    if smiles_file is not None:
        raw_inputs.extend(parse_smiles_lines(smiles_file))

    results: list[dict[str, Any]] = []
    for raw_smi, label in raw_inputs:
        mol = chem.MolFromSmiles(raw_smi)
        if mol is None:
            results.append({"input_smiles": raw_smi, "label": label, "valid": False, "incorporated": False})
            continue
        can = chem.MolToSmiles(mol, canonical=True)
        counts = {name: _distinct_substruct_match_count(mol, fm) for name, fm in frag_mols}
        incorporated = all(c >= 1 for c in counts.values())
        dup_risk = any(c > 1 for c in counts.values())
        results.append({
            "smiles": can,
            "label": label,
            "valid": True,
            "incorporated": incorporated,
            "distinct_substructure_matches": counts,
            "duplicate_match_risk": dup_risk,
            "clean_unique_match": incorporated and not dup_risk,
        })

    return {
        "ok": True,
        "schema": "md-fragment-incorporation/1",
        "fragments": [str(Path(fp).resolve()) for fp in frag_paths],
        "total_count": len(results),
        "incorporated_count": sum(1 for r in results if r.get("incorporated")),
        "clean_unique_match_count": sum(1 for r in results if r.get("clean_unique_match")),
        "results": results,
    }


def _resolve_frag_pair(
    frag_a: str | None,
    frag_b: str | None,
    fragments: list[str] | None,
) -> tuple[str, str | None]:
    if frag_a:
        return frag_a, frag_b
    if fragments:
        return fragments[0], (fragments[1] if len(fragments) > 1 else frag_b)
    raise ValueError("Provide --frag-a (and optional --frag-b) or --fragments PATH [PATH].")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-fragment",
        description="Stateless 3D fragment geometry measurement and ConstrainedEmbed linker/growth CLI.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_geo = sub.add_parser("geometry", help="Measure pure-Python 3D distance, angles, and exit-vector gaps for 1 or 2 fragments.")
    p_geo.add_argument("--frag-a", default=None, help="First positioned fragment SDF/PDB path.")
    p_geo.add_argument("--frag-b", default=None, help="Optional second positioned fragment SDF/PDB path.")
    p_geo.add_argument("--fragments", nargs="+", default=None, help="Alias for --frag-a [--frag-b] positioned fragment paths.")
    p_geo.add_argument("--pdb", "--receptor", dest="pdb", default=None, help="Optional receptor pocket PDB/CIF for steric clearance.")
    p_geo.add_argument("--max-gap", type=float, default=12.0, help="Max inter-fragment attachment gap in Angstroms (default: 12.0).")
    p_geo.add_argument("--clash-cutoff", type=float, default=2.6, help="Steric clash cutoff in Angstroms (default: 2.6).")
    p_geo.add_argument("--top", type=int, default=15, help="Max attachment sites or pairs to report (default: 15).")
    p_geo.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_link = sub.add_parser("link", help="RDKit ConstrainedEmbed linker enumeration & pocket clash check.")
    p_link.add_argument("--frag-a", required=True, help="First positioned fragment SDF path.")
    p_link.add_argument("--frag-b", required=True, help="Second positioned fragment SDF path.")
    p_link.add_argument("--pdb", default=None, help="Optional receptor pocket PDB/CIF.")
    p_link.add_argument("--atom-a", type=int, default=None, help="Optional 0-based attachment atom index on frag A.")
    p_link.add_argument("--atom-b", type=int, default=None, help="Optional 0-based attachment atom index on frag B.")
    p_link.add_argument("--max-candidates", type=int, default=25, help="Max candidates to return (default: 25).")
    p_link.add_argument("--clash-cutoff", type=float, default=2.2, help="Steric clash cutoff in Angstroms (default: 2.2).")
    p_link.add_argument("--seed", type=int, default=42, help="Random seed for ConstrainedEmbed (default: 42).")
    p_link.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_grow = sub.add_parser("grow", help="RDKit ConstrainedEmbed single-fragment growth & pocket clash check.")
    p_grow.add_argument("--frag", required=True, help="Positioned fragment SDF path.")
    p_grow.add_argument("--pdb", default=None, help="Optional receptor pocket PDB/CIF.")
    p_grow.add_argument("--atom", type=int, default=None, help="Optional 0-based attachment atom index.")
    p_grow.add_argument("--max-candidates", type=int, default=25, help="Max candidates to return (default: 25).")
    p_grow.add_argument("--clash-cutoff", type=float, default=2.2, help="Steric clash cutoff in Angstroms (default: 2.2).")
    p_grow.add_argument("--seed", type=int, default=42, help="Random seed for ConstrainedEmbed (default: 42).")
    p_grow.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_scr = sub.add_parser("screen", help="Fast local 3D constrained pre-screening of candidate fragment-linking/growing SMILES.")
    p_scr.add_argument("--frag-a", default=None, help="First positioned fragment SDF/PDB path.")
    p_scr.add_argument("--frag-b", default=None, help="Optional second positioned fragment SDF/PDB path.")
    p_scr.add_argument("--fragments", nargs="+", default=None, help="Alias for --frag-a [--frag-b] positioned fragment paths.")
    p_scr.add_argument("--pdb", "--receptor", dest="pdb", default=None, help="Optional receptor pocket PDB/CIF for steric clash & contact retention.")
    p_scr.add_argument("--smiles", action="append", default=[], help="Candidate SMILES (repeatable).")
    p_scr.add_argument("--smiles-file", default=None, help="File with candidate SMILES (one per line).")
    p_scr.add_argument("--clash-cutoff", type=float, default=2.2, help="Receptor steric clash cutoff in Angstroms (default: 2.2).")
    p_scr.add_argument("--max-seconds", type=float, default=30.0, help="Wall-clock budget cap in seconds (default: 30.0).")
    p_scr.add_argument("--top", type=int, default=20, help="Max ranked candidates to return (default: 20).")
    p_scr.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p_scr.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_inc = sub.add_parser("check-incorporation", help="Fast substructure check verifying fragment incorporation & unique match count.")
    p_inc.add_argument("--frag-a", default=None, help="First fragment SDF/PDB path.")
    p_inc.add_argument("--frag-b", default=None, help="Optional second fragment SDF/PDB path.")
    p_inc.add_argument("--fragments", nargs="+", default=None, help="One or more fragment SDF/PDB paths.")
    p_inc.add_argument("--smiles", action="append", default=[], help="Candidate SMILES (repeatable).")
    p_inc.add_argument("--smiles-file", default=None, help="File with candidate SMILES (one per line).")
    p_inc.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.subcommand == "geometry":
            fa, fb = _resolve_frag_pair(args.frag_a, args.frag_b, args.fragments)
            result = analyze_fragment_geometry(
                fa,
                frag_b_path=fb,
                pdb_path=args.pdb,
                max_gap=args.max_gap,
                clash_cutoff=args.clash_cutoff,
                top=args.top,
            )
        elif args.subcommand == "link":
            result = link_fragments(
                args.frag_a,
                args.frag_b,
                pdb_path=args.pdb,
                atom_a=args.atom_a,
                atom_b=args.atom_b,
                max_candidates=args.max_candidates,
                clash_cutoff=args.clash_cutoff,
                seed=args.seed,
            )
        elif args.subcommand == "grow":
            result = grow_fragment(
                args.frag,
                pdb_path=args.pdb,
                atom_idx=args.atom,
                max_candidates=args.max_candidates,
                clash_cutoff=args.clash_cutoff,
                seed=args.seed,
            )
        elif args.subcommand == "screen":
            fa, fb = _resolve_frag_pair(args.frag_a, args.frag_b, args.fragments)
            result = screen_fragment_candidates(
                fa,
                frag_b_path=fb,
                pdb_path=args.pdb,
                smiles_list=args.smiles,
                smiles_file=args.smiles_file,
                clash_cutoff=args.clash_cutoff,
                max_seconds=args.max_seconds,
                top=args.top,
                seed=args.seed,
            )
        elif args.subcommand == "check-incorporation":
            fps: list[str | Path] = []
            if args.fragments:
                fps.extend(args.fragments)
            else:
                if args.frag_a:
                    fps.append(args.frag_a)
                if args.frag_b:
                    fps.append(args.frag_b)
            result = check_fragment_incorporation(
                fps,
                smiles_list=args.smiles,
                smiles_file=args.smiles_file,
            )
        else:
            result = {"ok": False, "error": "UNKNOWN_SUBCOMMAND", "subcommand": args.subcommand}
    except Exception as exc:
        emit_json({"ok": False, "error": type(exc).__name__, "detail": str(exc)})
        return 1

    emit_json(result)
    if result.get("ok"):
        return 0
    return 2 if result.get("error") == "MISSING_DEPENDENCY" else 1


if __name__ == "__main__":
    sys.exit(main())
