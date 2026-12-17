"""``md-complex`` -- Pure-Python 3D protein-ligand IFP, diff, Kabsch RMSD, and Boltz-2 spec CLI.

Subcommands:
  - ``interactions``: 6-class 3D protein-ligand interaction fingerprint
    (hbond, hydrophobic, pi_stacking, salt_bridge, halogen, metal) from PDB/CIF + ligand.
  - ``diff``: compare reference complex vs candidate complex IFPs (Jaccard/Tanimoto
    similarity, preserved vs lost vs gained contacts).
  - ``pose-rmsd``: exact pure-Python Horn quaternion Kabsch & in-place heavy-atom
    RMSD between placed fragment SDF/PDB(s) and a candidate 3D pose.
  - ``boltz-spec``: generic Boltz-2 YAML/JSON specification generator from explicit
    ``--sequence`` / ``--pdb``, ``--smiles``, and optional ``--pocket-residues`` / ``--msa``.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import io
import json
import math
import re
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ._common import (
    AA3_TO_1,
    COFACTOR_RESNAMES,
    METAL_ELEMENTS,
    PROTEIN_AROMATIC_RINGS,
    SOLVENT_RESNAMES,
    AtomRecord,
    MolRecord,
    SpatialGrid,
    Vec3,
    build_adjacency,
    emit_json,
    extract_pdb_sequences,
    find_planar_rings,
    find_subgraph_mappings,
    fit_plane,
    infer_bonds_by_distance,
    kabsch_align,
    mat3_vec,
    missing_dependency_payload,
    parse_ligand_file,
    parse_smiles_lines,
    parse_structure,
    rdkit_mol_to_mol_record,
    try_import_rdkit,
    v_add,
    v_angle_deg,
    v_dist,
    v_dot,
    v_sub,
    v_unit,
)

IFP_CLASSES: tuple[str, ...] = (
    "hbond",
    "hydrophobic",
    "pi_stacking",
    "pi_cation",
    "salt_bridge",
    "halogen",
    "metal",
)

_PROT_ANION_ATOMS = frozenset({("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")})
_PROT_CATION_ATOMS = frozenset(
    {
        ("LYS", "NZ"),
        ("ARG", "NH1"),
        ("ARG", "NH2"),
        ("ARG", "NE"),
        ("HIS", "ND1"),
        ("HIS", "NE2"),
        ("HIP", "ND1"),
        ("HIP", "NE2"),
    }
)
_PROT_POLAR_SIDECHAIN = frozenset(
    {
        ("SER", "OG"),
        ("THR", "OG1"),
        ("TYR", "OH"),
        ("TRP", "NE1"),
        ("ASN", "ND2"),
        ("ASN", "OD1"),
        ("GLN", "NE2"),
        ("GLN", "OE1"),
        ("ASP", "OD1"),
        ("ASP", "OD2"),
        ("GLU", "OE1"),
        ("GLU", "OE2"),
        ("HIS", "ND1"),
        ("HIS", "NE2"),
        ("HID", "ND1"),
        ("HID", "NE2"),
        ("HIE", "ND1"),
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
_PROT_HYDROPHOBIC_RES = frozenset({"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "TYR", "CYS"})
_HALOGEN_SIGMA_ELEMENTS = frozenset({"CL", "BR", "I"})


def _split_complex_atoms(
    atoms: list[AtomRecord],
    *,
    ligand_resname: str | None = None,
    ligand_chain: str | None = None,
) -> tuple[list[AtomRecord], list[AtomRecord], MolRecord]:
    """Split complex structure into (protein_atoms, metal_atoms, ligand_mol)."""
    protein: list[AtomRecord] = []
    metals: list[AtomRecord] = []
    lig_atoms: list[AtomRecord] = []

    want_res = ligand_resname.upper() if ligand_resname else None
    for a in atoms:
        if a.is_hydrogen or a.resname in SOLVENT_RESNAMES:
            continue
        if a.is_hetatm and (a.element in METAL_ELEMENTS or a.resname in METAL_ELEMENTS):
            metals.append(a)
        elif a.is_hetatm and a.resname in COFACTOR_RESNAMES and (want_res is None or a.resname != want_res):
            protein.append(a)
        elif not a.is_hetatm:
            protein.append(a)
        else:
            if (want_res is None or a.resname == want_res) and (ligand_chain is None or a.chain == ligand_chain):
                lig_atoms.append(a)

    bonds = infer_bonds_by_distance(lig_atoms) if lig_atoms else []
    return protein, metals, MolRecord(name=want_res or "ligand", atoms=lig_atoms, bonds=bonds)


def _classify_ligand_atoms(mol: MolRecord) -> dict[str, set[int]]:
    """Classify ligand heavy atoms into basic/acidic/hydrophobic/polar sets in pure Python."""
    adj = build_adjacency(len(mol.atoms), mol.bonds)
    basic_idx: set[int] = set()
    acidic_idx: set[int] = set()
    hydrophobic_idx: set[int] = set()
    polar_idx: set[int] = set()

    for idx, atom in enumerate(mol.atoms):
        if atom.is_hydrogen:
            continue
        nbrs = [(nb, order) for nb, order in adj.get(idx, []) if not mol.atoms[nb].is_hydrogen]
        elem = atom.element

        if elem in ("N", "O"):
            polar_idx.add(idx)

        # Positive / basic ligand atom
        if atom.formal_charge > 0:
            basic_idx.add(idx)
        elif elem == "N":
            # Amine / amidine / guanidine N (exclude amide/sulfonamide/nitro N)
            attached_to_carbonyl_or_sulfonyl = False
            for nb, _ in nbrs:
                nb_atom = mol.atoms[nb]
                if nb_atom.element in ("C", "S"):
                    for nb2, ord2 in adj.get(nb, []):
                        if nb2 != idx and mol.atoms[nb2].element == "O" and (ord2 >= 2 or nb_atom.element == "S"):
                            attached_to_carbonyl_or_sulfonyl = True
                            break
                if nb_atom.element == "O":
                    attached_to_carbonyl_or_sulfonyl = True
            if not attached_to_carbonyl_or_sulfonyl:
                basic_idx.add(idx)

        # Negative / acidic ligand atom
        if atom.formal_charge < 0:
            acidic_idx.add(idx)
        elif elem == "O":
            for nb, _ in nbrs:
                nb_atom = mol.atoms[nb]
                if nb_atom.element in ("C", "S", "P"):
                    o_count = sum(1 for nb2, _ in adj.get(nb, []) if mol.atoms[nb2].element == "O")
                    if o_count >= 2:
                        acidic_idx.add(idx)
                        break

        # Hydrophobic carbon (not bonded to >=2 polar atoms, not carbonyl C=O)
        if elem == "C":
            polar_nbrs = sum(1 for nb, _ in nbrs if mol.atoms[nb].element in ("N", "O", "F"))
            has_double_o = any(mol.atoms[nb].element == "O" and ord_ >= 2 for nb, ord_ in nbrs)
            if polar_nbrs <= 1 and not has_double_o:
                hydrophobic_idx.add(idx)
        elif elem in ("CL", "BR", "I"):
            hydrophobic_idx.add(idx)

    return {
        "basic": basic_idx,
        "acidic": acidic_idx,
        "hydrophobic": hydrophobic_idx,
        "polar": polar_idx,
    }


def _extract_protein_aromatic_rings(protein: list[AtomRecord]) -> list[dict[str, Any]]:
    res_atoms: dict[tuple[str, int, str], dict[str, Vec3]] = defaultdict(dict)
    for a in protein:
        res_atoms[(a.chain, a.resseq, a.resname)][a.name] = a.xyz
    rings: list[dict[str, Any]] = []
    for (chain, resseq, resname), amap in res_atoms.items():
        rdefs = PROTEIN_AROMATIC_RINGS.get(resname)
        if not rdefs:
            continue
        for rnames in rdefs:
            pts = [amap[an] for an in rnames if an in amap]
            if len(pts) >= 5:
                ctr, normal, _ = fit_plane(pts)
                rings.append(
                    {
                        "chain": chain,
                        "resseq": resseq,
                        "resname": resname,
                        "res_id": f"{chain}:{resname}{resseq}",
                        "center": ctr,
                        "normal": normal,
                    }
                )
    return rings


def _try_import_plip() -> dict[str, Any] | None:
    """Lazily import PLIP when installed; never required by core stdlib path."""
    try:
        from plip.basic import config as plip_config
        from plip.structure.preparation import PDBComplex
    except Exception:
        return None
    return {"PDBComplex": PDBComplex, "config": plip_config}


def _natural_sort_key(path: Path) -> list[Any]:
    parts = re.split(r"(\d+)", path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _discover_model_files(directory: Path, *, max_models: int = 25) -> list[Path]:
    """Find structure pose files (*.cif / *.pdb) under a predictions directory."""
    found: list[Path] = []
    for ext in ("*.cif", "*.pdb"):
        for p in directory.rglob(ext):
            if not p.is_file():
                continue
            low = p.name.lower()
            if low.startswith("plipfixed.") or low.endswith("_protonated.pdb"):
                continue
            found.append(p.resolve())
    found = sorted(set(found), key=_natural_sort_key)
    return found[:max_models]


def _load_model_confidences(directory: Path) -> dict[str, float]:
    """Read optional co-folding confidence_*.json scores indexed by model index token (e.g. 'model_0')."""
    scores: dict[str, float] = {}
    for p in directory.rglob("confidence*.json"):
        if not p.is_file():
            continue
        m = re.search(r"(model_\d+)", p.name)
        if m is None:
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        for key in ("confidence_score", "iptm", "complex_plddt", "ptm"):
            val = data.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                scores[m.group(1)] = round(float(val), 4)
                break
    return scores


def _model_confidence_for_file(mf: Path, conf_map: dict[str, float]) -> float | None:
    m = re.search(r"(model_\d+)", mf.name)
    if m is not None and m.group(1) in conf_map:
        return conf_map[m.group(1)]
    return None


def _format_pdb_atom_line(
    rec: str,
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resseq: int,
    xyz: Vec3,
    element: str,
    formal_charge: int = 0,
) -> str:
    aname = f" {name:<3}" if len(name) < 4 else name[:4]
    ch = (chain or "A")[0]
    rname = (resname or "LIG")[:3].rjust(3)
    elem = (element or "C")[:2].rjust(2)
    chg_s = "  "
    if formal_charge > 0:
        chg_s = f"{min(abs(formal_charge), 9)}+"
    elif formal_charge < 0:
        chg_s = f"{min(abs(formal_charge), 9)}-"
    return (
        f"{rec:<6}{serial % 100000:>5} {aname} {rname} {ch:1}{resseq % 10000:>4}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00          {elem}{chg_s}"
    )


def _write_complex_pdb_for_plip(
    out_pdb: Path,
    *,
    receptor_atoms: list[AtomRecord],
    ligand_mol: MolRecord | None = None,
) -> None:
    """Serialize receptor + optional ligand (with CONECT records) into clean PDB for PLIP."""
    lines: list[str] = []
    serial = 1
    for a in receptor_atoms:
        if a.resname in SOLVENT_RESNAMES:
            continue
        rec = "HETATM" if a.is_hetatm else "ATOM"
        lines.append(
            _format_pdb_atom_line(
                rec,
                serial,
                a.name,
                a.resname,
                a.chain,
                a.resseq,
                a.xyz,
                a.element,
                a.formal_charge,
            )
        )
        serial += 1

    if lines:
        lines.append("TER")

    lig_serials: dict[int, int] = {}
    if ligand_mol is not None:
        used_chains = {a.chain for a in receptor_atoms if not a.is_hetatm}
        lig_chain = "L" if "L" not in used_chains else "Z"
        for idx, a in enumerate(ligand_mol.atoms):
            aname = a.name if a.name else f"{a.element}{idx + 1}"
            lig_serials[idx] = serial
            lines.append(
                _format_pdb_atom_line(
                    "HETATM",
                    serial,
                    aname,
                    "LIG",
                    lig_chain,
                    1,
                    a.xyz,
                    a.element,
                    a.formal_charge,
                )
            )
            serial += 1
        bonds = ligand_mol.bonds if ligand_mol.bonds else infer_bonds_by_distance(ligand_mol.atoms)
        adj: dict[int, list[int]] = defaultdict(list)
        for b in bonds:
            if b.a1 in lig_serials and b.a2 in lig_serials:
                s1 = lig_serials[b.a1]
                s2 = lig_serials[b.a2]
                adj[s1].append(s2)
                adj[s2].append(s1)
        for s1 in sorted(adj):
            nbrs = sorted(set(adj[s1]))
            for i in range(0, len(nbrs), 4):
                chunk = "".join(f"{nb:>5}" for nb in nbrs[i : i + 4])
                lines.append(f"CONECT{s1:>5}{chunk}")

    lines.append("END")
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _extract_chain_residues(atoms: list[AtomRecord]) -> dict[str, list[tuple[int, str, str]]]:
    """Return ordered ``{chain: [(resseq, aa1, resname), ...]}`` for polymer protein residues."""
    by_chain: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    seen: set[tuple[str, int]] = set()
    for a in atoms:
        if a.is_hetatm or a.is_hydrogen:
            continue
        aa1 = AA3_TO_1.get(a.resname)
        if aa1 is None:
            continue
        key = (a.chain, a.resseq)
        if key in seen:
            continue
        seen.add(key)
        by_chain[a.chain].append((a.resseq, aa1, a.resname))
    return dict(by_chain)


def _build_residue_mapping(
    ref_atoms: list[AtomRecord],
    cand_atoms: list[AtomRecord],
) -> tuple[dict[tuple[str, int], tuple[str, int, str]], bool]:
    """Map candidate ``(chain, resseq)`` -> reference ``(chain, resseq, resname)``.

    Automatically bridges experimental crystal PDB residue numbering vs 1-based
    SEQRES numbering emitted by co-folding engines (Boltz-2, AlphaFold3, Chai-1).
    Returns ``(mapping, non_identity_applied)``.
    """
    ref_chains = _extract_chain_residues(ref_atoms)
    cand_chains = _extract_chain_residues(cand_atoms)
    if not ref_chains or not cand_chains:
        return {}, False

    mapping: dict[tuple[str, int], tuple[str, int, str]] = {}
    non_identity = False
    used_ref_chains: set[str] = set()

    for c_ch, c_res in cand_chains.items():
        c_seq = "".join(aa for _, aa, _ in c_res)
        if not c_seq:
            continue

        # Prefer identical chain ID if sequence matches well; otherwise pick best sequence match
        best_r_ch: str | None = None
        best_score = 0.0
        best_blocks: list[tuple[int, int, int]] = []
        for r_ch, r_res in ref_chains.items():
            if r_ch in used_ref_chains and len(ref_chains) >= len(cand_chains):
                continue
            r_seq = "".join(aa for _, aa, _ in r_res)
            if not r_seq:
                continue
            sm = difflib.SequenceMatcher(None, r_seq, c_seq, autojunk=False)
            blocks = [b for b in sm.get_matching_blocks() if b.size > 0]
            matched = sum(b.size for b in blocks)
            denom = max(1, min(len(r_seq), len(c_seq)))
            score = matched / denom + (0.01 if r_ch == c_ch else 0.0)
            if score > best_score:
                best_score = score
                best_r_ch = r_ch
                best_blocks = [(b.a, b.b, b.size) for b in blocks]

        if best_r_ch is None or best_score < 0.55:
            continue
        used_ref_chains.add(best_r_ch)
        r_res = ref_chains[best_r_ch]

        # Check whether raw (chain, resseq, aa) already agrees >= 75%
        r_by_num = {rseq: (aa, rname) for rseq, aa, rname in r_res}
        direct_hits = sum(
            1 for rseq, aa, _ in c_res if rseq in r_by_num and r_by_num[rseq][0] == aa
        )
        if best_r_ch == c_ch and direct_hits >= 0.75 * min(len(r_res), len(c_res)):
            for rseq, _aa, _ in c_res:
                if rseq in r_by_num:
                    mapping[(c_ch, rseq)] = (best_r_ch, rseq, r_by_num[rseq][1])
            continue

        for a_start, b_start, size in best_blocks:
            for offset in range(size):
                r_rseq, _, r_rname = r_res[a_start + offset]
                c_rseq, _, _ = c_res[b_start + offset]
                mapping[(c_ch, c_rseq)] = (best_r_ch, r_rseq, r_rname)
                if best_r_ch != c_ch or r_rseq != c_rseq:
                    non_identity = True

    return mapping, non_identity


def _compute_plip_interactions(
    *,
    complex_path: Path | None,
    receptor_path: Path | None,
    ligand_path: Path | None,
    ligand_resname: str | None,
    ligand_chain: str | None,
    protein_atoms: list[AtomRecord],
    ligand_mol: MolRecord,
    source_desc: dict[str, str],
) -> dict[str, Any] | None:
    """Compute PLIP interaction fingerprint; returns None if PLIP unavailable or finds no ligand."""
    plip_mod = _try_import_plip()
    if plip_mod is None:
        return None

    pdb_complex_cls = plip_mod["PDBComplex"]
    plip_cfg = plip_mod["config"]

    with tempfile.TemporaryDirectory(prefix="md_plip_") as tmpd:
        tmp = Path(tmpd)
        if complex_path is not None and ligand_path is None and complex_path.suffix.lower() == ".pdb":
            in_pdb = complex_path
        else:
            in_pdb = tmp / "complex_for_plip.pdb"
            if complex_path is not None and ligand_path is None:
                all_atoms = parse_structure(complex_path)
                prot, metals, lig_m = _split_complex_atoms(
                    all_atoms, ligand_resname=ligand_resname, ligand_chain=ligand_chain
                )
                _write_complex_pdb_for_plip(
                    in_pdb,
                    receptor_atoms=prot + metals,
                    ligand_mol=lig_m if lig_m.atoms else None,
                )
            else:
                rec_all = parse_structure(receptor_path or complex_path)  # type: ignore[arg-type]
                rec_clean = [
                    a
                    for a in rec_all
                    if not a.is_hetatm
                    or a.element in METAL_ELEMENTS
                    or a.resname in METAL_ELEMENTS
                    or a.resname in COFACTOR_RESNAMES
                ]
                _write_complex_pdb_for_plip(in_pdb, receptor_atoms=rec_clean, ligand_mol=ligand_mol)

        plip_cfg.NOFIXFILE = True
        plip_cfg.QUIET = True
        mc = pdb_complex_cls()
        mc.output_path = str(tmp)
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            mc.load_pdb(str(in_pdb))
            mc.analyze()

        want_res = ligand_resname.upper() if ligand_resname else None
        candidates: list[tuple[int, int, str, Any]] = []
        for site_key, iset in mc.interaction_sets.items():
            parts = str(site_key).split(":")
            s_res = parts[0].upper() if len(parts) >= 1 else ""
            s_ch = parts[1] if len(parts) >= 2 else ""
            if s_res in SOLVENT_RESNAMES or s_res in METAL_ELEMENTS:
                continue
            if s_res in COFACTOR_RESNAMES and (want_res is None or s_res != want_res):
                continue
            if want_res is not None and s_res != want_res:
                continue
            if ligand_chain is not None and s_ch != ligand_chain:
                continue
            n_heavy = 0
            try:
                n_heavy = int(iset.ligand.mol.OBMol.NumHvyAtoms())
            except Exception:
                n_heavy = 0
            total_hits = (
                len(getattr(iset, "hbonds_pdon", []))
                + len(getattr(iset, "hbonds_ldon", []))
                + len(getattr(iset, "hydrophobic_contacts", []))
                + len(getattr(iset, "pistacking", []))
                + len(getattr(iset, "pication_laro", []))
                + len(getattr(iset, "pication_paro", []))
                + len(getattr(iset, "saltbridge_lneg", []))
                + len(getattr(iset, "saltbridge_pneg", []))
                + len(getattr(iset, "halogen_bonds", []))
                + len(getattr(iset, "metal_complexes", []))
            )
            candidates.append((n_heavy, total_hits, str(site_key), iset))

        if not candidates:
            return None

        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
        _, _, chosen_key, iset = candidates[0]

        contacts: list[dict[str, Any]] = []
        seen: set[tuple[str, int, str, str]] = set()

        def _push(cls: str, chain: str, resname: str, resseq: int, dist: float, tag: str = "") -> None:
            ch = str(chain or "A").strip() or "A"
            rn = str(resname or "UNK").strip().upper()
            rs = int(resseq)
            dedup = (ch, rs, cls, tag)
            if dedup in seen:
                return
            seen.add(dedup)
            contacts.append(
                {
                    "class": cls,
                    "chain": ch,
                    "resname": rn,
                    "resseq": rs,
                    "key": f"{ch}:{rn}{rs}:{cls}",
                    "residue_class_key": f"{ch}:{rs}:{cls}",
                    "distance_A": round(float(dist), 3),
                }
            )

        for idx, h in enumerate(getattr(iset, "hbonds_pdon", []) + getattr(iset, "hbonds_ldon", [])):
            _push("hbond", h.reschain, h.restype, h.resnr, getattr(h, "distance_ad", 0.0), f"hb{idx}")
        for idx, h in enumerate(getattr(iset, "hydrophobic_contacts", [])):
            _push("hydrophobic", h.reschain, h.restype, h.resnr, getattr(h, "distance", 0.0), f"hy{idx}")
        for idx, h in enumerate(getattr(iset, "pistacking", [])):
            _push("pi_stacking", h.reschain, h.restype, h.resnr, getattr(h, "distance", 0.0), f"pi{idx}")
        for idx, h in enumerate(getattr(iset, "pication_laro", []) + getattr(iset, "pication_paro", [])):
            _push("pi_cation", h.reschain, h.restype, h.resnr, getattr(h, "distance", 0.0), f"pc{idx}")
        for idx, h in enumerate(getattr(iset, "saltbridge_lneg", []) + getattr(iset, "saltbridge_pneg", [])):
            _push("salt_bridge", h.reschain, h.restype, h.resnr, getattr(h, "distance", 0.0), f"sb{idx}")
        for idx, h in enumerate(getattr(iset, "halogen_bonds", [])):
            _push("halogen", h.reschain, h.restype, h.resnr, getattr(h, "distance", 0.0), f"ha{idx}")
        for idx, h in enumerate(getattr(iset, "metal_complexes", [])):
            _push("metal", h.reschain, h.restype, h.resnr, getattr(h, "distance", 0.0), f"me{idx}")

        contacts.sort(key=lambda c: (c["class"], c["chain"], c["resseq"], c["distance_A"]))
        fingerprint = sorted({c["key"] for c in contacts})
        residue_class_keys = sorted({c["residue_class_key"] for c in contacts})
        counts_by_class = {
            cls: len({c["residue_class_key"] for c in contacts if c["class"] == cls})
            for cls in IFP_CLASSES
        }
        return {
            "ok": True,
            "schema": "md-complex-ifp/1",
            "engine": "plip",
            "ligand_site_key": chosen_key,
            "source": source_desc,
            "ligand_heavy_atoms": len(ligand_mol.heavy_indices()),
            "interaction_count": len(fingerprint),
            "counts_by_class": counts_by_class,
            "fingerprint": fingerprint,
            "residue_class_keys": residue_class_keys,
            "contacts": contacts,
        }


def compute_geometric_ifp_from_records(
    protein: list[AtomRecord],
    metals: list[AtomRecord],
    lig: MolRecord,
    *,
    source_desc: dict[str, str] | None = None,
    prot_grid: SpatialGrid | None = None,
    metal_grid: SpatialGrid | None = None,
    prot_rings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute pure-Python 3D geometric IFP from already-parsed receptor/ligand records."""
    lig_heavy_idx = lig.heavy_indices()
    if not lig_heavy_idx:
        raise ValueError("No ligand heavy atoms found.")
    if not lig.bonds:
        lig.bonds = infer_bonds_by_distance(lig.atoms)
    lig_adj = build_adjacency(len(lig.atoms), lig.bonds)
    lig_classes = _classify_ligand_atoms(lig)

    if prot_grid is None:
        prot_grid = SpatialGrid([a.xyz for a in protein], cell_size=4.5)
    if metal_grid is None and metals:
        metal_grid = SpatialGrid([m.xyz for m in metals], cell_size=3.5)

    contacts: list[dict[str, Any]] = []
    seen_contact_keys: set[tuple[str, int, str, str, str]] = set()

    def _add_contact(
        cls: str,
        chain: str,
        resname: str,
        resseq: int,
        prot_atom: str,
        lig_atom: str,
        dist: float,
        extra: dict[str, Any] | None = None,
    ) -> None:
        dedup = (chain, resseq, cls, prot_atom, lig_atom)
        if dedup in seen_contact_keys:
            return
        seen_contact_keys.add(dedup)
        rec: dict[str, Any] = {
            "class": cls,
            "chain": chain,
            "resname": resname,
            "resseq": resseq,
            "key": f"{chain}:{resname}{resseq}:{cls}",
            "residue_class_key": f"{chain}:{resseq}:{cls}",
            "protein_atom": prot_atom,
            "ligand_atom": lig_atom,
            "distance_A": round(dist, 3),
        }
        if extra:
            rec.update(extra)
        contacts.append(rec)

    # Atom-pair interactions: HBond, Hydrophobic, SaltBridge, Halogen, Metal
    for li in lig_heavy_idx:
        la = lig.atoms[li]

        # 1. Metal coordination (receptor metal <-> ligand N/O/S/P)
        if metal_grid is not None and la.element in ("N", "O", "S", "P"):
            for mi, d in metal_grid.query_radius(la.xyz, 2.75):
                m = metals[mi]
                _add_contact("metal", m.chain, m.resname, m.resseq, m.name, la.name, d, {"metal_element": m.element})

        # Ligand metal <-> protein N/O/S
        if la.element in METAL_ELEMENTS:
            for pi, d in prot_grid.query_radius(la.xyz, 2.75):
                pa = protein[pi]
                if pa.element in ("N", "O", "S"):
                    _add_contact("metal", pa.chain, pa.resname, pa.resseq, pa.name, la.name, d, {"metal_element": la.element})

        for pi, d in prot_grid.query_radius(la.xyz, 4.1):
            pa = protein[pi]

            # 2. H-bond (<= 3.5 A between polar protein & ligand heavy atoms)
            if (
                d <= 3.5
                and li in lig_classes["polar"]
                and (
                    pa.name in ("N", "O", "OXT")
                    or (pa.resname, pa.name) in _PROT_POLAR_SIDECHAIN
                    or (pa.is_hetatm and pa.element in ("N", "O"))
                )
            ):
                _add_contact("hbond", pa.chain, pa.resname, pa.resseq, pa.name, la.name, d)

            # 3. Salt bridge (<= 4.0 A between opposite formal/ionizable groups)
            if d <= 4.0:
                if (pa.resname, pa.name) in _PROT_ANION_ATOMS and li in lig_classes["basic"]:
                    _add_contact(
                        "salt_bridge",
                        pa.chain,
                        pa.resname,
                        pa.resseq,
                        pa.name,
                        la.name,
                        d,
                        {"polarity": "protein_anion_ligand_cation"},
                    )
                elif (pa.resname, pa.name) in _PROT_CATION_ATOMS and li in lig_classes["acidic"]:
                    _add_contact(
                        "salt_bridge",
                        pa.chain,
                        pa.resname,
                        pa.resseq,
                        pa.name,
                        la.name,
                        d,
                        {"polarity": "protein_cation_ligand_anion"},
                    )

            # 4. Halogen bond (Cl/Br/I sigma-hole to protein O/N/S <= 3.7 A, C-X...Y >= 120 deg)
            if la.element in _HALOGEN_SIGMA_ELEMENTS and pa.element in ("O", "N", "S") and d <= 3.7:
                c_nbrs = [nb for nb, _ in lig_adj.get(li, []) if lig.atoms[nb].element == "C"]
                angle_ok = True
                angle_deg: float | None = None
                if c_nbrs:
                    c_xyz = lig.atoms[c_nbrs[0]].xyz
                    angle_deg = v_angle_deg(v_sub(c_xyz, la.xyz), v_sub(pa.xyz, la.xyz))
                    angle_ok = angle_deg >= 120.0
                if angle_ok:
                    extra = {"halogen": la.element}
                    if angle_deg is not None:
                        extra["cx_acceptor_angle_deg"] = round(angle_deg, 2)
                    _add_contact("halogen", pa.chain, pa.resname, pa.resseq, pa.name, la.name, d, extra)

            # 5. Hydrophobic contact (<= 4.0 A between apolar carbon/sulfur atoms)
            if (
                d <= 4.0
                and li in lig_classes["hydrophobic"]
                and (
                    (pa.element == "C" and pa.name not in ("C", "CA") and pa.resname in _PROT_HYDROPHOBIC_RES)
                    or (pa.element == "S" and pa.resname in ("MET", "CYS"))
                )
            ):
                _add_contact("hydrophobic", pa.chain, pa.resname, pa.resseq, pa.name, la.name, d)

    # 6. Pi-stacking (protein aromatic rings vs ligand planar 5/6-membered rings)
    if prot_rings is None:
        prot_rings = _extract_protein_aromatic_rings(protein)
    lig_rings = find_planar_rings(lig.atoms, lig.bonds)
    for pr in prot_rings:
        for lr_idx, lr in enumerate(lig_rings):
            d_ctr = v_dist(pr["center"], lr["center"])
            if d_ctr > 5.5:
                continue
            cos_n = abs(v_dot(pr["normal"], lr["normal"]))
            cos_n = max(-1.0, min(1.0, cos_n))
            plane_angle = math.degrees(math.acos(cos_n))
            u_cc = v_unit(v_sub(lr["center"], pr["center"]))
            offset_angle = math.degrees(math.acos(min(1.0, abs(v_dot(u_cc, pr["normal"]))))) if u_cc else 0.0

            stacking_type: str | None = None
            if plane_angle <= 30.0 and d_ctr <= 4.5 and offset_angle <= 45.0:
                stacking_type = "parallel"
            elif 60.0 <= plane_angle <= 90.0 and d_ctr <= 5.5:
                stacking_type = "t_shaped"
            if stacking_type is not None:
                _add_contact(
                    "pi_stacking",
                    pr["chain"],
                    pr["resname"],
                    pr["resseq"],
                    f"RING({pr['resname']})",
                    f"LIG_RING_{lr_idx}",
                    d_ctr,
                    {
                        "stacking_type": stacking_type,
                        "plane_angle_deg": round(plane_angle, 2),
                        "offset_angle_deg": round(offset_angle, 2),
                    },
                )

    contacts.sort(key=lambda c: (c["class"], c["chain"], c["resseq"], c["distance_A"]))
    fingerprint = sorted({c["key"] for c in contacts})
    residue_class_keys = sorted({c["residue_class_key"] for c in contacts})
    counts_by_class = {
        cls: len({c["residue_class_key"] for c in contacts if c["class"] == cls})
        for cls in IFP_CLASSES
    }

    return {
        "ok": True,
        "schema": "md-complex-ifp/1",
        "engine": "pure_python_3d",
        "source": source_desc or {},
        "ligand_heavy_atoms": len(lig_heavy_idx),
        "ligand_planar_rings": len(lig_rings),
        "interaction_count": len(fingerprint),
        "counts_by_class": counts_by_class,
        "fingerprint": fingerprint,
        "residue_class_keys": residue_class_keys,
        "contacts": contacts,
    }


def compute_complex_interactions(
    *,
    complex_path: str | Path | None = None,
    receptor_path: str | Path | None = None,
    ligand_path: str | Path | None = None,
    ligand_resname: str | None = None,
    ligand_chain: str | None = None,
    engine: str = "auto",
) -> dict[str, Any]:
    """Compute 3D protein-ligand interaction fingerprint (PLIP when available, else pure-Python 3D)."""
    if engine not in ("auto", "plip", "geometric"):
        raise ValueError(f"Unsupported engine {engine!r}; expected 'auto', 'plip', or 'geometric'.")

    cpath_obj = Path(complex_path).resolve() if complex_path is not None else None
    rpath_obj = Path(receptor_path).resolve() if receptor_path is not None else None
    lpath_obj = Path(ligand_path).resolve() if ligand_path is not None else None

    if cpath_obj is not None and lpath_obj is None:
        all_atoms = parse_structure(cpath_obj)
        protein, metals, lig = _split_complex_atoms(
            all_atoms,
            ligand_resname=ligand_resname,
            ligand_chain=ligand_chain,
        )
        source_desc = {"complex": str(cpath_obj)}
    elif (rpath_obj or cpath_obj) is not None and lpath_obj is not None:
        rpath = rpath_obj or cpath_obj
        assert rpath is not None
        raw_rec = parse_structure(rpath)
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
        lig = parse_ligand_file(lpath_obj, resname=ligand_resname, chain=ligand_chain)
        source_desc = {"receptor": str(rpath), "ligand": str(lpath_obj)}
    else:
        raise ValueError("Provide either --complex PATH or (--receptor PATH and --ligand PATH).")

    if not protein:
        raise ValueError("No receptor heavy atoms parsed.")
    lig_heavy_idx = lig.heavy_indices()
    if not lig_heavy_idx:
        raise ValueError("No ligand heavy atoms found.")

    if engine == "plip" or (engine == "auto" and len(protein) >= 40):
        plip_res = _compute_plip_interactions(
            complex_path=cpath_obj,
            receptor_path=rpath_obj,
            ligand_path=lpath_obj,
            ligand_resname=ligand_resname,
            ligand_chain=ligand_chain,
            protein_atoms=protein,
            ligand_mol=lig,
            source_desc=source_desc,
        )
        if plip_res is not None:
            return plip_res
        if engine == "plip":
            if _try_import_plip() is None:
                raise RuntimeError("PLIP is not installed; use --engine auto or --engine geometric.")
            raise ValueError("PLIP detected no matching organic ligand site in the input structure.")

    return compute_geometric_ifp_from_records(
        protein,
        metals,
        lig,
        source_desc=source_desc,
    )


def _load_ifp(
    path: str | Path,
    *,
    ligand_path: str | Path | None = None,
    ligand_resname: str | None = None,
    ligand_chain: str | None = None,
    engine: str = "auto",
) -> dict[str, Any]:
    p = Path(path).resolve()
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if "fingerprint" not in data and "residue_class_keys" not in data:
            raise ValueError(f"JSON file {p} does not contain an IFP fingerprint.")
        return data
    return compute_complex_interactions(
        complex_path=p if ligand_path is None else None,
        receptor_path=p if ligand_path is not None else None,
        ligand_path=ligand_path,
        ligand_resname=ligand_resname,
        ligand_chain=ligand_chain,
        engine=engine,
    )


def _remap_ifp_keys(
    keys: set[str],
    res_map: dict[tuple[str, int], tuple[str, int, str]],
) -> set[str]:
    if not res_map:
        return keys
    remapped: set[str] = set()
    for key in keys:
        parts = key.split(":")
        if len(parts) == 3:
            ch, mid, cls = parts
            m = re.fullmatch(r"([A-Za-z]+)(-?\d+)", mid)
            if m is not None:
                c_resseq = int(m.group(2))
                mapped = res_map.get((ch, c_resseq))
                if mapped is not None:
                    r_ch, r_resseq, r_rname = mapped
                    remapped.add(f"{r_ch}:{r_rname}{r_resseq}:{cls}")
                    continue
        remapped.add(key)
    return remapped


def _compare_ifp_sets(ref_set: set[str], cand_set: set[str]) -> dict[str, Any]:
    preserved = sorted(ref_set & cand_set)
    lost = sorted(ref_set - cand_set)
    gained = sorted(cand_set - ref_set)
    union_n = len(ref_set | cand_set)
    tanimoto = 1.0 if union_n == 0 else len(preserved) / union_n
    recall = 1.0 if not ref_set else len(preserved) / len(ref_set)
    precision = 1.0 if not cand_set else len(preserved) / len(cand_set)

    per_class: dict[str, dict[str, int]] = {}
    for cls in IFP_CLASSES:
        suffix = f":{cls}"
        r_c = {k for k in ref_set if k.endswith(suffix)}
        c_c = {k for k in cand_set if k.endswith(suffix)}
        per_class[cls] = {
            "reference": len(r_c),
            "candidate": len(c_c),
            "preserved": len(r_c & c_c),
            "lost": len(r_c - c_c),
            "gained": len(c_c - r_c),
        }

    return {
        "reference_count": len(ref_set),
        "candidate_count": len(cand_set),
        "tanimoto_similarity": round(tanimoto, 4),
        "jaccard_similarity": round(tanimoto, 4),
        "reference_contact_recall": round(recall, 4),
        "candidate_contact_precision": round(precision, 4),
        "preserved": preserved,
        "lost": lost,
        "gained": gained,
        "per_class": per_class,
    }


def diff_complex_ifps(
    reference_path: str | Path,
    candidate_path: str | Path,
    *,
    ref_ligand: str | Path | None = None,
    cand_ligand: str | Path | None = None,
    ref_ligand_resname: str | None = None,
    cand_ligand_resname: str | None = None,
    engine: str = "auto",
) -> dict[str, Any]:
    """Compare reference and candidate IFPs (single pose or multi-model pose directory)."""
    rpath = Path(reference_path).resolve()
    cpath = Path(candidate_path).resolve()

    ref_ifp = _load_ifp(
        rpath,
        ligand_path=ref_ligand,
        ligand_resname=ref_ligand_resname,
        engine=engine,
    )
    ref_set = set(ref_ifp.get("fingerprint") or ref_ifp.get("residue_class_keys") or [])
    ref_engine = str(ref_ifp.get("engine") or engine)
    # Match candidate engine to reference engine when reference was computed from a structure
    cand_engine = (
        "plip"
        if (engine == "auto" and ref_engine == "plip")
        else ("geometric" if (engine == "auto" and ref_engine == "pure_python_3d" and rpath.suffix.lower() != ".json") else engine)
    )
    ref_atoms = parse_structure(rpath) if rpath.suffix.lower() != ".json" and rpath.is_file() else None

    if cpath.is_dir():
        model_files = _discover_model_files(cpath)
        if not model_files:
            raise ValueError(f"No .cif or .pdb pose files found under {cpath}")
        conf_map = _load_model_confidences(cpath)
        per_model: list[dict[str, Any]] = []
        contact_freq: Counter[str] = Counter()
        tanimotos: list[float] = []
        recalls: list[float] = []
        used_engines: set[str] = set()
        any_remapped = False

        for mf in model_files:
            try:
                c_ifp = _load_ifp(
                    mf,
                    ligand_path=cand_ligand,
                    ligand_resname=cand_ligand_resname,
                    engine=cand_engine,
                )
            except Exception as exc:
                per_model.append({"model": mf.name, "ok": False, "error": str(exc)})
                continue
            used_engines.add(str(c_ifp.get("engine") or cand_engine))
            c_set = set(c_ifp.get("fingerprint") or c_ifp.get("residue_class_keys") or [])
            remapped = False
            if ref_atoms is not None:
                rmap, non_id = _build_residue_mapping(ref_atoms, parse_structure(mf))
                if rmap:
                    c_set = _remap_ifp_keys(c_set, rmap)
                    remapped = non_id
                    any_remapped = any_remapped or non_id
            comp = _compare_ifp_sets(ref_set, c_set)
            tanimotos.append(comp["tanimoto_similarity"])
            recalls.append(comp["reference_contact_recall"])
            for k in c_set:
                contact_freq[k] += 1
            m_entry: dict[str, Any] = {
                "model": mf.name,
                "ok": True,
                "engine": c_ifp.get("engine"),
                "residue_remapped": remapped,
                "tanimoto_similarity": comp["tanimoto_similarity"],
                "reference_contact_recall": comp["reference_contact_recall"],
                "candidate_count": comp["candidate_count"],
                "lost": comp["lost"],
                "gained": comp["gained"],
            }
            cscore = _model_confidence_for_file(mf, conf_map)
            if cscore is not None:
                m_entry["confidence_score"] = cscore
            per_model.append(m_entry)

        ok_n = len(tanimotos)
        if ok_n == 0:
            raise ValueError(f"Failed to compute IFP for all {len(model_files)} models in {cpath}")
        consensus_thresh = max(1, (ok_n + 1) // 2)
        consensus_set = {k for k, cnt in contact_freq.items() if cnt >= consensus_thresh}
        consensus_comp = _compare_ifp_sets(ref_set, consensus_set)

        ok_models = [m for m in per_model if m.get("ok")]
        with_conf = [m for m in ok_models if "confidence_score" in m]
        top_conf_entry = (
            max(with_conf, key=lambda m: float(m["confidence_score"]))
            if with_conf
            else ok_models[0]
        )
        std_tan = round(statistics.pstdev(tanimotos), 4) if ok_n >= 2 else 0.0
        frac_ge_075 = round(sum(1 for t in tanimotos if t >= 0.75) / ok_n, 4)
        frac_gt_075 = round(sum(1 for t in tanimotos if t > 0.75 + 1e-9) / ok_n, 4)
        mean_tan = round(statistics.mean(tanimotos), 4)
        median_tan = round(statistics.median(tanimotos), 4)
        mean_rec = round(statistics.mean(recalls), 4)
        top_conf_tan = float(top_conf_entry["tanimoto_similarity"])

        extra_freq: Counter[str] = Counter()
        for m in ok_models:
            for k in m.get("gained") or []:
                extra_freq[str(k)] += 1
        top_extra_contacts = [
            {"contact": k, "count": cnt, "fraction": round(cnt / ok_n, 4)}
            for k, cnt in sorted(extra_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        ]
        extra_contacts_penalty = bool(
            mean_rec >= 0.80 and (median_tan <= 0.75 + 1e-9 or frac_gt_075 < 0.70)
        )
        strict_gt_075_boundary = bool(
            abs(median_tan - 0.75) <= 0.005 or abs(top_conf_tan - 0.75) <= 0.005
        )
        warnings: list[str] = []
        if extra_contacts_penalty:
            warnings.append("EXTRA_CONTACTS_PENALTY")
        if strict_gt_075_boundary:
            warnings.append("STRICT_GT_075_BOUNDARY")

        return {
            "ok": True,
            "schema": "md-complex-diff-ensemble/1",
            "reference": str(rpath),
            "candidate": str(cpath),
            "reference_engine": ref_engine,
            "candidate_engines": sorted(used_engines),
            "residue_mapping_applied": any_remapped,
            "model_count": len(model_files),
            "scored_models": ok_n,
            "reference_count": len(ref_set),
            "top_confidence_model": top_conf_entry["model"],
            "top_confidence_tanimoto": top_conf_entry["tanimoto_similarity"],
            "mean_tanimoto": mean_tan,
            "median_tanimoto": median_tan,
            "std_tanimoto": std_tan,
            "min_tanimoto": round(min(tanimotos), 4),
            "max_tanimoto": round(max(tanimotos), 4),
            "frac_models_ge_075": frac_ge_075,
            "frac_models_gt_075": frac_gt_075,
            "mean_recall": mean_rec,
            "warnings": warnings,
            "extra_contacts_penalty": extra_contacts_penalty,
            "strict_gt_075_boundary": strict_gt_075_boundary,
            "top_extra_contacts": top_extra_contacts,
            "consensus_tanimoto": consensus_comp["tanimoto_similarity"],
            "consensus_recall": consensus_comp["reference_contact_recall"],
            "consensus_preserved": consensus_comp["preserved"],
            "consensus_lost": consensus_comp["lost"],
            "consensus_gained": consensus_comp["gained"],
            "per_model": per_model,
        }

    cand_ifp = _load_ifp(
        cpath,
        ligand_path=cand_ligand,
        ligand_resname=cand_ligand_resname,
        engine=cand_engine,
    )
    cand_set = set(cand_ifp.get("fingerprint") or cand_ifp.get("residue_class_keys") or [])
    remapped = False
    if ref_atoms is not None and cpath.suffix.lower() != ".json":
        rmap, non_id = _build_residue_mapping(ref_atoms, parse_structure(cpath))
        if rmap:
            cand_set = _remap_ifp_keys(cand_set, rmap)
            remapped = non_id

    comp = _compare_ifp_sets(ref_set, cand_set)
    extra_contacts_penalty = bool(
        comp["reference_contact_recall"] >= 0.80 and comp["tanimoto_similarity"] <= 0.75 + 1e-9
    )
    strict_gt_075_boundary = bool(abs(comp["tanimoto_similarity"] - 0.75) <= 0.005)
    warnings = []
    if extra_contacts_penalty:
        warnings.append("EXTRA_CONTACTS_PENALTY")
    if strict_gt_075_boundary:
        warnings.append("STRICT_GT_075_BOUNDARY")
    top_extra_contacts = [
        {"contact": k, "count": 1, "fraction": 1.0} for k in comp["gained"][:10]
    ]
    return {
        "ok": True,
        "schema": "md-complex-diff/1",
        "engine": str(cand_ifp.get("engine") or ref_engine),
        "reference_engine": ref_engine,
        "residue_mapping_applied": remapped,
        "reference": str(rpath),
        "candidate": str(cpath),
        "warnings": warnings,
        "extra_contacts_penalty": extra_contacts_penalty,
        "strict_gt_075_boundary": strict_gt_075_boundary,
        "top_extra_contacts": top_extra_contacts,
        **comp,
    }


def _parse_atom_map(spec: str) -> list[tuple[int, int]]:
    p = Path(spec)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        return [(int(a), int(b)) for a, b in data]
    pairs: list[tuple[int, int]] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        a_str, b_str = tok.split(":", 1)
        pairs.append((int(a_str.strip()), int(b_str.strip())))
    return pairs


def _build_rdkit_connectivity_graph(
    rdk: dict[str, Any],
    mol: MolRecord,
    heavy_indices: list[int],
) -> Any | None:
    """Build an unsanitized RDKit connectivity graph (exact atomic numbers, single bonds)."""
    chem = rdk["Chem"]
    pt = chem.GetPeriodicTable()
    idx_to_pos = {orig: pos for pos, orig in enumerate(heavy_indices)}
    rw = chem.RWMol()
    for orig in heavy_indices:
        el = mol.atoms[orig].element
        sym = el[0].upper() + el[1:].lower() if len(el) >= 2 else el.upper()
        try:
            anum = pt.GetAtomicNumber(sym)
        except Exception:
            return None
        if anum <= 0:
            return None
        rw.AddAtom(chem.Atom(int(anum)))
    bonds = mol.bonds if mol.bonds else infer_bonds_by_distance(mol.atoms)
    seen_edges: set[tuple[int, int]] = set()
    for b in bonds:
        p1 = idx_to_pos.get(b.a1)
        p2 = idx_to_pos.get(b.a2)
        if p1 is None or p2 is None or p1 == p2:
            continue
        edge = (p1, p2) if p1 < p2 else (p2, p1)
        if edge in seen_edges:
            continue
        seen_edges.add(edge)
        rw.AddBond(edge[0], edge[1], chem.BondType.SINGLE)
    return rw.GetMol()


def _match_fragment_to_candidate(
    frag: MolRecord,
    cand: MolRecord,
    *,
    explicit_map: list[tuple[int, int]] | None = None,
    frag_path: Path | None = None,
    cand_path: Path | None = None,
) -> tuple[list[tuple[int, int]], str, int]:
    """Return ``([(frag_idx, cand_idx), ...], method, distinct_atom_set_match_count)`` minimizing RMSD."""
    if explicit_map is not None:
        return explicit_map, "explicit_atom_map", 1

    f_heavy = frag.heavy_indices()
    c_heavy = cand.heavy_indices()
    if not f_heavy or not c_heavy:
        raise ValueError("Fragment or candidate has no heavy atoms.")

    def _pick_best(all_maps: list[list[tuple[int, int]]]) -> tuple[list[tuple[int, int]], int]:
        n_distinct = len({frozenset(ci for _, ci in mp) for mp in all_maps})
        best = min(
            all_maps,
            key=lambda pairs: sum(
                v_dist(frag.atoms[fi].xyz, cand.atoms[ci].xyz) ** 2 for fi, ci in pairs
            ),
        )
        return best, n_distinct

    # 1. RDKit symmetry-aware substructure matching (exact SDF/MOL first, then connectivity graph for CIF/PDB)
    rdk = try_import_rdkit()
    if rdk is not None:
        chem = rdk["Chem"]
        if (
            frag_path is not None
            and cand_path is not None
            and frag_path.suffix.lower() in (".sdf", ".mol")
            and cand_path.suffix.lower() in (".sdf", ".mol")
        ):
            f_mol = chem.SDMolSupplier(str(frag_path), removeHs=True, sanitize=True)[0]
            c_mol = chem.SDMolSupplier(str(cand_path), removeHs=True, sanitize=True)[0]
            if f_mol is not None and c_mol is not None:
                matches = c_mol.GetSubstructMatches(f_mol, uniquify=False, maxMatches=512)
                if matches:
                    best_pairs, n_dist = _pick_best(
                        [[(f_heavy[fi], c_heavy[ci]) for fi, ci in enumerate(m)] for m in matches]
                    )
                    return best_pairs, "rdkit_substructure", n_dist

        f_graph = _build_rdkit_connectivity_graph(rdk, frag, f_heavy)
        c_graph = _build_rdkit_connectivity_graph(rdk, cand, c_heavy)
        if f_graph is not None and c_graph is not None:
            matches = c_graph.GetSubstructMatches(f_graph, uniquify=False, maxMatches=512)
            if matches:
                best_pairs, n_dist = _pick_best(
                    [[(f_heavy[fi], c_heavy[ci]) for fi, ci in enumerate(m)] for m in matches]
                )
                return best_pairs, "rdkit_connectivity_subgraph", n_dist

    # 2. Pure-Python element + bond subgraph isomorphism
    f_bonds = frag.bonds if frag.bonds else infer_bonds_by_distance(frag.atoms)
    c_bonds = cand.bonds if cand.bonds else infer_bonds_by_distance(cand.atoms)
    sub_maps = find_subgraph_mappings(frag.atoms, f_bonds, cand.atoms, c_bonds, max_mappings=256)
    if sub_maps:
        best_map, n_dist = _pick_best(sub_maps)
        return best_map, "pure_python_subgraph", n_dist

    # 3. Same heavy count and identical element order -> direct 1-to-1 order
    if len(f_heavy) == len(c_heavy) and [frag.atoms[i].element for i in f_heavy] == [
        cand.atoms[j].element for j in c_heavy
    ]:
        return list(zip(f_heavy, c_heavy, strict=True)), "direct_element_order", 1

    # 4. Fallback: element-matched greedy nearest-neighbor correspondence
    used: set[int] = set()
    pairs_nn: list[tuple[int, int]] = []
    for fi in f_heavy:
        felem = frag.atoms[fi].element
        pool = [ci for ci in c_heavy if ci not in used and cand.atoms[ci].element == felem]
        if not pool:
            continue
        best_ci = min(pool, key=lambda ci: v_dist(frag.atoms[fi].xyz, cand.atoms[ci].xyz))
        used.add(best_ci)
        pairs_nn.append((fi, best_ci))
    if not pairs_nn:
        raise ValueError("Could not match any fragment heavy atoms to candidate pose.")
    return pairs_nn, "element_nearest_neighbor", 1


def _align_candidate_ligand_via_pocket_ca(
    ref_rec_atoms: list[AtomRecord],
    cand_complex_path: Path,
    cand_mol: MolRecord,
    ref_frag_pts: list[Vec3],
    *,
    pocket_radius: float = 10.0,
) -> tuple[MolRecord, dict[str, Any]]:
    """Superimpose candidate receptor pocket C-alpha onto reference receptor and transform ligand."""
    cand_all = parse_structure(cand_complex_path)
    res_map, non_id = _build_residue_mapping(ref_rec_atoms, cand_all)
    ref_ca = {
        (a.chain, a.resseq): a.xyz
        for a in ref_rec_atoms
        if not a.is_hetatm and a.name == "CA"
    }
    cand_ca = {
        (a.chain, a.resseq): a.xyz
        for a in cand_all
        if not a.is_hetatm and a.name == "CA"
    }

    all_pairs: list[tuple[Vec3, Vec3]] = []
    pocket_pairs: list[tuple[Vec3, Vec3]] = []
    for (c_ch, c_seq), c_xyz in cand_ca.items():
        mapped = res_map.get((c_ch, c_seq))
        r_key = (mapped[0], mapped[1]) if mapped is not None else (c_ch, c_seq)
        r_xyz = ref_ca.get(r_key)
        if r_xyz is None:
            continue
        all_pairs.append((c_xyz, r_xyz))
        if ref_frag_pts and min(v_dist(r_xyz, fp) for fp in ref_frag_pts) <= pocket_radius:
            pocket_pairs.append((c_xyz, r_xyz))

    chosen = pocket_pairs if len(pocket_pairs) >= 6 else all_pairs
    if len(chosen) < 3:
        raise ValueError(
            f"Need at least 3 matched receptor C-alpha atoms to align pocket (found {len(chosen)})."
        )

    rec_align = kabsch_align([p[0] for p in chosen], [p[1] for p in chosen])
    r_mat = rec_align["rotation"]
    t_vec = tuple(rec_align["translation"])
    transformed_atoms = [
        AtomRecord(
            serial=a.serial,
            name=a.name,
            resname=a.resname,
            chain=a.chain,
            resseq=a.resseq,
            element=a.element,
            xyz=v_add(mat3_vec(r_mat, a.xyz), t_vec),
            is_hetatm=a.is_hetatm,
            formal_charge=a.formal_charge,
            occupancy=a.occupancy,
            bfactor=a.bfactor,
            altloc=a.altloc,
        )
        for a in cand_mol.atoms
    ]
    transformed_mol = MolRecord(
        name=cand_mol.name,
        atoms=transformed_atoms,
        bonds=list(cand_mol.bonds),
        properties=dict(cand_mol.properties),
    )
    info = {
        "pocket_ca_matched": len(chosen),
        "total_ca_matched": len(all_pairs),
        "pocket_scope": "pocket_radius" if len(pocket_pairs) >= 6 else "full_receptor",
        "pocket_radius_A": round(pocket_radius, 2),
        "pocket_ca_rmsd_A": rec_align["kabsch_rmsd_A"],
        "pocket_residue_remapped": non_id,
    }
    return transformed_mol, info


def _compute_single_pose_rmsd(
    ref_mols: list[tuple[Path, MolRecord]],
    cpath: Path,
    *,
    atom_map: list[tuple[int, int]] | None = None,
    ligand_resname: str | None = None,
    ligand_chain: str | None = None,
    ref_rec_atoms: list[AtomRecord] | None = None,
    pocket_radius: float = 10.0,
) -> dict[str, Any]:
    cand_mol = parse_ligand_file(cpath, resname=ligand_resname, chain=ligand_chain)
    pocket_info: dict[str, Any] | None = None
    if ref_rec_atoms is not None:
        all_frag_pts = [a.xyz for _, fm in ref_mols for a in fm.heavy_atoms()]
        cand_mol, pocket_info = _align_candidate_ligand_via_pocket_ca(
            ref_rec_atoms,
            cpath,
            cand_mol,
            all_frag_pts,
            pocket_radius=pocket_radius,
        )

    per_fragment: list[dict[str, Any]] = []
    all_ref_pts: list[Vec3] = []
    all_cand_pts: list[Vec3] = []

    for idx, (rpath, frag_mol) in enumerate(ref_mols):
        exp_map = atom_map if (atom_map is not None and idx == 0 and len(ref_mols) == 1) else None
        pairs, method, n_distinct_matches = _match_fragment_to_candidate(
            frag_mol,
            cand_mol,
            explicit_map=exp_map,
            frag_path=rpath,
            cand_path=cpath if ref_rec_atoms is None else None,
        )
        ref_pts = [frag_mol.atoms[fi].xyz for fi, _ in pairs]
        cand_pts = [cand_mol.atoms[ci].xyz for _, ci in pairs]
        align = kabsch_align(cand_pts, ref_pts)
        all_ref_pts.extend(ref_pts)
        all_cand_pts.extend(cand_pts)
        frag_entry: dict[str, Any] = {
            "reference": str(rpath),
            "matched_atoms": len(pairs),
            "reference_heavy_atoms": len(frag_mol.heavy_indices()),
            "coverage": round(len(pairs) / max(len(frag_mol.heavy_indices()), 1), 4),
            "mapping_method": method,
            "distinct_substructure_matches": n_distinct_matches,
            "atom_pairs": [[fi, ci] for fi, ci in pairs],
            "inplace_rmsd_A": align["inplace_rmsd_A"],
            "kabsch_rmsd_A": align["kabsch_rmsd_A"],
            "centroid_distance_A": align["centroid_distance_A"],
            "rotation": align["rotation"],
            "translation": align["translation"],
        }
        if n_distinct_matches > 1:
            frag_entry["warning"] = (
                f"AMBIGUOUS_DUPLICATE_FRAGMENT_SUBSTRUCTURE ({n_distinct_matches} distinct ring/atom sets match this fragment; "
                "rigid evaluators that pick one match arbitrarily may measure the wrong ring)."
            )
        if pocket_info is not None:
            frag_entry["pocket_aligned_rmsd_A"] = align["inplace_rmsd_A"]
            frag_entry["internal_kabsch_rmsd_A"] = align["kabsch_rmsd_A"]
        per_fragment.append(frag_entry)

    overall = kabsch_align(all_cand_pts, all_ref_pts)
    result: dict[str, Any] = {
        "ok": True,
        "schema": "md-complex-pose-rmsd/1",
        "engine": "pocket_ca_aligned_rmsd" if pocket_info is not None else "pure_python_quaternion_kabsch",
        "candidate": str(cpath),
        "fragment_count": len(per_fragment),
        "total_matched_atoms": len(all_ref_pts),
        "overall_inplace_rmsd_A": overall["inplace_rmsd_A"],
        "overall_kabsch_rmsd_A": overall["kabsch_rmsd_A"],
        "overall_centroid_distance_A": overall["centroid_distance_A"],
        "fragments": per_fragment,
    }
    if pocket_info is not None:
        frag_rmsds = [f["pocket_aligned_rmsd_A"] for f in per_fragment]
        result["pocket_alignment"] = pocket_info
        result["overall_pocket_aligned_rmsd_A"] = overall["inplace_rmsd_A"]
        result["max_fragment_pocket_aligned_rmsd_A"] = round(max(frag_rmsds), 6) if frag_rmsds else None
    return result


def compute_pose_rmsd(
    reference_paths: list[str | Path],
    candidate_path: str | Path,
    *,
    atom_map: list[tuple[int, int]] | None = None,
    ligand_resname: str | None = None,
    ligand_chain: str | None = None,
    pocket_pdb: str | Path | None = None,
    pocket_radius: float = 10.0,
) -> dict[str, Any]:
    """Compute fragment pose RMSD (optionally in receptor pocket C-alpha frame and across pose ensembles)."""
    cpath = Path(candidate_path).resolve()
    ref_mols = [(Path(p).resolve(), parse_ligand_file(Path(p).resolve())) for p in reference_paths]
    ref_rec_atoms = parse_structure(Path(pocket_pdb).resolve()) if pocket_pdb is not None else None

    if cpath.is_dir():
        model_files = _discover_model_files(cpath)
        if not model_files:
            raise ValueError(f"No .cif or .pdb pose files found under {cpath}")
        conf_map = _load_model_confidences(cpath)
        per_model: list[dict[str, Any]] = []
        frag_series: list[list[float]] = [[] for _ in ref_mols]
        max_frag_series: list[float] = []

        frag_match_counts: list[int] = [1 for _ in ref_mols]
        for mf in model_files:
            try:
                single = _compute_single_pose_rmsd(
                    ref_mols,
                    mf,
                    atom_map=atom_map,
                    ligand_resname=ligand_resname,
                    ligand_chain=ligand_chain,
                    ref_rec_atoms=ref_rec_atoms,
                    pocket_radius=pocket_radius,
                )
            except Exception as exc:
                per_model.append({"model": mf.name, "ok": False, "error": str(exc)})
                continue
            metric_key = "pocket_aligned_rmsd_A" if ref_rec_atoms is not None else "inplace_rmsd_A"
            f_vals = [float(f[metric_key]) for f in single["fragments"]]
            for i, f_obj in enumerate(single["fragments"]):
                frag_match_counts[i] = max(frag_match_counts[i], int(f_obj.get("distinct_substructure_matches", 1)))
            for i, v in enumerate(f_vals):
                frag_series[i].append(v)
            worst = max(f_vals) if f_vals else float("inf")
            max_frag_series.append(worst)
            entry: dict[str, Any] = {
                "model": mf.name,
                "ok": True,
                "max_fragment_rmsd_A": round(worst, 4),
                "fragment_rmsds_A": [round(v, 4) for v in f_vals],
                "internal_kabsch_rmsds_A": [round(float(f["kabsch_rmsd_A"]), 4) for f in single["fragments"]],
            }
            cscore = _model_confidence_for_file(mf, conf_map)
            if cscore is not None:
                entry["confidence_score"] = cscore
            if "pocket_alignment" in single:
                entry["pocket_ca_rmsd_A"] = single["pocket_alignment"]["pocket_ca_rmsd_A"]
            per_model.append(entry)

        if not max_frag_series:
            raise ValueError(f"Failed to compute pose RMSD for all {len(model_files)} models in {cpath}")

        per_frag_summary = []
        for idx, (rpath, _) in enumerate(ref_mols):
            vals = frag_series[idx]
            fsum: dict[str, Any] = {
                "reference": str(rpath),
                "distinct_substructure_matches": frag_match_counts[idx],
                "min_rmsd_A": round(min(vals), 4),
                "median_rmsd_A": round(statistics.median(vals), 4),
                "mean_rmsd_A": round(statistics.mean(vals), 4),
                "max_rmsd_A": round(max(vals), 4),
            }
            if frag_match_counts[idx] > 1:
                fsum["warning"] = "AMBIGUOUS_DUPLICATE_FRAGMENT_SUBSTRUCTURE"
            per_frag_summary.append(fsum)

        ok_models = [m for m in per_model if m.get("ok")]
        best_model = min(ok_models, key=lambda m: m["max_fragment_rmsd_A"])
        with_conf = [m for m in ok_models if "confidence_score" in m]
        top_conf_entry = (
            max(with_conf, key=lambda m: float(m["confidence_score"]))
            if with_conf
            else ok_models[0]
        )
        std_rmsd = round(statistics.pstdev(max_frag_series), 4) if len(max_frag_series) >= 2 else 0.0
        frac_lt_2 = round(sum(1 for v in max_frag_series if v < 2.0) / len(max_frag_series), 4)

        return {
            "ok": True,
            "schema": "md-complex-pose-rmsd-ensemble/1",
            "frame": "pocket_ca_aligned" if ref_rec_atoms is not None else "raw_inplace",
            "candidate": str(cpath),
            "pocket_pdb": str(Path(pocket_pdb).resolve()) if pocket_pdb is not None else None,
            "model_count": len(model_files),
            "scored_models": len(max_frag_series),
            "top_confidence_model": top_conf_entry["model"],
            "top_confidence_max_fragment_rmsd_A": top_conf_entry["max_fragment_rmsd_A"],
            "best_model": best_model["model"],
            "best_max_fragment_rmsd_A": best_model["max_fragment_rmsd_A"],
            "median_max_fragment_rmsd_A": round(statistics.median(max_frag_series), 4),
            "mean_max_fragment_rmsd_A": round(statistics.mean(max_frag_series), 4),
            "std_max_fragment_rmsd_A": std_rmsd,
            "frac_models_lt_2A": frac_lt_2,
            "per_fragment_summary": per_frag_summary,
            "per_model": per_model,
        }

    return _compute_single_pose_rmsd(
        ref_mols,
        cpath,
        atom_map=atom_map,
        ligand_resname=ligand_resname,
        ligand_chain=ligand_chain,
        ref_rec_atoms=ref_rec_atoms,
        pocket_radius=pocket_radius,
    )


def _yaml_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _boltz_spec_to_yaml(spec: dict[str, Any]) -> str:
    """Serialize a Boltz-2 spec dictionary to clean YAML without PyYAML."""
    lines: list[str] = [f"version: {int(spec.get('version', 1))}", "sequences:"]
    for entry in spec.get("sequences", []):
        if "protein" in entry:
            p = entry["protein"]
            lines.append("  - protein:")
            lines.append(f"      id: {p['id']}")
            lines.append(f"      sequence: {p['sequence']}")
            if "msa" in p and p["msa"] is not None:
                lines.append(f"      msa: {_yaml_quote(str(p['msa']))}")
        elif "ligand" in entry:
            lig = entry["ligand"]
            lines.append("  - ligand:")
            lines.append(f"      id: {lig['id']}")
            lines.append(f"      smiles: {_yaml_quote(str(lig['smiles']))}")

    constraints = spec.get("constraints")
    if constraints:
        lines.append("constraints:")
        for c in constraints:
            if "pocket" in c:
                pk = c["pocket"]
                lines.append("  - pocket:")
                lines.append(f"      binder: {pk['binder']}")
                lines.append("      contacts:")
                for ch, res_idx in pk["contacts"]:
                    lines.append(f"        - [{ch}, {int(res_idx)}]")
    return "\n".join(lines) + "\n"


def build_boltz_spec(
    *,
    sequences: list[str] | None = None,
    pdb_path: str | Path | None = None,
    smiles_list: list[str] | None = None,
    pocket_residues: list[str] | None = None,
    binder_id: str | None = None,
    msa_path: str | Path | None = None,
    version: int = 1,
    fmt: str = "yaml",
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a generic Boltz-2 YAML/JSON input specification (zero hardcoded paths)."""
    chain_alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    used_ids: set[str] = set()

    def _next_id() -> str:
        for ch in chain_alphabet:
            if ch not in used_ids:
                used_ids.add(ch)
                return ch
        idx = 1
        while f"C{idx}" in used_ids:
            idx += 1
        cid = f"C{idx}"
        used_ids.add(cid)
        return cid

    seq_entries: list[dict[str, Any]] = []
    protein_ids: list[str] = []
    ligand_ids: list[str] = []

    if pdb_path is not None:
        extracted = extract_pdb_sequences(pdb_path)
        if not extracted:
            raise ValueError(f"No polymer protein sequences found in {pdb_path}")
        for ch, seq in extracted.items():
            cid = ch if ch not in used_ids else _next_id()
            used_ids.add(cid)
            protein_ids.append(cid)
            p_obj: dict[str, Any] = {"id": cid, "sequence": seq}
            if msa_path is not None:
                p_obj["msa"] = str(msa_path)
            seq_entries.append({"protein": p_obj})

    for raw_seq in sequences or []:
        raw_seq = raw_seq.strip()
        if not raw_seq:
            continue
        if ":" in raw_seq and len(raw_seq.split(":", 1)[0].strip()) <= 3:
            cid, seq = raw_seq.split(":", 1)
            cid = cid.strip()
            used_ids.add(cid)
        else:
            cid = _next_id()
            seq = raw_seq
        seq = "".join(seq.split()).upper()
        protein_ids.append(cid)
        p_obj = {"id": cid, "sequence": seq}
        if msa_path is not None:
            p_obj["msa"] = str(msa_path)
        seq_entries.append({"protein": p_obj})

    if not protein_ids:
        raise ValueError("Provide at least one protein via --sequence or --pdb.")

    for raw_smi in smiles_list or []:
        raw_smi = raw_smi.strip()
        if not raw_smi:
            continue
        # Only split CHAIN:SMILES when prefix is a single uppercase chain letter followed by ':'
        if len(raw_smi) >= 3 and raw_smi[0].isalpha() and raw_smi[1] == ":" and raw_smi[0].isupper():
            cid = raw_smi[0]
            smi = raw_smi[2:].strip()
            used_ids.add(cid)
        else:
            cid = _next_id()
            smi = raw_smi
        ligand_ids.append(cid)
        seq_entries.append({"ligand": {"id": cid, "smiles": smi}})

    if not ligand_ids:
        raise ValueError("Provide at least one ligand via --smiles.")

    spec: dict[str, Any] = {"version": int(version), "sequences": seq_entries}

    if pocket_residues:
        contacts: list[list[Any]] = []
        default_chain = protein_ids[0]
        for tok in pocket_residues:
            tok = tok.strip()
            if not tok:
                continue
            if ":" in tok:
                ch, rnum = tok.split(":", 1)
                contacts.append([ch.strip(), int("".join(c for c in rnum if c.isdigit() or c == "-"))])
            else:
                contacts.append([default_chain, int("".join(c for c in tok if c.isdigit() or c == "-"))])
        if contacts:
            binder = binder_id or ligand_ids[0]
            spec["constraints"] = [{"pocket": {"binder": binder, "contacts": contacts}}]

    yaml_text = _boltz_spec_to_yaml(spec)
    rendered = yaml_text if fmt == "yaml" else json.dumps(spec, indent=2) + "\n"
    written_path: str | None = None
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        written_path = str(out.resolve())

    return {
        "ok": True,
        "schema": "md-complex-boltz-spec/1",
        "format": fmt,
        "protein_chains": protein_ids,
        "ligand_chains": ligand_ids,
        "spec": spec,
        "yaml_text": yaml_text,
        "output_path": written_path,
    }


def _load_rdkit_ref_ligand(
    rdk: dict[str, Any],
    *,
    ref_ligand_path: Path | None,
    ref_mol_record: MolRecord,
    ref_smiles: str | None = None,
) -> Any | None:
    """Build an RDKit 3D Mol for the reference ligand (with 3D coords preserved)."""
    chem = rdk["Chem"]
    allchem = rdk["AllChem"]
    mol = None
    if ref_ligand_path is not None:
        suf = ref_ligand_path.suffix.lower()
        if suf in (".sdf", ".mol"):
            sup = chem.SDMolSupplier(str(ref_ligand_path), removeHs=True, sanitize=True)
            if len(sup) > 0:
                mol = sup[0]
        elif suf == ".pdb":
            mol = chem.MolFromPDBFile(str(ref_ligand_path), removeHs=True, sanitize=True)
    if mol is None:
        pdb_lines: list[str] = []
        for idx, a in enumerate(ref_mol_record.heavy_atoms(), start=1):
            pdb_lines.append(
                _format_pdb_atom_line(
                    idx,
                    a.name,
                    "LIG",
                    "Z",
                    1,
                    a.xyz,
                    a.element,
                    is_hetatm=True,
                )
            )
        pdb_lines.append("END")
        mol = chem.MolFromPDBBlock("\n".join(pdb_lines), removeHs=True, sanitize=True)
        if mol is None:
            mol = chem.MolFromPDBBlock("\n".join(pdb_lines), removeHs=True, sanitize=False)
            if mol is not None:
                try:
                    chem.SanitizeMol(mol)
                except Exception:
                    pass
    if mol is not None and ref_smiles:
        tmpl = chem.MolFromSmiles(ref_smiles)
        if tmpl is not None:
            try:
                mol = allchem.AssignBondOrdersFromTemplate(tmpl, mol)
            except Exception:
                pass
    return mol


def screen_scaffold_hops(
    *,
    complex_path: str | Path | None = None,
    receptor_path: str | Path | None = None,
    ref_ligand_path: str | Path | None = None,
    ref_smiles: str | None = None,
    ligand_resname: str | None = None,
    ligand_chain: str | None = None,
    smiles_list: list[str] | None = None,
    smiles_file: str | Path | None = None,
    max_tanimoto: float | None = 0.50,
    max_mcs: float | None = 0.65,
    clash_cutoff: float = 2.2,
    n_confs: int = 8,
    max_seconds: float = 30.0,
    top: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Rigid 3D pharmacophore alignment + local Jaccard IFP pre-screening for scaffold hopping."""
    rdk = try_import_rdkit()
    if rdk is None:
        return missing_dependency_payload(
            package="rdkit",
            command="md-complex screen-hops",
            detail="RDKit is required for 3D conformer generation and rigid CrippenO3A/O3A alignment.",
        )

    t0 = time.monotonic()
    chem = rdk["Chem"]
    allchem = rdk["AllChem"]
    ds = rdk["DataStructs"]
    rdmoldesc = rdk["rdMolDescriptors"]
    rdfmcs = rdk["rdFMCS"]
    rdmolalign = rdk.get("rdMolAlign")

    cpath_obj = Path(complex_path).resolve() if complex_path is not None else None
    rpath_obj = Path(receptor_path).resolve() if receptor_path is not None else None
    lpath_obj = Path(ref_ligand_path).resolve() if ref_ligand_path is not None else None

    if cpath_obj is not None and lpath_obj is None:
        all_atoms = parse_structure(cpath_obj)
        protein, metals, ref_lig_rec = _split_complex_atoms(
            all_atoms,
            ligand_resname=ligand_resname,
            ligand_chain=ligand_chain,
        )
    elif (rpath_obj or cpath_obj) is not None and lpath_obj is not None:
        rpath = rpath_obj or cpath_obj
        assert rpath is not None
        raw_rec = parse_structure(rpath)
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
        ref_lig_rec = parse_ligand_file(lpath_obj, resname=ligand_resname, chain=ligand_chain)
    else:
        raise ValueError("Provide either --complex PATH or (--receptor PATH and --ref-ligand PATH).")

    if not protein:
        raise ValueError("No receptor heavy atoms parsed.")

    prot_grid = SpatialGrid([a.xyz for a in protein], cell_size=4.5)
    metal_grid = SpatialGrid([m.xyz for m in metals], cell_size=3.5) if metals else None
    prot_rings = _extract_protein_aromatic_rings(protein)

    ref_ifp = compute_geometric_ifp_from_records(
        protein,
        metals,
        ref_lig_rec,
        prot_grid=prot_grid,
        metal_grid=metal_grid,
        prot_rings=prot_rings,
    )
    ref_set = set(ref_ifp["fingerprint"])

    ref_mol = _load_rdkit_ref_ligand(
        rdk,
        ref_ligand_path=lpath_obj,
        ref_mol_record=ref_lig_rec,
        ref_smiles=ref_smiles,
    )
    if ref_mol is None:
        raise ValueError("Failed to construct 3D RDKit molecule for reference ligand.")
    ref_mol_h = chem.AddHs(ref_mol, addCoords=True)
    ref_fp = allchem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048)
    ref_heavy = ref_mol.GetNumHeavyAtoms()

    raw_inputs: list[tuple[str, str | None]] = []
    for s in smiles_list or []:
        s_clean = s.strip()
        if s_clean:
            raw_inputs.append((s_clean, None))
    if smiles_file is not None:
        raw_inputs.extend(parse_smiles_lines(smiles_file))

    seen_can: set[str] = set()
    scored: list[dict[str, Any]] = []
    filtered_out: list[dict[str, Any]] = []
    timed_out = False
    evaluated = 0

    for idx_in, (raw_smi, label) in enumerate(raw_inputs):
        if time.monotonic() - t0 >= max_seconds:
            timed_out = True
            break
        mol = chem.MolFromSmiles(raw_smi)
        if mol is None:
            filtered_out.append({"input_smiles": raw_smi, "label": label, "reason": "INVALID_SMILES"})
            continue
        can = chem.MolToSmiles(mol, canonical=True)
        if can in seen_can:
            continue
        seen_can.add(can)
        evaluated += 1

        cand_fp = allchem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        sim_tan = float(ds.TanimotoSimilarity(ref_fp, cand_fp))
        mcs_frac: float | None = None
        if rdfmcs is not None:
            try:
                mcs = rdfmcs.FindMCS([ref_mol, mol], timeout=1)
                denom = max(1, max(ref_heavy, mol.GetNumHeavyAtoms()))
                mcs_frac = float(mcs.numAtoms) / float(denom)
            except Exception:
                mcs_frac = None

        if max_tanimoto is not None and sim_tan > max_tanimoto:
            filtered_out.append({
                "smiles": can,
                "label": label,
                "reason": "TANIMOTO_EXCEEDS_MAX",
                "tanimoto_2d": round(sim_tan, 4),
            })
            continue
        if max_mcs is not None and mcs_frac is not None and mcs_frac > max_mcs:
            filtered_out.append({
                "smiles": can,
                "label": label,
                "reason": "MCS_EXCEEDS_MAX",
                "mcs_fraction": round(mcs_frac, 4),
            })
            continue

        rot_bonds = int(rdmoldesc.CalcNumRotatableBonds(mol))
        ring_count = int(rdmoldesc.CalcNumRings(mol))
        heavy_n = int(mol.GetNumHeavyAtoms())

        mol_h = chem.AddHs(mol)
        params = allchem.ETKDGv3()
        params.randomSeed = int(seed) + idx_in
        params.pruneRmsThresh = 0.5
        cids = list(allchem.EmbedMultipleConfs(mol_h, numConfs=max(1, int(n_confs)), params=params))
        if not cids:
            filtered_out.append({"smiles": can, "label": label, "reason": "EMBED_FAILED"})
            continue

        best_pose: dict[str, Any] | None = None
        for cid in cids:
            if time.monotonic() - t0 >= max_seconds:
                timed_out = True
                break
            try:
                allchem.MMFFOptimizeMolecule(mol_h, confId=cid, maxIters=150)
            except Exception:
                pass
            align_score = None
            if rdmolalign is not None:
                try:
                    o3a = rdmolalign.GetCrippenO3A(mol_h, ref_mol_h, prbCid=cid, refCid=0)
                    o3a.Align()
                    align_score = float(o3a.Score())
                except Exception:
                    try:
                        o3a = rdmolalign.GetO3A(mol_h, ref_mol_h, prbCid=cid, refCid=0)
                        o3a.Align()
                        align_score = float(o3a.Score())
                    except Exception:
                        continue
            no_h = chem.RemoveHs(mol_h)
            conf = no_h.GetConformer(cid)
            clash_count = 0
            min_clear = float("inf")
            for ai in range(no_h.GetNumAtoms()):
                p = conf.GetAtomPosition(ai)
                d, _ = prot_grid.min_distance((p.x, p.y, p.z), 6.0)
                if d < min_clear:
                    min_clear = d
                if d < clash_cutoff:
                    clash_count += 1

            # Build single-conformer MolRecord for this conformer
            cand_atoms: list[AtomRecord] = []
            for ai in range(no_h.GetNumAtoms()):
                at = no_h.GetAtomWithIdx(ai)
                p = conf.GetAtomPosition(ai)
                elem = at.GetSymbol().upper()
                cand_atoms.append(
                    AtomRecord(
                        serial=ai + 1,
                        name=f"{elem}{ai + 1}",
                        resname="LIG",
                        chain="Z",
                        resseq=1,
                        element=elem,
                        xyz=(float(p.x), float(p.y), float(p.z)),
                        is_hetatm=True,
                        formal_charge=int(at.GetFormalCharge()),
                    )
                )
            cand_rec = rdkit_mol_to_mol_record(no_h)
            cand_rec.atoms = cand_atoms
            c_ifp = compute_geometric_ifp_from_records(
                protein,
                metals,
                cand_rec,
                prot_grid=prot_grid,
                metal_grid=metal_grid,
                prot_rings=prot_rings,
            )
            comp = _compare_ifp_sets(ref_set, set(c_ifp["fingerprint"]))
            pose_entry = {
                "conf_id": int(cid),
                "align_score": round(align_score, 3) if align_score is not None else None,
                "clash_count": clash_count,
                "min_receptor_clearance_A": round(min_clear, 3) if math.isfinite(min_clear) else None,
                "contact_jaccard": comp["jaccard_similarity"],
                "contact_recall": comp["reference_contact_recall"],
                "contact_precision": comp["candidate_contact_precision"],
                "extra_contacts_count": len(comp["gained"]),
                "lost_contacts": comp["lost"],
                "extra_contacts": comp["gained"][:8],
            }
            if best_pose is None or (
                (pose_entry["clash_count"] > 2, -pose_entry["contact_jaccard"], pose_entry["extra_contacts_count"], -pose_entry["contact_recall"], pose_entry["clash_count"])
                < (best_pose["clash_count"] > 2, -best_pose["contact_jaccard"], best_pose["extra_contacts_count"], -best_pose["contact_recall"], best_pose["clash_count"])
            ):
                best_pose = pose_entry

        if best_pose is not None:
            scored.append({
                "smiles": can,
                "label": label,
                "tanimoto_2d": round(sim_tan, 4),
                "mcs_fraction": round(mcs_frac, 4) if mcs_frac is not None else None,
                "heavy_atoms": heavy_n,
                "rotatable_bonds": rot_bonds,
                "ring_count": ring_count,
                **best_pose,
            })

    scored.sort(
        key=lambda c: (
            c["clash_count"] > 0,
            -c["contact_jaccard"],
            c["extra_contacts_count"],
            -c["contact_recall"],
            c["clash_count"],
            c["rotatable_bonds"],
            c["smiles"],
        )
    )
    return {
        "ok": True,
        "schema": "md-complex-screen-hops/1",
        "reference_contact_count": len(ref_set),
        "reference_contacts": sorted(ref_set),
        "total_input_count": len(raw_inputs),
        "evaluated_count": evaluated,
        "scored_count": len(scored),
        "filtered_out_count": len(filtered_out),
        "timed_out": timed_out,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "candidates": scored[: max(1, int(top))],
        "filtered_out": filtered_out[:20],
    }


_ANCHOR_CLASS_PRIORITY: dict[str, int] = {
    "metal": 0,
    "salt_bridge": 1,
    "hbond": 2,
    "pi_cation": 3,
    "pi_stacking": 4,
    "halogen": 5,
    "hydrophobic": 6,
}


def _extract_ordered_lost_anchor_residues(lost_contacts: list[str]) -> list[str]:
    parsed: list[tuple[int, str, str]] = []
    for key in lost_contacts:
        parts = key.split(":")
        if len(parts) == 3:
            ch, res_tok, cls = parts
            prio = _ANCHOR_CLASS_PRIORITY.get(cls, 9)
            parsed.append((prio, f"{ch}:{res_tok}", key))
        else:
            parsed.append((9, key, key))
    parsed.sort(key=lambda item: (item[0], item[1], item[2]))
    seen: set[str] = set()
    ordered: list[str] = []
    for _, res_id, _ in parsed:
        if res_id not in seen:
            seen.add(res_id)
            ordered.append(res_id)
    return ordered


def _synthesize_pose_remediations(
    *,
    clash_cutoff: float,
    worst_clashes: list[dict[str, Any]],
    lost_contacts: list[str],
    lost_anchor_residues: list[str],
    gained_contacts: list[str],
    extra_contact_fraction: float,
    warnings: list[str],
) -> list[str]:
    prescriptions: list[str] = []
    if worst_clashes:
        top_c = worst_clashes[0]
        prescriptions.append(
            f"STERIC_RELIEF: Trim substituent volume or shorten linker/vector at ligand atom "
            f"{top_c['ligand_atom']} clashing with {top_c['receptor_residue_atom']} "
            f"(d={top_c['distance_A']:.2f} A < {clash_cutoff:.2f} A; overlap={top_c['overlap_A']:.2f} A)."
        )
    if lost_contacts:
        polar_lost = [
            k for k in lost_contacts if any(k.endswith(f":{cls}") for cls in ("metal", "salt_bridge", "hbond"))
        ]
        if polar_lost:
            prescriptions.append(
                f"RESTORE_POLAR_ANCHORS: Re-establish directional donor/acceptor/charge geometry to "
                f"recover lost polar anchor contact(s) {', '.join(polar_lost[:4])} "
                f"on residue(s) {', '.join(lost_anchor_residues[:4])}."
            )
        else:
            prescriptions.append(
                f"RESTORE_SUBPOCKET_ANCHORS: Re-align core ring/hydrophobic vector to recover lost "
                f"reference contact(s) {', '.join(lost_contacts[:4])}."
            )
    if "EXTRA_CONTACTS_PENALTY" in warnings:
        prescriptions.append(
            f"PRUNE_EXCESS_CONTACTS: Remove peripheral non-specific bulk responsible for "
            f"{len(gained_contacts)} extra contact(s) ({', '.join(gained_contacts[:4])}; "
            f"extra_contact_fraction={extra_contact_fraction:.2f}) diluting IFP Jaccard."
        )
    if "STRICT_GT_075_BOUNDARY" in warnings and "EXTRA_CONTACTS_PENALTY" not in warnings:
        prescriptions.append(
            "CLEAR_STRICT_075_BOUNDARY: Recover >= 1 lost reference contact or prune >= 1 extra contact "
            "so IFP Jaccard clears strict > 0.75 with margin (>= 0.80)."
        )
    if not prescriptions:
        prescriptions.append(
            f"POSE_CLEAN: Zero steric clashes (< {clash_cutoff:.2f} A), high anchor retention, "
            "and no excess-contact Jaccard dilution."
        )
    return prescriptions


def _audit_single_pose_counterexamples(
    *,
    cand_file: Path,
    ref_set: set[str],
    ref_rec_atoms: list[AtomRecord] | None,
    fallback_receptor_path: Path | None,
    cand_ligand: str | Path | None,
    cand_ligand_resname: str | None,
    cand_engine: str,
    clash_cutoff: float,
) -> dict[str, Any]:
    suf = cand_file.suffix.lower()
    res_map: dict[tuple[str, int], tuple[str, int, str]] = {}
    remapped = False

    if suf in (".sdf", ".mol"):
        if not ref_rec_atoms or fallback_receptor_path is None:
            raise ValueError(
                "Ligand-only SDF candidate requires --pocket-pdb (or a receptor-containing --reference complex)."
            )
        cand_protein = [
            a
            for a in ref_rec_atoms
            if not a.is_hydrogen
            and a.resname not in SOLVENT_RESNAMES
            and (not a.is_hetatm or a.resname in COFACTOR_RESNAMES)
        ]
        cand_metals = [
            a
            for a in ref_rec_atoms
            if a.is_hetatm and (a.element in METAL_ELEMENTS or a.resname in METAL_ELEMENTS)
        ]
        cand_lig = parse_ligand_file(cand_file, resname=cand_ligand_resname)
        c_ifp = compute_complex_interactions(
            receptor_path=fallback_receptor_path,
            ligand_path=cand_file,
            ligand_resname=cand_ligand_resname,
            engine=cand_engine,
        )
    else:
        cand_all = parse_structure(cand_file)
        if cand_ligand is not None:
            cand_protein = [
                a
                for a in cand_all
                if not a.is_hydrogen
                and a.resname not in SOLVENT_RESNAMES
                and (not a.is_hetatm or a.resname in COFACTOR_RESNAMES)
            ]
            cand_metals = [
                a
                for a in cand_all
                if a.is_hetatm and (a.element in METAL_ELEMENTS or a.resname in METAL_ELEMENTS)
            ]
            cand_lig = parse_ligand_file(Path(cand_ligand).resolve(), resname=cand_ligand_resname)
        else:
            cand_protein, cand_metals, cand_lig = _split_complex_atoms(
                cand_all,
                ligand_resname=cand_ligand_resname,
            )
        if ref_rec_atoms is not None:
            res_map, remapped = _build_residue_mapping(ref_rec_atoms, cand_all)
        c_ifp = _load_ifp(
            cand_file,
            ligand_path=cand_ligand,
            ligand_resname=cand_ligand_resname,
            engine=cand_engine,
        )

    rec_heavy = cand_protein + cand_metals
    if not rec_heavy:
        raise ValueError(f"No receptor heavy atoms found while auditing {cand_file}")
    lig_heavy = cand_lig.heavy_atoms()
    if not lig_heavy:
        raise ValueError(f"No ligand heavy atoms found while auditing {cand_file}")

    rec_grid = SpatialGrid([a.xyz for a in rec_heavy], cell_size=max(3.5, clash_cutoff + 0.5))
    clashes: list[dict[str, Any]] = []
    clashing_lig_atoms: set[str] = set()
    min_clear = float("inf")

    for idx, la in enumerate(lig_heavy):
        lig_label = la.name.strip() if la.name and la.name.strip() else f"{la.element}{idx + 1}"
        d_min, _ = rec_grid.min_distance(la.xyz, 8.0)
        if d_min < min_clear:
            min_clear = d_min
        for pi, dist in rec_grid.query_radius(la.xyz, clash_cutoff):
            if dist >= clash_cutoff - 1e-12:
                continue
            pa = rec_heavy[pi]
            mapped = res_map.get((pa.chain, pa.resseq))
            if mapped is not None:
                r_ch, r_seq, r_name = mapped
            else:
                r_ch, r_seq, r_name = pa.chain, pa.resseq, pa.resname
            res_label = f"{r_ch}:{r_name}{r_seq}"
            clashing_lig_atoms.add(lig_label)
            clashes.append(
                {
                    "ligand_atom": lig_label,
                    "receptor_residue": res_label,
                    "receptor_atom": pa.name,
                    "receptor_residue_atom": f"{res_label}.{pa.name}",
                    "distance_A": round(dist, 3),
                    "overlap_A": round(clash_cutoff - dist, 3),
                }
            )

    clashes.sort(key=lambda c: (c["distance_A"], c["ligand_atom"], c["receptor_residue_atom"]))

    c_set = set(c_ifp.get("fingerprint") or c_ifp.get("residue_class_keys") or [])
    if res_map:
        c_set = _remap_ifp_keys(c_set, res_map)
    comp = _compare_ifp_sets(ref_set, c_set)
    lost_contacts = comp["lost"]
    gained_contacts = comp["gained"]
    lost_anchors = _extract_ordered_lost_anchor_residues(lost_contacts)
    cand_cnt = comp["candidate_count"]
    extra_frac = round(len(gained_contacts) / cand_cnt, 4) if cand_cnt > 0 else 0.0

    warnings: list[str] = []
    if clashes:
        warnings.append("SEVERE_STERIC_CLASH")
    if lost_anchors:
        warnings.append("LOST_ANCHOR_CONTACTS")
    extra_penalty = bool(
        extra_frac > 0.50
        or (comp["reference_contact_recall"] >= 0.80 and comp["tanimoto_similarity"] <= 0.75 + 1e-9)
    )
    if extra_penalty:
        warnings.append("EXTRA_CONTACTS_PENALTY")
    if abs(comp["tanimoto_similarity"] - 0.75) <= 0.005:
        warnings.append("STRICT_GT_075_BOUNDARY")

    prescriptions = _synthesize_pose_remediations(
        clash_cutoff=clash_cutoff,
        worst_clashes=clashes[:8],
        lost_contacts=lost_contacts,
        lost_anchor_residues=lost_anchors,
        gained_contacts=gained_contacts,
        extra_contact_fraction=extra_frac,
        warnings=warnings,
    )

    return {
        "model": cand_file.name,
        "ok": True,
        "engine": str(c_ifp.get("engine") or cand_engine),
        "residue_mapping_applied": remapped,
        "clash_cutoff_A": round(clash_cutoff, 3),
        "clash_count": len(clashes),
        "clashing_ligand_atom_count": len(clashing_lig_atoms),
        "min_receptor_clearance_A": round(min_clear, 3) if math.isfinite(min_clear) else None,
        "worst_clashes": clashes[:10],
        "reference_contact_count": comp["reference_count"],
        "candidate_contact_count": cand_cnt,
        "contact_jaccard": comp["jaccard_similarity"],
        "contact_recall": comp["reference_contact_recall"],
        "contact_precision": comp["candidate_contact_precision"],
        "preserved_contacts": comp["preserved"],
        "lost_contacts": lost_contacts,
        "lost_anchor_residues": lost_anchors,
        "gained_contacts": gained_contacts,
        "extra_contact_count": len(gained_contacts),
        "extra_contact_fraction": extra_frac,
        "extra_contacts_penalty": extra_penalty,
        "warnings": warnings,
        "remediation_prescriptions": prescriptions,
    }


def audit_pose_counterexamples(
    reference_path: str | Path,
    candidate_path: str | Path,
    *,
    pocket_pdb: str | Path | None = None,
    clash_cutoff: float = 2.2,
    ref_ligand: str | Path | None = None,
    cand_ligand: str | Path | None = None,
    ref_ligand_resname: str | None = None,
    cand_ligand_resname: str | None = None,
    engine: str = "auto",
) -> dict[str, Any]:
    """Audit 3D ligand-receptor complex(es) and emit concrete ARBITER structural counterexamples."""
    rpath = Path(reference_path).resolve()
    cpath = Path(candidate_path).resolve()
    ppath = Path(pocket_pdb).resolve() if pocket_pdb is not None else None
    cutoff = float(clash_cutoff)
    if cutoff <= 0.0:
        raise ValueError(f"--clash-cutoff must be positive, got {clash_cutoff}")

    if rpath.suffix.lower() in (".sdf", ".mol"):
        if ppath is None:
            raise ValueError("Reference ligand SDF/MOL requires --pocket-pdb for receptor context.")
        ref_ifp = _load_ifp(
            ppath,
            ligand_path=rpath,
            ligand_resname=ref_ligand_resname,
            engine=engine,
        )
        ref_rec_atoms: list[AtomRecord] | None = parse_structure(ppath)
        fallback_rec_path: Path | None = ppath
    else:
        ref_ifp = _load_ifp(
            rpath,
            ligand_path=ref_ligand,
            ligand_resname=ref_ligand_resname,
            engine=engine,
        )
        if ppath is not None:
            ref_rec_atoms = parse_structure(ppath)
            fallback_rec_path = ppath
        elif rpath.suffix.lower() != ".json" and rpath.is_file():
            ref_rec_atoms = parse_structure(rpath)
            fallback_rec_path = rpath
        else:
            ref_rec_atoms = None
            fallback_rec_path = None

    ref_set = set(ref_ifp.get("fingerprint") or ref_ifp.get("residue_class_keys") or [])
    ref_engine = str(ref_ifp.get("engine") or engine)
    cand_engine = (
        "plip"
        if (engine == "auto" and ref_engine == "plip")
        else (
            "geometric"
            if (engine == "auto" and ref_engine == "pure_python_3d" and rpath.suffix.lower() != ".json")
            else engine
        )
    )

    if cpath.is_dir():
        model_files = _discover_model_files(cpath)
        if not model_files:
            raise ValueError(f"No .cif or .pdb pose files found under {cpath}")
        conf_map = _load_model_confidences(cpath)
        per_model: list[dict[str, Any]] = []

        for mf in model_files:
            try:
                single = _audit_single_pose_counterexamples(
                    cand_file=mf,
                    ref_set=ref_set,
                    ref_rec_atoms=ref_rec_atoms,
                    fallback_receptor_path=fallback_rec_path,
                    cand_ligand=cand_ligand,
                    cand_ligand_resname=cand_ligand_resname,
                    cand_engine=cand_engine,
                    clash_cutoff=cutoff,
                )
            except Exception as exc:
                per_model.append({"model": mf.name, "ok": False, "error": str(exc)})
                continue
            cscore = _model_confidence_for_file(mf, conf_map)
            if cscore is not None:
                single["confidence_score"] = cscore
            per_model.append(single)

        ok_models = [m for m in per_model if m.get("ok")]
        if not ok_models:
            raise ValueError(f"Failed to audit counterexamples for all {len(model_files)} models in {cpath}")

        with_conf = [m for m in ok_models if "confidence_score" in m]
        rep_model = (
            max(with_conf, key=lambda m: float(m["confidence_score"]))
            if with_conf
            else ok_models[0]
        )

        ok_n = len(ok_models)
        consensus_thresh = max(1, (ok_n + 1) // 2)
        lost_freq: Counter[str] = Counter()
        gained_freq: Counter[str] = Counter()
        all_clashes: list[dict[str, Any]] = []
        for m in ok_models:
            for lc in m["lost_contacts"]:
                lost_freq[lc] += 1
            for gc in m["gained_contacts"]:
                gained_freq[gc] += 1
            for cl in m["worst_clashes"]:
                all_clashes.append({"model": m["model"], **cl})
        all_clashes.sort(key=lambda c: (c["distance_A"], c["model"], c["ligand_atom"]))

        consensus_lost = sorted(k for k, cnt in lost_freq.items() if cnt >= consensus_thresh)
        consensus_gained = sorted(k for k, cnt in gained_freq.items() if cnt >= consensus_thresh)
        consensus_lost_anchors = _extract_ordered_lost_anchor_residues(consensus_lost)
        mean_recall = round(statistics.mean(float(m["contact_recall"]) for m in ok_models), 4)
        mean_jaccard = round(statistics.mean(float(m["contact_jaccard"]) for m in ok_models), 4)
        mean_extra_frac = round(statistics.mean(float(m["extra_contact_fraction"]) for m in ok_models), 4)
        total_clash_models = sum(1 for m in ok_models if int(m["clash_count"]) > 0)

        ens_warnings: list[str] = []
        if all_clashes:
            ens_warnings.append("SEVERE_STERIC_CLASH")
        if consensus_lost_anchors:
            ens_warnings.append("LOST_ANCHOR_CONTACTS")
        ens_extra_penalty = bool(
            mean_extra_frac > 0.50
            or any(m["extra_contacts_penalty"] for m in ok_models)
        )
        if ens_extra_penalty:
            ens_warnings.append("EXTRA_CONTACTS_PENALTY")
        if abs(mean_jaccard - 0.75) <= 0.005 or abs(float(rep_model["contact_jaccard"]) - 0.75) <= 0.005:
            ens_warnings.append("STRICT_GT_075_BOUNDARY")

        ens_prescriptions = _synthesize_pose_remediations(
            clash_cutoff=cutoff,
            worst_clashes=all_clashes[:8],
            lost_contacts=consensus_lost or rep_model["lost_contacts"],
            lost_anchor_residues=consensus_lost_anchors or rep_model["lost_anchor_residues"],
            gained_contacts=consensus_gained or rep_model["gained_contacts"],
            extra_contact_fraction=mean_extra_frac,
            warnings=ens_warnings,
        )

        return {
            "ok": True,
            "schema": "md-complex-counterexamples/1",
            "mode": "ensemble",
            "reference": str(rpath),
            "candidate": str(cpath),
            "pocket_pdb": str(ppath) if ppath is not None else None,
            "clash_cutoff_A": round(cutoff, 3),
            "model_count": len(model_files),
            "scored_models": ok_n,
            "representative_model": rep_model["model"],
            "models_with_clashes": total_clash_models,
            "clash_count": sum(int(m["clash_count"]) for m in ok_models),
            "worst_clashes": all_clashes[:10],
            "contact_recall": mean_recall,
            "contact_jaccard": mean_jaccard,
            "lost_contacts": consensus_lost,
            "lost_anchor_residues": consensus_lost_anchors,
            "gained_contacts": consensus_gained,
            "extra_contact_fraction": mean_extra_frac,
            "extra_contacts_penalty": ens_extra_penalty,
            "warnings": ens_warnings,
            "remediation_prescriptions": ens_prescriptions,
            "per_model": per_model,
        }

    single_res = _audit_single_pose_counterexamples(
        cand_file=cpath,
        ref_set=ref_set,
        ref_rec_atoms=ref_rec_atoms,
        fallback_receptor_path=fallback_rec_path,
        cand_ligand=cand_ligand,
        cand_ligand_resname=cand_ligand_resname,
        cand_engine=cand_engine,
        clash_cutoff=cutoff,
    )
    return {
        "ok": True,
        "schema": "md-complex-counterexamples/1",
        "mode": "single",
        "reference": str(rpath),
        "candidate": str(cpath),
        "pocket_pdb": str(ppath) if ppath is not None else None,
        **{k: v for k, v in single_res.items() if k not in ("ok", "model")},
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-complex",
        description="Stateless pure-Python 3D complex IFP, diff, Kabsch RMSD, counterexample auditor, and Boltz-2 spec CLI.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_int = sub.add_parser("interactions", help="Compute 3D protein-ligand interaction fingerprint (PLIP or pure-Python).")
    p_int.add_argument("--complex", default=None, help="Complex PDB or mmCIF containing protein + ligand.")
    p_int.add_argument("--receptor", "--pdb", dest="receptor", default=None, help="Receptor PDB/mmCIF path.")
    p_int.add_argument("--ligand", default=None, help="Separate ligand SDF/PDB/mmCIF path.")
    p_int.add_argument("--ligand-resname", default=None, help="Optional HETATM residue name filter.")
    p_int.add_argument("--ligand-chain", default=None, help="Optional HETATM chain filter.")
    p_int.add_argument("--engine", choices=("auto", "plip", "geometric"), default="auto", help="IFP engine (default: auto = PLIP when available).")
    p_int.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_diff = sub.add_parser("diff", help="Compare reference vs candidate IFPs (supports multi-model pose directories).")
    p_diff.add_argument("--reference", required=True, help="Reference complex PDB/CIF or interactions JSON.")
    p_diff.add_argument("--candidate", required=True, help="Candidate complex PDB/CIF, JSON, or directory of poses.")
    p_diff.add_argument("--ref-ligand", default=None, help="Optional separate reference ligand file.")
    p_diff.add_argument("--cand-ligand", default=None, help="Optional separate candidate ligand file.")
    p_diff.add_argument("--ref-ligand-resname", "--reference-ligand-resname", dest="ref_ligand_resname", default=None, help="Optional reference ligand resname.")
    p_diff.add_argument("--cand-ligand-resname", "--candidate-ligand-resname", dest="cand_ligand_resname", default=None, help="Optional candidate ligand resname.")
    p_diff.add_argument("--engine", choices=("auto", "plip", "geometric"), default="auto", help="IFP engine (default: auto = PLIP when available).")
    p_diff.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_rmsd = sub.add_parser("pose-rmsd", help="Compute pocket-aligned or Kabsch heavy-atom RMSD vs placed fragment(s).")
    p_rmsd.add_argument("--reference", required=True, nargs="+", help="One or more placed reference fragment SDF/PDB files.")
    p_rmsd.add_argument("--candidate", required=True, help="Candidate 3D pose SDF/PDB/CIF file or directory of poses.")
    p_rmsd.add_argument("--pocket-pdb", "--receptor", dest="pocket_pdb", default=None, help="Reference receptor PDB/CIF for pocket C-alpha superposition before measuring fragment RMSD.")
    p_rmsd.add_argument("--pocket-radius", type=float, default=10.0, help="Pocket C-alpha selection radius around fragments in Angstroms (default: 10.0).")
    p_rmsd.add_argument("--atom-map", default=None, help="Optional explicit 0-based atom index pairs 'f0:c0,f1:c1,...' or JSON file.")
    p_rmsd.add_argument("--ligand-resname", default=None, help="Optional HETATM resname if candidate is a complex PDB/CIF.")
    p_rmsd.add_argument("--ligand-chain", default=None, help="Optional HETATM chain if candidate is a complex PDB/CIF.")
    p_rmsd.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_boltz = sub.add_parser("boltz-spec", help="Generate generic Boltz-2 YAML/JSON input specification.")
    p_boltz.add_argument("--sequence", action="append", default=[], help="Protein AA sequence (repeatable, supports CHAIN:SEQ).")
    p_boltz.add_argument("--pdb", default=None, help="Optional receptor PDB/CIF to extract protein chain sequence(s).")
    p_boltz.add_argument("--smiles", action="append", required=True, help="Ligand SMILES string (repeatable, supports CHAIN:SMILES).")
    p_boltz.add_argument("--pocket-residues", default=None, help="Optional comma-separated pocket contacts (e.g. 'A:45,A:78').")
    p_boltz.add_argument("--binder", default=None, help="Optional ligand chain ID for pocket constraint binder.")
    p_boltz.add_argument("--msa", default=None, help="Optional MSA path (e.g. .a3m or 'empty').")
    p_boltz.add_argument("--version", type=int, default=1, help="Boltz YAML schema version (default: 1).")
    p_boltz.add_argument("--format", choices=("yaml", "json"), default="yaml", help="Serialized output file format (default: yaml).")
    p_boltz.add_argument("--output", default=None, help="Optional path to write the rendered YAML/JSON spec.")
    p_boltz.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_hops = sub.add_parser("screen-hops", help="Rigid 3D pharmacophore alignment + local Jaccard IFP pre-screening for scaffold hops.")
    p_hops.add_argument("--complex", default=None, help="Reference complex PDB or mmCIF containing protein + reference ligand.")
    p_hops.add_argument("--receptor", "--pdb", dest="receptor", default=None, help="Optional separate receptor PDB/mmCIF.")
    p_hops.add_argument("--ref-ligand", default=None, help="Optional separate reference ligand SDF/PDB.")
    p_hops.add_argument("--ref-smiles", default=None, help="Optional reference ligand SMILES for PDB bond-order assignment.")
    p_hops.add_argument("--ligand-resname", default=None, help="Optional HETATM residue name filter.")
    p_hops.add_argument("--ligand-chain", default=None, help="Optional HETATM chain filter.")
    p_hops.add_argument("--smiles", action="append", default=[], help="Candidate SMILES (repeatable).")
    p_hops.add_argument("--smiles-file", default=None, help="File with candidate SMILES (one per line).")
    p_hops.add_argument("--max-tanimoto", type=float, default=0.50, help="Max 2D Morgan Tanimoto vs reference (default: 0.50; <0 disables).")
    p_hops.add_argument("--max-mcs", type=float, default=0.65, help="Max MCS fraction vs reference (default: 0.65; <0 disables).")
    p_hops.add_argument("--clash-cutoff", type=float, default=2.2, help="Receptor heavy-atom steric clash cutoff in Angstroms (default: 2.2).")
    p_hops.add_argument("--n-confs", type=int, default=8, help="Conformers per candidate for rigid alignment (default: 8).")
    p_hops.add_argument("--max-seconds", type=float, default=30.0, help="Wall-clock budget cap in seconds (default: 30.0).")
    p_hops.add_argument("--top", type=int, default=20, help="Max ranked candidates to return (default: 20).")
    p_hops.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p_hops.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_cex = sub.add_parser(
        "counterexamples",
        help="Compiled SOP: audit 3D complex pose(s) for steric clashes, lost anchors, excess contacts, and remediation prescriptions.",
    )
    p_cex.add_argument("--reference", required=True, help="Reference complex PDB/CIF (or placed fragment SDF with --pocket-pdb).")
    p_cex.add_argument("--candidate", required=True, help="Candidate complex PDB/CIF/SDF or directory of poses.")
    p_cex.add_argument("--pocket-pdb", "--receptor", dest="pocket_pdb", default=None, help="Optional reference receptor PDB/CIF.")
    p_cex.add_argument("--clash-cutoff", type=float, default=2.2, help="Receptor-ligand heavy-atom steric clash cutoff in Angstroms (default: 2.2).")
    p_cex.add_argument("--ref-ligand", default=None, help="Optional separate reference ligand SDF/PDB.")
    p_cex.add_argument("--cand-ligand", default=None, help="Optional separate candidate ligand SDF/PDB.")
    p_cex.add_argument("--ref-ligand-resname", default=None, help="Optional reference HETATM ligand residue name.")
    p_cex.add_argument("--cand-ligand-resname", default=None, help="Optional candidate HETATM ligand residue name.")
    p_cex.add_argument("--engine", choices=("auto", "plip", "geometric"), default="auto", help="IFP engine (default: auto).")
    p_cex.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.subcommand == "interactions":
            result = compute_complex_interactions(
                complex_path=args.complex,
                receptor_path=args.receptor,
                ligand_path=args.ligand,
                ligand_resname=args.ligand_resname,
                ligand_chain=args.ligand_chain,
                engine=args.engine,
            )
        elif args.subcommand == "diff":
            result = diff_complex_ifps(
                args.reference,
                args.candidate,
                ref_ligand=args.ref_ligand,
                cand_ligand=args.cand_ligand,
                ref_ligand_resname=args.ref_ligand_resname,
                cand_ligand_resname=args.cand_ligand_resname,
                engine=args.engine,
            )
        elif args.subcommand == "pose-rmsd":
            amap = _parse_atom_map(args.atom_map) if args.atom_map else None
            result = compute_pose_rmsd(
                args.reference,
                args.candidate,
                atom_map=amap,
                ligand_resname=args.ligand_resname,
                ligand_chain=args.ligand_chain,
                pocket_pdb=args.pocket_pdb,
                pocket_radius=args.pocket_radius,
            )
        elif args.subcommand == "boltz-spec":
            p_res = [r.strip() for r in args.pocket_residues.split(",") if r.strip()] if args.pocket_residues else None
            result = build_boltz_spec(
                sequences=args.sequence,
                pdb_path=args.pdb,
                smiles_list=args.smiles,
                pocket_residues=p_res,
                binder_id=args.binder,
                msa_path=args.msa,
                version=args.version,
                fmt=args.format,
                output_path=args.output,
            )
        elif args.subcommand == "screen-hops":
            result = screen_scaffold_hops(
                complex_path=args.complex,
                receptor_path=args.receptor,
                ref_ligand_path=args.ref_ligand,
                ref_smiles=args.ref_smiles,
                ligand_resname=args.ligand_resname,
                ligand_chain=args.ligand_chain,
                smiles_list=args.smiles,
                smiles_file=args.smiles_file,
                max_tanimoto=None if args.max_tanimoto < 0 else args.max_tanimoto,
                max_mcs=None if args.max_mcs < 0 else args.max_mcs,
                clash_cutoff=args.clash_cutoff,
                n_confs=args.n_confs,
                max_seconds=args.max_seconds,
                top=args.top,
                seed=args.seed,
            )
        elif args.subcommand == "counterexamples":
            result = audit_pose_counterexamples(
                args.reference,
                args.candidate,
                pocket_pdb=args.pocket_pdb,
                clash_cutoff=args.clash_cutoff,
                ref_ligand=args.ref_ligand,
                cand_ligand=args.cand_ligand,
                ref_ligand_resname=args.ref_ligand_resname,
                cand_ligand_resname=args.cand_ligand_resname,
                engine=args.engine,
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
