"""Preserve covalently attached PDB acetyl and N-methylamide cap coordinates.

The Amber pdb2gmx templates expect ACE and NME in the peptide chain, not
among the bulk heterogens after TER. Identify caps from supplied coordinates
before cleaning and reinsert their heavy atoms immediately before pdb2gmx.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

_NAMES = {"ACE": "ACE", "NME": "NME", "NMA": "NME"}
_HEAVY = {"ACE": ("CH3", "C", "O"), "NME": ("N", "CH3")}


def _require(ok, message):
    if not ok:
        raise ValueError("Peptide cap: " + message)


def _xyz(line):
    xyz = tuple(float(line[i : i + 8]) for i in (30, 38, 46))
    _require(all(map(math.isfinite, xyz)), "invalid heavy-atom coordinates")
    return xyz


def _key(row):
    return row[21:27]


def _name(row):
    return row[12:16].strip()


@dataclass(frozen=True)
class TerminalCap:
    kind: str
    key: str
    anchor: str
    rows: tuple[str, ...]
    reference: tuple[float, float, float]

    @property
    def nterm(self):
        return self.kind == "ACE"

    @property
    def anchor_name(self):
        return "N" if self.nterm else "C"

    def identity(self):
        return self.kind, self.key, self.anchor


def attached_caps(pdb: str) -> list[TerminalCap]:
    """Resolve terminal C-N bonds. SEQRES and TER alone cannot define a cap."""
    groups = defaultdict(list)
    peptide = defaultdict(dict)
    for line in pdb.splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        name = line[17:20].strip()
        if name in _NAMES:
            groups[name, _key(line)].append(line)
        elif line.startswith("ATOM  ") and _name(line) in ("CA", "C", "N"):
            peptide[line[21]].setdefault(_key(line), []).append(line)
    result = []
    used = set()
    for (name, key), group in groups.items():
        cap = _NAMES[name]
        residues = {k: rows for k, rows in peptide[key[0]].items() if any(_name(r) == "CA" for r in rows)}
        first = cap == "ACE"
        partner = "N" if first else "C"
        connection = "C" if first else "N"
        link = [row for row in group if _name(row) == connection]
        anchor = next(iter(residues) if first else reversed(residues), None)
        points = [row for row in residues.get(anchor, ()) if _name(row) == partner]
        # Do not reinterpret an isolated crystallization additive as a covalent cap.
        # A short bond to an internal or different peptide is not safe to discard.
        if not residues or (link and points and all(math.dist(_xyz(a), _xyz(b)) > 2.0 for a in points for b in link)):
            bonded = any(
                _name(row) == partner and math.dist(_xyz(row), _xyz(atom)) <= 1.7
                for chains in peptide.values() for rows in chains.values() for row in rows for atom in link
            )
            _require(not bonded and not any(r.startswith("ATOM  ") for r in group),
                     f"{name} {key} is not attached to its chain terminus")
            continue
        _require(len(link) == len(points) == 1 and not points[0][16].strip(), f"ambiguous link for {key}")
        _require((key[0], cap) not in used and key not in residues, f"duplicate cap or residue {key}")
        used.add((key[0], cap))
        point = _xyz(points[0])
        _require(1.05 <= math.dist(point, _xyz(link[0])) <= 1.70, f"invalid C-N bond for {key}")
        atoms = {}
        for row in group:
            atom = _name(row)
            if atom.lstrip("0123456789").startswith(("H", "D")):
                continue
            _require(not row[16].strip(), f"alternate cap location {key}")
            occ = row[54:60].strip()
            _require(not occ or 0 < float(occ) <= 1, f"invalid occupancy for {key}")
            if cap == "NME" and atom == "C":
                atom = "CH3"
            _require(atom not in atoms, f"duplicate {cap} {atom}")
            atoms[atom] = "ATOM  " + row[6:12] + f" {atom:<3} {cap}" + row[20:]
        _require(set(atoms) == set(_HEAVY[cap]), f"incomplete or unsupported {name} {key}")
        centre = _xyz(atoms[connection])
        _require(1.15 <= math.dist(centre, _xyz(atoms["CH3"])) <= 1.85, f"invalid methyl bond at {key}")
        if first:
            _require(1.0 <= math.dist(centre, _xyz(atoms["O"])) <= 1.5, f"invalid carbonyl at {key}")
        result.append(TerminalCap(cap, key, anchor, tuple(atoms[n] for n in _HEAVY[cap]), point))
    return result


def without_caps(text: str, caps: list[TerminalCap]) -> str:
    """Leave a clean, uncapped intermediate for tools that rebuild standard residues."""
    keys = {(cap.kind, cap.key) for cap in caps}
    lines = [
        row for row in text.splitlines()
        if not (row.startswith(("ATOM  ", "HETATM")) and (_NAMES.get(row[17:20].strip()), _key(row)) in keys)
    ]
    return "\n".join(lines) + "\n"


def restore_caps(text: str, caps: list[TerminalCap]) -> str:
    """Restore heavy coordinates in the right chain, including PDB insertion codes."""
    lines = without_caps(text, caps).splitlines()
    before, after, remove = {}, {}, set()
    for cap in caps:
        idx = [i for i, row in enumerate(lines) if row.startswith("ATOM  ") and _key(row) == cap.anchor]
        anchors = [i for i in idx if _name(lines[i]) == cap.anchor_name]
        _require(len(anchors) == 1 and idx == list(range(idx[0], idx[-1] + 1)),
                 f"cleaning changed terminal residue {cap.anchor}")
        _require(math.dist(_xyz(lines[anchors[0]]), cap.reference) < 0.1, f"moved terminal atom {cap.anchor}")
        if cap.nterm:
            before[idx[0]] = cap.rows
        else:
            # PDBFixer may have added the second carboxylate oxygen.
            remove.update(i for i in idx if _name(lines[i]) in {"OXT", "OT2", "OC2"})
            for i in idx:
                if _name(lines[i]) in {"OT1", "OC1"}:
                    lines[i] = lines[i][:12] + " O  " + lines[i][16:]
            after[idx[-1]] = cap.rows
    out = []
    for i, line in enumerate(lines):
        out.extend(before.get(i, ()))
        if i not in remove:
            out.append(line)
        out.extend(after.get(i, ()))
    fixed = "\n".join(out) + "\n"
    _require(Counter(c.identity() for c in attached_caps(fixed)) == Counter(c.identity() for c in caps),
             "ambiguous chain after restoring caps")
    return fixed


def for_template(text: str, ff_dir: Path) -> str:
    """Use the selected RTP atom names. Different Amber distributions use C or CH3."""
    needed = {row[17:20] for row in text.splitlines() if row.startswith("ATOM  ") and row[17:20] in _HEAVY}
    if not needed:
        return text
    templates = defaultdict(set)
    residue = section = ""
    for line in (ff_dir / "aminoacids.rtp").read_text().splitlines():
        line = line.partition(";")[0].strip()
        if line.startswith("["):
            section = line.strip("[] ").strip()
            if section in needed or section not in {"atoms", "bonds", "angles", "dihedrals", "impropers", "exclusions"}:
                residue = section
        elif residue in needed and section == "atoms" and line and not line.startswith("#"):
            name = line.split()[0]
            if not name.lstrip("0123456789").startswith("H"):
                templates[residue].add(name)
    for name in needed:
        _require(templates[name] == set(_HEAVY[name]) or (name == "NME" and templates[name] == {"N", "C"}),
                 f"missing or incompatible {name} template in {ff_dir}")
    if templates.get("NME") != {"N", "C"}:
        return text
    return "\n".join(
        row[:12] + " C  " + row[16:]
        if row.startswith("ATOM  ") and row[17:20] == "NME" and _name(row) == "CH3" else row
        for row in text.splitlines()
    ) + "\n"


def validate_caps(caps: list[TerminalCap], folder: Path) -> list[dict]:
    """Check the assembled peptide inventory, charge and covalent cap connections."""
    from prism.gromacs_topology import records

    top = folder / "topol.top"
    if not caps and not top.is_file():
        return []
    text = top.read_text()
    files = [top]
    for path in re.findall(r'(?m)^[ \t]*#\s*include\s*"(?:\./)?(topol_Protein[\w.-]*\.itp)"', text):
        files.append(folder / path)
    molecules = Counter()
    for _, section, fields in records(top):
        if section == "molecules" and fields[0].startswith("Protein"):
            molecules[fields[0]] += int(fields[1])
    expected = Counter((c.kind, c.key[1:].strip(), c.anchor[1:].strip()) for c in caps)
    seen = Counter()
    results = []
    for file in files:
        atoms, bonds = {}, set()
        name = None
        for _, section, fields in records(file):
            if section == "moleculetype":
                if atoms:
                    # pdb2gmx writes one protein per file. Do not mislabel its
                    # atoms with a later solvent, ion, or ligand molecule name.
                    _require(not fields[0].startswith("Protein"), f"ambiguous chains in {file.name}")
                    break
                name = fields[0]
                continue
            if not name or not name.startswith("Protein"):
                continue
            if section == "atoms":
                _require(int(fields[0]) not in atoms, f"duplicate atom index in {file.name}")
                atoms[int(fields[0])] = fields
            elif section == "bonds":
                bonds.add(tuple(sorted(map(int, fields[:2]))))
        if not atoms:
            continue
        by_cap = defaultdict(list)
        for index, row in atoms.items():
            if row[3] in _HEAVY:
                by_cap[row[3], row[2]].append(index)
        for (kind, number), ids in by_cap.items():
            _require(molecules[name] == 1, f"inactive or duplicate capped molecule {name}")
            first = kind == "ACE"
            _require(ids == (list(range(1, 7)) if first else list(range(max(ids) - 5, max(ids) + 1))),
                     f"incomplete {kind} {number}")
            if not first:
                _require(all(a[3] == "ZN" for i, a in atoms.items() if i > max(ids)), "internal NME")
            charge = math.fsum(float(atoms[i][6]) for i in ids)
            _require(abs(charge) < 1e-5, f"non-neutral {kind} {number}")
            labels = {atoms[i][4]: i for i in ids if not atoms[i][4].lstrip("0123456789").startswith("H")}
            if not first and "C" in labels:
                labels["CH3"] = labels.pop("C")
            _require(set(labels) == set(_HEAVY[kind]), f"wrong heavy atoms for {kind}")
            central = labels["C" if first else "N"]
            internal = {pair for pair in bonds if all(i in ids for i in pair)}
            attached = [(i, j) if i in ids else (j, i) for i, j in bonds if (i in ids) != (j in ids)]
            _require(len(internal) == 5 and len(attached) == 1 and attached[0][0] == central,
                     f"invalid connectivity of {kind} {number}")
            methyl = labels["CH3"]
            neighbors = defaultdict(set)
            for i, j in internal:
                neighbors[i].add(j)
                neighbors[j].add(i)
            hydrogens = set(ids) - set(labels.values())
            _require(
                central in neighbors[methyl] and len(neighbors[methyl] & hydrogens) == 3
                and all(len(neighbors[h]) == 1 for h in hydrogens)
                and (neighbors[central] == {methyl, labels["O"]} if first else len(neighbors[central] & hydrogens) == 1),
                f"invalid internal bonds in {kind} {number}",
            )
            other = atoms[attached[0][1]]
            _require(other[4] == ("N" if first else "C"), f"wrong peptide link for {kind}")
            identity = kind, number, other[2]
            seen[identity] += 1
            _require(seen[identity] <= expected[identity], f"unexpected {kind} {number}")
            chain = re.fullmatch(r"Protein_chain_(.)", name)
            if chain:
                _require(any(c.key[0] == chain[1] and (c.kind, c.key[1:].strip(), c.anchor[1:].strip()) == identity
                             for c in caps), f"wrong peptide chain for {kind} {number}")
            results.append(dict(kind=kind, molecule=name, residue=number, partner=other[2], charge_e=charge))
    _require(seen == expected, "activated topology differs from supplied terminal cap inventory")
    return results
