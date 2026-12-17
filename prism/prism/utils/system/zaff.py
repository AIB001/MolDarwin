"""Translate Amber's ZAFF 201108 ZN2 site into an amber99sb pdb2gmx topology."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

from prism.gromacs_topology import records
from prism.zinc import MODEL, PARAMETERS, RECEIPT, TYPES, ZincSite, check, fingerprint

_KCAL = 4.184


def load_parameters():
    """Use the original Amber release locally. Never download or guess a force field."""
    directory = os.environ.get("PRISM_ZAFF_DIR")
    check(directory, "set PRISM_ZAFF_DIR to the Amber 201108 ZAFF.prep and ZAFF.frcmod directory")
    files = {}
    for name, digest in PARAMETERS.items():
        content = (Path(directory) / name).read_bytes()
        check(hashlib.sha256(content).hexdigest() == digest, f"unverified {name}")
        files[name] = content.decode("ascii").splitlines()

    charges = defaultdict(dict)
    residue = None
    for line in files["ZAFF.prep"]:
        fields = line.split()
        if len(fields) > 1 and fields[1] == "INT":
            residue = fields[0]
        if residue in {"HE1", "CY2", "ZN2"} and len(fields) == 11 and fields[1] != "DUMM":
            atom = {"HN": "H", "HB3": "HB1"}.get(fields[1], fields[1])
            charges[residue][atom] = float(fields[-1])
    check([len(charges[k]) for k in ("CY2", "HE1", "ZN2")] == [10, 17, 1], "incomplete charges")
    # The original rounded PREP charges sum to -1.00005 e for this cluster.
    q = math.fsum(charges["CY2"].values()) * 3 + math.fsum(charges["HE1"].values()) + charges["ZN2"]["ZN"]
    correction = -1.0 - q
    check(abs(correction) < 1.0e-4, "unexpected centre charge")
    charges["ZN2"]["ZN"] += correction

    params = defaultdict(dict)
    section = ""
    for line in files["ZAFF.frcmod"]:
        fields = line.split()
        if len(fields) == 1:
            section = fields[0]
        elif fields and section in ("BOND", "ANGL", "DIHE", "NONB"):
            # Amber records use fixed-width atom type columns.
            width = {"BOND": 5, "ANGL": 8, "DIHE": 11, "NONB": 2}[section]
            label = line[:width].replace(" ", "")
            if set(label.split("-")) & {"ZN", "N1", "S2"}:
                params[section][label] = tuple(map(float, line[width:].split()))
    return charges, params, correction


def stage_protein(site: ZincSite, fixed: Path, directory: Path) -> Path:
    """Select thiolates and the neutral epsilon-protonated histidine on a copy."""
    rows = []
    seen = set()
    for row in fixed.read_text().splitlines():
        if row.startswith("ATOM  ") and row[21:22] == site.chain:
            number = int(row[22:26])
            if number in site.cysteines or number == site.histidine:
                cysteine = number in site.cysteines
                check(
                    not row[26:27].strip() and row[17:20] in (("CYS", "CYM") if cysteine else ("HIS", "HIE")),
                    f"residue identity changed at {number}",
                )
                atom = row[12:16].strip()
                if atom in (("HG", "HG1") if cysteine else ("HD1",)):
                    continue
                if atom == ("SG" if cysteine else "ND1"):
                    check(number not in seen, "duplicate donor")
                    seen.add(number)
                row = row[:17] + ("CYM" if cysteine else "HIE") + " " + row[21:]
        rows.append(row)
    check(len(seen) == 4, "cleaning changed donor identities")
    staged = directory / "zaff_protein.pdb"
    staged.write_text("\n".join(rows) + "\n")
    return staged


def _types(params):
    lines = ["; ZAFF ZN2 types with amber99sb bonded aliases", "[ atomtypes ]"]
    for key, name, bond_type, element, mass in (
        ("S2", "PRS2", "SH", 16, 32.06),
        ("N1", "PRN1", "NB", 7, 14.01),
        ("ZN", "PRZ2", "Zn", 30, 65.4),
    ):
        rmin_half, epsilon = params["NONB"][key]
        sigma = 0.2 * rmin_half / (2.0 ** (1.0 / 6.0))
        lines.append(f"{name} {bond_type} {element} {mass} 0.0 A {sigma:.10f} {epsilon * _KCAL:.10f}")
    return "\n".join(lines) + "\n"


def _terms(metal, donors, graph, atoms, params):
    """Enumerate every new path of one, two or three bonds through the metal."""
    additions = defaultdict(list)
    pairs = set()

    def add(section, indices, *values):
        additions[section].append(" ".join(map(str, (*indices, *values))))

    def angle(i, j, k, name):
        force, theta = params["ANGL"][name]
        add("angles", (i, j, k), 1, theta, round(2 * _KCAL * force, 8))

    def torsion(i, j, k, l, name):
        divisor, barrier, phase, mult = params["DIHE"][name]
        add("dihedrals", (i, j, k, l), 9, phase, round(_KCAL * barrier / divisor, 8), int(mult))
        pair = tuple(sorted((i, l)))
        check(i != l and pair not in pairs, "unexpected short cycle in coordination graph")
        pairs.add(pair)

    for i in donors:
        sulfur = atoms[i][4] == "SG"
        key = "S2" if sulfur else "N1"
        force, length = params["BOND"]["ZN-" + key]
        add("bonds", (i, metal), 1, length / 10, round(force * 200 * _KCAL, 8))
        bonded = sorted(graph[i])
        expected = ["CT"] if sulfur else ["CC", "CR"]
        check(sorted(atoms[j][1] for j in bonded) == expected, "donor has an extra bond or wrong atom type")
        for j in bonded:
            partner = atoms[j][1]
            angle(j, i, metal, f"{partner}-{key}-ZN")
            for k in sorted(graph[j] - {i}):
                torsion(metal, i, j, k, f"X-{partner}-{key}-X")
            for other in donors:
                if other == i:
                    continue
                name = (
                    ("S2-ZN-S2-CT" if atoms[other][4] == "SG" else "CT-S2-ZN-N1")
                    if sulfur
                    else f"S2-ZN-N1-{partner}"
                )
                torsion(other, metal, i, j, name)
    for i, j in itertools.combinations(donors, 2):
        angle(i, metal, j, "S2-ZN-N1" if j == donors[-1] else "S2-ZN-S2")
    for pair in sorted(pairs):
        add("pairs", pair, 1)
    check(
        {k: len(v) for k, v in additions.items()} == {"bonds": 4, "angles": 11, "dihedrals": 28, "pairs": 28},
        "unexpected metal term counts",
    )
    return additions


def _rewrite(protein, site, ion, charges, params):
    rows = protein.read_text().splitlines()
    atoms = {}
    by_residue = defaultdict(dict)
    graph = defaultdict(set)
    last = {}
    charge = []
    for i, section, row in records(protein):
        if section == "moleculetype":
            check(row[1] == "3", "nrexcl must be 3")
        if section == "dihedrals" and row[4] == "4":
            continue
        last[section] = i
        if section == "atoms":
            idx, res, name = int(row[0]), int(row[2]), row[4]
            check(idx == len(atoms) + 1 and len(row) == 8, "unexpected pdb2gmx atom layout")
            atoms[idx] = row
            if res not in site.cysteines and res != site.histidine:
                continue
            is_cys = res in site.cysteines
            check(row[3] in (("CYM",) if is_cys else ("HIE", "HIS")), "incorrect donor protonation")
            check(name not in by_residue[res], "ambiguous residue mapping")
            by_residue[res][name] = idx
            template = charges["CY2" if is_cys else "HE1"]
            check(name in template, "unknown terminal atom, protonation or residue variant")
            row[6] = f"{template[name]:.8f}"
            charge.append(template[name])
            if name in ("SG", "ND1"):
                check(row[1] == ("SH" if is_cys else "NB"), "unexpected donor type")
                row[1] = "PRS2" if is_cys else "PRN1"
            rows[i] = " ".join(row)
        elif section == "bonds":
            a, b = map(int, row[:2])
            graph[a].add(b)
            graph[b].add(a)

    for res, name in site.donors():
        check(
            set(by_residue[res]) == set(charges["CY2" if name == "SG" else "HE1"]),
            "incorrect donor atom inventory",
        )
    # The H5-CR-N1 angle differs from the amber99sb H5-CR-NB alias.
    # Apply the ZAFF internal angle explicitly without changing other histidines.
    ring = by_residue[site.histidine]
    angle = [str(ring[atom]) for atom in ("HE1", "CE1", "ND1")]
    matches = [
        (i, row)
        for i, section, row in records(protein)
        if section == "angles" and row[:3] in (angle, angle[::-1])
    ]
    check(len(matches) == 1 and matches[0][1][3] == "1", "unmatched histidine ring angle")
    line, row = matches[0]
    force, theta = params["ANGL"]["H5-CR-N1"]
    rows[line] = " ".join(row[:4]) + f" {theta} {2 * _KCAL * force:.8f}"

    donors = [by_residue[n][k] for n, k in site.donors()]
    metal = len(atoms) + 1
    qzn = charges["ZN2"]["ZN"]
    check(abs(math.fsum(charge + [qzn]) + 1.0) < 1e-7, "cluster must carry -1 e")
    additions = _terms(metal, donors, graph, atoms, params)
    additions["atoms"] = [f"{metal} PRZ2 {ion[2]} ZN ZN {metal} {qzn:.8f} 65.4000"]
    for section, terms in additions.items():
        check(section in last, f"missing {section} section")
        rows[last[section]] += "\n; " + MODEL + "\n" + "\n".join(terms)
    return "\n".join(rows) + "\n", donors, metal


def install(site: ZincSite, folder: Path, parameters):
    """Merge an immediately following single-ion molecule, retaining coordinate order."""
    charges, params, correction = parameters
    top = folder / "topol.top"
    text = top.read_text()
    check("amber99sb.ff/forcefield.itp" in text, "ZAFF translation requires amber99sb")
    entries = [(i, r) for i, kind, r in records(top) if kind == "molecules"]
    candidates = []
    for (_, p), (i, m) in zip(entries, entries[1:]):
        if not (p[0].startswith("Protein") and m[0].startswith("Ion") and p[1] == m[1] == "1"):
            continue
        ion_file = folder / f"topol_{m[0]}.itp"
        ions = [row for _, kind, row in records(ion_file) if kind == "atoms"]
        if len(ions) == 1 and ions[0][3:5] == ["ZN", "ZN"] and int(ions[0][2]) == site.metal:
            candidates.append((i, p[0], ion_file, ions[0]))
    check(len(candidates) == 1, "expected one adjacent protein/Zn molecule pair")
    i, name, ion_file, ion = candidates[0]
    protein = folder / f"topol_{name}.itp"
    posre = folder / f"posre_{name}.itp"
    check(posre.is_file() and f'#include "{posre.name}"' in protein.read_text(), "missing protein restraints")
    prot_text, donors, metal = _rewrite(protein, site, ion, charges, params)
    top_rows = text.splitlines()
    del top_rows[i]
    text = "\n".join(top_rows) + "\n"
    ion_include = f'#include "{ion_file.name}"'
    check(text.count(ion_include) == 1, "unknown ion include layout")
    text = text.replace(ion_include, "; structural zinc included in protein")
    text, count = re.subn(
        r'(?m)^(#include\s+"[^"]*amber99sb\.ff/forcefield\.itp".*)$', r"\1" + '\n#include "' + TYPES + '"', text
    )
    check(count == 1, "missing force field include")
    (folder / TYPES).write_text(_types(params))
    protein.write_text(prot_text)
    posre.write_text(posre.read_text().rstrip() + f"\n{metal} 1 1000 1000 1000\n")
    top.write_text(text)
    # Retain the isolated-ion ITP for provenance without staging it into FEP.
    ion_file.rename(ion_file.with_suffix(".itp.original"))
    data = {
        "model": MODEL,
        "site": site.record(),
        "parameters": PARAMETERS,
        "protein": name,
        "metal_index": metal,
        "donor_indices": donors,
        "charge_e": -1,
        "rounding_to_zinc_e": round(correction, 8),
        "protein_sha256": fingerprint(protein),
        "types_sha256": fingerprint(folder / TYPES),
    }
    (folder / RECEIPT).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
