"""Recognize and audit a single, explicitly linked structural CCCH zinc site.

The supported ZAFF 201108 centre is ZN2 (CY2 x 3, HE1 via ND1). This model
does not describe ligand exchange, disulfides or other coordination motifs.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from prism.gromacs_topology import records as records

PARAMETERS = {
    "ZAFF.prep": "eefd39e5a4db122813accf40df27669379a91f5ed89b7f35aba5528aa84225a5",
    "ZAFF.frcmod": "3492d30e3cb8bfa389fd332f595a5faa30fb1d20b1ad431e0a0c9614a67da275",
}
MODEL = "ZAFF-201108-ZN2-amber99sb-v1"
RECEIPT = "zinc_site.json"
TYPES = "zaff_atomtypes.itp"


def check(condition, message):
    if not condition:
        raise ValueError("Zinc site: " + message)


@dataclass(frozen=True)
class ZincSite:
    chain: str
    cysteines: tuple[int, ...]
    histidine: int
    metal_chain: str
    metal: int

    def donors(self):
        return [(i, "SG") for i in self.cysteines] + [(self.histidine, "ND1")]

    def record(self):
        return dict(asdict(self), cysteines=list(self.cysteines))


def _xyz(line):
    p = tuple(float(line[i : i + 8]) for i in (30, 38, 46))
    check(all(map(math.isfinite, p)), "invalid PDB coordinates")
    return p


def _geometry(centre, donors):
    """Bond lengths, six angles and tetrahedral order for four imaged donors."""
    vectors = [tuple(x - z for x, z in zip(atom, centre, strict=True)) for atom in donors]
    distances = [math.hypot(*v) for v in vectors]
    check(len(vectors) == 4 and min(distances) > 0, "missing donor or donor at metal centre")
    unit = [[x / length for x in v] for v, length in zip(vectors, distances, strict=True)]
    cosines = [
        min(1.0, max(-1.0, math.fsum(a * b for a, b in zip(v, w, strict=True))))
        for v, w in itertools.combinations(unit, 2)
    ]
    angles = [math.degrees(math.acos(x)) for x in cosines]
    order = 1.0 - 0.375 * math.fsum((x + 1.0 / 3.0) ** 2 for x in cosines)
    return distances, angles, order


def _check_position(row):
    check(not row[16:17].strip() and not row[26:27].strip(), "ambiguous zinc or donor coordinates")
    occupancy = row[54:60].strip()
    if occupancy:
        check(0 < float(occupancy) <= 1, "invalid zinc or donor occupancy")


def find_zinc_site(pdb: str) -> ZincSite | None:
    """Resolve PDB identities before cleaning discards LINK records or moves ions."""
    links = []
    atoms = []
    for line in pdb.splitlines():
        if line.startswith("LINK  ") and "ZN" in line.upper():
            ends = [
                (
                    line[i : i + 4].strip().upper(),
                    line[i + 5 : i + 8].strip().upper(),
                    line[i + 9 : i + 10],
                    line[i + 10 : i + 14],
                    line[i + 14 : i + 15].strip(),
                )
                for i in (12, 42)
            ]
            for donor, metal in (ends, ends[::-1]):
                if metal[0] == "ZN":
                    links.append((donor, metal, line))
        if line.startswith(("ATOM  ", "HETATM")):
            atoms.append(line)
    zinc = [row for row in atoms if row[12:16].strip().upper() == "ZN" and row[17:20].strip().upper() == "ZN"]
    for row in atoms:
        if row[76:78].strip().upper() == "ZN" or row[17:20].strip().upper() in {"ZN", "ZN2"}:
            check(row in zinc, "unrecognized zinc atom or residue name")
    if not links and not zinc:
        return None
    if not links:
        # A missing LINK must not turn a nearby zinc finger into free Zn(II).
        for ion in zinc:
            for line in atoms:
                name = line[12:16].strip().upper()
                if line[17:20].strip() in {"HOH", "SOL", "WAT"} or not name.startswith(("S", "N", "O")):
                    continue
                if math.dist(_xyz(ion), _xyz(line)) <= (2.8 if name.startswith("S") else 2.6):
                    raise ValueError("Zinc site: nearby donor without explicit LINK records")
        return None
    check(len(links) == 4 and len(zinc) == 1, "expected one Zn with four unambiguous LINK records")
    donors = [d for d, _, _ in links]
    metals = {m for _, m, _ in links}
    check(len(metals) == 1 and len({d[2] for d in donors}) == 1, "multiple metal sites or donor chains")
    metal = metals.pop()
    check(metal[:2] == ("ZN", "ZN") and not metal[4], "unsupported metal identity")
    for donor, _, line in links:
        check(
            not donor[4] and not line[16:17].strip() and not line[46:47].strip(), "alternate or insertion codes"
        )
        check(all(s.strip() in ("", "1555") for s in (line[59:65], line[66:72])), "symmetry mate")
    sulfurs = sorted(int(d[3]) for d in donors if d[0] == "SG" and d[1] in ("CYS", "CYM"))
    nitrogens = [int(d[3]) for d in donors if d[0] == "ND1" and d[1] in ("HIS", "HIE")]
    check(
        len(sulfurs) == 3 and len(nitrogens) == 1 and len(set(sulfurs + nitrogens)) == 4,
        "only three cysteine SG and one histidine ND1 donors are supported",
    )
    site = ZincSite(donors[0][2], tuple(sulfurs), nitrogens[0], metal[2], int(metal[3]))
    ion = zinc[0]
    check((ion[21:22], int(ion[22:26])) == (site.metal_chain, site.metal), "metal LINK mismatch")
    _check_position(ion)
    actual = {}
    seen = set()
    for row in atoms:
        atom = row[12:16].strip()
        if atom == "ZN" or not atom.startswith(("S", "N", "O")):
            continue
        match = (int(row[22:26]), atom)
        if row[21:22] == site.chain and match in site.donors():
            check(match not in seen, "duplicate donor identity")
            _check_position(row)
            seen.add(match)
        distance = math.dist(_xyz(row), _xyz(ion))
        if distance > (2.8 if atom.startswith("S") else 2.6):
            continue
        check(
            row[21:22] == site.chain and match in site.donors() and match not in actual,
            "extra, alternate or mismatched donor",
        )
        check(
            not row[16:17].strip() and not row[26:27].strip() and distance >= 1.7, "ambiguous or clashing donor"
        )
        check(
            row[17:20].strip() in (("CYS", "CYM") if atom == "SG" else ("HIS", "HIE")), "donor residue mismatch"
        )
        actual[match] = _xyz(row)
    check(set(actual) == set(site.donors()), "missing donor or inconsistent coordinates")
    _, _, order = _geometry(_xyz(ion), [actual[k] for k in site.donors()])
    check(order >= 0.7, "inconsistent tetrahedral donor geometry")
    return site


def fingerprint(path: Path) -> str:
    """Hash the chemical topology without paths, timestamps or HMR-dependent masses."""
    flat = [(section, row[:7] if section == "atoms" else row) for _, section, row in records(path)]
    return hashlib.sha256(json.dumps(flat, separators=(",", ":")).encode()).hexdigest()


def _active_includes(text):
    """Require unconditional FF and site includes in native generated topologies."""
    depth = 0
    includes = []
    for line in text.splitlines():
        row = line.partition(";")[0].strip()
        if re.match(r"#\s*if(?:n?def)?\b", row):
            depth += 1
        elif re.match(r"#\s*endif\b", row):
            depth -= 1
            check(depth >= 0, "unmatched topology conditional")
        elif m := re.fullmatch(r'#\s*include\s*["<]([^">]+)[">]', row):
            if not depth:
                includes.append(m[1])
        elif depth and re.fullmatch(r"\[\s*molecules\s*\]", row, re.I):
            raise ValueError("Zinc site: conditional molecule list")
    check(depth == 0, "unclosed topology conditional")
    return includes


def validate_zinc_model(pdb: str, folder: Path) -> dict | None:
    """Reject stale, free-ion, CYM-only and mismatched zinc models at handoff."""
    site = find_zinc_site(pdb)
    receipt = folder / RECEIPT
    if not site:
        check(not receipt.exists() and not (folder / TYPES).exists(), "unexpected model")
        return None
    check(receipt.is_file(), "missing bonded-site receipt")
    data = json.loads(receipt.read_text())
    check(
        isinstance(data, dict)
        and data.get("model") == MODEL
        and data.get("site") == site.record()
        and data.get("parameters") == PARAMETERS,
        "model does not match the receptor or parameter set",
    )
    name = data["protein"]
    check(re.fullmatch(r"Protein(?:_chain_\w+)?", name) is not None, "invalid molecule name")
    top = folder / "topol.top"
    itp = folder / f"topol_{name}.itp"
    text = top.read_text()
    includes = _active_includes(text)
    ff = [v for v in includes if v.endswith(".ff/forcefield.itp")]
    check(len(ff) == 1 and Path(ff[0]).parent.name == "amber99sb.ff", "incorrect force field")
    for include in (TYPES, itp.name):
        check(includes.count(include) == 1, f"inactive or duplicate {include}")
    check(includes.index(ff[0]) < includes.index(TYPES) < includes.index(itp.name), "wrong site include order")
    directives = [line.partition(";")[0].strip() for line in itp.read_text().splitlines()
                  if line.lstrip().startswith("#")]
    check(directives == ["#ifdef POSRES", f'#include "posre_{name}.itp"', "#endif"],
          "unexpected protein conditionals or unguarded restraints")
    check(not any(line.lstrip().startswith("#") for line in (folder / TYPES).read_text().splitlines()),
          "unexpected type definition directive")
    check(
        data.get("charge_e") == -1
        and [row[:2] for _, kind, row in records(top) if kind == "molecules" and row[0] == name]
        == [[name, "1"]],
        "incorrect force field or molecule count",
    )
    check(
        fingerprint(itp) == data["protein_sha256"] and fingerprint(folder / TYPES) == data["types_sha256"],
        "bonded site or nonbonded types changed",
    )
    atoms = {int(row[0]): row for _, section, row in records(itp) if section == "atoms"}
    metal = data["metal_index"]
    donors = data["donor_indices"]
    check(
        atoms[metal][1] == "PRZ2" and [atoms[a][1] for a in donors] == ["PRS2"] * 3 + ["PRN1"],
        "incorrect metal or donor types",
    )
    check([(int(atoms[a][2]), atoms[a][4]) for a in donors] == site.donors(), "wrong donor assignment")
    check(atoms[metal][2:5] == [str(site.metal), "ZN", "ZN"], "wrong metal identity")
    cluster = [row for row in atoms.values() if int(row[2]) in {k for k, _ in site.donors()} or row[1] == "PRZ2"]
    check(len(cluster) == 48 and abs(math.fsum(float(r[6]) for r in cluster) + 1) < 1.e-6,
          "inconsistent zinc cluster inventory or charge")
    check(len([row for row in atoms.values() if row[1] == "PRZ2"]) == 1, "duplicate structural metal")
    check(abs(float(atoms[metal][7]) - 65.4) < 1.e-4, "invalid zinc mass")
    bonds = [tuple(map(int, r[:2])) for _, s, r in records(itp) if s == "bonds" and str(metal) in r[:2]]
    check(
        len(bonds) == 4 and {v for p in bonds for v in p if v != metal} == set(donors),
        "incomplete coordination",
    )
    return {k: data[k] for k in ("model", "site", "parameters", "protein_sha256", "types_sha256")}


def coordination_intact(distances, order, extra):
    """Use identical geometric limits for sampled frames and final snapshots."""
    return bool(
        len(distances) == 4
        and all(1.90 <= d <= 2.90 for d in distances[:3])
        and 1.60 <= distances[3] <= 2.90
        and order >= 0.7
        and not extra
    )


def zinc_snapshot(snapshot: Path, model: dict) -> dict:
    """Check the four linked donor positions in one periodic GRO snapshot.

    Broad geometry limits detect broken or collapsed sites, incorrect
    protonation and extra coordination. A new model also needs trajectory
    validation against structural references. Distances are in angstroms.
    """
    from prism.physics_readout import _gro_box_angstrom, _nearest_image

    site = ZincSite(**model["site"])
    labels = site.donors()
    found = {}
    zinc = []
    others = []
    with snapshot.open() as stream:
        next(stream)
        for _ in range(int(next(stream))):
            row = next(stream)
            atom = row[10:15].strip()
            residue = row[5:10].strip()
            if atom in ("HG", "HG1", "HD1"):
                number = int(row[:5])
                if (atom == "HD1" and residue in {"HIS", "HIE", "HID", "HIP"} and number == site.histidine
                        or atom.startswith("HG") and residue in {"CYS", "CYM"} and number in site.cysteines):
                    raise ValueError("Zinc site: protonated GRO donor")
            if atom != "ZN" and not atom.startswith(("S", "N", "O")):
                continue
            key = (int(row[:5]), atom)
            xyz = tuple(10.0 * float(row[i : i + 8]) for i in (20, 28, 36))
            check(all(map(math.isfinite, xyz)), "invalid GRO position")
            if atom == "ZN" and residue == "ZN":
                check(key[0] == site.metal, "GRO zinc residue mismatch")
                zinc.append(xyz)
            elif key in labels:
                check(key not in found, "ambiguous GRO donor")
                check(
                    row[5:10].strip() in (("HIE", "HIS") if atom == "ND1" else ("CYM",)),
                    "GRO donor protonation disagrees with model",
                )
                found[key] = xyz
            else:
                others.append((xyz, residue in {"SOL", "HOH", "WAT"} and atom.startswith("O"), atom))
        dimensions = list(map(float, next(stream).split()))
        check(not stream.read().strip(), "expected one GRO frame")
    check(len(dimensions) in (3, 9) and all(map(math.isfinite, dimensions)), "invalid GRO box")
    box = _gro_box_angstrom(dimensions)
    check(box is not None and len(zinc) == 1 and len(found) == 4, "missing box, metal or donors")
    centre = zinc[0]
    distances, angles, order = _geometry(centre, [_nearest_image(found[key], centre, box) for key in labels])
    water = math.inf
    extra = 0
    for xyz, is_water, atom in others:
        # A conservative lower bound for triclinic cells in GROMACS orientation.
        dz = xyz[2] - centre[2]
        if abs(dz - round(dz / box[2]) * box[2]) > (max(water, 2.6) if is_water else 2.8):
            continue
        distance = math.dist(centre, _nearest_image(xyz, centre, box))
        if is_water:
            water = min(distance, water)
        if distance <= (2.8 if atom.startswith("S") else 2.6):
            extra += 1
    return {
        "sg_A": [round(d, 4) for d in distances[:3]],
        "nd1_A": round(distances[3], 4),
        "angles_deg": [round(angle, 3) for angle in angles],
        "tetrahedrality": round(order, 6),
        "nearest_water_oxygen_A": round(water, 4) if math.isfinite(water) else None,
        "extra_donors": extra,
        "intact": coordination_intact(distances, order, extra),
    }
