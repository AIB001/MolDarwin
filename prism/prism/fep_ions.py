"""Charge bookkeeping and explicit source-ion matching for PRISM alchemical legs."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from prism.fep_solvent import coordinates, molecule_rows
from prism.gromacs_topology import records

_TOL = 1e-3
_IONS = {1: ("NA", 11, {"NA", "NA+", "SOD"}), -1: ("CL", 17, {"CL", "CL-", "CLA"})}


def endpoint_charges(itp: Path) -> tuple[float, float, float]:
    """Reject malformed or fractionally charged endpoints before any placement."""
    charges = []
    for _, section, fields in records(itp):
        if section != "atoms":
            continue
        if len(fields) not in (8, 11) or int(fields[0]) != len(charges) + 1:
            raise ValueError(f"Invalid hybrid atom record in {itp}")
        a = float(fields[6])
        b = float(fields[9]) if len(fields) == 11 else a
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError(f"Nonfinite hybrid charge in {itp}")
        charges.append((a, b))
    if not charges:
        raise ValueError(f"No hybrid atoms in {itp}")
    a, b = (math.fsum(col) for col in zip(*charges))
    change = b - a
    if any(abs(round(q - round(q), 12)) > _TOL for q in (a, b, change)):
        raise ValueError(f"Nonintegral hybrid charge: A={a:.8g}, B={b:.8g}")
    return a, b, change


def _ion_template(top: Path, name: str, sign: int) -> dict:
    """Resolve a monatomic ion and its Lennard-Jones type in the selected ion include."""
    from prism.utils.system.topology import _find_installed_forcefield_dir

    files = re.findall(
        r'(?m)^[ \t]*#\s*include\s+["<](?:\./)?([\w.+-]+\.ff)/(ions(?:_[\w.-]+)?\.itp)[">]',
        top.read_text(),
    )
    if len(files) != 1:
        raise ValueError(f"Expected one unambiguous ion include in {top}")
    field, filename = files[0]
    fields = re.findall(
        r'(?m)^[ \t]*#\s*include\s+["<](?:\./)?([\w.+-]+\.ff)/forcefield\.itp[">]',
        top.read_text(),
    )
    if fields != [field]:
        raise ValueError("Ion include differs from the selected force field")
    directory = top.parent / field
    if not directory.is_dir():
        directory = _find_installed_forcefield_dir(field)
    if directory is None:
        raise ValueError(f"Cannot locate {field} to validate the source ion")
    ion = directory / filename
    definition = directory / "ffnonbonded.itp"
    active, rows = None, []
    for _, section, row in records(ion):
        if section == "moleculetype":
            active = row[0]
        elif active == name and section == "atoms":
            rows.append(row)
    if len(rows) != 1 or len(rows[0]) not in (7, 8) or rows[0][0] != "1":
        raise ValueError(f"Missing or ambiguous monatomic ion {name} in {ion}")
    atom = rows[0]
    if float(atom[6]) != sign:
        raise ValueError(f"Incompatible charge on {name}")
    types = [r for _, s, r in records(definition) if s == "atomtypes" and r[0] == atom[1]]
    if len(types) != 1 or len(types[0]) not in (6, 7, 8) or types[0][-3] != "A":
        raise ValueError(f"Missing or ambiguous ion type {atom[1]} in {definition}")
    fields = types[0]
    number = _IONS[sign][1]
    if len(fields) >= 7 and fields[-6].isdigit() and int(fields[-6]) != number:
        raise ValueError(f"Wrong element for ion type {atom[1]}")
    mass = float(atom[7] if len(atom) == 8 else fields[-5])
    lj = list(map(float, fields[-2:]))
    if any(not math.isfinite(v) or v <= 0 for v in (mass, *lj)):
        raise ValueError(f"Invalid ion parameters for {name}")
    return {
        "molecule": name, "type": atom[1], "residue": atom[3], "atom": atom[4],
        "atomic_number": number, "mass": mass, "charge": sign, "nonbonded": lj,
        "source": f"{field}/{filename}",
    }


def _positions(atoms, box_line, ligand, template, count, min_distance_nm):
    """Rank bulk ions by periodic distance from the nearest solute heavy atom."""
    from prism.physics_readout import _gro_box_angstrom, _pbc_dist_sq

    cell = [float(v) for v in box_line.split()]
    if len(cell) not in (3, 9) or not all(map(math.isfinite, cell)):
        raise ValueError("Invalid ion placement box")
    box = _gro_box_angstrom(cell)
    if not box or not math.isfinite(min_distance_nm) or min_distance_nm <= 0:
        raise ValueError("Invalid ion placement box or distance")
    xyz = [tuple(10.0 * a[k] for k in "xyz") for a in atoms]
    bulk_names = {"SOL", "HOH", "WAT", "ACNA", "ACCL", *_IONS[1][2], *_IONS[-1][2]}
    solute = [i for i, a in enumerate(atoms) if a["resname"] not in bulk_names
              and not a["atomname"].lstrip("0123456789").startswith("H")]
    lig = [i for i in solute if atoms[i]["resname"] == ligand]
    if not lig:
        raise ValueError("Missing hybrid ligand for periodic ion placement")

    def distance(i, sites):
        return math.sqrt(min(_pbc_dist_sq(xyz[i], xyz[j], box) for j in sites)) / 10.0

    candidates = [i for i, a in enumerate(atoms)
                  if (a["resname"], a["atomname"]) == (template["residue"], template["atom"])]
    if not candidates or len(candidates) != count or candidates[-1] - candidates[0] != count - 1:
        raise ValueError("Source ion count or order differs from topology")
    return (sorted([(distance(i, solute), distance(i, lig), i) for i in candidates], reverse=True), distance)


def _has_coion(leg: Path) -> bool:
    top = leg / "topol.top"
    return (
        (leg / "coion_metadata.json").exists()
        or any(leg.glob("alchemical_coion*.itp"))
        or (top.is_file() and any("alchemical_coion" in line or "ALCH_" in line
                                  for line in (v.partition(";")[0] for v in top.read_text().splitlines())))
    )


def _check_ion_order(top, atoms, index, template, count):
    """Expect the simple salt tail written by genion, including its declared order."""
    trailing = 0
    for i, section, fields in records(top):
        if i <= index:
            continue
        if section != "molecules" or len(fields) != 2 or fields[0] not in (_IONS[1][2] | _IONS[-1][2]):
            raise ValueError("Unverified molecule after the source ion block")
        trailing += int(fields[1])
    start = len(atoms) - trailing - count
    if start < 0 or trailing < 0 or any(a["resname"] != template["residue"] or a["atomname"] != template["atom"]
                                       for a in atoms[start:start + count]):
        raise ValueError("Source ion count or order differs from topology")


def _definitions(template):
    sign = template["charge"]
    species, number, _ = _IONS[sign]
    molecule, residue = "ALCH_" + species, "AC" + species
    mass, atomtype, dummy = template["mass"], template["type"], molecule + "_DUM"
    types = f"[ atomtypes ]\n{dummy} {number} {mass:.10g} 0 A 0 0\n"
    body = (
        f"[ moleculetype ]\n{molecule} 1\n\n[ atoms ]\n"
        f"1 {atomtype} 1 {residue} {species} 1 {sign} {mass:.10g} {dummy} 0 {mass:.10g}\n"
    )
    return types, body


def apply(leg: Path, name: str, ligand: str, hybrid: Path, min_distance_nm: float):
    """Discharge an existing bulk ion and decouple its LJ term with the ligand.

    Exchanging neutral water for an already charged A-state ion would change
    the starting charge. Require the matching salt instead. An invariant net
    charge alone cannot establish convergence or finite-size independence.
    """
    qa, qb, delta = endpoint_charges(hybrid)
    n = abs(round(delta))
    if not n:
        return None
    sign = 1 if delta > 0 else -1
    species, _, aliases = _IONS[sign]
    molecule, residue = "ALCH_" + species, "AC" + species
    top, gro = leg / "topol.top", leg / "input/conf.gro"
    if _has_coion(leg):
        raise ValueError("Co-ion already applied. Rebuild from the unmodified ionized leg.")
    sources = [(k, i, size) for k in aliases for i, size in molecule_rows(top, k) if size > 0]
    if len(sources) != 1 or sources[0][2] < n:
        raise ValueError(f"Need {n} existing bulk {species} ions in one block. Rebuild with compatible salt.")
    origin, index, available = sources[0]
    template = _ion_template(top, origin, sign)
    title, atoms, box = coordinates(gro)
    _check_ion_order(top, atoms, index, template, available)
    ranked, distance = _positions(atoms, box, ligand, template, available, min_distance_nm)
    selected, separations = [], []
    for solute_nm, ligand_nm, i in ranked:
        if solute_nm < 0.6 or ligand_nm < min_distance_nm or (selected and distance(i, selected) < 0.6):
            continue
        selected.append(i)
        separations.append((solute_nm, ligand_nm))
        if len(selected) == n:
            break
    if len(selected) != n:
        raise ValueError(f"Insufficient bulk {species} ions at the requested periodic separation")

    new = [a["line"] for i, a in enumerate(atoms) if i not in selected]
    for j, i in enumerate(selected, 1):
        old = atoms[i]["line"]
        new.append(f"{(len(atoms) + j) % 100000:5d}{residue:<5}{species:>5}{(len(new) + 1) % 100000:5d}" + old[20:])
    conf = "\n".join([title, str(len(new)), *new, box]) + "\n"
    types, body = _definitions(template)
    lines = top.read_text().splitlines()
    force = [i for i, s in enumerate(lines) if re.match(
        r'^\s*#\s*include\s+["<][^">]*\.ff/forcefield\.itp[">]', s
    )]
    system = [i for i, s in enumerate(lines) if re.match(r"^\s*\[\s*system\s*\]", s, re.I)]
    if len(force) != 1 or len(system) != 1 or not force[0] < system[0] < index:
        raise ValueError("Unresolved GROMACS include order in co-ion leg")
    lines[index] = f"{origin} {available - n}" if available > n else ""
    lines.insert(system[0], '#include "alchemical_coion.itp"')
    lines.insert(force[0] + 1, '#include "alchemical_coion_atomtypes.itp"')
    lines.append(f"{molecule} {n}")
    topology = "\n".join(lines) + "\n"
    meta = dict(
        schema="prism-coion/2", leg=name, q_state_a=qa, q_state_b=qb, ligand_delta_q=delta,
        coion_name=molecule, coion_resname=residue, count=n, source_ion=template,
        state_a_charge_per_ion=sign, state_b_charge_per_ion=0, net_system_delta_q=delta - n * sign,
        min_distance_to_ligand_nm=min(s[1] for s in separations), min_distance_to_solute_nm=min(s[0] for s in separations),
        required_separation_nm=min_distance_nm, ligand=ligand,
        distance_warning=False, sources=[f"existing_{origin}"] * n, source_indices=[i + 1 for i in selected],
        itp_sha256=hashlib.sha256(body.encode()).hexdigest(), types_sha256=hashlib.sha256(types.encode()).hexdigest(),
    )
    (leg / "alchemical_coion_atomtypes.itp").write_text(types)
    (leg / "alchemical_coion.itp").write_text(body)
    gro.write_text(conf)
    top.write_text(topology)
    (leg / "coion_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def _read_leg(leg: Path, name: str, qa: float, qb: float, delta: float) -> dict:
    meta = json.loads((leg / "coion_metadata.json").read_text())
    if not isinstance(meta, dict) or meta.get("schema") != "prism-coion/2" or meta.get("leg") != name:
        raise ValueError(f"Invalid co-ion metadata for {name}")
    n, sign = abs(round(delta)), 1 if delta > 0 else -1
    species, _, aliases = _IONS[sign]
    molecule, residue = "ALCH_" + species, "AC" + species
    top = leg / "topol.top"
    source = meta["source_ion"]["molecule"]
    if source not in aliases:
        raise ValueError("Wrong source ion species")
    template = _ion_template(top, source, sign)
    types, body = _definitions(template)
    for filename, expected, key in (
        ("alchemical_coion_atomtypes.itp", types, "types_sha256"),
        ("alchemical_coion.itp", body, "itp_sha256"),
    ):
        actual = (leg / filename).read_bytes()
        if actual != expected.encode() or meta[key] != hashlib.sha256(actual).hexdigest():
            raise ValueError(f"Changed co-ion definition in {filename}")
    includes = [
        line.partition(";")[0].strip() for line in top.read_text().splitlines()
        if "alchemical_coion" in line.partition(";")[0]
    ]
    if includes != ['#include "alchemical_coion_atomtypes.itp"', '#include "alchemical_coion.itp"']:
        raise ValueError("Wrong co-ion include order or count")
    molecules = [r for _, section, r in records(top) if section == "molecules"]
    if not molecules or molecules[-1] != [molecule, str(n)] or any(r[0].startswith("ALCH_") for r in molecules[:-1]):
        raise ValueError("Wrong co-ion molecule order or count")

    _, atoms, box = coordinates(leg / "input/conf.gro")
    cutoff = meta["required_separation_nm"]
    probe = dict(template, residue=residue, atom=species)
    ranked, distance = _positions(atoms, box, meta["ligand"], probe, n, cutoff)
    selected = [i for _, _, i in ranked]
    solute_min = min(a for a, _, _ in ranked)
    ligand_min = min(a for _, a, _ in ranked)
    if (set(selected) != set(range(len(atoms) - n, len(atoms))) or solute_min < 0.6 or ligand_min < cutoff
            or any(distance(i, selected[:j]) < 0.6 for j, i in enumerate(selected) if j)):
        raise ValueError("Co-ion placement differs from protocol")
    expected = dict(
        coion_name=molecule, coion_resname=residue, count=n, source_ion=template, sources=[f"existing_{source}"] * n,
        state_a_charge_per_ion=sign, state_b_charge_per_ion=0, distance_warning=False,
    )
    if any(meta[key] != value for key, value in expected.items()):
        raise ValueError("Inconsistent co-ion provenance")
    values = dict(
        q_state_a=qa, q_state_b=qb, ligand_delta_q=delta, net_system_delta_q=delta - n * sign,
        min_distance_to_ligand_nm=ligand_min, min_distance_to_solute_nm=solute_min,
    )
    if any(not math.isclose(meta[key], value, rel_tol=0, abs_tol=1e-9) for key, value in values.items()):
        raise ValueError("Co-ion charge or separation mismatch")
    return meta


def validate_coions(root: Path, repeat: int = 1) -> dict:
    """Verify both leg inputs. Compensation alone never certifies a charged transformation."""
    legs = {}
    for name in ("bound", "unbound"):
        folder = root / name
        leg = folder / f"repeat{repeat}"
        if repeat == 1 and not leg.is_dir() and any(folder.glob("window_*")):
            leg = folder
        if leg != folder and _has_coion(folder):
            raise ValueError("Ambiguous co-ion metadata outside repeat directory")
        legs[name] = leg
    charges = endpoint_charges(root / "common/hybrid/hybrid.itp")
    if not round(charges[-1]):
        if any(_has_coion(leg) for leg in legs.values()):
            raise ValueError("Co-ion supplied for a charge-preserving transformation")
        return {}
    result = {name: _read_leg(leg, name, *charges) for name, leg in legs.items()}
    for key in ("source_ion", "required_separation_nm", "ligand"):
        if result["bound"][key] != result["unbound"][key]:
            raise ValueError(f"Inconsistent co-ion {key} across legs")
    return result

