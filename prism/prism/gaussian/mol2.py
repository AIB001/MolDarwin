"""Shared MOL2 identities for Gaussian coordinates, electron counts and RESP charges."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .utils import SYMBOL_TO_NUMBER


# Lower-case GAFF atom types are case sensitive. In particular ca, na, os and
# ho denote carbon, nitrogen, oxygen and hydrogen in an AmberTools MOL2.
_GAFF = {
    symbol: symbol[0].upper()
    for symbol in (
        "c cs c1 c2 c3 ca cp cq cc cd ce cf cg ch cx cy c5 c6 cu cv cz "
        "h1 h2 h3 h4 h5 ha hb hc hn ho hp hs hw hx f i "
        "n n1 n2 n3 n4 na nb nc nd ne nf nh no ns nt nx ny nz n+ nu nv n7 n8 n9 ni nj nk nl nm nn np nq n5 n6 "
        "o oh op oq os ow p2 p3 p4 p5 pb pc pd pe pf px py s s2 s4 s6 sh ss sx sy sp sq"
    ).split()
}
_GAFF.update({"cl": "Cl", "br": "Br"})


def element(atom_type):
    token = atom_type.strip()
    if token in _GAFF:
        return _GAFF[token]
    symbol = token.partition(".")[0].capitalize()
    if symbol not in SYMBOL_TO_NUMBER:
        raise ValueError(f"Unrecognized MOL2 element or atom type {atom_type!r}")
    return symbol


@dataclass(frozen=True)
class Atom:
    number: int
    name: str
    element: str
    xyz: tuple[float, float, float]
    charge: float | None


def integral_charge(charges, tolerance=0.001):
    total = math.fsum(charges)
    if not math.isfinite(total) or abs(total - round(total)) > tolerance + 1.e-10:
        raise ValueError(f"Nonintegral or invalid molecular charge {total} e")
    return round(total)


def read_mol2(path, *, require_charges=True):
    sections = {}
    active = None
    for line in Path(path).read_text().splitlines():
        row = line.strip()
        if row.upper().startswith("@<TRIPOS>"):
            active = row[9:].upper()
            if active in {"MOLECULE", "ATOM", "BOND"} and active in sections:
                raise ValueError(f"Repeated {active} section, expected a single MOL2 molecule")
            sections[active] = []
        elif active and row and not row.startswith("#"):
            sections[active].append(row)
    header = sections.get("MOLECULE", [])
    if len(header) < 2:
        raise ValueError("Missing MOL2 molecule name or atom counts")
    count, bond_count = map(int, header[1].split()[:2])
    if require_charges and any(s.upper() == "NO_CHARGES" for s in header[2:]):
        raise ValueError("Explicit MOL2 charges are required for electronic structure calculations")
    atoms = []
    used = set()
    for line in sections.get("ATOM", []):
        fields = line.split()
        if len(fields) < (9 if require_charges else 6):
            raise ValueError(f"Incomplete MOL2 atom or charge record {line}")
        number = int(fields[0])
        xyz = tuple(map(float, fields[2:5]))
        value = float(fields[8]) if len(fields) >= 9 else None
        if number <= 0 or number in used or not all(map(math.isfinite, xyz)):
            raise ValueError(f"Invalid MOL2 atom identity or position {number}")
        if value is not None and not math.isfinite(value):
            raise ValueError(f"Nonfinite MOL2 charge on atom {number}")
        used.add(number)
        atoms.append(Atom(number, fields[1], element(fields[5]), xyz, value))
    if not atoms or len(atoms) != count:
        raise ValueError("Inconsistent MOL2 atom count")
    bonds = set()
    for line in sections.get("BOND", []):
        fields = line.split()
        if len(fields) < 4:
            raise ValueError(f"Incomplete MOL2 bond {line}")
        pair = tuple(sorted(map(int, fields[1:3])))
        if pair[0] == pair[1] or not set(pair) <= used or pair in bonds:
            raise ValueError(f"Invalid or duplicated MOL2 bond {pair}")
        bonds.add(pair)
    if len(bonds) != bond_count:
        raise ValueError("Inconsistent MOL2 bond count")
    if require_charges:
        integral_charge(a.charge for a in atoms)
    return header[0], atoms, bonds

