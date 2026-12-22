"""Synthetic checks for within-ligand permutations and between-ligand pairing."""

from itertools import permutations

import numpy as np
import pytest

from prism.fep.common.io import _map_generic_itp_atoms_to_mol2, read_ligand_from_prism
from prism.fep.core.mapping import Atom, DistanceAtomMapper


ITP = """[ atoms ]
1 opls_800 1 LIG C01 1  0.3 12.011
2 opls_801 1 LIG F02 2 -0.1 18.998
3 opls_802 1 LIG CL03 3 -0.2 35.453
[ bonds ]
1 2 1
3 1 1
"""


def _mol2(order=("Cl", "C", "F")):
    rows = {"C": "C9 0 0 0 C.3", "F": "F7 1.3 0 0 F", "Cl": "CL4 -1.8 0 0 Cl"}
    ids = {symbol: i for i, symbol in enumerate(order, 1)}
    atoms = "".join(f"{i} {rows[symbol]}\n" for symbol, i in ids.items())
    return (
        "@<TRIPOS>MOLECULE\ntest\n3 2 0 0 0\nSMALL\nNO_CHARGES\n@<TRIPOS>ATOM\n"
        f"{atoms}@<TRIPOS>BOND\n1 {ids['F']} {ids['C']} 1\n2 {ids['C']} {ids['Cl']} 1\n"
    )


def _gro(rows):
    return f"test\n{len(rows)}\n" + "".join(
        f"{1:5d}{'LIG':<5}{name:>5}{i:5d}{x:8.3f}{0:8.3f}{0:8.3f}\n" for i, name, x in rows
    ) + "1 1 1\n"


GRO_ROWS = [(1, "C01", 0.0), (2, "F02", 0.13), (3, "CL03", -0.18)]


@pytest.mark.parametrize("order", list(permutations(("C", "F", "Cl"))))
def test_generic_mol2_permutation_matches_prepared_gro(tmp_path, order):
    itp, mol2, gro = tmp_path / "source.itp", tmp_path / "source.mol2", tmp_path / "prepared.gro"
    itp.write_text(ITP)
    mol2.write_text(_mol2(order))
    gro.write_text(_gro(GRO_ROWS))

    assert _map_generic_itp_atoms_to_mol2(itp, mol2) == {1: order.index("C") + 1, 2: order.index("F") + 1,
                                                        3: order.index("Cl") + 1}
    atoms = read_ligand_from_prism(itp, mol2, state="b")
    prepared = read_ligand_from_prism(itp, gro, state="a")
    assert [(a.index, a.element, a.name, a.atom_type, a.charge) for a in atoms] == [
        (1, "C", "C9", "opls_800", 0.3), (2, "F", "F7", "opls_801", -0.1), (3, "Cl", "CL4", "opls_802", -0.2)
    ]
    assert [a.element for a in prepared] == ["C", "F", "Cl"]
    np.testing.assert_allclose([a.coord for a in atoms], [a.coord for a in prepared])


@pytest.mark.parametrize("mass", ["35.453", "nan", "inf", "0", "-18.998", "", "bad"])
def test_reject_invalid_or_inconsistent_mass(tmp_path, mass):
    itp, mol2 = tmp_path / "source.itp", tmp_path / "source.mol2"
    itp.write_text(ITP.replace("18.998", mass))
    mol2.write_text(_mol2())
    with pytest.raises(ValueError, match="mass"):
        read_ligand_from_prism(itp, mol2)


@pytest.mark.parametrize(("old", "new"), [
    ("0 0 F", "0 0 O"), ("1 3 2 1", "1 3 1 1"), ("1 3 2 1", ""), ("1 3 2 1", "1 3 8 1"),
    ("3 F7", "2 F7"), ("3 F7 1.3 0 0 F", ""), ("1.3", "nan"),
])
def test_bad_mol2_cannot_fall_back_to_positional_lookup(tmp_path, old, new):
    itp, mol2 = tmp_path / "source.itp", tmp_path / "source.mol2"
    itp.write_text(ITP.replace("opls_", "output_"))
    mol2.write_text(_mol2().replace(old, new))
    with pytest.raises(ValueError):
        read_ligand_from_prism(itp, mol2)


def test_identical_names_do_not_bypass_bond_check(tmp_path):
    itp, mol2 = tmp_path / "source.itp", tmp_path / "source.mol2"
    itp.write_text(ITP.replace("C01", "C9").replace("F02", "F7").replace("CL03", "CL4"))
    mol2.write_text(_mol2().replace("1 3 2 1", "1 3 1 1"))
    with pytest.raises(ValueError, match="bond"):
        read_ligand_from_prism(itp, mol2)


@pytest.mark.parametrize("rows", [
    GRO_ROWS[:2], GRO_ROWS[::-1], GRO_ROWS[:2] + [(2, "CL03", -0.18)],
    GRO_ROWS[:1] + [(2, "CL03", -0.18), (3, "F02", 0.13)],
])
def test_gro_requires_complete_ordered_identity(tmp_path, rows):
    itp, gro = tmp_path / "source.itp", tmp_path / "source.gro"
    itp.write_text(ITP)
    gro.write_text(_gro(rows))
    with pytest.raises(ValueError, match="GRO|duplicate"):
        read_ligand_from_prism(itp, gro)


def test_selected_state_mass_and_original_gro_slots(tmp_path):
    itp, gro = tmp_path / "source.itp", tmp_path / "source.gro"
    itp.write_text(ITP.replace("18.998", "18.998 DUM_F 0 18.998").replace("35.453", "35.453 CL -0.2 35.453"))
    gro.write_text(_gro(GRO_ROWS))
    assert [a.index for a in read_ligand_from_prism(itp, gro, "b")] == [1, 3]
    itp.write_text(itp.read_text().replace("CL -0.2 35.453", "CL -0.2 18.998"))
    with pytest.raises(ValueError, match="mass"):
        read_ligand_from_prism(itp, gro, "b")


def _atom(i, element, x, charge=0.0):
    return Atom(f"{element}{i}", element, np.array([x, 0, 0]), charge, f"output_{i}", i)


def _shared(mapping):
    pairs = mapping.common + list(zip(mapping.surrounding_a, mapping.surrounding_b, strict=True))
    return {(a.index, b.index) for a, b in pairs}


@pytest.mark.parametrize("offset", [0.0, 1.0])
@pytest.mark.parametrize("bonds", [None, [], [(1, 2)]])
def test_no_shared_heavy_pair_rejected_even_when_hydrogens_coincide(offset, bonds):
    a = [_atom(1, "C", 0), _atom(2, "H", 0.1, 0.01)]
    b = [_atom(1, "N", offset), _atom(2, "H", offset + 0.1)]
    with pytest.raises(ValueError, match="shared heavy"):
        DistanceAtomMapper().map(a, b, bonds, bonds)
    assert a[1].charge == 0.01 and b[1].charge == 0


def test_surrounding_only_core_and_parent_consistent_hydrogens():
    a = [_atom(1, "C", 0), _atom(2, "N", 0.15), _atom(3, "H", 0.07), _atom(4, "H", 0.09)]
    b = [_atom(5, "C", 0, 0.1), _atom(6, "N", 0.15, -0.1), _atom(7, "H", 0.09), _atom(8, "H", 0.07)]
    mapping = DistanceAtomMapper().map(a, b, [(1, 2), (1, 3), (2, 4)], [(5, 6), (5, 7), (6, 8)])
    assert not mapping.common
    assert _shared(mapping) == {(1, 5), (2, 6), (3, 7), (4, 8)}


@pytest.mark.parametrize("parents_a,parents_b", [([], []), ([1], []), ([1], [2]), ([1, 2], [1]), ([1], [1, 2])])
def test_no_shared_hydrogen_without_exactly_one_mapped_parent(parents_a, parents_b):
    a = [_atom(1, "C", 0), _atom(2, "O", 0.15), _atom(3, "H", 0.1)]
    b = [_atom(1, "C", 0, 0.2), _atom(2, "N", 0.15), _atom(3, "H", 0.1)]
    bonds_a = [(1, 2)] + [(i, 3) for i in parents_a]
    bonds_b = [(1, 2)] + [(i, 3) for i in parents_b]
    mapping = DistanceAtomMapper().map(a, b, bonds_a, bonds_b)
    assert _shared(mapping) == {(1, 1)}
    assert [x.index for x in mapping.transformed_a] == [2, 3]
    assert [x.index for x in mapping.transformed_b] == [2, 3]


def test_disconnected_heavy_island_and_its_hydrogen_are_not_shared():
    a = [_atom(i, symbol, i * 0.15) for i, symbol in enumerate("CCOCH", 1)]
    b = [_atom(i, symbol, i * 0.15, 0.2) for i, symbol in enumerate("CCNCH", 1)]
    bonds = [(1, 2), (2, 3), (3, 4), (4, 5)]
    mapping = DistanceAtomMapper().map(a, b, bonds, bonds)
    assert _shared(mapping) == {(1, 1), (2, 2)}
    assert not mapping.common


@pytest.mark.parametrize("bonds_b", [None, [], [(1, 3)], [(1, 1)]])
def test_cannot_assume_connected_multi_atom_core(bonds_b):
    a = [_atom(1, "C", 0), _atom(2, "N", 0.15)]
    b = [_atom(1, "C", 0), _atom(2, "N", 0.15)]
    with pytest.raises(ValueError, match="bond"):
        DistanceAtomMapper().map(a, b, [(1, 2)], bonds_b)
