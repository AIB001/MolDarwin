"""Synthetic endpoint and mapping checks for the PRISM hybrid ITP writer."""

import os
import shutil
import subprocess

import pytest

from prism.fep.core.hybrid_topology import HybridAtom, HybridTopologyBuilder
from prism.fep.core.mapping import Atom, AtomMapping
from prism.fep.gromacs.itp_builder import ITPBuilder
from prism.fep.modeling.hybrid_package import HybridPackageBuilder


def _atoms(types):
    return "[ atoms ]\n" + "".join(f"{i} {t} 1 LIG C{i} 1 0 12\n" for i, t in enumerate(types, 1))


def _build(tmp_path, hybrid, a, b):
    paths = [tmp_path / f"{name}.itp" for name in ("atoms", "a", "b")]
    for file, text in zip(paths, (hybrid, a, b)):
        file.write_text(text)
    return ITPBuilder.write_complete_hybrid_itp(tmp_path / "hybrid.itp", *paths)


CORE = _atoms("CCCC").replace("1 C 1 LIG C1 1 0 12", "1 C 1 LIG C1 1 0 12 X 0 12")


@pytest.mark.parametrize("hydrogen", [False, True])
def test_writer_requires_real_heavy_pair_before_opening_file(tmp_path, hydrogen):
    atoms = [
        HybridAtom("C1A", 1, "C", 0, "DUM_C", 0, mass=12, source_a_index=1),
        HybridAtom("N1B", 2, "DUM_N", 0, "N", 0, mass=14, source_b_index=1),
    ]
    if hydrogen:
        atoms.append(HybridAtom("H", 3, "HA", 0, "HB", 0, mass=1.008, source_a_index=2, source_b_index=2))
    output = tmp_path / "hybrid.itp"
    with pytest.raises(ValueError, match="heavy atom pair"):
        ITPBuilder(atoms, {}).write_itp(output)
    assert not output.exists()


def test_reconstruction_rejects_hydrogen_only_core_without_mapper(tmp_path):
    hydrogen = "[ atoms ]\n1 H 1 LIG H1 1 0 1.008\n"
    with pytest.raises(ValueError, match="heavy atom pair"):
        ITPBuilder.validate_hybrid_itp(hydrogen + "2 C 1 LIG C1 1 0 12 DUM_C 0 12\n")
    with pytest.raises(ValueError, match="heavy atom pair"):
        _build(tmp_path, hydrogen, hydrogen, hydrogen)


def test_surrounding_pair_counts_without_common_atoms(tmp_path):
    a = Atom("C1", "C", (0, 0, 0), 0, "CA", 1)
    b = Atom("C2", "C", (0, 0, 0), 0, "CB", 1)
    mapping = AtomMapping([], [], [], [a], [b])
    hybrid = HybridTopologyBuilder().build(mapping, {}, {}, [a], [b])
    output = tmp_path / "atoms.itp"
    ITPBuilder(hybrid, {}).write_itp(output)
    assert "CB" in output.read_text()


@pytest.mark.parametrize(
    "section, term, explicit",
    [
        ("bonds", "1 2 1", ".15 5000"),
        ("angles", "1 2 3 5", "105 280 .24 300"),
        ("dihedrals", "1 2 3 4 9", "180 4.2 2"),
        ("impropers", "1 2 3 4 2", "0 50"),
    ],
)
@pytest.mark.parametrize("other", ["implicit", "explicit", "absent"])
def test_unresolved_bonded_term_never_becomes_zero(tmp_path, section, term, explicit, other):
    block = f"[ {section} ]\n{term}"
    b = {"implicit": block, "explicit": f"{block} {explicit}", "absent": ""}[other]
    with pytest.raises(ValueError, match="Unresolved implicit parameters"):
        _build(tmp_path, CORE, _atoms("CCCC") + block, _atoms("XCCC") + b)
    assert not (tmp_path / "hybrid.itp").exists()


@pytest.mark.parametrize("params", ["120", "120 NaN", "120 ANGLE_K", "120 100 130 200"])
def test_incomplete_or_unresolved_explicit_parameters_are_not_merged(tmp_path, params):
    angle = f"[angles]\n2 3 4 1 {params}\n"
    with pytest.raises(ValueError, match="parameters"):
        _build(tmp_path, CORE, _atoms("CCCC") + angle, _atoms("XCCC") + angle)


@pytest.fixture
def endpoints(tmp_path):
    a = (
        _atoms("CCCCC")
        + """[ bonds ]
1 2 1 .14 5000
2 3 1 .15 5000
3 4 1 .15 5000
4 5 1 .15 1200
[ pairs ]
1 4 1 .33 .20
2 5 1
[ angles ]
1 2 3 5 110 240 .23 350
[ dihedrals ]
1 2 3 4 9 0 2.1 1
1 2 3 4 9 180 1.2 1
1 2 3 4 9 180 3.1 2
"""
    )
    b = (
        _atoms("XCCC")
        + """[ bonds ]
2 1 1 .15 6000
2 3 1 .15 5000
3 4 1 .15 5000
[ pairs ]
4 1 1 .31 .50
[ dihedrals ]
4 3 2 1 9 180 3.3 2
4 3 2 1 9 90 4.2 1
"""
    )
    hybrid = CORE + "5 C 1 LIG C5 1 0 12 DUM_C 0 12\n"
    return _build(tmp_path, hybrid, a, b)


def test_preserve_type_changes_repeated_torsions_and_missing_counterparts(tmp_path, endpoints):
    params = endpoints
    assert params["bonds"][0]["params_a"] == [".14", "5000"]
    assert params["bonds"][0]["params_b"] == [".15", "6000"]
    assert params["pairs"][0]["params_b"] == [".31", ".50"]
    assert params["pairs"][1] == {"atoms": (2, 5), "funct": 1}
    assert list(map(float, params["angles"][0]["params_b"])) == [110, 0, 0.23, 0]
    torsions = params["dihedrals"]
    assert [r["params_a"][1] for r in torsions] == ["2.1", "1.2", "3.1"]
    assert [list(map(float, r["params_b"])) for r in torsions] == [[90, 4.2, 1], [180, 0, 1], [180, 3.3, 2]]
    ITPBuilder.validate_hybrid_itp((tmp_path / "hybrid.itp").read_text())


@pytest.mark.skipif(not shutil.which("gmx"), reason="Optional CPU-only GROMACS single-point check")
def test_endpoint_potentials_and_forces(tmp_path, endpoints):
    """Compare the written ITP to each independent physical input at the same coordinates."""
    from MDAnalysis.coordinates.TRR import TRRReader

    xyz = [(1, 1, 1), (1.146, 1, 1), (1.21, 1.133, 1), (1.291, 1.165, 1.119), (1.456, 1.165, 1.119)]

    def evaluate(state, hybrid):
        folder = tmp_path / f"{state}_{hybrid}"
        folder.mkdir()
        types = {"C": "C 6 12 0 A .34 .40", "X": "X 6 12 0 A .30 .80"}
        topology = "[ defaults ]\n1 2 yes 0.5 0.833333\n"
        if hybrid:
            itp = (tmp_path / "hybrid.itp").read_text()
            topology += HybridPackageBuilder()._build_hybrid_atomtypes_itp(itp, types) + itp
        else:
            topology += "[ atomtypes ]\n" + "\n".join(types.values()) + "\n"
            topology += "[ moleculetype ]\nHYB 3\n" + (tmp_path / f"{state}.itp").read_text()
        (folder / "topol.top").write_text(topology + "\n[ system ]\nTest\n[ molecules ]\nHYB 1\n")
        coords = xyz if hybrid or state == "a" else xyz[:4]
        gro = f"Test\n{len(coords)}\n" + "".join(
            f"    1LIG  {f'C{i}':>5}{i:5d}{x:8.3f}{y:8.3f}{z:8.3f}\n" for i, (x, y, z) in enumerate(coords, 1)
        )
        (folder / "conf.gro").write_text(gro + "4 4 4\n")
        mdp = "integrator = md\nnsteps = 0\ncontinuation = yes\nnstfout = 1\nnstenergy = 1\n"
        if hybrid:
            mdp += f"free-energy = yes\nfep-lambdas = 0 1\ninit-lambda-state = {int(state == 'b')}\n"
        (folder / "test.mdp").write_text(mdp)

        def gmx(*args, stdin=""):
            result = subprocess.run(
                ["gmx", *args],
                cwd=folder,
                capture_output=True,
                text=True,
                input=stdin,
                timeout=30,
                env={**os.environ, "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""},
            )
            assert result.returncode == 0, result.stderr

        gmx("grompp", "-f", "test.mdp")
        gmx("mdrun", "-ntomp", "1", "-ntmpi", "1", "-nb", "cpu", "-pin", "off")
        gmx("energy", "-o", "potential.xvg", "-xvg", "none", stdin="Potential\n0\n")
        energy = float((folder / "potential.xvg").read_text().split()[1])
        with TRRReader(str(folder / "traj.trr"), convert_units=False) as trr:
            return energy, trr[0].forces.copy()

    for state in ("a", "b"):
        energy, forces = evaluate(state, False)
        hybrid_energy, hybrid_forces = evaluate(state, True)
        if state == "b":
            # Only the retained 4-5 tether remains: k=1200, extension +0.015 nm along x.
            energy += 0.5 * 1200 * 0.015**2
            forces[3, 0] += 1200 * 0.015
            assert hybrid_forces[4] == pytest.approx([-18, 0, 0], abs=0.001)
        assert hybrid_energy == pytest.approx(energy, abs=0.0001)
        assert hybrid_forces[: len(forces)] == pytest.approx(forces, abs=0.001)


@pytest.mark.parametrize("appearing", [True, False])
@pytest.mark.parametrize("branch", ["[ angles ]\n3 1 4 1 115 100", "[ bonds ]\n3 4 1 .14 900"])
def test_reject_branched_dummy_but_allow_single_frame(tmp_path, appearing, branch):
    core = _atoms("CCC") + "[ bonds ]\n1 2 1 .15 1000\n1 3 1 .15 1000\n"
    full = core.replace("[ bonds ]", "4 C 1 LIG C4 1 0 12\n[ bonds ]")
    full += "4 1 1 .14 900\n[ angles ]\n4 1 2 1 110 120\n"
    types = "DUM_C 1 LIG C4B 1 0 12 C" if appearing else "C 1 LIG C4A 1 0 12 DUM_C"
    hybrid = _atoms("CCC") + f"4 {types} 0 12\n"

    def build(extended):
        return _build(tmp_path, hybrid, core, extended) if appearing else _build(tmp_path, hybrid, extended, core)

    (angle,) = build(full)["angles"]
    assert angle["params_a"] == angle["params_b"] == ["110", "120"]
    with pytest.raises(ValueError, match="dummy"):
        build(full + branch)


def test_complete_package_cannot_bypass_bonded_checks(tmp_path):
    hybrid = tmp_path / "input.itp"
    hybrid.write_text(CORE + "[ angles ]\n2 3 4 1\n")
    with pytest.raises(ValueError, match="Unresolved implicit"):
        HybridPackageBuilder().prepare_hybrid_package_from_components(
            tmp_path, hybrid, tmp_path, None, tmp_path / "x.gro"
        )
    assert not (tmp_path / "hybrid.itp").exists()


def test_conflicting_atomtypes_in_one_or_both_ligands(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    first = "[ atomtypes ]\noutput_0 6 12 0 A .34 .40 ; original\n"
    equivalent = "[atomtypes]\noutput_0  6  12.0  -0.0 A 3.4e-1 0.4 ; same\n"
    conflict = "[ atomtypes ]\noutput_0 6 12 0 A .30 .80\n"
    (a / "atomtypes_LIG.itp").write_text(first)
    target = b / "atomtypes_LIG.itp"
    target.write_text(equivalent)
    builder = HybridPackageBuilder()
    assert list(builder._collect_atomtypes(a, b)) == ["output_0"]
    target.write_text(conflict)
    with pytest.raises(ValueError, match="Conflicting atomtype.*output_0"):
        builder._collect_atomtypes(a, b)
    target.write_text(equivalent + conflict)
    with pytest.raises(ValueError, match="Conflicting atomtype.*output_0"):
        builder._collect_atomtypes(b, None)
    with pytest.raises(ValueError, match="Conflicting atomtype.*output_0"):
        _build(tmp_path, CORE, first + _atoms("CCCC"), conflict + _atoms("XCCC"))


def test_conflicting_base_forcefield_cannot_override_ligand(tmp_path, monkeypatch):
    builder = HybridPackageBuilder()
    monkeypatch.setattr(builder, "_find_nearby_charmm_ff_dir", lambda _dir: tmp_path)
    base = tmp_path / "ffnonbonded.itp"
    base.write_text("[ atomtypes ]\nC 6 12 0 A .34 .40\n")
    with pytest.raises(ValueError, match="Conflicting atomtype.*C"):
        builder._collect_cgenff_base_atomtypes(tmp_path, None, {"C": "C 6 12 0 A .30 .80"})
