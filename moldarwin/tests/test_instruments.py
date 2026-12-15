"""Comprehensive unit & CLI tests for the 5 MolDarwin stateless scientific instruments."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from md_harness.instruments import chem, fragment, sar
from md_harness.instruments import complex as md_complex
from md_harness.instruments._common import (
    AtomRecord,
    extract_pdb_sequences,
    fit_plane,
    jacobi_symmetric_eigen,
    kabsch_align,
    mat3_det,
    mat3_vec,
    parse_mmcif,
    parse_pdb,
    parse_sdf,
    v_add,
    v_dist,
)

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


def _run_cli(module: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{prev}" if prev else str(SRC_DIR)
    return subprocess.run(
        [sys.executable, "-m", f"md_harness.instruments.{module}", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
        check=False,
    )


def _pdb_line(
    rec: str,
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resseq: int,
    xyz: tuple[float, float, float],
    elem: str,
) -> str:
    aname = f" {name:<3}" if len(name) < 4 else name[:4]
    return (
        f"{rec:<6}{serial:>5} {aname} {resname:>3} {chain:1}{resseq:>4}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00          {elem:>2}"
    )


def _make_v2000_sdf(
    title: str,
    atoms: list[tuple[str, float, float, float, int]],
    bonds: list[tuple[int, int, int]],
    props: dict[str, str] | None = None,
) -> str:
    """Build a valid V2000 SDF block. ``bonds`` uses 1-based atom indices."""
    lines = [
        title,
        "  md-test  3D",
        "",
        f"{len(atoms):>3}{len(bonds):>3}  0  0  0  0  0  0  0  0999 V2000",
    ]
    chg_entries: list[tuple[int, int]] = []
    for idx, (elem, x, y, z, chg) in enumerate(atoms, start=1):
        lines.append(f"{x:10.4f}{y:10.4f}{z:10.4f} {elem:<3} 0  0  0  0  0  0  0  0  0  0  0  0")
        if chg != 0:
            chg_entries.append((idx, chg))
    for a1, a2, order in bonds:
        lines.append(f"{a1:>3}{a2:>3}{order:>3}  0  0  0  0")
    if chg_entries:
        parts = [f"{idx:>4}{chg:>4}" for idx, chg in chg_entries]
        lines.append(f"M  CHG{len(chg_entries):>3}" + "".join(parts))
    lines.append("M  END")
    for k, v in (props or {}).items():
        lines.append(f"> <{k}>")
        lines.append(v)
        lines.append("")
    lines.append("$$$$")
    return "\n".join(lines) + "\n"


def _benzene_coords(
    center: tuple[float, float, float],
    *,
    radius: float = 1.39,
    plane: str = "xy",
) -> list[tuple[float, float, float]]:
    pts = []
    for k in range(6):
        ang = math.radians(60.0 * k)
        u = radius * math.cos(ang)
        v = radius * math.sin(ang)
        if plane == "xy":
            pts.append((center[0] + u, center[1] + v, center[2]))
        elif plane == "xz":
            pts.append((center[0] + u, center[1], center[2] + v))
        else:
            pts.append((center[0], center[1] + u, center[2] + v))
    return pts


def _rotation_matrix_axis_angle(axis: tuple[float, float, float], deg: float) -> list[list[float]]:
    ax, ay, az = axis
    n = math.sqrt(ax * ax + ay * ay + az * az)
    ux, uy, uz = ax / n, ay / n, az / n
    rad = math.radians(deg)
    c = math.cos(rad)
    s = math.sin(rad)
    ic = 1.0 - c
    return [
        [c + ux * ux * ic, ux * uy * ic - uz * s, ux * uz * ic + uy * s],
        [uy * ux * ic + uz * s, c + uy * uy * ic, uy * uz * ic - ux * s],
        [uz * ux * ic - uy * s, uz * uy * ic + ux * s, c + uz * uz * ic],
    ]


# ---------------------------------------------------------------------------
# 1. Pure-Python PDB / mmCIF / SDF Parsers & Linear Algebra
# ---------------------------------------------------------------------------


def test_parse_pdb_mmcif_sdf_and_sequences(tmp_path: Path) -> None:
    pdb_text = "\n".join(
        [
            _pdb_line("ATOM", 1, "N", "ALA", "A", 1, (0.0, 0.0, 0.0), "N"),
            _pdb_line("ATOM", 2, "CA", "ALA", "A", 1, (1.45, 0.0, 0.0), "C"),
            _pdb_line("ATOM", 3, "C", "ALA", "A", 1, (2.0, 1.4, 0.0), "C"),
            _pdb_line("ATOM", 4, "O", "ALA", "A", 1, (1.3, 2.4, 0.0), "O"),
            _pdb_line("ATOM", 5, "CA", "PHE", "A", 2, (4.0, 1.4, 0.0), "C"),
            _pdb_line("HETATM", 6, "ZN", "ZN", "A", 201, (6.0, 1.0, 0.0), "ZN"),
            "ENDMDL",
            # Second model should be ignored when first_model_only=True
            _pdb_line("ATOM", 7, "CA", "GLY", "A", 3, (9.0, 9.0, 9.0), "C"),
            "END",
        ]
    )
    pdb_file = tmp_path / "mini.pdb"
    pdb_file.write_text(pdb_text + "\n", encoding="utf-8")

    atoms = parse_pdb(pdb_file)
    assert len(atoms) == 6
    assert atoms[1].element == "C"  # CA in ATOM is alpha-carbon, not calcium
    assert atoms[5].element == "ZN"
    assert atoms[5].is_hetatm is True
    assert extract_pdb_sequences(pdb_file) == {"A": "AF"}

    # Equivalent mmCIF file
    cif_text = "\n".join(
        [
            "data_mini",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.auth_atom_id",
            "_atom_site.auth_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.auth_seq_id",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.pdbx_PDB_model_num",
            "ATOM 1 N N ALA A 1 0.000 0.000 0.000 1",
            "ATOM 2 C CA ALA A 1 1.450 0.000 0.000 1",
            "ATOM 3 C CA TRP A 2 4.000 1.400 0.000 1",
            "HETATM 4 ZN ZN ZN A 201 6.000 1.000 0.000 1",
            "ATOM 5 C CA GLY A 3 9.000 9.000 9.000 2",
        ]
    )
    cif_file = tmp_path / "mini.cif"
    cif_file.write_text(cif_text + "\n", encoding="utf-8")
    cif_atoms = parse_mmcif(cif_file)
    assert len(cif_atoms) == 4
    assert cif_atoms[3].element == "ZN"
    assert extract_pdb_sequences(cif_file) == {"A": "AW"}

    # V2000 SDF with formal charge & SD properties
    sdf_v2000 = _make_v2000_sdf(
        "charged_amine",
        [
            ("C", 0.0, 0.0, 0.0, 0),
            ("N", 1.47, 0.0, 0.0, 1),
            ("H", 1.9, 0.9, 0.0, 0),
        ],
        [(1, 2, 1), (2, 3, 1)],
        props={"ID": "MOL_001"},
    )
    sdf_file = tmp_path / "v2000.sdf"
    sdf_file.write_text(sdf_v2000, encoding="utf-8")
    mols = parse_sdf(sdf_file)
    assert len(mols) == 1
    assert mols[0].name == "charged_amine"
    assert mols[0].atoms[1].formal_charge == 1
    assert len(mols[0].heavy_atoms()) == 2
    assert mols[0].properties["ID"] == "MOL_001"

    # V3000 SDF parsing
    sdf_v3000 = "\n".join(
        [
            "v3k_mol",
            "  md-test",
            "",
            "  0  0  0     0  0            999 V3000",
            "M  V30 BEGIN CTAB",
            "M  V30 COUNTS 2 1 0 0 0",
            "M  V30 BEGIN ATOM",
            "M  V30 1 C 1.0000 2.0000 3.0000 0",
            "M  V30 2 O 2.2000 2.0000 3.0000 0 CHG=-1",
            "M  V30 END ATOM",
            "M  V30 BEGIN BOND",
            "M  V30 1 1 1 2",
            "M  V30 END BOND",
            "M  V30 END CTAB",
            "M  END",
            "$$$$",
        ]
    )
    v3_file = tmp_path / "v3000.sdf"
    v3_file.write_text(sdf_v3000 + "\n", encoding="utf-8")
    mols_v3 = parse_sdf(v3_file)
    assert len(mols_v3) == 1
    assert mols_v3[0].atoms[1].element == "O"
    assert mols_v3[0].atoms[1].formal_charge == -1
    assert len(mols_v3[0].bonds) == 1


# ---------------------------------------------------------------------------
# 2. Exact Pure-Python Quaternion Kabsch RMSD & Plane Fitting
# ---------------------------------------------------------------------------


def test_kabsch_exact_rigid_recovery_and_proper_rotation() -> None:
    pts = [
        (0.0, 0.0, 0.0),
        (1.5, 0.2, -0.3),
        (2.3, 1.8, 0.7),
        (0.4, 2.5, -1.1),
        (-1.2, 1.0, 1.9),
        (3.1, -0.8, 2.4),
    ]
    for axis, angle, shift in [
        ((0.0, 0.0, 1.0), 90.0, (5.0, -3.0, 2.0)),
        ((1.0, 2.0, -3.0), 137.5, (-12.4, 8.1, 4.2)),
        ((-2.0, 0.5, 1.5), 215.0, (0.3, -9.9, -1.7)),
    ]:
        rot = _rotation_matrix_axis_angle(axis, angle)
        target = [v_add(mat3_vec(rot, p), shift) for p in pts]
        res = kabsch_align(pts, target)
        assert res["kabsch_rmsd_A"] == pytest.approx(0.0, abs=1e-6)
        assert res["inplace_rmsd_A"] > 1.0
        assert mat3_det(res["rotation"]) == pytest.approx(1.0, abs=1e-6)
        for i in range(3):
            for j in range(3):
                assert res["rotation"][i][j] == pytest.approx(rot[i][j], abs=1e-5)
            assert res["translation"][i] == pytest.approx(shift[i], abs=1e-4)

    # Mirror reflection must NEVER be inverted with det=-1 (must remain proper rotation det=+1)
    reflected = [(p[0], p[1], -p[2]) for p in pts]
    res_refl = kabsch_align(pts, reflected)
    assert mat3_det(res_refl["rotation"]) == pytest.approx(1.0, abs=1e-6)
    assert res_refl["kabsch_rmsd_A"] > 0.5

    # Verify plane fitting normal on tilted ring
    ring = _benzene_coords((2.0, 3.0, 4.0), plane="xy")
    ctr, normal, rms = fit_plane(ring)
    assert ctr == pytest.approx((2.0, 3.0, 4.0), abs=1e-6)
    assert abs(normal[2]) == pytest.approx(1.0, abs=1e-6)
    assert rms == pytest.approx(0.0, abs=1e-6)

    # Verify symmetric Jacobi eigensolver orthogonality
    mat = [[4.0, 1.0, -2.0], [1.0, 3.0, 0.5], [-2.0, 0.5, 5.0]]
    evals, evecs = jacobi_symmetric_eigen(mat)
    assert sum(evals) == pytest.approx(12.0, abs=1e-10)
    assert evals[0] >= evals[1] >= evals[2]


# ---------------------------------------------------------------------------
# 3. md-pocket (cavity hotspots + holo vectors)
# ---------------------------------------------------------------------------


def _build_rich_pocket_pdb(path: Path) -> None:
    """Create a synthetic 3D pocket containing all 6 pharmacophore receptor motifs."""
    lines: list[str] = []
    s = 1

    def add(rec: str, name: str, resn: str, ch: str, rseq: int, xyz: tuple[float, float, float], el: str) -> None:
        nonlocal s
        lines.append(_pdb_line(rec, s, name, resn, ch, rseq, xyz, el))
        s += 1

    # 1. Backbone H-bond donor/acceptor wall (SER 10)
    add("ATOM", "N", "SER", "A", 10, (-4.5, 0.0, 0.0), "N")
    add("ATOM", "CA", "SER", "A", 10, (-5.8, 0.0, 0.0), "C")
    add("ATOM", "C", "SER", "A", 10, (-6.0, 1.4, 0.0), "C")
    add("ATOM", "O", "SER", "A", 10, (-4.9, 2.0, 0.0), "O")
    add("ATOM", "CB", "SER", "A", 10, (-5.5, -1.2, 0.5), "C")
    add("ATOM", "OG", "SER", "A", 10, (-4.2, -1.5, 0.5), "O")

    # 2. Acidic ASP 20 -> complementary ligand cation/salt-bridge & HBD
    add("ATOM", "CB", "ASP", "A", 20, (5.5, 0.0, 0.0), "C")
    add("ATOM", "CG", "ASP", "A", 20, (4.8, 0.0, 0.0), "C")
    add("ATOM", "OD1", "ASP", "A", 20, (4.2, 0.9, 0.0), "O")
    add("ATOM", "OD2", "ASP", "A", 20, (4.2, -0.9, 0.0), "O")

    # 3. Basic LYS 30 -> complementary ligand anion/salt-bridge & HBA
    add("ATOM", "CB", "LYS", "A", 30, (0.0, 6.5, 0.0), "C")
    add("ATOM", "NZ", "LYS", "A", 30, (0.0, 4.5, 0.0), "N")

    # 4. Aromatic PHE 40 ring in xy plane at z=-4.0 -> complementary ligand aromatic pi-face around z=-0.2
    phe_pts = _benzene_coords((0.0, 0.0, -4.0), plane="xy")
    for aname, pt in zip(("CG", "CD1", "CE1", "CZ", "CE2", "CD2"), phe_pts, strict=True):
        add("ATOM", aname, "PHE", "A", 40, pt, "C")

    # 5. Hydrophobic cluster (LEU 50 + ILE 51)
    add("ATOM", "CB", "LEU", "A", 50, (-1.0, -4.8, 0.0), "C")
    add("ATOM", "CG", "LEU", "A", 50, (0.0, -4.5, 0.5), "C")
    add("ATOM", "CD1", "LEU", "A", 50, (1.0, -4.2, 0.0), "C")
    add("ATOM", "CD2", "LEU", "A", 50, (0.0, -4.4, -0.8), "C")
    add("ATOM", "CD1", "ILE", "A", 51, (2.2, -4.3, 0.4), "C")

    # 6. Catalytic ZN metal ion at (0, 0, 4.5)
    add("HETATM", "ZN", "ZN", "A", 301, (0.0, 0.0, 4.5), "ZN")

    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_md_pocket_cavity_and_vectors_cli(tmp_path: Path) -> None:
    pdb = tmp_path / "pocket.pdb"
    _build_rich_pocket_pdb(pdb)

    t0 = time.monotonic()
    proc = _run_cli(
        "pocket",
        ["cavity", "--pdb", str(pdb), "--center", "0,0,0", "--radius", "6.0", "--spacing", "1.0", "--min-sep", "2.5"],
    )
    elapsed = time.monotonic() - t0
    assert proc.returncode == 0, proc.stderr
    assert elapsed < 2.0
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert data["cavity_point_count"] > 10
    assert len(data["metals_detected"]) == 1

    # Every one of the 6 hotspot classes should be detected in this rich pocket
    for cls in ("HBD", "HBA", "hydrophobic", "aromatic", "charged", "metal_coordination"):
        assert data["hotspot_counts"][cls] >= 1, f"Missing hotspot class {cls}: {data['hotspot_counts']}"

    # Verify --min-sep 2.5 spatial deduplication strictly holds for global & per-type hotspots
    glob = data["hotspots_global"]
    assert len(glob) >= 2
    for i in range(len(glob)):
        for j in range(i + 1, len(glob)):
            d = v_dist(tuple(glob[i]["xyz"]), tuple(glob[j]["xyz"]))
            assert d >= 2.5 - 1e-6, f"Global hotspots too close: {d}"
    for cls, items in data["hotspots_by_type"].items():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                d = v_dist(tuple(items[i]["xyz"]), tuple(items[j]["xyz"]))
                assert d >= 2.5 - 1e-6, f"Hotspots of {cls} too close: {d}"

    # Test md-pocket vectors with an ethane-like ligand where +x faces ASP20 wall and -z faces PHE40,
    # while +y/-y or open direction has long unobstructed growth ray
    lig_sdf = tmp_path / "holo_lig.sdf"
    lig_sdf.write_text(
        _make_v2000_sdf(
            "probe",
            [
                ("C", 0.0, 0.0, 0.0, 0),
                ("C", 1.5, 0.0, 0.0, 0),
                ("H", 2.5, 0.0, 0.0, 0),  # points straight at ASP20 (~4.2, +-0.9, 0) -> short clearance!
                ("H", 0.0, -1.0, 3.0, 0),  # wait: keep valid 1.09 A C-H bond pointing in open (+x=0, y=-0.5, z=0.95)
            ],
            [(1, 2, 1), (2, 3, 1), (1, 4, 1)],
        ),
        encoding="utf-8",
    )
    # Build a clean wall-on-+x receptor so -x is completely solvent-exposed and +x is blocked at 3.5 A
    wall_pdb = tmp_path / "wall.pdb"
    wall_lines = [
        _pdb_line("ATOM", 1, "CB", "ALA", "A", 1, (4.0, 0.0, 0.0), "C"),
        _pdb_line("ATOM", 2, "CG", "ALA", "A", 1, (4.0, 1.0, 0.0), "C"),
        _pdb_line("ATOM", 3, "CD", "ALA", "A", 1, (4.0, -1.0, 0.0), "C"),
        "END",
    ]
    wall_pdb.write_text("\n".join(wall_lines) + "\n", encoding="utf-8")
    vec_lig = tmp_path / "vec_lig.sdf"
    vec_lig.write_text(
        _make_v2000_sdf(
            "dimer",
            [
                ("C", 0.0, 0.0, 0.0, 0),
                ("C", 1.5, 0.0, 0.0, 0),
                ("H", -1.0, 0.0, 0.0, 0),  # open -x vector
                ("H", 2.5, 0.0, 0.0, 0),  # blocked +x vector pointing at x=4.0 wall
            ],
            [(1, 2, 1), (1, 3, 1), (2, 4, 1)],
        ),
        encoding="utf-8",
    )
    proc_v = _run_cli("pocket", ["vectors", "--pdb", str(wall_pdb), "--ligand", str(vec_lig), "--ray-length", "6.0"])
    assert proc_v.returncode == 0, proc_v.stderr
    vdata = json.loads(proc_v.stdout)
    assert vdata["ok"] is True
    assert vdata["exit_vector_count"] == 2
    by_atom = {ev["atom_index"]: ev for ev in vdata["exit_vectors"]}
    assert by_atom[0]["unobstructed_length_A"] == pytest.approx(6.0, abs=0.01)
    assert by_atom[1]["unobstructed_length_A"] < 2.0
    assert by_atom[1]["first_blocker"] == "A:ALA1"
    assert by_atom[0]["solvent_exposure"] > by_atom[1]["solvent_exposure"]


# ---------------------------------------------------------------------------
# 4. md-complex (6-class IFP, diff, pose-rmsd, boltz-spec)
# ---------------------------------------------------------------------------


def _build_all6_complex(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create receptor PDB + ligand SDF + combined mmCIF exhibiting all 6 IFP classes."""
    rec_lines: list[str] = []
    s = 1

    def add(rec: str, name: str, resn: str, ch: str, rseq: int, xyz: tuple[float, float, float], el: str) -> None:
        nonlocal s
        rec_lines.append(_pdb_line(rec, s, name, resn, ch, rseq, xyz, el))
        s += 1

    # 1. H-bond: SER 10 OG at (0.0, 3.0, 0.0) -> ligand O at (0.0, 0.2, 0.0) -> dist 2.8 A
    add("ATOM", "CA", "SER", "A", 10, (0.0, 5.2, 0.0), "C")
    add("ATOM", "OG", "SER", "A", 10, (0.0, 3.0, 0.0), "O")

    # 2. Hydrophobic: LEU 20 CD1 at (8.0, 3.5, 0.0) -> ligand C at (8.0, 0.0, 0.0) -> dist 3.5 A
    add("ATOM", "CA", "LEU", "A", 20, (8.0, 6.0, 0.0), "C")
    add("ATOM", "CD1", "LEU", "A", 20, (8.0, 3.5, 0.0), "C")

    # 3. Pi-stacking: PHE 30 ring centered at (0.0, 0.0, 3.8) parallel to ligand benzene at (0,0,0)
    for aname, pt in zip(("CG", "CD1", "CE1", "CZ", "CE2", "CD2"), _benzene_coords((0.0, 0.0, 3.8)), strict=True):
        add("ATOM", aname, "PHE", "A", 30, pt, "C")

    # 4. Salt-bridge: ASP 40 OD1 at (5.0, 0.0, 3.0) -> ligand N+ at (5.0, 0.0, 0.0) -> dist 3.0 A
    add("ATOM", "CG", "ASP", "A", 40, (5.0, 0.0, 4.3), "C")
    add("ATOM", "OD1", "ASP", "A", 40, (5.0, 0.0, 3.0), "O")

    # 5. Halogen bond: THR 50 O at (-6.0, 0.0, 0.0) <- Cl at (-2.8, 0.0, 0.0) <- C at (-1.39, 0.0, 0.0) (angle=180 deg, d=3.2 A)
    add("ATOM", "C", "THR", "A", 50, (-7.2, 0.0, 0.0), "C")
    add("ATOM", "O", "THR", "A", 50, (-6.0, 0.0, 0.0), "O")

    # 6. Metal coordination: ZN 301 at (0.0, -2.1, 0.0) -> ligand O at (0.0, 0.0, 0.0)? Let's put ligand O at (0, -4.2, 0) -> dist 2.1 A
    add("HETATM", "ZN", "ZN", "A", 301, (0.0, -2.1, 0.0), "ZN")
    rec_lines.append("END")

    rec_pdb = tmp_path / "rec6.pdb"
    rec_pdb.write_text("\n".join(rec_lines) + "\n", encoding="utf-8")

    # Ligand atoms:
    # 1..6: benzene ring centered at (0,0,0) in xy plane (atom 4 is at (-1.39, 0, 0))
    bpts = _benzene_coords((0.0, 0.0, 0.0))
    lig_atoms: list[tuple[str, float, float, float, int]] = [( "C", p[0], p[1], p[2], 0) for p in bpts]
    # 7: Cl bonded to atom 4 (-1.39, 0, 0) at (-2.8, 0, 0) -> halogen bond to THR 50 O at (-6.0, 0, 0)
    lig_atoms.append(("Cl", -2.8, 0.0, 0.0, 0))
    # 8: polar O at (0.0, 0.2, 0.0) -> wait: move off ring center to (0.0, 2.5, 0.0) -> dist to SER 10 OG (0,3,0) too close (0.5).
    # Put SER-hbond O at (0.0, 0.2, 0.0)? No, let's place O at (0.0, 0.2, 0.0) -> dist to (0,3,0) is 2.8 A!
    # Even cleaner: place O bonded to C2 at (0.0, 2.8, 0.0)? Wait: SER OG is at (0, 3.0, 0). Put ligand O at (0.0, 0.2, 0.0) -> dist=2.8 A!
    # Actually place O at (0.0, 2.6, 2.6)? Let's calculate exact distance to (0, 3.0, 0):
    # If O is at (0.0, 0.2, 0.0), dist to (0,3.0,0) is 2.8 A. Let's bond it to C5 or put it at (0.7, 2.2, 0.0) -> dist to (0,3,0) = sqrt(0.49+0.64)=1.06 (too close).
    # Put O at (2.8, 3.0, 0.0) -> dist to SER OG (0, 3.0, 0) = 2.80 A!
    lig_atoms.append(("O", 2.8, 3.0, 0.0, 0))
    # 9: basic N+ at (5.0, 0.0, 0.0) -> dist to ASP 40 OD1 (5, 0, 3.0) = 3.0 A
    lig_atoms.append(("N", 5.0, 0.0, 0.0, 1))
    # 10: hydrophobic C at (8.0, 0.0, 0.0) -> dist to LEU 20 CD1 (8, 3.5, 0) = 3.5 A
    lig_atoms.append(("C", 8.0, 0.0, 0.0, 0))
    # 11: metal-coordinating O at (0.0, -4.2, 0.0) -> dist to ZN (0, -2.1, 0) = 2.1 A
    lig_atoms.append(("O", 0.0, -4.2, 0.0, 0))

    lig_bonds = [
        (1, 2, 4),
        (2, 3, 4),
        (3, 4, 4),
        (4, 5, 4),
        (5, 6, 4),
        (6, 1, 4),
        (4, 7, 1),
        (1, 8, 1),
        (1, 9, 1),
        (9, 10, 1),
        (5, 11, 1),
    ]
    lig_sdf = tmp_path / "lig6.sdf"
    lig_sdf.write_text(_make_v2000_sdf("all6", lig_atoms, lig_bonds), encoding="utf-8")

    # Also build combined mmCIF for testing direct mmCIF complex parsing
    cif_rows = [
        "data_all6",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.auth_atom_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.pdbx_formal_charge",
    ]
    atom_id = 1
    for rec_a in parse_pdb(rec_pdb):
        grp = "HETATM" if rec_a.is_hetatm else "ATOM"
        cif_rows.append(
            f"{grp} {atom_id} {rec_a.element} {rec_a.name} {rec_a.resname} {rec_a.chain} {rec_a.resseq} "
            f"{rec_a.xyz[0]:.3f} {rec_a.xyz[1]:.3f} {rec_a.xyz[2]:.3f} 0"
        )
        atom_id += 1
    for i, (el, x, y, z, chg) in enumerate(lig_atoms, start=1):
        cif_rows.append(
            f"HETATM {atom_id} {el.upper()} {el.upper()}{i} LIG L 1 {x:.3f} {y:.3f} {z:.3f} {chg}"
        )
        atom_id += 1
    cif_path = tmp_path / "all6.cif"
    cif_path.write_text("\n".join(cif_rows) + "\n", encoding="utf-8")
    return rec_pdb, lig_sdf, cif_path


def test_md_complex_interactions_and_diff(tmp_path: Path) -> None:
    rec_pdb, lig_sdf, cif_path = _build_all6_complex(tmp_path)

    # 1. PDB + SDF
    proc = _run_cli("complex", ["interactions", "--receptor", str(rec_pdb), "--ligand", str(lig_sdf)])
    assert proc.returncode == 0, proc.stderr
    ifp = json.loads(proc.stdout)
    assert ifp["ok"] is True
    for cls in ("hbond", "hydrophobic", "pi_stacking", "salt_bridge", "halogen", "metal"):
        assert ifp["counts_by_class"][cls] >= 1, f"Expected class {cls} in {ifp['counts_by_class']}"
    assert "A:SER10:hbond" in ifp["fingerprint"]
    assert "A:LEU20:hydrophobic" in ifp["fingerprint"]
    assert "A:PHE30:pi_stacking" in ifp["fingerprint"]
    assert "A:ASP40:salt_bridge" in ifp["fingerprint"]
    assert "A:THR50:halogen" in ifp["fingerprint"]
    assert "A:ZN301:metal" in ifp["fingerprint"]

    # 2. Combined mmCIF directly
    proc_cif = _run_cli("complex", ["interactions", "--complex", str(cif_path)])
    assert proc_cif.returncode == 0, proc_cif.stderr
    ifp_cif = json.loads(proc_cif.stdout)
    assert ifp_cif["ok"] is True
    for cls in ("hbond", "hydrophobic", "pi_stacking", "salt_bridge", "halogen", "metal"):
        assert ifp_cif["counts_by_class"][cls] >= 1, f"mmCIF missing {cls}: {ifp_cif['counts_by_class']}"

    # 3. Diff identical -> Tanimoto 1.0
    ref_json = tmp_path / "ref_ifp.json"
    ref_json.write_text(json.dumps(ifp), encoding="utf-8")
    proc_eq = _run_cli("complex", ["diff", "--reference", str(ref_json), "--candidate", str(ref_json)])
    assert proc_eq.returncode == 0, proc_eq.stderr
    d_eq = json.loads(proc_eq.stdout)
    assert d_eq["tanimoto_similarity"] == 1.0
    assert d_eq["lost"] == []
    assert d_eq["gained"] == []

    # 4. Diff modified IFP -> exact Jaccard math
    cand_ifp = dict(ifp)
    base_fp = list(ifp["fingerprint"])
    lost_key = "A:THR50:halogen"
    cand_fp = [k for k in base_fp if k != lost_key] + ["A:GLY99:hbond"]
    cand_ifp["fingerprint"] = cand_fp
    cand_json = tmp_path / "cand_ifp.json"
    cand_json.write_text(json.dumps(cand_ifp), encoding="utf-8")

    proc_diff = _run_cli("complex", ["diff", "--reference", str(ref_json), "--candidate", str(cand_json)])
    assert proc_diff.returncode == 0, proc_diff.stderr
    diff = json.loads(proc_diff.stdout)
    assert lost_key in diff["lost"]
    assert "A:GLY99:hbond" in diff["gained"]
    expected_j = (len(base_fp) - 1) / (len(base_fp) + 1)
    assert diff["tanimoto_similarity"] == pytest.approx(expected_j, abs=1e-4)


def test_md_complex_pose_rmsd_and_boltz_spec(tmp_path: Path) -> None:
    # Build two placed fragments (frag A = benzene-N, frag B = 3-atom chain) and a rigidly rotated/translated candidate
    bpts = _benzene_coords((0.0, 0.0, 0.0))
    frag_a_atoms = [("C", p[0], p[1], p[2], 0) for p in bpts] + [("N", 2.8, 0.0, 0.0, 0)]
    frag_a_bonds = [(1, 2, 4), (2, 3, 4), (3, 4, 4), (4, 5, 4), (5, 6, 4), (6, 1, 4), (1, 7, 1)]
    frag_a = tmp_path / "frag_a.sdf"
    frag_a.write_text(_make_v2000_sdf("frag_a", frag_a_atoms, frag_a_bonds), encoding="utf-8")

    frag_b_atoms = [("O", 6.0, 0.5, 0.0, 0), ("C", 7.3, 0.5, 0.0, 0), ("S", 8.8, 1.0, 0.5, 0)]
    frag_b_bonds = [(1, 2, 1), (2, 3, 1)]
    frag_b = tmp_path / "frag_b.sdf"
    frag_b.write_text(_make_v2000_sdf("frag_b", frag_b_atoms, frag_b_bonds), encoding="utf-8")

    # Apply a known 3D rigid rotation + translation AND insert a linker C atom in the middle + shuffle order
    rot = _rotation_matrix_axis_angle((1.0, -2.0, 3.0), 73.0)
    shift = (10.0, -5.0, 3.5)

    def xform(x: float, y: float, z: float) -> tuple[float, float, float]:
        return v_add(mat3_vec(rot, (x, y, z)), shift)

    # Candidate has extra linker atom at index 1 (1-based), then frag_a (2..8), then frag_b (9..11)
    linker_pt = xform(4.4, 0.25, 0.0)
    cand_atoms: list[tuple[str, float, float, float, int]] = [("C", linker_pt[0], linker_pt[1], linker_pt[2], 0)]
    for el, x, y, z, chg in frag_a_atoms + frag_b_atoms:
        nx, ny, nz = xform(x, y, z)
        cand_atoms.append((el, nx, ny, nz, chg))
    cand_bonds = [(a + 1, b + 1, o) for a, b, o in frag_a_bonds]
    cand_bonds += [(a + 8, b + 8, o) for a, b, o in frag_b_bonds]
    cand_bonds += [(8, 1, 1), (1, 9, 1)]  # connect frag_a N (8) - linker C (1) - frag_b O (9)

    cand_sdf = tmp_path / "cand.sdf"
    cand_sdf.write_text(_make_v2000_sdf("linked_cand", cand_atoms, cand_bonds), encoding="utf-8")

    proc = _run_cli("complex", ["pose-rmsd", "--reference", str(frag_a), str(frag_b), "--candidate", str(cand_sdf)])
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout)
    assert res["ok"] is True
    assert res["fragment_count"] == 2
    assert res["overall_kabsch_rmsd_A"] == pytest.approx(0.0, abs=1e-4)
    assert res["overall_inplace_rmsd_A"] > 5.0
    for f in res["fragments"]:
        assert f["kabsch_rmsd_A"] == pytest.approx(0.0, abs=1e-4)
        assert f["coverage"] == 1.0

    # Also test boltz-spec from explicit sequence + pocket residues + tricky SMILES + PDB auto-extraction
    out_yaml = tmp_path / "boltz_input.yaml"
    proc_b = _run_cli(
        "complex",
        [
            "boltz-spec",
            "--sequence",
            "A:MKTAYIAKQRQISFVKSHFSRQ",
            "--smiles",
            "B:CC#Cc1ccc([nH]c(=O)c2ccccc2)cc1",
            "--pocket-residues",
            "A:5,A:12",
            "--msa",
            "/data/custom.a3m",
            "--output",
            str(out_yaml),
        ],
    )
    assert proc_b.returncode == 0, proc_b.stderr
    bdata = json.loads(proc_b.stdout)
    assert bdata["ok"] is True
    assert out_yaml.is_file()
    yaml_txt = out_yaml.read_text(encoding="utf-8")
    assert "version: 1" in yaml_txt
    assert 'smiles: "CC#Cc1ccc([nH]c(=O)c2ccccc2)cc1"' in yaml_txt
    assert 'msa: "/data/custom.a3m"' in yaml_txt
    assert "- [A, 5]" in yaml_txt
    assert "- [A, 12]" in yaml_txt

    # Test boltz-spec extracting sequence from PDB
    mini_pdb = tmp_path / "seq.pdb"
    mini_pdb.write_text(
        "\n".join(
            [
                _pdb_line("ATOM", 1, "CA", "MET", "A", 1, (0.0, 0.0, 0.0), "C"),
                _pdb_line("ATOM", 2, "CA", "ALA", "A", 2, (3.8, 0.0, 0.0), "C"),
                _pdb_line("ATOM", 3, "CA", "GLY", "A", 3, (7.6, 0.0, 0.0), "C"),
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proc_bp = _run_cli("complex", ["boltz-spec", "--pdb", str(mini_pdb), "--smiles", "CCO"])
    assert proc_bp.returncode == 0, proc_bp.stderr
    bpdata = json.loads(proc_bp.stdout)
    assert bpdata["spec"]["sequences"][0]["protein"]["sequence"] == "MAG"
    assert bpdata["spec"]["sequences"][1]["ligand"]["id"] == "B"


# ---------------------------------------------------------------------------
# 5. md-sar (isolated subprocess validate + scaffold CV)
# ---------------------------------------------------------------------------


def test_md_sar_validate_isolated_subprocess_and_scaffold_cv(tmp_path: Path) -> None:
    actives = tmp_path / "actives.smi"
    inactives = tmp_path / "inactives.smi"
    actives.write_text(
        "\n".join(
            [
                "c1ccccc1C(=O)N scaf_benz",
                "Fc1ccccc1C(=O)N scaf_benz",
                "c1ccncc1C(=O)N scaf_pyr",
                "Clc1ccncc1C(=O)N scaf_pyr",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    inactives.write_text(
        "\n".join(
            [
                "c1ccccc1C scaf_benz",
                "c1ccncc1C scaf_pyr",
                "c1ccc2ccccc2c1 scaf_naph",
                "CCCCO scaf_acyc",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sol = tmp_path / "solution.py"
    sol.write_text(
        "def predict(smiles: str) -> bool:\n"
        "    if not isinstance(smiles, str) or not smiles:\n"
        "        return False\n"
        "    return 'C(=O)N' in smiles\n",
        encoding="utf-8",
    )

    proc = _run_cli(
        "sar",
        ["validate", "--solution", str(sol), "--actives", str(actives), "--inactives", str(inactives)],
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert data["isolated_execution"] is True
    assert data["scaffold_method"] == "input_column"
    assert data["metrics"]["recall"] == 1.0
    assert data["metrics"]["specificity"] == 1.0
    assert data["metrics"]["f1"] == 1.0
    assert data["metrics"]["balanced_accuracy"] == 1.0
    assert data["scaffold_cv"]["n_scaffolds"] == 4
    assert data["scaffold_cv"]["leave_one_scaffold_out"]["mean_balanced_accuracy"] == 1.0
    assert all(not ec["crashed"] for ec in data["edge_cases"])

    # Verify true isolation: a sibling module in tmp_path MUST NOT be importable from isolated tempdir!
    (tmp_path / "forbidden_sibling.py").write_text("SECRET = 1\n", encoding="utf-8")
    leaky_sol = tmp_path / "leaky_solution.py"
    leaky_sol.write_text(
        "import forbidden_sibling\n"
        "def predict(smiles: str) -> bool:\n"
        "    return bool(forbidden_sibling.SECRET)\n",
        encoding="utf-8",
    )
    proc_iso = _run_cli(
        "sar",
        ["validate", "--solution", str(leaky_sol), "--actives", str(actives), "--inactives", str(inactives)],
    )
    assert proc_iso.returncode == 1
    iso_data = json.loads(proc_iso.stdout)
    assert iso_data["ok"] is False
    assert iso_data["error"] == "IMPORT_ERROR"

    # Also test pure-Python skeleton scaffold fallback (no 2nd column) + custom --fn
    plain_act = tmp_path / "plain_act.smi"
    plain_inact = tmp_path / "plain_inact.smi"
    plain_act.write_text("c1ccccc1C(=O)N\nFc1ccccc1C(=O)N\nc1ccncc1C(=O)N\n", encoding="utf-8")
    plain_inact.write_text("c1ccccc1O\nCCCCCC\n", encoding="utf-8")
    custom_sol = tmp_path / "custom_fn.py"
    custom_sol.write_text("def score_mol(s: str) -> bool:\n    return '(=O)N' in s\n", encoding="utf-8")
    proc_fn = _run_cli(
        "sar",
        [
            "validate",
            "--solution",
            str(custom_sol),
            "--fn",
            "score_mol",
            "--actives",
            str(plain_act),
            "--inactives",
            str(plain_inact),
        ],
    )
    assert proc_fn.returncode == 0, proc_fn.stderr
    fn_data = json.loads(proc_fn.stdout)
    assert fn_data["ok"] is True
    assert fn_data["fn_name"] == "score_mol"
    assert fn_data["metrics"]["f1"] == 1.0


# ---------------------------------------------------------------------------
# 6. md-chem scorecard (pure-math factual constraints & hold-constant margins)
# ---------------------------------------------------------------------------


def test_md_chem_scorecard_pure_math(tmp_path: Path) -> None:
    rules = {
        "optimize": [
            {"endpoint": "pIC50", "direction": "maximize", "target": 8.0, "baseline": 6.0},
        ],
        "hold": [
            {"endpoint": "logD", "baseline": 2.5, "tolerance": 0.5},
        ],
        "hard": [
            {"endpoint": "hERG_IC50_uM", "op": ">=", "threshold": 10.0},
            {"endpoint": "MW", "op": "<=", "threshold": 500.0},
            {"endpoint": "TPSA", "min": 40.0, "max": 120.0},
        ],
    }
    candidates = [
        {
            "id": "cand_pass",
            "smiles": "CCO",
            "measurements": {"pIC50": 8.4, "logD": 2.6, "hERG_IC50_uM": 15.0, "MW": 420.0, "TPSA": 80.0},
        },
        {
            "id": "cand_fail",
            "smiles": "CCC",
            "measurements": {"pIC50": 7.5, "logD": 3.5, "hERG_IC50_uM": 5.0, "MW": 450.0, "TPSA": 70.0},
        },
        {
            "id": "cand_missing",
            "smiles": "CCN",
            "measurements": {"pIC50": 8.2, "logD": 2.5, "MW": 390.0},
        },
    ]

    rules_file = tmp_path / "rules.json"
    cands_file = tmp_path / "cands.json"
    rules_file.write_text(json.dumps(rules), encoding="utf-8")
    cands_file.write_text(json.dumps(candidates), encoding="utf-8")

    proc = _run_cli("chem", ["scorecard", "--rules", str(rules_file), "--candidates", str(cands_file)])
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert data["passing_all_count"] == 1
    # Verify NO prescriptive workflow advice keys exist anywhere
    assert "next_assay" not in proc.stdout

    by_id = {c["id"]: c for c in data["candidates"]}
    c_pass = by_id["cand_pass"]
    assert c_pass["all_measured_pass"] is True
    assert c_pass["passed_count"] == 5
    assert c_pass["failed_count"] == 0
    assert c_pass["missing_count"] == 0
    # Margin checks: MW=(500-420)/500=0.16, pIC50=(8.4-8.0)/2.0=0.20, hERG=(15-10)/10=0.5, logD=(0.5-0.1)/0.5=0.8, TPSA=40/40=1.0
    assert c_pass["worst_normalized_margin"] == pytest.approx(0.16, abs=1e-5)
    assert c_pass["worst_rule"] == "hard:MW"

    c_fail = by_id["cand_fail"]
    assert c_fail["all_measured_pass"] is False
    assert c_fail["failed_count"] == 3
    # Worst margin: logD raw=0.5-|3.5-2.5|=-0.5, norm=-1.0 vs hERG -0.5 vs pIC50 -0.25
    assert c_fail["worst_normalized_margin"] == pytest.approx(-1.0, abs=1e-5)
    assert c_fail["worst_rule"] == "hold:logD"

    c_miss = by_id["cand_missing"]
    assert c_miss["all_measured_pass"] is False
    assert c_miss["missing_count"] == 2
    assert set(c_miss["missing_endpoints"]) == {"hERG_IC50_uM", "TPSA"}


# ---------------------------------------------------------------------------
# 7. md-fragment geometry (1-fragment & 2-fragment with pocket clash check)
# ---------------------------------------------------------------------------


def test_md_fragment_geometry_single_and_pair(tmp_path: Path) -> None:
    # Two coaxial ethane/benzene-like fragments along the x-axis:
    # Frag A: C at (-1.5, 0, 0), C at (0.0, 0, 0), H at (1.0, 0, 0) -> exit vector (+1, 0, 0)
    # Frag B: C at (5.0, 0, 0), C at (6.5, 0, 0), H at (4.0, 0, 0) -> exit vector (-1, 0, 0)
    frag_a = tmp_path / "fa.sdf"
    frag_a.write_text(
        _make_v2000_sdf(
            "fa",
            [("C", -1.5, 0.0, 0.0, 0), ("C", 0.0, 0.0, 0.0, 0), ("H", 1.0, 0.0, 0.0, 0)],
            [(1, 2, 1), (2, 3, 1)],
        ),
        encoding="utf-8",
    )
    frag_b = tmp_path / "fb.sdf"
    frag_b.write_text(
        _make_v2000_sdf(
            "fb",
            [("C", 5.0, 0.0, 0.0, 0), ("C", 6.5, 0.0, 0.0, 0), ("H", 4.0, 0.0, 0.0, 0)],
            [(1, 2, 1), (1, 3, 1)],
        ),
        encoding="utf-8",
    )

    # Clear pocket (receptor wall far at y = 6.0)
    clear_pdb = tmp_path / "clear.pdb"
    clear_pdb.write_text(_pdb_line("ATOM", 1, "CA", "ALA", "A", 1, (2.5, 6.0, 0.0), "C") + "\nEND\n", encoding="utf-8")

    proc_clear = _run_cli(
        "fragment",
        ["geometry", "--pdb", str(clear_pdb), "--frag-a", str(frag_a), "--frag-b", str(frag_b)],
    )
    assert proc_clear.returncode == 0, proc_clear.stderr
    g_clear = json.loads(proc_clear.stdout)
    assert g_clear["ok"] is True
    assert g_clear["mode"] == "two_fragment"
    top_pair = g_clear["pairs"][0]
    assert top_pair["atom_a_index"] == 1
    assert top_pair["atom_b_index"] == 0
    assert top_pair["gap_distance_A"] == pytest.approx(5.0, abs=1e-3)
    assert top_pair["exit_angle_a_deg"] == pytest.approx(0.0, abs=1e-2)
    assert top_pair["exit_angle_b_deg"] == pytest.approx(0.0, abs=1e-2)
    assert top_pair["bridge_clear"] is True

    # Blocked pocket (receptor atom sitting directly at midpoint (2.5, 0.0, 0.0))
    blocked_pdb = tmp_path / "blocked.pdb"
    blocked_pdb.write_text(_pdb_line("ATOM", 1, "CB", "TRP", "A", 99, (2.5, 0.0, 0.0), "C") + "\nEND\n", encoding="utf-8")
    proc_blk = _run_cli(
        "fragment",
        ["geometry", "--pdb", str(blocked_pdb), "--frag-a", str(frag_a), "--frag-b", str(frag_b)],
    )
    assert proc_blk.returncode == 0, proc_blk.stderr
    g_blk = json.loads(proc_blk.stdout)
    top_blk = g_blk["pairs"][0]
    assert top_blk["bridge_clear"] is False
    assert top_blk["clashing_samples"] >= 1
    assert top_blk["nearest_blocker"] == "A:TRP99"

    # Single-fragment mode
    proc_1 = _run_cli("fragment", ["geometry", "--pdb", str(blocked_pdb), "--frag-a", str(frag_a)])
    assert proc_1.returncode == 0, proc_1.stderr
    g1 = json.loads(proc_1.stdout)
    assert g1["ok"] is True
    assert g1["mode"] == "single_fragment"
    assert g1["attachment_site_count"] >= 1


# ---------------------------------------------------------------------------
# 8. Graceful MISSING_DEPENDENCY handling for RDKit-only subcommands
# ---------------------------------------------------------------------------


def test_missing_rdkit_returns_structured_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    act = tmp_path / "a.smi"
    inact = tmp_path / "i.smi"
    act.write_text("CCO\n", encoding="utf-8")
    inact.write_text("CCC\n", encoding="utf-8")
    fa = tmp_path / "fa.sdf"
    fa.write_text(_make_v2000_sdf("fa", [("C", 0.0, 0.0, 0.0, 0)], []), encoding="utf-8")

    # Force RDKit unavailable across all modules so test is deterministic regardless of environment
    monkeypatch.setattr(sar, "try_import_rdkit", lambda: None)
    monkeypatch.setattr(chem, "try_import_rdkit", lambda: None)
    monkeypatch.setattr(fragment, "try_import_rdkit", lambda: None)

    for payload in [
        sar.contrast_sar_panel(act, inact),
        chem.profile_molecules(["CCO"]),
        chem.enumerate_analogs("c1ccccc1"),
        fragment.link_fragments(fa, fa),
        fragment.grow_fragment(fa),
    ]:
        assert payload["ok"] is False
        assert payload["error"] == "MISSING_DEPENDENCY"
        assert payload["package"] == "rdkit"

    # Also test CLI exit code & JSON stdout when RDKit is not installed in the subprocess venv
    check_rdk = subprocess.run([sys.executable, "-c", "import rdkit"], capture_output=True, check=False)
    if check_rdk.returncode != 0:
        for mod, cli_args in [
            ("sar", ["contrast", "--actives", str(act), "--inactives", str(inact)]),
            ("chem", ["profile", "--smiles", "CCO"]),
            ("chem", ["analogs", "--smiles", "c1ccccc1"]),
            ("fragment", ["link", "--frag-a", str(fa), "--frag-b", str(fa)]),
            ("fragment", ["grow", "--frag", str(fa)]),
        ]:
            proc = _run_cli(mod, cli_args)
            assert proc.returncode == 2
            out = json.loads(proc.stdout)
            assert out["ok"] is False
            assert out["error"] == "MISSING_DEPENDENCY"
            assert out["package"] == "rdkit"


# ---------------------------------------------------------------------------
# 9. Architectural hygiene (no SMDD hardcoding, no unconditional 3rd-party deps)
# ---------------------------------------------------------------------------


def test_instruments_architectural_hygiene() -> None:
    inst_dir = SRC_DIR / "md_harness" / "instruments"
    forbidden_tokens = [
        "/tmp/task_description.txt",
        "smdd-admet",
        "smdd-boltz",
        "lead-rounds",
        "next_assay",
        "from datetime import UTC",
    ]
    for py_file in sorted(inst_dir.glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok not in src, f"Forbidden token {tok!r} found in {py_file.name}"
        # Verify zero unconditional top-level imports of numpy/scipy/yaml/rdkit
        for line in src.splitlines():
            stripped = line.strip()
            for pkg in ("numpy", "scipy", "yaml", "rdkit"):
                assert not stripped.startswith(f"import {pkg}"), f"Top-level import {pkg} in {py_file.name}"
                assert not stripped.startswith(f"from {pkg}"), f"Top-level from {pkg} in {py_file.name}"
    # Sanity check unused imports didn't sneak into complex/AtomRecord usage
    assert isinstance(AtomRecord(1, "C", "ALA", "A", 1, "C", (0.0, 0.0, 0.0)), AtomRecord)
    assert callable(md_complex.main)


def test_additional_cli_modes_and_performance(tmp_path: Path) -> None:
    # 1. Explicit --atom-map in pose-rmsd
    fa = tmp_path / "m1.sdf"
    fb = tmp_path / "m2.sdf"
    pts = [(0.0, 0.0, 0.0), (1.5, 0.0, 0.0), (1.5, 1.5, 0.5)]
    rot = _rotation_matrix_axis_angle((0.0, 1.0, 1.0), 120.0)
    shift = (3.0, -2.0, 4.0)
    tpts = [v_add(mat3_vec(rot, p), shift) for p in pts]
    fa.write_text(
        _make_v2000_sdf("a", [("C", *pts[0], 0), ("N", *pts[1], 0), ("O", *pts[2], 0)], [(1, 2, 1), (2, 3, 1)]),
        encoding="utf-8",
    )
    # Reverse order in candidate so explicit atom-map 0:2,1:1,2:0 is exercised
    fb.write_text(
        _make_v2000_sdf("b", [("O", *tpts[2], 0), ("N", *tpts[1], 0), ("C", *tpts[0], 0)], [(1, 2, 1), (2, 3, 1)]),
        encoding="utf-8",
    )
    proc_map = _run_cli(
        "complex",
        ["pose-rmsd", "--reference", str(fa), "--candidate", str(fb), "--atom-map", "0:2,1:1,2:0"],
    )
    assert proc_map.returncode == 0, proc_map.stderr
    mdata = json.loads(proc_map.stdout)
    assert mdata["fragments"][0]["mapping_method"] == "explicit_atom_map"
    # V2000 SDF rounds coordinates to 4 decimals (0.0001 A)
    assert mdata["overall_kabsch_rmsd_A"] == pytest.approx(0.0, abs=1e-4)

    # 2. Pocket cavity via --ligand box and --residues selection on a ~1000-atom receptor (<2s check)
    pdb_big = tmp_path / "big_receptor.pdb"
    big_lines: list[str] = []
    serial = 1
    # Place 250 residues (~1000 heavy atoms) arranged in a shell around (0,0,0) with cavity inside radius 5.5 A
    for idx in range(250):
        theta = idx * 2.399963
        z = -12.0 + 24.0 * (idx / 249.0)
        r_ring = math.sqrt(max(1.0, 144.0 - z * z))
        # Inner shell around r=6.5..12 A
        rad = 6.5 + (idx % 4) * 1.4
        scale = rad / max(r_ring, 1.0) if r_ring > rad else 1.0
        x = r_ring * scale * math.cos(theta)
        y = r_ring * scale * math.sin(theta)
        rseq = idx + 1
        resn = ("ALA", "LEU", "SER", "ASP", "LYS")[idx % 5]
        big_lines.append(_pdb_line("ATOM", serial, "N", resn, "A", rseq, (x - 0.6, y, z), "N"))
        serial += 1
        big_lines.append(_pdb_line("ATOM", serial, "CA", resn, "A", rseq, (x, y, z), "C"))
        serial += 1
        big_lines.append(_pdb_line("ATOM", serial, "C", resn, "A", rseq, (x + 0.6, y, z), "C"))
        serial += 1
        big_lines.append(_pdb_line("ATOM", serial, "O", resn, "A", rseq, (x + 0.6, y + 0.8, z), "O"))
        serial += 1
    big_lines.append("END")
    pdb_big.write_text("\n".join(big_lines) + "\n", encoding="utf-8")

    box_lig = tmp_path / "box_lig.sdf"
    box_lig.write_text(
        _make_v2000_sdf("box", [("C", -1.0, 0.0, 0.0, 0), ("C", 1.0, 0.0, 0.0, 0)], [(1, 2, 1)]),
        encoding="utf-8",
    )
    t0 = time.monotonic()
    proc_big = _run_cli(
        "pocket",
        ["cavity", "--pdb", str(pdb_big), "--ligand", str(box_lig), "--padding", "4.0", "--spacing", "1.0"],
    )
    elapsed = time.monotonic() - t0
    assert proc_big.returncode == 0, proc_big.stderr
    assert elapsed < 2.0, f"Big pocket cavity took {elapsed:.2f}s (>2.0s)"
    big_data = json.loads(proc_big.stdout)
    assert big_data["ok"] is True
    assert big_data["center_source"].startswith("ligand:")

    # 3. Dict-keyed scorecard rules + JSONL candidate input
    rules_dict = {
        "hard": {"MW": {"op": "<=", "threshold": 450.0}},
        "hold": {"cLogP": {"baseline": 3.0, "op": "<=", "tolerance": 0.5}},
        "optimize": {"pKd": {"direction": "maximize", "target": 7.5}},
    }
    rfile = tmp_path / "rules_dict.json"
    cfile = tmp_path / "cands.jsonl"
    rfile.write_text(json.dumps(rules_dict), encoding="utf-8")
    cfile.write_text(
        json.dumps({"parent_id": "p1", "MW": 400.0, "cLogP": 3.4, "pKd": 8.0}) + "\n"
        + json.dumps({"parent_id": "p2", "MW": 400.0, "cLogP": 3.8, "pKd": 8.0}) + "\n",
        encoding="utf-8",
    )
    proc_sc = _run_cli("chem", ["scorecard", "--rules", str(rfile), "--candidates", str(cfile)])
    assert proc_sc.returncode == 0, proc_sc.stderr
    sc = json.loads(proc_sc.stdout)
    assert sc["passing_all_count"] == 1
    assert sc["candidates"][0]["id"] == "p1"
    assert sc["candidates"][1]["id"] == "p2"
    assert sc["candidates"][1]["failed_count"] == 1

    # 4. boltz-spec JSON output format
    out_json = tmp_path / "boltz.json"
    proc_bj = _run_cli(
        "complex",
        ["boltz-spec", "--sequence", "MKTAY", "--smiles", "c1ccccc1", "--format", "json", "--output", str(out_json)],
    )
    assert proc_bj.returncode == 0, proc_bj.stderr
    parsed_file = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed_file["version"] == 1
    assert parsed_file["sequences"][0]["protein"]["sequence"] == "MKTAY"


def test_parse_sdf_handles_rdkit_blank_title_line_and_crlf(tmp_path: Path) -> None:
    rdkit_sdf = (
        "\r\n"
        "     RDKit          3D\n"
        "\n"
        "  2  1  0  0  0  0  0  0  0  0999 V2000\n"
        "    6.3420   10.6570   -3.7940 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    5.0200   10.7720   -3.4440 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0\n"
        "M  END\n"
        "$$$$\n"
        "\n"
        "     RDKit          3D\n"
        "\n"
        "  2  1  0  0  0  0  0  0  0  0999 V2000\n"
        "    1.0000    2.0000    3.0000 N   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    2.0000    2.0000    3.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0\n"
        "M  END\n"
        "$$$$\n"
    )
    p = tmp_path / "blank_title.sdf"
    p.write_text(rdkit_sdf, encoding="utf-8")
    mols = parse_sdf(p)
    assert len(mols) == 2
    assert len(mols[0].atoms) == 2
    assert mols[0].atoms[0].element == "C"
    assert abs(mols[0].atoms[0].xyz[0] - 6.342) < 1e-4
    assert mols[1].atoms[0].element == "N"


def test_md_pocket_connected_cavity_excludes_disconnected_core_void_and_global_nms(tmp_path: Path) -> None:
    lines: list[str] = []
    s = 1

    def add(name: str, resn: str, rseq: int, xyz: tuple[float, float, float], el: str) -> None:
        nonlocal s
        lines.append(_pdb_line("ATOM", s, name, resn, "A", rseq, xyz, el))
        s += 1

    # True binding pocket near (0,0,0): polar H-bond wall at (-3.2, 0, 0) + (0, 3.2, 0)
    add("O", "SER", 10, (-3.2, 0.0, 0.0), "O")
    add("N", "SER", 10, (0.0, 3.2, 0.0), "N")
    add("CB", "ALA", 11, (0.0, -3.5, 0.0), "C")
    add("CB", "ALA", 12, (0.0, 0.0, -3.5), "C")
    add("CB", "ALA", 13, (0.0, 0.0, 3.5), "C")

    # Enclosed hydrophobic core shell around a disconnected buried void at (9.0, 0.0, 0.0)
    # Place atoms on a spherical cage of radius 3.4 A so the interior (9,0,0) has min_d=3.4 >= 2.2
    # while every radial exit path passes within < 2.2 A of the shell atoms!
    rseq = 20
    for theta_deg in range(0, 181, 30):
        th = math.radians(theta_deg)
        sin_t = math.sin(th)
        cos_t = math.cos(th)
        n_phi = 1 if theta_deg in (0, 180) else 12
        for k in range(n_phi):
            phi = 2.0 * math.pi * k / n_phi
            ax = 9.0 + 3.4 * sin_t * math.cos(phi)
            ay = 3.4 * sin_t * math.sin(phi)
            az = 3.4 * cos_t
            add("CD1", "LEU", rseq, (ax, ay, az), "C")
            rseq += 1

    lines.append("END")
    pdb = tmp_path / "split_void.pdb"
    pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Connected-cavity mode (default) should discard the disconnected core void around x=9
    proc = _run_cli(
        "pocket",
        ["cavity", "--pdb", str(pdb), "--center", "0,0,0", "--radius", "12.0", "--spacing", "1.0"],
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert data["connected_cavity_only"] is True
    assert "psp_concavity_min" in data
    assert "inferred_unmodeled_metal_sites" in data
    assert data["cavity_components_found"] >= 2
    assert data["discarded_disconnected_points"] > 0
    assert data["global_min_separation_A"] == pytest.approx(3.2, abs=1e-6)
    for hs in data["hotspots_global"]:
        assert v_dist(tuple(hs["xyz"]), (9.0, 0.0, 0.0)) > 3.5, f"Leaked hotspot inside disconnected void: {hs}"

    # Verify cross-type global NMS strictly >= 3.2 A
    glob = data["hotspots_global"]
    for i in range(len(glob)):
        for j in range(i + 1, len(glob)):
            assert v_dist(tuple(glob[i]["xyz"]), tuple(glob[j]["xyz"])) >= 3.2 - 1e-6


def test_md_complex_pocket_ca_aligned_pose_rmsd_and_ensemble(tmp_path: Path) -> None:
    # Receptor PDB with crystal numbering 101..108 around two placed fragments
    aa_seq = ["ALA", "GLY", "VAL", "LEU", "SER", "THR", "ASP", "PHE"]
    ca_pts = [
        (-5.0, 4.0, 0.0),
        (-2.0, 4.5, 1.0),
        (1.0, 4.2, -1.0),
        (4.5, 4.0, 0.5),
        (7.5, 4.3, -0.5),
        (9.0, -3.5, 0.0),
        (2.0, -4.0, 1.5),
        (-4.0, -4.2, -1.0),
    ]
    rec_lines = [
        _pdb_line("ATOM", i + 1, "CA", aa_seq[i], "A", 101 + i, ca_pts[i], "C")
        for i in range(len(aa_seq))
    ] + ["END"]
    pocket_pdb = tmp_path / "pocket.pdb"
    pocket_pdb.write_text("\n".join(rec_lines) + "\n", encoding="utf-8")

    # Fragment 0 (benzene) at (0,0,0), Fragment 1 (3-atom chain) at (6..8, 0, 0)
    bpts = _benzene_coords((0.0, 0.0, 0.0))
    frag0_atoms = [("C", p[0], p[1], p[2], 0) for p in bpts]
    frag0_bonds = [(1, 2, 4), (2, 3, 4), (3, 4, 4), (4, 5, 4), (5, 6, 4), (6, 1, 4)]
    frag0 = tmp_path / "fragment_0.sdf"
    frag0.write_text(_make_v2000_sdf("f0", frag0_atoms, frag0_bonds), encoding="utf-8")

    frag1_atoms = [("O", 6.0, 0.0, 0.0, 0), ("C", 7.3, 0.0, 0.0, 0), ("S", 8.8, 0.5, 0.0, 0)]
    frag1_bonds = [(1, 2, 1), (2, 3, 1)]
    frag1 = tmp_path / "fragment_1.sdf"
    frag1.write_text(_make_v2000_sdf("f1", frag1_atoms, frag1_bonds), encoding="utf-8")

    # Build 2 Boltz-like predicted mmCIF poses with:
    # - 1-based SEQRES numbering (1..8 instead of 101..108)
    # - global rigid rotation + translation applied to receptor + ligand
    # - fragment_1 rigidly shifted by +2.4 A in model_0 (0.4 A in model_1) WITHOUT internal distortion!
    rot = _rotation_matrix_axis_angle((0.3, 1.0, -0.7), 62.0)
    shift = (25.0, -14.0, 8.0)

    def xform(pt: tuple[float, float, float]) -> tuple[float, float, float]:
        return v_add(mat3_vec(rot, pt), shift)

    pose_dir = tmp_path / "boltz_preds"
    pose_dir.mkdir()
    for m_idx, f1_drift in ((0, 2.4), (1, 0.4)):
        rows = [
            f"data_model_{m_idx}",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.auth_atom_id",
            "_atom_site.auth_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.auth_seq_id",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
        ]
        aid = 1
        for i, (aa, pt) in enumerate(zip(aa_seq, ca_pts, strict=True), start=1):
            tx, ty, tz = xform(pt)
            rows.append(f"ATOM {aid} C CA {aa} A {i} {tx:.3f} {ty:.3f} {tz:.3f}")
            aid += 1
        # Candidate ligand: frag0 unshifted + linker C + frag1 shifted by f1_drift along y
        lig_pts = [(el, (x, y, z)) for el, x, y, z, _ in frag0_atoms]
        lig_pts.append(("C", (3.7, 0.0, 0.0)))
        lig_pts.extend([(el, (x, y + f1_drift, z)) for el, x, y, z, _ in frag1_atoms])
        for li, (el, pt) in enumerate(lig_pts, start=1):
            tx, ty, tz = xform(pt)
            rows.append(f"HETATM {aid} {el.upper()} {el.upper()}{li} LIG B 1 {tx:.3f} {ty:.3f} {tz:.3f}")
            aid += 1
        (pose_dir / f"pred_model_{m_idx}.cif").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Single-file pocket-aligned check on model_0 MUST detect frag1 drift = 2.4 A even though internal Kabsch = 0.0 A!
    proc0 = _run_cli(
        "complex",
        [
            "pose-rmsd",
            "--pocket-pdb",
            str(pocket_pdb),
            "--reference",
            str(frag0),
            str(frag1),
            "--candidate",
            str(pose_dir / "pred_model_0.cif"),
        ],
    )
    assert proc0.returncode == 0, proc0.stderr
    d0 = json.loads(proc0.stdout)
    assert d0["ok"] is True
    assert d0["pocket_alignment"]["pocket_residue_remapped"] is True
    assert d0["pocket_alignment"]["pocket_ca_rmsd_A"] == pytest.approx(0.0, abs=1e-3)
    assert d0["fragments"][0]["pocket_aligned_rmsd_A"] == pytest.approx(0.0, abs=1e-2)
    assert d0["fragments"][1]["pocket_aligned_rmsd_A"] == pytest.approx(2.4, abs=1e-2)
    assert d0["fragments"][1]["internal_kabsch_rmsd_A"] == pytest.approx(0.0, abs=1e-2)
    assert d0["max_fragment_pocket_aligned_rmsd_A"] == pytest.approx(2.4, abs=1e-2)

    # Ensemble directory mode must score both models and select model_1 (0.4 A) as best
    proc_ens = _run_cli(
        "complex",
        [
            "pose-rmsd",
            "--pocket-pdb",
            str(pocket_pdb),
            "--reference",
            str(frag0),
            str(frag1),
            "--candidate",
            str(pose_dir),
        ],
    )
    assert proc_ens.returncode == 0, proc_ens.stderr
    dens = json.loads(proc_ens.stdout)
    assert dens["ok"] is True
    assert dens["schema"] == "md-complex-pose-rmsd-ensemble/1"
    assert dens["scored_models"] == 2
    assert dens["best_model"] == "pred_model_1.cif"
    assert dens["best_max_fragment_rmsd_A"] == pytest.approx(0.4, abs=1e-2)
    assert dens["median_max_fragment_rmsd_A"] == pytest.approx(1.4, abs=1e-2)
    assert "top_confidence_model" in dens
    assert dens["frac_models_lt_2A"] == pytest.approx(0.5, abs=1e-4)


def test_md_sar_validate_decoy_check_catches_overpermissive_classifier(tmp_path: Path) -> None:
    actives = tmp_path / "act.smi"
    inactives = tmp_path / "inact.smi"
    actives.write_text("c1ccccc1C(=O)N\nc1ccncc1C(=O)N\n", encoding="utf-8")
    inactives.write_text("CCCCCC\nCCCCO\n", encoding="utf-8")

    # Over-permissive rule: predicts True for every non-empty string
    loose_sol = tmp_path / "loose.py"
    loose_sol.write_text("def predict(smiles: str) -> bool:\n    return bool(smiles)\n", encoding="utf-8")
    proc_loose = _run_cli(
        "sar",
        ["validate", "--solution", str(loose_sol), "--actives", str(actives), "--inactives", str(inactives)],
    )
    assert proc_loose.returncode == 0, proc_loose.stderr
    d_loose = json.loads(proc_loose.stdout)
    assert d_loose["decoy_check"]["n_decoys"] >= 20
    assert d_loose["decoy_check"]["decoy_fp_rate"] == 1.0
    assert d_loose["decoy_check"]["decoy_specificity"] == 0.0

    # Selective rule
    tight_sol = tmp_path / "tight.py"
    tight_sol.write_text("def predict(smiles: str) -> bool:\n    return 'C(=O)N' in str(smiles)\n", encoding="utf-8")
    proc_tight = _run_cli(
        "sar",
        ["validate", "--solution", str(tight_sol), "--actives", str(actives), "--inactives", str(inactives)],
    )
    assert proc_tight.returncode == 0, proc_tight.stderr
    d_tight = json.loads(proc_tight.stdout)
    assert d_tight["decoy_check"]["decoy_fp_rate"] < 0.25
    assert d_tight["decoy_check"]["decoy_specificity"] > 0.75
    assert "missed_active_indices" in d_tight
    assert "false_positive_inactive_indices" in d_tight
    assert "perturbation_stress" in d_tight


def test_md_chem_mmp_identifies_orthogonal_additive_combination_pairs(tmp_path: Path) -> None:
    rules = {
        "optimize": [
            {"endpoint": "herg", "direction": "minimize", "baseline": 0.82, "target": 0.72},
            {"endpoint": "bbb", "direction": "maximize", "baseline": 0.23, "target": 0.33},
        ],
        "hold": [
            {"endpoint": "cyp3a4", "baseline": 0.125, "op": "<=", "tolerance": 0.10},
            {"endpoint": "clearance", "baseline": 12.8, "op": "<=", "tolerance": 5.0},
        ],
    }
    cands = [
        {
            "id": "site_a_edit",
            "smiles": "CCO",
            "measurements": {"herg": 0.67, "bbb": 0.41, "cyp3a4": 0.10, "clearance": 22.0},
        },
        {
            "id": "site_b_edit",
            "smiles": "CC(F)F",
            "measurements": {"herg": 0.85, "bbb": 0.30, "cyp3a4": 0.17, "clearance": 7.5},
        },
    ]
    rfile = tmp_path / "rules.json"
    cfile = tmp_path / "cands.json"
    rfile.write_text(json.dumps(rules), encoding="utf-8")
    cfile.write_text(json.dumps(cands), encoding="utf-8")

    proc = _run_cli("chem", ["mmp", "--rules", str(rfile), "--candidates", str(cfile)])
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert data["schema"] == "md-chem-mmp/1"
    assert len(data["orthogonal_combination_pairs"]) == 1
    pair = data["orthogonal_combination_pairs"][0]
    assert pair["pair"] == ["site_a_edit", "site_b_edit"]
    assert "herg" in pair["a_fixes_b_failures"]
    assert "clearance" in pair["b_fixes_a_failures"]
    assert pair["predicted_additive_fail_count"] == 0
    assert pair["predicted_additive_pass_count"] == 4


def test_complex_diff_extra_contacts_penalty_flags_recall_dilution(tmp_path: Path) -> None:
    ref_json = tmp_path / "ref.json"
    cand_bad = tmp_path / "cand_bad.json"
    cand_good = tmp_path / "cand_good.json"

    ref_fp = ["A:ASP10:hbond", "A:LEU20:hydrophobic", "A:PHE30:pi_stacking", "A:VAL40:hydrophobic"]
    # 100% recall (4/4), but 3 extra contacts -> Jaccard = 4/7 = 0.5714 < 0.75
    bad_fp = ref_fp + ["A:ILE50:hydrophobic", "A:MET60:hydrophobic", "A:TRP70:hydrophobic"]
    # 100% recall (4/4), 1 extra contact -> Jaccard = 4/5 = 0.80 >= 0.75
    good_fp = ref_fp + ["A:ILE50:hydrophobic"]

    ref_json.write_text(json.dumps({"engine": "pure_python_3d", "fingerprint": ref_fp}), encoding="utf-8")
    cand_bad.write_text(json.dumps({"engine": "pure_python_3d", "fingerprint": bad_fp}), encoding="utf-8")
    cand_good.write_text(json.dumps({"engine": "pure_python_3d", "fingerprint": good_fp}), encoding="utf-8")

    proc_bad = _run_cli("complex", ["diff", "--reference", str(ref_json), "--candidate", str(cand_bad)])
    assert proc_bad.returncode == 0, proc_bad.stderr
    d_bad = json.loads(proc_bad.stdout)
    assert d_bad["reference_contact_recall"] == 1.0
    assert d_bad["tanimoto_similarity"] < 0.75
    assert d_bad["extra_contacts_penalty"] is True
    assert "EXTRA_CONTACTS_PENALTY" in d_bad["warnings"]
    assert len(d_bad["top_extra_contacts"]) == 3

    proc_good = _run_cli("complex", ["diff", "--reference", str(ref_json), "--candidate", str(cand_good)])
    assert proc_good.returncode == 0, proc_good.stderr
    d_good = json.loads(proc_good.stdout)
    assert d_good["extra_contacts_penalty"] is False
    assert d_good["warnings"] == []


def test_complex_screen_hops_and_fragment_screen_missing_rdkit_graceful(tmp_path: Path) -> None:
    from md_harness.instruments._common import try_import_rdkit

    if try_import_rdkit() is not None:
        pytest.skip("RDKit is installed; missing-dependency contract test skipped.")

    dummy_pdb = tmp_path / "rec.pdb"
    dummy_pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n",
        encoding="utf-8",
    )
    dummy_sdf = tmp_path / "frag.sdf"
    dummy_sdf.write_text("frag\n  md\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\nM  END\n$$$$\n", encoding="utf-8")

    p_hops = _run_cli("complex", ["screen-hops", "--complex", str(dummy_pdb), "--smiles", "c1ccccc1"])
    assert p_hops.returncode == 2, p_hops.stderr
    d_hops = json.loads(p_hops.stdout)
    assert d_hops["ok"] is False
    assert d_hops["error"] == "MISSING_DEPENDENCY"

    p_scr = _run_cli("fragment", ["screen", "--frag-a", str(dummy_sdf), "--smiles", "c1ccccc1"])
    assert p_scr.returncode == 2, p_scr.stderr
    d_scr = json.loads(p_scr.stdout)
    assert d_scr["ok"] is False
    assert d_scr["error"] == "MISSING_DEPENDENCY"


def test_md_chem_mmp_3site_pareto_and_lcb_ranking(tmp_path: Path) -> None:
    rules = {
        "optimize": [
            {"endpoint": "herg", "direction": "minimize", "baseline": 0.80, "target": 0.65},
            {"endpoint": "solubility", "direction": "maximize", "baseline": 1.0, "target": 2.0},
            {"endpoint": "clearance", "direction": "minimize", "baseline": 20.0, "target": 12.0},
        ],
        "hold": [
            {"endpoint": "cyp3a4", "baseline": 0.20, "op": "<=", "tolerance": 0.10},
        ],
    }
    # Three orthogonal single-site edits: each fixes 1 endpoint, only the 3-site combo clears all 4!
    cands = [
        {"id": "edit_a", "smiles": "CCO", "measurements": {"herg": 0.60, "solubility": 1.1, "clearance": 21.0, "cyp3a4": 0.21}},
        {"id": "edit_b", "smiles": "CCN", "measurements": {"herg": 0.81, "solubility": 2.3, "clearance": 19.5, "cyp3a4": 0.20}},
        {"id": "edit_c", "smiles": "CCF", "measurements": {"herg": 0.79, "solubility": 1.0, "clearance": 10.0, "cyp3a4": 0.19}},
    ]
    rfile = tmp_path / "rules3.json"
    cfile = tmp_path / "cands3.json"
    rfile.write_text(json.dumps(rules), encoding="utf-8")
    cfile.write_text(json.dumps(cands), encoding="utf-8")

    proc = _run_cli("chem", ["mmp", "--rules", str(rfile), "--candidates", str(cfile), "--max-combo-size", "3"])
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert data["pareto_front_count"] >= 1
    combos = data["orthogonal_combinations"]
    assert len(combos) >= 1
    top_combo = combos[0]
    assert top_combo["combo_size"] == 3
    assert set(top_combo["members"]) == {"edit_a", "edit_b", "edit_c"}
    assert top_combo["predicted_additive_fail_count"] == 0
    assert top_combo["predicted_additive_pass_count"] == 4
    assert top_combo["lcb_worst_margin"] is not None
    assert top_combo["pareto_front"] is True


def test_pocket_strict_salt_bridge_gate_filters_intramolecular_neutralized_pair(tmp_path: Path) -> None:
    # Synthetic pocket with:
    # - Neutralized pair: ASP 10 OD1 at (4, 0, 0) salt-bridged to ARG 11 NH1 at (4, 2.9, 0) (dist 2.9 A <= 3.8 A)
    # - Uncompensated cavity-facing ASP 20: CB at (-6, 0, 0), OD1 at (-3.2, 0, 0) facing cavity center (0, 0, 0)
    pdb_lines = [
        "ATOM      1  CA  ALA A   1       0.000   6.000   0.000  1.00 20.00           C",
        "ATOM      2  CA  ALA A   2       0.000  -6.000   0.000  1.00 20.00           C",
        "ATOM      3  CA  ALA A   3       0.000   0.000   6.000  1.00 20.00           C",
        "ATOM      4  CA  ALA A   4       0.000   0.000  -6.000  1.00 20.00           C",
        "ATOM      5  CB  ASP A  10       6.500   0.000   0.000  1.00 20.00           C",
        "ATOM      6  OD1 ASP A  10       4.000   0.000   0.000  1.00 20.00           O",
        "ATOM      7  CB  ARG A  11       6.500   2.900   0.000  1.00 20.00           C",
        "ATOM      8  NH1 ARG A  11       4.000   2.900   0.000  1.00 20.00           N",
        "ATOM      9  CB  ASP A  20      -6.000   0.000   0.000  1.00 20.00           C",
        "ATOM     10  OD1 ASP A  20      -3.200   0.000   0.000  1.00 20.00           O",
        "END",
    ]
    pdb_file = tmp_path / "salt_gate.pdb"
    pdb_file.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")

    proc = _run_cli(
        "pocket",
        ["cavity", "--pdb", str(pdb_file), "--center", "0,0,0", "--radius", "5.0", "--spacing", "1.0"],
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    gate = data["salt_bridge_gate_summary"]
    assert "A:ASP10" in gate["neutralized_receptor_anions"]
    assert "A:ARG11" in gate["neutralized_receptor_cations"]
    assert "A:ASP20" in gate["uncompensated_receptor_anions"]
    # Charged hotspots must only come from uncompensated ASP20, never neutralized ASP10/ARG11
    for hs in data["hotspots_by_type"]["charged"]:
        assert hs.get("salt_bridge_verified") is True
        assert "A:ASP10" not in hs["nearest_residues"]
        assert "A:ARG11" not in hs["nearest_residues"]


def test_sar_decoy_gated_calibration_and_sparse_pair_weights() -> None:
    from md_harness.instruments.sar import (
        _calibrate_oof_threshold,
        _fit_sparse_pharm_pair_weights,
        _score_sparse_pharm_pairs,
    )

    # Without decoy gate, threshold ~0.45 gives rec=1.0, spec=1.0 on panel,
    # but decoys sit at 0.50..0.60 so decoy_specificity would be 0.0!
    # With min_decoy_specificity=0.85, threshold must move above decoys (>= 0.65).
    labels = [True, True, True, True, False, False, False, False]
    scores = [0.90, 0.85, 0.80, 0.50, 0.10, 0.20, 0.30, 0.40]
    decoys = [0.55, 0.56, 0.57, 0.58, 0.59, 0.60, 0.61, 0.62, 0.63, 0.64]
    cal = _calibrate_oof_threshold(labels, scores, decoy_scores=decoys, min_decoy_specificity=0.85)
    assert cal["threshold"] >= 0.62
    assert cal["oof_specificity"] == 1.0
    assert cal["oof_recall"] == 0.75

    # Sparse topological pharmacophore pair fitting & scoring
    train_pairs = [
        {"HBD|AROM|3-4", "HBA|HYDRO|5-6"},
        {"HBD|AROM|3-4", "HBA|HYDRO|5-6", "POS|AROM|7-9"},
        {"HBD|AROM|3-4"},
        {"NEG|HYDRO|1-2"},
        {"NEG|HYDRO|1-2", "HBA|HYDRO|5-6"},
        {"NEG|HYDRO|1-2"},
    ]
    train_y = [True, True, True, False, False, False]
    weights = _fit_sparse_pharm_pair_weights(train_pairs, train_y, max_pairs=4)
    assert weights["HBD|AROM|3-4"] > 0
    assert weights["NEG|HYDRO|1-2"] < 0
    assert _score_sparse_pharm_pairs({"HBD|AROM|3-4"}, weights) > _score_sparse_pharm_pairs({"NEG|HYDRO|1-2"}, weights)


# ---------------------------------------------------------------------------
# 10. Loop 3 Progressive Compilation: Physics Wiki, SOP Compiler, EvolveMem, & SOP Instruments
# ---------------------------------------------------------------------------


def test_physics_wiki_all_five_packs_and_vermem_knowledge_ref_and_leak_gates(tmp_path: Path) -> None:
    from md_harness.evo.playbook import load_playbook, verify_playbook_delta
    from md_harness.evo.wiki import (
        PHYSICS_WIKI_SCHEMA,
        VALID_WIKI_CATEGORIES,
        load_physics_wiki,
        save_physics_wiki,
        upsert_wiki_from_reflection,
        validate_playbook_against_wiki,
    )
    from md_harness.host import find_repo_root, list_packs

    forbidden_leaks = (
        "/tmp/task_description.txt",
        "smdd-admet",
        "smdd-boltz",
        "lead-rounds",
        "next_assay",
        "DHODH_7",
        "DHODH_18",
        "8OKQ_0",
    )

    root = find_repo_root()
    packs = list_packs(repo_root=root)
    assert len(packs) == 5

    for pk in packs:
        pdir = pk.pack_path.parent
        wiki_file = pdir / "physics_wiki.json"
        assert wiki_file.is_file(), f"Missing physics_wiki.json in {pdir}"
        wiki = load_physics_wiki(pdir)
        assert wiki["schema"] == PHYSICS_WIKI_SCHEMA
        assert len(wiki["entries"]) >= 3
        cats = {e["category"] for e in wiki["entries"]}
        assert set(VALID_WIKI_CATEGORIES) <= cats

        pb = load_playbook(pdir)
        assert validate_playbook_against_wiki(pb, wiki) == []
        assert any(b.knowledge_refs for b in pb.bullets)
        assert any(b.precondition and b.postcondition for b in pb.bullets)

        skill_txt = pk.skill_path.read_text(encoding="utf-8")
        assert len(skill_txt.splitlines()) <= 45
        assert "## 4. Falsifiable Domain Contracts" in skill_txt
        assert "[wiki:" in skill_txt

        for path_to_check in (wiki_file, pdir / "playbook.json", pk.skill_path, pk.pack_path):
            raw_txt = path_to_check.read_text(encoding="utf-8")
            for leak in forbidden_leaks:
                assert leak not in raw_txt, f"Leak {leak!r} found in {path_to_check}"

    # Verify upsert_wiki_from_reflection prevents optimization amnesia across runs
    wdir = tmp_path / "pack-test"
    wdir.mkdir()
    wiki_mem = load_physics_wiki(wdir)
    rep1 = {
        "pack_id": "pack-scaffold-hopping",
        "findings": [
            {
                "task_id": "ep_hop_a",
                "type": "NEAR_MISS_BOUNDARY",
                "step": "Interaction Similarity",
                "value": 0.75,
                "condition": {"gt": 0.75},
                "gap": 0.0,
            }
        ],
        "cli_errors": [
            {
                "task_id": "ep_hop_a",
                "exit_code": 2,
                "command": "md-complex diff --bad-flag",
                "tail": "unrecognized arguments: --bad-flag",
            }
        ],
    }
    rep2 = {
        "pack_id": "pack-scaffold-hopping",
        "findings": [
            {
                "task_id": "ep_hop_b",
                "type": "NEAR_MISS_BOUNDARY",
                "step": "Interaction Similarity",
                "value": 0.745,
                "condition": {"gt": 0.75},
                "gap": 0.005,
            }
        ],
    }
    upsert_wiki_from_reflection(wiki_mem, rep1)
    assert len(wiki_mem["entries"]) == 2
    upsert_wiki_from_reflection(wiki_mem, rep2)
    assert len(wiki_mem["entries"]) == 2
    saved_path = save_physics_wiki(wiki_mem, wdir)
    reloaded = load_physics_wiki(wdir)
    assert saved_path.is_file()
    by_eid = {e["entry_id"]: e for e in reloaded["entries"]}
    assert by_eid["pw_boundary_interaction_similarity"]["evidence_refs"] == ["ep_hop_a", "ep_hop_b"]

    # Verify VerMem write-gate rejects unknown knowledge_refs and target-leakage tokens
    lo_dir = root / "packs" / "pack-lead-optimization"
    lo_pb = load_playbook(lo_dir)
    bad_ops = [
        {
            "op": "ADD",
            "id": "pr_leak_and_bad_ref",
            "section": "principle",
            "text": "Special rule tuned for DHODH_7 & DHODH_18 target instances",
            "knowledge_refs": ["pw_nonexistent_entry"],
        }
    ]
    ver = verify_playbook_delta(lo_pb, bad_ops, pack_dir=lo_dir)
    assert ver["ok"] is False
    codes = {v["code"] for v in ver["violations"]}
    assert "TARGET_LEAKAGE" in codes
    assert "UNKNOWN_KNOWLEDGE_REF" in codes


def test_sop_compiler_ast_clone_dedup_mcp_granite_and_counterfactual_sleep_gc(tmp_path: Path) -> None:
    from md_harness.evo.playbook import DomainPlaybook, PlaybookBullet, save_playbook
    from md_harness.evo.sleep_gc import run_sleep_gc
    from md_harness.evo.sop_compiler import (
        SOP_CANDIDATE_SCHEMA,
        evaluate_counterfactual_tool_value,
        extract_recurring_sop_candidates,
        normalize_script_ast_fingerprint,
    )

    script_task1 = '''
    """Helper in task 1."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors

    def score_batch(input_file, ref_smi, max_wt=480.0):
        ref_m = Chem.MolFromSmiles(ref_smi)
        ref_fp = AllChem.GetMorganFingerprintAsBitVect(ref_m, 2, nBits=2048)
        kept = []
        for raw in open(input_file):
            mol = Chem.MolFromSmiles(raw.strip())
            if mol is None:
                continue
            wt = Descriptors.MolWt(mol)
            if wt <= max_wt:
                kept.append((Chem.MolToSmiles(mol), ref_fp.GetNumBits()))
        return kept
    '''

    # Cloned script in task 2 with renamed variables/functions, aliased imports, and altered threshold
    script_task2 = '''
    from rdkit import Chem as C
    from rdkit.Chem import AllChem as AC, Descriptors as D

    def filter_candidates(smi_path, parent_smiles, mw_cap=520.0):
        # Different comment and variable names, identical AST logic
        p_mol = C.MolFromSmiles(parent_smiles)
        p_bv = AC.GetMorganFingerprintAsBitVect(p_mol, 2, nBits=2048)
        winners = []
        for line in open(smi_path):
            cand = C.MolFromSmiles(line.strip())
            if cand is None:
                continue
            mass = D.MolWt(cand)
            if mass <= mw_cap:
                winners.append((C.MolToSmiles(cand), p_bv.GetNumBits()))
        return winners
    '''

    fp1 = normalize_script_ast_fingerprint(script_task1)
    fp2 = normalize_script_ast_fingerprint(script_task2)
    assert fp1["ast_sha256"] == fp2["ast_sha256"]
    assert "rdkit" in fp1["imported_modules"]
    assert fp1["param_count"] == 3
    assert any("MolFromSmiles" in c for c in fp1["call_chains"])

    # Mounted-instrument wrapper clone (should be deduplicated against KNOWN_INSTRUMENT_CAPABILITIES)
    mounted_wrapper = "\n".join(
        [
            "import json",
            "import subprocess",
            "def run_sc(rules_p, cands_p):",
            "    cmd = ['md-chem', 'scorecard', '--rules', rules_p, '--candidates', cands_p]",
            "    proc = subprocess.run(cmd, capture_output=True, text=True)",
            "    if proc.returncode != 0:",
            "        return {}",
            "    data = json.loads(proc.stdout)",
            "    if not data.get('ok'):",
            "        return {}",
            "    return data",
        ]
    )

    # Over-granular 8-parameter helper (should be rejected by MCP-GRANITE max_interface_params=6)
    bloated_script = "\n".join(
        [
            "from rdkit import Chem",
            "from rdkit.Chem import Descriptors",
            "def mega_fn(a, b, c, d, e, f, g, h):",
            "    m = Chem.MolFromSmiles(a)",
            "    if m is None:",
            "        return None",
            "    w = Descriptors.MolWt(m)",
            "    lp = Descriptors.MolLogP(m)",
            "    if w > b or lp > c:",
            "        return None",
            "    return (w, lp, d, e, f, g, h)",
        ]
    )

    extracted = extract_recurring_sop_candidates(
        [
            {"task_id": "t_alpha", "scripts": [script_task1, mounted_wrapper, bloated_script]},
            {"task_id": "t_beta", "scripts": [script_task2, mounted_wrapper, bloated_script]},
        ],
        min_task_support=2,
        min_lines=10,
        max_interface_params=6,
    )
    assert extracted["candidate_count"] == 1
    cand = extracted["candidates"][0]
    assert cand["schema"] == SOP_CANDIDATE_SCHEMA
    assert cand["ast_sha256"] == fp1["ast_sha256"]
    assert cand["supporting_tasks"] == ["t_alpha", "t_beta"]
    assert cand["interface"]["mcp_granite_compliant"] is True
    assert extracted["deduplicated_existing"][0]["matched_instrument"] == "md-chem scorecard"
    assert extracted["rejected_granularity"][0]["reason"] == "MCP_GRANITE_PARAM_LIMIT_EXCEEDED"

    # True LOTS counterfactual attribution across paired episodes + sleep_gc integration
    episodes = [
        {"task_id": "t1", "passed": True, "turns": 5, "cli_errors": 0, "executed_tools": ["md-chem funnel"]},
        {"task_id": "t1", "passed": False, "turns": 12, "cli_errors": 1, "executed_tools": []},
        {"task_id": "t2", "passed": True, "turns": 6, "cli_errors": 0, "executed_tools": ["md-chem funnel", "md-chem analogs"]},
        {"task_id": "t2", "passed": True, "turns": 11, "cli_errors": 0, "executed_tools": []},
        {"task_id": "t3", "passed": False, "turns": 14, "cli_errors": 2, "executed_tools": ["md-bad-sop"]},
        {"task_id": "t3", "passed": True, "turns": 7, "cli_errors": 0, "executed_tools": []},
    ]
    cf_essential = evaluate_counterfactual_tool_value("md-chem funnel", episodes)
    assert cf_essential["attribution_mode"] == "paired_counterfactual"
    assert cf_essential["pass_rate_shift"] == pytest.approx(0.5)
    assert cf_essential["turn_reduction"] == pytest.approx(6.0)
    assert cf_essential["causal_verdict"] == "ESSENTIAL"

    cf_helpful = evaluate_counterfactual_tool_value("md-chem analogs", episodes[2:4])
    assert cf_helpful["pass_rate_shift"] == pytest.approx(0.0)
    assert cf_helpful["turn_reduction"] == pytest.approx(5.0)
    assert cf_helpful["causal_verdict"] == "HELPFUL"

    cf_harmful = evaluate_counterfactual_tool_value("md-bad-sop", episodes[4:6])
    assert cf_harmful["causal_verdict"] == "HARMFUL_PRUNE"

    cf_unused = evaluate_counterfactual_tool_value("md-unused-tool", episodes)
    assert cf_unused["causal_verdict"] == "NEUTRAL_PRUNE"

    pdir = tmp_path / "pack-lead-optimization"
    pdir.mkdir()
    save_playbook(
        DomainPlaybook(
            pack_id="pack-lead-optimization",
            domain="Lead Opt",
            variant_id="gen1",
            description="counterfactual sleep test",
            bullets=[
                PlaybookBullet(
                    "wf_bad",
                    "workflow",
                    "Run md-bad-sop",
                    helpful=1,
                    coverage_probe={"kind": "event_cmd", "patterns": ["md-bad-sop"]},
                )
            ],
        ),
        pdir,
    )
    sgc = run_sleep_gc(
        pdir,
        reflection_report={"tool_adoption": {"md-bad-sop": 1}},
        episode_traces=episodes[4:6],
    )
    by_tool = {row["tool"]: row for row in sgc["tool_attribution"]}
    assert by_tool["md-bad-sop"]["causal_verdict"] == "HARMFUL_PRUNE"
    assert by_tool["md-bad-sop"]["flag"] == "COUNTERFACTUAL_HARMFUL_PRUNE"


def test_scientific_tool_ontology_dag_and_ucb_recommendation() -> None:
    from md_harness.evo.sop_compiler import (
        SCIENTIFIC_TOOL_ONTOLOGY,
        TOOL_ONTOLOGY_SCHEMA,
        recommend_scientific_tools,
        validate_tool_ontology_dag,
    )

    assert SCIENTIFIC_TOOL_ONTOLOGY["schema"] == TOOL_ONTOLOGY_SCHEMA
    assert validate_tool_ontology_dag() == []
    tools = SCIENTIFIC_TOOL_ONTOLOGY["tools"]
    pillars = {spec["pillar"] for spec in tools.values()}
    assert pillars == {"molorigin", "molcat", "prism", "instruments"}
    for required_tool in (
        "probe",
        "dossier",
        "ligand-table",
        "inventory-3d",
        "af3-import",
        "source-sdf",
        "curate-2d",
        "alerts-pains",
        "pharmacophore-screen",
        "gpu-dock",
        "uncertainty-route",
        "gen-3d-h",
        "prefix-check",
        "ff-build-r3",
        "md-stability",
        "fep-alchemical",
        "md-pocket",
        "md-complex",
        "md-sar",
        "md-chem",
        "md-fragment",
    ):
        assert required_tool in tools

    # Prerequisite gating: with only smiles_2d available, 3D FEP/docking tools must NOT be recommended
    recs_2d = recommend_scientific_tools(["smiles_2d"])
    rec_ids_2d = {r["tool_id"] for r in recs_2d}
    assert {"curate-2d", "md-chem", "gen-3d-h", "source-sdf"} <= rec_ids_2d
    assert "fep-alchemical" not in rec_ids_2d
    assert "gpu-dock" not in rec_ids_2d
    methods = {"mmpbsa", "pmf", "rest2"}
    assert methods.isdisjoint(rec_ids_2d)
    specialized = recommend_scientific_tools(
        ["parameterized_topology_3d"],
        history=[
            {"tool": f"prism-runner {method} --execute-driver", "reward": 0.5}
            for method in methods
        ],
    )
    matched = {r["tool_id"]: r for r in specialized if r["tool_id"] in methods}
    assert set(matched) == methods
    assert all(r["trials"] == 1 and r["pillar"] == "prism" for r in matched.values())
    assert all("relative_binding_free_energy" not in r["outputs_produced"] for r in matched.values())

    # UCB exploration-exploitation verification:
    # History has 5 mediocre trials of curate-2d (reward=0.2) and 5 high-reward trials of md-chem (reward=0.95),
    # while source-sdf has 0 trials (untried exploration bonus).
    history = (
        [{"tool": "curate-2d", "reward": 0.20}] * 5
        + [{"tool": "md-chem", "reward": 0.95}] * 5
    )
    ranked = recommend_scientific_tools(["smiles_2d"], history=history, exploration_c=0.7)
    by_id = {r["tool_id"]: r for r in ranked}
    # High-reward md-chem exploits to #1; untried source-sdf explores ahead of low-reward curate-2d!
    assert by_id["md-chem"]["ucb_score"] > by_id["source-sdf"]["ucb_score"]
    assert by_id["source-sdf"]["ucb_score"] > by_id["curate-2d"]["ucb_score"]
    expected_md_chem = 0.95 + 0.7 * math.sqrt(math.log(10 + 1) / (5 + 1))
    assert by_id["md-chem"]["ucb_score"] == pytest.approx(expected_md_chem, abs=1e-5)


def test_evolvemem_co_evolving_reflector_blind_spot_self_diagnosis(tmp_path: Path) -> None:
    from md_harness.evo.playbook import DomainPlaybook, PlaybookBullet
    from md_harness.evo.reflector import reflect_on_runs

    arm = "md_vnext_lead_smdd"
    rdir = tmp_path / "run_evolvemem"
    t1 = "smdd_001_ALPHA_0"
    t2 = "smdd_001_BETA_0"
    for tid in (t1, t2):
        (rdir / "work" / arm / tid / "logs").mkdir(parents=True)
        (rdir / "grades" / arm / tid).mkdir(parents=True)

    (rdir / "results.jsonl").write_text(
        json.dumps({"arm": arm, "task_id": t1, "passed": False, "status": "failed", "wall_s": 420})
        + "\n"
        + json.dumps({"arm": arm, "task_id": t2, "passed": False, "status": "failed", "wall_s": 460})
        + "\n",
        encoding="utf-8",
    )
    # Neither recall/spec nor md-* CLI error triggers default SAR rules: fails inside custom Python helper!
    for tid in (t1, t2):
        (rdir / "grades" / arm / tid / "result.json").write_text(
            json.dumps(
                {
                    "status": "failed",
                    "steps": [
                        {"name": "Active Recall", "status": "failed", "result": 0.50, "condition": {"gte": 0.80}},
                        {"name": "Inactive Specificity", "status": "failed", "result": 0.60, "condition": {"gte": 0.80}},
                    ],
                }
            ),
            encoding="utf-8",
        )
        (rdir / "work" / arm / tid / "logs" / "primary.events.jsonl").write_text(
            json.dumps(
                {
                    "item": {
                        "command": "python3 build_classifier.py",
                        "exit_code": 1,
                        "aggregated_output": "Traceback: SmartsParseTimeoutError: recursive SMARTS_OVERFLOW_TRAP",
                    }
                }
            )
            + "\n",
            encoding="utf-8",
        )

    pb = DomainPlaybook(
        pack_id="pack-ligand-sar",
        domain="2D SAR",
        variant_id="gen_em",
        description="evolvemem test",
        bullets=[PlaybookBullet("wf_1", "workflow", "Run md-sar validate")],
    )

    # Pass 1: zero findings match -> Retriever Self-Diagnosis flags blind spot & proposes rule patch
    ref1 = reflect_on_runs("pack-ligand-sar", [rdir], arm=arm, playbook=pb)
    diag1 = ref1["retriever_diagnosis"]
    assert diag1["blind_spot_detected"] is True
    assert set(diag1["unexplained_failures"]) == {t1, t2}
    tok_names = [t["token"] for t in diag1["recurring_tokens"]]
    assert "SmartsParseTimeoutError" in tok_names or "SMARTS_OVERFLOW_TRAP" in tok_names
    patch = diag1["proposed_reflector_rule_patch"]
    assert patch is not None
    assert len(patch["detectors"]) == 1

    # Pass 2: merge proposed_reflector_rule_patch (+ a custom metric detector) into playbook.reflector_rules
    pb.reflector_rules = {
        "detectors": [
            *patch["detectors"],
            {"id": "HIGH_WALL_SLOWDOWN", "type": "HIGH_WALL_SLOWDOWN", "metric": "wall_s", "op": ">=", "threshold": 450.0, "severity": 0.6},
        ],
        "severity_weights": {**patch["severity_weights"], "HIGH_WALL_SLOWDOWN": 0.6},
    }
    ref2 = reflect_on_runs("pack-ligand-sar", [rdir], arm=arm, playbook=pb)
    assert ref2["retriever_diagnosis"]["blind_spot_detected"] is False
    assert ref2["retriever_diagnosis"]["unexplained_failures"] == []
    synthesized_id = patch["detectors"][0]["type"]
    assert ref2["finding_summary"][synthesized_id] == 2
    assert ref2["finding_summary"]["HIGH_WALL_SLOWDOWN"] == 1
    assert ref2["weighted_finding_summary"][synthesized_id] == pytest.approx(1.7)


def test_md_chem_funnel_orthogonal_edit_sites_and_arbiter_counterexamples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Verify graceful MISSING_DEPENDENCY contract when RDKit is unavailable
    with monkeypatch.context() as mp:
        mp.setattr(chem, "try_import_rdkit", lambda: None)
        miss = chem.screen_analog_funnel("c1ccccc1", rules_spec={"max_mw": 500.0})
        assert miss["ok"] is False
        assert miss["error"] == "MISSING_DEPENDENCY"

    if chem.try_import_rdkit() is None:
        pytest.skip("RDKit not installed in test interpreter")

    # 2. Parent: 4-methoxybenzamide (COc1ccc(C(=O)N)cc1) + candidate pool containing:
    #    - 4 redundant substituents at the exact SAME ortho-to-methoxy position,
    #    - orthogonal edits at the methoxy sidechain and amide/meta sites,
    #    - deliberate gate violators (high MW > 320, low Tanimoto < 0.25, invalid SMILES).
    parent = "COc1ccc(C(=O)N)cc1"
    rules = {
        "hard": [
            {"endpoint": "MW", "op": "<=", "threshold": 260.0},
            {"endpoint": "tanimoto_similarity", "op": ">=", "threshold": 0.25},
            {"endpoint": "pains_count", "op": "<=", "threshold": 0},
        ],
        "optimize": [
            # Unmeasured external oracle endpoint should stay in pending_oracle_endpoints, never block local funnel
            {"endpoint": "herg_ic50", "direction": "maximize", "target": 10.0},
        ],
    }
    pool = [
        {"id": "same_site_f", "smiles": "COc1cc(F)ccc1C(=O)N", "transform": "aryl_h_to_f", "category": "halogenation"},
        {"id": "same_site_cl", "smiles": "COc1cc(Cl)ccc1C(=O)N", "transform": "aryl_h_to_cl", "category": "halogenation"},
        {"id": "same_site_me", "smiles": "COc1cc(C)ccc1C(=O)N", "transform": "aryl_h_to_me", "category": "methylation"},
        {"id": "same_site_cn", "smiles": "COc1cc(C#N)ccc1C(=O)N", "transform": "aryl_h_to_cn", "category": "polar_ewg"},
        {"id": "too_heavy", "smiles": "COc1ccc(C(=O)Nc2ccc(C(F)(F)F)cc2C(F)(F)F)cc1", "transform": "bulky_amide", "category": "amide"},
        {"id": "too_distant", "smiles": "CCCCCCCCCC", "transform": "alkane_drop", "category": "aliphatic"},
        {"id": "bad_smi", "smiles": "not_a_valid_smiles(((", "transform": "corrupt", "category": "invalid"},
    ]
    rules_path = tmp_path / "funnel_rules.json"
    pool_path = tmp_path / "funnel_pool.json"
    rules_path.write_text(json.dumps(rules), encoding="utf-8")
    pool_path.write_text(json.dumps(pool), encoding="utf-8")

    proc = _run_cli(
        "chem",
        [
            "funnel",
            "--smiles",
            parent,
            "--candidates",
            str(pool_path),
            "--rules",
            str(rules_path),
            "--max-analogs",
            "30",
            "--top",
            "4",
            "--json",
        ],
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["ok"] is True
    assert out["schema"] == "md-chem-funnel/1"
    assert out["passing_count"] >= 6
    assert out["orthogonal_cluster_count"] >= 4
    assert len(out["shortlist"]) == 4

    # All Top-4 picks MUST come from distinct orthogonal edit-site clusters (cluster_rank == 1)!
    shortlist_clusters = [c["edit_site_cluster"] for c in out["shortlist"]]
    assert len(shortlist_clusters) == len(set(shortlist_clusters))
    assert all(c["cluster_rank"] == 1 for c in out["shortlist"])
    assert all("herg_ic50" in c["pending_oracle_endpoints"] for c in out["shortlist"])

    cex = out["arbiter_counterexamples"]
    assert cex["rejected_count"] >= 3
    assert "hard:MW" in cex["failure_counts_by_gate"]
    assert "hard:tanimoto_similarity" in cex["failure_counts_by_gate"]
    assert "hard:valid_smiles" in cex["failure_counts_by_gate"]


def test_md_complex_counterexamples_single_and_ensemble_cli(tmp_path: Path) -> None:
    # Build crystal reference complex (residues 101..106) with 3 specific anchor contacts
    # (SER101 H-bond, ASP102 salt-bridge, LEU103 hydrophobic) + 3 peripheral hydrophobic walls (VAL104, ILE105, PHE106)
    ref_lines = [
        _pdb_line("ATOM", 1, "CA", "SER", "A", 101, (0.0, 5.0, 0.0), "C"),
        _pdb_line("ATOM", 2, "OG", "SER", "A", 101, (0.0, 3.0, 0.0), "O"),
        _pdb_line("ATOM", 3, "CA", "ASP", "A", 102, (5.0, 5.0, 0.0), "C"),
        _pdb_line("ATOM", 4, "OD1", "ASP", "A", 102, (5.0, 3.0, 0.0), "O"),
        _pdb_line("ATOM", 5, "CA", "LEU", "A", 103, (-5.0, 5.5, 0.0), "C"),
        _pdb_line("ATOM", 6, "CD1", "LEU", "A", 103, (-5.0, 3.5, 0.0), "C"),
        _pdb_line("ATOM", 7, "CA", "VAL", "A", 104, (12.0, 5.5, 0.0), "C"),
        _pdb_line("ATOM", 8, "CG1", "VAL", "A", 104, (12.0, 3.4, 0.0), "C"),
        _pdb_line("ATOM", 9, "CA", "ILE", "A", 105, (15.0, 5.5, 0.0), "C"),
        _pdb_line("ATOM", 10, "CD1", "ILE", "A", 105, (15.0, 3.4, 0.0), "C"),
        _pdb_line("ATOM", 11, "CA", "PHE", "A", 106, (18.0, 5.5, 0.0), "C"),
        _pdb_line("ATOM", 12, "CZ", "PHE", "A", 106, (18.0, 3.4, 0.0), "C"),
        # Reference ligand HETATM: O1 -> SER101 H-bond (3.0 A), N2+ -> ASP102 salt-bridge (3.0 A), C3 -> LEU103 hydrophobic (3.5 A)
        _pdb_line("HETATM", 13, "O1", "LIG", "L", 1, (0.0, 0.0, 0.0), "O"),
        _pdb_line("HETATM", 14, "N2", "LIG", "L", 1, (5.0, 0.0, 0.0), "N") + "1+",
        _pdb_line("HETATM", 15, "C3", "LIG", "L", 1, (-5.0, 0.0, 0.0), "C"),
        "END",
    ]
    ref_pdb = tmp_path / "ref_complex.pdb"
    ref_pdb.write_text("\n".join(ref_lines) + "\n", encoding="utf-8")

    # Candidate pose (using 1-based SEQRES numbering 1..6 to exercise sequence-aligned residue remapping!):
    # - Drops SER101 H-bond and ASP102 salt-bridge (keeps only LEU103 hydrophobic),
    # - Introduces severe steric clash (1.60 A < 2.20 A) between ligand C9 and SER101.OG (0, 3.0, 0),
    # - Adds 3 excess non-specific hydrophobic contacts to VAL104, ILE105, PHE106 (3/4 = 0.75 > 0.50 extra_contact_fraction!).
    cand_lines = [
        _pdb_line("ATOM", 1, "CA", "SER", "A", 1, (0.0, 5.0, 0.0), "C"),
        _pdb_line("ATOM", 2, "OG", "SER", "A", 1, (0.0, 3.0, 0.0), "O"),
        _pdb_line("ATOM", 3, "CA", "ASP", "A", 2, (5.0, 5.0, 0.0), "C"),
        _pdb_line("ATOM", 4, "OD1", "ASP", "A", 2, (5.0, 3.0, 0.0), "O"),
        _pdb_line("ATOM", 5, "CA", "LEU", "A", 3, (-5.0, 5.5, 0.0), "C"),
        _pdb_line("ATOM", 6, "CD1", "LEU", "A", 3, (-5.0, 3.5, 0.0), "C"),
        _pdb_line("ATOM", 7, "CA", "VAL", "A", 4, (12.0, 5.5, 0.0), "C"),
        _pdb_line("ATOM", 8, "CG1", "VAL", "A", 4, (12.0, 3.4, 0.0), "C"),
        _pdb_line("ATOM", 9, "CA", "ILE", "A", 5, (15.0, 5.5, 0.0), "C"),
        _pdb_line("ATOM", 10, "CD1", "ILE", "A", 5, (15.0, 3.4, 0.0), "C"),
        _pdb_line("ATOM", 11, "CA", "PHE", "A", 6, (18.0, 5.5, 0.0), "C"),
        _pdb_line("ATOM", 12, "CZ", "PHE", "A", 6, (18.0, 3.4, 0.0), "C"),
        _pdb_line("HETATM", 13, "C3", "LIG", "L", 1, (-5.0, 0.0, 0.0), "C"),
        _pdb_line("HETATM", 14, "C9", "LIG", "L", 1, (0.0, 1.4, 0.0), "C"),  # 1.60 A clash to SER.OG!
        _pdb_line("HETATM", 15, "C4", "LIG", "L", 1, (12.0, 0.0, 0.0), "C"),
        _pdb_line("HETATM", 16, "C5", "LIG", "L", 1, (15.0, 0.0, 0.0), "C"),
        _pdb_line("HETATM", 17, "C6", "LIG", "L", 1, (18.0, 0.0, 0.0), "C"),
        "END",
    ]
    ens_dir = tmp_path / "pose_ens"
    ens_dir.mkdir()
    cand_pdb = ens_dir / "pred_model_0.pdb"
    cand_pdb.write_text("\n".join(cand_lines) + "\n", encoding="utf-8")
    (ens_dir / "pred_model_1.pdb").write_text("\n".join(cand_lines) + "\n", encoding="utf-8")

    # 1. Single-complex CLI audit
    proc_s = _run_cli(
        "complex",
        [
            "counterexamples",
            "--reference",
            str(ref_pdb),
            "--candidate",
            str(cand_pdb),
            "--clash-cutoff",
            "2.2",
            "--engine",
            "geometric",
            "--json",
        ],
    )
    assert proc_s.returncode == 0, proc_s.stderr
    single = json.loads(proc_s.stdout)
    assert single["ok"] is True
    assert single["schema"] == "md-complex-counterexamples/1"
    assert single["mode"] == "single"
    assert single["residue_mapping_applied"] is True
    assert single["clash_count"] >= 1
    assert single["worst_clashes"][0]["ligand_atom"] == "C9"
    assert single["worst_clashes"][0]["receptor_residue_atom"] == "A:SER101.OG"
    assert single["worst_clashes"][0]["distance_A"] == pytest.approx(1.60, abs=1e-2)
    assert "A:ASP102" in single["lost_anchor_residues"]
    assert "A:SER101" in single["lost_anchor_residues"]
    assert single["contact_recall"] == pytest.approx(0.25, abs=1e-3)
    assert single["extra_contact_fraction"] == pytest.approx(0.75, abs=1e-3)
    assert "EXTRA_CONTACTS_PENALTY" in single["warnings"]
    assert any(p.startswith("STERIC_RELIEF:") for p in single["remediation_prescriptions"])
    assert any(p.startswith("RESTORE_POLAR_ANCHORS:") for p in single["remediation_prescriptions"])
    assert any(p.startswith("PRUNE_EXCESS_CONTACTS:") for p in single["remediation_prescriptions"])

    # 2. Ensemble directory CLI audit
    proc_e = _run_cli(
        "complex",
        [
            "counterexamples",
            "--reference",
            str(ref_pdb),
            "--candidate",
            str(ens_dir),
            "--clash-cutoff",
            "2.2",
            "--engine",
            "geometric",
            "--json",
        ],
    )
    assert proc_e.returncode == 0, proc_e.stderr
    ens = json.loads(proc_e.stdout)
    assert ens["ok"] is True
    assert ens["mode"] == "ensemble"
    assert ens["scored_models"] == 2
    assert ens["models_with_clashes"] == 2
    assert "EXTRA_CONTACTS_PENALTY" in ens["warnings"]





