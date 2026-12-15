"""Regression tests for PRISM physics quality upgrades and MolCat PRISM-feedback wiring."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
PRISM_PKG = REPO_ROOT / "prism"
if str(PRISM_PKG) not in sys.path:
    sys.path.insert(0, str(PRISM_PKG))
MOLCAT_SRC = REPO_ROOT / "molcat" / "src"
if str(MOLCAT_SRC) not in sys.path:
    sys.path.insert(0, str(MOLCAT_SRC))


def test_pocket_crystal_water_retention_filters_by_ligand_distance(tmp_path: Path) -> None:
    from prism.utils.cleaner.core import ProteinCleaner

    pdb_in = tmp_path / "in.pdb"
    pdb_out = tmp_path / "out.pdb"
    pdb_in.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
        "TER\n"
        "HETATM    2  O   HOH A 101       2.000   0.000   0.000  1.00 20.00           O\n"
        "HETATM    3  H1  HOH A 101       2.900   0.000   0.000  1.00 20.00           H\n"
        "HETATM    4  O   HOH A 102      25.000   0.000   0.000  1.00 20.00           O\n"
        "END\n",
        encoding="utf-8",
    )
    lig_coords = np.array([[1.0, 0.0, 0.0]])
    cleaner = ProteinCleaner(
        keep_crystal_water="pocket",
        ligand_coords=lig_coords,
        water_ligand_cutoff=8.0,
        verbose=False,
    )
    stats = cleaner.clean_pdb(str(pdb_in), str(pdb_out))
    out_txt = pdb_out.read_text(encoding="utf-8")
    assert stats["water_kept"] == 1
    assert stats["water_removed"] == 1
    assert "HOH A 101" in out_txt
    assert "H1  HOH A 101" in out_txt
    assert "HOH A 102" not in out_txt


def test_hybrid_topology_defaults_to_exact_charge_interpolation_and_real_dummy_masses() -> None:
    from prism.fep.core.hybrid_topology import HybridTopologyBuilder, LigandTopologyInput
    from prism.fep.core.mapping import Atom, AtomMapping

    a1 = Atom(name="C1", element="C", atom_type="ca", charge=-0.06, coord=np.array([0.0, 0.0, 0.0]), index=1)
    b1 = Atom(name="C1", element="C", atom_type="ca", charge=0.08, coord=np.array([0.0, 0.0, 0.0]), index=1)
    ha = Atom(name="H1", element="H", atom_type="ha", charge=0.14, coord=np.array([1.0, 0.0, 0.0]), index=2)
    clb = Atom(name="CL1", element="Cl", atom_type="cl", charge=-0.05, coord=np.array([1.7, 0.0, 0.0]), index=2)

    mapping = AtomMapping(
        common=[(a1, b1)],
        transformed_a=[ha],
        transformed_b=[clb],
        surrounding_a=[],
        surrounding_b=[],
    )
    builder = HybridTopologyBuilder()
    assert builder.charge_strategy == "none"

    hyb = builder.build(
        mapping,
        LigandTopologyInput(masses={"ca": 12.011, "ha": 1.008}, bonds=[], pairs=[], angles=[], dihedrals=[], impropers=[]),
        LigandTopologyInput(masses={"ca": 12.011, "cl": 35.453}, bonds=[], pairs=[], angles=[], dihedrals=[], impropers=[]),
        [a1, ha],
        [b1, clb],
    )
    by_name = {a.name: a for a in hyb}
    # Common atom keeps exact qA -> qB interpolation (not frozen mean!)
    assert abs(by_name["C1"].state_a_charge - (-0.06)) < 1e-6
    assert abs(by_name["C1"].state_b_charge - 0.08) < 1e-6
    # Transformed atoms preserve invariant true atomic masses (Cl=35.453, H=1.008, never 12.011!)
    assert abs(by_name["H1A"].mass - 1.008) < 1e-4
    assert abs(by_name["H1A"].mass_b - 1.008) < 1e-4
    assert abs(by_name["CL1B"].mass - 35.453) < 1e-3
    assert abs(by_name["CL1B"].mass_b - 35.453) < 1e-3


def test_patch_fep_adds_refcoord_scaling_potential_switch_and_adaptive_windows(tmp_path: Path) -> None:
    from prism.physics_readout import patch_prism_fep_for_hardware, recommend_fep_windows

    fep_root = tmp_path / "GMX_PROLIG_FEP"
    hyb_dir = fep_root / "common" / "hybrid"
    hyb_dir.mkdir(parents=True)
    itp = hyb_dir / "hybrid.itp"
    itp.write_text(
        "[ moleculetype ]\nHYB 3\n[ atoms ]\n"
        "1 ca 1 LIG C1 1 -0.06 12.011 ca 0.13 12.011\n"
        "2 ha 1 LIG H1A 1 0.14 1.008 DUM_ha 0.00 1.008\n"
        "3 DUM_cl 1 LIG CLB 1 0.00 35.453 cl -0.05 35.453\n"
        "[ bonds ]\n1 2 1 0.109 300000 0.109 300000\n1 3 1 0.173 250000 0.173 250000\n",
        encoding="utf-8",
    )
    rec = recommend_fep_windows(itp)
    assert rec["recommended_windows"] == 12
    assert rec["tier"] == "small"
    assert rec["bridge_recommended"] is False

    mdps = fep_root / "bound" / "repeat1" / "mdps"
    mdps.mkdir(parents=True)
    (mdps / "em.mdp").write_text("integrator = steep\nemstep = 0.01\nnsteps = 1000\n", encoding="utf-8")
    (mdps / "npt.mdp").write_text(
        "define = -DPOSRES\ndt = 0.002\nnsteps = 25000\n"
        "rcoulomb = 1.00\nrvdw = 1.00\nvdwtype = Cut-off\n"
        "pcoupl = C-rescale\ntau_p = 2.0\ngen_vel = yes\nconstraints = h-bonds\n",
        encoding="utf-8",
    )
    for i in range(15):
        (mdps / f"prod_{i:02d}.mdp").write_text(
            f"dt = 0.002\nnsteps = 25000\ninit-lambda-state = {i}\n"
            "rcoulomb = 1.00\nrvdw = 1.00\nvdwtype = Cut-off\n"
            "coul-lambdas = 0 1\nvdw-lambdas = 0 1\nbonded-lambdas = 0 1\nmass-lambdas = 0 1\n"
            "pcoupl = Parrinello-Rahman\nconstraints = h-bonds\n",
            encoding="utf-8",
        )

    info = patch_prism_fep_for_hardware(
        fep_root,
        prod_ns=0.5,
        n_windows=21,
        adaptive_windows=True,
        vdw_potential_switch=True,
        blackwell_override=True,
    )
    assert info["n_windows"] == 12
    # Excess prod_12..14 pruned cleanly
    assert len(list(mdps.glob("prod_*.mdp"))) == 12

    npt_txt = (mdps / "npt.mdp").read_text(encoding="utf-8")
    assert "refcoord_scaling = com" in npt_txt
    assert "tau_p" in npt_txt and "5.0" in npt_txt
    assert "vdw-modifier = Potential-switch" in npt_txt
    assert "rvdw-switch = 0.90" in npt_txt
    assert "gen_vel = no" in npt_txt

    prod0 = (mdps / "prod_00.mdp").read_text(encoding="utf-8")
    assert "vdw-modifier = Potential-switch" in prod0
    assert "rvdw-switch = 0.90" in prod0


def test_wls_cycle_closure_mle_reconciles_triangle_exactly() -> None:
    from prism.physics_readout import solve_cycle_closure_mle

    # Noisy triangle with closure error = +0.6 kcal/mol: A->B (+1.2), B->C (+0.4), C->A (-1.0)
    edges = [
        {"from_id": "A", "to_id": "B", "pred_ddg_kcal_mol": 1.2, "pred_ddg_err_kcal_mol": 0.1},
        {"from_id": "B", "to_id": "C", "pred_ddg_kcal_mol": 0.4, "pred_ddg_err_kcal_mol": 0.1},
        {"from_id": "C", "to_id": "A", "pred_ddg_kcal_mol": -1.0, "pred_ddg_err_kcal_mol": 0.1},
    ]
    res = solve_cycle_closure_mle(edges)
    assert res["ok"] is True
    # Equal errors -> closure residual +0.6 distributed equally (-0.2 each edge) -> exact 0 closure!
    reconciled = {e["edge"]: e["mle_ddg_kcal_mol"] for e in res["edges"]}
    assert abs(reconciled["A->B"] + reconciled["B->C"] + reconciled["C->A"]) < 1e-6
    assert abs(reconciled["A->B"] - 1.0) < 1e-3
    assert abs(reconciled["B->C"] - 0.2) < 1e-3
    assert abs(reconciled["C->A"] - (-1.2)) < 1e-3


def test_cofactor_preservation_in_leg_writer(tmp_path: Path) -> None:
    from prism.fep.modeling.leg_writer import LegWriter

    fep_root = tmp_path / "GMX_PROLIG_FEP"
    hyb_dir = fep_root / "common" / "hybrid"
    hyb_dir.mkdir(parents=True)
    (hyb_dir / "ff_hybrid.itp").write_text("[ atomtypes ]\nca 6 12.011 0.0 A 0.34 0.36\n", encoding="utf-8")

    # Simulated multi-ligand bound build dir (LIG_1 = FEP ref, LIG_2 = cofactor ADP)
    src_build = tmp_path / "_build" / "bound_md"
    src_md = src_build / "GMX_PROLIG_MD"
    src_md.mkdir(parents=True)
    cof_dir = src_build / "Ligand_Forcefield" / "LIG.amb2gmx_2"
    cof_dir.mkdir(parents=True)
    (cof_dir / "LIG.itp").write_text("[ moleculetype ]\nLIG_2 3\n", encoding="utf-8")
    (cof_dir / "atomtypes_LIG.itp").write_text(
        "[ atomtypes ]\nca 6 12.011 0.0 A 0.34 0.36\np5 15 30.974 0.0 A 0.37 0.84\n",
        encoding="utf-8",
    )

    src_top = src_md / "topol.top"
    src_top.write_text(
        '#include "amber99sb.ff/forcefield.itp"\n'
        '#include "../Ligand_Forcefield/LIG.amb2gmx_1/LIG.itp"\n'
        '#include "../Ligand_Forcefield/LIG.amb2gmx_2/LIG.itp"\n'
        "[ molecules ]\n"
        "LIG_1               1\n"
        "LIG_2               1\n"
        "Protein_chain_A     1\n",
        encoding="utf-8",
    )
    leg_dir = fep_root / "bound" / "repeat1"
    leg_dir.mkdir(parents=True)
    dst_top = leg_dir / "topol.top"

    writer = LegWriter(output_dir=fep_root, molecule_name="HYB")
    writer.copy_and_modify_topology(src_top, dst_top)
    top_txt = dst_top.read_text(encoding="utf-8")
    assert "hybrid.itp" in top_txt
    assert '#include "cofactor_2.itp"' in top_txt
    assert '#include "cofactor_atomtypes.itp"' in top_txt
    assert "HYB" in top_txt
    assert "LIG_2               1" in top_txt
    assert "LIG_1" not in top_txt
    assert (leg_dir / "cofactor_2.itp").is_file()
    # Deduplicated atomtypes: ca skipped (already in ff_hybrid.itp), p5 preserved!
    cof_at_txt = (leg_dir / "cofactor_atomtypes.itp").read_text(encoding="utf-8")
    assert "p5 " in cof_at_txt
    assert "\nca " not in cof_at_txt


def test_prism_feedback_tightens_molcat_intent_cascade(tmp_path: Path) -> None:
    from molcat.cascade.intent import build_intent_cascade

    fb_path = tmp_path / "prism_handoff.json"
    fb_path.write_text(
        json.dumps(
            {
                "schema": "md-bridge-prism-to-cat/1",
                "dmta_feedback": {
                    "schema": "md-dmta-feedback/1",
                    "falsified_count": 2,
                    "validated_survivor_ids": ["mol_good"],
                    "validated_fep_winners": ["mol_good"],
                    "molcat_veto_gates": {
                        "excluded_parent_ids": ["mol_bad_1", "mol_bad_2"],
                        "max_strain_kcal_mol": 4.2,
                        "max_pose_rmsd_angstrom": 2.0,
                        "min_contact_occupancy": 0.50,
                        "conserved_contact_residues": ["GLY1032", "SER1068"],
                        "water_bridge_residues": ["TYR1060"],
                        "cascade_overrides": [
                            "finalize.shortlist_select.max_per_scaffold=8",
                        ],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    cascade, summary = build_intent_cascade(
        preset="balanced",
        include_docking=False,
        prism_feedback=fb_path,
    )
    assert "prism_feedback" in summary
    assert summary["prism_feedback"]["falsified_count"] == 2
    assert summary["prism_feedback"]["conserved_contact_residues"] == ["GLY1032", "SER1068"]
    assert summary["prism_feedback"]["water_bridge_residues"] == ["TYR1060"]
    shortlist_step = next(s for s in cascade.finalize.steps if s.id == "shortlist_select")
    assert shortlist_step.settings["max_per_scaffold"] == 8


def test_patch_standard_md_enables_update_gpu_and_hmr(tmp_path: Path) -> None:
    from prism.physics_readout import patch_standard_md_for_hardware

    md_dir = tmp_path / "GMX_PROLIG_MD"
    md_dir.mkdir()
    (md_dir / "md.mdp").write_text(
        "dt = 0.002\nnsteps = 500000\nrvdw = 1.0\nvdwtype = Cut-off\nconstraints = h-bonds\n",
        encoding="utf-8",
    )
    (md_dir / "npt.mdp").write_text(
        "define = -DPOSRES\ndt = 0.002\nnsteps = 25000\nrvdw = 1.0\npcoupl = C-rescale\ntau_p = 2.0\n",
        encoding="utf-8",
    )
    (md_dir / "localrun.sh").write_text(
        "gmx mdrun -deffnm md -nb gpu -bonded cpu -pme gpu -update cpu -pin off\n",
        encoding="utf-8",
    )
    res = patch_standard_md_for_hardware(md_dir, hmr=True, update_gpu=True)
    assert res["update_gpu"] is True
    md_txt = (md_dir / "md.mdp").read_text(encoding="utf-8")
    assert "dt = 0.004" in md_txt
    assert "nsteps = 250000" in md_txt
    assert "vdw-modifier = Potential-switch" in md_txt
    npt_txt = (md_dir / "npt.mdp").read_text(encoding="utf-8")
    assert "refcoord_scaling = com" in npt_txt
    sh_txt = (md_dir / "localrun.sh").read_text(encoding="utf-8")
    assert "-update gpu" in sh_txt and "-bonded gpu" in sh_txt


def test_prune_overlapping_solvent_handles_crystal_and_bulk_sol_blocks(tmp_path: Path) -> None:
    from prism.fep.modeling.leg_writer import LegWriter

    conf = tmp_path / "conf.gro"
    top = tmp_path / "topol.top"
    # 1 HYB atom at (1,1,1), 1 crystal SOL (not clashing at 5,5,5), 1 Protein atom, 2 bulk SOL (both clashing at 1.05,1,1)
    conf.write_text(
        "Test crystal+bulk SOL\n"
        "5\n"
        "    1HYB     C1    1   1.000   1.000   1.000\n"
        "    2ALA     CA    2   3.000   3.000   3.000\n"
        "    3SOL     OW    3   5.000   5.000   5.000\n"
        "    4NA      NA    4   4.000   4.000   4.000\n"
        "    5SOL     OW    5   1.050   1.000   1.000\n"
        "   6.00000   6.00000   6.00000\n",
        encoding="utf-8",
    )
    top.write_text(
        "[ molecules ]\n"
        "HYB 1\n"
        "Protein_chain_A 1\n"
        "SOL 1\n"
        "NA 1\n"
        "SOL 1\n",
        encoding="utf-8",
    )
    writer = LegWriter(output_dir=tmp_path, molecule_name="HYB")
    removed = writer.prune_overlapping_solvent(conf, top, clash_cutoff_nm=0.23)
    assert removed == 1
    top_txt = top.read_text(encoding="utf-8")
    # Crystal SOL block (1) stays intact; bulk SOL block (1 -> 0) dropped cleanly!
    sol_lines = [ln.strip() for ln in top_txt.splitlines() if ln.strip().startswith("SOL")]
    assert len(sol_lines) == 1 and sol_lines[0].endswith("1")


def test_prune_overlapping_solvent_preserves_water_on_state_b_dummy_atom(tmp_path: Path) -> None:
    from prism.fep.modeling.leg_writer import LegWriter

    hyb_dir = tmp_path / "common" / "hybrid"
    hyb_dir.mkdir(parents=True)
    (hyb_dir / "hybrid.itp").write_text(
        "[ moleculetype ]\nHYB 3\n[ atoms ]\n"
        "1 ca 1 LIG C1 1 -0.06 12.011 ca 0.13 12.011\n"
        "2 DUM_cl 1 LIG CLB 1 0.00 35.453 cl -0.05 35.453\n",
        encoding="utf-8",
    )
    conf = tmp_path / "conf.gro"
    top = tmp_path / "topol.top"
    # Water 3 overlaps ONLY state-A dummy CLB (at 2.000) -> MUST BE PRESERVED!
    # Water 4 overlaps real state-A atom C1 (at 1.000) -> MUST BE PRUNED!
    conf.write_text(
        "Test dummy-aware pruning\n"
        "4\n"
        "    1HYB     C1    1   1.000   1.000   1.000\n"
        "    1HYB    CLB    2   2.000   1.000   1.000\n"
        "    2SOL     OW    3   2.050   1.000   1.000\n"
        "    3SOL     OW    4   1.050   1.000   1.000\n"
        "   6.00000   6.00000   6.00000\n",
        encoding="utf-8",
    )
    top.write_text("[ molecules ]\nHYB 1\nSOL 2\n", encoding="utf-8")
    writer = LegWriter(output_dir=tmp_path, molecule_name="HYB")
    removed = writer.prune_overlapping_solvent(conf, top, clash_cutoff_nm=0.23)
    assert removed == 1
    conf_txt = conf.read_text(encoding="utf-8")
    assert "2SOL" in conf_txt  # crystal water on CLB (DUM_cl) preserved!
    assert "3SOL" not in conf_txt  # water overlapping real C1 pruned!


def test_generated_fep_run_prod_standard_passes_bash_syntax_check(tmp_path: Path) -> None:
    import subprocess
    from prism.fep.modeling.script_writer import _write_leg_execution_scripts

    _write_leg_execution_scripts(
        leg_dir=tmp_path,
        execution_mode="standard",
        use_gpu_pme=True,
        update_mode="cpu",
        num_gpus=1,
        parallel_windows=3,
        omp_threads=4,
    )
    for name in ("run_prod_standard.sh", "run_prod_repex.sh"):
        sh = tmp_path / name
        assert sh.is_file()
        proc = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
        assert proc.returncode == 0, f"bash -n failed on {name}:\n{proc.stderr}"



