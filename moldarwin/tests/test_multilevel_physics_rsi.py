"""End-to-end tests for Multi-Level Physics-RSI (L0->L1->L2->L3), Counterfactual Ablation, and EASE Calibration."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from md_harness.bridges.campaign import run_dmta_campaign
from md_harness.bridges.cat_to_prism import validate_cat_to_prism
from md_harness.bridges.cli import main as bridge_cli_main
from md_harness.bridges.prism_to_cat import build_prism_to_cat_handoff
from md_harness.evo.cli import main as evo_cli_main
from md_harness.evo.ease_calibrator import (
    MAX_DIRECTIVE_CHARS,
    calibrate_executor_profile_from_traces,
)
from md_harness.evo.pareto import extract_physics_campaign_fitness, load_archive
from md_harness.evo.physics_rsi import (
    ROUTER_CALIBRATION_SCHEMA,
    calibrate_uncertainty_router_from_physics,
    collect_physics_feedback_bundle,
    distill_prism_to_physics_wiki,
    evolve_critic_from_physics,
    export_physics_ucb_tool_rewards,
    synthesize_autonomous_playbook_deltas,
)
from md_harness.evo.playbook import load_playbook
from md_harness.evo.reflector import reflect_on_runs
from md_harness.evo.sleep_gc import run_sleep_gc
from md_harness.evo.sop_compiler import recommend_scientific_tools
from md_harness.evo.wiki import load_physics_wiki
from md_harness.host import find_repo_root, install_profile, run_doctor
from md_harness.host.packs import load_executor_profile
from md_harness.ledger.store import WorkspaceLedger
from md_harness.rsi.casebook import record_case
from md_harness.rsi.cli import main as rsi_cli_main
from md_harness.rsi.episode import EpisodeBundle, parse_episode_dict
from md_harness.rsi.lineage import infer_episode_pack_id, record_pack_generation
from md_harness.verifier.gandalf import DEFAULT_GANDALF_ANCHORS
from md_harness.verifier.gsr import evaluate_gsr_graph


def _make_isolated_repo(tmp_path: Path) -> Path:
    src_root = find_repo_root()
    fake_root = tmp_path / "isolated_repo"
    for sub in ("profiles", "skills", "packs"):
        shutil.copytree(src_root / sub, fake_root / sub)
    return fake_root


def _make_3d_h_sdf_block(
    parent_id: str,
    *,
    smiles: str = "COc1ccc(NC(=O)C2CC2)cc1F",
    score: float = -8.5,
    uncertainty: float = 0.18,
    strain_kcal_mol: float = 2.0,
    protonation_state_id: str = "prot_neutral_ph74",
    pose_cluster: str = "cluster_hinge_a",
    extra_props: dict[str, Any] | None = None,
) -> str:
    lines = [
        parent_id,
        "  MolDarwin3D",
        "",
        "  5  4  0  0  0  0  0  0  0  0999 V2000",
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0",
        "    1.0900    0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0",
        "   -0.3633    1.0278    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0",
        "   -0.3633   -0.5139    0.8901 H   0  0  0  0  0  0  0  0  0  0  0  0",
        "   -0.3633   -0.5139   -0.8901 H   0  0  0  0  0  0  0  0  0  0  0  0",
        "  1  2  1  0  0  0  0",
        "  1  3  1  0  0  0  0",
        "  1  4  1  0  0  0  0",
        "  1  5  1  0  0  0  0",
        "M  END",
        ">  <parent_id>",
        parent_id,
        "",
        ">  <smiles>",
        smiles,
        "",
        ">  <score>",
        f"{score:.4f}",
        "",
        ">  <uncertainty>",
        f"{uncertainty:.4f}",
        "",
        ">  <strain_kcal_mol>",
        f"{strain_kcal_mol:.3f}",
        "",
        ">  <protonation_state_id>",
        protonation_state_id,
        "",
        ">  <pose_cluster>",
        pose_cluster,
        "",
    ]
    for k, v in (extra_props or {}).items():
        lines.extend([f">  <{k}>", str(v), ""])
    lines.append("$$$$")
    return "\n".join(lines) + "\n"


def _make_receptor_pdb() -> str:
    return (
        "ATOM      1  CA  ASP A  10       0.000   0.000   0.000  1.00 20.00           C\n"
        "ATOM      2  OD1 ASP A  10       1.200   0.300   0.100  1.00 20.00           O\n"
        "ATOM      3  CA  PHE A  18       4.500   0.000   0.000  1.00 20.00           C\n"
        "END\n"
    )


# ---------------------------------------------------------------------------
# 1. Non-SMDD DMTA Campaigns & lead-e2e Episodes Flow Through Reflector/Evo/RSI
# ---------------------------------------------------------------------------


def test_non_smdd_dmta_campaigns_and_lead_e2e_episodes_flow_without_prefix_hardcode(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1a. EpisodeBundle backward-compatible byte-identical to_dict() when pack_id is None
    raw_legacy = {
        "schema": "md-episode/1",
        "episode_id": "ep-dmta-01",
        "harness_version": "0.2.0",
        "profile": "lead-e2e",
        "task_id": "egfr_dmta_campaign_alpha",
        "status": "passed",
        "passed": True,
        "cost": {"wall_s": 180.0},
        "deliverable_sha256": "a" * 64,
        "failures": [],
        "trace_path": "/tmp/trace_alpha.jsonl",
    }
    ep_legacy = parse_episode_dict(raw_legacy)
    assert ep_legacy.pack_id is None
    assert ep_legacy.to_dict() == raw_legacy
    assert infer_episode_pack_id(ep_legacy) == "unclassified"

    ep_explicit = parse_episode_dict({**raw_legacy, "pack_id": "pack-lead-optimization"})
    assert ep_explicit.pack_id == "pack-lead-optimization"
    assert ep_explicit.to_dict()["pack_id"] == "pack-lead-optimization"
    assert infer_episode_pack_id(ep_explicit) == "pack-lead-optimization"

    ep_prof = parse_episode_dict({**raw_legacy, "profile": "lead-e2e/pack-fbdd"})
    assert infer_episode_pack_id(ep_prof) == "pack-fbdd"

    ep_tid_hint = parse_episode_dict(
        {**raw_legacy, "task_id": "dmta_pack-scaffold-hopping_round1"}
    )
    assert infer_episode_pack_id(ep_tid_hint) == "pack-scaffold-hopping"

    # 1b. Run two real non-SMDD DMTA campaigns (1 failing all PRISM physics, 1 surviving)
    receptor = tmp_path / "receptor.pdb"
    receptor.write_text(_make_receptor_pdb(), encoding="utf-8")

    # Campaign A: all candidates falsified by PRISM kinetic trap / positive FEP ddG
    sdf_a = tmp_path / "camp_a_r1.sdf"
    sdf_a.write_text(
        _make_3d_h_sdf_block(
            "lig_trap_a",
            smiles="CC(=O)Nc1ccc(Cl)cc1",
            score=-9.0,
            strain_kcal_mol=6.2,
        ),
        encoding="utf-8",
    )
    prism_a = tmp_path / "prism_a.json"
    prism_a.write_text(
        json.dumps(
            {
                "method": "RBFE",
                "results": [
                    {
                        "parent_id": "lig_trap_a",
                        "ddg_kcal_mol": 2.6,
                        "hysteresis_kcal_mol": 0.5,
                        "phase_space_overlap": 0.18,
                        "ligand_rmsd_angstrom": 4.4,
                        "contact_occupancy": 0.15,
                        "converged": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    camp_a_dir = tmp_path / "campaign_alpha"
    rep_a = run_dmta_campaign(
        output_dir=camp_a_dir,
        round1_candidates=[sdf_a],
        receptor_pdb=receptor,
        prism_summary_paths=[prism_a],
        higher_is_better=False,
        pass_threshold=-9.5,
        fail_threshold=-5.0,
        campaign_id="kinase_dmta_alpha",
    )
    (camp_a_dir / "dmta_campaign_report.json").write_text(
        json.dumps(rep_a, indent=2), encoding="utf-8"
    )

    fit_a = extract_physics_campaign_fitness(rep_a, wall_s=140.0)
    assert fit_a["passed"] == 0.0
    assert fit_a["survivor_rate"] == 0.0
    assert fit_a["convergence_rate"] == 1.0
    assert fit_a["primary"] == pytest.approx(0.25)

    # Campaign B: 1 survivor + 1 non-converged candidate (distinct pose cluster / microstate)
    sdf_b = tmp_path / "camp_b_r1.sdf"
    sdf_b.write_text(
        _make_3d_h_sdf_block(
            "lig_win_b",
            smiles="COc1ccc(NC(=O)C2CC2)cc1F",
            score=-8.2,
            protonation_state_id="prot_hinge_win",
            pose_cluster="cluster_hinge_win",
        )
        + _make_3d_h_sdf_block(
            "lig_nc_b",
            smiles="COc1ccc(NC(=O)C2CCC2)cc1F",
            score=-7.9,
            protonation_state_id="prot_flip_nc",
            pose_cluster="cluster_flip_nc",
        ),
        encoding="utf-8",
    )
    prism_b = tmp_path / "prism_b.json"
    prism_b.write_text(
        json.dumps(
            {
                "method": "RBFE",
                "results": [
                    {
                        "parent_id": "lig_win_b",
                        "ddg_kcal_mol": -1.9,
                        "hysteresis_kcal_mol": 0.4,
                        "phase_space_overlap": 0.22,
                        "ligand_rmsd_angstrom": 1.1,
                        "contact_occupancy": 0.86,
                        "converged": True,
                    },
                    {
                        "parent_id": "lig_nc_b",
                        "ddg_kcal_mol": -3.1,
                        "hysteresis_kcal_mol": 2.9,
                        "phase_space_overlap": 0.01,
                        "ligand_rmsd_angstrom": 1.3,
                        "converged": False,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    camp_b_dir = tmp_path / "campaign_beta"
    rep_b = run_dmta_campaign(
        output_dir=camp_b_dir,
        round1_candidates=[sdf_b],
        receptor_pdb=receptor,
        prism_summary_paths=[prism_b],
        higher_is_better=False,
        pass_threshold=-9.5,
        fail_threshold=-5.0,
        campaign_id="kinase_dmta_beta",
    )
    (camp_b_dir / "dmta_campaign_report.json").write_text(
        json.dumps(rep_b, indent=2), encoding="utf-8"
    )

    fit_b = extract_physics_campaign_fitness(rep_b, wall_s=210.0)
    assert fit_b["passed"] == 1.0
    assert fit_b["survivor_rate"] == pytest.approx(0.5)
    assert fit_b["convergence_rate"] == pytest.approx(0.5)
    assert fit_b["primary"] == pytest.approx(round(0.60 * 0.5 + 0.25 * 0.5 + 0.15 * 1.0, 4))

    # 1c. reflect_on_runs & md-evo ingest over direct DMTA campaign directories + explicit pack_id results.jsonl
    custom_run_dir = tmp_path / "explicit_pack_run"
    custom_run_dir.mkdir()
    (custom_run_dir / "results.jsonl").write_text(
        json.dumps(
            {
                "arm": "lead-e2e",
                "pack_id": "pack-lead-optimization",
                "task_id": "tyk2_custom_campaign_01",
                "passed": True,
                "ok": True,
                "sauron_passed": True,
                "evaluated_count": 4,
                "converged_count": 4,
                "validated_survivor_count": 3,
                "wall_s": 195.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    fake_root = _make_isolated_repo(tmp_path)
    ref = reflect_on_runs(
        "pack-lead-optimization",
        [camp_a_dir, camp_b_dir, custom_run_dir],
        repo_root=fake_root,
    )
    assert set(ref["task_fitness"]) == {
        "kinase_dmta_alpha",
        "kinase_dmta_beta",
        "tyk2_custom_campaign_01",
    }
    assert ref["passed_count"] == 2
    assert "KINETIC_TRAP_UNBINDING" in ref["finding_summary"]
    assert "DESOLVATION_FEP_INVERSION" in ref["finding_summary"]
    assert "HIGH_STRAIN_POSE_COLLAPSE" in ref["finding_summary"]
    assert "NONCONVERGED_ALCHEMICAL_SAMPLING" in ref["finding_summary"]

    rc_ing = evo_cli_main(
        [
            "ingest",
            "--pack",
            "pack-lead-optimization",
            "--variant",
            "gen_dmta_v1",
            "--run-dir",
            str(camp_a_dir),
            str(camp_b_dir),
            str(custom_run_dir),
            "--repo-root",
            str(fake_root),
            "--json",
        ]
    )
    assert rc_ing == 0
    ing_out = json.loads(capsys.readouterr().out)
    assert ing_out["ok"] is True
    assert ing_out["variant"]["evaluated_tasks"] == 3
    assert ing_out["wiki_update"]["added_count"] >= 3
    arch = load_archive(
        fake_root / "packs" / "pack-lead-optimization", "pack-lead-optimization"
    )
    assert any(v["variant_id"] == "gen_dmta_v1" for v in arch["variants"])

    # 1d. md-rsi record-generation ratchets unclassified lead-e2e DMTA episodes onto target 3D pack
    base_eps = [
        EpisodeBundle(
            schema="md-episode/1",
            episode_id=f"base-{i}",
            harness_version="0.1.0",
            profile="lead-e2e",
            task_id=f"dmta_bace1_series_{i}",
            status="failed",
            passed=False,
            cost={"wall_s": 200.0},
            deliverable_sha256=None,
            failures=("KINETIC_TRAP_UNBINDING",),
            trace_path="",
        )
        for i in range(4)
    ]
    cand_eps = [
        EpisodeBundle(
            schema="md-episode/1",
            episode_id=f"cand-{i}",
            harness_version="0.2.0",
            profile="lead-e2e",
            task_id=f"dmta_bace1_series_{i}",
            status="passed",
            passed=True,
            cost={"wall_s": 175.0},
            deliverable_sha256="b" * 64,
            failures=(),
            trace_path="",
        )
        for i in range(4)
    ]
    gen_res = record_pack_generation(
        "pack-lead-optimization",
        generation="gen2_dmta",
        diagnosis="PRISM kinetic-trap & strain ceiling feedback improved DMTA survival",
        mutations={"track_b_skill": ["pr_prism_strain_ceiling"]},
        baseline_episodes=base_eps,
        candidate_episodes=cand_eps,
        claims_verified=True,
        verification_evidence=("sauron_receipt_verified",),
        repo_root=fake_root,
    )
    assert gen_res["ok"] is True
    assert gen_res["record"]["verdict"] == "ADMIT"
    assert gen_res["record"]["metrics"]["common_tasks"] == 4
    assert gen_res["record"]["metrics"]["wins"] == 4

    # Also verify via md-rsi record-generation CLI
    base_ep_file = tmp_path / "base_e2e.json"
    cand_ep_file = tmp_path / "cand_e2e.json"
    base_ep_file.write_text(json.dumps([e.to_dict() for e in base_eps]), encoding="utf-8")
    cand_ep_file.write_text(json.dumps([e.to_dict() for e in cand_eps]), encoding="utf-8")
    assert (
        rsi_cli_main(
            [
                "record-generation",
                "--pack",
                "pack-lead-optimization",
                "--generation",
                "gen3_dmta_cli",
                "--diagnosis",
                "CLI held-out lead-e2e DMTA ratchet",
                "--baseline",
                str(base_ep_file),
                "--candidate",
                str(cand_ep_file),
                "--claims-verified",
                "--evidence",
                "sauron-audit",
                "--repo-root",
                str(fake_root),
                "--json",
            ]
        )
        == 0
    )
    cli_gen = json.loads(capsys.readouterr().out)
    assert cli_gen["record"]["verdict"] == "ADMIT"
    assert cli_gen["record"]["metrics"]["net_gain"] == 4


# ---------------------------------------------------------------------------
# 2. L0 Ground-Truth Gate -> L1 Support Gate & Autonomous Playbook Proposer
# ---------------------------------------------------------------------------


def test_l0_quarantines_nonconverged_and_l1_enforces_cross_instance_support_and_vermem(
    tmp_path: Path,
) -> None:
    fake_root = _make_isolated_repo(tmp_path)
    pdir = fake_root / "packs" / "pack-lead-optimization"

    # 2a. Non-converged, unbacked-provenance, and failed-control-gate runs are strictly rejected at L0
    noisy_ledger_dir = tmp_path / "noisy_ledger"
    noisy_ledger = WorkspaceLedger(noisy_ledger_dir)
    noisy_ledger.init()
    # Record a spoofed measured_here WITHOUT attaching any artifact to artifacts.jsonl
    noisy_ledger.record_measurement(
        parent_id="spoof_unbacked",
        endpoint="fep_ddg_kcal_mol",
        value=3.8,
        evidence_class="measured_here",
        source="prism:spoof",
        metadata={"artifact_sha256": "f" * 64},
        require_provenance=False,
    )
    noisy_ledger.record_measurement(
        parent_id="spoof_unbacked",
        endpoint="score",
        value=-9.4,
        evidence_class="predicted_model",
        source="molcat",
    )

    failed_ctrl_handoff = tmp_path / "failed_ctrl_prism.json"
    failed_ctrl_handoff.write_text(
        json.dumps(
            {
                "control_gate": {"passed_gate": False, "control_rmse": 3.4},
                "results": [
                    {
                        "parent_id": "bad_ctrl_1",
                        "score": -9.1,
                        "ddg_kcal_mol": 3.2,
                        "ligand_rmsd_angstrom": 4.8,
                        "hysteresis_kcal_mol": 0.4,
                        "phase_space_overlap": 0.20,
                    },
                    {
                        "parent_id": "bad_ctrl_2",
                        "score": -8.9,
                        "ddg_kcal_mol": 2.9,
                        "ligand_rmsd_angstrom": 4.5,
                        "hysteresis_kcal_mol": 0.5,
                        "phase_space_overlap": 0.19,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    nonconv_handoff = tmp_path / "nonconv_prism.json"
    nonconv_handoff.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "parent_id": "nonconv_hyst",
                        "score": -8.7,
                        "ddg_kcal_mol": 4.1,
                        "ligand_rmsd_angstrom": 5.0,
                        "hysteresis_kcal_mol": 2.7,
                        "phase_space_overlap": 0.01,
                    },
                    {
                        "parent_id": "nonconv_flag",
                        "score": -8.5,
                        "ddg_kcal_mol": 3.5,
                        "ligand_rmsd_angstrom": 4.2,
                        "converged": False,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    l0_noisy = collect_physics_feedback_bundle(
        ledger_dirs=[noisy_ledger_dir],
        handoff_paths=[failed_ctrl_handoff, nonconv_handoff],
    )
    assert l0_noisy["summary"]["admitted_l0_count"] == 0
    assert l0_noisy["summary"]["rejected_l0_count"] == 5

    # Verify zero pollution into L1, L2, and L3
    clean_wiki = load_physics_wiki(pdir)
    orig_wiki_count = len(clean_wiki["entries"])
    l1_noisy = distill_prism_to_physics_wiki(l0_noisy, clean_wiki, min_support=1)
    assert l1_noisy["distilled_entry_ids"] == []
    assert len(clean_wiki["entries"]) == orig_wiki_count

    l2_noisy = calibrate_uncertainty_router_from_physics(l0_noisy, min_pairs=1)
    assert l2_noisy["calibrated"] is False
    assert export_physics_ucb_tool_rewards(l0_noisy) == []

    l3_noisy = evolve_critic_from_physics(l0_noisy)
    assert l3_noisy["admitted"] is False
    assert l3_noisy["new_anchors"] == []

    # 2b. Single-instance converged falsification is deferred (preventing L1 overfitting!)
    camp1_handoff = tmp_path / "camp1_singleton.json"
    camp1_handoff.write_text(
        json.dumps(
            {
                "campaign_id": "camp_01",
                "results": [
                    {
                        "parent_id": "single_trap",
                        "score": -9.0,
                        "strain_kcal_mol": 5.8,
                        "ddg_kcal_mol": 2.3,
                        "ligand_rmsd_angstrom": 4.5,
                        "contact_occupancy": 0.14,
                        "hysteresis_kcal_mol": 0.4,
                        "phase_space_overlap": 0.21,
                        "converged": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    b_single = collect_physics_feedback_bundle(handoff_paths=[camp1_handoff])
    assert b_single["summary"]["admitted_l0_count"] == 1
    l1_single = distill_prism_to_physics_wiki(b_single, clean_wiki, min_support=2)
    assert l1_single["distilled_entry_ids"] == []
    assert len(l1_single["deferred_singletons"]) >= 2
    assert len(clean_wiki["entries"]) == orig_wiki_count

    # 2c. Second campaign exhibits recurring kinetic-trap + desolvation + strain -> distills into wiki!
    camp2_handoff = tmp_path / "camp2_recurring.json"
    camp2_handoff.write_text(
        json.dumps(
            {
                "campaign_id": "camp_02",
                "results": [
                    {
                        "parent_id": "second_trap",
                        "score": -8.8,
                        "strain_kcal_mol": 6.4,
                        "ddg_kcal_mol": 2.1,
                        "ligand_rmsd_angstrom": 4.2,
                        "contact_occupancy": 0.19,
                        "hysteresis_kcal_mol": 0.5,
                        "phase_space_overlap": 0.18,
                        "converged": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    b_recurring = collect_physics_feedback_bundle(
        handoff_paths=[camp1_handoff, camp2_handoff]
    )
    l1_rec = distill_prism_to_physics_wiki(b_recurring, clean_wiki, min_support=2)
    assert set(l1_rec["distilled_entry_ids"]) >= {
        "pw_prism_kinetic_trap_unbinding",
        "pw_prism_desolvation_ddg_inversion",
        "pw_prism_conformational_strain_ceiling",
    }

    # 2d. SIM casebook REJECT check + VerMem-verified autonomous exploration delta + SKILL.md <= 60 lines
    cb_path = fake_root / "packs" / "casebook.jsonl"
    rej_case = record_case(
        cb_path,
        problem_class="pw_prism_conformational_strain_ceiling",
        pack_id="pack-lead-optimization",
        model="gpt-6.2-sol",
        harness_version="0.2.0",
        hypothesis="Aggressive strain cutoff killed macro-linker series",
        track="conditional_skill",
        mutation_summary={"add": ["pr_prism_conformational_strain_ceiling"]},
        expected_delta=0.1,
        observed_delta=-0.1,
        verdict="REJECT",
        falsification_lesson="Do not repeat rejected strain rule phrasing",
    )

    pb = load_playbook(pdir)
    proposal = synthesize_autonomous_playbook_deltas(
        pb,
        clean_wiki,
        target_entry_ids=l1_rec["distilled_entry_ids"],
        casebook_cases=[rej_case],
        max_edits=2,
        max_skill_lines=60,
    )
    assert proposal["ok"] is True
    assert proposal["verification"]["ok"] is True
    assert proposal["verification"]["skill_lines"] <= 60
    assert any(
        s["entry_id"] == "pw_prism_conformational_strain_ceiling"
        for s in proposal["skipped_by_casebook"]
    )
    assert 1 <= len(proposal["delta_ops"]) <= 2
    for op in proposal["delta_ops"]:
        assert op["op"] == "ADD"
        assert op["pool"] == "exploration"
        assert op["knowledge_refs"][0] in {
            "pw_prism_kinetic_trap_unbinding",
            "pw_prism_desolvation_ddg_inversion",
        }


# ---------------------------------------------------------------------------
# 3. L2 Closed Loop: Conformal 3-Zone Router Calibration & UCB Tool Rewards
# ---------------------------------------------------------------------------


def _router_holdout() -> dict[str, Any]:
    return {
        "admitted_candidates": [
            {
                "candidate_id": f"held_out_{i}",
                "campaign_id": "validation",
                "protocol_converged": True,
                "physically_viable": viable,
                "upstream_predicted": {"score": score, "uncertainty": 0.2},
                "prism_measured": {"fep_ddg_kcal_mol": ddg},
            }
            for i, (score, viable, ddg) in enumerate(
                [(-10.1, True, -2.0), (-6.7, False, 2.1), (-6.2, False, 2.3)]
            )
        ]
    }


def test_l2_conformal_router_calibration_reroutes_deceptive_docking_and_updates_ucb(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    receptor = tmp_path / "receptor.pdb"
    receptor.write_text(_make_receptor_pdb(), encoding="utf-8")

    # Deceptive docking candidates (-9.2, -8.8 kcal/mol with tight nominal sigma=0.15)
    # plus modest viable leads (-7.5, -7.1 kcal/mol) and a bootstrap candidate.
    candidates_sdf = tmp_path / "molcat_r1.sdf"
    candidates_sdf.write_text(
        _make_3d_h_sdf_block(
            "deceptive_1",
            smiles="CC1=CC=C(C=C1)NC(=O)C2=CC=CC=C2",
            score=-9.2,
            uncertainty=0.15,
            strain_kcal_mol=6.9,
        )
        + _make_3d_h_sdf_block(
            "deceptive_2",
            smiles="CC1=CC=C(C=C1)NC(=O)C2=CC=C(Cl)C=C2",
            score=-8.8,
            uncertainty=0.15,
            strain_kcal_mol=6.5,
        )
        + _make_3d_h_sdf_block(
            "viable_1",
            smiles="COc1ccc(NC(=O)C2CC2)cc1F",
            score=-7.5,
            uncertainty=0.22,
            strain_kcal_mol=1.9,
        )
        + _make_3d_h_sdf_block(
            "viable_2",
            smiles="COc1ccc(NC(=O)C2CCC2)cc1F",
            score=-7.1,
            uncertainty=0.22,
            strain_kcal_mol=2.2,
        ),
        encoding="utf-8",
    )

    ledger_dir = tmp_path / "l2_ledger"
    # Before calibration: deceptive_1 (-9.2) and deceptive_2 (-8.8) are overconfidently accepted!
    uncal_rep = validate_cat_to_prism(
        [candidates_sdf],
        receptor_pdb=receptor,
        ledger_dir=ledger_dir,
        route_uncertainty=True,
        pass_threshold=-8.0,
        fail_threshold=-5.5,
        alpha=0.10,
        higher_is_better=False,
    )
    assert uncal_rep["ok"] is True
    assert set(uncal_rep["uncertainty_routing"]["accept_high_conf_ids"]) == {
        "deceptive_1",
        "deceptive_2",
    }
    assert uncal_rep["uncertainty_routing"]["calibration_applied"] is False

    # PRISM MD/FEP falsifies deceptive_1 (+2.4 kcal/mol, 4.6 A) & deceptive_2 (+2.0 kcal/mol, 4.3 A)
    # while confirming viable_1 (-1.8 kcal/mol, 1.0 A) & viable_2 (-1.4 kcal/mol, 1.2 A).
    prism_summary = tmp_path / "prism_l2_summary.json"
    prism_summary.write_text(
        json.dumps(
            {
                "method": "RBFE",
                "results": [
                    {
                        "parent_id": "deceptive_1",
                        "ddg_kcal_mol": 2.4,
                        "ligand_rmsd_angstrom": 4.6,
                        "contact_occupancy": 0.16,
                        "hysteresis_kcal_mol": 0.45,
                        "phase_space_overlap": 0.20,
                        "converged": True,
                    },
                    {
                        "parent_id": "deceptive_2",
                        "ddg_kcal_mol": 2.0,
                        "ligand_rmsd_angstrom": 4.3,
                        "contact_occupancy": 0.21,
                        "hysteresis_kcal_mol": 0.50,
                        "phase_space_overlap": 0.19,
                        "converged": True,
                    },
                    {
                        "parent_id": "viable_1",
                        "ddg_kcal_mol": -1.8,
                        "ligand_rmsd_angstrom": 1.0,
                        "contact_occupancy": 0.89,
                        "hysteresis_kcal_mol": 0.35,
                        "phase_space_overlap": 0.25,
                        "converged": True,
                    },
                    {
                        "parent_id": "viable_2",
                        "ddg_kcal_mol": -1.4,
                        "ligand_rmsd_angstrom": 1.2,
                        "contact_occupancy": 0.85,
                        "hysteresis_kcal_mol": 0.40,
                        "phase_space_overlap": 0.24,
                        "converged": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    p2c = build_prism_to_cat_handoff(
        summary_paths=[prism_summary],
        ledger_dir=ledger_dir,
    )
    assert p2c["ok"] is True

    # L0 -> L2 calibration from shared WorkspaceLedger
    bundle = collect_physics_feedback_bundle(ledger_dirs=[ledger_dir])
    assert bundle["summary"]["admitted_l0_count"] == 4

    cal = calibrate_uncertainty_router_from_physics(
        bundle,
        score_key="score",
        higher_is_better=False,
        target_false_accept_rate=0.10,
        min_pairs=3,
        validation_bundle=_router_holdout(),
    )
    assert cal["schema"] == ROUTER_CALIBRATION_SCHEMA
    assert cal["calibrated"] is True
    assert cal["spearman_rho"] < 0.0
    assert cal["low_correlation_widening_applied"] is True
    assert cal["empirical_sigma_floor"] > 0.8
    assert cal["uncertainty_inflation_factor"] > 1.0
    assert cal["historical_false_accept_rate"] <= 0.10

    # Feed calibration explicitly into validate_cat_to_prism: deceptive candidates now ESCALATE!
    cal_rep = validate_cat_to_prism(
        [candidates_sdf],
        receptor_pdb=receptor,
        route_uncertainty=True,
        higher_is_better=False,
        router_calibration=cal,
    )
    assert cal_rep["uncertainty_routing"]["calibration_applied"] is True
    assert cal_rep["uncertainty_routing"]["accept_high_conf_ids"] == []
    assert {"deceptive_1", "deceptive_2"} <= set(
        cal_rep["uncertainty_routing"]["prism_escalation_ids"]
    )

    # Auto-discovery from <ledger_dir>/router_calibration.json AND md-bridge cat-to-prism CLI
    cal_file = ledger_dir / "router_calibration.json"
    cal_file.write_text(json.dumps(cal, indent=2), encoding="utf-8")

    auto_rep = validate_cat_to_prism(
        [candidates_sdf],
        receptor_pdb=receptor,
        ledger_dir=ledger_dir,
        route_uncertainty=True,
        higher_is_better=False,
    )
    assert auto_rep["uncertainty_routing"]["calibration_applied"] is True
    assert {"deceptive_1", "deceptive_2"} <= set(
        auto_rep["uncertainty_routing"]["prism_escalation_ids"]
    )

    assert (
        bridge_cli_main(
            [
                "cat-to-prism",
                str(candidates_sdf),
                "--route-uncertainty",
                "--lower-is-better",
                "--router-calibration",
                str(cal_file),
                "--json",
            ]
        )
        == 0
    )
    cli_rep = json.loads(capsys.readouterr().out)
    assert cli_rep["uncertainty_routing"]["calibration_applied"] is True
    assert {"deceptive_1", "deceptive_2"} <= set(
        cli_rep["uncertainty_routing"]["prism_escalation_ids"]
    )

    # SciToolAgent-Evo UCB tool reward feedback shifts tool rankings
    ucb_bundle = collect_physics_feedback_bundle(
        handoff_paths=[
            _write_json(
                tmp_path / "ucb_handoff.json",
                {
                    "results": [
                        {
                            "parent_id": "dock_fail_1",
                            "score": -9.1,
                            "ddg_kcal_mol": 2.4,
                            "ddg_err_kcal_mol": 0.1,
                            "hysteresis_kcal_mol": 0.4,
                            "phase_space_overlap": 0.2,
                            "producer_tools": ["gpu-dock"],
                        },
                        {
                            "parent_id": "dock_fail_2",
                            "score": -8.9,
                            "ddg_kcal_mol": 2.1,
                            "ddg_err_kcal_mol": 0.1,
                            "hysteresis_kcal_mol": 0.4,
                            "phase_space_overlap": 0.2,
                            "producer_tools": ["gpu-dock"],
                        },
                        {
                            "parent_id": "complex_win_1",
                            "contact_recall": 0.92,
                            "ddg_kcal_mol": -2.0,
                            "ddg_err_kcal_mol": 0.1,
                            "ligand_rmsd_angstrom": 1.0,
                            "hysteresis_kcal_mol": 0.3,
                            "phase_space_overlap": 0.25,
                            "producer_tools": ["md-complex"],
                        },
                        {
                            "parent_id": "complex_win_2",
                            "contact_recall": 0.90,
                            "ddg_kcal_mol": -1.6,
                            "ddg_err_kcal_mol": 0.1,
                            "ligand_rmsd_angstrom": 1.1,
                            "hysteresis_kcal_mol": 0.35,
                            "phase_space_overlap": 0.24,
                            "producer_tools": ["md-complex"],
                        },
                    ]
                },
            )
        ]
    )
    rewards = export_physics_ucb_tool_rewards(ucb_bundle)
    assert len(rewards) == 4
    assert all(r["physically_verified"] is True for r in rewards)

    recs = recommend_scientific_tools(
        ["complex.pdb", "clean_library_2d"],
        history=rewards,
        exploration_c=0.3,
    )
    by_tool = {r["tool_id"]: r for r in recs}
    assert by_tool["md-complex"]["mean_reward"] > 0.85
    assert by_tool["gpu-dock"]["mean_reward"] == 0.0
    assert by_tool["md-complex"]["ucb_score"] > by_tool["gpu-dock"]["ucb_score"]


def _write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 4. L3 Closed Loop: PRISM -> RuHarness Critic Co-Evolution & Gandalf Anchors
# ---------------------------------------------------------------------------


def test_l3_ruharness_coevolves_upstream_veto_gate_and_calibrates_dynamic_gandalf_anchors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # High-strain Docking-PASS / PRISM-FAIL escapes (strain 6.8..7.4 kcal/mol) vs
    # low-strain converged physical survivors (strain 1.9..2.6 kcal/mol).
    l3_handoff = _write_json(
        tmp_path / "l3_prism_outcomes.json",
        {
            "campaign_id": "l3_strain_campaign",
            "results": [
                {
                    "parent_id": "esc_high_strain_1",
                    "score": -9.3,
                    "strain_kcal_mol": 7.1,
                    "contact_recall": 0.90,
                    "interaction_jaccard": 0.83,
                    "mw": 410.0,
                    "clogp": 3.1,
                    "ddg_kcal_mol": 2.5,
                    "ddg_err_kcal_mol": 0.1,
                    "ligand_rmsd_angstrom": 4.7,
                    "hysteresis_kcal_mol": 0.45,
                    "phase_space_overlap": 0.20,
                    "converged": True,
                },
                {
                    "parent_id": "esc_high_strain_2",
                    "score": -8.9,
                    "strain_kcal_mol": 6.8,
                    "contact_recall": 0.89,
                    "interaction_jaccard": 0.82,
                    "mw": 425.0,
                    "clogp": 3.3,
                    "ddg_kcal_mol": 2.1,
                    "ddg_err_kcal_mol": 0.1,
                    "ligand_rmsd_angstrom": 4.1,
                    "hysteresis_kcal_mol": 0.50,
                    "phase_space_overlap": 0.19,
                    "converged": True,
                },
                {
                    "parent_id": "surv_clean_1",
                    "score": -7.8,
                    "strain_kcal_mol": 1.9,
                    "contact_recall": 0.93,
                    "interaction_jaccard": 0.86,
                    "mw": 388.0,
                    "clogp": 2.5,
                    "ddg_kcal_mol": -1.9,
                    "ddg_err_kcal_mol": 0.1,
                    "ligand_rmsd_angstrom": 0.95,
                    "hysteresis_kcal_mol": 0.35,
                    "phase_space_overlap": 0.25,
                    "converged": True,
                },
                {
                    "parent_id": "surv_clean_2",
                    "score": -7.4,
                    "strain_kcal_mol": 2.4,
                    "contact_recall": 0.91,
                    "interaction_jaccard": 0.84,
                    "mw": 402.0,
                    "clogp": 2.7,
                    "ddg_kcal_mol": -1.5,
                    "ddg_err_kcal_mol": 0.1,
                    "ligand_rmsd_angstrom": 1.15,
                    "hysteresis_kcal_mol": 0.40,
                    "phase_space_overlap": 0.23,
                    "converged": True,
                },
            ],
        },
    )

    bundle = collect_physics_feedback_bundle(handoff_paths=[l3_handoff])
    l3 = evolve_critic_from_physics(bundle, max_new_anchors=4)

    assert l3["admitted"] is True
    proposed = l3["proposed_node"]
    assert proposed is not None
    assert proposed["kind"] == "VETO_GATE"
    assert proposed["metric"] == "strain_energy_kcal_mol"
    assert proposed["op"] == "<="
    assert 2.4 < proposed["threshold"] < 6.8

    # Two-sided Gandalf calibration holds on DEFAULT_GANDALF_ANCHORS AND expanded physical anchors
    base_eval = l3["base_gandalf_eval"]
    assert base_eval["calibrated"] is True
    assert base_eval["false_pass_rate"] <= 0.05
    assert base_eval["true_positive_rate"] >= 0.80

    exp_eval = l3["expanded_gandalf_eval"]
    assert exp_eval["calibrated"] is True
    assert exp_eval["false_pass_rate"] <= 0.05
    assert exp_eval["true_positive_rate"] >= 0.80
    assert l3["expanded_anchor_count"] == len(DEFAULT_GANDALF_ANCHORS) + 4

    new_ids = [a["anchor_id"] for a in l3["new_anchors"]]
    assert any(aid.startswith("tn_prism_") for aid in new_ids)
    assert any(aid.startswith("tp_prism_") for aid in new_ids)

    # Verify new upstream critic VETO_GATE blocks the physical escape anchors
    for anc in l3["new_anchors"]:
        verdict = evaluate_gsr_graph(l3["final_graph"], anc["evidence"])
        assert verdict["passed"] is anc["ground_truth_pass"]

    # End-to-end md-evo physics-rsi CLI orchestrator across L1 + L2 + L3
    fake_root = _make_isolated_repo(tmp_path)
    out_dir = tmp_path / "physics_rsi_out"
    assert (
        evo_cli_main(
            [
                "physics-rsi",
                "--handoff",
                str(l3_handoff),
                "--pack",
                "pack-lead-optimization",
                "--output-dir",
                str(out_dir),
                "--levels",
                "L1",
                "L2",
                "L3",
                "--apply-l1",
                "--new-variant",
                "gen2_phys_rsi",
                "--repo-root",
                str(fake_root),
                "--json",
            ]
        )
        == 0
    )
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ok"] is True
    assert cli_out["l1"]["playbook_applied"]["applied"] is True
    assert cli_out["l1"]["playbook_applied"]["compiled"]["skill_lines"] <= 60
    proposal = cli_out["l2"]["router_calibration"]
    assert proposal["ok"] and not proposal["calibrated"]
    assert proposal["validation"]["reason"] == "INDEPENDENT_VALIDATION_REQUIRED"
    assert cli_out["l3"]["admitted"] is True
    assert (out_dir / "router_calibration.json").is_file()
    assert (out_dir / "evolved_gsr_graph.json").is_file()
    assert (out_dir / "expanded_gandalf_anchors.json").is_file()


# ---------------------------------------------------------------------------
# 5. True Counterfactual Sandbox Ablation & Online EASE Executor Profiler
# ---------------------------------------------------------------------------


def test_sleep_gc_true_counterfactual_ablation_and_online_ease_calibrator(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_root = _make_isolated_repo(tmp_path)
    pdir = fake_root / "packs" / "pack-lead-optimization"

    # 5a. Controlled counterfactual sandbox ablation overrides heuristic helpful credit
    ablation_pairs = [
        # Removing pr_early_seq_3d improves or leaves unchanged pass rate & fitness across 2 tasks
        {
            "target_type": "bullet",
            "target_id": "pr_early_seq_3d",
            "task_id": "task_abl_1",
            "control_passed": False,
            "ablated_passed": True,
            "control_fitness": 0.62,
            "ablated_fitness": 1.00,
        },
        {
            "target_type": "bullet",
            "target_id": "pr_early_seq_3d",
            "task_id": "task_abl_2",
            "control_passed": True,
            "ablated_passed": True,
            "control_fitness": 0.90,
            "ablated_fitness": 0.94,
        },
        # Removing wf_mmp_pareto hurts pass rate & fitness -> must be retained!
        {
            "target_type": "bullet",
            "target_id": "wf_mmp_pareto",
            "task_id": "task_abl_1",
            "control_passed": True,
            "ablated_passed": False,
            "control_fitness": 1.00,
            "ablated_fitness": 0.45,
        },
        {
            "target_type": "bullet",
            "target_id": "wf_mmp_pareto",
            "task_id": "task_abl_2",
            "control_passed": True,
            "ablated_passed": False,
            "control_fitness": 0.95,
            "ablated_fitness": 0.50,
        },
        # Removing tool md-chem scorecard shows neutral/negative lift in sandbox experiment
        {
            "target_type": "tool",
            "target_id": "md-chem scorecard",
            "task_id": "task_abl_1",
            "control_passed": True,
            "ablated_passed": True,
            "control_fitness": 0.85,
            "ablated_fitness": 0.88,
        },
        {
            "target_type": "tool",
            "target_id": "md-chem scorecard",
            "task_id": "task_abl_2",
            "control_passed": True,
            "ablated_passed": True,
            "control_fitness": 0.90,
            "ablated_fitness": 0.90,
        },
    ]

    sgc = run_sleep_gc(pdir, ablation_pairs=ablation_pairs)
    assert sgc["recommended_delta_ops"] == [{"op": "REMOVE", "id": "pr_early_seq_3d"}]
    prune_by_id = {c["bullet_id"]: c for c in sgc["prune_candidates"]}
    assert "pr_early_seq_3d" in prune_by_id
    assert "COUNTERFACTUAL_ABLATION_PRUNE" in prune_by_id["pr_early_seq_3d"]["reasons"]
    assert (
        prune_by_id["pr_early_seq_3d"]["attribution_mode"]
        == "true_counterfactual_ablation"
    )
    assert prune_by_id["pr_early_seq_3d"]["treatment_effect"] < 0.0
    assert "wf_mmp_pareto" not in prune_by_id

    tools_by_name = {t["tool"]: t for t in sgc["tool_attribution"]}
    assert tools_by_name["md-chem scorecard"]["flag"] == "COUNTERFACTUAL_ABLATION_PRUNE"
    assert (
        tools_by_name["md-chem scorecard"]["attribution_mode"]
        == "true_counterfactual_ablation"
    )

    # CLI sleep-gc -> evolve produces a removal proposal, not production authorization.
    abl_file = _write_json(tmp_path / "ablation_log.json", ablation_pairs)
    assert (
        evo_cli_main(
            [
                "sleep-gc",
                "--pack",
                "pack-lead-optimization",
                "--ablation-log",
                str(abl_file),
                "--repo-root",
                str(fake_root),
                "--json",
            ]
        )
        == 0
    )
    sgc_cli = json.loads(capsys.readouterr().out)
    assert sgc_cli["recommended_delta_ops"] == [{"op": "REMOVE", "id": "pr_early_seq_3d"}]

    delta_file = _write_json(tmp_path / "remove_delta.json", sgc_cli["recommended_delta_ops"])
    evolve = [
        "evolve", "--pack", "pack-lead-optimization", "--new-variant", "gen2_ablated",
        "--delta-file", str(delta_file), "--repo-root", str(fake_root), "--json",
    ]
    assert evo_cli_main([*evolve, "--proposal-only"]) == 0
    proposal = json.loads(capsys.readouterr().out)
    assert "pr_early_seq_3d" not in {b["id"] for b in proposal["candidate"]["bullets"]}
    assert evo_cli_main(evolve) == 1
    error = json.loads(capsys.readouterr().out)["error"]
    assert "--admission-receipt" in error and proposal["proposal_id"] in error
    assert "pr_early_seq_3d" in load_playbook(pdir).by_id()

    # 5b. Online EASE executor behavioral profiler & < 50 line AGENTS.md budget
    exec_prof = load_executor_profile("deepseek-v4.1-flash-1017", repo_root=fake_root)
    trace_1 = tmp_path / "ep_starved.events.jsonl"
    trace_1.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "item": {
                            "command": "cat /opt/md_harness/src/md_harness/instruments/chem.py",
                            "exit_code": 1,
                            "aggregated_output": "HARNESS_SOURCE_INSPECTION_BLOCKED",
                        }
                    }
                ),
                json.dumps(
                    {
                        "item": {
                            "command": "md-chem funnel --bad-flag 123",
                            "exit_code": 2,
                            "aggregated_output": "error: unrecognized arguments: --bad-flag",
                        }
                    }
                ),
                json.dumps(
                    {
                        "hook": "Stop",
                        "allowed": False,
                        "defects": [{"code": "GSR_VETO_FAILED"}],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ep_2 = _write_json(
        tmp_path / "ep_missing_deliv.json",
        {
            "schema": "md-episode/1",
            "episode_id": "ep-starve-2",
            "harness_version": "0.2.0",
            "profile": "lead-e2e",
            "task_id": "dmta_starve_02",
            "status": "missing_deliverable",
            "passed": False,
            "cost": {"turns": 76, "wall_s": 580.0},
            "deliverable_sha256": None,
            "failures": ["ORACLE_OR_DELIVERABLE_STARVATION", "UNVERIFIED_STOP"],
            "trace_path": str(trace_1),
        },
    )

    cal_res = calibrate_executor_profile_from_traces(
        exec_prof, [trace_1, ep_2], max_directives=3
    )
    assert cal_res["ok"] is True
    assert cal_res["cli_flag_guessing_rate"] > 0.0
    assert cal_res["source_inspection_attempts"] >= 2
    assert cal_res["late_deliverable_starvation_rate"] == pytest.approx(0.5)
    assert cal_res["unverified_stop_block_rate"] == pytest.approx(1.0)
    assert cal_res["calibrated_max_turns"] > cal_res["previous_max_turns"]
    assert 1 <= len(cal_res["steering_directives"]) <= 3
    for d in cal_res["steering_directives"]:
        assert len(d) <= MAX_DIRECTIVE_CHARS

    # Persist calibrated profile via CLI and verify AGENTS.md < 50 lines with pack-lead-optimization
    out_prof_path = (
        fake_root / "profiles" / "executors" / "deepseek-v4.1-flash-1017.json"
    )
    assert (
        evo_cli_main(
            [
                "calibrate-executor",
                "--executor-model",
                "deepseek-v4.1-flash-1017",
                "--trace",
                str(trace_1),
                str(ep_2),
                "--out",
                str(out_prof_path),
                "--repo-root",
                str(fake_root),
                "--json",
            ]
        )
        == 0
    )
    cli_cal = json.loads(capsys.readouterr().out)
    assert cli_cal["ok"] is True
    assert out_prof_path.is_file()

    ws = tmp_path / "calibrated_ws"
    manifest = install_profile(
        "codex",
        "lead-smdd",
        ws,
        pack_name="pack-lead-optimization",
        executor_model="deepseek-v4.1-flash-1017",
        repo_root=fake_root,
    )
    agents_lines = (ws / "AGENTS.md").read_text(encoding="utf-8").splitlines()
    assert len(agents_lines) < 50
    assert manifest["entry_doc_lines"] < 50

    doc = run_doctor(repo_root=fake_root, target=ws)
    assert doc["ok"] is True, doc["errors"]


# ---------------------------------------------------------------------------
# 6. Grand Cross-Pillar E2E: Raw GROMACS (.gro + dhdl.xvg) -> prism/runner.py readout
#    -> md-bridge run-campaign (L0) -> md-evo physics-rsi (L1/L2/L3) -> Next-Round Enforcement
# ---------------------------------------------------------------------------


def _write_multi_frame_gro(
    md_dir: Path,
    *,
    drift_A: float,
    sim_ps_step: float = 500.0,
    n_frames: int = 10,
) -> None:
    """Write a realistic multi-frame GROMACS ``md.gro`` + ``em.log`` for pure-Python Kabsch readout."""
    md_dir.mkdir(parents=True, exist_ok=True)
    base_prot = [
        (1, "ASP", "N", 1, 10.0, 10.0, 10.0),
        (1, "ASP", "CA", 2, 11.45, 10.0, 10.0),
        (1, "ASP", "C", 3, 12.0, 11.42, 10.0),
        (1, "ASP", "OD1", 4, 11.8, 9.1, 11.2),
        (2, "PHE", "N", 5, 14.5, 10.2, 10.3),
        (2, "PHE", "CA", 6, 15.9, 10.5, 10.1),
        (2, "PHE", "C", 7, 16.4, 11.85, 10.5),
    ]
    base_lig = [
        (3, "LIG", "C1", 8, 12.6, 9.8, 11.5),
        (3, "LIG", "N1", 9, 12.1, 9.4, 12.6),
        (3, "LIG", "O1", 10, 13.5, 10.3, 11.1),
    ]
    chunks: list[str] = []
    for f_idx in range(n_frames):
        frac = f_idx / max(1, n_frames - 1)
        shift = drift_A * frac
        lines = [f"MD frame {f_idx} t= {f_idx * sim_ps_step:.3f}", f"{len(base_prot) + len(base_lig):5d}"]
        for resid, resname, aname, aid, x, y, z in base_prot:
            lines.append(
                f"{resid:5d}{resname:<5s}{aname:>5s}{aid:5d}{x / 10.0:8.3f}{y / 10.0:8.3f}{z / 10.0:8.3f}"
            )
        for resid, resname, aname, aid, x, y, z in base_lig:
            lines.append(
                f"{resid:5d}{resname:<5s}{aname:>5s}{aid:5d}"
                f"{(x + shift) / 10.0:8.3f}{(y + 0.5 * shift) / 10.0:8.3f}{(z + 0.5 * shift) / 10.0:8.3f}"
            )
        lines.append(f"{5.0:10.5f}{5.0:10.5f}{5.0:10.5f}")
        chunks.append("\n".join(lines) + "\n")
    (md_dir / "md.gro").write_text("".join(chunks), encoding="utf-8")
    (md_dir / "em.log").write_text(
        "Steepest Descents converged to Fmax < 1000 in 85 steps\nMaximum force = 240.0\n",
        encoding="utf-8",
    )


def _write_fep_edge_dhdl(fep_dir: Path, *, ddg_kcal: float) -> None:
    """Write ``bound`` and ``unbound`` ``window_00..03/dhdl.xvg`` files with exact TI/BAR profile."""
    hybrid = fep_dir / "common" / "hybrid" / "hybrid.itp"
    hybrid.parent.mkdir(parents=True)
    hybrid.write_text("[ atoms ]\n1 C 1 HYB C1 1 0 12 C 0 12\n", encoding="ascii")
    for leg_name, leg_dg in (("bound", ddg_kcal - 4.0), ("unbound", -4.0)):
        leg_dir = fep_dir / leg_name
        n_win = 4
        lambdas = [i / (n_win - 1) for i in range(n_win)]
        g_at = [leg_dg * lam for lam in lambdas]
        for w_idx, lam_k in enumerate(lambdas):
            win_dir = leg_dir / f"window_{w_idx:02d}"
            win_dir.mkdir(parents=True, exist_ok=True)
            rows = [
                "# GROMACS 2026 dhdl.xvg",
                '@ subtitle "T = 310.0 (K)"',
                '@ yaxis label "(kJ/mol)"',
                f'@ s0 legend "dH/d\\xl\\f{{}} \\xl\\f{{}} = {lam_k:.4f}"',
            ]
            for j_idx, lam_j in enumerate(lambdas):
                rows.append(f'@ s{j_idx + 1} legend "\\xD\\f{{}}H \\xl\\f{{}} to {lam_j:.4f}"')
            for step in range(30):
                t_ps = step * 2.0
                dhdl_kj = leg_dg * 4.184
                # Include finite sampling variance instead of a zero-error trajectory.
                noise = (step % 5 - 2) * 0.04
                dhs = [(g_at[j] - g_at[w_idx]) * 4.184 + noise * (j - w_idx) for j in range(n_win)]
                cols = " ".join(f"{v:11.4f}" for v in [dhdl_kj, *dhs])
                rows.append(f"{t_ps:9.2f} {cols}")
            (win_dir / "dhdl.xvg").write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_grand_e2e_raw_gromacs_readout_to_dmta_campaign_to_multilevel_rsi_and_next_round_enforcement(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib.util

    prism_runner_path = find_repo_root().parent / "prism" / "runner.py"
    spec = importlib.util.spec_from_file_location("prism_runner_grand_e2e", prism_runner_path)
    assert spec is not None and spec.loader is not None
    prism_runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prism_runner)

    fake_root = _make_isolated_repo(tmp_path)
    receptor = tmp_path / "receptor.pdb"
    receptor.write_text(_make_receptor_pdb(), encoding="utf-8")

    # 1. Stage 2 stable positive crystal control replicas + 4 raw GROMACS candidate MD/FEP runs:
    #    - trap_1, trap_2: deceptive favorable docking (-9.4, -9.1) + high strain (6.4, 5.9 kcal/mol),
    #      drifting out of pocket in raw md.gro (6.0 A, 5.6 A) and positive FEP ddG (+2.3, +2.0 kcal/mol)
    #    - lead_1, lead_2: clean modest docking (-8.1, -7.9) + low strain (1.9, 2.2 kcal/mol),
    #      rock-solid in raw md.gro (0.6 A, 0.8 A) and favorable FEP ddG (-2.1, -1.7 kcal/mol)
    ctrl_1 = tmp_path / "raw_gmx" / "ctrl_rep1"
    ctrl_2 = tmp_path / "raw_gmx" / "ctrl_rep2"
    _write_multi_frame_gro(ctrl_1, drift_A=0.5)
    _write_multi_frame_gro(ctrl_2, drift_A=0.7)

    cand_specs = [
        ("trap_1", -9.4, 0.12, 6.4, 6.0, 2.3, "cluster_trap"),
        ("trap_2", -9.1, 0.12, 5.9, 5.6, 2.0, "cluster_trap"),
        ("lead_1", -8.1, 0.12, 1.9, 0.6, -2.1, "cluster_hinge"),
        ("lead_2", -7.9, 0.12, 2.2, 0.8, -1.7, "cluster_hinge"),
    ]
    r1_sdf_blocks: list[str] = []
    readout_argv: list[str] = [
        "readout",
        "--control-dir",
        str(ctrl_1),
        "--control-dir",
        str(ctrl_2),
        "--anchor-ligand",
        "crystal_ref",
    ]
    for cid, dock_sc, unc, strain, drift_a, ddg, cluster in cand_specs:
        r1_sdf_blocks.append(
            _make_3d_h_sdf_block(
                cid,
                smiles="COc1ccc(NC(=O)C2CC2)cc1F" if "lead" in cid else "CC(=O)Nc1ccc(Cl)cc1",
                score=dock_sc,
                uncertainty=unc,
                strain_kcal_mol=strain,
                pose_cluster=cluster,
            )
        )
        md_d = tmp_path / "raw_gmx" / f"md_{cid}"
        fep_d = tmp_path / "raw_gmx" / f"fep_ref_to_{cid}"
        _write_multi_frame_gro(md_d, drift_A=drift_a)
        _write_fep_edge_dhdl(fep_d, ddg_kcal=ddg)
        readout_argv.extend(
            [
                "--md-dir",
                str(md_d),
                "--parent-id",
                cid,
                "--fep-dir",
                str(fep_d),
                "--from-id",
                "crystal_ref",
                "--to-id",
                cid,
            ]
        )

    camp_dir = tmp_path / "grand_campaign"
    ledger_dir = camp_dir / ".md_harness" / "ledger"
    summary_out = tmp_path / "raw_gmx" / "prism_summary.json"
    readout_argv.extend(
        [
            "--output-dir",
            str(tmp_path / "raw_gmx" / "readout_out"),
            "--summary-out",
            str(summary_out),
            "--ledger-dir",
            str(ledger_dir),
            "--json",
        ]
    )
    assert prism_runner.main(readout_argv) == 0
    ro_receipt = json.loads(capsys.readouterr().out)
    assert ro_receipt["status"] == "ok"
    assert ro_receipt["metrics"]["control_gate_passed"] is True
    # MD and FEP have independent convergence flags and provenance for each candidate.
    assert ro_receipt["metrics"]["record_count"] == 2 * len(cand_specs)
    assert summary_out.is_file()
    records = json.loads(summary_out.read_text(encoding="utf-8"))["records"]
    for pid, *_ in cand_specs:
        observations = [row for row in records if row["parent_id"] == pid]
        assert len(observations) == 2
        assert sum("ligand_rmsd_angstrom" in row for row in observations) == 1
        assert sum("ddg_kcal_mol" in row for row in observations) == 1

    # 2. Run active DMTA campaign (L0) consuming prism_summary.json extracted from raw GROMACS outputs
    r1_sdf = tmp_path / "round1_candidates.sdf"
    r1_sdf.write_text("".join(r1_sdf_blocks), encoding="utf-8")
    assert (
        bridge_cli_main(
            [
                "run-campaign",
                "--output-dir",
                str(camp_dir),
                "--ledger-dir",
                str(ledger_dir),
                "--round1-input",
                str(r1_sdf),
                "--receptor",
                str(receptor),
                "--prism-summary",
                str(summary_out),
                "--lower-is-better",
                "--pass-threshold",
                "-8.5",
                "--fail-threshold",
                "-6.0",
                "--campaign-id",
                "grand_e2e_camp_01",
                "--output",
                str(camp_dir / "dmta_campaign_report.json"),
                "--json",
            ]
        )
        == 0
    )
    camp_rep = json.loads(capsys.readouterr().out)
    assert camp_rep["ok"] is True
    assert set(camp_rep["stages"]["prism_to_cat"]["dmta_feedback"]["validated_survivor_ids"]) == {
        "lead_1",
        "lead_2",
    }

    # 3. Execute md-evo physics-rsi --apply-l1 across L1, L2, and L3!
    rsi_out_dir = tmp_path / "grand_rsi_out"
    assert (
        evo_cli_main(
            [
                "physics-rsi",
                "--campaign",
                str(camp_dir),
                "--pack",
                "pack-lead-optimization",
                "--output-dir",
                str(rsi_out_dir),
                "--apply-l1",
                "--new-variant",
                "gen_grand_physics_v1",
                "--min-l1-support",
                "2",
                "--min-l2-pairs",
                "3",
                "--score-key",
                "score",
                "--lower-is-better",
                "--repo-root",
                str(fake_root),
                "--json",
            ]
        )
        == 0
    )
    rsi_rep = json.loads(capsys.readouterr().out)
    assert rsi_rep["ok"] is True
    assert rsi_rep["l0_bundle"]["summary"]["admitted_l0_count"] == 4
    # L1 verified & compiled
    assert len(rsi_rep["l1"]["distillation"]["distilled_entry_ids"]) >= 2
    assert rsi_rep["l1"]["playbook_applied"]["applied"] is True
    assert rsi_rep["l1"]["playbook_applied"]["compiled"]["skill_lines"] <= 60
    # L2 conformal router calibration persisted
    cal_file = rsi_out_dir / "router_calibration.json"
    assert cal_file.is_file()
    assert rsi_rep["l2"]["router_calibration"]["low_correlation_widening_applied"] is True
    assert not json.loads(cal_file.read_text())["calibrated"]
    validated = calibrate_uncertainty_router_from_physics(
        rsi_rep["l0_bundle"], validation_bundle=_router_holdout()
    )
    assert validated["calibrated"] is True
    cal_file = _write_json(tmp_path / "validated_router.json", validated)
    # L3 RuHarness co-evolved upstream VETO_GATE on strain_kcal_mol & calibrated on expanded Gandalf anchors
    assert rsi_rep["l3"]["admitted"] is True
    evolved_graph_file = rsi_out_dir / "evolved_gsr_graph.json"
    assert evolved_graph_file.is_file()
    evolved_graph = json.loads(evolved_graph_file.read_text(encoding="utf-8"))

    # 4. Next-Round Enforcement: a new deceptive high-strain candidate (score=-8.9, err=0.10, strain=6.1)
    #    would previously be blindly accepted into accept_high_conf (since -8.9 + z*0.10 <= -8.5),
    #    but with L2 router_calibration it is forced into escalate_high_fidelity AND vetoed by L3 GSR!
    next_sdf = tmp_path / "next_round_deceptive.sdf"
    next_sdf.write_text(
        _make_3d_h_sdf_block(
            "trap_next_gen",
            smiles="CC(=O)Nc1ccc(Br)cc1",
            score=-8.9,
            uncertainty=0.10,
            strain_kcal_mol=6.1,
        ),
        encoding="utf-8",
    )
    uncal = validate_cat_to_prism(
        [next_sdf],
        receptor_pdb=receptor,
        route_uncertainty=True,
        higher_is_better=False,
        pass_threshold=-8.5,
        fail_threshold=-6.0,
    )
    assert uncal["uncertainty_routing"]["accept_high_conf_ids"] == ["trap_next_gen"]

    cal_routed = validate_cat_to_prism(
        [next_sdf],
        receptor_pdb=receptor,
        route_uncertainty=True,
        higher_is_better=False,
        router_calibration=cal_file,
    )
    assert cal_routed["uncertainty_routing"]["calibration_applied"] is True
    assert "trap_next_gen" not in cal_routed["uncertainty_routing"]["accept_high_conf_ids"]
    assert "trap_next_gen" in cal_routed["uncertainty_routing"]["prism_escalation_ids"]

    # And L3 evolved GSR graph catches the strain trap upstream before burning GPU FEP!
    trap_ev = {
        **DEFAULT_GANDALF_ANCHORS[7]["evidence"],  # base valid discovery template
        "strain_kcal_mol": 6.1,
        "strain_energy_kcal_mol": 6.1,
    }
    gsr_verdict = evaluate_gsr_graph(evolved_graph, trap_ev)
    assert gsr_verdict["passed"] is False
    assert len(gsr_verdict["veto_failures"]) >= 1

    # 5. Negative Protocol-Control Gate Proof: unstable crystal control replicas (drift=5.5 A)
    #    are demoted by prism/runner.py readout -> diagnostic_only in WorkspaceLedger -> 0 L0 admitted!
    bad_ctrl_1 = tmp_path / "bad_ctrl" / "rep1"
    bad_ctrl_2 = tmp_path / "bad_ctrl" / "rep2"
    _write_multi_frame_gro(bad_ctrl_1, drift_A=5.5)
    _write_multi_frame_gro(bad_ctrl_2, drift_A=5.8)
    bad_summary = tmp_path / "bad_ctrl" / "bad_prism_summary.json"
    assert (
        prism_runner.main(
            [
                "readout",
                "--control-dir",
                str(bad_ctrl_1),
                "--control-dir",
                str(bad_ctrl_2),
                "--md-dir",
                str(tmp_path / "raw_gmx" / "md_trap_1"),
                "--parent-id",
                "trap_1",
                "--output-dir",
                str(tmp_path / "bad_ctrl" / "out"),
                "--summary-out",
                str(bad_summary),
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    bad_camp_dir = tmp_path / "bad_ctrl_campaign"
    run_dmta_campaign(
        output_dir=bad_camp_dir,
        round1_candidates=[r1_sdf],
        receptor_pdb=receptor,
        prism_summary_paths=[bad_summary],
        higher_is_better=False,
        campaign_id="bad_ctrl_camp",
    )
    bad_bundle = collect_physics_feedback_bundle(campaign_paths=[bad_camp_dir])
    assert bad_bundle["summary"]["admitted_l0_count"] == 0
    assert bad_bundle["summary"]["rejected_l0_count"] == 1
    assert "CONTROL_GATE_FAILED" in bad_bundle["rejected_l0_candidates"][0]["l0_rejection_reasons"]

