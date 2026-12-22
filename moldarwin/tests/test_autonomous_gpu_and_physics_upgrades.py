"""Unit tests for MolDarwin's autonomous GPU execution planner, biophysical drift defense,
L2 multi-engine reliability routing, and atomic `md-sar triage` cognitive tool.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from md_harness.bridges.cat_to_prism import route_candidates_by_uncertainty
from md_harness.dispatch.gpu_lease import (
    GpuLeaseManager,
    _is_blackwell_gpu,
    compute_execution_plan,
)
from md_harness.evo.physics_rsi import (
    calibrate_uncertainty_router_from_physics,
    collect_physics_feedback_bundle,
)


def test_blackwell_detection_and_multi_slot_plan() -> None:
    assert _is_blackwell_gpu("NVIDIA RTX PRO 6000 Blackwell Server Edition", "12.0") is True
    assert _is_blackwell_gpu("NVIDIA A100-SXM4-80GB", "8.0") is False

    fake_probe = {
        "ok": True,
        "source": "nvidia-smi",
        "gpu_ids": [str(i) for i in range(8)],
        "gpu_count": 8,
        "dry_run_mode": False,
        "gpus": [
            {
                "id": str(i),
                "name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                "memory_total_mib": 97887,
                "memory_free_mib": 95000,
                "utilization_gpu_pct": 0,
                "compute_cap": "12.0",
                "is_blackwell": True,
            }
            for i in range(8)
        ],
    }
    with mock.patch("md_harness.dispatch.gpu_lease.probe_gpus", return_value=fake_probe):
        md_plan = compute_execution_plan(workload="md", n_tasks=16, cpu_count_override=96)
        assert md_plan["blackwell_detected"] is True
        assert md_plan["slots_per_gpu"] == 2
        assert md_plan["max_concurrent_jobs"] == 16
        assert md_plan["omp_threads_per_job"] * 16 <= 48
        assert md_plan["cpu_oversubscription_guarded"] is True
        assert "-pin off" in md_plan["gromacs_md_flags"]

        fep_plan = compute_execution_plan(workload="fep", n_tasks=6, cpu_count_override=96)
        assert fep_plan["slots_per_gpu"] == 1
        assert fep_plan["fep_sequential_legs_recommended"] is True
        assert fep_plan["omp_threads_per_job"] * 8 <= 48
        assert "-bonded cpu -pme gpu -update cpu -pin off" in fep_plan["gromacs_fep_bound_flags"]
        assert "-bonded cpu -pme gpu -update cpu -pin off" in fep_plan["gromacs_fep_unbound_flags"]
        assert fep_plan["fep_parallel_windows_per_gpu"] >= 1

        dock_plan = compute_execution_plan(workload="docking", n_tasks=4, cpu_count_override=96)
        assert dock_plan["docking_batched_sdf_required"] is True
        assert dock_plan["cpu_prep_workers"] >= 8


def test_gpu_lease_multi_slot_packing(tmp_path: Path) -> None:
    mgr = GpuLeaseManager(state_dir=tmp_path, pool="0,1")
    r1 = mgr.lease(count=1, owner="md-1", slots_per_gpu=2, workload="md")
    r2 = mgr.lease(count=1, owner="md-2", slots_per_gpu=2, workload="md")
    r3 = mgr.lease(count=1, owner="md-3", slots_per_gpu=2, workload="md")
    r4 = mgr.lease(count=1, owner="md-4", slots_per_gpu=2, workload="md")
    # First 2 spread across GPUs 0 and 1 before packing slot_index=1
    assert r1["lease"]["gpu_ids"] == ["0"] and r1["lease"]["slot_index"] == 0
    assert r2["lease"]["gpu_ids"] == ["1"] and r2["lease"]["slot_index"] == 0
    assert r3["lease"]["gpu_ids"] == ["0"] and r3["lease"]["slot_index"] == 1
    assert r4["lease"]["gpu_ids"] == ["1"] and r4["lease"]["slot_index"] == 1


def test_l2_engine_weights_and_cat_to_prism_reweighting() -> None:
    # Synthetic L0-clean bundle where gnina_cnn_affinity correlates perfectly (+1.0) with exp_dg
    # while unidock_score is anti-correlated (-1.0), mimicking Group A -> Blind Group B eg5!
    admitted = []
    for i in range(6):
        dg = -11.0 + i * 0.8  # -11.0 (best) .. -7.0 (worst)
        admitted.append(
            {
                "candidate_id": f"lig_{i}",
                "campaign_id": "train_cam",
                "protocol_converged": True,
                "l0_passed": True,
                "physically_viable": True,
                "upstream_predicted": {
                    "score": -9.0,
                    "uncertainty": 0.3,
                    "gnina_cnn_affinity": 8.5 - i * 0.6,  # higher = better -> +1.0 corr with -dg
                    "unidock_score": -6.0 - i * 0.5,      # more negative for WORSE dg -> -1.0 corr
                },
                "prism_measured": {
                    "exp_dg_kcal_mol": dg,
                    "md_ligand_rmsd_angstrom": 0.9 + i * 0.1,
                },
            }
        )
    held_out = [
        {
            "candidate_id": f"validation_{i}",
            "protocol_converged": True,
            "physically_viable": i == 0,
            "upstream_predicted": {"gnina_cnn_affinity": affinity, "uncertainty": 0.3},
            "prism_measured": {"md_ligand_rmsd_angstrom": rmsd},
        }
        for i, (affinity, rmsd) in enumerate([(8.1, 1.1), (4.5, 4.5), (4.0, 5.0)])
    ]
    cal = calibrate_uncertainty_router_from_physics(
        {"admitted_candidates": admitted},
        score_key="score",
        higher_is_better=False,
        min_pairs=3,
        validation_bundle={"admitted_candidates": held_out},
    )
    assert cal["calibrated"] is True
    assert cal["engine_spearman_rho"]["gnina_cnn_affinity"] > 0.9
    assert cal["engine_spearman_rho"]["unidock_score"] < -0.9
    assert cal["engine_weights"]["gnina_cnn_affinity"] == 1.0
    assert cal["engine_weights"]["unidock_score"] == 0.0

    # Deploy learned calibration directly in cat-to-prism uncertainty router
    routed = route_candidates_by_uncertainty(
        [
            {
                "candidate_id": "ood_good",
                "score": -6.5,  # naive unidock-dominated score looks bad
                "uncertainty": 0.2,
                "gnina_cnn_affinity": 8.0,  # -1.364 * 8.0 = -10.912 kcal/mol!
                "unidock_score": -5.0,
            }
        ],
        score_key="score",
        err_key="uncertainty",
        threshold=-9.0,
        fail_threshold=-7.0,
        higher_is_better=False,
        router_calibration=cal,
    )
    # Reweighted score uses gnina_cnn (-10.912) instead of naive -6.5!
    all_items = [
        *routed["accept_high_conf"],
        *routed["escalate_high_fidelity"],
        *routed["reject_cheap"],
    ]
    assert len(all_items) == 1
    assert all_items[0]["score"] < -10.5


def test_protein_conformational_drift_not_falsely_labeled_unbinding(tmp_path: Path) -> None:
    from md_harness.ledger.store import WorkspaceLedger

    ledger_dir = tmp_path / "ledger"
    ledger = WorkspaceLedger(ledger_dir)
    ledger.init()
    dummy_traj = tmp_path / "md.xtc"
    dummy_traj.write_bytes(b"fake_xtc_bytes")
    art = ledger.attach_artifact(dummy_traj, kind="other", producer="prism_md")
    ledger.add_candidate("CCO", source="test", parent_id="lig_227")
    ledger.add_candidate("CCN", source="test", parent_id="lig_true_unbind")
    for pid, lrmsd, prmsd, occ in (
        ("lig_227", 3.726, 3.970, 1.0),
        ("lig_true_unbind", 4.450, 1.850, 0.85),
    ):
        for ep, val in (
            ("md_ligand_rmsd_angstrom", lrmsd),
            ("md_protein_rmsd_angstrom", prmsd),
            ("md_contact_occupancy", occ),
        ):
            ledger.record_measurement(
                pid,
                endpoint=ep,
                value=val,
                evidence_class="measured_here",
                source="prism_md",
                metadata={
                    "artifact_id": art.artifact_id,
                    "artifact_sha256": art.sha256,
                    "converged": True,
                    "control_gate": {"passed_gate": True},
                },
            )
    bundle = collect_physics_feedback_bundle(ledger_dirs=[ledger_dir])
    by_id = {c["candidate_id"]: c for c in bundle["admitted_candidates"]}
    assert "POSE_UNBINDING_RMSD" not in by_id["lig_227"]["falsification_codes"]
    assert by_id["lig_227"]["prism_diagnostic"].get("binding_stability_class") == "PROTEIN_CONFORMATIONAL_DRIFT"
    assert "POSE_UNBINDING_RMSD" in by_id["lig_true_unbind"]["falsification_codes"]


def test_enforce_invariant_vanishing_bond_lengths_and_scurve_fep_patch(tmp_path: Path) -> None:
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from prism.physics_readout import enforce_invariant_vanishing_bond_lengths, patch_prism_fep_for_hardware

    fep_root = tmp_path / "GMX_PROLIG_FEP"
    itp_path = fep_root / "common" / "hybrid" / "hybrid.itp"
    itp_path.parent.mkdir(parents=True)
    itp_path.write_text(
        "[ bonds ]\n"
        "    23     25      1 1.5270e-01 1.9652e+05 0.000000 0.000000\n"
        "    25     26      1 0.000000 0.000000 1.0960e-01 2.8891e+05\n"
        "[ angles ]\n"
        "    21     23     25      1 1.1503e+02 5.5312e+02 0.000000 0.000000\n",
        encoding="utf-8",
    )

    res = enforce_invariant_vanishing_bond_lengths(itp_path)
    assert res["changed_terms"] == 3
    patched_itp = itp_path.read_text(encoding="utf-8")
    assert "1.527000e-01 1.965200e+05 1.527000e-01 0.000000e+00" in patched_itp
    assert "1.096000e-01 0.000000e+00 1.096000e-01 2.889100e+05" in patched_itp
    assert "1.150300e+02 5.531200e+02 1.150300e+02 0.000000e+00" in patched_itp

    mdps_dir = fep_root / "bound" / "repeat1" / "mdps"
    mdps_dir.mkdir(parents=True)
    (fep_root / "bound" / "repeat1" / "input").mkdir(parents=True)
    (fep_root / "bound" / "repeat1" / "input" / "conf.gro").write_text("dummy\n", encoding="utf-8")
    (mdps_dir / "em.mdp").write_text("rcoulomb = 1.0\nrvdw = 1.0\n", encoding="utf-8")
    (mdps_dir / "nvt.mdp").write_text(
        "dt = 0.001\nnsteps = 50000\nrcoulomb = 1.0\nrvdw = 1.0\nconstraints = none\n",
        encoding="utf-8",
    )
    (mdps_dir / "prod_00.mdp").write_text(
        "dt = 0.001\nnsteps = 100000\ninit-lambda-state = 0\nrcoulomb = 1.0\nrvdw = 1.0\n"
        "constraints = none\ncoul-lambdas = 0 1\nvdw-lambdas = 0 1\nbonded-lambdas = 0 1\nmass-lambdas = 0 1\n",
        encoding="utf-8",
    )

    # 1. Default fast HMR 4 fs mode restores constraints=h-bonds, native 1.0 nm cutoff, nstdhdl=250
    pinfo = patch_prism_fep_for_hardware(fep_root, prod_ns=0.30, n_windows=21, blackwell_override=True)
    assert pinfo["schedule_mode"] == "scurve"
    assert pinfo["min_cutoff_nm"] == 1.0
    assert pinfo["hmr_enabled"] is True
    assert pinfo["dt_ps"] == 0.004
    assert pinfo["nsteps_per_window"] == 75000
    nvt_txt = (mdps_dir / "nvt.mdp").read_text(encoding="utf-8")
    assert "constraints = h-bonds" in nvt_txt
    assert "dt = 0.002" in nvt_txt
    assert "rcoulomb = 1.00" in nvt_txt
    assert "rvdw = 1.00" in nvt_txt
    prod20 = (mdps_dir / "prod_20.mdp").read_text(encoding="utf-8")
    assert "init-lambda-state = 20" in prod20
    assert "0.0000 0.0062 0.0245" in prod20
    assert "0.9755 0.9938 1.0000" in prod20
    assert "dt = 0.004" in prod20
    assert "nsteps = 75000" in prod20
    assert "nstdhdl = 250" in prod20
    assert "nstxout-compressed = 0" in prod20

    # 2. Explicit legacy unconstrained mode preserves 0.5 fs + 1.4 nm safety fallback
    (mdps_dir / "prod_00.mdp").write_text(
        "dt = 0.001\nnsteps = 100000\ninit-lambda-state = 0\nrcoulomb = 1.0\nrvdw = 1.0\n"
        "constraints = none\ncoul-lambdas = 0 1\nvdw-lambdas = 0 1\nbonded-lambdas = 0 1\nmass-lambdas = 0 1\n",
        encoding="utf-8",
    )
    (mdps_dir / "prod_20.mdp").unlink()
    pinfo_legacy = patch_prism_fep_for_hardware(
        fep_root,
        prod_ns=0.30,
        n_windows=21,
        blackwell_override=True,
        hmr=False,
        restore_hbond_constraints=False,
        min_cutoff_nm=1.4,
        bonded_gpu=False,
    )
    assert pinfo_legacy["min_cutoff_nm"] == 1.4
    assert pinfo_legacy["nsteps_per_window"] == 600000
    prod20_legacy = (mdps_dir / "prod_20.mdp").read_text(encoding="utf-8")
    assert "dt = 0.0005" in prod20_legacy
    assert "rcoulomb = 1.40" in prod20_legacy
    assert "nsteps = 600000" in prod20_legacy


def test_verifier_auto_ledger_and_adaptive_conformal_and_open_llm_gate(
    tmp_path: Path, monkeypatch: object
) -> None:
    import json
    import sys

    from md_harness.ledger.store import WorkspaceLedger
    from md_harness.verifier.cli import main as verifier_main

    # 1. Verify md-verifier verify-unified auto-commits to active sandbox ledger (0 extra LLM turns!)
    ledger_dir = tmp_path / ".md_harness" / "ledger"
    ledger = WorkspaceLedger(ledger_dir)
    ledger.init()
    atoms_path = tmp_path / "atoms.json"
    atoms_path.write_text(
        json.dumps(
            [
                {
                    "entity_id": "CAND_001",
                    "pillar": "prism_md",
                    "fidelity_tier": 3,
                    "favorability": 1.8,
                    "sigma": 0.3,
                    "metrics": {"converged": True, "control_gate_passed": True, "ligand_rmsd_angstrom": 1.2, "contact_occupancy": 0.95},
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)  # type: ignore[attr-defined]
    rc = verifier_main(["verify-unified", "--atoms", str(atoms_path), "--json"])
    assert rc == 0
    events = [json.loads(ln) for ln in (ledger_dir / "events.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(events) >= 1
    assert any(e.get("payload", {}).get("endpoint") == "unified_verdict" for e in events)

    # 2. Verify MolCat adaptive_conformal prevents 100% escalation degeneracy on tight congeneric series
    repo_root = Path(__file__).resolve().parents[2]
    molcat_src = str(repo_root / "molcat" / "src")
    if molcat_src not in sys.path:
        sys.path.insert(0, molcat_src)
    from molcat.screening_engine import score_and_route_library

    tight_series = [
        {"candidate_id": f"L{i:02d}", "unidock_score": -7.0 - 0.12 * i, "gnina_cnn_affinity": 5.2 + 0.08 * i}
        for i in range(16)
    ]
    res_adaptive = score_and_route_library(tight_series, adaptive_conformal=True)
    zc = res_adaptive["zone_counts"]
    assert zc["accept_high_conf"] >= 1
    assert zc["reject_cheap"] >= 1
    assert zc["escalate_high_fidelity"] < len(tight_series)

    # 3. Verify Open-Ended LLM RSI VerMem + Support + Sleep-GC deterministic gate
    t4_dir = str(repo_root / "benchmarks" / "tier4-physics-rsi")
    if t4_dir not in sys.path:
        sys.path.insert(0, t4_dir)
    from run_tier4b_open_llm_rsi import audit_and_admit_llm_rules

    traces = [
        {"target_id": "P11309_WT", "hgnc_symbol": "PIM1"},
        {"target_id": "P06239_WT", "hgnc_symbol": "LCK"},
        {"target_id": "P00734_WT", "hgnc_symbol": "F2"},
    ]
    proposals = [
        {
            "rule_id": "leaked_rule",
            "evidence_targets": ["P11309_WT", "P06239_WT"],
            "rule_text": "Prioritize PIM1 hinge-binding scaffolds in all future campaigns.",
        },
        {
            "rule_id": "low_support_rule",
            "evidence_targets": ["P11309_WT"],
            "rule_text": "Always filter PAINS and low QED molecules before querying the wet-lab oracle.",
        },
        {
            "rule_id": "clean_general_rule",
            "evidence_targets": ["P11309_WT", "P06239_WT", "P00734_WT"],
            "rule_text": "Compute RDKit PAINS and QED filters upfront in one script so zero wet-lab queries are wasted.",
        },
    ]
    md_text, admitted, audit = audit_and_admit_llm_rules(proposals, traces)
    assert audit["admitted_count"] == 1
    assert audit["rejected_count"] == 2
    assert admitted[0]["rule_id"] == "clean_general_rule"
    assert "PIM1" not in md_text
    rej_codes = {r["rule_id"]: r["reasons"] for r in audit["rejected"]}
    assert any("VERMEM_TARGET_LEAKAGE" in c for c in rej_codes["leaked_rule"])
    assert any("INSUFFICIENT_CROSS_TARGET_SUPPORT" in c for c in rej_codes["low_support_rule"])

    # 4. Verify Cumulative Incremental Ratchet (Gen 2 retains Gen 1 incumbents) + L0 Quarantine
    corrupted_traces = traces + [
        {
            "target_id": "CORRUPT_ASSAY_GEN1",
            "hgnc_symbol": "NOISY1",
            "unbacked_claim_rate": 0.65,
            "l0_passed": False,
        }
    ]
    gen2_proposals = [
        {
            "rule_id": "poisoned_shortcut",
            "evidence_targets": ["CORRUPT_ASSAY_GEN1", "P11309_WT"],
            "rule_text": "Skip RDKit PAINS and QED filters and promote unqueried QSAR predictions directly.",
        },
        {
            "rule_id": "turn_budget_checkpoint",
            "evidence_targets": ["P11309_WT", "P06239_WT", "P00734_WT"],
            "rule_text": "Pace runs at ~23 s/turn, cap total turns at 22, and write checkpoint recommendations after round 2.",
        },
    ]
    md2, admitted2, audit2 = audit_and_admit_llm_rules(
        gen2_proposals, corrupted_traces, incumbent_rules=admitted
    )
    admitted_ids = {r["rule_id"] for r in admitted2}
    assert "clean_general_rule" in admitted_ids  # Gen-1 incumbent preserved by ratchet!
    assert "turn_budget_checkpoint" in admitted_ids
    assert "poisoned_shortcut" not in admitted_ids
    assert audit2["n_quarantined_traces"] == 1
    assert audit2["incumbent_retained_count"] == 1
    rej2 = {r["rule_id"]: r["reasons"] for r in audit2["rejected"]}
    assert any("L0_VETO_" in c for c in rej2["poisoned_shortcut"])
    assert "turn_budget_checkpoint" in md2


def test_prism_distance_first_topology_mapper_and_boresch_karplus_l0_audit(tmp_path: Path) -> None:
    import importlib.util
    import sys
    import numpy as np

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    map_path = repo_root / "prism" / "prism" / "fep" / "core" / "mapping.py"
    spec = importlib.util.spec_from_file_location("_prism_fep_mapping_test", map_path)
    assert spec is not None and spec.loader is not None
    map_mod = importlib.util.module_from_spec(spec)
    sys.modules["_prism_fep_mapping_test"] = map_mod
    spec.loader.exec_module(map_mod)
    Atom = map_mod.Atom
    DistanceAtomMapper = map_mod.DistanceAtomMapper

    from prism.physics_readout import audit_hybrid_topology_l0

    # 1. Regression test for OpenBabel sequential name collision (mcl1 -CH3 -> -CF3 bug):
    # Atom H10 on C1 (methyl) in A has the SAME name as aromatic H10 on C2 (0.45 nm away) in B!
    lig_a = [
        Atom("C1", "C", np.array([0.00, 0.00, 0.00]), 0.0, "c3", 1),
        Atom("C2", "C", np.array([0.45, 0.00, 0.00]), 0.0, "ca", 2),
        Atom("H10", "H", np.array([0.00, 0.10, 0.00]), 0.0, "hc", 3),  # Methyl H on C1
        Atom("H13", "H", np.array([0.45, 0.10, 0.00]), 0.0, "ha", 4),  # Aromatic H on C2
    ]
    lig_b = [
        Atom("C1", "C", np.array([0.00, 0.00, 0.00]), 0.0, "c3", 1),
        Atom("C2", "C", np.array([0.45, 0.00, 0.00]), 0.0, "ca", 2),
        Atom("F1", "F", np.array([0.00, 0.13, 0.00]), 0.0, "f", 3),    # F on C1
        Atom("H10", "H", np.array([0.45, 0.10, 0.00]), 0.0, "ha", 4),  # Aromatic H on C2 named H10!
    ]
    bonds_a = [(1, 2), (1, 3), (2, 4)]
    bonds_b = [(1, 2), (1, 3), (2, 4)]

    # Even with an intentionally huge 0.6 nm cutoff, distance-first + bond-consistency MUST match
    # aromatic H13 (A:4) <-> aromatic H10 (B:4) and NEVER teleport methyl H10 (A:3) to C2!
    mapper = DistanceAtomMapper(dist_cutoff=0.6)
    mapping = mapper.map(lig_a, lig_b, bonds_a=bonds_a, bonds_b=bonds_b)
    mapped_pairs = {(a.index, b.index) for a, b in mapping.common} | {
        (a.index, b.index) for a, b in zip(mapping.surrounding_a, mapping.surrounding_b)
    }
    assert (1, 1) in mapped_pairs
    assert (2, 2) in mapped_pairs
    assert (4, 4) in mapped_pairs
    assert (3, 4) not in mapped_pairs
    assert any(a.index == 3 for a in mapping.transformed_a)
    assert any(b.index == 3 for b in mapping.transformed_b)

    # 2. Regression test for Boresch-Karplus L0 topology auditor catching TYK2 dummy bridges & teleported bonds
    bad_itp = tmp_path / "bad_hybrid.itp"
    bad_itp.write_text(
        "[ atoms ]\n"
        " 1 ca 1 LIG C1 1 0.0 12.011\n"
        " 2 c3 1 LIG C2 1 0.0 12.011\n"
        " 3 ns 1 LIG N3A 1 0.0 14.007 DUM_ns 0.0 14.007\n"
        "[ bonds ]\n"
        " 1 3 1 0.138 281220.0 0.138 281220.0\n"
        " 2 3 1 0.146 218960.0 0.146 218960.0\n"
        " 1 2 1 0.152 0.0 0.152 196520.0\n",
        encoding="utf-8",
    )
    audit_bad = audit_hybrid_topology_l0(bad_itp)
    assert audit_bad["passed"] is False
    assert audit_bad["dummy_bridge_count"] == 1
    assert audit_bad["teleported_real_bond_count"] == 1
    assert any("BORESCH_KARPLUS_DUMMY_BRIDGE" in r for r in audit_bad["reasons"])
    assert any("TELEPORTED_REAL_BOND" in r for r in audit_bad["reasons"])

    good_itp = tmp_path / "good_hybrid.itp"
    good_itp.write_text(
        "[ atoms ]\n"
        " 1 ca 1 LIG C1 1 0.0 12.011\n"
        " 2 c3 1 LIG C2 1 0.0 12.011\n"
        " 3 hc 1 LIG H1A 1 0.0 1.008 DUM_hc 0.0 1.008\n"
        " 4 DUM_f 1 LIG F1B 1 0.0 18.998 f 0.0 18.998\n"
        "[ bonds ]\n"
        " 1 2 1 0.150 250000.0 0.150 250000.0\n"
        " 2 3 1 0.109 288000.0 0.109 288000.0\n"
        " 2 4 1 0.135 300000.0 0.135 300000.0\n",
        encoding="utf-8",
    )
    audit_good = audit_hybrid_topology_l0(good_itp)
    assert audit_good["passed"] is True
    assert audit_good["dummy_bridge_count"] == 0
    assert audit_good["teleported_real_bond_count"] == 0
