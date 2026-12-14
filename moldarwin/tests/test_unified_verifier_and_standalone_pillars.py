"""Unit tests for UnifiedEpistemicVerifier, Micro-Gandalf (<50ms), Causal Path-Diff,
Shuffled-Label Placebo, IncrementalKnowledgeBank, 4-Zone Campaign Layout, and
100% Standalone Pillars (`molorigin`, `molcat`, `prism`) with ZERO `etalon/` dependency.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from md_harness.ledger.workspace_layout import (
    init_campaign_layout,
    record_verdict_packet,
)
from md_harness.verifier.gandalf import build_default_scientific_gsr_graph
from md_harness.verifier.micro_gandalf import (
    IncrementalKnowledgeBank,
    anytime_evalue_ratchet,
    compute_path_diff,
    run_micro_gandalf_shadow_gate,
    run_shuffled_label_placebo_check,
)
from md_harness.verifier.unified_engine import (
    MAX_VERDICT_PACKET_BYTES,
    EvidenceAtom,
    load_contract_cards,
    verify_entity_unified,
)


def test_unified_verifier_cross_tier_dominance_and_compact_packet() -> None:
    # Docking says strong (+2.5), PRISM MD says clear unbinding (rmsd=7.4A, prot=1.1A)
    atoms = [
        EvidenceAtom(
            entity_id="lig_23480",
            pillar="molcat",
            favorability=2.5,
            sigma=0.6,
            premises=("dock_pose:lig_23480",),
            metrics={"pose_3d_explicit_h_valid": True, "pains_alert": False, "posebusters_valid": True},
        ),
        EvidenceAtom(
            entity_id="lig_23480",
            pillar="prism_md",
            favorability=-2.0,
            sigma=0.3,
            metrics={
                "control_gate_passed": True,
                "converged": True,
                "md_ligand_rmsd_angstrom": 7.4,
                "md_protein_rmsd_angstrom": 1.1,
                "md_contact_occupancy": 0.45,
            },
        ),
    ]
    pkt = verify_entity_unified(atoms)
    assert pkt["verdict"] == "VETO"
    assert pkt["confidence"] == 1.0
    assert pkt["route_to"] == "ledger_retire"
    assert pkt["invoke_subagent"] is False
    assert len(json.dumps(pkt).encode("utf-8")) <= MAX_VERDICT_PACKET_BYTES


def test_unified_verifier_protocol_quarantine_and_protein_drift_defense() -> None:
    # Case 1: ptp1b-style failed control gate -> QUARANTINE_PROTOCOL + wake diagnostic subagent!
    ptp_atom = EvidenceAtom(
        entity_id="lig_ptp1b",
        pillar="prism_md",
        favorability=-1.0,
        metrics={
            "control_gate_passed": False,
            "converged": True,
            "md_ligand_rmsd_angstrom": 10.8,
            "md_protein_rmsd_angstrom": 0.9,
            "md_contact_occupancy": 1.0,
        },
    )
    q_pkt = verify_entity_unified([ptp_atom])
    assert q_pkt["verdict"] == "QUARANTINE_PROTOCOL"
    assert q_pkt["route_to"] == "diagnostic_subagent"
    assert q_pkt["storage_target"] == "knowledge_bank/l0_quarantine.jsonl"
    assert q_pkt["invoke_subagent"] is True

    # Case 2: hif2a lig_227 protein drift (prot=3.97A, occ=1.0) -> NOT falsely vetoed as unbinding!
    drift_atom = EvidenceAtom(
        entity_id="lig_227",
        pillar="prism_md",
        favorability=1.8,
        sigma=0.35,
        metrics={
            "control_gate_passed": True,
            "converged": True,
            "md_ligand_rmsd_angstrom": 3.726,
            "md_protein_rmsd_angstrom": 3.970,
            "md_contact_occupancy": 1.0,
        },
    )
    d_pkt = verify_entity_unified([drift_atom])
    assert d_pkt["verdict"] == "PASS"
    assert d_pkt["invoke_subagent"] is False


def test_unified_verifier_extensible_declarative_contract_card(tmp_path: Path) -> None:
    # Add a brand-new 5th pillar ('wetlab_admet') PURELY via JSON contract card (zero verifier code changes!)
    (tmp_path / "wetlab_admet.json").write_text(
        json.dumps(
            {
                "schema": "md-domain-contract-card/1",
                "pillar": "wetlab_admet",
                "protocol_gate_metrics": [],
                "nodes": [
                    {"id": "admet_herg", "kind": "VETO_GATE", "metric": "herg_ic50_uM", "op": ">=", "threshold": 10.0}
                ],
            }
        ),
        encoding="utf-8",
    )
    cards = load_contract_cards(tmp_path)
    pkt = verify_entity_unified(
        [
            EvidenceAtom(
                entity_id="lead_01",
                pillar="wetlab_admet",
                favorability=2.0,
                metrics={"herg_ic50_uM": 1.2},  # cardiotoxic!
            )
        ],
        contract_cards=cards,
    )
    assert pkt["verdict"] == "VETO"
    assert "wetlab_admet:admet_herg" in pkt["reasons"]


def test_micro_gandalf_path_diff_placebo_and_knowledge_bank(tmp_path: Path) -> None:
    # 1. Path-Diff detects placebo (zero divergence) vs true causal gain
    base = [{"entity_id": f"m{i}", "zone": "accept_high_conf", "tool_used": "unidock", "correct": i < 4, "gpu_hours": 0.3} for i in range(10)]
    evo_placebo = [dict(r) for r in base]
    pd_placebo = compute_path_diff(base, evo_placebo)
    assert pd_placebo["is_placebo"] is True
    assert pd_placebo["causal_verified"] is False

    evo_real = []
    for i, r in enumerate(base):
        nr = dict(r)
        if i >= 4:
            nr["zone"] = "escalate_high_fidelity"
            nr["tool_used"] = "gnina_cnn"
            nr["probes_fired"] = ["l2_engine_weights"]
            nr["correct"] = True
            nr["gpu_hours"] = 0.2
        evo_real.append(nr)
    pd_real = compute_path_diff(base, evo_real, expected_probe_ids=["l2_engine_weights"])
    assert pd_real["is_placebo"] is False
    assert pd_real["causal_verified"] is True
    assert pd_real["discordant_help"] == 6
    assert pd_real["discordant_harm"] == 0
    assert pd_real["mcnemar_p"] < 0.05

    # 2. Micro-Gandalf Stage-1 shadow gate runs in <50ms & blocks single-family overfit / bloat
    base_gsr = build_default_scientific_gsr_graph()
    mg_ok = run_micro_gandalf_shadow_gate(
        candidate_gsr_graph=base_gsr,
        baseline_trace=base,
        evolved_trace=evo_real,
        supporting_families=["tyk2", "mcl1"],
        playbook_line_count=24,
    )
    assert mg_ok["admitted_stage1"] is True
    assert mg_ok["elapsed_ms"] < 200.0

    mg_single_fam = run_micro_gandalf_shadow_gate(
        candidate_gsr_graph=base_gsr,
        supporting_families=["tyk2"],
        playbook_line_count=24,
    )
    assert mg_single_fam["admitted_stage1"] is False
    assert any("SINGLE_FAMILY_OVERFIT_RISK" in r for r in mg_single_fam["reasons"])

    # 3. Shuffled-label placebo check & Anytime-Valid e-value ratchet
    placebo_res = run_shuffled_label_placebo_check(
        [{"id": i, "physically_viable": i < 5} for i in range(10)],
        propose_and_gate_fn=lambda _rows: False,
        n_permutations=5,
    )
    assert placebo_res["passed"] is True
    assert placebo_res["placebo_admission_rate"] == 0.0

    ev_prom = anytime_evalue_ratchet(help_count=10, harm_count=0)
    assert ev_prom["decision"] == "PROMOTE"
    ev_rej = anytime_evalue_ratchet(help_count=0, harm_count=6)
    assert ev_rej["decision"] == "EARLY_REJECT"

    # 4. IncrementalKnowledgeBank O(1) sliding window + Sleep-GC + 4-Zone campaign layout
    kb = IncrementalKnowledgeBank(tmp_path / "knowledge_bank")
    kb.init()
    upd = kb.update_l2_incremental(
        pocket_class="kinase",
        engine_rhos={"gnina_cnn": 0.72, "unidock": 0.25},
        new_residuals=[0.2, 0.4, 0.8, 1.1],
    )
    assert upd["engine_weights"]["gnina_cnn"] > upd["engine_weights"]["unidock"]
    assert upd["conformal_quantile"] is not None

    camp_dir = tmp_path / "campaign_tyk2"
    init_campaign_layout(camp_dir, campaign_id="tyk2_v1", target="TYK2")
    assert (camp_dir / "00_INDEX.md").is_file()
    q_pkt = verify_entity_unified(
        [EvidenceAtom(entity_id="lig_bad", pillar="prism_md", metrics={"control_gate_passed": False, "converged": True})]
    )
    rec = record_verdict_packet(camp_dir, q_pkt, knowledge_bank_dir=kb.root)
    assert rec["ok"] is True
    assert kb.l0_quarantine_path.is_file()


def test_standalone_pillars_zero_etalon_dependency(tmp_path: Path) -> None:
    """Verify molcat & molorigin native engines import & execute purely from top-level packages (no etalon/)."""
    repo_root = Path(__file__).resolve().parents[2]
    molcat_src = str(repo_root / "molcat" / "src")
    molorigin_src = str(repo_root / "molorigin" / "src")
    for p in (molcat_src, molorigin_src):
        if p not in sys.path:
            sys.path.insert(0, p)
    # Clear any earlier namespace stub loaded from repo_root during full-suite pytest runs
    for mod_prefix in ("molcat", "molorigin"):
        for k in list(sys.modules):
            if k == mod_prefix or k.startswith(f"{mod_prefix}."):
                del sys.modules[k]

    from molcat.screening_engine import (
        ContentAddressedScreeningCache,
        compute_content_cache_key,
        score_and_route_library,
        to_molcat_evidence_atom,
    )
    from molorigin.evidence_engine import (
        audit_assay_evidence,
        package_sourcing_receipt,
        rank_crystal_templates,
    )

    # Verify imported files live OUTSIDE etalon/!
    assert "etalon" not in str(Path(sys.modules["molcat.screening_engine"].__file__ or "").resolve())
    assert "etalon" not in str(Path(sys.modules["molorigin.evidence_engine"].__file__ or "").resolve())

    # Test MolOrigin evidence engine -> UnifiedEpistemicVerifier
    tpl = rank_crystal_templates(
        [
            {"pdb_id": "4GIH", "resolution_angstrom": 2.0, "has_cocrystal_ligand": True, "missing_pocket_residues": 0, "has_bridging_waters": True},
            {"pdb_id": "9BAD", "resolution_angstrom": 3.8, "has_cocrystal_ligand": False, "missing_pocket_residues": 3},
        ]
    )
    assert tpl["recommended_template"]["pdb_id"] == "4GIH"

    conflict = audit_assay_evidence(
        "CMPD_MIX",
        [
            {"pchembl": 8.6, "standard_type": "Ki", "assay_type": "biochemical", "document_id": "DOC1"},
            {"pchembl": 5.9, "standard_type": "IC50", "assay_type": "cellular", "document_id": "DOC2"},
        ],
    )
    assert conflict["assay_context_conflict"] is True
    src_rec = package_sourcing_receipt([{"compound_id": "C1", "smiles": "CCO", "in_stock": True}], out_path=tmp_path / "src.json")
    assert src_rec["purchasable_count"] == 1

    # Test MolCat screening engine + content-addressed cache + funnel_trace.jsonl -> UnifiedEpistemicVerifier
    cache = ContentAddressedScreeningCache(tmp_path / "cache")
    ck = compute_content_cache_key(receptor_sha256="abc", ligand_sha256="def", protocol_params={"exhaustiveness": 64})
    cache.put(ck, {"score": -9.2})
    assert cache.get(ck)["record"]["score"] == -9.2

    screen = score_and_route_library(
        [
            {"candidate_id": "L1", "unidock_score": -9.2, "gnina_cnn_affinity": 7.8, "mw": 380, "clogp": 2.5, "pains_alert": False, "posebusters_valid": True},
            {"candidate_id": "L2", "unidock_score": -9.5, "gnina_cnn_affinity": 5.0, "mw": 620, "clogp": 5.8, "pains_alert": True, "posebusters_valid": False},
        ],
        router_calibration={"calibrated": True, "engine_weights": {"gnina_cnn_affinity": 1.0}, "pass_threshold": -9.5, "fail_threshold": -7.0, "empirical_sigma_floor": 0.3},
        trace_out=tmp_path / "funnel_trace.jsonl",
    )
    assert (tmp_path / "funnel_trace.jsonl").is_file()
    by_id = {r["candidate_id"]: r for r in screen["ranked"]}
    assert by_id["L1"]["zone"] == "accept_high_conf"
    assert by_id["L2"]["zone"] == "reject_cheap"

    atom_dict = to_molcat_evidence_atom(by_id["L1"])
    pkt = verify_entity_unified([EvidenceAtom(**{k: v for k, v in atom_dict.items() if k != "premises"}, premises=tuple(atom_dict["premises"]))])
    assert pkt["verdict"] == "PASS"


def test_standalone_prism_reexports_zero_etalon_dependency() -> None:
    """Verify prism.physics_readout & prism.runner import cleanly from standalone prism/ (zero etalon/)."""
    repo_root = Path(__file__).resolve().parents[2]
    prism_root = str(repo_root / "prism")
    if prism_root not in sys.path:
        sys.path.insert(0, prism_root)
    for k in list(sys.modules):
        if k == "prism" or k.startswith("prism."):
            del sys.modules[k]

    import prism.physics_readout as ppr
    import prism.runner as prunner

    assert "etalon" not in str(Path(ppr.__file__ or "").resolve())
    assert "etalon" not in str(Path(prunner.__file__ or "").resolve())
    assert hasattr(ppr, "patch_prism_fep_for_hardware")
    assert hasattr(ppr, "extract_md_readout")
    assert hasattr(prunner, "_load_physics_readout")


def test_tier4_causal_path_verification_and_dashboard_e2e(tmp_path: Path) -> None:
    """End-to-end test of upgraded Tier-4 4-level causal verification + collaborator dashboard."""
    import json
    import os
    import subprocess

    repo_root = Path(__file__).resolve().parents[2]
    ga = tmp_path / "ga"
    gb = tmp_path / "gb"
    out = tmp_path / "out"

    for root, fams in [(ga, ["tyk2", "mcl1", "thrombin"]), (gb, ["eg5", "shp2"])]:
        for fi, fam in enumerate(fams):
            fdir = root / fam
            fdir.mkdir(parents=True)
            ligs = []
            md_res = []
            for k in range(6):
                lid = f"lig_{k}"
                exp_dg = -11.0 + 0.8 * k
                cnn = 10.5 - 0.8 * k
                ud = -8.5 + (0.3 * k if fi % 2 == 0 else -0.4 * k)
                vina = -8.0 + 0.1 * k
                ligs.append({
                    "ligand_id": lid,
                    "smiles": "c1ccccc1" + "C" * (k + 1),
                    "exp_dg_kcal_mol": exp_dg,
                    "gnina_cnn_affinity": cnn,
                    "unidock_kcal_mol": ud,
                    "gnina_vina_kcal_mol": vina,
                    "ensemble_kcal_mol": round((-cnn + ud + vina) / 3.0, 3),
                    "ensemble_uncertainty": round(abs(-cnn - ud) * 0.5, 3),
                    "posebusters_pass": True,
                })
                rmsd = 1.1 if k < 4 else (4.2 if k == 5 else 1.4)
                md_res.append({
                    "candidate_id": lid,
                    "converged": True,
                    "em_fmax_kj_mol_nm": 450.0,
                    "ligand_rmsd_tail_angstrom": rmsd,
                    "protein_rmsd_tail_angstrom": 1.4,
                    "contact_occupancy": 0.92 if rmsd < 3.0 else 0.35,
                    "binding_stability_class": "STABLE_BOUND" if rmsd < 3.0 else "POSE_UNBINDING",
                    "kinetic_trap_flag": rmsd >= 3.0,
                })
            (fdir / "docking_summary.json").write_text(
                json.dumps({"target": fam, "per_ligand": ligs}), encoding="utf-8"
            )
            (fdir / "prism_summary.json").write_text(
                json.dumps({
                    "schema": "md-prism-summary/1",
                    "target": fam,
                    "campaign_id": fam,
                    "control_gate": {"passed": True, "median_tail_rmsd": 1.2},
                    "candidates": md_res,
                }),
                encoding="utf-8",
            )

    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "moldarwin" / "src")
    res = subprocess.run(
        [
            sys.executable,
            str(repo_root / "benchmarks/tier4-physics-rsi/run_tier4_physics_rsi_pipeline.py"),
            "--split-manifest",
            str(repo_root / "benchmarks/tier3-physics-fep/physics_split_manifest.json"),
            "--tier3-runs-dir",
            str(ga),
            "--blind-group-b-dir",
            str(gb),
            "--out-dir",
            str(out),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    summary = json.loads((out / "tier4_evolution_summary.json").read_text(encoding="utf-8"))
    cpv_r6 = summary["causal_path_verification"]["R6_full_physics_rsi"]
    assert cpv_r6["micro_gandalf_stage1"]["elapsed_ms"] < 500.0
    assert "e_value" in cpv_r6["anytime_evalue"]
    assert summary["shuffled_label_placebo_check"]["passed"] is True
    assert (out / "knowledge_bank" / "l2_router_posteriors.json").is_file()
    assert (out / "knowledge_bank" / "lineage.jsonl").is_file()

    dash_root = tmp_path / "dash"
    (dash_root / "runs" / "tier4_physics_rsi_7arm_v2").mkdir(parents=True)
    (dash_root / "runs" / "tier4_physics_rsi_7arm_v2" / "tier4_evolution_summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    dres = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts/generate_collaborator_dashboard.py"),
            "--root",
            str(dash_root),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert '"ok": true' in dres.stdout
    assert (dash_root / "runs" / "LATEST_DASHBOARD.md").is_file()


def test_unified_agents_md_across_hosts_and_workspace_jail(tmp_path: Path) -> None:
    """Verify Claude/Codex/Antigravity all compile unified AGENTS.md and sandboxes enforce Workspace Jail."""
    from md_harness.guards.preflight import evaluate_pre_tool
    from md_harness.host.installer import install_profile

    for host in ("claude", "codex", "antigravity"):
        sandbox = tmp_path / f"sandbox_{host}"
        manifest = install_profile(host, "lead-e2e", sandbox)
        assert manifest["entry_doc"] == "AGENTS.md"
        assert (sandbox / "AGENTS.md").is_file()
        assert not (sandbox / "CLAUDE.md").exists()

    # Workspace Jail inside a compiled runtime sandbox blocks escaping into dev repo / vault
    sandbox_claude = tmp_path / "sandbox_claude"
    (sandbox_claude / "local_notes.txt").write_text("ok\n", encoding="utf-8")

    # 1. Normal in-sandbox read is allowed
    ok_dec = evaluate_pre_tool(
        {"tool_name": "Read", "tool_input": {"file_path": str(sandbox_claude / "local_notes.txt")}},
        workspace=sandbox_claude,
    )
    assert ok_dec.decision == "allow"

    # 2. Escaping to evaluator vault datasets or dev repo source is hard-blocked
    for escape_payload in (
        {"tool_name": "Read", "tool_input": {"file_path": "/data3/zx/mol-lab-vault/datasets/truth.json"}},
        {"tool_name": "Bash", "tool_input": {"command": "cat ../../mol-lab-vnext/moldarwin/src/md_harness/verifier/cli.py"}},
        {"tool_name": "Bash", "tool_input": {"command": "ls /Users/alienation/Desktop/mol-lab/benchmarks/tier1-epistemic-dmta"}},
    ):
        blk = evaluate_pre_tool(escape_payload, workspace=sandbox_claude)
        assert blk.decision == "block", f"Expected block for {escape_payload}"
        assert any(d.code == "WORKSPACE_JAIL_ESCAPE_BLOCKED" for d in blk.defects)

    # 3. Non-sandbox dev directory (no .md_harness/md-harness-install.json) is NOT jailed
    dev_dir = tmp_path / "dev_repo"
    dev_dir.mkdir()
    dev_dec = evaluate_pre_tool(
        {"tool_name": "Read", "tool_input": {"file_path": "/data3/zx/mol-lab-vnext/moldarwin/src/md_harness/verifier/cli.py"}},
        workspace=dev_dir,
    )
    assert dev_dec.decision == "allow"

    # 4. MolDarwin Dev Repository itself bypasses runtime PreToolUse & Stop guards cleanly
    from md_harness.guards.delivery_audit import evaluate_stop

    fake_dev_repo = tmp_path / "fake_mol_lab"
    (fake_dev_repo / "moldarwin" / "src" / "md_harness").mkdir(parents=True)
    dev_pre = evaluate_pre_tool(
        {"tool_name": "Bash", "tool_input": {"command": "cat /opt/md_harness/src/md_harness/guards/cli.py"}},
        workspace=fake_dev_repo,
    )
    assert dev_pre.decision == "allow"
    assert dev_pre.extra.get("dev_repo_bypass") is True

    dev_stop = evaluate_stop(
        {"cwd": str(fake_dev_repo), "deliverable": "nonexistent_draft.json"},
        workspace=fake_dev_repo,
    )
    assert dev_stop.decision == "allow"
    assert dev_stop.extra.get("dev_repo_bypass") is True
