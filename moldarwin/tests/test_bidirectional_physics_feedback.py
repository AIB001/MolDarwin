"""Replay the same offline observations through PRISM, RSI and both upstream roles."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from md_harness.bridges.prism_to_cat import build_prism_to_cat_handoff
from md_harness.evo.physics_rsi import run_multilevel_physics_rsi


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _observations():
    rows = [
        {"parent_id": "p", "ddg_kcal_mol": -1.6, "ddg_err_kcal_mol": 0.2},
        {"parent_id": "n", "ddg_kcal_mol": 2.5, "ddg_err_kcal_mol": 0.1},
        {"parent_id": "quiet", "simulation_ns": 5},
        {"parent_id": "stable", "rmsd_nm": 0.18, "contact_occupancy": 0.91},
        {
            "parent_id": "diag",
            "method": "MM/PBSA",
            "quality_passed": True,
            "metrics": {"mmpbsa_kcal_mol": -60},
        },
        {"parent_id": "failed", "ddg_kcal_mol": 2.5, "converged": False},
        {"parent_id": "mixed", "ddg_kcal_mol": -1.8, "ddg_err_kcal_mol": 0.1},
        {"parent_id": "mixed", "ddg_kcal_mol": 2.5, "converged": False},
        {"parent_id": "conflict", "ddg_kcal_mol": -1.8, "ddg_err_kcal_mol": 0.1},
        {"parent_id": "conflict", "ddg_kcal_mol": 2.5, "ddg_err_kcal_mol": 0.1},
        {"parent_id": "split", "ligand_rmsd_angstrom": 0.1},
        {"parent_id": "split", "contact_occupancy": 0.1},
        {"parent_id": "uncertain", "fep_ddg_kcal_mol": -1, "ddg_err_kcal_mol": 3},
        {"parent_id": "wide", "ddg_kcal_mol": -1, "uncertainty": 3},
        {"parent_id": "adverse", "dg_kcal_mol": 1.0, "dg_err": 0.1},
        {"parent_id": "adverse", "dg_kcal_mol": -1.0, "dg_err": 0.1},
        {"parent_id": "ctrl", "ddg_kcal_mol": -2, "control_gate": {"passed_gate": False}},
    ]
    return {
        "schema": "md-prism-summary/1",
        "records": [{"producer_tools": ["gpu-dock"], "converged": True, **row} for row in rows],
    }


def _directions(feedback):
    return {r["parent_id"]: r["direction"] for r in feedback["candidate_feedback"]}


def test_feedback_directions_across_summary_bridge_and_ledger(tmp_path):
    summary = _write(tmp_path / "summary.json", _observations())
    ledger = tmp_path / "ledger"
    handoff = build_prism_to_cat_handoff(summary_paths=[summary], ledger_dir=ledger)
    assert handoff["ok"], handoff["errors"]
    bridge = _write(tmp_path / "bridge.json", handoff)
    expected = {
        "p": "positive",
        "n": "negative",
        "quiet": "review",
        "stable": "positive",
        "diag": "review",
        "failed": "review",
        "mixed": "positive",
        "conflict": "review",
        "split": "review",
        "uncertain": "review",
        "wide": "review",
        "adverse": "negative",
        "ctrl": "review",
    }
    assert _directions(handoff["dmta_feedback"]) == expected
    for args in (
        {"handoff_paths": [summary]},
        {"handoff_paths": [bridge]},
        {"ledger_dirs": [ledger]},
    ):
        report = run_multilevel_physics_rsi(
            **args, levels=["L0", "L2"], output_dir=tmp_path / "out"
        )
        fb = report["dmta_feedback"]
        assert _directions(fb) == expected, args
        assert fb["molcat_veto_gates"]["excluded_parent_ids"] == ["adverse", "n"]
        assert fb["positive_parent_ids"] == ["mixed", "p", "stable"]
        assert fb["validated_fep_winners"] == ["mixed", "p"]
        assert all(row["evidence"][0]["source"] for row in fb["candidate_feedback"])
        assert json.loads(Path(report["written_files"]["dmta_feedback"]).read_text()) == fb
        if args == {"handoff_paths": [summary]}:
            rewards = report["l2"]["ucb_tool_rewards"]
            assert {r["candidate_id"]: r["passed"] for r in rewards} == {
                k: v == "positive" for k, v in expected.items() if v != "review"
            }


def test_one_rsi_file_drives_both_roles(tmp_path):
    cascade = pytest.importorskip("molcat.cascade")
    origin = pytest.importorskip("molorigin.workflows.feedback")
    summary = _write(tmp_path / "summary.json", _observations())
    report = run_multilevel_physics_rsi(handoff_paths=[summary], levels=["L0"], output_dir=tmp_path)
    feedback = Path(report["written_files"]["dmta_feedback"])
    _, intent = cascade.build_intent_cascade(prism_feedback=feedback)
    assert intent["prism_feedback"]["positive_parent_ids"] == ["mixed", "p", "stable"]
    assert intent["prism_feedback"]["excluded_parent_ids"] == ["adverse", "n"]
    directions = _directions(report["dmta_feedback"])
    reviewed = _write(
        tmp_path / "bundle/evidence/reviewed.json",
        {"candidates": [{"candidate_id": "src-" + pid} for pid in directions]},
    )
    before = reviewed.read_bytes()
    mapping = tmp_path / "shortlist.tsv"
    mapping.write_text(
        "parent_id\tsource_id\n" + "".join(f"{pid}\tsrc-{pid}\n" for pid in directions)
    )
    queue = origin.review_feedback(tmp_path / "bundle", feedback, shortlist=mapping)["queue"]
    assert {q["parent_id"]: q["direction"] for q in queue} == directions
    assert all(q["source_ids"] == ["src-" + q["parent_id"]] for q in queue)
    assert reviewed.read_bytes() == before


def test_reused_parent_and_file_names_are_separate_campaigns(tmp_path):
    paths = [
        _write(
            tmp_path / folder / "summary.json",
            {"records": [{"parent_id": "same", "ddg": ddg, "ddg_err": 0.1, "converged": True}]},
        )
        for folder, ddg in (("a", -2.0), ("b", 3.0))
    ]
    run_multilevel_physics_rsi(handoff_paths=paths[:1], output_dir=tmp_path, levels=["L0"])
    report = run_multilevel_physics_rsi(handoff_paths=paths, output_dir=tmp_path, levels=["L0"])
    assert report["dmta_feedback"] is None
    index = json.loads((tmp_path / "dmta_feedback.json").read_text())
    assert index["schema"] == "md-dmta-feedback-index/1"
    files = index["campaign_files"]
    assert len(files) == 2
    assert {_directions(json.loads(Path(p).read_text()))["same"] for p in files.values()} == {
        "positive",
        "negative",
    }


@pytest.mark.parametrize(
    "audit",
    [
        {"dummy_bridge_count": 1},
        {"zero_length_vanishing_bond_count": 1},
        {"passed": False},
        {"passed": True, "net_charge_change": 0.01},
    ],
)
def test_topology_veto_is_consistent_across_inputs(tmp_path, audit):
    raw = _write(
        tmp_path / "source.json",
        {"records": [{"parent_id": "p", "ddg": -2, "converged": True, "topology_l0_audit": audit}]},
    )
    ledger = tmp_path / "ledger"
    handoff = build_prism_to_cat_handoff(summary_paths=[raw], ledger_dir=ledger)
    bridge = _write(tmp_path / "handoff.json", handoff)
    assert _directions(handoff["dmta_feedback"]) == {"p": "review"}
    for args in ({"handoff_paths": [raw]}, {"handoff_paths": [bridge]}, {"ledger_dirs": [ledger]}):
        report = run_multilevel_physics_rsi(**args, levels=["L0", "L2"])
        assert _directions(report["dmta_feedback"]) == {"p": "review"}
        (row,) = report["l0_bundle"]["rejected_l0_candidates"]
        assert any(reason.startswith("TOPOLOGY_") for reason in row["l0_rejection_reasons"])
        assert not report["l2"]["ucb_tool_rewards"]


def test_task_history_finds_the_owning_role():
    from md_harness.evo.sop_compiler import recommend_scientific_tools

    commands = {
        "md-stability": ("prism", "prism-runner md --config test.yaml"),
        "fep-alchemical": ("prism", "prism-runner fep --fep-mode repex"),
        "review-feedback": ("molorigin", "molorigin review-feedback BUNDLE"),
        "init-cascade": ("molcat", "molcat init-cascade --prism-feedback file"),
    }
    recs = recommend_scientific_tools(
        [
            "parameterized_topology_3d",
            "equilibrated_trajectory_3d",
            "reviewed_bundle",
            "dmta_feedback",
            "screening_intent",
        ],
        history=[{"tool": command, "reward": 0.7} for role, command in commands.values()],
    )
    assert {r["tool_id"]: (r["pillar"], r["trials"]) for r in recs if r["tool_id"] in commands} == {
        key: (role, 1) for key, (role, _) in commands.items()
    }


def test_fitness_never_promotes_a_review_only_survivor(tmp_path):
    from md_harness.evo.pareto import extract_physics_campaign_fitness

    summary = _write(
        tmp_path / "input.json",
        {"records": [{"parent_id": "p", "simulation_ns": 10, "converged": True}]},
    )
    bridge = build_prism_to_cat_handoff(summary_paths=[summary])
    rsi = run_multilevel_physics_rsi(handoff_paths=[summary], levels=["L0"])
    campaign = {
        "schema": "md-dmta-campaign/1",
        "ok": True,
        "survivor_ids": ["p"],
        "survivors": [{"parent_id": "p", "has_measured_here": True}],
        "dmta_feedback": bridge["dmta_feedback"],
    }
    for source in (
        campaign,
        {**campaign, "stages": {"prism_to_cat": bridge}},
        bridge,
        rsi,
        rsi["dmta_feedback"],
    ):
        fitness = extract_physics_campaign_fitness(source)
        assert fitness["primary"] == fitness["passed"] == 0


def test_rejected_campaign_priority_reaches_both_specialists(tmp_path):
    cascade = pytest.importorskip("molcat.cascade")
    origin = pytest.importorskip("molorigin.workflows.feedback")
    summary = _write(
        tmp_path / "input.json",
        {
            "records": [
                {"parent_id": "p", "ddg": -2, "ddg_err": 0.1, "converged": True},
                {"parent_id": "n", "ddg": 3, "ddg_err": 0.1, "converged": True},
            ]
        },
    )
    bridge = build_prism_to_cat_handoff(summary_paths=[summary])
    campaign = _write(
        tmp_path / "campaign.json",
        {
            "schema": "md-dmta-campaign/1",
            "ok": True,
            "campaign_id": "one",
            "survivor_ids": [],
            "round2_retriage": {"priority_review_ids": []},
            "dmta_feedback": bridge["dmta_feedback"],
            "stages": {"prism_to_cat": bridge},
        },
    )
    reviewed = _write(
        tmp_path / "reviewed.json", {"candidates": [{"candidate_id": "p"}, {"candidate_id": "n"}]}
    )
    rsi = run_multilevel_physics_rsi(campaign_paths=[campaign], levels=["L0"], output_dir=tmp_path)
    for path in (campaign, Path(rsi["written_files"]["dmta_feedback"])):
        _, intent = cascade.build_intent_cascade(prism_feedback=path)
        assert intent["prism_feedback"]["positive_parent_ids"] == []
        assert intent["prism_feedback"]["excluded_parent_ids"] == ["n"]
        queue = origin.review_feedback(reviewed, path)["queue"]
        assert {q["parent_id"]: q["direction"] for q in queue} == {"p": "review", "n": "negative"}


@pytest.mark.parametrize(
    "metrics",
    [
        {"ddg": 3.5, "uncertainty": 3, "converged": True},
        {"ddg": -2, "converged": True},
        {"ddg": 3, "converged": True},
        {"ddg": -2, "uncertainty": 0, "converged": True},
        {"ddg": -2, "uncertainty": "unknown", "converged": True},
        {"ddg": 5},
        {"ligand_rmsd_angstrom": 6},
    ],
)
def test_unresolved_signals_never_trigger_veto_or_priority(tmp_path, metrics):
    summary = _write(tmp_path / "summary.json", {"records": [{"parent_id": "p", **metrics}]})
    bridge = build_prism_to_cat_handoff(summary_paths=[summary], ledger_dir=tmp_path / "ledger")
    rsi = run_multilevel_physics_rsi(handoff_paths=[summary], levels=["L0", "L2"])
    for feedback in (bridge["dmta_feedback"], rsi["dmta_feedback"]):
        assert _directions(feedback) == {"p": "review"}
        assert not feedback["molcat_veto_gates"]["excluded_parent_ids"]
        assert not feedback["positive_parent_ids"]
    assert not rsi["l2"]["ucb_tool_rewards"]
