"""PRISM endpoints can rank comparable candidates without making binding claims."""

from __future__ import annotations

import json

import pytest
from test_bridges import _make_3d_h_sdf_record
from test_prism_method_evidence import phys

from md_harness.bridges.campaign import run_dmta_campaign
from md_harness.bridges.prism_to_cat import build_prism_to_cat_handoff
from md_harness.evo.physics_rsi import run_multilevel_physics_rsi


def _record(root, pid, value, protocol=None):
    root.mkdir(exist_ok=True, parents=True)
    (root / "FINAL_RESULTS_MMPBSA.dat").write_text(f"DELTA TOTAL {value} 0.1\n")
    (root / "mmpbsa.in").write_text("settings")
    return phys.extract_method_readout("mmpbsa", root, parent_id=pid, mmpbsa_protocol=protocol)


def _summary(path, *rows):
    data = phys.compile_prism_bridge_summary(method_readouts=list(rows))
    path.write_text(json.dumps(data))
    return path


def test_pb_scores_match_raw_bridge_ledger_and_molcat(tmp_path):
    a = _record(tmp_path / "a", "a", -10)
    path = _summary(
        tmp_path / "raw.json",
        a,
        _record(tmp_path / "b", "b", -15),
        _record(tmp_path / "repeat", "a", -12),
        a,
    )
    ledger = tmp_path / "ledger"
    bridge = build_prism_to_cat_handoff(summary_paths=[path], ledger_dir=ledger)
    assert bridge["ok"]
    shared = tmp_path / "bridge.json"
    shared.write_text(json.dumps(bridge))
    feedback = bridge["dmta_feedback"]
    scores = feedback["mmpbsa_scores"]
    assert [(s["parent_id"], s["score_kcal_mol"], s["n_observations"]) for s in scores] == [
        ("a", -11, 2),
        ("b", -15, 1),
    ]
    assert len({s["protocol_id"] for s in scores}) == 1
    assert (
        feedback["positive_parent_ids"]
        == feedback["molcat_veto_gates"]["excluded_parent_ids"]
        == []
    )
    assert not feedback["validated_fep_winners"]
    assert all(r["codes"] == ["MMPBSA_SCORE_ONLY"] for r in feedback["candidate_feedback"])
    for args in ({"handoff_paths": [path]}, {"handoff_paths": [shared]}, {"ledger_dirs": [ledger]}):
        report = run_multilevel_physics_rsi(
            **args, levels=["L0", "L2"], output_dir=tmp_path / "rsi"
        )
        assert report["dmta_feedback"]["mmpbsa_scores"] == scores
        assert report["l2"]["ucb_tool_rewards"] == []
        assert not report["l0_bundle"]["admitted_candidates"]
        assert not report["dmta_feedback"]["falsification_events"]
    cascade = pytest.importorskip("molcat.cascade")
    cfg, info = cascade.build_intent_cascade(
        prism_feedback=tmp_path / "rsi/dmta_feedback.json", include_docking=False
    )
    assert info["prism_feedback"]["mmpbsa_scores"] == scores
    plan = cascade.lower_cascade(cfg, allow_missing_library=True)
    step = next(s for s in plan.pipeline.stages if s.id == "shortlist_select")
    assert [r["score_kcal_mol"] for r in step.config["mmpbsa_scores"]] == [-11, -15]


@pytest.mark.parametrize("change", ["sampling", "backend", "protocol", "unlabelled", "settings"])
def test_protocol_mismatch_is_not_ranked(tmp_path, change):
    a = _record(tmp_path / "a", "a", -10, "set" if change != "unlabelled" else None)
    b = _record(tmp_path / "b", "b", -25, "set" if change != "unlabelled" else None)
    meta = b["metadata"]
    if change == "sampling":
        meta.update(sampling="trajectory", trajectory_ns=2)
    if change == "backend":
        meta["backend"] = "MMPBSA.py"
    if change == "protocol":
        meta["mmpbsa_protocol"] = "other"
    if change == "settings":
        meta["artifacts"][1]["sha256"] = "a" * 64
    paths = [_summary(tmp_path / "a.json", a), _summary(tmp_path / "b.json", b)]
    feedback = build_prism_to_cat_handoff(summary_paths=paths)["dmta_feedback"]
    assert feedback["mmpbsa_status"] == "incompatible_protocols"
    assert feedback["mmpbsa_scores"] == []


@pytest.mark.parametrize(
    "change", ["status", "quality", "control", "sha", "units", "method", "std"]
)
def test_rejected_scores_never_affect_triage(tmp_path, change):
    row = _record(tmp_path / "a", "a", -99)
    if change == "status":
        row["status"] = "failed"
    if change == "quality":
        row["quality_passed"] = False
    if change == "control":
        row["control_gate_passed"] = False
    if change == "units":
        row["unit"] = "kJ/mol"
    if change == "sha":
        row["metadata"]["artifacts"][0]["sha256"] = "bad"
    if change == "method":
        row["method"] = "mmgbsa"
    if change == "std":
        row["metrics"]["mmpbsa_std"] = -1
    path = _summary(tmp_path / "summary.json", row)
    bridge = build_prism_to_cat_handoff(summary_paths=[path])
    rsi = run_multilevel_physics_rsi(handoff_paths=[path], levels=["L0"])
    for report in (bridge, rsi):
        assert not report["dmta_feedback"].get("mmpbsa_scores")
        assert not report["dmta_feedback"]["positive_parent_ids"]


def test_campaign_reorders_scored_slots_without_overriding_fep_or_router(tmp_path):
    sdf = tmp_path / "input.sdf"
    sdf.write_text(
        "".join(
            _make_3d_h_sdf_record(pid, smiles="C", score=-2 if pid == "e" else -9, uncertainty=0.1)
            for pid in "abcdef"
        )
    )
    rows = [
        _record(tmp_path / pid, pid, score, "same")
        for pid, score in (("a", -8), ("c", -18), ("d", -40), ("e", -32), ("f", -3))
    ]
    path = _summary(tmp_path / "scores.json", *rows)
    strong = tmp_path / "fep.json"
    strong.write_text(
        json.dumps(
            {
                "records": [
                    {"parent_id": "f", "converged": True, "ddg": -2, "ddg_err": 0.1},
                    {"parent_id": "d", "converged": True, "ddg": 3, "ddg_err": 0.1},
                ]
            }
        )
    )
    result = run_dmta_campaign(
        output_dir=tmp_path / "campaign",
        ledger_dir=tmp_path / "ledger",
        round1_candidates=[sdf],
        prism_summary_paths=[path, strong],
        pass_threshold=-7.5,
        fail_threshold=-5.0,
        higher_is_better=False,
    )
    assert result["ok"], result["errors"]
    assert result["survivor_ids"] == ["f", "c", "b", "a"]
    assert result["round2_retriage"]["priority_review_ids"] == ["f"]
    assert result["round2_retriage"]["mmpbsa_scored_ids"] == ["f", "c", "a"]
    assert result["round2_retriage"]["soft_router_override_ids"] == []
    assert result["dmta_feedback"]["molcat_veto_gates"]["excluded_parent_ids"] == ["d"]
    rsi = run_multilevel_physics_rsi(campaign_paths=[tmp_path / "campaign"], levels=["L0"])
    assert {s["parent_id"] for s in rsi["dmta_feedback"]["mmpbsa_scores"]} == {"a", "c", "f"}


def test_pmf_readout_keeps_path_metrics_out_of_affinity_and_pb_scores(tmp_path):
    u = tmp_path / "umbrella"
    u.mkdir()
    (u / "pmf.xvg").write_text("0 1\n1 0\n2 5\n3 2\n")
    (u / "histo.xvg").write_text("0 1 1\n1 1 2\n")
    record = phys.extract_method_readout("pmf", tmp_path, parent_id="p")
    path = _summary(tmp_path / "profile.json", record)
    bridge = build_prism_to_cat_handoff(summary_paths=[path])
    metrics = {m["endpoint"]: m["value"] for m in bridge["measurements"]}
    assert metrics["pmf_well_depth_kcal_mol"] == 2
    assert metrics["pmf_barrier_kcal_mol"] == 5
    assert "fep_ddg_kcal_mol" not in metrics
    assert not bridge["dmta_feedback"].get("mmpbsa_scores")
    assert not bridge["dmta_feedback"]["validated_fep_winners"]
    assert not bridge["dmta_feedback"]["molcat_veto_gates"]["excluded_parent_ids"]


def test_label_combines_separate_reports_but_cannot_mask_receptor_change(tmp_path):
    a = _record(tmp_path / "a", "a", -10, "same")
    b = _record(tmp_path / "b", "b", -15, "same")
    for record in [a, b]:
        record["metadata"]["mmpbsa_input_hashes"] = {"receptor": "1" * 64}
    left = _summary(tmp_path / "a.json", a)
    right = _summary(tmp_path / "b.json", b)
    feedback = build_prism_to_cat_handoff(summary_paths=[left, right])["dmta_feedback"]
    assert feedback["mmpbsa_status"] == "comparable"
    assert len(feedback["mmpbsa_scores"]) == 2
    b["metadata"]["mmpbsa_input_hashes"] = {"receptor": "2" * 64}
    right = _summary(tmp_path / "b.json", b)
    feedback = build_prism_to_cat_handoff(summary_paths=[left, right])["dmta_feedback"]
    assert feedback["mmpbsa_status"] == "incompatible_protocols"
    assert not feedback["mmpbsa_scores"]


def test_replay_drops_a_score_with_inconsistent_provenance(tmp_path):
    row = _record(tmp_path / "a", "a", -22, "one")
    raw = _summary(tmp_path / "raw.json", row)
    bridge = build_prism_to_cat_handoff(summary_paths=[raw])
    for m in bridge["measurements"]:
        m["metadata"]["mmpbsa_score_input"]["source_sha256"] = "a" * 64
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(bridge))
    report = run_multilevel_physics_rsi(handoff_paths=[edited], levels=["L0"])
    assert not report["dmta_feedback"].get("mmpbsa_scores")
