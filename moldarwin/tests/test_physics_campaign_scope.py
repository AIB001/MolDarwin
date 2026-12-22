"""Use synthetic campaign outputs to exercise scoped Physics RSI feedback export."""

import json
from pathlib import Path

import pytest
from test_bridges import _make_3d_h_sdf_record

from md_harness.bridges.campaign import run_dmta_campaign
from md_harness.evo.physics_rsi import run_multilevel_physics_rsi
from md_harness.ledger.store import WorkspaceLedger


def _round(workspace: Path, cid: str, values: dict[str, float]) -> dict:
    source = workspace / f"{cid}.sdf"
    source.write_text(
        "".join(
            _make_3d_h_sdf_record(pid, score=1.0, strain_kcal_mol=99 if pid == "veto" else 1)
            for pid in (values or {"p": 0.0})
        )
    )
    summary = workspace / f"{cid}.json"
    if values:
        rows = [
            {"parent_id": pid, "ddg_kcal_mol": value, "ddg_err_kcal_mol": 0.1, "converged": True}
            for pid, value in values.items()
        ]
        summary.write_text(json.dumps({"method": "RBFE", "results": rows}))
    report = run_dmta_campaign(
        campaign_id=cid,
        output_dir=workspace / cid,
        ledger_dir=workspace / "ledger",
        round1_candidates=[source],
        prism_summary_paths=[summary] if values else [],
    )
    assert report["ok"], report["errors"]
    return report


def test_shared_ledger_is_scoped_by_stage_and_survivor_review(tmp_path):
    first = _round(tmp_path, "first", {"p": -2, "veto": -2, "n": 3})
    empty = _round(tmp_path, "empty", {})
    last = _round(tmp_path, "last", {"p": 3})
    # Mix a standalone report with embedded stages and two deliverables with sidecars.
    report = tmp_path / "first-report.json"
    report.write_text(json.dumps(first))
    sources = [report, empty["deliverable_path"], last["output_dir"]]
    output = tmp_path / "physics"
    single = run_multilevel_physics_rsi(campaign_paths=[report], levels=["L0"], output_dir=output)
    assert single["dmta_feedback"]["positive_parent_ids"] == ["p"]
    assert single["dmta_feedback"]["review_parent_ids"] == ["veto"]
    assert single["dmta_feedback"]["molcat_veto_gates"]["excluded_parent_ids"] == ["n"]
    assert json.loads((output / "dmta_feedback.json").read_text()) == single["dmta_feedback"]
    approved = {row["candidate_id"]: row for row in single["l0_bundle"]["candidates"]}
    assert approved["veto"]["feedback"]["direction"] == "positive"
    assert not approved["veto"]["campaign_review_eligible"]
    assert len(approved["p"]["feedback"]["evidence"]) == 1

    for options in (
        {"campaign_paths": sources},
        {"campaign_paths": list(reversed(sources))},
        {"handoff_paths": [report, empty["deliverable_path"], last["deliverable_path"]]},
        {"ledger_dirs": [tmp_path / "ledger"]},
    ):
        result = run_multilevel_physics_rsi(**options, levels=["L0"], output_dir=output)
        assert result["dmta_feedback"] is None
        by_campaign = result["feedback_by_campaign"]
        assert set(by_campaign) == {"first", "empty", "last"}
        assert by_campaign["first"] == single["dmta_feedback"]
        assert by_campaign["last"]["molcat_veto_gates"]["excluded_parent_ids"] == ["p"]
        assert by_campaign["last"]["positive_parent_ids"] == []
        assert by_campaign["empty"]["candidate_feedback"] == []
        index = json.loads((output / "dmta_feedback.json").read_text())
        assert index["schema"] == "md-dmta-feedback-index/1"
        for cid, path in index["campaign_files"].items():
            assert json.loads(Path(path).read_text()) == by_campaign[cid]

    # A second campaign with zero observations must also prevent single-campaign export.
    pair = run_multilevel_physics_rsi(campaign_paths=sources[:2], levels=["L0"])
    assert pair["dmta_feedback"] is None
    assert pair["feedback_by_campaign"]["empty"]["candidate_feedback"] == []


def test_stale_sidecar_is_ignored_when_the_report_has_no_prism_stage(tmp_path):
    first = _round(tmp_path, "one", {"p": -2})
    empty = _round(tmp_path, "two", {})
    stage = "stage3_prism_to_cat.json"
    (Path(empty["output_dir"]) / stage).write_bytes((Path(first["output_dir"]) / stage).read_bytes())
    report = run_multilevel_physics_rsi(campaign_paths=[empty["output_dir"]], levels=["L0"])
    assert report["l0_bundle"]["campaign_ids"] == ["two"]
    assert report["dmta_feedback"]["candidate_feedback"] == []


def test_duplicate_explicit_campaign_ids_do_not_merge_unrelated_reports(tmp_path):
    first = _round(tmp_path, "one", {"p": -2})
    second = _round(tmp_path, "two", {"p": 3})
    second["campaign_id"] = first["campaign_id"]
    path = tmp_path / "other.json"
    path.write_text(json.dumps(second))
    with pytest.raises(ValueError, match="Duplicate campaign ID"):
        run_multilevel_physics_rsi(campaign_paths=[first["output_dir"], path], levels=["L0"])


def test_blocked_round_stays_visible_without_poisoning_a_prior_round(tmp_path):
    first = _round(tmp_path, "one", {"p": -2})
    ledger = WorkspaceLedger(first["ledger_dir"])
    ledger.append_event(
        "prism_review_rejected",
        {"campaign_id": "blocked", "parent_ids": ["p"], "required": ["control_failed"]},
    )
    result = run_multilevel_physics_rsi(ledger_dirs=[ledger.root], levels=["L0"])
    assert result["dmta_feedback"] is None
    by_campaign = result["feedback_by_campaign"]
    assert by_campaign["one"]["positive_parent_ids"] == ["p"]
    assert by_campaign["blocked"]["review_parent_ids"] == ["p"]
    assert by_campaign["blocked"]["candidate_feedback"][0]["evidence"] == []
