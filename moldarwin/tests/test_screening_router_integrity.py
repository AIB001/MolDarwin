"""Synthetic replays of the native screen, blind cutoff and serialized L2 router."""

import json
import random
from pathlib import Path

import pytest

from md_harness.bridges.cat_to_prism import route_candidates_by_uncertainty
from md_harness.bridges.screen import _score_rows
from md_harness.evo.physics_rsi import calibrate_uncertainty_router_from_physics as calibrate


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "molcat/src"))
    from molcat.screening_engine import score_and_route_library

    return score_and_route_library


def _group(prefix, n, docking, affinity):
    return [
        {"candidate_id": f"{prefix}{i:02}", "unidock_score": docking, "gnina_cnn_affinity": affinity}
        for i in range(n)
    ]


def _selected(report, k):
    parents = {r["candidate_id"]: "unused" for r in report["ranked"]}
    return [r["entity_id"] for r in _score_rows(report, parents, k) if r["decision"] == "selected"]


def test_group_missingness_cannot_win_or_move_the_cutoff(screen):
    base = _group("A", 10, -10.23, 7.5) + _group("C", 5, -9, 7.4) + _group("D", 25, -6, 7.4)
    group = _group("B", 10, -10.1, 10.1 / 1.364)
    expected = [f"A{i:02}" for i in range(10)]
    assert _selected(screen(base + group), 10) == expected
    for r in group:
        del r["gnina_cnn_affinity"]
    mixed = base + group
    random.Random(37).shuffle(mixed)
    report = screen(mixed)
    assert report["mad_robust_fusion_active"]
    assert _selected(report, 10) == expected
    assert _selected(report, 9) == expected[:9]
    assert _selected(report, 50) == _selected(screen(base), 50)
    assert [r for r in report["ranked"] if r["score_comparable"]] == screen(base)["ranked"]
    assert report["ranked"] == screen(mixed[::-1])["ranked"]
    assert all(r["missing_engines"] == ["gnina_cnn_affinity"]
               for r in report["ranked"] if not r["score_comparable"])


def test_favorable_change_cannot_lose_an_agreement_bonus(screen):
    background = _group("B", 10, -10.5, 7.33) + _group("C", 30, -9, 6.6)
    before = screen(background + _group("A", 10, -10.52, 7.34))
    after = screen(background + _group("A", 10, -10.55, 7.34))
    assert _selected(before, 10) == _selected(after, 10) == [f"A{i:02}" for i in range(10)]
    assert after["ranked"][0]["calibrated_score_kcal"] < before["ranked"][0]["calibrated_score_kcal"]


@pytest.mark.parametrize("robust", [False, True])
def test_improving_one_engine_cannot_demote_a_confident_winner(screen, robust):
    background = _group("B", 1, -8.9, 8.9 / 1.364) + _group("C", 10, -7, 7 / 1.364)
    for better in (-9.0, -9.5, -10.0, -11.0):
        rows = background + _group("A", 1, better, 9 / 1.364)
        report = screen(rows, robust_scale_fusion=robust)
        assert _selected(report, 1) == ["A00"]
        assert report["ranked"][0]["zone"] == "accept_high_conf"


def test_explicit_panel_does_not_shrink_on_whole_column_loss(screen):
    rows = [{"candidate_id": "one", "unidock_score": -10}, {"candidate_id": "two", "score": -20}]
    panel = ["gnina_cnn_affinity", "unidock_score"]
    for report in (
        screen(rows, required_engines=panel),
        screen(rows, router_calibration={"engine_weights": dict.fromkeys(panel, 0.5)}),
    ):
        assert report["comparable_count"] == 0
        assert _selected(report, 2) == []
    assert _selected(screen(rows[:1]), 1) == ["one"]
    assert _selected(screen(rows[1:]), 1) == ["two"]
    assert _selected(screen(rows, required_engines=["unidock_score"]), 2) == ["one"]


def _bundle(prefix, false_scores, higher=False, error=0.2):
    return {"admitted_candidates": [
        {
            "candidate_id": f"{prefix}{i}",
            "protocol_converged": True,
            "l0_passed": True,
            "physically_viable": i < 10,
            "upstream_predicted": {"score": -s if higher else s, "uncertainty": error},
            "prism_measured": {"fep_dg_kcal_mol": s},
        }
        for i, s in enumerate([-10.0] * 10 + false_scores)
    ]}


@pytest.mark.parametrize("higher", [False, True])
@pytest.mark.parametrize(
    ("false_scores", "error", "target", "expected"),
    [
        ([-8.0] * 10, 0.2, 0.1, 0),
        ([-8.000049, -8.000041] + [-7.0] * 8, 0.200049, 0.1, 0),
        ([-8.1] + [-8.0] * 9, 0.2, 0.1, 1),
        ([-8.1] * 2 + [-8.0] * 8, 0.2, 0.2, 2),
        ([-8.0] * 4, 0.0, 0.0, 0),
    ],
)
def test_serialized_false_accepts_match_both_routers(screen, higher, false_scores, error, target, expected):
    fit = _bundle("fit", false_scores, higher, error)
    cal = calibrate(
        fit, higher_is_better=higher, target_false_accept_rate=target,
        validation_bundle=_bundle("held", [-7.2] * 5, higher, error),
    )
    cal = json.loads(json.dumps(cal, allow_nan=False))
    assert cal["calibrated"] and cal["validation"]["passed"]
    assert cal["validation"]["false_accepts"] == 0
    rows = [dict(c["upstream_predicted"], candidate_id=c["candidate_id"])
            for c in fit["admitted_candidates"]]
    report = screen(rows, router_calibration=cal, adaptive_conformal=True)
    assert report["l2_calibrated"]
    assert report["zone_counts"]["accept_high_conf"] == 10 + expected
    assert cal["historical_false_accepts"] == expected <= cal["allowed_false_accepts"]
    assert cal["historical_false_accept_rate"] == expected / len(false_scores)
    assert cal["historical_false_accept_rate"] <= target
    bridge = route_candidates_by_uncertainty(
        rows, score_key="score", err_key="uncertainty", alpha=cal["alpha"],
        higher_is_better=higher, threshold=cal["pass_threshold"],
        fail_threshold=cal["fail_threshold"], router_calibration=cal,
    )
    assert len(bridge["accept_high_conf"]) == 10 + cal["historical_analytic_false_accepts"]
    assert cal["historical_analytic_false_accepts"] <= cal["allowed_false_accepts"]


def test_fit_requires_disjoint_validation_and_cannot_refit_on_holdout(screen):
    fit = _bundle("fit", [-8.0] * 10)
    proposal = calibrate(fit)
    for held in (None, fit, _bundle("valid", []), _bundle("valid", [-11.0] * 5)):
        result = calibrate(fit, validation_bundle=held)
        assert result["ok"] and not result["calibrated"]
        assert not result["validation"]["passed"]
        assert result["pass_threshold"] == proposal["pass_threshold"]
        report = screen([{"candidate_id": "x", "score": -20}], router_calibration=result)
        assert not report["l2_calibrated"]
        assert report["zone_counts"]["accept_high_conf"] == 0
    legacy = dict(proposal, calibrated=True)
    del legacy["validation"]
    assert not screen([{"score": -20}], router_calibration=legacy)["l2_calibrated"]


def test_weighted_calibration_freezes_the_same_panel_and_score_scale(screen):
    fit, held = _bundle("fit", [-8.0] * 10), _bundle("held", [-7.0] * 5)
    for bundle in (fit, held):
        for c in bundle["admitted_candidates"]:
            pred = c["upstream_predicted"]
            s = pred["score"]
            pred.update(unidock_score=s, gnina_cnn_affinity=-s / 1.364, mw=-40 * s)
    cal = calibrate(fit, validation_bundle=held)
    assert cal["calibrated"] and cal["score_reweighted_for_calibration"]
    rows = [dict(c["upstream_predicted"], candidate_id=c["candidate_id"])
            for c in fit["admitted_candidates"]]
    rows.append({"candidate_id": "partial", "unidock_score": -20, "score": -20})
    report = screen(rows, router_calibration=cal, adaptive_conformal=True)
    assert not report["mad_robust_fusion_active"]
    assert not report["shortcut_audit"]["debiasing_triggered"]
    assert report["zone_counts"]["accept_high_conf"] == 10
    assert "partial" not in _selected(report, len(rows))
    del held["admitted_candidates"][-1]["upstream_predicted"]["unidock_score"]
    assert not calibrate(fit, validation_bundle=held)["calibrated"]
