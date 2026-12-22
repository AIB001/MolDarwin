"""Native report attribution and cross-task review contracts."""

import json

import pytest

from molcat.evidence_contracts import REPORT_SCHEMA, REVIEW_SKILLS, inspect_report, review_details
from molcat.evidence_signals import report_signals
from molcat.screening_engine import score_and_route_library, to_molcat_evidence_atom


def test_partial_coverage_and_bounded_review():
    report = score_and_route_library(
        [
            {"candidate_id": "private-first", "unidock_score": -7.5, "gnina_cnn_affinity": 5.5},
            {
                "candidate_id": "private-second",
                "unidock_score": -7.5,
                "gnina_cnn_affinity": float("nan"),
            },
            {"candidate_id": "private-third", "score": -7.5},
        ]
    )
    assert report["engine_coverage"] == {
        "configured": 2,
        "observed": 2,
        "partial_rows": 2,
        "single_rows": 1,
        "fallback_rows": 1,
    }
    json.dumps(report, allow_nan=False)
    assert [r["tool_used"] for r in report["trace_rows"]] == [
        "gnina_cnn_affinity+unidock_score",
        "unidock_score",
        "fallback_score",
    ]
    atoms = {r["candidate_id"]: to_molcat_evidence_atom(r) for r in report["ranked"]}
    assert atoms["private-second"]["metrics"]["score_sources"] == ["unidock_score"]
    assert atoms["private-third"]["metrics"]["score_sources"] == []
    assert atoms["private-second"]["l0_passed"] is False
    assert atoms["private-third"]["l0_passed"] is False
    assert report["comparable_count"] == 1
    assert report["zone_counts"]["reject_cheap"] == 2
    required, signals = inspect_report(report)
    assert not required
    assert signals == set(REVIEW_SKILLS) - {"routing_saturated"}
    details = review_details(report, sorted(signals))
    assert set(details) == signals
    assert len(json.dumps(details).encode()) <= 600
    assert "private" not in json.dumps(details)
    assert details["single_engine"]["single_rows"] == 1
    assert review_details(report, []) == {}
    assert list(review_details(report, ["routing_saturated"])) == ["routing_saturated"]


def test_per_row_attribution_and_legacy_report_review():
    report = score_and_route_library(
        [{"candidate_id": str(i), "unidock_score": -7, "gnina_cnn_affinity": 5.5} for i in range(6)]
        + [{"candidate_id": "sparse", "gnina_cnn_affinity": 5.5}]
    )
    full, sparse = report["trace_rows"][0], report["trace_rows"][-1]
    assert "mad_robust_consensus" in full["probes_fired"]
    assert "mad_robust_consensus" not in sparse["probes_fired"]
    report["engine_coverage"]["single_rows"] = 0
    with pytest.raises(ValueError, match="coverage"):
        inspect_report(report)
    del report["engine_coverage"]
    report["ranked"][0]["score_sources"] = ["nonexistent"]
    with pytest.raises(ValueError, match="sources"):
        inspect_report(report)
    for row in report["ranked"]:
        del row["score_sources"]
    assert {"single_engine", "partial_coverage"} <= inspect_report(report)[1]


def test_missing_score_never_fabricated_and_zero_preserved():
    for invalid in (None, True, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="Missing finite"):
            score_and_route_library([{"candidate_id": "a", "unidock_score": invalid}])
        with pytest.raises(ValueError, match="Missing finite"):
            to_molcat_evidence_atom({"score": invalid})
    report = score_and_route_library(
        [{"candidate_id": "a", "unidock_score": 0}],
        router_calibration={"engine_weights": {"unidock_score": 1}},
    )
    assert "partial_coverage" not in inspect_report(report)[1]
    assert to_molcat_evidence_atom(report["ranked"][0])["favorability"] == -7.5


def test_generic_fallback_keeps_calibration_separate_from_engine_weights():
    report = score_and_route_library(
        [{"candidate_id": "a", "score": 0.0}],
        router_calibration={"engine_weights": {"unidock_score": 1.0}},
    )
    trace = report["trace_rows"][0]
    assert "l2_engine_weights" not in trace["probes_fired"]
    assert trace["tool_used"] == "fallback_score" and trace["score_sources"] == []
    assert inspect_report(report)[1] == {"partial_coverage"}
    del report["ranked"][0]["score"]
    with pytest.raises(ValueError, match="Missing finite"):
        inspect_report(report)


def test_offline_score_cli_returns_native_report_or_input_error(tmp_path, capsys):
    from molcat.cli import main

    data = tmp_path / "scores.json"
    args = ["audit-scores", str(data), "--json"]
    data.write_text(json.dumps([{"candidate_id": "x", "score": 0}]))
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["engine_coverage"]["fallback_rows"] == 1
    assert "partial_coverage" in inspect_report(report)[1]
    data.write_text(json.dumps([{"candidate_id": "x", "unidock_score": -12}]))
    panel = ["--require-engine", "unidock_score", "--require-engine", "gnina_cnn_affinity"]
    assert main([*args, *panel]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["comparable_count"] == 0
    assert report["ranked"][0]["missing_engines"] == ["gnina_cnn_affinity"]
    data.write_text(json.dumps([{"candidate_id": "x"}]))
    assert main(args) == 1
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "INVALID_SCORE_INPUT"


@pytest.fixture
def metadata():
    return {
        "schema": REPORT_SCHEMA,
        "ok": True,
        "candidate_count": 2,
        "l2_calibrated": False,
        "active_engine_weights": {"a": 1},
        "zone_counts": {"reject_cheap": 1, "accept_high_conf": 0, "escalate_high_fidelity": 1},
        "ranked": [
            {"candidate_id": "x", "zone": "reject_cheap", "score": 0},
            {"candidate_id": "y", "zone": "escalate_high_fidelity", "a": 0},
        ],
        "trace_rows": [
            {"entity_id": "y", "zone": "escalate_high_fidelity", "tool_used": "a"},
            {"entity_id": "x", "zone": "reject_cheap", "tool_used": "fallback_score"},
        ],
    }


def test_trace_join_uses_identifiers_and_legacy_absence_is_valid(metadata):
    expected = {"full_coverage": 0.5, "deferred_fraction": 0.5, "fallback_fraction": 0.5}
    assert report_signals(metadata) == expected
    del metadata["trace_rows"]
    assert report_signals(metadata) == expected
    metadata["engine_coverage"] = review_details(metadata, ["partial_coverage"])["partial_coverage"]
    metadata["engine_coverage"]["fallback_rows"] = True
    with pytest.raises(ValueError, match="coverage"):
        report_signals(metadata)


@pytest.mark.parametrize(
    "change",
    [
        {"entity_id": "x"},
        {"zone": "reject_cheap"},
        {"score_sources": []},
        {"tool_used": "fallback_score"},
    ],
)
def test_disputed_traces_cannot_supply_native_signals(metadata, change):
    metadata["trace_rows"][0].update(change)
    for check in (inspect_report, report_signals):
        with pytest.raises(ValueError, match=r"[Tt]race"):
            check(metadata)


def test_fallback_cannot_impersonate_an_engine(metadata):
    metadata["active_engine_weights"] = {"score": 1}
    with pytest.raises(ValueError, match="fallback"):
        report_signals(metadata)


def test_unknown_checks_stay_unknown_and_explicit_false_survives(metadata):
    row = metadata["ranked"][0]
    row.update(posebusters_valid=None, pains_alert=False)
    metrics = to_molcat_evidence_atom(row)["metrics"]
    assert "posebusters_valid" not in metrics and "pose_3d_explicit_h_valid" not in metrics
    assert metrics["pains_alert"] is False
    row["posebusters_valid"] = "false"
    for check, arg in [(inspect_report, metadata), (to_molcat_evidence_atom, row)]:
        with pytest.raises(ValueError, match="quality flag"):
            check(arg)
