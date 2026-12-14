"""Pre-decision observations from synthetic, local, owner-validated reports."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from md_harness.bridges.signals import report_signals


@pytest.fixture(autouse=True)
def _packages(monkeypatch):
    for rel in ("prism", "molcat/src", "molorigin/src"):
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / rel))


def test_source_ratios_distinguish_zero_from_unknown():
    from molorigin.evidence_contracts import REPORT_SCHEMA

    base = {
        "schema": REPORT_SCHEMA,
        "ok": True,
        "contexts": ["private"],
        "assay_context_conflict": False,
        "independent_source_count": 2,
    }
    assert report_signals("molorigin", base) == {}
    report = base | {"n_records": 4}
    assert report_signals("molorigin", report) == {"source_fraction": 0.5}
    for missing, contexts in [(0, ["binding"]), (1, ["binding"]), (4, [])]:
        updated = report | {"missing_context_count": missing, "contexts": contexts}
        assert report_signals("molorigin", updated)["context_coverage"] == (4 - missing) / 4
    inconsistent = report | {"missing_context_count": 0, "contexts": []}
    assert "context_coverage" not in report_signals("molorigin", inconsistent)
    for count in (0, 1):
        assert report_signals("molorigin", report | {"repeated_readout_count": count}) == {
            "source_fraction": 0.5,
            "repeat_fraction": count / 4,
        }
    with pytest.raises(ValueError, match="requires review"):
        report_signals("molorigin", report | {"assay_context_conflict": True})


def test_aggregate_coverage_uses_only_validated_rows():
    from molcat.evidence_contracts import REPORT_SCHEMA

    report = {
        "schema": REPORT_SCHEMA,
        "ok": True,
        "candidate_count": 3,
        "ranked": [
            {"candidate_id": "x", "a": 1, "b": 0, "zone": "accept_high_conf"},
            {"candidate_id": "y", "a": 2, "zone": "escalate_high_fidelity"},
            {"candidate_id": "z", "score": 0, "zone": "escalate_high_fidelity"},
        ],
        "zone_counts": {"accept_high_conf": 1, "reject_cheap": 0, "escalate_high_fidelity": 2},
        "active_engine_weights": {"a": 1, "b": 1},
        "l2_calibrated": False,
        "signals": {"full_coverage": 1.0},
    }
    original = deepcopy(report)
    assert report_signals("molcat", report) == {
        "full_coverage": 1 / 3,
        "fallback_fraction": 1 / 3,
        "deferred_fraction": 2 / 3,
    }
    assert report == original
    with pytest.raises(ValueError, match="coverage"):
        report_signals("molcat", report | {"engine_coverage": {"partial_rows": 0}})
    with pytest.raises(ValueError, match="requires review"):
        report_signals("molcat", report | {"candidate_count": 0, "ranked": []})


def test_summary_coverage_preserves_native_vetoes_and_unknown_flags():
    from prism.evidence_contracts import REPORT_SCHEMA

    report = {
        "schema": REPORT_SCHEMA,
        "records": [
            {"converged": True, "metadata": {"convergence_unreported": True}},
            {"converged": True, "estimator": "private"},
            {"estimator": " "},
        ],
    }
    assert report_signals("prism", report) == {
        "convergence_coverage": 1 / 3,
        "estimator_coverage": 1 / 3,
    }
    with pytest.raises(ValueError, match="requires review"):
        report_signals("prism", report | {"control_gate": {"passed_gate": False}})
    with pytest.raises(ValueError):
        report_signals("molorigin", report)
    with pytest.raises(ValueError, match="owner"):
        report_signals("unknown", report)


@pytest.mark.parametrize(
    "values",
    [
        {"secret": 0.1},
        {"estimator_coverage": True},
        {"estimator_coverage": float("nan")},
        {"estimator_coverage": 1.01},
        {"source_fraction": 0.2},
    ],
)
def test_signal_contract_rejects_malformed_provider_results(values, monkeypatch):
    from prism import evidence_signals

    monkeypatch.setattr(evidence_signals, "report_signals", lambda _: values)
    with pytest.raises(ValueError, match="Invalid native"):
        report_signals("prism", {})
