"""Standalone citation audit and bounded review tests."""

import json

import pytest

from molorigin.evidence_contracts import inspect_report, review_details
from molorigin.evidence_engine import audit_assay_evidence
from molorigin.evidence_signals import report_signals


def test_citation_aliases_join_across_providers_without_losing_measurements():
    rows = [
        {"pchembl": 5, "endpoint": "Ki", "document_id": "doc-a", "source": "first"},
        {"pchembl": 5, "standard_type": "Ki", "pmid": "PMID: 1234", "source": "second"},
        {"pchembl": 5, "standard_type": "Ki", "doi": "https://doi.org/10.1/X"},
        {"pchembl": 6, "standard_type": "Ki", "document_chembl_id": "DOC-A", "pubmed_id": 1234},
        {"pchembl": 6, "standard_type": "Ki", "pmid": 1234, "doi": "doi:10.1/x"},
    ]
    report = audit_assay_evidence("private-entity", rows)
    assert report == audit_assay_evidence("private-entity", rows[::-1])
    assert report["independent_source_count"] == 1
    assert report["evidence_atom"]["fidelity_tier"] == 2
    assert report["n_records"] == 5
    assert report["median_pchembl"] == 5
    assert report["repeated_readout_count"] == 3
    assert inspect_report(report) == (set(), {"single_source", "repeated_readout"})
    assert review_details(report, ["repeated_readout"]) == {
        "repeated_readout": {"records": 5, "repeated": 3}
    }


def test_provenance_binds_value_to_source_and_context():
    first = {"pchembl": 5, "document_id": "1", "assay_type": "binding"}
    second = {"pchembl": 6, "pmid": "1", "assay_type": "binding"}
    report = audit_assay_evidence("e", [first, second])
    assert report["independent_source_count"] == 2
    assert report["repeated_readout_count"] == 0

    def digest(rows):
        return audit_assay_evidence("e", rows)["evidence_atom"]["artifact_sha256"]

    original = digest([first, second])
    assert original != digest([first | {"pchembl": 6}, second | {"pchembl": 5}])
    assert original != digest([first, second | {"assay_type": "cellular"}])


def test_only_matched_aggregate_details_and_legacy_reports():
    row = {"pchembl": 5, "document_id": "private-source", "assay_type": "binding"}
    report = audit_assay_evidence("private-entity", [row, row, row | {"assay_type": "cellular"}])
    required, signals = inspect_report(report)
    assert not required
    assert signals == {"repeated_readout", "mixed_contexts", "single_source"}
    assert review_details(report, []) == {}
    details = review_details(report, list(signals))
    assert details["mixed_contexts"] == {"records": 3, "known_contexts": 2}
    encoded = json.dumps(details).encode()
    assert len(encoded) <= 600 and b"private-" not in encoded
    with pytest.raises(ValueError, match="Unmatched"):
        review_details(report, ["context_missing"])
    del report["repeated_readout_count"]
    assert inspect_report(report)[1] == {"single_source", "mixed_contexts"}


@pytest.mark.parametrize("invalid", [-1, True, "1", 2])
def test_invalid_repeat_counts_rejected(invalid):
    report = audit_assay_evidence("e", [{"pchembl": 5, "source": "x"}])
    with pytest.raises(ValueError, match="repeated"):
        inspect_report(report | {"repeated_readout_count": invalid})


@pytest.mark.parametrize("cited", [0, 1, 2])
def test_uncited_observations_remain_in_summary_but_require_review(cited):
    records = [{"pchembl": 5, "document_id": f"doc-{i}"} for i in range(cited)]
    report = audit_assay_evidence("e", [*records, {"pchembl": 5}])
    assert report["n_records"] == cited + 1
    assert report["uncited_record_count"] == 1
    assert ("SINGLE_SOURCE_EVIDENCE" in report["warnings"]) == (cited == 1)
    atom = report["evidence_atom"]
    assert atom["provenance_ok"] is atom["l0_passed"] is False
    assert atom["fidelity_tier"] == 2
    assert inspect_report(report)[0] == {"missing_source"}
    with pytest.raises(ValueError, match="requires review"):
        report_signals(report)


def test_partial_context_is_visible_even_when_known_contexts_are_mixed():
    row = {"pchembl": 5, "document_id": "private"}
    report = audit_assay_evidence(
        "e", [row, row | {"assay_type": "binding"}, row | {"assay_type": "cellular"}]
    )
    required, signals = inspect_report(report)
    assert not required
    assert signals == {"context_missing", "mixed_contexts", "single_source"}
    assert review_details(report, ["context_missing"]) == {
        "context_missing": {"known_contexts": 2, "missing": 1, "records": 3}
    }
    with pytest.raises(ValueError, match="missing context count"):
        inspect_report(report | {"missing_context_count": 2})


def test_summary_cannot_hide_a_native_veto_or_disagree_on_source_identity():
    row = {"pchembl": 5, "document_id": "a"}
    report = audit_assay_evidence("e", [row, row | {"pchembl": 7}])
    masked = report | {"assay_context_conflict": False}
    assert inspect_report(masked)[0] == {"context_conflict"}
    with pytest.raises(ValueError, match="requires review"):
        report_signals(masked)
    for edits in ({"independent_source_count": 2}, {"entity_id": "other"}):
        with pytest.raises(ValueError, match="evidence atom"):
            inspect_report(report | edits)


def test_offline_audit_cli_uses_no_provider(tmp_path, capsys, monkeypatch):
    from molorigin import cli

    monkeypatch.setattr(cli, "MolOrigin", lambda **kw: pytest.fail("Unexpected provider access"))
    path = tmp_path / "records.json"
    row = {"pchembl": 5, "pmid": 1}
    path.write_text(json.dumps([row, row]))
    args = ["audit-evidence", "entity", str(path)]
    assert cli.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == audit_assay_evidence("entity", [row, row])
    assert "repeated_readout" in inspect_report(report)[1]
    path.write_text("{}")
    assert cli.main(args) == 2
    assert "invalid_input" in capsys.readouterr().err
