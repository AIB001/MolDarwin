"""Offline source-to-target checks for curated evidence."""

import pytest

from molorigin.workflows.review import Curation, bindingdb_evidence_id, integrate_review


def _ref(source, record_id):
    return {
        "source": source,
        "record_id": record_id,
        "url": "https://example.invalid",
        "locator": "row",
    }


def _dossier():
    return {
        "targets": [{"input": "first", "accession": "T1"}, {"input": "second", "accession": "T2"}],
        "papers": [{"source": "MED", "id": "11"}],
        "fulltexts": {},
        "chembl_details": {"assay": [], "document": [], "molecule": []},
        "activities": [{"input_target": "first", "record": {"activity_id": 1}}],
        "bindingdb": [{"input_target": "first", "record": {"row": 2}}],
        "structures": [{"rcsb_id": "PDB1"}],
        "structure_hits": {"PDB1": ["first"]},
        "ccd_ligands": [],
        "review_queue": [],
        "coverage": [],
    }


def _review(dossier, targets, refs, measurements):
    candidate = {
        "candidate_id": "A",
        "label": "local",
        "modality": "other",
        "mechanism": "binding_only",
        "status": "needs_review",
        "evidence_level": "database_only",
        "target_accessions": targets,
        "references": refs,
        "measurements": [
            {
                "endpoint": "test",
                "assay": "fixture",
                "context": "fixture",
                "unit": "nM",
                "value": 200**i,
                "comparison_group": "same",
                "reference": ref,
            }
            for i, ref in enumerate(measurements)
        ],
    }
    return integrate_review(
        dossier,
        Curation(reviewed_at="test", candidates=[candidate], papers_reviewed=[], limitations=[]),
    )


@pytest.mark.parametrize("measurement_only", [False, True])
@pytest.mark.parametrize(
    "ref",
    [
        _ref("chembl", "1"),
        _ref("bindingdb", bindingdb_evidence_id({"row": 2})),
        _ref("rcsb", "PDB1"),
    ],
)
def test_rejects_wrong_target_even_if_both_target_and_record_exist(ref, measurement_only):
    refs = [_ref("europepmc", "11")] if measurement_only else [ref]
    with pytest.raises(ValueError, match="target"):
        _review(_dossier(), ["T2"], refs, [ref] if measurement_only else [])


def test_multi_target_review_scopes_readouts_and_comparisons_by_source():
    dossier = _dossier()
    dossier["activities"].append({"input_target": "second", "record": {"activity_id": 2}})
    refs = [_ref("chembl", "1"), _ref("chembl", "2")]
    review = _review(dossier, ["T2", "T1"], refs, refs)
    rows = review["candidates"][0]["measurements"]
    assert [row["target_accessions"] for row in rows] == [["T1"], ["T2"]]
    assert not review["conflicts"]
    review = _review(dossier, ["T1", "T2"], refs, [*refs, *refs])
    assert [row["target_accessions"] for row in review["conflicts"]] == [["T1"], ["T2"]]


def test_assay_mention_needs_a_resolved_source_target():
    dossier = _dossier()
    dossier["assay_mention_activities"] = [{"record": {"activity_id": 3, "target_chembl_id": "X"}}]
    ref = _ref("chembl", "3")
    with pytest.raises(ValueError, match="target"):
        _review(dossier, ["T1"], [ref], [ref])
    dossier["chembl_targets"] = [
        {"input_target": "first", "record": {"target_chembl_id": "X"}, "accepted": True}
    ]
    review = _review(dossier, ["T1", "T2"], [ref], [ref])
    assert review["candidates"][0]["measurements"][0]["target_accessions"] == ["T1"]


def test_repeated_retrieval_preserves_each_membership():
    dossier = _dossier()
    dossier["activities"].append({"input_target": "T2", "record": {"activity_id": 1}})
    ref = _ref("chembl", "1")
    for target in ("T1", "T2"):
        review = _review(dossier, [target], [ref], [ref])
        assert review["candidates"][0]["measurements"][0]["target_accessions"] == [target]


@pytest.mark.parametrize("name", ["unknown", "ambiguous"])
def test_unresolved_source_target_cannot_support_a_measurement(name):
    dossier = _dossier()
    dossier["activities"][0]["input_target"] = name
    for target in dossier["targets"]:
        target["input"] = "ambiguous"
    with pytest.raises(ValueError, match="target"):
        _review(dossier, ["T1"], [_ref("europepmc", "11")], [_ref("chembl", "1")])
