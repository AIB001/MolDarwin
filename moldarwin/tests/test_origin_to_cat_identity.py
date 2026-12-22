"""Synthetic identity checks at the MolOrigin bundle boundary."""

import json
from pathlib import Path

import pytest

from md_harness.bridges.origin_to_cat import build_origin_to_cat_manifest
from md_harness.ledger.store import WorkspaceLedger


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _run(tmp_path: Path, compounds: list[dict], measurements: list[dict]):
    bundle = tmp_path / "bundle"
    _write(bundle / "compounds/index.json", {"compounds": compounds})
    _write(bundle / "evidence/measurements.json", measurements)
    return build_origin_to_cat_manifest(
        bundle, ledger_dir=tmp_path / "ledger", library_tsv_out=tmp_path / "library.tsv"
    )


def _assert_blocked(tmp_path, report):
    assert not report["ok"] and report["errors"][0]["code"] == "INVALID_EVIDENCE_IDENTITY"
    assert not (tmp_path / "ledger").exists()
    assert not (tmp_path / "library.tsv").exists()


def test_reviewed_id_beats_another_compounds_display_label(tmp_path):
    compounds = [
        {"candidate_id": "A", "label": "B", "smiles": "X"},
        {"candidate_id": "B", "smiles": "Y"},
    ]
    review = {"candidate_id": "B", "measurements": [{"ki_nm": 1, "label": "A"}]}
    _write(tmp_path / "bundle/evidence/reviewed.json", {"candidates": [review]})
    assert _run(tmp_path, compounds, [])["ok"]
    (measurement,) = WorkspaceLedger(tmp_path / "ledger").list_measurements()
    assert measurement.parent_id == "B"


@pytest.mark.parametrize("alias", ["label", "smiles", "inchikey"])
@pytest.mark.parametrize("key", ["candidate_id", "parent_id", "compound_id", "id"])
def test_explicit_id_beats_competing_alias(tmp_path, alias, key):
    compounds = [
        {"candidate_id": "A", "smiles": "X", alias: "B"},
        {"candidate_id": "B", "smiles": "Y"},
        {"candidate_id": "unresolved", "label": "B"},
    ]
    report = _run(tmp_path, compounds, [{key: "B", "label": "A", "ki_nm": 1}])
    assert report["ok"]
    (measurement,) = WorkspaceLedger(tmp_path / "ledger").list_measurements()
    assert measurement.parent_id == "B"


@pytest.mark.parametrize("alias", ["label", "smiles", "inchikey"])
def test_ambiguous_alias_does_not_pick_first_compound(tmp_path, alias):
    compounds = [{"candidate_id": cid, "smiles": cid, alias: "shared"} for cid in ("A", "B")]
    _assert_blocked(tmp_path, _run(tmp_path, compounds, [{alias: "shared", "ki_nm": 1}]))


def test_unique_alias_works_but_cannot_override_unknown_explicit_id(tmp_path):
    compounds = [{"candidate_id": "A", "label": "local", "smiles": "X"}]
    rows = [
        {"label": "local", "ki_nm": 1},
        {"candidate_id": "unknown", "smiles": "X", "ki_nm": 100},
        {"compound_id": "local", "ki_nm": 500},
    ]
    assert _run(tmp_path, compounds, rows)["ok"]
    (measurement,) = WorkspaceLedger(tmp_path / "ledger").list_measurements()
    assert (measurement.parent_id, measurement.value) == ("A", 1)


@pytest.mark.parametrize("in_review", [False, True])
def test_duplicate_ids_block_writes(tmp_path, in_review):
    compounds = [{"candidate_id": "A", "smiles": "X"}, {"candidate_id": " A ", "smiles": "Y"}]
    if in_review:
        _write(tmp_path / "bundle/evidence/reviewed.json", {"candidates": compounds})
        compounds = compounds[:1]
    _assert_blocked(tmp_path, _run(tmp_path, compounds, []))


def test_nested_readout_cannot_change_owner(tmp_path):
    compounds = [{"candidate_id": cid, "smiles": cid} for cid in ("A", "B")]
    compounds[0]["measurements"] = [{"compound_id": "B", "ki_nm": 1}]
    _assert_blocked(tmp_path, _run(tmp_path, compounds, []))


@pytest.mark.parametrize("tamper", [False, True])
def test_bridge_rechecks_source_target_and_uses_readout_scope(tmp_path, tamper):
    bundle = tmp_path / "bundle"
    _write(bundle / "run.json", {"targets": ["T1", "T2"]})
    _write(
        bundle / "evidence/collection/dossier.json",
        {
            "targets": [{"input": "first", "accession": "T1"}, {"input": "second", "accession": "T2"}],
            "activities": [
                {"input_target": "first", "record": {"activity_id": 1}},
                {"input_target": "second", "record": {"activity_id": 2}},
            ],
        },
    )
    candidate = {
        "candidate_id": "A",
        "target_accessions": ["T2"] if tamper else ["T1", "T2"],
        "measurements": [
            {"reference": {"source": "chembl", "record_id": str(i)}, "ki_nm": value}
            for i, value in [(1, 1), (2, 500)]
        ],
    }
    _write(bundle / "evidence/reviewed.json", {"candidates": [candidate]})
    report = _run(tmp_path, [{"candidate_id": "A", "smiles": "X"}], [])
    if tamper:
        _assert_blocked(tmp_path, report)
        return
    assert report["ok"] and not report["conflict_counterexamples"]
    rows = WorkspaceLedger(tmp_path / "ledger").list_measurements()
    assert [(m.value, m.premise_scope["target_id"]) for m in rows] == [(1, "T1"), (500, "T2")]


@pytest.mark.parametrize("scope", [{"target_id": "T2"}, {"target_accessions": ["T2"]}])
def test_readout_must_belong_to_candidate_target(tmp_path, scope):
    compounds = [
        {
            "candidate_id": "A",
            "smiles": "X",
            "target_accessions": ["T1"],
            "measurements": [{"ki_nm": 1, **scope}],
        }
    ]
    _assert_blocked(tmp_path, _run(tmp_path, compounds, []))


def test_flat_measurement_cannot_reassign_dossier_activity(tmp_path):
    _write(
        tmp_path / "bundle/dossier.json",
        {
            "targets": [{"accession": "T1"}, {"accession": "T2"}],
            "activities": [{"input_target": "T1", "record": {"activity_id": 1}}],
        },
    )
    row = {"source": "chembl", "record_id": "1", "target": "T2", "compound_id": "A", "ki_nm": 1}
    _assert_blocked(tmp_path, _run(tmp_path, [{"candidate_id": "A", "smiles": "X"}], [row]))


def test_conflicts_are_joined_by_compound_and_target(tmp_path):
    conflicts = [{"candidate_id": "A", "target_accessions": [t]} for t in ("T1", "T2")]
    _write(tmp_path / "bundle/evidence/reviewed.json", {"conflicts": conflicts})
    rows = [
        {"candidate_id": "A", "target_id": target, "ki_nm": value}
        for target in ("T1", "T2")
        for value in (1, 200)
    ]
    report = _run(tmp_path, [{"candidate_id": "A", "smiles": "X"}], rows)
    assert report["ok"]
    assert report["literature_consensus"]["compound_count"] == 1
    findings = report["conflict_counterexamples"]
    assert [f["reviewed_conflicts"] for f in findings] == [[conflicts[0]], [conflicts[1]]]
