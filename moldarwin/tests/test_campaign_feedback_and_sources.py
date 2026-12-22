"""Round-trip MolCat exports and apply current PRISM evidence to campaign review order."""

import csv
import json
from pathlib import Path

import pytest
from test_bridges import FLAT_2D_WITH_H_V2000, _make_3d_h_sdf_record

from md_harness.bridges.campaign import _review_priorities, run_dmta_campaign
from md_harness.bridges.cat_to_origin import build_cat_to_origin_manifest
from md_harness.bridges.cat_to_prism import validate_cat_to_prism
from md_harness.evo.reflector import _discover_dmta_target_artifacts
from md_harness.ledger.store import WorkspaceLedger
from md_harness.physics_feedback import evidence_item


@pytest.mark.parametrize(
    ("suffix", "data"),
    [
        ("smi", "SMILES\tparent_id\tsource_id\nC\tp\tlibrary row 9\n"),
        ("smi", "C\tp\tlibrary row 9\n"),
        ("tsv", "parent_id\tsmiles\tsource_id\np\tC\tlibrary row 9\n"),
        ("jsonl", '{"parent_id":"p","smiles":"C","source_id":"library row 9"}\n'),
    ],
)
def test_shortlist_preserves_source_id(tmp_path, suffix, data):
    path = tmp_path / f"export.{suffix}"
    path.write_text(data)
    result = build_cat_to_origin_manifest(path, package_dir=tmp_path / "package")
    assert result["ok"] and result["record_count"] == 1
    (candidate,) = result["candidates"]
    assert candidate["parent_id"] == "p"
    assert candidate["source_id"] == "library row 9"
    with Path(result["packaged_smiles_path"]).open() as stream:
        (packaged,) = csv.DictReader(stream, delimiter="\t")
    for key in ("parent_id", "source_id", "smiles", "record_sha256"):
        assert packaged[key] == candidate[key]


def test_header_optional_without_source_column(tmp_path):
    path = tmp_path / "library.smi"
    for data in ("SMILES\tparent_id\nC\tp\n", "C p\n"):
        path.write_text(data)
        (candidate,) = build_cat_to_origin_manifest(path)["candidates"]
        assert candidate["parent_id"] == "p"
        assert "source_id" not in candidate


def _native_record(pid, source_id, **props):
    return _make_3d_h_sdf_record(
        "display_name",
        MOLCAT_PARENT_ID=pid,
        MOLCAT_PARENT_SMILES="C",
        MOLCAT_SOURCE_ID=source_id,
        **props,
    )


def test_sdf_identity_tags_are_metadata_not_measurements(tmp_path):
    path = tmp_path / "export.sdf"
    path.write_text(_native_record("123", "001", score=3.0))
    origin = build_cat_to_origin_manifest(path)
    ledger = WorkspaceLedger(tmp_path / "ledger")
    prism = validate_cat_to_prism([path], ledger_dir=ledger.root)
    for rec in (origin["candidates"][0], prism["accepted"][0]):
        assert rec["parent_id"] == "123"
        assert rec["source_id"] == "001"
    assert origin["candidates"][0]["smiles"] == "C"
    assert ledger.get_candidate("123").smiles == "C"
    (measurement,) = ledger.list_measurements()
    assert measurement.endpoint == "score"
    assert measurement.metadata["source_id"] == "001"


def test_round2_priority_requires_matching_current_measurements():
    metadata = {"converged": True, "uncertainty": 0.1}
    observation = evidence_item("fep_ddg_kcal_mol", -1.0, "prism:a", metadata, True)
    row = {
        "parent_id": "p",
        "direction": "positive",
        "codes": ["FAVORABLE_FEP_DDG"],
        "evidence": [observation],
    }
    measurement = {"parent_id": "p", "metadata": metadata, **observation}
    feedback = {"positive_parent_ids": ["p"], "candidate_feedback": [row]}
    report = {"ok": True, "dmta_feedback": feedback, "measurements": [measurement]}
    assert _review_priorities(report, set()) == ({"p"}, {"p"})
    assert _review_priorities(report, {"p"}) == (set(), set())
    for updates in (
        {"ok": False},
        {"measurements": []},
        {"measurements": [{**measurement, "evidence_class": "predicted_model"}]},
        {"measurements": [{**measurement, "metadata": {"diagnostic_only": True}}]},
        {"measurements": [{**measurement, "source": "prism:stale"}]},
        {"measurements": [{**measurement, "value": -2.0}]},
        {"dmta_feedback": {**feedback, "positive_parent_ids": []}},
        {"dmta_feedback": {**feedback, "candidate_feedback": []}},
        {
            "dmta_feedback": {
                **feedback,
                "candidate_feedback": [row, {**row, "direction": "negative"}],
            }
        },
    ):
        assert _review_priorities({**report, **updates}, set()) == (set(), set())
    row["codes"] = ["STABLE_MD_POSE"]
    row["evidence"] = [
        evidence_item("md_ligand_rmsd_angstrom", 1.0, "prism:a", metadata, True),
        evidence_item("md_contact_occupancy", 0.9, "prism:a", metadata, True),
    ]
    report["measurements"] = [
        {"parent_id": "p", "metadata": metadata, **obs} for obs in row["evidence"]
    ]
    assert _review_priorities(report, set()) == ({"p"}, set())


def test_round2_keeps_priorities_after_vetoes_and_never_uses_historical_fep(tmp_path):
    r1 = tmp_path / "r1.sdf"
    r1.write_text(_native_record("z", "origin-9", score=-2, uncertainty=0.1))
    r2 = tmp_path / "r2.sdf"
    r2.write_text(
        _make_3d_h_sdf_record("z", smiles="C", score=-2, uncertainty=0.1)
        + _native_record("a", "origin-1", score=-9, uncertainty=0.1)
        + _native_record("b", "origin-2", score=-9, uncertainty=0.1)
        + _native_record("c", "origin-3", score=-2, uncertainty=0.1, strain_kcal_mol=99)
    )
    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps(
            {
                "method": "RBFE",
                "results": [
                    {"parent_id": pid, "ddg_kcal_mol": value, "ddg_err": 0.1, "converged": True}
                    for pid, value in [("z", -2.0), ("b", 3.0), ("c", -2.0)]
                ],
            }
        )
    )
    options = dict(
        ledger_dir=tmp_path / "ledger",
        pass_threshold=-7.5,
        fail_threshold=-5.0,
        higher_is_better=False,
    )
    result = run_dmta_campaign(
        output_dir=tmp_path / "campaign",
        round1_candidates=[r1],
        round2_candidates=[r2],
        prism_summary_paths=[summary],
        **options,
    )
    assert result["ok"], result["errors"]
    deliverable_path = Path(result["deliverable_path"])
    deliverable = json.loads(deliverable_path.read_text())
    for payload in (result, deliverable):
        assert payload["dmta_feedback"] == result["stages"]["prism_to_cat"]["dmta_feedback"]
        assert payload["survivor_ids"] == ["z", "a"]
        assert payload["round2_retriage"] == {
            "molcat_cascade_executed": False,
            "priority_review_ids": ["z"],
            "soft_router_override_ids": ["z"],
        }
    assert deliverable["campaign_summary"]["round1_reject_cheap_count"] == 1
    assert _discover_dmta_target_artifacts(deliverable_path)["campaign_path"] == deliverable_path
    vetoes = {v["parent_id"]: v["veto_reasons"] for v in result["vetoed_candidates"]}
    assert "EXCLUDED_BY_PRISM_FALSIFICATION" in vetoes["b"]
    assert any(reason.startswith("EXCEEDS_TIGHTENED_MAX_STRAIN") for reason in vetoes["c"])
    packaged = result["stages"]["cat_to_origin"]["candidates"]
    assert [(c["parent_id"], c["source_id"]) for c in packaged] == [
        ("z", "origin-9"),
        ("a", "origin-1"),
    ]
    later = run_dmta_campaign(output_dir=tmp_path / "later", round2_candidates=[r1], **options)
    assert later["survivor_ids"] == []
    assert "UNCERTAINTY_ROUTER_REJECT_CHEAP" in later["vetoed_candidates"][0]["veto_reasons"]


def test_failed_preflight_cannot_repopulate_from_the_ledger(tmp_path):
    ledger = WorkspaceLedger(tmp_path / "ledger")
    ledger.init()
    ledger.add_candidate("C", source="molcat", parent_id="old")
    invalid = tmp_path / "bad.sdf"
    invalid.write_text(FLAT_2D_WITH_H_V2000)
    result = run_dmta_campaign(
        output_dir=tmp_path / "campaign", ledger_dir=ledger.root, round2_candidates=[invalid]
    )
    assert not result["ok"]
    assert result["survivor_ids"] == []
    assert result["stages"]["cat_to_origin"] is None


def test_rejected_round2_parent_cannot_return_through_round1(tmp_path):
    r1 = tmp_path / "r1.sdf"
    r1.write_text(_native_record("p", "source-p", score=3.0))
    r2 = tmp_path / "r2.sdf"
    r2.write_text(
        FLAT_2D_WITH_H_V2000.replace(
            "$$$$", "> <MOLCAT_PARENT_ID>\np\n\n> <MOLCAT_SOURCE_ID>\nsource-p\n\n$$$$"
        )
        + _native_record("q", "source-q", score=4.0)
    )
    result = run_dmta_campaign(
        output_dir=tmp_path / "campaign", round1_candidates=[r1], round2_candidates=[r2]
    )
    assert result["ok"] and result["survivor_ids"] == ["q"]
    (rejected,) = result["stages"]["cat_to_prism_round2"]["rejected"]
    assert rejected["source_id"] == "source-p"
    (veto,) = result["vetoed_candidates"]
    assert veto["parent_id"] == "p"
    assert "ROUND2_PREFLIGHT_REJECTED" in veto["veto_reasons"]
