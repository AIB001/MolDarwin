"""Synthetic scope and retirement regressions for the two pose bridges."""

import json

import pytest
from test_bridges import _make_3d_h_sdf_record

from md_harness.bridges.cat_to_prism import validate_cat_to_prism
from md_harness.bridges.prism_to_cat import build_prism_to_cat_handoff
from md_harness.ledger.store import WorkspaceLedger


@pytest.fixture
def ledger(tmp_path):
    store = WorkspaceLedger(tmp_path / "ledger")
    store.init()
    return store


def _register(ledger, parent="P", **props):
    path = ledger.root.parent / "poses.sdf"
    path.write_text(_make_3d_h_sdf_record(parent, **props))
    result = validate_cat_to_prism([path], ledger_dir=ledger.root)
    assert result["ok"]
    commit = result["ledger_commit"]
    (hid,) = commit["hypothesis_ids"] + commit["existing_hypothesis_ids"]
    return hid


def _feedback(ledger, *rows, **options):
    path = ledger.root.parent / "summary.json"
    path.write_text(json.dumps({"records": [
        {"parent_id": "P", "converged": True, "ligand_rmsd_angstrom": 5.0, **row}
        for row in rows
    ]}))
    result = build_prism_to_cat_handoff(summary_paths=[path], ledger_dir=ledger.root, **options)
    assert result["ok"]
    return result["dmta_feedback"]


@pytest.mark.parametrize("field", [
    "receptor_id", "structure_id", "target_id", "receptor_state_id", "ligand_state_id",
    "protonation_state_id", "pose_cluster", "protocol_id",
])
def test_falsification_and_shared_labels_stay_in_the_tested_scope(ledger, field):
    first = {"receptor_id": "R1", "pose_cluster": "shared", "protonation_state_id": "prot", field: "A"}
    second = {**first, field: "B"}
    old = _register(ledger, score=-9, **first)
    ledger.add_hypothesis(claim="Dependent", hypothesis_id="lead", relied_on_ids=[old])
    tested = _register(ledger, score=-8, **second)
    assert old != tested
    assert _register(ledger, score=-7, **first) == old
    ledger.add_hypothesis(claim="Tested dependent", hypothesis_id="lead2", relied_on_ids=[tested])

    feedback = _feedback(ledger, second)
    assert ledger.get_hypothesis(old).status == ledger.get_hypothesis("lead").status == "active"
    assert ledger.get_hypothesis(tested).status == "falsified"
    assert ledger.get_hypothesis("lead2").status == "gated"
    (event,) = feedback["falsification_events"]
    assert event["premise_scope"] == second
    _register(ledger, parent="later", score=-9, **first)
    for prior in ledger.list_measurements(evidence_class="predicted_model"):
        assert prior.is_retired == (prior.premise_scope[field] == "B")


@pytest.mark.parametrize("retired", [False, True])
def test_unrelated_and_retired_priors_cannot_change_conflicts_or_limits(ledger, retired):
    scope = {"receptor_id": "R2" if retired else "R1", "pose_cluster": "unrelated"}
    for endpoint, value in (("score", -9), ("strain_kcal_mol", 3.0)):
        ledger.record_measurement("P", endpoint, value, "predicted_model", "old", premise_scope=scope)
    if retired:
        ledger.retire_premise("pose_cluster", "unrelated", reason="obsolete")
    feedback = _feedback(ledger, {"receptor_id": "R2"})
    assert not feedback["disagreement_resolutions"]
    assert feedback["molcat_veto_gates"]["max_strain_kcal_mol"] == 4.5
    assert not feedback["retired_premises"]


def test_same_endpoint_in_a_later_scope_does_not_hide_matching_priors(ledger):
    _register(ledger, receptor_id="R2", pose_cluster="tested", score=-8, strain_kcal_mol=4)
    _register(ledger, receptor_id="R1", pose_cluster="other", score=-9, strain_kcal_mol=3)
    feedback = _feedback(ledger, {"receptor_id": "R2"}, auto_retire_falsified=False)
    (resolution,) = feedback["disagreement_resolutions"]
    assert {row["value"] for row in resolution["ranking"] if row["evidence_class"] == "predicted_model"} == {-8}
    assert feedback["molcat_veto_gates"]["max_strain_kcal_mol"] == 3.5
    assert not ledger.list_retirements()


def test_unqualified_summary_cannot_choose_between_registered_poses(ledger):
    for receptor in ("R1", "R2"):
        _register(ledger, receptor_id=receptor, pose_cluster="shared")
    feedback = _feedback(ledger, {})
    assert not feedback["falsification_events"]
    assert feedback["review_parent_ids"] == ["P"]
    assert not ledger.list_retirements()
    assert all(h.status == "active" for h in ledger.list_hypotheses())


def test_retirement_replay_blocks_only_the_same_pose(ledger):
    scope = {"receptor_id": "R1", "pose_cluster": "shared"}
    _register(ledger, score=-8, **scope)
    _feedback(ledger, scope)
    other = _register(ledger, receptor_id="R2", pose_cluster="shared", score=-8)
    repeat = _register(ledger, parent="again", score=-8, **scope)
    assert ledger.get_hypothesis(repeat).status == "gated"
    assert not ledger.list_measurements(parent_id="again", view="active")
    assert ledger.get_hypothesis(other).status == "active"
    replay = _feedback(ledger, scope)
    assert replay["review_parent_ids"] == ["P"]
    assert not replay["falsification_events"]
    assert not replay["molcat_veto_gates"]["cascade_overrides"]


def test_mixed_summary_does_not_pool_evidence_or_export_global_limits(ledger):
    good = _register(ledger, receptor_id="R1", score=-8)
    bad = _register(ledger, receptor_id="R2", score=-8)
    feedback = _feedback(ledger,
        {"receptor_id": "R1", "ligand_rmsd_angstrom": 1, "contact_occupancy": 0.9},
        {"receptor_id": "R2"},
    )
    assert ledger.get_hypothesis(good).status == "active"
    assert ledger.get_hypothesis(bad).status == "falsified"
    (event,) = feedback["falsification_events"]
    assert event["evidence_record_ids"] == [
        m.record_id for m in ledger.list_measurements(evidence_class="measured_here")
        if m.premise_scope["receptor_id"] == "R2"
    ]
    assert not feedback["validated_survivor_ids"]
    assert not feedback["molcat_veto_gates"]["excluded_parent_ids"]
    assert not feedback["molcat_veto_gates"]["cascade_overrides"]


def test_single_default_pose_still_inherits_and_cascades(ledger):
    hid = _register(ledger, score=-8, pose_cluster="only")
    assert hid == "hyp_pose_P"
    _feedback(ledger, {})
    assert ledger.get_hypothesis(hid).status == "falsified"
    assert not ledger.list_measurements(evidence_class="predicted_model", view="active")
