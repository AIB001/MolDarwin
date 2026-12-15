"""Offline cross-interface checks for PRISM feedback and MolCat decisions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from molcat.artifacts.models import ArtifactRef
from molcat.cascade import build_intent_cascade, load_cascade_config, lower_cascade
from molcat.chemistry.gates import GateEvaluation, HardGateEvaluator
from molcat.cli import main
from molcat.contracts import PARENT_V1
from molcat.errors import ConfigError
from molcat.plugins.api import StageContext, StageInput, StageRequest
from molcat.plugins.builtin.hard_gate import RDKitHardGatePlugin
from molcat.plugins.builtin.md_handoff_gate import MdHandoffGateConfig, _verdict


def _feedback(**fields: Any) -> dict[str, Any]:
    return {"schema": "md-dmta-feedback/1", "molcat_veto_gates": fields}


def test_bridge_to_cli_to_compiled_limits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bridge = pytest.importorskip("md_harness.bridges.prism_to_cat")
    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "parent_id": "P",
                        "protonation_state_id": "INHERITED_FROM_STANDARDIZER",
                        "ligand_rmsd_angstrom": 5.0,
                        "contact_occupancy": 0.1,
                        "converged": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    report = bridge.build_prism_to_cat_handoff(summary_paths=[summary])
    assert report["ok"]
    veto = report["dmta_feedback"]["molcat_veto_gates"]
    assert veto["excluded_parent_ids"] == ["P"]
    assert veto["retired_protonation_state_ids"] == []
    assert veto["cascade_overrides"] == [
        "finalize.shortlist_select.max_per_scaffold=8",
        "pose_strain.gate.maximum=4.5",
    ]
    handoff = tmp_path / "handoff.json"
    handoff.write_text(json.dumps(report), encoding="utf-8")
    config = tmp_path / "cascade.json"
    assert (
        main(["init-cascade", "--prism-feedback", str(handoff), "--output", str(config), "--json"])
        == 0
    )
    details = json.loads(capsys.readouterr().out)["prism_feedback"]
    cascade = load_cascade_config(config)
    assert cascade.metadata["prism_feedback"] == details
    plan = lower_cascade(cascade, allow_missing_library=True, allow_missing_target=True)
    stages = {s.id: s.config for s in plan.pipeline.stages}
    assert stages["pose_strain__gate"]["maximum"] == veto["max_strain_kcal_mol"]
    assert "settings" not in stages["pose_strain__gate"]
    assert stages["structure_validity"]["excluded_parent_ids"] == ["P"]
    assert stages["shortlist_select"]["max_per_scaffold"] == 8
    skipped = {item["target"]: item["reason"] for item in details["unapplied_overrides"]}
    assert "trajectory" in skipped["max_pose_rmsd_angstrom"]
    assert "trajectory" in skipped["min_contact_occupancy"]


def test_native_parent_veto_rejects_named_parent_and_records_unknown_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    feedback = _feedback(excluded_parent_ids=["B", "missing", "B"], max_strain_kcal_mol=4.5)
    cascade, summary = build_intent_cascade(include_docking=False, prism_feedback=feedback)
    assert summary["prism_feedback"]["unapplied_overrides"][0]["target"] == "pose_strain"
    plan = lower_cascade(cascade, allow_missing_library=True)
    hard_gate = next(s for s in plan.pipeline.stages if s.id == "structure_validity")
    assert hard_gate.config["excluded_parent_ids"] == ["B", "missing"]
    source = tmp_path / "parents.parquet"
    rows = [
        {
            "parent_id": parent,
            "parent_smiles": "placeholder",
            "identity_policy_id": "test",
            "registration_key": parent,
            "duplicate_count": 1,
        }
        for parent in ("A", "B")
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=PARENT_V1.schema), source)
    stage_input = StageInput(
        ref=ArtifactRef(artifact_id="artifact:sha256:" + "1" * 64, kind=PARENT_V1.id),
        root=tmp_path,
        contract_id=PARENT_V1.id,
        file_paths=(source.name,),
    )
    request = StageRequest(
        stage_id=hard_gate.id, inputs={"parents": stage_input}, config=hard_gate.config
    )
    # Test the exclusion decision without chemistry work.
    monkeypatch.setattr(HardGateEvaluator, "evaluate", lambda *_: GateEvaluation(passed=True))
    out = tmp_path / "staging"
    response = RDKitHardGatePlugin().execute(request, StageContext(out))
    assert response.metadata["parent_exclusions"] == {
        "matched": 1,
        "unmatched_parent_ids": ["missing"],
    }
    assert pq.read_table(out / response.outputs["primary"].file_paths[0])[
        "parent_id"
    ].to_pylist() == ["A"]
    decisions = pq.read_table(out / response.outputs["decisions"].file_paths[0]).to_pylist()
    assert [(r["entity_id"], r["reason_code"]) for r in decisions if r["outcome"] == "REJECT"] == [
        ("B", "EXCLUDED_PARENT_ID")
    ]


@pytest.mark.parametrize(
    ("gate_path", "step_path"),
    [
        ("maximum", "max_per_scaffold"),
        ("gate.settings.maximum", "settings.max_per_scaffold"),
    ],
)
def test_partial_legacy_feedback_does_not_override_caller_or_guess_a_redock_limit(
    gate_path: str, step_path: str
) -> None:
    feedback = _feedback(
        max_strain_kcal_mol=4.1,
        excluded_parent_ids=["bad"],
        cascade_overrides=[
            "finalize.shortlist_select.max_per_scaffold=8",
            "redock_rmsd.gate.settings.maximum=0.25",
            "docking_interactions.gate.settings.minimum=0.8",
            "unknown.threshold=2",
        ],
    )
    cascade, summary = build_intent_cascade(prism_feedback=feedback)
    criteria = {c.id: c for tier in cascade.tiers for c in tier.criteria}
    assert criteria["pose_strain"].gate.settings["maximum"] == 4.1
    assert criteria["redock_consistency"].gate.settings["maximum"] == 2.0
    skipped = summary["prism_feedback"]["unapplied_overrides"]
    assert len(skipped) == 3 and all(item["reason"] for item in skipped)
    cascade, summary = build_intent_cascade(
        prism_feedback=feedback,
        overrides=(
            f"pose_strain.{gate_path}=6.0",
            "structure_validity.excluded_parent_ids=[]",
            f"finalize.shortlist_select.{step_path}=12",
        ),
    )
    criteria = {c.id: c for tier in cascade.tiers for c in tier.criteria}
    assert criteria["pose_strain"].gate.settings["maximum"] == 6.0
    assert criteria["structure_validity"].settings["excluded_parent_ids"] == []
    assert (
        next(s for s in cascade.finalize.steps if s.id == "shortlist_select").settings[
            "max_per_scaffold"
        ]
        == 12
    )
    assert not summary["prism_feedback"]["applied_overrides"]
    assert (
        sum("--set" in item["reason"] for item in summary["prism_feedback"]["unapplied_overrides"])
        == 3
    )


def test_legacy_feedback_does_not_veto_generic_state_labels() -> None:
    labels = ["INHERITED_FROM_STANDARDIZER", "PRISM_MOLECULES_H", "unspecified_explicit_h"]
    feedback = _feedback(retired_protonation_state_ids=[*labels, "explicit-id"])
    cascade, summary = build_intent_cascade(
        prism_feedback=feedback,
        enable=("molcat_handoff_conformer",),
        overrides=("molcat_handoff_conformer.protonation_state_id=explicit-id",),
    )
    handoff = next(
        c for tier in cascade.tiers for c in tier.criteria if c.criterion == "md_system_handoff"
    )
    assert handoff.gate.settings["retired_protonation_state_ids"] == ["explicit-id"]
    details = summary["prism_feedback"]
    assert details["retired_protonation_state_ids"] == ["explicit-id"]
    skipped = details["unapplied_overrides"]
    assert len(skipped) == 1 and skipped[0]["target"] == "retired_protonation_state_ids"
    assert all(label in skipped[0]["reason"] for label in labels)


def test_default_handoff_provenance_cannot_enforce_state_veto() -> None:
    cascade, summary = build_intent_cascade(
        prism_feedback=_feedback(retired_protonation_state_ids=["retired"]),
        enable=("molcat_handoff_conformer",),
    )
    handoff = next(
        c for tier in cascade.tiers for c in tier.criteria if c.criterion == "md_system_handoff"
    )
    assert "retired_protonation_state_ids" not in handoff.gate.settings
    details = summary["prism_feedback"]
    assert not details["applied_overrides"]
    assert "no explicit protonation state" in details["unapplied_overrides"][0]["reason"]


def test_legacy_strain_and_handoff_state_veto() -> None:
    feedback = _feedback(
        cascade_overrides=["docking_strain_energy.gate.settings.maximum=3.25"],
        retired_protonation_state_ids=["retired"],
        retired_pose_clusters=["cluster"],
        require_explicit_3d_h=True,
    )
    cascade, summary = build_intent_cascade(
        prism_feedback=feedback,
        enable=("molcat_handoff_conformer",),
        overrides=("molcat_handoff_conformer.protonation_state_id=retired",),
    )
    criteria = {c.id: c for tier in cascade.tiers for c in tier.criteria}
    assert criteria["pose_strain"].gate.settings["maximum"] == 3.25
    handoff = next(c for c in criteria.values() if c.criterion == "md_system_handoff")
    config = MdHandoffGateConfig.model_validate(handoff.gate.settings)
    row = {"status": "OK", "coordinate_source": "EMBEDDED_CONFORMER", "hydrogens": "EXPLICIT_ALL"}
    assert _verdict(dict(row, protonation_state_id="retired"), config)[0] == (
        "MD_HANDOFF_RETIRED_PROTONATION_STATE"
    )
    assert _verdict(dict(row, protonation_state_id="other"), config)[0] == ""
    assert _verdict(dict(row, hydrogens="POLAR_ONLY"), config)[0] == (
        "MD_HANDOFF_HYDROGENS_POLAR_ONLY"
    )
    assert {s["target"] for s in summary["prism_feedback"]["unapplied_overrides"]} == {
        "retired_pose_clusters"
    }


@pytest.mark.parametrize(
    "feedback",
    [
        {"ok": False, "dmta_feedback": _feedback(excluded_parent_ids=["A"])},
        {"schema": "unknown", "molcat_veto_gates": {}},
        _feedback(excluded_parent_ids="one-string"),
        _feedback(max_strain_kcal_mol=float("nan")),
    ],
)
def test_bad_feedback_is_not_treated_as_an_empty_success(feedback: dict[str, Any]) -> None:
    with pytest.raises(ConfigError) as error:
        build_intent_cascade(prism_feedback=feedback)
    assert error.value.code == "INTENT_PRISM_FEEDBACK_INVALID"
