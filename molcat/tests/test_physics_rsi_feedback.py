"""Verify Physics RSI import and selection against synthetic parent records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from molcat.artifacts.models import ArtifactRef
from molcat.cascade import build_funnel, build_intent_cascade, load_cascade_config, lower_cascade
from molcat.cascade.execution import execution_report
from molcat.chemistry.gates import GateEvaluation, HardGateEvaluator
from molcat.cli import main
from molcat.contracts import PARENT_V1
from molcat.errors import ConfigError
from molcat.plugins.api import StageContext, StageInput, StageRequest
from molcat.plugins.builtin import diversity
from molcat.plugins.builtin.hard_gate import RDKitHardGatePlugin


def _row(parent_id: str, direction: str = "positive") -> dict[str, Any]:
    return {
        "parent_id": parent_id,
        "direction": direction,
        "codes": ["test"],
        "evidence": [{"endpoint": "example", "value": 0.0, "source": "fixture"}],
    }


def _feedback(positive: list[str], negative: list[str]) -> dict[str, Any]:
    return {
        "schema": "md-dmta-feedback/1",
        "positive_parent_ids": positive,
        "candidate_feedback": [_row(pid) for pid in positive]
        + [_row(pid, "negative") for pid in negative],
        "molcat_veto_gates": {"excluded_parent_ids": negative},
    }


def _input(path: Path) -> StageInput:
    return StageInput(
        ref=ArtifactRef(artifact_id="artifact:sha256:" + "1" * 64, kind=PARENT_V1.id),
        root=path.parent,
        contract_id=PARENT_V1.id,
        file_paths=(path.name,),
    )


def _score(pid: str, score: float) -> dict[str, Any]:
    return {
        "parent_id": pid,
        "score_kcal_mol": score,
        "protocol_id": "test-protocol",
        "source_sha256": ["b" * 64],
        "n_observations": 1,
    }


def _report(cascade: Any, lowered: Any, responses: dict[str, Any]) -> dict[str, Any]:
    settings = {s.id: s.config for s in lowered.pipeline.stages}
    state = Mock(run_id="offline", revision_id="fixture", stages=[], error=None)
    state.status.value = "SUCCEEDED"
    for stage_id in responses:
        saved = Mock(stage_id=stage_id)
        saved.output_ref.artifact_id = stage_id
        saved.output_ref.file_paths = ()
        saved.model_dump.return_value = {"stage_id": stage_id}
        state.stages.append(saved)
    store = Mock()
    store.get_manifest.side_effect = lambda key: Mock(
        files=(),
        metadata={"plugin_config": dict(settings[key]), "response_metadata": dict(responses[key])},
    )
    return execution_report(
        cascade,
        lowered,
        state,
        build_funnel(lowered, cascade, state, store),
        store,
        config_sha256="fixture",
        library_sha256=None,
    )


@pytest.mark.parametrize(("budget", "cap"), [(1, 2), (2, 2), (4, 1)])
def test_rsi_cli_to_hard_gate_and_shortlist(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    budget: int,
    cap: int,
) -> None:
    def tie(parent_id: str) -> str:
        return hashlib.sha256(f"20260823\0{parent_id}".encode()).hexdigest()

    first, second, third, fourth = sorted("abcd", key=tie)
    positives = [third, fourth, "veto", "absent"]
    feedback = _feedback(positives, ["veto"])
    feedback["validated_survivor_ids"] = [first]
    feedback["validated_fep_winners"] = [second]
    report = {"schema": "md-multilevel-physics-rsi/1", "dmta_feedback": feedback}
    source = tmp_path / "rsi.json"
    source.write_text(json.dumps(report), encoding="utf-8")
    config = tmp_path / "cascade.json"
    assert (
        main(
            [
                "init-cascade",
                "--prism-feedback",
                str(source),
                "--no-docking",
                "--target-count",
                str(budget),
                "--set",
                f"finalize.shortlist_select.max_per_scaffold={cap}",
                "--output",
                str(config),
                "--json",
            ]
        )
        == 0
    )
    details = json.loads(capsys.readouterr().out)["prism_feedback"]
    assert details["positive_parent_ids"] == sorted([third, fourth, "absent"])
    assert details["unapplied_overrides"][0]["parent_ids"] == ["veto"]
    cascade = load_cascade_config(config)
    lowered = lower_cascade(cascade, allow_missing_library=True)
    settings = {s.id: s.config for s in lowered.pipeline.stages}
    assert settings["shortlist_select"]["priority_parent_ids"] == details["positive_parent_ids"]
    assert settings["structure_validity"]["excluded_parent_ids"] == ["veto"]

    # Exercise the actual decision and allocation plugins without chemistry computation.
    monkeypatch.setattr(HardGateEvaluator, "evaluate", lambda *_: GateEvaluation(passed=True))
    monkeypatch.setattr(diversity, "_molecule", lambda smiles, _: smiles)
    monkeypatch.setattr(
        diversity, "_scaffold_values", lambda group, **_: (group, None, None, None, None)
    )
    parents = tmp_path / "parents.parquet"
    rows = [
        {
            "parent_id": pid,
            "identity_policy_id": "test",
            "registration_key": pid,
            "parent_smiles": "group2" if pid == second else "group1",
            "duplicate_count": 1,
        }
        for pid in (first, second, third, fourth, "veto")
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=PARENT_V1.schema), parents)
    gate_dir = tmp_path / "gate"
    gate = RDKitHardGatePlugin().execute(
        StageRequest(
            stage_id="structure_validity",
            inputs={"parents": _input(parents)},
            config=settings["structure_validity"],
        ),
        StageContext(gate_dir),
    )
    assert gate.metadata["parent_exclusions"] == {"matched": 1, "unmatched_parent_ids": []}
    survivors = gate_dir / gate.outputs["primary"].file_paths[0]

    def select(folder: str, options: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        output = tmp_path / folder
        result = diversity.NativeScaffoldRoundRobinSelectorV2Plugin().execute(
            StageRequest(
                stage_id="shortlist_select", inputs={"parents": _input(survivors)}, config=options
            ),
            StageContext(output),
        )
        decisions = pq.read_table(output / result.outputs["selection"].file_paths[0]).to_pylist()
        return result.metadata, {row["parent_id"]: row for row in decisions}

    default, baseline = select("normal", dict(settings["shortlist_select"], priority_parent_ids=[]))
    metadata, decisions = select("feedback", settings["shortlist_select"])
    assert default["quota_policy_id"] != metadata["quota_policy_id"]
    assert baseline[first]["global_rank"] == 0
    assert decisions[third]["global_rank"] == 0
    assert decisions[third]["reason_code"] == "SELECTED_PRIORITY_PARENT"
    assert set(decisions) == {first, second, third, fourth}
    assert all(
        r["priority_score"] is None and r["tie_break_key"] == tie(pid)
        for pid, r in decisions.items()
    )
    # A second positive from the same scaffold still waits for the other scaffold.
    assert decisions[second]["selected"] is (budget > 1)
    assert not decisions[fourth]["selected"]
    if cap == 1:
        assert decisions[fourth]["reason_code"] == "NOT_SELECTED_SCAFFOLD_CAP"
    assert metadata["priority_selection"] == {
        "matched": 2,
        "selected_parent_ids": [third],
        "unselected_parent_ids": [fourth],
        "unmatched_parent_ids": ["absent"],
    }
    # Only the two executed plugins publish selection evidence in this fixture.
    responses = {"structure_validity": gate.metadata, "shortlist_select": metadata}
    report = _report(cascade, lowered, responses)
    assert report["prism_feedback"] == details
    assert report["parent_exclusions"]["structure_validity"] == gate.metadata["parent_exclusions"]
    assert report["priority_selection"]["shortlist_select"] == metadata["priority_selection"]


@pytest.mark.parametrize("budget", [2, 4])
def test_mmpbsa_reorders_scored_slots_without_moving_unscored_parents(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, budget: int
) -> None:
    ids = sorted("abcdef", key=lambda pid: hashlib.sha256(f"20260823\0{pid}".encode()).hexdigest())
    slow, unscored, best, middle, other, positive = ids
    feedback = _feedback([positive], ["veto"])
    feedback["candidate_feedback"].append(
        {"parent_id": best, "direction": "review", "codes": ["MMPBSA_SCORE_ONLY"]}
    )
    feedback["mmpbsa_scores"] = [
        _score(pid, value)
        for pid, value in [
            (positive, 100),
            (slow, 5),
            (best, -5),
            (middle, 0),
            ("absent", -6),
            ("veto", -7),
            ("campaign-blocked", -8),
        ]
    ]
    source = tmp_path / "campaign.json"
    source.write_text(
        json.dumps(
            {
                "schema": "md-dmta-campaign/1",
                "survivor_ids": [*ids, "absent", "veto"],
                "round2_retriage": {"priority_review_ids": [positive]},
                "dmta_feedback": feedback,
            }
        )
    )
    config = tmp_path / "cascade.json"
    assert (
        main(
            [
                "init-cascade",
                "--prism-feedback",
                str(source),
                "--no-docking",
                "--target-count",
                str(budget),
                "--set",
                "finalize.shortlist_select.max_per_scaffold=1",
                "--output",
                str(config),
                "--json",
            ]
        )
        == 0
    )
    details = json.loads(capsys.readouterr().out)["prism_feedback"]
    assert details["unapplied_overrides"][0]["parent_ids"] == ["campaign-blocked", "veto"]
    cascade = load_cascade_config(config)
    lowered = lower_cascade(cascade, allow_missing_library=True)
    settings = next(s.config for s in lowered.pipeline.stages if s.id == "shortlist_select")
    assert settings["mmpbsa_scores"] == details["mmpbsa_scores"]

    monkeypatch.setattr(diversity, "_molecule", lambda smiles, _: smiles)
    monkeypatch.setattr(
        diversity, "_scaffold_values", lambda group, **_: (group, None, None, None, None)
    )
    rows = [
        {
            "parent_id": pid,
            "identity_policy_id": "fixture",
            "registration_key": pid,
            "parent_smiles": slow if pid == middle else pid,
            "duplicate_count": 1,
        }
        for pid in reversed(ids)
    ]
    parents = tmp_path / "parents.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=PARENT_V1.schema), parents)

    def select(folder: str, options: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        out = tmp_path / folder
        response = diversity.NativeScaffoldRoundRobinSelectorV2Plugin().execute(
            StageRequest(
                stage_id="shortlist_select", inputs={"parents": _input(parents)}, config=options
            ),
            StageContext(out),
        )
        decisions = pq.read_table(out / response.outputs["selection"].file_paths[0]).to_pylist()
        selected = pq.read_table(out / response.outputs["primary"].file_paths[0])
        assert set(selected.column("parent_id").to_pylist()) == {
            row["parent_id"] for row in decisions if row["selected"]
        }
        return response.metadata, {row["parent_id"]: row for row in decisions}

    before, baseline = select("before", dict(settings, mmpbsa_scores=[]))
    after, actual = select("after", settings)
    assert before["quota_policy_id"] != after["quota_policy_id"]
    assert baseline[slow]["global_rank"] == 1
    assert actual[positive]["global_rank"] == 0
    assert actual[best]["global_rank"] == 1
    assert actual[best]["priority_score"] == -5
    assert actual[slow]["reason_code"] == "NOT_SELECTED_SCAFFOLD_CAP"
    assert actual[middle]["selected"] is (budget == 4)
    assert actual[middle]["basket_rank"] == 0
    assert sum(row["selected"] for row in actual.values()) == budget
    for pid in (unscored, other):
        for field in ("global_rank", "basket_rank", "tie_break_key", "selected", "priority_score"):
            assert actual[pid][field] == baseline[pid][field]
    evidence = after["mmpbsa_selection"]
    assert evidence["matched"] == 4
    assert evidence["protocol_id"] == "test-protocol"
    assert evidence["unmatched_parent_ids"] == ["absent"]
    assert evidence["selected_parent_ids"] == [positive, best] + ([middle] if budget == 4 else [])
    assert evidence["reassigned_slots"] == {best: slow, middle: best, slow: middle}
    report = _report(cascade, lowered, {"shortlist_select": after})
    assert report["mmpbsa_selection"]["shortlist_select"] == evidence


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        [_score("p", 0), _score("p", 1)],
        [_score("p", 0), dict(_score("q", 1), protocol_id="other")],
        [dict(_score("p", 0), protocol_id=" ")],
        [_score("", 0)],
        [dict(_score("p", 0), source_sha256=[])],
        [dict(_score("p", 0), source_sha256=["g" * 64])],
        [dict(_score("p", 0), n_observations=0)],
        [dict(_score("p", 0), n_observations=2)],
        [dict(_score("p", 0), n_observations=2, source_sha256=["a" * 64, "A" * 64])],
        [dict(_score("p", 0), n_observations=True)],
        [_score("p", float("nan"))],
        [_score("p", float("inf"))],
        [_score("p", True)],
    ],
)
def test_mmpbsa_requires_comparable_finite_sourced_scores(invalid: Any) -> None:
    feedback = dict(_feedback([], []), mmpbsa_scores=invalid)
    with pytest.raises(ConfigError, match="mmpbsa_scores"):
        build_intent_cascade(prism_feedback=feedback)


def test_mmpbsa_manual_opt_out_and_negative_evidence() -> None:
    feedback = dict(_feedback([], []), mmpbsa_scores=[_score("p", 3), _score("bad", -8)])
    feedback["candidate_feedback"] = [_row("bad", "negative")]
    _, summary = build_intent_cascade(
        prism_feedback=feedback,
        overrides=("finalize.shortlist_select.mmpbsa_scores=[]",),
    )
    details = summary["prism_feedback"]
    assert not details["applied_overrides"]
    assert details["mmpbsa_scores"] == [_score("p", 3)]
    assert any("--set" in item["reason"] for item in details["unapplied_overrides"])


@pytest.mark.parametrize("tie", [True, False])
def test_hash_budget_reorders_only_scored_slots(tmp_path: Path, tie: bool) -> None:
    ids = sorted("abc", key=lambda pid: hashlib.sha256(f"20260823\0{pid}".encode()).hexdigest())
    first, missing, last = ids
    data = [
        {
            "parent_id": pid,
            "identity_policy_id": "test",
            "registration_key": pid,
            "parent_smiles": "stub",
            "duplicate_count": 1,
        }
        for pid in ids
    ]
    path = tmp_path / "parents.parquet"
    pq.write_table(pa.Table.from_pylist(data, schema=PARENT_V1.schema), path)
    options = {
        "target_count": 2,
        "mmpbsa_scores": [_score(last, 0), _score(first, 0 if tie else 1)],
    }
    result = diversity.NativeHashBudgetSelectorPlugin().execute(
        StageRequest(stage_id="budget", inputs={"parents": _input(path)}, config=options),
        StageContext(tmp_path),
    )
    rows = pq.read_table(tmp_path / result.outputs["selection"].file_paths[0]).to_pylist()
    ranks = {row["parent_id"]: row["global_rank"] for row in rows}
    assert ranks[missing] == 1
    assert ranks[first if tie else last] == 0
    assert ranks[last if tie else first] is None


@pytest.mark.parametrize(
    "wrapper",
    [None, "md-bridge-prism-to-cat/1", "md-multilevel-physics-rsi/1", "md-dmta-campaign/1"],
)
def test_conflicting_review_and_unsubstantiated_candidates_receive_no_priority(
    wrapper: str | None,
) -> None:
    feedback = _feedback(["p", "n", "r", "x", "missing"], ["n"])
    feedback["candidate_feedback"] = [
        _row("p"),
        _row("n"),
        _row("r"),
        _row("r", "review"),
        dict(_row("x"), evidence=[]),
        _row("not-requested"),
    ]
    report = {"schema": wrapper, "dmta_feedback": feedback} if wrapper else feedback
    _, summary = build_intent_cascade(prism_feedback=report, include_docking=False)
    assert summary["prism_feedback"]["positive_parent_ids"] == ["p"]
    _, manual = build_intent_cascade(
        prism_feedback=report,
        include_docking=False,
        overrides=("finalize.shortlist_select.priority_parent_ids=[]",),
    )
    vetoes = manual["prism_feedback"]["applied_overrides"]
    assert [item["path"] for item in vetoes] == ["settings.excluded_parent_ids"]
    assert any(
        "--set" in item["reason"] for item in manual["prism_feedback"]["unapplied_overrides"]
    )


@pytest.mark.parametrize(
    "evidence",
    [
        None,
        [{"source": "fixture", "value": 1.0}],
        [{"endpoint": "example", "source": "", "value": 1.0}],
        [{"endpoint": "example", "source": "fixture", "value": True}],
        [{"endpoint": "example", "source": "fixture", "value": float("nan")}],
        [{"endpoint": "example", "source": "fixture", "value": 1.0, "converged": False}],
        [
            {
                "endpoint": "example",
                "source": "fixture",
                "value": 1.0,
                "evidence_class": "predicted_model",
            }
        ],
    ],
)
def test_positive_id_requires_a_supported_observation(evidence: Any) -> None:
    report = _feedback(["p"], [])
    if evidence is None:
        del report["candidate_feedback"]
    else:
        report["candidate_feedback"][0]["evidence"] = evidence
    _, summary = build_intent_cascade(prism_feedback=report, include_docking=False)
    assert not summary["prism_feedback"]["applied_overrides"]
    assert summary["prism_feedback"]["unapplied_overrides"][0]["parent_ids"] == ["p"]


def test_survivors_and_fep_winners_alone_are_not_positive_feedback() -> None:
    report = _feedback([], [])
    report.update(validated_survivor_ids=["a"], validated_fep_winners=["b"])
    _, summary = build_intent_cascade(prism_feedback=report, include_docking=False)
    assert not summary["prism_feedback"]["applied_overrides"]


def test_multi_campaign_report_requires_single_campaign_export() -> None:
    report = {"schema": "md-multilevel-physics-rsi/1", "dmta_feedback": None}
    with pytest.raises(ConfigError, match="single-campaign") as error:
        build_intent_cascade(prism_feedback=report)
    assert error.value.code == "INTENT_PRISM_FEEDBACK_INVALID"


@pytest.mark.parametrize("ok", [True, False])
def test_campaign_file_requires_success_and_only_uses_explicit_feedback(
    tmp_path: Path, ok: bool
) -> None:
    report = {
        "schema": "md-dmta-campaign/1",
        "ok": ok,
        "survivor_ids": ["review", "positive", "not_prioritized"],
        "round2_retriage": {"priority_review_ids": ["positive", "vetoed"]},
        "dmta_feedback": _feedback(["positive", "vetoed", "not_prioritized"], ["negative"]),
    }
    path = tmp_path / "campaign.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    if not ok:
        with pytest.raises(ConfigError, match="successful"):
            build_intent_cascade(prism_feedback=path)
        return
    cascade, summary = build_intent_cascade(prism_feedback=path, include_docking=False)
    assert summary["prism_feedback"]["positive_parent_ids"] == ["positive"]
    assert summary["prism_feedback"]["unapplied_overrides"][0]["parent_ids"] == [
        "not_prioritized",
        "vetoed",
    ]
    stages = lower_cascade(cascade, allow_missing_library=True).pipeline.stages
    config = {stage.id: stage.config for stage in stages}
    assert config["structure_validity"]["excluded_parent_ids"] == ["negative"]
    assert config["shortlist_select"]["priority_parent_ids"] == ["positive"]
