"""Blind handoff integrity using small native reports and temporary artifacts."""

import csv
import json
from pathlib import Path

import pytest

from md_harness.bridges import screen
from md_harness.ledger.models import sha256_file


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "molcat/src"))
    monkeypatch.setattr(screen, "MIN_PARENTS", 1)
    from molcat.screening_engine import score_and_route_library

    pool, scores, exits = (tmp_path / name for name in ("pool.csv", "scores.json", "exits.jsonl"))
    pool.write_text("parent_id,smiles\na,C\nb,CC\nc,CCC\n")
    report = score_and_route_library(
        [
            {"candidate_id": "a", "unidock_score": 0},
            {"candidate_id": "b", "score": -10},
        ]
    )
    event = dict(entity_id="c", stage="prep", tool_used="reader", decision="failed", reason="error")
    args = dict(pool=pool, scores=scores, exits=exits, output_dir=tmp_path / "out", ledger_dir=None)
    return args, report, event


@pytest.mark.parametrize(
    "damage",
    [
        lambda r, e: r.pop("trace_rows"),
        lambda r, e: r["trace_rows"][0].update(score_kcal=False),  # False compares equal to zero.
        lambda r, e: r["trace_rows"][0].update(effective_uncertainty=0.5),
        lambda r, e: r["trace_rows"][0].update(probes_fired=["l2_engine_weights"]),
        lambda r, e: r["ranked"][0].pop("score_sources"),
        lambda r, e: r["ranked"][0].update(unidock_score=True),
        lambda r, e: r["ranked"][0].update(rank=1),
        lambda r, e: r["ranked"][0].update(smiles="C"),
        lambda r, e: r["ranked"][0].update(posebusters_valid=False),
        lambda r, e: r["ranked"].reverse(),
        lambda r, e: r["ranked"][0].update(metadata={"is_lab": True}),
        lambda r, e: r["trace_rows"][0].update(correct=True),
        lambda r, e: r.update(sources={"a": ["library"]}),
        lambda r, e: e.update(label=False),
        lambda r, e: e.update(reason="source:lab"),
        lambda r, e: e.update(rank=1),
    ],
)
def test_invalid_handoff_leaves_no_freeze(inputs, damage):
    args, report, event = inputs
    damage(report, event)
    args["scores"].write_text(json.dumps(report))
    args["exits"].write_text(json.dumps(event))
    with pytest.raises(ValueError):
        screen.freeze_screen(**args)
    assert not args["output_dir"].exists()


@pytest.mark.parametrize("percent", [False, True, 0, -1, 21, 20.0, "10"])
def test_invalid_percentile_rejected(inputs, percent):
    args, report, event = inputs
    args["scores"].write_text(json.dumps(report))
    args["exits"].write_text(json.dumps(event))
    with pytest.raises(ValueError, match="--top-percent"):
        screen.freeze_screen(**args, top_percent=percent)
    assert not args["output_dir"].exists()


def test_partial_score_is_a_failed_measurement_not_a_chemical_rejection(inputs):
    from molcat.screening_engine import score_and_route_library

    args, _, event = inputs
    report = score_and_route_library([
        {"candidate_id": "a", "unidock_score": -15},
        {"candidate_id": "b", "unidock_score": -10, "gnina_cnn_affinity": 7.5},
    ])
    args["scores"].write_text(json.dumps(report))
    args["exits"].write_text(json.dumps(event))
    receipt = screen.freeze_screen(**args)
    rows = [json.loads(line) for line in Path(receipt["trace_path"]).read_text().splitlines()]
    failed = next(row for row in rows if row["entity_id"] == "a")
    assert failed["rank"] is None and failed["decision"] == "failed"
    assert failed["reason"] == "incomplete_engine_coverage"
    assert failed["scores"] == {"unidock_score": -15}
    assert failed["missing_engines"] == ["gnina_cnn_affinity"]
    assert receipt["counts"]["failed"] == 2
    partial = next(row for row in report["ranked"] if row["candidate_id"] == "a")
    partial.update(score_comparable=True, missing_engines=[])
    with pytest.raises(ValueError, match="coverage"):
        list(screen._score_rows(report, {"a": "C", "b": "CC"}, 1))


def test_duplicate_json_fields_cannot_hide_an_outcome(inputs):
    args, report, event = inputs
    args["scores"].write_text(json.dumps(report))
    args["exits"].write_text('{"decision":"selected",' + json.dumps(event)[1:])
    with pytest.raises(ValueError, match="Duplicate JSON field"):
        screen.freeze_screen(**args)
    assert not args["output_dir"].exists()


def test_scores_changed_during_validation_prevent_freeze(inputs, monkeypatch):
    args, report, event = inputs
    args["scores"].write_text(json.dumps(report))
    args["exits"].write_text(json.dumps(event))
    read_exits = screen._early_exits

    def change_scores(path):
        args["scores"].write_text("{}")
        yield from read_exits(path)

    monkeypatch.setattr(screen, "_early_exits", change_scores)
    with pytest.raises(ValueError, match="input changed"):
        screen.freeze_screen(**args)
    assert not args["output_dir"].exists()


def test_global_order_skips_vetoes_but_keeps_every_outcome(inputs):
    from molcat.screening_engine import score_and_route_library

    args, _, event = inputs
    args["pool"].write_text("parent_id,smiles\n" + "".join(f"{p},s{p}\n" for p in "abcdefg"))
    report = score_and_route_library(
        [
            {"candidate_id": "d", "unidock_score": -11, "uncertainty": 3},
            {"candidate_id": "b", "score": -10},
            {"candidate_id": "a", "unidock_score": -10},
            {"candidate_id": "e", "unidock_score": -20, "posebusters_valid": False},
            {"candidate_id": "f", "score": -20, "pose_3d_explicit_h_valid": False},
            {"candidate_id": "g", "score": 0},
        ]
    )
    args["scores"].write_text(json.dumps(report))
    args["exits"].write_text(json.dumps(event))
    receipt = screen.freeze_screen(**args)
    assert receipt["counts"] == {"selected": 1, "outside_top_k": 2, "failed": 1, "rejected": 3}
    with Path(receipt["trace_path"]).open() as stream:
        rows = {r["entity_id"]: r for r in map(json.loads, stream)}
    assert [rows[p]["rank"] for p in "abd"] == [1, 2, 3]
    assert all(rows[p]["rank"] is None for p in "cefg")
    assert [rows[p]["reason"] for p in "efg"] == [
        "posebusters_failed",
        "hard_chemistry_veto",
        "reject_cheap",
    ]
    assert rows["g"]["scores"] == {"score": 0}
    with Path(receipt["shortlist_path"]).open() as stream:
        assert [r["parent_id"] for r in csv.DictReader(stream)] == ["a"]


def test_all_early_exits_preserve_empty_native_screen(inputs):
    from molcat.screening_engine import score_and_route_library

    args, _, event = inputs
    args["pool"].write_text("parent_id,smiles\nc,CCC\n")
    args["scores"].write_text(json.dumps(score_and_route_library([])))
    args["exits"].write_text(json.dumps(event))
    receipt = screen.freeze_screen(**args)
    assert receipt["counts"] == {"failed": 1}
    paths = {key: args[key] for key in ("pool", "scores", "exits")}
    paths.update(trace=receipt["trace_path"], shortlist=receipt["shortlist_path"])
    assert receipt["sha256"] == {key: sha256_file(path) for key, path in paths.items()}
