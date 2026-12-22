"""Screen path changes are observable for all parents, retrieval only for lab parents."""

import pytest

from md_harness.verifier.micro_gandalf import compute_path_diff


def _row(pid, decision, **extra):
    if "sources" in extra:
        extra.setdefault("min_lab_recall_percent", 50)
    return {
        "schema": "md-screen-trace/1",
        "entity_id": pid,
        "decision": decision,
        "top_percent": 20,
        **extra,
    }


def _assert_rejected(baseline, evolved):
    for left, right in ((baseline, evolved), (evolved, baseline)):
        result = compute_path_diff(left, right)
        assert not result["ok"] and result["reason"]
        assert result["causal_verified"] is False
        assert result["discordant_help"] == result["discordant_harm"] == 0


@pytest.mark.parametrize(
    "annotations", [{}, {"sources": ["library"]}, {"sources": ["prism:model"]}]
)
def test_unlabeled_paths_are_descriptive_only(annotations):
    baseline = _row("a", "selected", gpu_hours=1, **annotations)
    evolved = _row("a", "rejected", probes_fired=["probe"], **annotations)
    result = compute_path_diff([baseline], [evolved], expected_probe_ids=["probe"])
    assert result["ok"] and result["n_paired"] == 1
    assert result["path_divergence_rate"] == result["probe_activation_rate"] == 1
    assert result["discordant_help"] == result["discordant_harm"] == 0
    assert result["mcnemar_p"] == 1
    assert result["causal_verified"] is False


def test_only_lab_retrieval_counts_even_when_sources_overlap():
    baseline = [
        _row("a", "outside_top_k", sources=["lab", "prism:model"], correct=False),
        _row("b", "selected", sources=["prism:model"]),
        _row("c", "failed", sources=["library"]),
    ]
    evolved = [
        _row("c", "selected", sources=["library"]),
        _row("b", "rejected", sources=["prism:model"]),
        _row("a", "selected", sources=["prism:model", "lab"], correct=True),
    ]
    gain = compute_path_diff(baseline, evolved)
    assert gain["ok"] and gain["causal_verified"]
    assert gain["n_paired"] == gain["diverged_count"] == 3
    assert (gain["discordant_help"], gain["discordant_harm"]) == (1, 0)
    loss = compute_path_diff(evolved, baseline)
    assert (loss["discordant_help"], loss["discordant_harm"]) == (0, 1)
    assert not loss["causal_verified"]


def test_screen_requires_same_grading_and_source_map_for_every_parent():
    miss = _row("a", "outside_top_k", sources=["lab"], correct=False)
    hit = _row("a", "selected", sources=["lab"], correct=True)
    competitor = _row("b", "selected", sources=["prism:model"])
    _assert_rejected([_row("a", "outside_top_k")], [hit])
    _assert_rejected([miss], [dict(hit, schema="molcat-funnel-trace/1")])
    _assert_rejected([miss], [dict(hit, sources=["lab", "library"])])
    _assert_rejected([miss], [dict(hit, correct=False)])
    _assert_rejected([miss], [dict(hit, decision="unknown")])
    _assert_rejected([miss], [dict(hit, top_percent=10)])
    _assert_rejected([miss], [dict(hit, min_lab_recall_percent=80)])
    _assert_rejected([miss, competitor], [hit, dict(competitor, top_percent=10)])
    _assert_rejected([miss, competitor], [hit, dict(competitor, sources=["prism:other"])])
    mixed = _row("b", "selected")
    _assert_rejected([miss, mixed], [hit, mixed])


@pytest.mark.parametrize(
    "annotations",
    [
        {"correct": False},
        {"sources": ["lab"]},
        {"sources": ["lab"], "correct": 0},
        {"sources": ["lab"], "correct": "false"},
        {"sources": ["prism:model"], "correct": False},
        {"sources": ["library"], "correct": True},
        {"sources": "lab", "correct": False},
        {"sources": ["lab", None], "correct": False},
        {"sources": ["lab", "lab"], "correct": False},
        {"sources": ["lab", "prism:"], "correct": False},
    ],
)
def test_invalid_labels_or_sources_cannot_support_a_gain(annotations):
    before = _row("a", "rejected", **annotations)
    after = dict(before, decision="selected", correct=True)
    _assert_rejected([before], [after])


@pytest.mark.parametrize("graded", [False, True])
def test_screen_requires_one_to_one_coverage(graded):
    before = _row("a", "failed")
    after = _row("a", "selected")
    if graded:
        before.update(sources=["lab"], correct=False, min_lab_recall_percent=50)
        after.update(sources=["lab"], correct=True, min_lab_recall_percent=50)
    _assert_rejected([before], [after, after])
    _assert_rejected([before, before], [after, after])
    _assert_rejected([before], [after, dict(after, entity_id="b")])
    _assert_rejected([before, dict(before, entity_id="b")], [after, dict(after, entity_id="c")])
    _assert_rejected([dict(before, entity_id=" ")], [dict(after, entity_id=" ")])
    _assert_rejected([dict(before, entity_id=1)], [dict(after, entity_id="1")])
    _assert_rejected([before], [])


def test_legacy_trace_retains_intersection_and_missing_label_behavior():
    baseline = [{"entity_id": "a", "zone": "reject"}, {"entity_id": "b"}]
    evolved = [{"entity_id": "a", "zone": "accept", "correct": True}]
    result = compute_path_diff(baseline, evolved)
    assert result["n_paired"] == result["discordant_help"] == 1
    assert result["causal_verified"]

    baseline[0]["gpu_hours"] = 1
    del evolved[0]["correct"]
    assert compute_path_diff(baseline, evolved)["causal_verified"]
