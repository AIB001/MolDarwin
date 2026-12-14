"""Group-balanced decision estimates on held-out, normalized observations."""

import json
import random

import pytest

from md_harness.bridges.review import digest
from md_harness.rsi.advantage import check_model, estimate, fit


def cases(level, effects, action="inspect"):
    return [
        {
            "state": {"spread": level, "coverage": 0.8},
            "action": action,
            "group": digest([level, i]),
            "delta": effect,
        }
        for i, effect in enumerate(effects)
    ]


def score(model, level, action="inspect"):
    return estimate(model, {"coverage": 0.8, "spread": level}, action)


def test_learn_conditional_gains_and_preserve_counterexamples():
    rows = cases(0.1, [1, 1, -0.1]) + cases(0.9, [-1, -1, 0.1])
    rows.extend(cases(0.9, [0.6] * 6, action="recheck"))
    model = fit(rows)
    assert 0 < score(model, 0.13)["gain"] < (2 - 0.1) / 3
    assert score(model, 0.93)["gain"] < 0
    assert 0 < score(model, 0.93, "recheck")["gain"] < 0.6
    assert score(model, 0.13, "recheck") is None
    assert score(model, 0.93, "unknown") is None
    assert score(model, 0.5) is None
    assert estimate(model, {"spread": 0.1}, "inspect") is None
    assert estimate(model, {"coverage": 0.2, "spread": 0.1}, "inspect") is None


def test_duplicated_source_supplies_one_vote_and_no_ids_ship():
    rows = cases(0.1, [1, -0.75, -0.75])
    repeated = rows[:1] * 80 + rows[1:]
    assert fit(repeated) == fit(rows)
    serialized = json.dumps(fit(repeated))
    assert all(row["group"] not in serialized for row in rows)
    assert "delta" not in serialized
    result = score(json.loads(serialized), 0.09)
    assert result["groups"] == 3 and result["gain"] < 0
    assert score(fit([]), 0.1) is None
    assert not fit(repeated[:-1])["actions"]


def test_disjoint_sparse_and_ambiguous_neighborhoods_abstain():
    rows = cases(0.2, [1] * 5) + cases(0.4, [-1] * 5) + cases(1.0, [1])
    model = fit(rows)
    assert score(model, 0.3) is None
    assert score(model, 1) is None
    assert estimate(model, {}, "inspect") is None
    model["actions"]["inspect"].append(model["actions"]["inspect"][0])
    with pytest.raises(ValueError, match="Overlapping"):
        check_model(model)


def test_order_invariance_and_cumulative_evidence():
    early = cases(0.25, [0.5] * 3)
    late = cases(0.25, [0.5] * 10)
    assert score(fit(early), 0.25)["gain"] < score(fit(late), 0.25)["gain"] < 0.5
    rows = late + cases(0.78, [-0.2] * 5) + cases(0.08, [0.3] * 3)
    model = fit(rows)
    random.Random(42).shuffle(rows)
    assert fit(rows) == model
    assert score(model, 0.7)["gain"] < 0
    contested = fit(late + cases(0.78, [-0.1, 0.1, 0]))
    assert score(contested, 0.8)["gain"] == 0


@pytest.mark.parametrize("bad", [True, None, "0.2", float("nan"), float("inf"), 2])
def test_reject_invalid_inputs_and_model_fields(bad):
    rows = cases(0.25, [0.5] * 3)
    model = fit(rows)
    with pytest.raises(ValueError):
        score(model, bad)
    with pytest.raises(ValueError):
        fit([rows[0] | {"state": {"spread": bad}}])
    with pytest.raises(ValueError):
        fit(cases(0.25, [bad]))
    model["actions"]["inspect"][0]["gain"] = bad
    with pytest.raises(ValueError):
        check_model(model)


def test_irrelevant_dimensions_do_not_fragment_support():
    rows = cases(0.1, [1] * 18) + cases(0.9, [-1] * 18)
    randomizer = random.Random(1)
    query = {"coverage": 0.8, "spread": 0.15}
    for i in range(12):
        name = f"s{i}"
        query[name] = 0.5
        for row in rows:
            row["state"][name] = randomizer.random()
    model = fit(rows)
    assert estimate(model, query, "inspect")["gain"] > 0
    query["spread"] = 0.95
    assert estimate(model, query, "inspect")["gain"] < 0


def test_reject_malformed_rows_and_untrusted_snapshots():
    rows = cases(0.25, [0.5] * 3)
    for updates in ({"group": "not-hashed"}, {"state": {"other": 0.5}}, {"owner": "x"}):
        with pytest.raises(ValueError):
            fit([*rows, rows[0] | updates])
    for updates in (
        {"groups": 2},
        {"group": "raw"},
        {"bounds": [[0.1, 1.8], [0.1, 0.2]]},
        {"bounds": [[0.2, 0.1], [0.1, 0.2]]},
    ):
        model = fit(rows)
        model["actions"]["inspect"][0].update(updates)
        with pytest.raises(ValueError):
            score(model, 0.25)
