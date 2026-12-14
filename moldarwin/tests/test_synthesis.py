"""Synthetic JSON fixtures for the deterministic table interpreter."""

from __future__ import annotations

import json

import pytest

from md_harness.dispatch.synthesis import apply_tool, check_tool, synthesize


def example(label, count, city):
    return {
        "input": [{"label": label, "qty": count, "city": city, "drop": "private-value"}],
        "output": [{"name": label.strip().lower(), "amount": int(count), "city": city}],
    }


def test_minimal_program_round_trips_without_demonstration_data():
    pairs = [example(" AMBER ", " 24", "North"), example("BlUE ", "-6 ", "South")]
    program = synthesize(pairs)
    assert program == synthesize(pairs[::-1])
    assert program["input_fields"] == ["city", "drop", "label", "qty"]
    assert program["columns"] == {
        "amount": {"source": "qty", "ops": ["strip", "integer"]},
        "city": {"source": "city", "ops": []},
        "name": {"source": "label", "ops": ["strip", "lower"]},
    }
    assert check_tool(program) is None
    encoded = json.dumps(program)
    for row in pairs:
        assert all(value not in encoded for value in row["input"][0].values())
    fresh = example(" GREEN ", " +001 ", "East")
    original = json.dumps(fresh)
    assert apply_tool(json.loads(encoded), fresh["input"]) == fresh["output"]
    assert json.dumps(fresh) == original
    assert apply_tool(program, [p["input"][0] for p in pairs]) == [p["output"][0] for p in pairs]


def test_ambiguous_prefix_resolved_by_a_distinguishing_row():
    pair = {
        "input": [{"a": "red", "b": "red"}, {"a": "blue", "b": "blue"}],
        "output": [{"color": "RED"}, {"color": "BLUE"}],
    }
    with pytest.raises(ValueError, match="Ambiguous"):
        synthesize([pair])
    other = {"input": [{"a": "blue", "b": "gold"}], "output": [{"color": "GOLD"}]}
    program = synthesize([pair, other])
    assert program["columns"] == {"color": {"source": "b", "ops": ["upper"]}}


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        [example("A", "2", "N")],
        [{"input": [], "output": []}],
        [{"input": [{"a": 1}], "output": []}],
        [{"input": [{"a": 1}, {"a": 2}], "output": [{"b": 1}, {"b": 1}]}],
        [{"input": [{"a": 1}, {"a": 2}], "output": [{"b": "1"}, {"b": "2"}]}],
        [{"input": [{"a": 1}, {"a": 0}], "output": [{"b": True}, {"b": False}]}],
        [{"input": [{"a": 1}, {"a": 2}], "output": [{"b": 1}, {"c": 2}]}],
        [{"input": [{"a": 1}, {"a": True}], "output": [{"b": 1}, {"b": 2}]}],
        [{"input": [{"a": 1}, {"b": 2}], "output": [{"b": 1}, {"b": 2}]}],
        [{"input": [{"a": 1}, {"a": 2}], "output": [{"b": {}}, {"b": []}]}],
    ],
)
def test_invalid_or_unsupported_demonstrations(invalid):
    with pytest.raises(ValueError):
        synthesize(invalid)


@pytest.mark.parametrize(
    "bad_spec",
    [
        {"source": "qty", "ops": ["run"]},
        {"source": "qty", "ops": ["lower", "upper"]},
        {"source": "qty", "ops": "lower"},
        {"source": "qty", "ops": [], "value": 5},
        {"source": "absent", "ops": []},
        {"source": [], "ops": []},
    ],
)
def test_revalidate_untrusted_programs_before_interpreting(bad_spec):
    fixture = example(" amber ", "2", "East")
    program = synthesize([fixture, example(" Blue", "3", "West")])
    program["columns"]["name"] = bad_spec
    for validate in (check_tool, lambda p: apply_tool(p, fixture["input"])):
        with pytest.raises(ValueError):
            validate(program)


def test_reject_schema_drift_nonfinite_values_and_lossy_decimals():
    pair = example("Blue", "2", "East")
    program = synthesize([pair, example("Gold", "3", "West")])
    row = pair["input"][0]
    for change in (
        {"drop": float("nan")},
        {"drop": float("inf")},
        {"qty": "1.2"},
        {"qty": True},
        {"qty": "1_000"},
        {"unexpected": 1},
        {"drop": []},
    ):
        with pytest.raises(ValueError):
            apply_tool(program, [row | change])
    for corrupt in (
        {"schema": "other"},
        {"extra": "data"},
        {"input_fields": ["a", "a"]},
        {"input_fields": ["a/b"]},
        {"input_fields": ["a"] * 65},
        {"columns": {}},
    ):
        with pytest.raises(ValueError):
            check_tool(program | corrupt)
