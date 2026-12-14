"""Name-based reuse of already validated JSON projections."""

from copy import deepcopy

import pytest

from md_harness.dispatch.adaptation import adapt_tool
from md_harness.dispatch.synthesis import SCHEMA, apply_tool


def tool(label="raw_label", count="qty", case="lower"):
    return {
        "schema": SCHEMA,
        "input_fields": sorted([label, count]),
        "columns": {
            "name": {"source": label, "ops": ["strip", case]},
            "amount": {"source": count, "ops": ["integer"]},
        },
    }


FIELDS = ["name", "amount"]


def test_exact_schema_takes_priority_and_returns_an_independent_program():
    programs = {"other": tool("label", "qty", "upper"), "original": tool()}
    rows = [{"qty": "12", "raw_label": " Apple "}]
    result = adapt_tool(programs, rows, FIELDS)
    assert result == ("original", tool())
    result[1]["columns"]["name"]["ops"].clear()
    assert programs["original"] == tool()


def test_mix_learned_names_without_weakening_strict_application():
    programs = {"z": tool(), "a": tool("label", "count")}
    rows = [{"label": "  RED", "qty": "03", "unrelated": True}]
    original = deepcopy((rows, programs))
    name, derived = adapt_tool(programs, rows, FIELDS)
    assert name == "a"
    assert (name, derived) == adapt_tool(dict(reversed(programs.items())), rows, FIELDS)
    assert apply_tool(derived, rows) == [{"name": "red", "amount": 3}]
    assert (rows, programs) == original
    for program in programs.values():
        with pytest.raises(ValueError, match="schema"):
            apply_tool(program, rows)


def test_projection_normalization_and_explicit_aliases():
    programs = {"base": tool()}
    rows = [{"RAW-LABEL": "  Blue ", "item-total": "-4"}]
    _, subset = adapt_tool(programs, rows, ["Name"])
    assert apply_tool(subset, rows) == [{"Name": "blue"}]
    assert adapt_tool(programs, rows, FIELDS) is None
    aliases = {"amount": ["item_total", "unused"]}
    _, derived = adapt_tool(programs, rows, FIELDS[::-1], aliases)
    assert list(derived["columns"]) == FIELDS[::-1]
    assert apply_tool(derived, rows) == [{"amount": -4, "name": "blue"}]


def test_no_selection_by_cell_values_or_unseen_operation_combinations():
    rows = [{"raw_label": "0", "label": "0", "qty": "1"}]
    assert adapt_tool({"a": tool(), "b": tool("label")}, rows, FIELDS) is None
    assert adapt_tool({"a": tool(), "b": tool(case="upper")}, rows, FIELDS) is None
    variant = tool("label", "count", "upper")
    variant["columns"]["amount"]["ops"] = []
    mixed = [{"raw_label": "Blue", "count": "1"}]
    assert adapt_tool({"a": tool(), "b": variant}, mixed, FIELDS) is None


def test_normalized_alternative_cannot_be_hidden_by_an_exact_column_name():
    rows = [{"raw_label": "Test", "qty": "2", "TOTAL": "3"}]
    assert adapt_tool({"a": tool(), "b": tool(count="total")}, rows, FIELDS) is None
    assert adapt_tool({"a": tool()}, rows, FIELDS, {"amount": ["total"]}) is None


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"rawlabel": "Test", "qty": "1"}],
        [{"raw_label": "Test", "RAW-LABEL": "Test", "qty": "1"}],
        [{"raw_label": "Test", "qty": "1"}, {"raw_label": "A", "qty": "1.5"}],
        [{"raw_label": "Test", "qty": "1"}, {"raw_label": "A", "qty": 2}],
        [{"raw_label": "Test", "qty": "1"}, {"qty": "2"}],
        [{"raw_label": "Test", "qty": "1", "extra": float("inf")}],
        [{"raw_label": "Test", "qty": "1", "extra": []}],
    ],
)
def test_all_rows_and_names_must_be_supported(rows):
    assert adapt_tool({"a": tool()}, rows, FIELDS) is None


@pytest.mark.parametrize(
    "aliases",
    [
        {"amount": ["total", "count"]},
        {"amount": ["raw_label"]},
        {"amount": ["total", "TOTAL"]},
        {"amount": ["../count"]},
        {"amount": "total"},
        {"amount": ["total"], "unknown": ["total"]},
        [],
    ],
)
def test_ambiguous_or_invalid_aliases(aliases):
    rows = [{"raw_label": "1", "total": "8", "count": "unknown"}]
    assert adapt_tool({"a": tool()}, rows, FIELDS, aliases) is None


def test_invalid_program_or_output_interface_falls_back():
    rows = [{"raw_label": "Test", "qty": "1"}]
    for fields in ([], ["unknown"], ["name", "name"], ["name", "Name"], "name"):
        assert adapt_tool({"a": tool()}, rows, fields) is None
    for programs in ({}, [], {"": tool()}, {"a": tool(case="execute")}):
        assert adapt_tool(programs, rows, FIELDS) is None
