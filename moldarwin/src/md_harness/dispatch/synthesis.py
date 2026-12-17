"""Infer row-preserving JSON projections using a closed set of scalar operations."""

from __future__ import annotations

import math
import re

SCHEMA = "md-table-tool/1"
_FIELD = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")
_OPS = (
    (),
    ("strip",),
    ("lower",),
    ("upper",),
    ("integer",),
    ("strip", "lower"),
    ("strip", "upper"),
    ("strip", "integer"),
)


def _fields(names: list) -> list[str]:
    if not isinstance(names, list) or not 1 <= len(names) <= 64:
        raise ValueError("Expected 1 to 64 table fields")
    if not all(isinstance(name, str) and _FIELD.fullmatch(name) for name in names):
        raise ValueError("Invalid field identifier")
    return sorted(names)


def _schema(rows: list[dict]) -> list[str]:
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        raise ValueError("Expected a nonempty JSON table")
    fields = _fields(list(rows[0]))
    for row in rows:
        if not isinstance(row, dict) or row.keys() != rows[0].keys():
            raise ValueError("Mixed table schema")
        for key, value in row.items():
            if type(value) is not type(rows[0][key]):
                raise ValueError("Mixed column types")
            if type(value) not in (str, int, float, bool, type(None)) or (
                type(value) is float and not math.isfinite(value)
            ):
                raise ValueError("Expected finite JSON scalars")
    return fields


def _transform(value, ops):
    for op in ops:
        if type(value) is not str:
            raise ValueError("Expected text input for conversion")
        if op == "strip":
            value = value.strip()
        elif op == "lower":
            value = value.lower()
        elif op == "upper":
            value = value.upper()
        elif op == "integer" and re.fullmatch(r"[+-]?[0-9]{1,128}", value):
            value = int(value)
        else:
            raise ValueError("Unsupported transformation or invalid decimal integer")
    return value


def check_tool(program: dict) -> None:
    """Validate a stored program before interpreting any input."""
    if (
        not isinstance(program, dict)
        or set(program) != {"schema", "input_fields", "columns"}
        or program["schema"] != SCHEMA
        or not isinstance(program["columns"], dict)
    ):
        raise ValueError("Invalid table tool")
    names = _fields(program["input_fields"])
    if sorted(set(names)) != program["input_fields"]:
        raise ValueError("Input fields must be unique and sorted")
    _fields(list(program["columns"]))
    for spec in program["columns"].values():
        if (
            not isinstance(spec, dict)
            or set(spec) != {"source", "ops"}
            or spec["source"] not in names
            or not isinstance(spec["ops"], list)
            or tuple(spec["ops"]) not in _OPS
        ):
            raise ValueError("Invalid column projection")


def apply_tool(program: dict, rows: list[dict]) -> list[dict]:
    """Return fresh rows in input order. Never coerce missing or extra fields."""
    check_tool(program)
    if _schema(rows) != program["input_fields"]:
        raise ValueError("Input fields differ from the learned schema")
    return [
        {
            key: _transform(row[spec["source"]], spec["ops"])
            for key, spec in program["columns"].items()
        }
        for row in rows
    ]


def synthesize(examples: list[dict]) -> dict:
    """Find each output's unique shortest derivation across all demonstrated rows."""
    if not isinstance(examples, list) or not examples:
        raise ValueError("Expected paired table examples")
    inputs, outputs = [], []
    for example in examples:
        if not isinstance(example, dict) or set(example) != {"input", "output"}:
            raise ValueError("Expected input and output tables")
        before, after = example["input"], example["output"]
        if (
            not isinstance(before, list)
            or not isinstance(after, list)
            or not before
            or len(before) != len(after)
        ):
            raise ValueError("Expected one output per input row")
        inputs.extend(before)
        outputs.extend(after)
    names = _schema(inputs)
    columns = {}
    for field in _schema(outputs):
        target = [row[field] for row in outputs]
        if len(set(target)) < 2:
            raise ValueError("Output columns must vary across demonstrations")
        matches = []
        for ops in _OPS:
            if matches and len(ops) > len(matches[0]["ops"]):
                break
            for source in names:
                try:
                    values = [_transform(row[source], ops) for row in inputs]
                except ValueError:
                    continue
                if type(values[0]) is type(target[0]) and values == target:
                    matches.append({"source": source, "ops": list(ops)})
        if len(matches) != 1:
            raise ValueError("Ambiguous or unsupported output derivation")
        columns[field] = matches[0]
    return {"schema": SCHEMA, "input_fields": names, "columns": columns}
