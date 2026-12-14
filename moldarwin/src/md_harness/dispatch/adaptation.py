"""Rebind previously admitted operations without changing the strict interpreter."""

from __future__ import annotations

import json
from pathlib import Path

from md_harness.bridges.review import digest, installed_snapshot

from .synthesis import SCHEMA, _fields, _schema, apply_tool, check_tool
from .table_tools import check_source, read_bound_table, read_table, tool_id


def _key(name: str) -> str:
    return name.lower().replace("-", "_")


def _index(names: list[str]) -> dict[str, str]:
    index = {_key(name): name for name in names}
    if len(index) != len(names):
        raise ValueError("Ambiguous table identifiers")
    return index


def adapt_tool(
    programs: dict[str, dict],
    rows: list[dict],
    fields: list[str],
    aliases: dict[str, list[str]] | None = None,
) -> tuple[str, dict] | None:
    """Bind admitted columns by name without inferring semantics from cell values.

    The anchor must demonstrate the entire requested operation sequence. Peers
    covering the same outputs may contribute alternate names, never new operations.
    """
    try:
        inputs = _schema(rows)
        live = _index(inputs)
        requested = _index(_fields(fields))
        aliases = {} if aliases is None else aliases
        if not isinstance(aliases, dict) or not aliases.keys() <= set(fields):
            return None
        declared = {
            field: _index(_fields(names)) for field, names in aliases.items() if names != []
        }
        if not isinstance(programs, dict):
            return None
        peers, exact = {}, {}
        for name, program in programs.items():
            if not isinstance(name, str) or not name.strip():
                return None
            check_tool(program)
            columns = program["columns"]
            outputs = _index(list(columns))
            if not requested.keys() <= outputs.keys():
                continue
            _index(program["input_fields"])
            peers[name] = {field: columns[outputs[key]] for key, field in requested.items()}
            if inputs == program["input_fields"] and set(fields) == columns.keys():
                exact[name] = peers[name]
        peers = exact or peers
        if not peers:
            return None

        bound = {}
        for field in fields:
            specs = [columns[field] for columns in peers.values()]
            known = {(spec["source"], tuple(spec["ops"])) for spec in specs}
            matches = {(live[_key(src)], ops) for src, ops in known if _key(src) in live}
            if not exact:
                matches |= {
                    (live[key], ops)
                    for key in declared.get(field, {})
                    if key in live
                    for _, ops in known
                }
            if len(matches) != 1:
                return None
            source, ops = matches.pop()
            bound[field] = {"source": source, "ops": list(ops)}

        # Do not collapse distinct source columns or splice unseen operation profiles.
        anchors = []
        for name, columns in peers.items():
            if any(columns[f]["ops"] != bound[f]["ops"] for f in fields):
                continue
            sources = {bound[f]["source"]: columns[f]["source"] for f in fields}
            if any(sources[bound[f]["source"]] != columns[f]["source"] for f in fields):
                continue
            anchors.append((sum(columns[f] != bound[f] for f in fields), name))
        if not anchors:
            return None
        derived = {"schema": SCHEMA, "input_fields": inputs, "columns": bound}
        apply_tool(derived, rows)
        return min(anchors)[1], derived
    except ValueError:
        return None


def check_binding(binding: dict) -> None:
    if (
        not isinstance(binding, dict)
        or not {"input", "fields"} <= binding.keys()
        or binding.keys() - {"input", "fields", "aliases", "tools"}
    ):
        raise ValueError("Expected an input and a target table interface")
    check_source(binding["input"])
    _index(_fields(binding["fields"]))
    aliases = binding.get("aliases", {})
    if not isinstance(aliases, dict) or not aliases.keys() <= set(binding["fields"]):
        raise ValueError("Unknown table alias target")
    for names in aliases.values():
        _index(_fields(names))
    allowed = binding.get("tools", [])
    if not isinstance(allowed, list) or not all(isinstance(t, str) for t in allowed):
        raise ValueError("Expected an allowlist of table tools")


def prepare_table(
    owner: str,
    binding: dict,
    workspace: Path,
    folder: Path,
    previous: tuple[str, ...] = (),
    *,
    replay: bool = False,
) -> dict:
    """Save a private input for replay. Only the caller's final command can deliver."""
    check_binding(binding)
    installed = installed_snapshot(owner, workspace).get("tools", {}).get(owner, {})
    programs = {k: v for k, v in installed.items() if k in binding.get("tools", installed)}
    if any(k != tool_id(v) for k, v in programs.items()):
        raise ValueError("Invalid installed table identity")
    source, dest = folder / "input.json", folder / "prepared.json"
    if replay:
        if any(p.is_symlink() for p in (folder, source, dest)):
            raise ValueError("Redirected table evidence")
        rows = read_table(source)
    else:
        rows = read_bound_table(binding["input"], workspace, previous)
        folder.mkdir(mode=0o700)
        source.write_text(
            json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        )
    match = adapt_tool(programs, rows, binding["fields"], binding.get("aliases"))
    receipt = {"input": digest(rows), "scope": digest([owner, binding, programs])}
    if match is None:
        if dest.exists():
            raise ValueError("Unexpected prepared table")
        return dict(receipt, mode="fallback")
    anchor, program = match
    output = apply_tool(program, rows)
    if replay:
        if digest(read_table(dest)) != digest(output):
            raise ValueError("Changed prepared table")
    else:
        dest.write_text(
            json.dumps(output, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        )
    return dict(
        receipt,
        mode="exact" if program == programs[anchor] else "adapted",
        tool=anchor,
        program=digest(program),
        output=digest(output),
    )
