"""Run a content-addressed table program inside a task without loading code from memory."""

from __future__ import annotations

import json
from pathlib import Path

from md_harness.bridges.review import digest, installed_snapshot
from md_harness.dispatch import synthesis


def tool_id(program: dict) -> str:
    """A changed interpreter or projection has a different callable name."""
    synthesis.check_tool(program)
    return "table-" + digest([Path(synthesis.__file__).read_text(encoding="utf-8"), program])[:16]


def installed_tool(owner: str, name: str, workspace: Path) -> dict:
    table = installed_snapshot(owner, workspace).get("tools", {}).get(owner, {})
    if name not in table or tool_id(table[name]) != name:
        raise ValueError("No matching installed table tool for this owner and interpreter")
    return table[name]


def check_source(src: object) -> None:
    if type(src) is int:
        if src < 0:
            raise ValueError("Invalid upstream artifact index")
    elif not isinstance(src, str) or not src or Path(src).is_absolute() or ".." in Path(src).parts:
        raise ValueError("Expected a workspace-relative input or an upstream artifact index")


def resolve_tool(owner: str, name: str, binding: dict, workspace: Path) -> dict:
    if not isinstance(binding, dict) or set(binding) != {"input", "output"}:
        raise ValueError("A learned tool requires input and output bindings")
    check_source(binding["input"])
    dst = binding["output"]
    if (
        not isinstance(dst, str)
        or not dst.endswith(".json")
        or dst.startswith(".")
        or Path(dst).name != dst
    ):
        raise ValueError("Expected a new JSON filename in the isolated workspace")
    return installed_tool(owner, name, workspace)


def read_table(path: Path) -> list:
    if not path.is_file() or path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("Expected a local JSON table up to 4 MiB")
    return json.loads(path.read_text(encoding="utf-8"))


def read_bound_table(src: int | str, workspace: Path, previous: tuple[str, ...]) -> list:
    check_source(src)
    if type(src) is int:
        if src >= len(previous):
            raise ValueError("Upstream artifact not available")
        return read_table(Path(previous[src]))
    source = (workspace / src).resolve()
    if not source.is_relative_to(workspace.resolve()):
        raise ValueError("Table source escapes its workspace")
    return read_table(source)


def transform(owner: str, name: str, program: dict, rows: list) -> tuple[list, dict]:
    if tool_id(program) != name:
        raise ValueError("Tool identity mismatch")
    output = synthesis.apply_tool(program, rows)
    return output, {
        "owner": owner,
        "tool": name,
        "input": digest(rows),
        "output": digest(output),
        "rows": len(output),
    }


def run_tool(
    owner: str, name: str, binding: dict, workspace: Path, dest: Path, previous: tuple[str, ...]
) -> dict:
    """Read one explicit source, write exclusively to the isolated task directory."""
    program = resolve_tool(owner, name, binding, workspace)
    rows = read_bound_table(binding["input"], workspace, previous)
    result, receipt = transform(owner, name, program, rows)
    with (dest / binding["output"]).open("x", encoding="utf-8") as handle:
        json.dump(result, handle, allow_nan=False, sort_keys=True)
    return receipt
