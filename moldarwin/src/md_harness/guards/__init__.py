"""Transparent guards: generic Unix RPC dedup proxy, PreToolUse preflight, and Stop Gate."""

from __future__ import annotations

from md_harness.guards.delivery_audit import (
    DEFAULT_MAX_STOP_BLOCKS,
    evaluate_stop,
    resolve_state_dir,
)
from md_harness.guards.oracle_proxy import (
    RequestDedupProxy,
    forward_unix_rpc,
    serve_unix_proxy,
)
from md_harness.guards.preflight import (
    FLAT_Z_TOLERANCE,
    GuardDecision,
    GuardDefect,
    SdfInspection,
    SdfRecordStats,
    evaluate_pre_tool,
    inspect_sdf_file,
    inspect_sdf_text,
    inspect_smiles,
    is_md_or_fep_command,
)

__all__ = [
    "DEFAULT_MAX_STOP_BLOCKS",
    "FLAT_Z_TOLERANCE",
    "GuardDecision",
    "GuardDefect",
    "RequestDedupProxy",
    "SdfInspection",
    "SdfRecordStats",
    "evaluate_pre_tool",
    "evaluate_stop",
    "forward_unix_rpc",
    "inspect_sdf_file",
    "inspect_sdf_text",
    "inspect_smiles",
    "is_md_or_fep_command",
    "resolve_state_dir",
    "serve_unix_proxy",
]
