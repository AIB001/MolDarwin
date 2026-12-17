"""Transparent guards: generic Unix RPC dedup proxy, PreToolUse preflight, and Stop Gate."""

from __future__ import annotations

from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_MAX_STOP_BLOCKS": ("md_harness.guards.delivery_audit", "DEFAULT_MAX_STOP_BLOCKS"),
    "evaluate_stop": ("md_harness.guards.delivery_audit", "evaluate_stop"),
    "resolve_state_dir": ("md_harness.guards.delivery_audit", "resolve_state_dir"),
    "RequestDedupProxy": ("md_harness.guards.oracle_proxy", "RequestDedupProxy"),
    "forward_unix_rpc": ("md_harness.guards.oracle_proxy", "forward_unix_rpc"),
    "serve_unix_proxy": ("md_harness.guards.oracle_proxy", "serve_unix_proxy"),
    "FLAT_Z_TOLERANCE": ("md_harness.guards.preflight", "FLAT_Z_TOLERANCE"),
    "GuardDecision": ("md_harness.guards.preflight", "GuardDecision"),
    "GuardDefect": ("md_harness.guards.preflight", "GuardDefect"),
    "SdfInspection": ("md_harness.guards.preflight", "SdfInspection"),
    "SdfRecordStats": ("md_harness.guards.preflight", "SdfRecordStats"),
    "evaluate_pre_tool": ("md_harness.guards.preflight", "evaluate_pre_tool"),
    "inspect_sdf_file": ("md_harness.guards.preflight", "inspect_sdf_file"),
    "inspect_sdf_text": ("md_harness.guards.preflight", "inspect_sdf_text"),
    "inspect_smiles": ("md_harness.guards.preflight", "inspect_smiles"),
    "is_md_or_fep_command": ("md_harness.guards.preflight", "is_md_or_fep_command"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    mod = importlib.import_module(target[0])
    val = getattr(mod, target[1])
    globals()[name] = val
    return val


__all__ = sorted(_LAZY_EXPORTS)
