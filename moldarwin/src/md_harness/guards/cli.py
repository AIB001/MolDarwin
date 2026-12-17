"""Unified CLI for MolDarwin transparent guards (`md-guard`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from md_harness.guards.preflight import evaluate_pre_tool, inspect_sdf_file


def _read_json_input(input_path: str | None) -> dict[str, Any]:
    if input_path is not None:
        raw = Path(input_path).read_text(encoding="utf-8")
    elif not sys.stdin.isatty():
        raw = sys.stdin.read()
    else:
        raw = ""
    if not raw.strip():
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Hook input payload must be a JSON object")
    return parsed


def _load_optional_json_file(path: str | None, flag_name: str) -> dict[str, Any] | None:
    if path is None:
        return None
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"{flag_name} must contain a JSON object")
    return obj


def _wire_format(explicit: str | None, payload: dict[str, Any]) -> str:
    """Use the shared native hook protocol and preserve the full CLI diagnostic format."""
    requested = explicit or os.environ.get("MD_GUARD_WIRE_FORMAT")
    if requested:
        return "codex" if requested == "claude" else requested
    return "codex" if payload.get("hook_event_name") in ("PreToolUse", "Stop") else "full"


def build_hooks_manifest(
    guard_cmd: str = "md-guard",
    wire_format: str = "codex",
    evidence_first: bool = True,
) -> dict[str, Any]:
    """Build a minimal PreToolUse + Stop hook configuration (zero nagging PostToolUse)."""
    wf = f" --wire-format {wire_format}" if wire_format else ""
    ef = " --evidence-first" if evidence_first else ""
    if wire_format == "antigravity":
        return {
            "moldarwin-guard": {
                "enabled": True,
                "PreToolUse": [
                    {
                        "matcher": "run_command|read_file|view_file",
                        "hooks": [
                            {
                                "type": "command",
                                "command": f"{guard_cmd} pre-tool{wf}",
                            }
                        ],
                    }
                ],
                "Stop": [
                    {
                        "type": "command",
                        "command": f"{guard_cmd} stop{wf}{ef}",
                    }
                ],
            }
        }
    return {
        "hooks": {
            "PreToolUse": [
                {
                    "matcher": ".*",
                    "hooks": [{"type": "command", "command": f"{guard_cmd} pre-tool{wf}"}],
                }
            ],
            "Stop": [
                {
                    "hooks": [{"type": "command", "command": f"{guard_cmd} stop{wf}{ef}"}],
                }
            ],
        }
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-guard",
        description="MolDarwin transparent guards (PreToolUse preflight + bounded Stop Gate).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser(
        "pre-tool",
        help="Read PreToolUse JSON on stdin and emit allow/block JSON on stdout.",
    )
    p_pre.add_argument("--workspace", default=None, help="Workspace directory override.")
    p_pre.add_argument("--policy", default=None, help="Optional JSON policy/budget file.")
    p_pre.add_argument(
        "--confidential-mode",
        action="store_true",
        help="Block uploads of structures to external third-party servers.",
    )
    p_pre.add_argument(
        "--block-copyleft",
        action="store_true",
        help="Block copyleft/GPL backends unless an explicit authorization token is supplied.",
    )
    p_pre.add_argument(
        "--allow-harness-source-inspection",
        action="store_true",
        help="Allow reading /opt/md_harness framework source files (blocked by default).",
    )
    p_pre.add_argument("--input", default=None, help="Read JSON payload from file instead of stdin.")
    p_pre.add_argument(
        "--wire-format",
        choices=("full", "codex", "claude", "antigravity"),
        default=None,
        help="Output JSON wire format ('codex' for Codex/Claude, 'antigravity' for Antigravity hooks).",
    )
    p_pre.add_argument(
        "--exit-nonzero-on-block",
        action="store_true",
        help="Exit with code 2 when blocking (default exits 0 for Claude/Codex JSON hook parsing).",
    )

    p_stop = sub.add_parser(
        "stop",
        help="Read Stop hook JSON on stdin and emit bounded allow/block JSON on stdout.",
    )
    p_stop.add_argument("--workspace", default=None, help="Workspace directory override.")
    p_stop.add_argument("--spec", default=None, help="Optional JSON audit specification file.")
    p_stop.add_argument(
        "--deliverable",
        action="append",
        default=[],
        help="Declared deliverable path to verify (repeatable).",
    )
    p_stop.add_argument("--rules", default=None, help="Optional scorecard_rules.json override path.")
    p_stop.add_argument("--eval-graph", default=None, help="Optional GSR eval_graph.json override path.")
    p_stop.add_argument("--ledger-dir", default=None, help="Optional WorkspaceLedger directory override.")
    p_stop.add_argument(
        "--state-dir",
        default=None,
        help="Explicit directory for Stop Gate block-counter persistence.",
    )
    p_stop.add_argument(
        "--max-blocks",
        type=int,
        default=None,
        help="Maximum Stop Gate blocks per session (default 2).",
    )
    p_stop.add_argument("--session-id", default=None, help="Explicit session ID for block counter.")
    p_stop.add_argument(
        "--evidence-first",
        action="store_true",
        help="Ignore self-reported inline measurements and trust only ledger/verifier evidence.",
    )
    p_stop.add_argument(
        "--require-measured-here",
        action="store_true",
        help="Require measured_here evidence class for verified measurements.",
    )
    p_stop.add_argument("--input", default=None, help="Read JSON payload from file instead of stdin.")
    p_stop.add_argument(
        "--wire-format",
        choices=("full", "codex", "claude", "antigravity"),
        default=None,
        help="Output JSON wire format ('codex' for Codex/Claude, 'antigravity' for Antigravity hooks).",
    )
    p_stop.add_argument(
        "--exit-nonzero-on-block",
        action="store_true",
        help="Exit with code 2 when blocking (default exits 0 for Claude/Codex JSON hook parsing).",
    )

    p_sdf = sub.add_parser("check-sdf", help="Inspect an SDF/MOL file for validity, 3D coords, and explicit H.")
    p_sdf.add_argument("path", help="Path to SDF/MOL file.")
    p_sdf.add_argument("--require-3d", action="store_true", help="Fail if z_range < 1e-4 (flat 2D).")
    p_sdf.add_argument("--require-h", action="store_true", help="Fail if explicit_h_count == 0.")
    p_sdf.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_hooks = sub.add_parser("print-hooks", help="Print PreToolUse + Stop hook manifest JSON.")
    p_hooks.add_argument("--guard-cmd", default="md-guard", help="Command prefix for md-guard.")
    p_hooks.add_argument(
        "--wire-format",
        choices=("codex", "claude", "antigravity"),
        default="codex",
        help="Target host hook schema ('codex', 'claude' or 'antigravity').",
    )
    p_hooks.add_argument(
        "--no-evidence-first",
        action="store_true",
        help="Disable default --evidence-first flag on Stop hook command.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    payload: dict[str, Any] = {}

    try:
        if args.command == "print-hooks":
            print(
                json.dumps(
                    build_hooks_manifest(
                        guard_cmd=args.guard_cmd,
                        wire_format=args.wire_format,
                        evidence_first=not args.no_evidence_first,
                    ),
                    indent=2,
                )
            )
            return 0

        if args.command == "check-sdf":
            insp = inspect_sdf_file(args.path)
            failures: list[str] = list(insp.errors)
            if insp.ok and args.require_3d and insp.is_flat_2d:
                failures.append(f"flat 2D coordinates (z_range={insp.z_range:.6f})")
            if insp.ok and args.require_h and not insp.has_explicit_hydrogens:
                failures.append("missing explicit hydrogens (explicit_h_count=0)")
            passed = insp.ok and not failures
            payload = {**insp.to_dict(), "passed": passed, "failures": failures}
            if args.json:
                print(json.dumps(payload, indent=2, sort_keys=True))
            else:
                status = "PASS" if passed else "FAIL"
                print(
                    f"{status}: {args.path} (records={insp.record_count}, atoms={insp.atom_count}, "
                    f"H={insp.explicit_h_count}, z_range={insp.z_range:.4f})"
                )
                for err in failures:
                    print(f"  - {err}")
            return 0 if passed else 1

        if args.command == "pre-tool":
            payload = _read_json_input(args.input)
            policy = _load_optional_json_file(args.policy, "--policy") or {}
            if args.confidential_mode:
                policy["confidential_mode"] = True
            if args.block_copyleft:
                policy["block_copyleft"] = True
            if args.allow_harness_source_inspection:
                policy["block_harness_source_inspection"] = False
            wire_format = _wire_format(args.wire_format, payload)
            decision = evaluate_pre_tool(payload, workspace=args.workspace, policy=policy)
            print(
                json.dumps(
                    decision.to_hook_dict(hook_event="PreToolUse", wire_format=wire_format),
                    sort_keys=True,
                )
            )
            if not decision.allowed and args.exit_nonzero_on_block:
                return 2
            return 0

        if args.command == "stop":
            from md_harness.guards.delivery_audit import evaluate_stop

            payload = _read_json_input(args.input)
            spec = _load_optional_json_file(args.spec, "--spec") or {}
            if args.evidence_first:
                spec["evidence_first"] = True
            if args.require_measured_here:
                spec["require_measured_here"] = True
            if args.rules:
                spec["scorecard_rules_path"] = args.rules
            if args.eval_graph:
                spec["eval_graph_path"] = args.eval_graph
            if args.ledger_dir:
                spec["ledger_dir"] = args.ledger_dir
            wire_format = _wire_format(args.wire_format, payload)
            if args.deliverable:
                existing = list(spec.get("deliverables") or [])
                existing.extend(args.deliverable)
                spec["deliverables"] = existing
            decision = evaluate_stop(
                payload,
                workspace=args.workspace,
                spec=spec,
                state_dir=args.state_dir,
                max_blocks=args.max_blocks,
                session_id=args.session_id,
            )
            print(
                json.dumps(
                    decision.to_hook_dict(hook_event="Stop", wire_format=wire_format),
                    sort_keys=True,
                )
            )
            if not decision.allowed and args.exit_nonzero_on_block:
                return 2
            return 0

        parser.error(f"Unknown command: {args.command}")
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        wf = _wire_format(getattr(args, "wire_format", None), payload)
        if wf == "codex":
            print("{}", file=sys.stdout)
            return 0
        if wf == "antigravity":
            print(json.dumps({"decision": "allow"}), file=sys.stdout)
            return 0
        print(json.dumps({"decision": "allow", "allowed": True, "error": str(exc)}), file=sys.stdout)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
