"""Command-line interface for the MolDarwin Shared Scientific Object Ledger (`md-ledger`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from md_harness.ledger.models import ARTIFACT_KINDS, EVIDENCE_CLASSES
from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir


def _parse_bool(raw: str) -> bool:
    norm = raw.strip().lower()
    if norm in {"1", "true", "yes", "y", "on"}:
        return True
    if norm in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {raw!r} (expected true/false)")


def _parse_value(raw: str, *, force_string: bool = False) -> Any:
    if force_string:
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _parse_json_object(raw: str | None, field_name: str) -> dict[str, Any]:
    if raw is None:
        return {}
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON for {field_name}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{field_name} must be a JSON object")
    return obj


def _format_table_text(payload: dict[str, Any]) -> str:
    rows = payload["rows"]
    endpoints = payload["endpoints"]
    counts = payload["counts"]
    header_cols = ["parent_id", "smiles", *endpoints, "artifacts"]
    lines = [
        f"Ledger: {payload['ledger_dir']} (view={payload['view']}, "
        f"candidates={counts['candidates']}, measurements={counts['measurements']}, "
        f"artifacts={counts['artifacts']}, receipts={counts['receipts']})"
    ]
    if not rows:
        lines.append("(no candidates or measurements recorded)")
        return "\n".join(lines)

    table_rows: list[list[str]] = [header_cols]
    for row in rows:
        cells = [str(row["parent_id"]), str(row["smiles"] or "-")]
        meas = row["measurements"]
        for ep in endpoints:
            if ep not in meas:
                cells.append("-")
            elif payload["view"] in {"latest", "active"}:
                entry = meas[ep]
                suffix = f" ({entry['evidence_class']}"
                if entry["history_count"] > 1:
                    suffix += f", n={entry['history_count']}"
                suffix += ")"
                cells.append(f"{entry['value']}{suffix}")
            else:
                items = meas[ep]
                cells.append(
                    "; ".join(f"{it['value']}[{it['evidence_class']}]" for it in items)
                )
        cells.append(str(row["artifact_count"]))
        table_rows.append(cells)

    widths = [max(len(r[i]) for r in table_rows) for i in range(len(header_cols))]
    lines.append(" | ".join(col.ljust(widths[i]) for i, col in enumerate(table_rows[0])))
    lines.append("-+-".join("-" * w for w in widths))
    for r in table_rows[1:]:
        lines.append(" | ".join(val.ljust(widths[i]) for i, val in enumerate(r)))
    return "\n".join(lines)


def _add_shared_flags(parser: argparse.ArgumentParser, *, suppress_defaults: bool) -> None:
    default_ws = argparse.SUPPRESS if suppress_defaults else "."
    default_ld = argparse.SUPPRESS if suppress_defaults else None
    default_json = argparse.SUPPRESS if suppress_defaults else False
    parser.add_argument(
        "--workspace",
        default=default_ws,
        help="Workspace root directory (ledger stored at <workspace>/.md_harness/ledger).",
    )
    parser.add_argument(
        "--ledger-dir",
        default=default_ld,
        help="Explicit ledger directory containing JSONL files directly.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=default_json,
        help="Emit machine-readable JSON output.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-ledger",
        description="MolDarwin append-only content-addressed Shared Scientific Object Ledger.",
    )
    _add_shared_flags(parser, suppress_defaults=False)
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize workspace ledger files.")
    _add_shared_flags(p_init, suppress_defaults=True)

    p_cand = sub.add_parser("add-candidate", help="Append a candidate molecule.")
    _add_shared_flags(p_cand, suppress_defaults=True)
    p_cand.add_argument("--smiles", required=True, help="Candidate SMILES string.")
    p_cand.add_argument("--source", default="manual", help="Provenance source label.")
    p_cand.add_argument("--parent-id", default=None, help="Optional explicit parent_id.")

    p_meas = sub.add_parser(
        "record-measurement", help="Append a measurement record (never overwrites history)."
    )
    _add_shared_flags(p_meas, suppress_defaults=True)
    p_meas.add_argument("--parent-id", required=True, help="Candidate parent_id.")
    p_meas.add_argument("--endpoint", required=True, help="Endpoint / property name.")
    p_meas.add_argument(
        "--value", required=True, help="Measured value (parsed as JSON scalar/object if valid)."
    )
    p_meas.add_argument(
        "--as-string",
        action="store_true",
        help="Store --value verbatim as a string instead of JSON-parsing.",
    )
    p_meas.add_argument(
        "--evidence-class",
        required=True,
        choices=sorted(EVIDENCE_CLASSES),
        help="Epistemic evidence class.",
    )
    p_meas.add_argument("--source", default="manual", help="Provenance source label.")
    p_meas.add_argument(
        "--metadata", default=None, help="Optional JSON object with measurement metadata."
    )

    p_art = sub.add_parser(
        "attach-artifact", help="Hash a file with SHA-256 and append an artifact manifest record."
    )
    _add_shared_flags(p_art, suppress_defaults=True)
    p_art.add_argument("--path", required=True, action="append", help="Artifact file. Repeat for a batch.")
    p_art.add_argument(
        "--kind", required=True, choices=sorted(ARTIFACT_KINDS), help="Artifact kind."
    )
    p_art.add_argument("--producer", required=True, help="Producer tool/role name.")
    p_art.add_argument("--parent-id", default=None, help="Optional associated candidate parent_id.")
    p_art.add_argument("--artifact-id", default=None, help="Optional explicit artifact_id.")
    p_art.add_argument(
        "--copy", action="store_true", help="Copy file into content-addressed ledger blobs/."
    )

    p_rcpt = sub.add_parser(
        "record-receipt", help="Validate (<=3072 bytes UTF-8) and append a subagent receipt."
    )
    _add_shared_flags(p_rcpt, suppress_defaults=True)
    rcpt_src = p_rcpt.add_mutually_exclusive_group(required=True)
    rcpt_src.add_argument("--receipt-file", action="append", help="Receipt JSON file or stdin (-). Repeat for a batch.")
    rcpt_src.add_argument("--receipt-json", help="Inline receipt JSON string.")

    p_tbl = sub.add_parser("table", help="Display candidate/measurement summary table.")
    _add_shared_flags(p_tbl, suppress_defaults=True)
    p_tbl.add_argument(
        "--view", choices=["latest", "all"], default="latest", help="Latest or full history view."
    )
    p_tbl.add_argument("--parent-id", default=None, help="Filter to a single parent_id.")
    p_tbl.add_argument("--endpoint", default=None, help="Filter to a single endpoint.")
    p_tbl.add_argument(
        "--evidence-class",
        default=None,
        choices=sorted(EVIDENCE_CLASSES),
        help="Filter by evidence_class.",
    )

    p_ep = sub.add_parser("export-episode", help="Export frozen md-episode/1 JSON bundle.")
    _add_shared_flags(p_ep, suppress_defaults=True)
    p_ep.add_argument(
        "--out",
        "--output",
        dest="output",
        default=None,
        help="Destination path for episode.json (default: <ledger_dir>/episode.json).",
    )
    p_ep.add_argument("--episode-id", default=None, help="Optional explicit episode_id.")
    p_ep.add_argument("--profile", default="unknown", help="Harness profile name.")
    p_ep.add_argument("--task-id", default="default", help="Task identifier.")
    p_ep.add_argument("--status", default="completed", help="Final episode status string.")
    p_ep.add_argument(
        "--passed",
        nargs="?",
        const=True,
        default=None,
        type=_parse_bool,
        help="Whether the episode passed (true/false; bare --passed means true).",
    )
    p_ep.add_argument("--cost", default=None, help="Optional JSON object overriding/adding costs.")
    p_ep.add_argument(
        "--deliverable", default=None, help="Optional deliverable path to SHA-256 hash."
    )
    p_ep.add_argument(
        "--deliverable-sha256",
        default=None,
        help="Optional explicit 64-hex SHA-256 of deliverable.",
    )
    p_ep.add_argument(
        "--failure",
        action="append",
        default=[],
        help="Failure code/message (repeatable).",
    )
    p_ep.add_argument("--trace-path", default="", help="Optional path to full raw trace.")

    p_snap = sub.add_parser(
        "snapshot-top",
        help="Deterministically materialize a provenance-backed Top-K snapshot from verified ledger entries.",
    )
    _add_shared_flags(p_snap, suppress_defaults=True)
    p_snap.add_argument("--endpoint", required=True, help="Primary objective endpoint name (e.g. pchembl, ddg_kcal_mol).")
    p_snap.add_argument("--top-k", type=int, default=5, help="Number of top compliant candidates to emit (default 5).")
    p_snap.add_argument("--lower-is-better", action="store_true", help="Rank lower numeric values first (e.g. kcal/mol).")
    p_snap.add_argument("--hard-constraints-json", default=None, help="Optional JSON array of hard constraint rules.")
    p_snap.add_argument("--target-id", default=None, help="Optional target identifier tag.")
    p_snap.add_argument("--out", dest="output", default=None, help="Optional destination JSON file path.")

    return parser


def _emit(data: Any, *, as_json: bool, text: str) -> None:
    if as_json:
        print(json.dumps(data, indent=2, sort_keys=True))
    else:
        print(text)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(args.json)

    try:
        ledger_path = resolve_ledger_dir(workspace=args.workspace, ledger_dir=args.ledger_dir)
        ledger = WorkspaceLedger(ledger_path)

        if args.command == "init":
            result = ledger.init()
            _emit(result, as_json=as_json, text=f"Initialized ledger at {result['ledger_dir']}")
            return 0

        if args.command == "add-candidate":
            cand = ledger.add_candidate(
                smiles=args.smiles,
                source=args.source,
                parent_id=args.parent_id,
            )
            _emit(
                cand.to_dict(),
                as_json=as_json,
                text=f"Added candidate {cand.parent_id} ({cand.smiles}) from {cand.source}",
            )
            return 0

        if args.command == "record-measurement":
            value = _parse_value(args.value, force_string=args.as_string)
            metadata = _parse_json_object(args.metadata, "metadata")
            meas = ledger.record_measurement(
                parent_id=args.parent_id,
                endpoint=args.endpoint,
                value=value,
                evidence_class=args.evidence_class,
                source=args.source,
                metadata=metadata,
            )
            _emit(
                meas.to_dict(),
                as_json=as_json,
                text=(
                    f"Recorded {meas.endpoint}={meas.value} [{meas.evidence_class}] "
                    f"for {meas.parent_id}"
                ),
            )
            return 0

        if args.command == "attach-artifact":
            if len(args.path) > 1 and args.artifact_id is not None:
                raise ValueError("An explicit artifact ID requires exactly one file")
            with ledger.batch_write():
                artifacts = [
                    ledger.attach_artifact(
                        path=path, kind=args.kind, producer=args.producer, parent_id=args.parent_id,
                        artifact_id=args.artifact_id, copy_to_store=bool(args.copy),
                    )
                    for path in args.path
                ]
            if len(artifacts) == 1:
                art = artifacts[0]
                _emit(art.to_dict(), as_json=as_json,
                      text=f"Attached {art.kind} artifact {art.artifact_id} (sha256={art.sha256[:12]}...)")
            else:
                _emit({"artifacts": [art.to_dict() for art in artifacts]}, as_json=as_json,
                      text=f"Attached {len(artifacts)} artifacts")
            return 0

        if args.command == "record-receipt":
            raw = [args.receipt_json]
            if args.receipt_file:
                if args.receipt_file.count("-") > 1:
                    raise ValueError("Only one receipt may come from stdin")
                raw = [
                    sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
                    for path in args.receipt_file
                ]
            payloads = [_parse_json_object(item, "receipt") for item in raw]
            with ledger.batch_write():
                receipts = [ledger.record_receipt(payload) for payload in payloads]
            if len(receipts) == 1:
                rec = receipts[0]
                _emit(rec.to_dict(), as_json=as_json,
                      text=f"Recorded receipt role={rec.role} run_id={rec.run_id} "
                           f"status={rec.status} ({rec.byte_size()} bytes)")
            else:
                _emit({"receipts": [rec.to_dict() for rec in receipts]}, as_json=as_json,
                      text=f"Recorded {len(receipts)} receipts")
            return 0

        if args.command == "table":
            tbl = ledger.table(
                view=args.view,
                parent_id=args.parent_id,
                endpoint=args.endpoint,
                evidence_class=args.evidence_class,
            )
            _emit(tbl, as_json=as_json, text=_format_table_text(tbl))
            return 0

        if args.command == "export-episode":
            cost = _parse_json_object(args.cost, "cost") if args.cost is not None else None
            if args.passed is None:
                passed = args.status.strip().lower() in {"passed", "pass", "ok", "success"}
            else:
                passed = bool(args.passed)
            episode, out_path = ledger.export_episode(
                output_path=args.output,
                episode_id=args.episode_id,
                profile=args.profile,
                task_id=args.task_id,
                status=args.status,
                passed=passed,
                cost=cost,
                deliverable_path=args.deliverable,
                deliverable_sha256=args.deliverable_sha256,
                failures=list(args.failure or []),
                trace_path=args.trace_path,
            )
            out_payload = episode.to_dict()
            out_payload["output_path"] = str(out_path)
            _emit(
                out_payload if as_json else episode.to_dict(),
                as_json=as_json,
                text=f"Exported episode {episode.episode_id} -> {out_path}",
            )
            return 0

        if args.command == "snapshot-top":
            constraints = None
            if args.hard_constraints_json:
                parsed_c = json.loads(args.hard_constraints_json)
                if not isinstance(parsed_c, list):
                    raise ValueError("--hard-constraints-json must be a JSON array")
                constraints = parsed_c
            snap = ledger.snapshot_top_candidates(
                endpoint=args.endpoint,
                top_k=args.top_k,
                higher_is_better=not bool(args.lower_is_better),
                hard_constraints=constraints,
                output_path=args.output,
                target_id=args.target_id,
            )
            _emit(
                snap,
                as_json=as_json,
                text=f"Snapshotted top {len(snap['recommended_top_k'])}/{snap['total_compliant']} verified candidates for {args.endpoint}",
            )
            return 0

        parser.error(f"Unknown command: {args.command}")
    except (ValueError, FileNotFoundError, KeyError, OSError) as exc:
        if as_json:
            print(json.dumps({"ok": False, "error": str(exc)}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
