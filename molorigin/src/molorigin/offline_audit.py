"""Shared CLI and dispatch binding for offline audits without loading unrelated engines."""

from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from .errors import MolOriginError


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise MolOriginError("invalid_arguments", message)


def add_arguments(audit: argparse.ArgumentParser) -> None:
    audit.add_argument("entity_id")
    audit.add_argument("records", help="JSON array of assay records or path to the array")
    audit.add_argument("--potency-boundary-pchembl", type=float, default=7.0)
    audit.add_argument("--conflict-spread-pchembl", type=float, default=1.5)
    audit.add_argument("--json", action="store_true", help="JSON is the default output")


@lru_cache(maxsize=1)
def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="molorigin audit-evidence")
    add_arguments(parser)
    return parser


def invoke(argv: list[str]) -> dict[str, Any]:
    return run(_parser().parse_args(argv))


def run(args: argparse.Namespace) -> dict[str, Any]:
    from .evidence_engine import audit_assay_evidence

    raw = args.records
    rows = json.loads(
        raw if raw.lstrip().startswith("[") else Path(raw).read_text(encoding="utf-8")
    )
    if (
        not args.entity_id.strip()
        or not isinstance(rows, list)
        or not all(isinstance(row, dict) for row in rows)
    ):
        raise ValueError("Expected one entity ID and a JSON array of records")
    if not (
        math.isfinite(args.potency_boundary_pchembl)
        and math.isfinite(args.conflict_spread_pchembl)
        and args.conflict_spread_pchembl >= 0
    ):
        raise ValueError("Expected finite thresholds and a nonnegative conflict spread")
    return audit_assay_evidence(
        args.entity_id,
        rows,
        potency_boundary_pchembl=args.potency_boundary_pchembl,
        conflict_spread_pchembl=args.conflict_spread_pchembl,
    )
