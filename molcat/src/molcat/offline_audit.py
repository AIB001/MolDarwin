"""Shared CLI and dispatch binding for offline audits without loading unrelated engines."""

from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from .errors import PipelineError


def add_arguments(audit: argparse.ArgumentParser) -> None:
    audit.add_argument("rows", help="JSON array of candidate scores or path to the array")
    audit.add_argument("--router-calibration", type=json.loads, help="Inline JSON object")
    audit.add_argument("--shortcut-r-threshold", type=float, default=0.45)
    audit.add_argument("--pass-threshold", type=float, default=-8.5)
    audit.add_argument("--fail-threshold", type=float, default=-6.5)
    audit.add_argument("--adaptive-conformal", action=argparse.BooleanOptionalAction, default=False)
    audit.add_argument("--robust-scale-fusion", action=argparse.BooleanOptionalAction, default=True)
    audit.add_argument("--trace-out", type=Path)
    audit.add_argument("--json", action="store_true", dest="json_output")


@lru_cache(maxsize=1)
def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="molcat audit-scores")
    add_arguments(parser)
    return parser


def invoke(argv: list[str]) -> dict[str, Any]:
    return run(_parser().parse_args(argv))


def run(arguments: argparse.Namespace) -> dict[str, Any]:
    from molcat.evidence_contracts import inspect_report
    from molcat.screening_engine import score_and_route_library

    try:
        raw = arguments.rows
        rows = json.loads(
            raw if raw.lstrip().startswith("[") else Path(raw).read_text(encoding="utf-8")
        )
        if not isinstance(rows, list) or not all(
            isinstance(row, dict) and row.get("candidate_id") for row in rows
        ):
            raise ValueError("Expected a JSON array of rows with candidate_id")
        if arguments.router_calibration is not None and not isinstance(
            arguments.router_calibration, dict
        ):
            raise ValueError("Expected a JSON object for --router-calibration")
        if not all(
            math.isfinite(value)
            for value in (
                arguments.shortcut_r_threshold,
                arguments.pass_threshold,
                arguments.fail_threshold,
            )
        ):
            raise ValueError("Expected finite routing thresholds")
        report = score_and_route_library(
            rows,
            router_calibration=arguments.router_calibration,
            shortcut_r_threshold=arguments.shortcut_r_threshold,
            pass_threshold=arguments.pass_threshold,
            fail_threshold=arguments.fail_threshold,
            adaptive_conformal=arguments.adaptive_conformal,
            robust_scale_fusion=arguments.robust_scale_fusion,
            trace_out=arguments.trace_out,
        )
        inspect_report(report)
        return report
    except (OSError, ValueError, TypeError) as exc:
        raise PipelineError(str(exc), code="INVALID_SCORE_INPUT") from exc
