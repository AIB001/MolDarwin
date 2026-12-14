"""Translate a verified native handoff into approved routing traits."""

from __future__ import annotations

import json
from pathlib import Path

from md_harness.bridges.review import installed_review


def review_traits(receipt: dict) -> list[str]:
    """Use only approved owner findings for route selection."""
    if receipt["required"]:
        return []
    # A pair exposes its components only when the entire condition matched.
    traits = sorted(receipt.get("details", {}))
    return ["needs_review", *traits] if traits else ["review_clear"]


def stage_review(owner: str, report: Path, workspace: Path) -> tuple[dict, list[str]]:
    """Keep unconditional findings with the owner and expose only admitted matches."""
    receipt = installed_review(owner, json.loads(report.read_text(encoding="utf-8")), workspace)
    return receipt, review_traits(receipt)
