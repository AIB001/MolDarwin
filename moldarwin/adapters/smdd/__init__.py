"""Thin SMDD-Bench adapter living outside src/md_harness/ core."""

from __future__ import annotations

from adapters.smdd.parse_brief import parse_smdd_brief, parse_smdd_brief_file
from adapters.smdd.setup_task import (
    build_oracle_proxy_config,
    render_smdd_invariant_briefing,
    setup_smdd_task,
)

__all__ = [
    "build_oracle_proxy_config",
    "parse_smdd_brief",
    "parse_smdd_brief_file",
    "render_smdd_invariant_briefing",
    "setup_smdd_task",
]
