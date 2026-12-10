"""Offline 3-track RSI episode analytics, paired McNemar ratchet, and signed decision log."""

from __future__ import annotations

from md_harness.rsi.episode import (
    EPISODE_SCHEMA,
    EpisodeBundle,
    load_episode,
    load_episodes,
    summarize_episodes,
)
from md_harness.rsi.lineage import (
    diagnose_pack_episodes,
    infer_episode_pack_id,
    record_pack_generation,
    render_pack_lineage,
)
from md_harness.rsi.ratchet import (
    DECISION_SCHEMA,
    VALID_DECISIONS,
    VALID_TRACKS,
    PairedComparison,
    RatchetDecision,
    append_decision_record,
    compare_paired_episodes,
    evaluate_ratchet,
    exact_mcnemar_pvalue,
    verify_decision_log,
)

__all__ = [
    "DECISION_SCHEMA",
    "EPISODE_SCHEMA",
    "EpisodeBundle",
    "PairedComparison",
    "RatchetDecision",
    "VALID_DECISIONS",
    "VALID_TRACKS",
    "append_decision_record",
    "compare_paired_episodes",
    "diagnose_pack_episodes",
    "evaluate_ratchet",
    "exact_mcnemar_pvalue",
    "infer_episode_pack_id",
    "load_episode",
    "load_episodes",
    "record_pack_generation",
    "render_pack_lineage",
    "summarize_episodes",
    "verify_decision_log",
]
