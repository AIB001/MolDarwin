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
from md_harness.rsi.meta_evolution import (
    META_GATE_AUDIT_SCHEMA,
    META_PLAYBOOK_SCHEMA,
    META_REQUIRED_AXES,
    audit_and_ratchet_open_rules,
    audit_meta_axis_balance,
    build_meta_proposal_prompt,
    build_solidified_meta_artifact,
    classify_rule_axis,
    evaluate_meta_generation_gate,
    is_l0_corrupted_trace,
)
from md_harness.rsi.policy_evolution import (
    ACQUISITION_POLICY_SCHEMA,
    DEFAULT_ACQUISITION_POLICY,
    POLICY_EVOLUTION_AUDIT_SCHEMA,
    evolve_acquisition_policy,
    normalize_acquisition_policy,
    replay_policy_on_campaign,
    select_acquisition_batch,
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
    "ACQUISITION_POLICY_SCHEMA",
    "DECISION_SCHEMA",
    "DEFAULT_ACQUISITION_POLICY",
    "EPISODE_SCHEMA",
    "EpisodeBundle",
    "META_GATE_AUDIT_SCHEMA",
    "META_PLAYBOOK_SCHEMA",
    "META_REQUIRED_AXES",
    "POLICY_EVOLUTION_AUDIT_SCHEMA",
    "PairedComparison",
    "RatchetDecision",
    "VALID_DECISIONS",
    "VALID_TRACKS",
    "append_decision_record",
    "audit_and_ratchet_open_rules",
    "audit_meta_axis_balance",
    "build_meta_proposal_prompt",
    "build_solidified_meta_artifact",
    "classify_rule_axis",
    "compare_paired_episodes",
    "diagnose_pack_episodes",
    "evaluate_meta_generation_gate",
    "evaluate_ratchet",
    "evolve_acquisition_policy",
    "exact_mcnemar_pvalue",
    "infer_episode_pack_id",
    "is_l0_corrupted_trace",
    "load_episode",
    "load_episodes",
    "normalize_acquisition_policy",
    "record_pack_generation",
    "render_pack_lineage",
    "replay_policy_on_campaign",
    "select_acquisition_batch",
    "summarize_episodes",
    "verify_decision_log",
]
