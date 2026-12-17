"""MolDarwin-Evo: Lightweight Domain-Scoped Evolution (GEPA + ACE + Meta-Harness + SkillAdam)."""

from __future__ import annotations

from md_harness.evo.pareto import (
    ARCHIVE_SCHEMA,
    compute_pareto_frontier,
    compute_volatility_budget,
    extract_task_fitness,
    load_archive,
    save_archive,
    upsert_archive_variant,
)
from md_harness.evo.playbook import (
    PLAYBOOK_SCHEMA,
    DomainPlaybook,
    PlaybookBullet,
    apply_delta_ops,
    compile_playbook_to_pack,
    crossover_playbooks,
    load_playbook,
    render_skill_from_playbook,
    save_playbook,
    verify_playbook_delta,
)
from md_harness.evo.reflector import reflect_on_runs, select_micro_batch
from md_harness.evo.sesa import (
    EVOLINK_STREAM_SCHEMA,
    SESA_CHALLENGE_SCHEMA,
    evaluate_evolink_stream,
    generate_weak_boundary_challenges,
)
from md_harness.evo.sleep_gc import run_sleep_gc
from md_harness.evo.sop_compiler import (
    COUNTERFACTUAL_TOOL_SCHEMA,
    SCIENTIFIC_TOOL_ONTOLOGY,
    SOP_CANDIDATE_SCHEMA,
    TOOL_ONTOLOGY_SCHEMA,
    evaluate_counterfactual_tool_value,
    extract_recurring_sop_candidates,
    normalize_script_ast_fingerprint,
    recommend_scientific_tools,
    validate_tool_ontology_dag,
)
from md_harness.evo.wiki import (
    PHYSICS_WIKI_SCHEMA,
    PhysicsWikiEntry,
    load_physics_wiki,
    save_physics_wiki,
    upsert_wiki_from_reflection,
    validate_playbook_against_wiki,
)

__all__ = [
    "ARCHIVE_SCHEMA",
    "COUNTERFACTUAL_TOOL_SCHEMA",
    "DomainPlaybook",
    "EVOLINK_STREAM_SCHEMA",
    "PHYSICS_WIKI_SCHEMA",
    "PLAYBOOK_SCHEMA",
    "PhysicsWikiEntry",
    "PlaybookBullet",
    "SCIENTIFIC_TOOL_ONTOLOGY",
    "SESA_CHALLENGE_SCHEMA",
    "SOP_CANDIDATE_SCHEMA",
    "TOOL_ONTOLOGY_SCHEMA",
    "apply_delta_ops",
    "compile_playbook_to_pack",
    "compute_pareto_frontier",
    "compute_volatility_budget",
    "crossover_playbooks",
    "evaluate_counterfactual_tool_value",
    "evaluate_evolink_stream",
    "extract_recurring_sop_candidates",
    "extract_task_fitness",
    "generate_weak_boundary_challenges",
    "load_archive",
    "load_physics_wiki",
    "load_playbook",
    "normalize_script_ast_fingerprint",
    "recommend_scientific_tools",
    "reflect_on_runs",
    "render_skill_from_playbook",
    "run_sleep_gc",
    "save_archive",
    "save_physics_wiki",
    "save_playbook",
    "select_micro_batch",
    "upsert_archive_variant",
    "upsert_wiki_from_reflection",
    "validate_playbook_against_wiki",
    "validate_tool_ontology_dag",
    "verify_playbook_delta",
]
