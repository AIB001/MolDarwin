"""Tri-host declarative profile compiler for Codex CLI, Claude Code, and Antigravity."""

from __future__ import annotations

from md_harness.host.installer import (
    export_antigravity_plugin,
    install_profile,
    render_claude_agent,
    render_entry_doc,
    run_doctor,
)
from md_harness.host.packs import (
    DomainPackSpec,
    append_lineage_generation,
    list_packs,
    load_pack,
    load_pack_lineage,
    route_domain_pack,
    validate_pack,
    verify_lineage_chain,
)
from md_harness.host.profiles import (
    HookSpec,
    ProfileSpec,
    SkillSpec,
    SubagentSpec,
    find_repo_root,
    list_profiles,
    load_profile,
    load_skill,
    parse_skill_frontmatter,
    validate_profile,
)

__all__ = [
    "DomainPackSpec",
    "HookSpec",
    "ProfileSpec",
    "SkillSpec",
    "SubagentSpec",
    "append_lineage_generation",
    "export_antigravity_plugin",
    "find_repo_root",
    "install_profile",
    "list_packs",
    "list_profiles",
    "load_pack",
    "load_pack_lineage",
    "load_profile",
    "load_skill",
    "parse_skill_frontmatter",
    "render_claude_agent",
    "render_entry_doc",
    "route_domain_pack",
    "run_doctor",
    "validate_pack",
    "validate_profile",
    "verify_lineage_chain",
]
