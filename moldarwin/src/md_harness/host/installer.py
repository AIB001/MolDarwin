"""Tri-host compiler installing MolDarwin profiles into Claude Code, Codex CLI, or Antigravity."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from md_harness.host.packs import (
    DomainPackSpec,
    list_packs,
    load_executor_profile,
    load_pack,
    validate_pack,
)
from md_harness.host.profiles import (
    ProfileSpec,
    SkillSpec,
    SubagentSpec,
    find_repo_root,
    list_profiles,
    load_profile,
    load_skill,
    validate_profile,
)

INSTALL_MANIFEST_SCHEMA = "md-harness-install/1"
VALID_HOSTS = frozenset({"claude", "codex", "antigravity"})
MAX_ENTRY_DOC_LINES = 65
ANTIGRAVITY_PLUGIN_ALLOWED_FIELDS = frozenset(
    {
        "name",
        "description",
        "logo",
        "suggestedPrompts",
        "displayName",
        "version",
        "author",
        "homepage",
        "repository",
        "disabled",
    }
)

_MOLDARWIN_LOGO_SVG = """\
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256" fill="none">
  <polygon points="128,36 208,82 208,174 128,220 48,174 48,82" stroke="#10B981" stroke-width="12" stroke-linejoin="round"/>
  <polygon points="128,68 180,98 180,158 128,188 76,158 76,98" stroke="#38BDF8" stroke-width="6" stroke-dasharray="16 10" stroke-linejoin="round"/>
  <line x1="128" y1="92" x2="96" y2="148" stroke="#F59E0B" stroke-width="8" stroke-linecap="round"/>
  <line x1="128" y1="92" x2="160" y2="148" stroke="#F59E0B" stroke-width="8" stroke-linecap="round"/>
  <line x1="96" y1="148" x2="160" y2="148" stroke="#F59E0B" stroke-width="8" stroke-linecap="round"/>
  <circle cx="128" cy="92" r="14" fill="#10B981"/>
  <circle cx="96" cy="148" r="14" fill="#38BDF8"/>
  <circle cx="160" cy="148" r="14" fill="#F59E0B"/>
</svg>
"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def render_entry_doc(
    profile: ProfileSpec,
    skills: Sequence[SkillSpec],
    host: str,
    *,
    pack: DomainPackSpec | None = None,
    executor_profile: Mapping[str, Any] | None = None,
    skill_base_override: str | None = None,
    agent_base_override: str | None = None,
    review_enabled: bool = False,
) -> str:
    """Compile concise (<65 lines) AGENTS.md from profile + optional active Domain Pack."""
    if host not in VALID_HOSTS:
        raise ValueError(f"Unsupported host {host!r}; expected one of {sorted(VALID_HOSTS)}")

    skill_base = (
        skill_base_override
        if skill_base_override is not None
        else (".claude/skills" if host == "claude" else ".agents/skills")
    )
    header = f"# MolDarwin Profile: `{profile.name}` ({profile.role})"
    if pack is not None:
        header += f" · Active Pack: `{pack.pack_id}` (`{pack.generation}`)"
    lines: list[str] = [
        header,
        "",
        pack.summary if pack is not None else profile.summary,
        "",
        "## Invariants",
    ]
    invariants = pack.invariants if pack is not None and pack.invariants else profile.invariants
    for invariant in invariants:
        lines.append(f"- {invariant}")

    if pack is not None:
        lines.append("")
        lines.append(f"## Active Domain Pack (`{pack.pack_id}` @ `{pack.generation}` — {pack.domain})")
        lines.append(f"- Follow `{skill_base}/{pack.skill.name}/SKILL.md` as your primary domain protocol.")
        for step_idx, cmd in enumerate(pack.primary_workflow, start=1):
            lines.append(f"- Step {step_idx}: `{cmd}`")
        lines.append(f"- Mandatory Verifier: `{pack.verifier_cli}`")
        if pack.pruned_antipatterns:
            lines.append(f"- RSI Guardrail: {pack.pruned_antipatterns[0]}")

    lines.append("")
    lines.append("## Mounted CLI Tools")
    active_tools = pack.cli_tools if pack is not None else profile.cli_tools
    if active_tools:
        tools_csv = ", ".join(f"`{tool}`" for tool in active_tools)
        lines.append(tools_csv)
    else:
        lines.append("- None")
    if pack is None:
        for entry in profile.cli_cheatsheet:
            lines.append(f"- `{entry}`")

    lines.append("")
    lines.append("## Mounted Skills")
    for skill in skills:
        lines.append(
            f"- `{skill.name}` (`{skill_base}/{skill.name}/SKILL.md`): {skill.description}"
        )

    if review_enabled:
        lines.append(
            "- Attach `--review-report REPORT` to a directional bridge or repeat it on "
            "`md-bridge run-campaign`. Native PRISM summaries are reviewed automatically in campaigns. "
            "Use `md-bridge review OWNER REPORT --json` for a separate review. Advice cannot clear a veto."
        )

    if profile.subagents:
        lines.append("")
        lines.append("## Specialist Subagents")
        for sub in profile.subagents:
            if agent_base_override is not None:
                pointer = f"`{agent_base_override}/{sub.name}.md`"
            elif host == "claude":
                pointer = f"`.claude/agents/{sub.name}.md`"
            elif host == "antigravity":
                pointer = f"`.agents/agents/{sub.name}.md`"
            else:
                pointer = f"`md-subagent run --role {sub.name}`"
            lines.append(f"- `{sub.name}` ({pointer}): {sub.summary}")

    if executor_profile is not None:
        exec_model = str(executor_profile.get("model") or "custom").strip() or "custom"
        raw_directives = executor_profile.get("directives")
        directives = [
            str(d).strip()
            for d in (
                raw_directives
                if isinstance(raw_directives, Sequence)
                and not isinstance(raw_directives, (str, bytes))
                else ()
            )
            if str(d).strip()
        ][:2]
        if not directives:
            steering = executor_profile.get("steering")
            max_ret = (
                steering.get("max_identical_retries", 1)
                if isinstance(steering, Mapping)
                else 1
            )
            directives = [
                f"Treat CLI tools as black-box contracts (--help); cap identical retries at {max_ret}."
            ]
        lines.append("")
        lines.append(f"## Executor Steering (`{exec_model}`)")
        for directive in directives:
            lines.append(f"- {directive}")

    lines.append("")
    lines.append("## Guard Hooks")
    hook_parts: list[str] = []
    if profile.hooks.pre_tool:
        hook_parts.append(f"PreToolUse=`{profile.hooks.pre_tool}`")
    if profile.hooks.stop:
        hook_parts.append(f"Stop=`{profile.hooks.stop}`")
    lines.append("- " + (", ".join(hook_parts) if hook_parts else "None"))

    rendered = "\n".join(lines) + "\n"
    line_count = len(rendered.splitlines())
    if line_count >= MAX_ENTRY_DOC_LINES:
        exec_label = executor_profile.get("model") if executor_profile is not None else None
        raise ValueError(
            f"Compiled entry doc for profile {profile.name!r} "
            f"({host}, pack={pack.pack_id if pack else None}, executor={exec_label}) "
            f"has {line_count} lines (must be < {MAX_ENTRY_DOC_LINES})"
        )
    return rendered


def render_claude_agent(
    sub: SubagentSpec,
    sub_profile: ProfileSpec,
    sub_skills: Sequence[SkillSpec],
) -> str:
    """Compile a Claude Code .claude/agents/<name>.md definition from the subagent profile."""
    description = sub.summary or sub_profile.summary
    lines: list[str] = [
        "---",
        f"name: {sub.name}",
        f"description: {description}",
        "---",
        "",
        f"# Subagent: `{sub.name}` (profile `{sub_profile.name}`)",
        "",
        sub_profile.summary,
        "",
        "## Invariants",
    ]
    for invariant in sub_profile.invariants:
        lines.append(f"- {invariant}")

    lines.append("")
    lines.append("## CLI Surface")
    tools = sub.cli_tools or sub_profile.cli_tools
    lines.append(", ".join(f"`{tool}`" for tool in tools) if tools else "- None")

    if sub_skills:
        lines.append("")
        lines.append("## Pillar Skill")
        for skill in sub_skills:
            lines.append(f"- `{skill.name}` (`skills/{skill.rel_path}/SKILL.md`): {skill.description}")

    lines.append("")
    lines.append("## Receipt Contract")
    lines.append(
        "- Return a `md-subagent-receipt/1` JSON (`<=3072` bytes UTF-8) with `artifacts`, "
        "`metrics`, `warnings`, and `trace_path`."
    )
    return "\n".join(lines) + "\n"


def _build_claude_settings(profile: ProfileSpec) -> dict[str, Any]:
    hooks_cfg: dict[str, Any] = {}
    if profile.hooks.pre_tool:
        hooks_cfg["PreToolUse"] = [
            {
                "matcher": ".*",
                "hooks": [
                    {
                        "type": "command",
                        "command": profile.hooks.pre_tool,
                    }
                ],
            }
        ]
    if profile.hooks.stop:
        hooks_cfg["Stop"] = [
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": profile.hooks.stop,
                    }
                ]
            }
        ]
    return {"hooks": hooks_cfg}


def _build_codex_hooks_manifest(profile: ProfileSpec) -> dict[str, Any]:
    return {
        "schema": "md-codex-hooks/1",
        "profile": profile.name,
        "hooks": {
            "pre_tool": {
                "command": profile.hooks.pre_tool,
                "protocol": "stdin-json",
            }
            if profile.hooks.pre_tool
            else None,
            "stop": {
                "command": profile.hooks.stop,
                "protocol": "stdin-json",
            }
            if profile.hooks.stop
            else None,
        },
        "wrapper": {
            "pre_tool_exec": profile.hooks.pre_tool,
            "stop_exec": profile.hooks.stop,
        },
    }


def _build_antigravity_hooks_manifest(
    profile: ProfileSpec,
    *,
    guard_cmd: str = "md-guard",
) -> dict[str, Any]:
    guard_spec: dict[str, Any] = {"enabled": True}
    if profile.hooks.pre_tool:
        pre_cmd = profile.hooks.pre_tool
        if guard_cmd != "md-guard" and pre_cmd.startswith("md-guard"):
            pre_cmd = guard_cmd + pre_cmd[len("md-guard") :]
        if "--wire-format" not in pre_cmd:
            pre_cmd = f"{pre_cmd} --wire-format antigravity"
        guard_spec["PreToolUse"] = [
            {
                "matcher": "run_command|read_file|view_file",
                "hooks": [{"type": "command", "command": pre_cmd}],
            }
        ]
    if profile.hooks.stop:
        stop_cmd = profile.hooks.stop
        if guard_cmd != "md-guard" and stop_cmd.startswith("md-guard"):
            stop_cmd = guard_cmd + stop_cmd[len("md-guard") :]
        if "--wire-format" not in stop_cmd:
            stop_cmd = f"{stop_cmd} --wire-format antigravity"
        if "--evidence-first" not in stop_cmd:
            stop_cmd = f"{stop_cmd} --evidence-first"
        guard_spec["Stop"] = [{"type": "command", "command": stop_cmd}]
    if len(guard_spec) == 1:
        return {}
    return {"moldarwin-guard": guard_spec}


def _cleanup_previous_install(target: Path) -> None:
    manifest_path = target / ".md_harness" / "md-harness-install.json"
    if not manifest_path.is_file():
        return
    try:
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return

    target_resolved = target.resolve()
    for entry in prev.get("files", []):
        rel = entry.get("path")
        if not isinstance(rel, str):
            continue
        candidate = (target / rel).resolve()
        try:
            candidate.relative_to(target_resolved)
        except ValueError:
            continue
        if candidate.is_file():
            candidate.unlink()

    # Remove empty managed directories so switching profiles leaves no stale skill/agent folders
    for managed_dir in (
        target / ".claude" / "skills",
        target / ".claude" / "agents",
        target / ".agents" / "skills",
        target / ".agents" / "agents",
    ):
        if managed_dir.is_dir():
            for child in sorted(managed_dir.rglob("*"), reverse=True):
                if child.is_dir():
                    try:
                        child.rmdir()
                    except OSError:
                        pass
            try:
                managed_dir.rmdir()
            except OSError:
                pass


def _copy_skill_tree(skill: SkillSpec, dest_root: Path) -> list[Path]:
    """Copy a skill folder (SKILL.md + any sibling references/scripts) to dest_root/<skill.name>/."""
    src_dir = skill.source_path.parent
    dst_dir = dest_root / skill.name
    dst_dir.mkdir(parents=True, exist_ok=True)
    if skill.generated_text is not None:
        path = dst_dir / "SKILL.md"
        path.write_text(skill.generated_text, encoding="utf-8")
        return [path]
    written: list[Path] = []
    for src_file in sorted(src_dir.rglob("*")):
        if not src_file.is_file():
            continue
        rel = src_file.relative_to(src_dir)
        dst_file = dst_dir / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_file, dst_file)
        written.append(dst_file)
    return written


def _record_file(path: Path, base: Path | None = None) -> dict[str, Any]:
    raw = path.read_bytes()
    shown = str(path.relative_to(base)) if base is not None else str(path)
    return {
        "path": shown,
        "sha256": sha256_bytes(raw),
        "bytes": len(raw),
    }


def _list_executor_profiles(root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    exec_dir = root / "profiles" / "executors"
    if not exec_dir.is_dir():
        return [], []
    loaded: list[dict[str, Any]] = []
    errors: list[str] = []
    for path in sorted(exec_dir.glob("*.json")):
        try:
            loaded.append(load_executor_profile(path.stem, repo_root=root))
        except Exception as exc:
            errors.append(f"Executor profile {path.name}: {exc}")
    return loaded, errors


def install_profile(
    host: str,
    profile_name: str,
    target: Path | str,
    *,
    pack_name: str | None = None,
    executor_model: str | None = None,
    strict_executor: bool = True,
    codex_home: Path | str | None = None,
    repo_root: Path | str | None = None,
    transfer_bank: Path | None = None,
) -> dict[str, Any]:
    """Compile and install a declarative profile (+ optional Domain Pack & EASE executor) into Claude Code, Codex CLI, or Antigravity."""
    if host not in VALID_HOSTS:
        raise ValueError(f"Unsupported host {host!r}; expected one of {sorted(VALID_HOSTS)}")

    root = find_repo_root(repo_root)
    profile = load_profile(profile_name, repo_root=root)
    errors = validate_profile(profile, repo_root=root)
    if errors:
        raise ValueError("Profile validation failed: " + "; ".join(errors))

    executor_profile: dict[str, Any] | None = None
    if isinstance(executor_model, str) and executor_model.strip():
        try:
            executor_profile = load_executor_profile(executor_model.strip(), repo_root=root)
        except FileNotFoundError:
            if strict_executor:
                raise
            executor_profile = None

    pack: DomainPackSpec | None = None
    if pack_name is not None:
        pack = load_pack(pack_name, repo_root=root)
        pack_errors = validate_pack(pack_name, repo_root=root)
        if pack_errors:
            raise ValueError("Domain pack validation failed: " + "; ".join(pack_errors))
        # Keep only domain-agnostic meta/orchestration skills and replace generic methods/* with the active pack SKILL.md
        skills = [
            load_skill(rel, repo_root=root)
            for rel in profile.skills
            if not rel.startswith("methods/")
        ]
        skills.append(pack.skill)
    else:
        skills = [load_skill(rel, repo_root=root) for rel in profile.skills]

    target_path = Path(target).expanduser().resolve()
    review_snapshot = None
    if transfer_bank is not None:
        from md_harness.bridges.review import SNAPSHOT
        from md_harness.rsi.transfer import snapshot

        bank_path = Path(transfer_bank).expanduser().resolve()
        if bank_path.is_relative_to(target_path):
            raise ValueError("The offline review bank must stay outside the runtime workspace")
        if "md-bridge" not in (pack.cli_tools if pack else profile.cli_tools):
            raise ValueError("Review memory requires a profile with md-bridge")
        snapshot_path = target_path / SNAPSHOT
        if not snapshot_path.resolve().is_relative_to(target_path) or snapshot_path.is_symlink():
            raise ValueError("Invalid review snapshot location")
        review_snapshot = snapshot(bank_path, profile.name)
        if profile.name == "lead-e2e":
            skills.append(load_skill("meta/review-memory", repo_root=root))
        if any(review_snapshot.get(k) for k in ("execution", "tools", "decisions")) and "md-subagent" in (pack.cli_tools if pack else profile.cli_tools):
            from md_harness.dispatch.recipes import render_skill

            text = render_skill(review_snapshot)
            skill_path = target_path / (".claude" if host == "claude" else ".agents") / "skills/execution-recipes/SKILL.md"
            if not skill_path.resolve().is_relative_to(target_path) or skill_path.is_symlink():
                raise ValueError("Invalid generated skill location")
            skills.append(SkillSpec(
                rel_path="generated/execution-recipes", name="execution-recipes",
                description="Use matching verified preparation steps in md-subagent task specs.",
                source_path=skill_path, line_count=len(text.splitlines()),
                sha256=sha256_bytes(text.encode()), generated_text=text,
            ))
    entry_text = render_entry_doc(
        profile, skills, host, pack=pack, executor_profile=executor_profile,
        review_enabled=review_snapshot is not None,
    )
    target_path.mkdir(parents=True, exist_ok=True)
    _cleanup_previous_install(target_path)

    installed_paths: list[Path] = []
    external_paths: list[Path] = []

    entry_name = "AGENTS.md"
    # Remove legacy CLAUDE.md if upgrading an older Claude Code workspace onto unified AGENTS.md
    legacy_claude_md = target_path / "CLAUDE.md"
    if legacy_claude_md.is_file():
        legacy_claude_md.unlink()
    entry_path = target_path / entry_name
    entry_path.write_text(entry_text, encoding="utf-8")
    installed_paths.append(entry_path)

    md_dir = target_path / ".md_harness"
    md_dir.mkdir(parents=True, exist_ok=True)
    if review_snapshot is not None:
        snapshot_path.write_text(json.dumps(review_snapshot, sort_keys=True) + "\n", encoding="utf-8")
        installed_paths.append(snapshot_path)
    profile_json_path = md_dir / "profile.json"
    profile_payload = profile.to_dict()
    profile_payload["host"] = host
    profile_payload["resolved_skills"] = [s.to_dict() for s in skills]
    if pack is not None:
        profile_payload["active_pack"] = {
            "pack_id": pack.pack_id,
            "domain": pack.domain,
            "generation": pack.generation,
            "verifier_cli": pack.verifier_cli,
            "cli_tools": list(pack.cli_tools),
            "pack_sha256": pack.pack_sha256,
            "skill_sha256": pack.skill.sha256,
        }
        active_pack_path = md_dir / "active_pack.json"
        active_pack_path.write_text(
            json.dumps(pack.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        installed_paths.append(active_pack_path)
    if executor_profile is not None:
        profile_payload["executor_model"] = executor_profile["model"]
        exec_profile_path = md_dir / "executor_profile.json"
        exec_profile_path.write_text(
            json.dumps(executor_profile, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        installed_paths.append(exec_profile_path)
    profile_json_path.write_text(
        json.dumps(profile_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    installed_paths.append(profile_json_path)

    if host == "claude":
        skills_dest = target_path / ".claude" / "skills"
        for skill in skills:
            installed_paths.extend(_copy_skill_tree(skill, skills_dest))

        if profile.subagents:
            agents_dest = target_path / ".claude" / "agents"
            agents_dest.mkdir(parents=True, exist_ok=True)
            for sub in profile.subagents:
                sub_profile = load_profile(sub.profile, repo_root=root)
                sub_skills = [load_skill(rel, repo_root=root) for rel in sub_profile.skills]
                agent_md = render_claude_agent(sub, sub_profile, sub_skills)
                agent_path = agents_dest / f"{sub.name}.md"
                agent_path.write_text(agent_md, encoding="utf-8")
                installed_paths.append(agent_path)

        settings_path = target_path / ".claude" / "settings.json"
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(
            json.dumps(_build_claude_settings(profile), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        installed_paths.append(settings_path)
    elif host == "antigravity":
        skills_dest = target_path / ".agents" / "skills"
        for skill in skills:
            installed_paths.extend(_copy_skill_tree(skill, skills_dest))

        if profile.subagents:
            agents_dest = target_path / ".agents" / "agents"
            agents_dest.mkdir(parents=True, exist_ok=True)
            for sub in profile.subagents:
                sub_profile = load_profile(sub.profile, repo_root=root)
                sub_skills = [load_skill(rel, repo_root=root) for rel in sub_profile.skills]
                agent_md = render_claude_agent(sub, sub_profile, sub_skills)
                agent_path = agents_dest / f"{sub.name}.md"
                agent_path.write_text(agent_md, encoding="utf-8")
                installed_paths.append(agent_path)

        agy_hooks_path = target_path / ".agents" / "hooks.json"
        agy_hooks_path.parent.mkdir(parents=True, exist_ok=True)
        agy_hooks_path.write_text(
            json.dumps(_build_antigravity_hooks_manifest(profile), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        installed_paths.append(agy_hooks_path)
    else:
        skills_dest = target_path / ".agents" / "skills"
        for skill in skills:
            installed_paths.extend(_copy_skill_tree(skill, skills_dest))

        if codex_home is not None:
            codex_home_path = Path(codex_home).expanduser().resolve()
            codex_skills_dest = codex_home_path / "skills"
            for skill in skills:
                if skill.name == "review-memory" or skill.generated_text is not None:
                    continue
                external_paths.extend(_copy_skill_tree(skill, codex_skills_dest))

        hooks_path = md_dir / "hooks.json"
        hooks_path.write_text(
            json.dumps(_build_codex_hooks_manifest(profile), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        installed_paths.append(hooks_path)

    manifest_path = md_dir / "md-harness-install.json"
    manifest: dict[str, Any] = {
        "schema": INSTALL_MANIFEST_SCHEMA,
        "host": host,
        "profile": profile.name,
        "role": profile.role,
        "pack_id": pack.pack_id if pack is not None else None,
        "pack_generation": pack.generation if pack is not None else None,
        "executor_model": executor_profile["model"] if executor_profile is not None else None,
        "installed_utc": datetime.now(timezone.utc).isoformat(),
        "target": str(target_path),
        "codex_home": str(Path(codex_home).expanduser().resolve()) if codex_home is not None else None,
        "entry_doc": entry_name,
        "entry_doc_lines": len(entry_text.splitlines()),
        "skills": [skill.name for skill in skills],
        "subagents": [sub.name for sub in profile.subagents],
        "files": [_record_file(p, base=target_path) for p in sorted(set(installed_paths))],
        "external_files": [_record_file(p, base=None) for p in sorted(set(external_paths))],
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def verify_target_install(target: Path | str) -> dict[str, Any]:
    """Verify an installed target workspace against its md-harness-install.json SHA-256 digests."""
    target_path = Path(target).expanduser().resolve()
    manifest_path = target_path / ".md_harness" / "md-harness-install.json"
    errors: list[str] = []
    if not manifest_path.is_file():
        return {
            "ok": False,
            "target": str(target_path),
            "manifest_path": str(manifest_path),
            "errors": [f"Missing install manifest: {manifest_path}"],
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != INSTALL_MANIFEST_SCHEMA:
        errors.append(f"Unexpected manifest schema: {manifest.get('schema')!r}")

    checked = 0
    for entry in manifest.get("files", []):
        file_path = target_path / entry["path"]
        if not file_path.is_file():
            errors.append(f"Missing installed file: {entry['path']}")
            continue
        actual = sha256_file(file_path)
        if actual != entry["sha256"]:
            errors.append(
                f"SHA-256 mismatch for {entry['path']}: expected {entry['sha256']}, got {actual}"
            )
        checked += 1

    for entry in manifest.get("external_files", []):
        file_path = Path(entry["path"])
        if not file_path.is_file():
            errors.append(f"Missing external installed file: {entry['path']}")
            continue
        actual = sha256_file(file_path)
        if actual != entry["sha256"]:
            errors.append(
                f"SHA-256 mismatch for {entry['path']}: expected {entry['sha256']}, got {actual}"
            )
        checked += 1

    entry_doc = manifest.get("entry_doc")
    if isinstance(entry_doc, str):
        entry_file = target_path / entry_doc
        if entry_file.is_file():
            line_count = len(entry_file.read_text(encoding="utf-8").splitlines())
            if line_count >= MAX_ENTRY_DOC_LINES:
                errors.append(
                    f"Entry doc {entry_doc} has {line_count} lines (must be < {MAX_ENTRY_DOC_LINES})"
                )

    return {
        "ok": len(errors) == 0,
        "target": str(target_path),
        "manifest_path": str(manifest_path),
        "profile": manifest.get("profile"),
        "host": manifest.get("host"),
        "checked_files": checked,
        "errors": errors,
    }


def run_doctor(
    repo_root: Path | str | None = None,
    target: Path | str | None = None,
) -> dict[str, Any]:
    """Validate all declarative profiles, skills, compiled line budgets, and optional target install."""
    root = find_repo_root(repo_root)
    errors: list[str] = []
    warnings: list[str] = []
    profile_reports: list[dict[str, Any]] = []
    all_cli_tools: set[str] = set()

    executor_profiles, exec_errors = _list_executor_profiles(root)
    errors.extend(exec_errors)

    profiles = list_profiles(repo_root=root)
    if not profiles:
        errors.append(f"No profile JSON files found under {root / 'profiles'}")

    for profile in profiles:
        all_cli_tools.update(profile.cli_tools)
        p_errors = validate_profile(profile, repo_root=root)
        entry_lines: dict[str, int] = {}
        entry_lines_by_executor: dict[str, dict[str, int]] = {}
        if not p_errors:
            skills = [load_skill(rel, repo_root=root) for rel in profile.skills]
            for host in ("claude", "codex", "antigravity"):
                try:
                    rendered = render_entry_doc(profile, skills, host)
                    entry_lines[host] = len(rendered.splitlines())
                except ValueError as exc:
                    p_errors.append(str(exc))
            for exec_prof in executor_profiles:
                exec_name = str(exec_prof.get("model") or "unknown")
                exec_host_lines: dict[str, int] = {}
                for host in ("claude", "codex", "antigravity"):
                    try:
                        rendered = render_entry_doc(
                            profile, skills, host, executor_profile=exec_prof
                        )
                        exec_host_lines[host] = len(rendered.splitlines())
                    except ValueError as exc:
                        p_errors.append(str(exc))
                entry_lines_by_executor[exec_name] = exec_host_lines
        errors.extend(p_errors)
        profile_reports.append(
            {
                "name": profile.name,
                "role": profile.role,
                "skills": list(profile.skills),
                "subagents": [sub.name for sub in profile.subagents],
                "entry_lines": entry_lines,
                "entry_lines_by_executor": entry_lines_by_executor,
                "ok": len(p_errors) == 0,
                "errors": p_errors,
            }
        )

    pack_reports: list[dict[str, Any]] = []
    packs = list_packs(repo_root=root)
    lead_profile = next((p for p in profiles if p.name == "lead-smdd"), profiles[0] if profiles else None)
    for pack in packs:
        pk_errors = validate_pack(pack.pack_id, repo_root=root)
        pk_entry_lines: dict[str, int] = {}
        pk_entry_lines_by_executor: dict[str, dict[str, int]] = {}
        if not pk_errors and lead_profile is not None:
            pk_skills = [
                load_skill(rel, repo_root=root)
                for rel in lead_profile.skills
                if not rel.startswith("methods/")
            ] + [pack.skill]
            for host in ("claude", "codex", "antigravity"):
                try:
                    rendered = render_entry_doc(lead_profile, pk_skills, host, pack=pack)
                    pk_entry_lines[host] = len(rendered.splitlines())
                except ValueError as exc:
                    pk_errors.append(str(exc))
            for exec_prof in executor_profiles:
                exec_name = str(exec_prof.get("model") or "unknown")
                exec_host_lines = {}
                for host in ("claude", "codex", "antigravity"):
                    try:
                        rendered = render_entry_doc(
                            lead_profile,
                            pk_skills,
                            host,
                            pack=pack,
                            executor_profile=exec_prof,
                        )
                        exec_host_lines[host] = len(rendered.splitlines())
                    except ValueError as exc:
                        pk_errors.append(str(exc))
                pk_entry_lines_by_executor[exec_name] = exec_host_lines
        errors.extend(pk_errors)
        pack_reports.append(
            {
                "pack_id": pack.pack_id,
                "domain": pack.domain,
                "generation": pack.generation,
                "cli_tools": list(pack.cli_tools),
                "entry_lines": pk_entry_lines,
                "entry_lines_by_executor": pk_entry_lines_by_executor,
                "ok": len(pk_errors) == 0,
                "errors": pk_errors,
            }
        )

    executor_reports = [
        {
            "model": str(ep.get("model")),
            "family": ep.get("family"),
            "provider": ep.get("provider"),
            "directives_count": len(ep.get("directives") or ()),
        }
        for ep in executor_profiles
    ]

    cli_availability = {tool: shutil.which(tool) is not None for tool in sorted(all_cli_tools)}
    missing_clis = [tool for tool, present in cli_availability.items() if not present]
    if missing_clis:
        warnings.append(
            "Some declared CLI executables are not on PATH (expected if running via PYTHONPATH): "
            + ", ".join(missing_clis)
        )

    target_verification = verify_target_install(target) if target is not None else None
    if target_verification is not None and not target_verification["ok"]:
        errors.extend(target_verification["errors"])

    return {
        "ok": len(errors) == 0,
        "repo_root": str(root),
        "profiles": profile_reports,
        "packs": pack_reports,
        "executors": executor_reports,
        "cli_availability": cli_availability,
        "target_verification": target_verification,
        "warnings": warnings,
        "errors": errors,
    }


def _render_plugin_guard_wrapper(*, repo_root: Path, portable: bool) -> str:
    default_repo = "" if portable else str(repo_root)
    default_py = "" if portable else str(Path(sys.executable).resolve())
    lines = [
        "#!/bin/sh",
        "# Antigravity hook wrapper for MolDarwin transparent guards (PreToolUse + Stop).",
        "# Fast-bypass inside Dev Repositories (no sandbox install manifest) so design/dev work is never interrupted.",
        "set -eu",
        "",
        'if [ "${MD_GUARD_FORCE_RUNTIME:-0}" != "1" ] && [ ! -f "./.md_harness/md-harness-install.json" ]; then',
        '  if [ -d "./moldarwin/src/md_harness" ] || [ -d "./src/md_harness" ]; then',
        '    printf \'{"decision":"allow"}\\n\'',
        "    exit 0",
        "  fi",
        "fi",
        "",
        'if [ -n "${MOLDARWIN_GUARD_BIN:-}" ] && [ -x "${MOLDARWIN_GUARD_BIN}" ]; then',
        '  exec "${MOLDARWIN_GUARD_BIN}" "$@"',
        "fi",
        "",
        "if command -v md-guard >/dev/null 2>&1; then",
        '  exec md-guard "$@"',
        "fi",
        "",
        f'REPO_ROOT="${{MOLDARWIN_REPO_ROOT:-{default_repo}}}"',
        'if [ -n "${REPO_ROOT}" ] && [ -d "${REPO_ROOT}/src/md_harness" ]; then',
        "  SELECTED_PY=\"\"",
        f'  for CAND in "${{MOLDARWIN_PYTHON_BIN:-}}" "{default_py}" /opt/homebrew/bin/python3 /usr/local/bin/python3 python3; do',
        '    [ -n "${CAND}" ] || continue',
        '    if command -v "${CAND}" >/dev/null 2>&1; then',
        '      if "${CAND}" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >/dev/null 2>&1; then',
        '        SELECTED_PY="${CAND}"',
        "        break",
        "      fi",
        "    fi",
        "  done",
        '  if [ -n "${SELECTED_PY}" ]; then',
        '    export PYTHONDONTWRITEBYTECODE=1',
        '    export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"',
        '    exec "${SELECTED_PY}" -m md_harness.guards.cli "$@"',
        "  fi",
        "fi",
        "",
        'printf \'{"decision":"allow"}\\n\'',
        "exit 0",
        "",
    ]
    return "\n".join(lines)


def export_antigravity_plugin(
    output_dir: Path | str,
    *,
    profile_name: str = "lead-e2e",
    pack_name: str | None = None,
    executor_model: str | None = None,
    plugin_name: str = "moldarwin",
    display_name: str = "MolDarwin Scientific Harness",
    version: str = "0.2.0",
    repository: str = "https://github.com/AIB001/MolDarwin",
    disabled: bool = False,
    portable: bool = False,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Export a self-contained Antigravity Plugin bundle from a MolDarwin profile."""
    clean_name = plugin_name.strip().lower()
    if not clean_name:
        raise ValueError("plugin_name must be a non-empty kebab-case identifier")

    root = find_repo_root(repo_root)
    profile = load_profile(profile_name, repo_root=root)
    errors = validate_profile(profile, repo_root=root)
    if errors:
        raise ValueError("Profile validation failed: " + "; ".join(errors))

    executor_profile: dict[str, Any] | None = None
    if isinstance(executor_model, str) and executor_model.strip():
        executor_profile = load_executor_profile(executor_model.strip(), repo_root=root)

    pack: DomainPackSpec | None = None
    if pack_name is not None:
        pack = load_pack(pack_name, repo_root=root)
        pack_errors = validate_pack(pack_name, repo_root=root)
        if pack_errors:
            raise ValueError("Domain pack validation failed: " + "; ".join(pack_errors))
        skills = [
            load_skill(rel, repo_root=root)
            for rel in profile.skills
            if not rel.startswith("methods/")
        ]
        skills.append(pack.skill)
    else:
        skills = [load_skill(rel, repo_root=root) for rel in profile.skills]

    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    for managed_sub in ("skills", "agents"):
        sub_dir = out_path / managed_sub
        if sub_dir.is_dir():
            shutil.rmtree(sub_dir)

    written_files: list[Path] = []

    plugin_manifest: dict[str, Any] = {
        "name": clean_name,
        "displayName": display_name,
        "version": version,
        "description": (
            "MolDarwin thin scientific harness for Antigravity: 4-pillar DMTA orchestration "
            "(MolOrigin, MolCat, PRISM), GROMACS 2026 physics readouts, multi-level L0-L3 "
            "physics-grounded RSI, and transparent PreToolUse + GSR Stop-Gate hooks."
        ),
        "logo": "assets/logo.svg",
        "repository": repository,
        "suggestedPrompts": [
            "Initialize a MolDarwin lead-optimization campaign workspace with active domain pack and GSR Stop Gate",
            "Dispatch MolOrigin, MolCat, and PRISM subagents and compile a GROMACS 2026 FEP physics readout",
            "Run multi-level L0-L3 PRISM physics-grounded RSI to calibrate router thresholds and evolve critic rules",
        ],
    }
    if disabled:
        plugin_manifest["disabled"] = True
    disallowed = set(plugin_manifest) - ANTIGRAVITY_PLUGIN_ALLOWED_FIELDS
    if disallowed:
        raise ValueError(f"Unsupported Antigravity plugin.json fields: {sorted(disallowed)}")

    plugin_json_path = out_path / "plugin.json"
    plugin_json_path.write_text(
        json.dumps(plugin_manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    written_files.append(plugin_json_path)

    logo_path = out_path / "assets" / "logo.svg"
    logo_path.parent.mkdir(parents=True, exist_ok=True)
    logo_path.write_text(_MOLDARWIN_LOGO_SVG, encoding="utf-8")
    written_files.append(logo_path)

    rules_text = render_entry_doc(
        profile,
        skills,
        "antigravity",
        pack=pack,
        executor_profile=executor_profile,
        skill_base_override="skills",
        agent_base_override="agents",
    )
    rules_path = out_path / "rules" / "AGENTS.md"
    rules_path.parent.mkdir(parents=True, exist_ok=True)
    rules_path.write_text(rules_text, encoding="utf-8")
    written_files.append(rules_path)

    skills_dest = out_path / "skills"
    for skill in skills:
        written_files.extend(_copy_skill_tree(skill, skills_dest))

    agent_names: list[str] = []
    if profile.subagents:
        agents_dest = out_path / "agents"
        agents_dest.mkdir(parents=True, exist_ok=True)
        for sub in profile.subagents:
            sub_profile = load_profile(sub.profile, repo_root=root)
            sub_skills = [load_skill(rel, repo_root=root) for rel in sub_profile.skills]
            agent_md = render_claude_agent(sub, sub_profile, sub_skills)
            agent_path = agents_dest / f"{sub.name}.md"
            agent_path.write_text(agent_md, encoding="utf-8")
            written_files.append(agent_path)
            agent_names.append(sub.name)

    hooks_manifest = _build_antigravity_hooks_manifest(
        profile,
        guard_cmd="./hooks/run_md_guard.sh",
    )
    if hooks_manifest:
        wrapper_path = out_path / "hooks" / "run_md_guard.sh"
        wrapper_path.parent.mkdir(parents=True, exist_ok=True)
        wrapper_path.write_text(
            _render_plugin_guard_wrapper(repo_root=root, portable=portable),
            encoding="utf-8",
        )
        wrapper_path.chmod(0o755)
        written_files.append(wrapper_path)

        hooks_json_path = out_path / "hooks.json"
        hooks_json_path.write_text(
            json.dumps(hooks_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written_files.append(hooks_json_path)

    readme_lines = [
        f"# {display_name} (`{clean_name}`)",
        "",
        f"Bundled Antigravity plugin compiled from MolDarwin profile `{profile.name}`"
        + (f" with active domain pack `{pack.pack_id}`." if pack is not None else "."),
        "",
        "## Included Customizations",
        f"- **Rule**: `rules/AGENTS.md` ({len(rules_text.splitlines())} lines)",
        f"- **Skills ({len(skills)})**: " + ", ".join(f"`{s.name}`" for s in skills),
        f"- **Subagents ({len(agent_names)})**: "
        + (", ".join(f"`{n}`" for n in agent_names) if agent_names else "none"),
        f"- **Hooks**: {'`PreToolUse` + bounded `Stop` (`hooks.json`)' if hooks_manifest else 'none'}",
        "",
    ]
    readme_path = out_path / "README.md"
    readme_path.write_text("\n".join(readme_lines), encoding="utf-8")
    written_files.append(readme_path)

    return {
        "schema": "md-antigravity-plugin/1",
        "plugin_name": clean_name,
        "display_name": display_name,
        "version": version,
        "output_dir": str(out_path),
        "install_dir_name": out_path.name,
        "profile": profile.name,
        "pack_id": pack.pack_id if pack is not None else None,
        "executor_model": executor_profile["model"] if executor_profile is not None else None,
        "portable": portable,
        "rules_lines": len(rules_text.splitlines()),
        "skills": [s.name for s in skills],
        "subagents": agent_names,
        "hooks_enabled": bool(hooks_manifest),
        "files": [_record_file(p, base=out_path) for p in sorted(set(written_files))],
    }
