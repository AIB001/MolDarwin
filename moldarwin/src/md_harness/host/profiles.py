"""Declarative JSON profile loader and pure-stdlib SKILL.md parser."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROFILE_SCHEMA = "md-profile/1"
VALID_ROLES = frozenset({"lead", "subagent", "reviewer"})
MAX_SKILL_LINES = 120
MIN_INVARIANTS = 3
MAX_INVARIANTS = 6


@dataclass(frozen=True)
class SubagentSpec:
    name: str
    profile: str
    summary: str
    cli_tools: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "profile": self.profile,
            "summary": self.summary,
            "cli_tools": list(self.cli_tools),
        }


@dataclass(frozen=True)
class HookSpec:
    pre_tool: str | None
    stop: str | None

    def to_dict(self) -> dict[str, str | None]:
        return {"pre_tool": self.pre_tool, "stop": self.stop}


@dataclass(frozen=True)
class SkillSpec:
    rel_path: str
    name: str
    description: str
    source_path: Path
    line_count: int
    sha256: str
    generated_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "name": self.name,
            "description": self.description,
            "source_path": str(self.source_path),
            "line_count": self.line_count,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class ProfileSpec:
    schema: str
    name: str
    role: str
    summary: str
    skills: tuple[str, ...]
    cli_tools: tuple[str, ...]
    subagents: tuple[SubagentSpec, ...]
    hooks: HookSpec
    invariants: tuple[str, ...]
    source_path: Path
    cli_cheatsheet: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "name": self.name,
            "role": self.role,
            "summary": self.summary,
            "skills": list(self.skills),
            "cli_tools": list(self.cli_tools),
            "cli_cheatsheet": list(self.cli_cheatsheet),
            "subagents": [sub.to_dict() for sub in self.subagents],
            "hooks": self.hooks.to_dict(),
            "invariants": list(self.invariants),
            "source_path": str(self.source_path),
        }


def find_repo_root(repo_root: Path | str | None = None) -> Path:
    """Locate profile resources in an override, an installed wheel or a source checkout."""
    candidates: list[Path] = []
    if repo_root is not None:
        candidates.append(Path(repo_root).expanduser().resolve())
    env_root = os.environ.get("MOLDARWIN_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser().resolve())
    package_root = Path(__file__).resolve().parents[1]
    candidates.append(package_root)
    candidates.append(package_root.parent.parent)
    candidates.append(Path.cwd().resolve())

    for root in candidates:
        if (root / "profiles").is_dir() and (root / "skills").is_dir():
            return root
    raise FileNotFoundError(
        "Could not locate moldarwin root containing 'profiles/' and 'skills/'. "
        "Pass --repo-root or set MOLDARWIN_ROOT."
    )


def _strip_quotes(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def parse_skill_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse minimal YAML frontmatter (--- ... ---) using Python stdlib only."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("SKILL.md must begin with YAML frontmatter delimited by '---'")

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValueError("SKILL.md frontmatter is missing closing '---'")

    meta: dict[str, str] = {}
    current_key: str | None = None
    for raw_line in lines[1:end_idx]:
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if raw_line[0].isspace() and current_key is not None:
            continuation = raw_line.strip()
            if meta[current_key]:
                meta[current_key] = f"{meta[current_key]} {continuation}"
            else:
                meta[current_key] = continuation
            continue
        if ":" not in raw_line:
            raise ValueError(f"Malformed frontmatter line: {raw_line!r}")
        key, raw_val = raw_line.split(":", 1)
        key = key.strip()
        val = raw_val.strip()
        if val in {">", "|", ">-", "|-"}:
            meta[key] = ""
        else:
            meta[key] = _strip_quotes(val)
        current_key = key

    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
    return meta, body


def load_skill(rel_path: str, repo_root: Path | str | None = None) -> SkillSpec:
    """Load and validate a skill under skills/<rel_path>/SKILL.md."""
    root = find_repo_root(repo_root)
    clean_rel = rel_path.strip().strip("/")
    skill_dir = (root / "skills" / clean_rel).resolve()
    skills_root = (root / "skills").resolve()
    try:
        skill_dir.relative_to(skills_root)
    except ValueError as exc:
        raise ValueError(f"Skill path escapes skills/ directory: {rel_path!r}") from exc

    skill_file = skill_dir / "SKILL.md"
    if not skill_file.is_file():
        raise FileNotFoundError(f"Skill file not found: {skill_file}")

    raw_bytes = skill_file.read_bytes()
    text = raw_bytes.decode("utf-8")
    meta, _ = parse_skill_frontmatter(text)
    name = meta.get("name", "").strip()
    description = meta.get("description", "").strip()
    if not name or not description:
        raise ValueError(f"Skill {skill_file} must declare non-empty 'name' and 'description'")

    line_count = len(text.splitlines())
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return SkillSpec(
        rel_path=clean_rel,
        name=name,
        description=description,
        source_path=skill_file,
        line_count=line_count,
        sha256=digest,
    )


def _parse_subagent(entry: Any) -> SubagentSpec:
    if isinstance(entry, str):
        name = entry.strip()
        return SubagentSpec(name=name, profile=f"sub-{name}", summary=f"{name} specialist subagent")
    if isinstance(entry, dict):
        name = str(entry.get("name", "")).strip()
        profile = str(entry.get("profile", f"sub-{name}")).strip()
        summary = str(entry.get("summary", "")).strip()
        tools = tuple(str(t).strip() for t in entry.get("cli_tools", []) if str(t).strip())
        if not name or not profile:
            raise ValueError(f"Subagent entry requires 'name' and 'profile': {entry!r}")
        return SubagentSpec(name=name, profile=profile, summary=summary, cli_tools=tools)
    raise ValueError(f"Invalid subagent entry in profile: {entry!r}")


def load_profile(name: str, repo_root: Path | str | None = None) -> ProfileSpec:
    """Load a declarative JSON profile manifest from profiles/<name>.json."""
    root = find_repo_root(repo_root)
    clean_name = name.strip()
    if clean_name.endswith(".json"):
        clean_name = clean_name[:-5]
    profile_path = (root / "profiles" / f"{clean_name}.json").resolve()
    profiles_root = (root / "profiles").resolve()
    try:
        profile_path.relative_to(profiles_root)
    except ValueError as exc:
        raise ValueError(f"Profile name escapes profiles/ directory: {name!r}") from exc

    if not profile_path.is_file():
        raise FileNotFoundError(f"Profile manifest not found: {profile_path}")

    data = json.loads(profile_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Profile manifest must be a JSON object: {profile_path}")

    hooks_raw = data.get("hooks", {})
    if not isinstance(hooks_raw, dict):
        raise ValueError(f"Profile 'hooks' must be an object: {profile_path}")
    if "post_tool" in hooks_raw or "PostToolUse" in hooks_raw:
        raise ValueError(
            f"Profile {clean_name!r} forbids nagging post_tool hooks (P3 violation)"
        )
    unknown_hooks = set(hooks_raw) - {"pre_tool", "stop"}
    if unknown_hooks:
        raise ValueError(
            f"Profile {clean_name!r} declares unsupported hook keys: {sorted(unknown_hooks)}"
        )

    pre_tool = hooks_raw.get("pre_tool")
    stop_hook = hooks_raw.get("stop")
    hooks = HookSpec(
        pre_tool=str(pre_tool).strip() if pre_tool else None,
        stop=str(stop_hook).strip() if stop_hook else None,
    )

    subagents = tuple(_parse_subagent(item) for item in data.get("subagents", []))
    skills = tuple(str(s).strip() for s in data.get("skills", []) if str(s).strip())
    cli_tools = tuple(str(t).strip() for t in data.get("cli_tools", []) if str(t).strip())
    cli_cheatsheet = tuple(str(c).strip() for c in data.get("cli_cheatsheet", []) if str(c).strip())
    invariants = tuple(str(inv).strip() for inv in data.get("invariants", []) if str(inv).strip())

    return ProfileSpec(
        schema=str(data.get("schema", "")).strip(),
        name=str(data.get("name", "")).strip(),
        role=str(data.get("role", "")).strip(),
        summary=str(data.get("summary", "")).strip(),
        skills=skills,
        cli_tools=cli_tools,
        subagents=subagents,
        hooks=hooks,
        invariants=invariants,
        source_path=profile_path,
        cli_cheatsheet=cli_cheatsheet,
    )


def list_profiles(repo_root: Path | str | None = None) -> list[ProfileSpec]:
    """Return all profiles under profiles/*.json sorted by name."""
    root = find_repo_root(repo_root)
    profiles_dir = root / "profiles"
    specs = [
        load_profile(path.stem, repo_root=root)
        for path in sorted(profiles_dir.glob("*.json"))
    ]
    return sorted(specs, key=lambda spec: spec.name)


def validate_profile(profile: ProfileSpec, repo_root: Path | str | None = None) -> list[str]:
    """Validate structural, line-budget, and isolation invariants of a profile."""
    root = find_repo_root(repo_root)
    errors: list[str] = []

    if profile.schema != PROFILE_SCHEMA:
        errors.append(f"{profile.name}: expected schema {PROFILE_SCHEMA!r}, got {profile.schema!r}")
    if not profile.name:
        errors.append(f"{profile.source_path}: missing profile 'name'")
    if profile.role not in VALID_ROLES:
        errors.append(f"{profile.name}: invalid role {profile.role!r}")
    if not profile.summary:
        errors.append(f"{profile.name}: missing summary")
    if not (MIN_INVARIANTS <= len(profile.invariants) <= MAX_INVARIANTS):
        errors.append(
            f"{profile.name}: invariants count {len(profile.invariants)} must be between "
            f"{MIN_INVARIANTS} and {MAX_INVARIANTS}"
        )

    # Profile isolation rules
    if profile.role != "reviewer":
        for rel in profile.skills:
            if rel.startswith("rsi/"):
                errors.append(
                    f"{profile.name}: task-execution profile must not mount RSI skill {rel!r}"
                )
    else:
        if profile.subagents:
            errors.append(f"{profile.name}: reviewer profile must not declare subagents")
        for rel in profile.skills:
            if not rel.startswith("rsi/"):
                errors.append(
                    f"{profile.name}: reviewer profile may mount only rsi/* skills, found {rel!r}"
                )

    if profile.name == "lead-smdd":
        if profile.subagents:
            errors.append("lead-smdd must not declare subagents")
        if "md-subagent" in profile.cli_tools:
            errors.append("lead-smdd must not mount md-subagent")
        for rel in profile.skills:
            if rel.startswith(("orchestration/", "pillars/", "rsi/")):
                errors.append(f"lead-smdd must not mount non-meta skill {rel!r}")

    if profile.role == "subagent":
        if profile.subagents:
            errors.append(f"{profile.name}: subagent profile must not declare nested subagents")
        pillar_skills = [rel for rel in profile.skills if rel.startswith("pillars/")]
        disallowed = [
            rel for rel in profile.skills if not rel.startswith(("pillars/", "methods/"))
        ]
        if len(pillar_skills) != 1 or disallowed:
            errors.append(
                f"{profile.name}: subagent profile must mount exactly one pillars/* skill "
                f"and optional methods/* skills only"
            )

    if profile.subagents and profile.role != "lead":
        errors.append(f"{profile.name}: only lead profiles may declare subagents")

    seen_skill_names: set[str] = set()
    for rel in profile.skills:
        try:
            skill = load_skill(rel, repo_root=root)
        except (FileNotFoundError, ValueError) as exc:
            errors.append(f"{profile.name}: invalid skill {rel!r}: {exc}")
            continue
        if skill.line_count >= MAX_SKILL_LINES:
            errors.append(
                f"{profile.name}: skill {rel!r} has {skill.line_count} lines "
                f"(must be < {MAX_SKILL_LINES})"
            )
        if skill.name in seen_skill_names:
            errors.append(f"{profile.name}: duplicate skill name {skill.name!r}")
        seen_skill_names.add(skill.name)

    for sub in profile.subagents:
        try:
            sub_profile = load_profile(sub.profile, repo_root=root)
        except (FileNotFoundError, ValueError) as exc:
            errors.append(f"{profile.name}: subagent {sub.name!r} profile error: {exc}")
            continue
        if sub_profile.role != "subagent":
            errors.append(
                f"{profile.name}: subagent {sub.name!r} references non-subagent profile "
                f"{sub.profile!r} (role={sub_profile.role!r})"
            )

    return errors
