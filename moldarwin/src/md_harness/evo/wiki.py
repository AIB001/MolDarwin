"""Persistent intermediate domain physics layer (WikiSkill + Materials Memory -> physics_wiki.json).

Stores anti-generalized, boundary-heavy scientific memory between raw run episodes and
compiled playbook/SKILL.md instructions so playbook mutations never suffer optimization amnesia.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from md_harness.evo.playbook import DomainPlaybook

PHYSICS_WIKI_SCHEMA = "md-physics-wiki/1"
VALID_WIKI_CATEGORIES: tuple[str, ...] = (
    "conservation_redline",
    "tool_failure_regime",
    "falsified_boundary",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return slug[:48] or "entry"


def _tool_token_from_cmd(command: str) -> str:
    tokens = str(command or "").strip().split()
    if not tokens:
        return "cli"
    if tokens[0].startswith("md-") and len(tokens) > 1 and not tokens[1].startswith("-"):
        return f"{tokens[0]}_{tokens[1]}"
    return tokens[0]


@dataclass
class PhysicsWikiEntry:
    """Single boundary-heavy scientific physics memory entry."""

    entry_id: str
    category: str
    physical_premise: str
    failure_boundary: str
    counterexample_pattern: str
    compiled_guidance: str
    evidence_refs: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.entry_id = str(self.entry_id).strip()
        self.category = str(self.category).strip()
        self.physical_premise = str(self.physical_premise).strip()
        self.failure_boundary = str(self.failure_boundary).strip()
        self.counterexample_pattern = str(self.counterexample_pattern).strip()
        self.compiled_guidance = str(self.compiled_guidance).strip()
        self.evidence_refs = [
            str(ref).strip() for ref in (self.evidence_refs or []) if str(ref).strip()
        ]

        if not self.entry_id:
            raise ValueError("PhysicsWikiEntry requires non-empty 'entry_id'")
        if self.category not in VALID_WIKI_CATEGORIES:
            raise ValueError(
                f"Invalid PhysicsWikiEntry category {self.category!r}; "
                f"expected one of {VALID_WIKI_CATEGORIES}"
            )
        for field_name in (
            "physical_premise",
            "failure_boundary",
            "counterexample_pattern",
            "compiled_guidance",
        ):
            val = getattr(self, field_name)
            if not val:
                raise ValueError(
                    f"PhysicsWikiEntry {self.entry_id!r} requires non-empty {field_name!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "category": self.category,
            "physical_premise": self.physical_premise,
            "failure_boundary": self.failure_boundary,
            "counterexample_pattern": self.counterexample_pattern,
            "compiled_guidance": self.compiled_guidance,
            "evidence_refs": list(self.evidence_refs),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PhysicsWikiEntry:
        if not isinstance(data, Mapping):
            raise TypeError(f"PhysicsWikiEntry data must be a mapping, got {type(data).__name__}")
        return cls(
            entry_id=str(data.get("entry_id", "")),
            category=str(data.get("category", "")),
            physical_premise=str(data.get("physical_premise", "")),
            failure_boundary=str(data.get("failure_boundary", "")),
            counterexample_pattern=str(data.get("counterexample_pattern", "")),
            compiled_guidance=str(data.get("compiled_guidance", "")),
            evidence_refs=[str(x) for x in (data.get("evidence_refs") or [])],
        )


def _infer_pack_metadata(pack_dir: Path) -> tuple[str, str]:
    pack_id = pack_dir.name
    domain = ""
    for candidate_name in ("pack.json", "playbook.json"):
        meta_path = pack_dir / candidate_name
        if meta_path.is_file():
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(raw, Mapping):
                    pack_id = str(raw.get("pack_id") or pack_id).strip()
                    domain = str(raw.get("domain") or domain).strip()
                    break
            except Exception:
                continue
    return pack_id, domain


def _normalize_wiki_payload(
    raw: Mapping[str, Any],
    *,
    default_pack_id: str = "",
    default_domain: str = "",
) -> dict[str, Any]:
    schema = str(raw.get("schema") or PHYSICS_WIKI_SCHEMA).strip()
    if schema != PHYSICS_WIKI_SCHEMA:
        raise ValueError(
            f"Expected physics wiki schema {PHYSICS_WIKI_SCHEMA!r}, got {raw.get('schema')!r}"
        )
    raw_entries = raw.get("entries")
    if raw_entries is None:
        raw_entries = []
    if not isinstance(raw_entries, list):
        raise ValueError("physics_wiki.json 'entries' must be a list")

    seen_ids: set[str] = set()
    entries: list[dict[str, Any]] = []
    for item in raw_entries:
        parsed = PhysicsWikiEntry.from_dict(item)
        if parsed.entry_id in seen_ids:
            raise ValueError(f"Duplicate PhysicsWikiEntry entry_id {parsed.entry_id!r}")
        seen_ids.add(parsed.entry_id)
        entries.append(parsed.to_dict())

    pack_id = str(raw.get("pack_id") or default_pack_id).strip()
    domain = str(raw.get("domain") or default_domain).strip()
    out: dict[str, Any] = {
        "schema": PHYSICS_WIKI_SCHEMA,
        "pack_id": pack_id,
        "entries": entries,
    }
    if domain:
        out["domain"] = domain
    if raw.get("updated_utc"):
        out["updated_utc"] = str(raw["updated_utc"])
    return out


def load_physics_wiki(pack_dir: Path) -> dict[str, Any]:
    """Load and validate ``packs/<pack_id>/physics_wiki.json`` (initializes empty wiki if absent)."""
    pdir = Path(pack_dir).expanduser().resolve()
    if not pdir.exists():
        raise FileNotFoundError(f"Pack directory does not exist: {pdir}")
    wiki_path = pdir / "physics_wiki.json"
    default_pack_id, default_domain = _infer_pack_metadata(pdir)
    if not wiki_path.is_file():
        out: dict[str, Any] = {
            "schema": PHYSICS_WIKI_SCHEMA,
            "pack_id": default_pack_id,
            "updated_utc": _utc_now_iso(),
            "entries": [],
        }
        if default_domain:
            out["domain"] = default_domain
        return out

    raw = json.loads(wiki_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"physics_wiki.json at {wiki_path} must be a JSON object")
    return _normalize_wiki_payload(
        raw,
        default_pack_id=default_pack_id,
        default_domain=default_domain,
    )


def save_physics_wiki(wiki: dict[str, Any], pack_dir: Path) -> Path:
    """Validate and persist ``physics_wiki.json`` into ``pack_dir``."""
    pdir = Path(pack_dir).expanduser().resolve()
    pdir.mkdir(parents=True, exist_ok=True)
    default_pack_id, default_domain = _infer_pack_metadata(pdir)
    normalized = _normalize_wiki_payload(
        wiki,
        default_pack_id=default_pack_id,
        default_domain=default_domain,
    )
    normalized["updated_utc"] = _utc_now_iso()
    wiki.clear()
    wiki.update(normalized)

    wiki_path = pdir / "physics_wiki.json"
    wiki_path.write_text(
        json.dumps(normalized, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return wiki_path


def _synthesize_entry_from_finding_group(
    finding_type: str,
    subtype: str,
    group: list[Mapping[str, Any]],
    pack_id: str,
) -> PhysicsWikiEntry:
    evidence: list[str] = []
    for item in group:
        tid = str(item.get("task_id") or "").strip()
        if tid and tid not in evidence:
            evidence.append(tid)
    if not evidence:
        evidence = [f"reflection:{pack_id or 'pack'}"]

    sample = group[0]
    ft_upper = finding_type.upper()

    if ft_upper == "NEAR_MISS_BOUNDARY":
        step = str(sample.get("step") or subtype or "gate").strip()
        cond = sample.get("condition") if isinstance(sample.get("condition"), Mapping) else {}
        vals = [
            float(g["value"])
            for g in group
            if isinstance(g.get("value"), (int, float)) and not isinstance(g.get("value"), bool)
        ]
        gaps = [
            float(g["gap"])
            for g in group
            if isinstance(g.get("gap"), (int, float)) and not isinstance(g.get("gap"), bool)
        ]
        cond_desc = ", ".join(f"{k} {v}" for k, v in cond.items()) if cond else "strict threshold"
        val_str = f"{min(vals):.4f}..{max(vals):.4f}" if len(vals) > 1 else (f"{vals[0]:.4f}" if vals else "boundary")
        max_gap = max(gaps) if gaps else 0.04
        return PhysicsWikiEntry(
            entry_id=f"pw_boundary_{_slugify(step)}",
            category="falsified_boundary",
            physical_premise=(
                f"Discrete structural or property gate '{step}' evaluated under inequality ({cond_desc})."
            ),
            failure_boundary=(
                f"Candidate score sits within <= {max(max_gap, 1e-4):.4f} below or exactly on "
                f"strict inequality ({cond_desc}); observed values={val_str}."
            ),
            counterexample_pattern=(
                f"step='{step}' status='failed' with gap in [0.0, {max(max_gap, 0.04):.4f}] "
                f"(exact equality fails strict '>' gates)."
            ),
            compiled_guidance=(
                f"Require a safety headroom margin >= +0.05 above the '{step}' threshold before "
                "halting candidate refinement."
            ),
            evidence_refs=evidence,
        )

    if ft_upper == "OVER_TIGHT_LOW_RECALL":
        details = "; ".join(str(g.get("detail") or "") for g in group[:2] if g.get("detail"))
        return PhysicsWikiEntry(
            entry_id="pw_falsified_over_tight_recall_clip",
            category="falsified_boundary",
            physical_premise=(
                "2D/3D pharmacophore classification across multi-scaffold active series with bioisosteric variation."
            ),
            failure_boundary=(
                "Specificity >= 0.88 paired with active recall < 0.78 when local SMARTS or ring-size "
                f"qualifiers lock single protonation/ring states ({details or 'recall < 0.78'})."
            ),
            counterexample_pattern=(
                "specificity >= 0.88 and recall < 0.78 accompanied by missed bioisosteric active series."
            ),
            compiled_guidance=(
                "When inactive specificity >= 0.88 but active recall < 0.78, relax non-discriminating "
                "amine H-count and +/-1 linker bond qualifiers while keeping electronic exclusions intact."
            ),
            evidence_refs=evidence,
        )

    if ft_upper == "OVER_LOOSE_LOW_SPEC":
        details = "; ".join(str(g.get("detail") or "") for g in group[:2] if g.get("detail"))
        return PhysicsWikiEntry(
            entry_id="pw_falsified_over_loose_specificity_leak",
            category="falsified_boundary",
            physical_premise=(
                "Pharmacophore rule generalization across drug-like decoy and inactive chemical space."
            ),
            failure_boundary=(
                "Active recall >= 0.82 paired with specificity < 0.78 when generic aromatic/polar "
                f"motifs lack electronic or inter-feature distance exclusions ({details or 'specificity < 0.78'})."
            ),
            counterexample_pattern=(
                "recall >= 0.82 and specificity < 0.78 with elevated decoy false-positive rate (> 0.12)."
            ),
            compiled_guidance=(
                "Constrain decoy false-positive rate <= 0.11 by pairing conserved pharmacophore features "
                "with topological distance bounds and inactive-derived anti-motifs."
            ),
            evidence_refs=evidence,
        )

    if ft_upper == "ORACLE_OR_DELIVERABLE_STARVATION":
        details = "; ".join(str(g.get("detail") or "") for g in group[:2] if g.get("detail"))
        return PhysicsWikiEntry(
            entry_id="pw_redline_oracle_and_deliverable_budget",
            category="conservation_redline",
            physical_premise=(
                "Finite wall-clock and oracle budget allocation across local pre-screening, 3D physics "
                "verification, and final deliverable serialization."
            ),
            failure_boundary=(
                "Zero 3D structure verification calls (boltz == 0) or unserialized deliverable at budget "
                f"horizon ({details or 'boltz=0 or missing_deliverable'})."
            ),
            counterexample_pattern=(
                "status=='missing_deliverable' or boltz_calls==0 at episode termination."
            ),
            compiled_guidance=(
                "Bound local enumeration/pre-screening to <= 25s and reserve >= 1 sequential 3D "
                "verification call plus atomic deliverable write before 75% wall-clock consumption."
            ),
            evidence_refs=evidence,
        )

    raw_cat = str(sample.get("category") or "").strip()
    cat = raw_cat if raw_cat in VALID_WIKI_CATEGORIES else "falsified_boundary"
    detail = str(
        sample.get("detail")
        or sample.get("matched_text")
        or sample.get("step")
        or ft_upper
    ).strip()
    return PhysicsWikiEntry(
        entry_id=f"pw_auto_{_slugify(ft_upper)}_{_slugify(subtype)}" if subtype else f"pw_auto_{_slugify(ft_upper)}",
        category=cat,
        physical_premise=(
            f"Domain execution regime in {pack_id or 'active pack'} monitored by reflector rule '{ft_upper}'."
        ),
        failure_boundary=f"Trajectory violated diagnostic boundary '{ft_upper}': {detail[:180]}.",
        counterexample_pattern=f"finding.type == '{ft_upper}' ({detail[:140]})",
        compiled_guidance=(
            f"Verify local precondition gates covering '{ft_upper}' before advancing candidates to "
            "expensive oracle evaluation or final delivery."
        ),
        evidence_refs=evidence,
    )


def upsert_wiki_from_reflection(
    wiki: dict[str, Any],
    reflection_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Compile recurring trajectory failure findings & CLI friction into persistent ``physics_wiki.json``.

    Prevents optimization amnesia by deduplicating findings across runs by deterministic ``entry_id``
    and accumulating ``evidence_refs`` in-place before any playbook delta mutation occurs.
    """
    pack_id = str(reflection_report.get("pack_id") or wiki.get("pack_id") or "").strip()
    normalized = _normalize_wiki_payload(wiki, default_pack_id=pack_id)
    by_id: dict[str, PhysicsWikiEntry] = {
        raw_e["entry_id"]: PhysicsWikiEntry.from_dict(raw_e)
        for raw_e in normalized["entries"]
    }
    ordered_ids: list[str] = [raw_e["entry_id"] for raw_e in normalized["entries"]]

    def _merge_entry(candidate: PhysicsWikiEntry) -> None:
        if candidate.entry_id in by_id:
            existing = by_id[candidate.entry_id]
            merged_refs = list(dict.fromkeys(existing.evidence_refs + candidate.evidence_refs))
            existing.failure_boundary = candidate.failure_boundary or existing.failure_boundary
            existing.counterexample_pattern = (
                candidate.counterexample_pattern or existing.counterexample_pattern
            )
            existing.evidence_refs = merged_refs
        else:
            by_id[candidate.entry_id] = candidate
            ordered_ids.append(candidate.entry_id)

    # 1. Group structured causal findings from reflection_report["findings"]
    grouped_findings: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for item in reflection_report.get("findings") or ():
        if not isinstance(item, Mapping):
            continue
        ftype = str(item.get("type") or "").strip()
        if not ftype:
            continue
        subtype = str(item.get("step") or "").strip()
        grouped_findings[(ftype, subtype)].append(item)

    for (ftype, subtype), group in grouped_findings.items():
        _merge_entry(_synthesize_entry_from_finding_group(ftype, subtype, group, pack_id))

    # 2. Group CLI tool failure regimes from reflection_report["cli_errors"]
    grouped_cli: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for err in reflection_report.get("cli_errors") or ():
        if not isinstance(err, Mapping):
            continue
        cmd = str(err.get("command") or "").strip()
        tool_tok = _tool_token_from_cmd(cmd)
        grouped_cli[tool_tok].append(err)

    for tool_tok, errs in grouped_cli.items():
        ev_refs: list[str] = []
        for e in errs:
            tid = str(e.get("task_id") or "").strip()
            if tid and tid not in ev_refs:
                ev_refs.append(tid)
        if not ev_refs:
            ev_refs = [f"cli_friction:{pack_id or 'pack'}"]
        sample_err = errs[0]
        rc = sample_err.get("exit_code", 1)
        cmd_ex = str(sample_err.get("command") or tool_tok).strip()[:100]
        tail_ex = str(sample_err.get("tail") or "non-zero exit").strip()[:140]
        _merge_entry(
            PhysicsWikiEntry(
                entry_id=f"pw_tool_regime_{_slugify(tool_tok)}",
                category="tool_failure_regime",
                physical_premise=(
                    f"CLI invocation contract and argument parsing regime for '{tool_tok.replace('_', ' ')}'."
                ),
                failure_boundary=(
                    f"Non-zero exit (rc={rc}) triggered when invoking `{cmd_ex}` with unsupported flags "
                    f"or malformed input schema ({tail_ex})."
                ),
                counterexample_pattern=(
                    f"exit_code={rc} on `{tool_tok.replace('_', ' ')}` stderr/stdout tail: {tail_ex}"
                ),
                compiled_guidance=(
                    f"Match exact documented CLI flags for `{tool_tok.replace('_', ' ')}` (verify via `--help` "
                    "on first uncertainty rather than guessing flag aliases)."
                ),
                evidence_refs=ev_refs,
            )
        )

    # 3. Record retriever blind-spot regime if EvolveMem self-diagnosis detected unexplained failures
    diag = reflection_report.get("retriever_diagnosis")
    if isinstance(diag, Mapping) and diag.get("blind_spot_detected"):
        unexplained = [str(x) for x in (diag.get("unexplained_failures") or []) if str(x).strip()]
        raw_tokens = diag.get("recurring_tokens") or []
        tok_names = [
            str(t.get("token") if isinstance(t, Mapping) else t).strip()
            for t in raw_tokens[:4]
        ]
        tok_names = [t for t in tok_names if t]
        sig = ", ".join(tok_names) if tok_names else "unmatched_trace_failure"
        _merge_entry(
            PhysicsWikiEntry(
                entry_id=f"pw_blindspot_{_slugify(tok_names[0] if tok_names else 'unexplained')}",
                category="tool_failure_regime",
                physical_premise=(
                    f"Root-cause diagnostic observability across {pack_id or 'domain'} execution traces."
                ),
                failure_boundary=(
                    f"Failed episode trace matched zero active reflector rules while exhibiting recurring "
                    f"trace tokens: [{sig}]."
                ),
                counterexample_pattern=(
                    f"passed==False with findings_for_task==0 and trace signature [{sig}]."
                ),
                compiled_guidance=(
                    f"Promote diagnostic detector for [{sig}] into playbook.reflector_rules and pre-check "
                    "the corresponding failure mode locally."
                ),
                evidence_refs=unexplained or [f"blindspot:{pack_id or 'pack'}"],
            )
        )

    normalized["entries"] = [by_id[eid].to_dict() for eid in ordered_ids]
    normalized["updated_utc"] = _utc_now_iso()
    wiki.clear()
    wiki.update(normalized)
    return wiki


def validate_playbook_against_wiki(
    playbook: DomainPlaybook,
    wiki: Mapping[str, Any],
) -> list[str]:
    """Verify every ``knowledge_refs`` ID on a ``PlaybookBullet`` resolves to a valid ``entry_id``."""
    errors: list[str] = []
    try:
        normalized = _normalize_wiki_payload(wiki, default_pack_id=playbook.pack_id)
    except Exception as exc:
        return [f"Invalid physics_wiki.json payload: {exc}"]

    valid_ids = {entry["entry_id"] for entry in normalized["entries"]}
    for bullet in playbook.bullets:
        for ref_id in bullet.knowledge_refs:
            if ref_id not in valid_ids:
                errors.append(
                    f"Bullet {bullet.id!r} references unknown physics_wiki entry_id {ref_id!r} "
                    f"(available: {sorted(valid_ids)})"
                )
    return errors
