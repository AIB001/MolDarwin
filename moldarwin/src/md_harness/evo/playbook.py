"""ACE-inspired Atomic Delta Playbook + GEPA Crossover + VerMem Write-Gate + SKILL.md compiler."""

from __future__ import annotations

import hmac
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from md_harness.evo.pareto import load_archive
from md_harness.evo.wiki import load_physics_wiki, validate_playbook_against_wiki
from md_harness.ledger.models import canonical_json_bytes, sha256_bytes
from md_harness.rsi.ratchet import DECISION_SCHEMA, verify_decision_log

PLAYBOOK_SCHEMA = "md-pack-playbook/1"
VALID_PLAYBOOK_SCHEMAS = (PLAYBOOK_SCHEMA, "md-pack-playbook/2")
VALID_SECTIONS = ("workflow", "principle", "antipattern")
VALID_POOLS = ("exploitation", "exploration")

# Trust only these exact pre-admission release artifacts, never a mutable pack's
# self-declared baseline, generation name, or unsigned lineage verdict.
_RELEASE_SKILLS = frozenset({
    "06401ea8e10ee04c704dee10614229800e6872cf5f4ed246ae42b484ec8cdb76",
    "60d50c800ec857561db251908075391b31c95d52b7b411edccf5bd41f33ce596",
    "128b4c85f30944c602232c5d7e07278afd7da423467e88e5c0541a582beb54fd",
    "8bdb8a719d1396fb559b550948a1c78fdcb521e2a2e2d26001790646f393ca09",
    "bbba2793d6ec462e66ece2ac25516e91364c06939a0dddc79ca893980bc80887",
})

_TARGET_LEAKAGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsmdd_\d{3}_[A-Za-z0-9_]+\b", re.IGNORECASE),
    re.compile(
        r"\b(?:DHODH|CYP1B1|DHFR|CDK2|Cathepsin_K|BACE1|BRD4|EGFR|JAK2)_\d+\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b[1-9][A-Za-z0-9]{3}_\d+\b"),
    re.compile(r"\b[OPQ][0-9][A-Z0-9]{3}[0-9]_\d+\b"),
)


def _find_target_leakage_tokens(text: str) -> list[str]:
    found: list[str] = []
    for pattern in _TARGET_LEAKAGE_PATTERNS:
        for match in pattern.finditer(text):
            tok = match.group(0)
            if tok not in found:
                found.append(tok)
    return found


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _clone_probe(probe: dict[str, Any] | None) -> dict[str, Any] | None:
    if probe is None:
        return None
    return json.loads(json.dumps(probe))


def _evidence_refs(data: Mapping[str, Any]) -> list[str]:
    refs = data.get("evidence", [])
    if not isinstance(refs, list) or not all(isinstance(ref, str) and ref.strip() for ref in refs):
        raise ValueError("Bullet evidence must be a list of nonempty references")
    return list(dict.fromkeys(ref.strip() for ref in refs))


@dataclass
class PlaybookBullet:
    id: str
    section: str
    text: str
    helpful: int = 0
    harmful: int = 0
    evidence: list[str] = field(default_factory=list)
    pool: str = "exploitation"
    precondition: str = ""
    postcondition: str = ""
    coverage_probe: dict[str, Any] | None = None
    valid_for_models: list[str] = field(default_factory=list)
    knowledge_refs: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.section not in VALID_SECTIONS:
            raise ValueError(
                f"Invalid bullet section {self.section!r}; expected one of {VALID_SECTIONS}"
            )
        if self.pool not in VALID_POOLS:
            raise ValueError(
                f"Invalid bullet pool {self.pool!r}; expected one of {VALID_POOLS}"
            )

    @property
    def net_credit(self) -> int:
        return self.helpful - self.harmful

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "section": self.section,
            "text": self.text,
            "helpful": self.helpful,
            "harmful": self.harmful,
            "evidence": list(self.evidence),
            "pool": self.pool,
        }
        if self.precondition:
            out["precondition"] = self.precondition
        if self.postcondition:
            out["postcondition"] = self.postcondition
        if self.coverage_probe is not None:
            out["coverage_probe"] = _clone_probe(self.coverage_probe)
        if self.valid_for_models:
            out["valid_for_models"] = list(self.valid_for_models)
        if self.knowledge_refs:
            out["knowledge_refs"] = list(self.knowledge_refs)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlaybookBullet:
        sec = str(data.get("section", "principle"))
        if sec not in VALID_SECTIONS:
            raise ValueError(f"Invalid bullet section {sec!r}; expected one of {VALID_SECTIONS}")
        pool = str(data.get("pool", "exploitation") or "exploitation").strip()
        if pool not in VALID_POOLS:
            raise ValueError(f"Invalid bullet pool {pool!r}; expected one of {VALID_POOLS}")
        raw_probe = data.get("coverage_probe")
        if raw_probe is not None and not isinstance(raw_probe, dict):
            raise ValueError(f"Bullet {data.get('id')!r} coverage_probe must be a JSON object")
        for field_name in ("helpful", "harmful"):
            count = data.get(field_name, 0)
            if type(count) is not int or count < 0:
                raise ValueError("Playbook credit counts must be nonnegative integers")
        return cls(
            id=str(data["id"]).strip(),
            section=sec,
            text=str(data["text"]).strip(),
            helpful=data.get("helpful", 0),
            harmful=data.get("harmful", 0),
            evidence=_evidence_refs(data),
            pool=pool,
            precondition=str(data.get("precondition", "") or "").strip(),
            postcondition=str(data.get("postcondition", "") or "").strip(),
            coverage_probe=_clone_probe(raw_probe),
            valid_for_models=[
                str(x).strip() for x in (data.get("valid_for_models") or []) if str(x).strip()
            ],
            knowledge_refs=[
                str(x).strip() for x in (data.get("knowledge_refs") or []) if str(x).strip()
            ],
        )


@dataclass
class DomainPlaybook:
    pack_id: str
    domain: str
    variant_id: str
    description: str
    parent_ids: list[str] = field(default_factory=list)
    bullets: list[PlaybookBullet] = field(default_factory=list)
    schema: str = PLAYBOOK_SCHEMA
    reflector_rules: dict[str, Any] = field(default_factory=dict)
    fitness_spec: dict[str, Any] = field(default_factory=dict)

    def by_id(self) -> dict[str, PlaybookBullet]:
        return {b.id: b for b in self.bullets}

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema": self.schema,
            "pack_id": self.pack_id,
            "domain": self.domain,
            "variant_id": self.variant_id,
            "description": self.description,
            "parent_ids": list(self.parent_ids),
            "bullets": [b.to_dict() for b in self.bullets],
        }
        if self.reflector_rules:
            out["reflector_rules"] = json.loads(json.dumps(self.reflector_rules))
        if self.fitness_spec:
            out["fitness_spec"] = json.loads(json.dumps(self.fitness_spec))
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DomainPlaybook:
        schema = str(data.get("schema", ""))
        if schema not in VALID_PLAYBOOK_SCHEMAS:
            raise ValueError(
                f"Expected schema in {VALID_PLAYBOOK_SCHEMAS!r}, got {data.get('schema')!r}"
            )
        return cls(
            pack_id=str(data["pack_id"]).strip(),
            domain=str(data["domain"]).strip(),
            variant_id=str(data["variant_id"]).strip(),
            description=str(data["description"]).strip(),
            parent_ids=[str(x) for x in (data.get("parent_ids") or [])],
            bullets=[PlaybookBullet.from_dict(b) for b in (data.get("bullets") or [])],
            schema=schema,
            reflector_rules=dict(data.get("reflector_rules") or {}),
            fitness_spec=dict(data.get("fitness_spec") or {}),
        )


def load_playbook(pack_dir: Path) -> DomainPlaybook:
    pb_path = pack_dir / "playbook.json"
    if not pb_path.is_file():
        raise FileNotFoundError(f"Missing playbook.json at {pb_path}")
    return DomainPlaybook.from_dict(json.loads(pb_path.read_text(encoding="utf-8")))


def save_playbook(playbook: DomainPlaybook, pack_dir: Path) -> Path:
    pb_path = pack_dir / "playbook.json"
    pb_path.write_text(
        json.dumps(playbook.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return pb_path


def apply_delta_ops(
    playbook: DomainPlaybook,
    ops: list[dict[str, Any]],
    *,
    new_variant_id: str | None = None,
    max_edits: int | None = None,
) -> tuple[DomainPlaybook, list[dict[str, Any]]]:
    """Apply bounded atomic ACE delta operations (ADD/PATCH/PRUNE/CREDIT) without full rewrite."""
    structural_ops = [op for op in ops if str(op.get("op", "")).upper() in ("ADD", "PATCH", "PRUNE")]
    if max_edits is not None and len(structural_ops) > max_edits:
        raise ValueError(
            f"Delta proposes {len(structural_ops)} structural edits, exceeding SkillAdam "
            f"volatility-damped edit budget max_edits={max_edits}."
        )

    bullets = [PlaybookBullet.from_dict(b.to_dict()) for b in playbook.bullets]
    idx_map = {b.id: i for i, b in enumerate(bullets)}
    applied: list[dict[str, Any]] = []

    for op_spec in ops:
        kind = str(op_spec.get("op", "")).upper()
        bid = str(op_spec.get("id", "")).strip()
        if not bid:
            raise ValueError(f"Delta op missing 'id': {op_spec}")

        if kind == "ADD":
            if bid in idx_map:
                raise ValueError(f"Cannot ADD duplicate bullet id {bid!r}")
            raw_probe = op_spec.get("coverage_probe")
            if raw_probe is not None and not isinstance(raw_probe, dict):
                raise ValueError(f"ADD op {bid!r} coverage_probe must be a dict")
            new_b = PlaybookBullet(
                id=bid,
                section=str(op_spec.get("section", "principle")),
                text=str(op_spec["text"]).strip(),
                evidence=_evidence_refs(op_spec),
                pool=str(op_spec.get("pool", "exploitation") or "exploitation").strip(),
                precondition=str(op_spec.get("precondition", "") or "").strip(),
                postcondition=str(op_spec.get("postcondition", "") or "").strip(),
                coverage_probe=_clone_probe(raw_probe),
                valid_for_models=[
                    str(x).strip()
                    for x in (op_spec.get("valid_for_models") or [])
                    if str(x).strip()
                ],
                knowledge_refs=[
                    str(x).strip()
                    for x in (op_spec.get("knowledge_refs") or [])
                    if str(x).strip()
                ],
            )
            bullets.append(new_b)
            idx_map[bid] = len(bullets) - 1
            applied.append({"op": "ADD", "id": bid, "section": new_b.section, "pool": new_b.pool})
        elif kind == "PATCH":
            if bid not in idx_map:
                raise ValueError(f"Cannot PATCH unknown bullet id {bid!r}")
            target_b = bullets[idx_map[bid]]
            original = target_b.to_dict()
            old_text = target_b.text
            if "text" in op_spec and op_spec["text"] is not None:
                target_b.text = str(op_spec["text"]).strip()
            if "section" in op_spec and op_spec["section"] is not None:
                sec = str(op_spec["section"]).strip()
                if sec not in VALID_SECTIONS:
                    raise ValueError(f"Invalid bullet section {sec!r}; expected one of {VALID_SECTIONS}")
                target_b.section = sec
            if "pool" in op_spec and op_spec["pool"] is not None:
                pool = str(op_spec["pool"]).strip()
                if pool not in VALID_POOLS:
                    raise ValueError(f"Invalid bullet pool {pool!r}; expected one of {VALID_POOLS}")
                target_b.pool = pool
            if "precondition" in op_spec:
                target_b.precondition = str(op_spec["precondition"] or "").strip()
            if "postcondition" in op_spec:
                target_b.postcondition = str(op_spec["postcondition"] or "").strip()
            if "coverage_probe" in op_spec:
                raw_probe = op_spec["coverage_probe"]
                if raw_probe is not None and not isinstance(raw_probe, dict):
                    raise ValueError(f"PATCH op {bid!r} coverage_probe must be a dict or None")
                target_b.coverage_probe = _clone_probe(raw_probe)
            if "valid_for_models" in op_spec:
                target_b.valid_for_models = [
                    str(x).strip()
                    for x in (op_spec.get("valid_for_models") or [])
                    if str(x).strip()
                ]
            if "knowledge_refs" in op_spec:
                target_b.knowledge_refs = [
                    str(x).strip()
                    for x in (op_spec.get("knowledge_refs") or [])
                    if str(x).strip()
                ]
            # Moving pools preserves support; changing the rule invalidates its old observations.
            if target_b.to_dict() != {**original, "pool": target_b.pool}:
                target_b.helpful = target_b.harmful = 0
                target_b.evidence.clear()
            for ev in _evidence_refs(op_spec):
                if ev not in target_b.evidence:
                    target_b.evidence.append(ev)
            applied.append(
                {
                    "op": "PATCH",
                    "id": bid,
                    "old_len": len(old_text),
                    "new_len": len(target_b.text),
                    "pool": target_b.pool,
                }
            )
        elif kind == "PRUNE":
            if bid not in idx_map:
                raise ValueError(f"Cannot PRUNE unknown bullet id {bid!r}")
            removed = bullets.pop(idx_map[bid])
            idx_map = {b.id: i for i, b in enumerate(bullets)}
            applied.append(
                {
                    "op": "PRUNE",
                    "id": bid,
                    "reason": str(op_spec.get("reason", "")),
                    "removed_text": removed.text,
                }
            )
        elif kind == "CREDIT":
            if bid not in idx_map:
                raise ValueError(f"Cannot CREDIT unknown bullet id {bid!r}")
            b = bullets[idx_map[bid]]
            helpful, harmful = op_spec.get("helpful_delta", 0), op_spec.get("harmful_delta", 0)
            if any(type(count) is not int or count < 0 for count in (helpful, harmful)):
                raise ValueError("Credit increments must be nonnegative integers")
            b.helpful += helpful
            b.harmful += harmful
            for ev in _evidence_refs(op_spec):
                if ev not in b.evidence:
                    b.evidence.append(ev)
            applied.append({"op": "CREDIT", "id": bid, "helpful": b.helpful, "harmful": b.harmful})
        else:
            raise ValueError(
                f"Unsupported delta op {kind!r}; expected ADD, PATCH, PRUNE, or CREDIT."
            )

    out = DomainPlaybook(
        pack_id=playbook.pack_id,
        domain=playbook.domain,
        variant_id=new_variant_id or playbook.variant_id,
        description=playbook.description,
        parent_ids=[playbook.variant_id] if new_variant_id else list(playbook.parent_ids),
        bullets=bullets,
        schema=playbook.schema,
        reflector_rules=json.loads(json.dumps(playbook.reflector_rules)),
        fitness_spec=json.loads(json.dumps(playbook.fitness_spec)),
    )
    return out, applied


def verify_playbook_delta(
    playbook: DomainPlaybook,
    ops: list[dict[str, Any]],
    *,
    forbidden_terms: Sequence[str] = (),
    max_skill_lines: int = 60,
    wiki: Mapping[str, Any] | None = None,
    pack_dir: str | Path | None = None,
) -> dict[str, Any]:
    """VerMem pre-write gate: validate delta ops before mutating or compiling a playbook."""
    violations: list[dict[str, Any]] = []
    warnings: list[str] = []

    resolved_wiki: Mapping[str, Any] | None = wiki
    if resolved_wiki is None and pack_dir is not None:
        pdir = Path(pack_dir).expanduser().resolve()
        if (pdir / "physics_wiki.json").is_file():
            try:
                resolved_wiki = load_physics_wiki(pdir)
            except Exception as exc:
                violations.append(
                    {
                        "code": "INVALID_PHYSICS_WIKI",
                        "detail": f"Failed to load physics_wiki.json at {pdir}: {exc}",
                    }
                )

    # 1. Check duplicate IDs in existing playbook
    seen_existing: set[str] = set()
    for b in playbook.bullets:
        if b.id in seen_existing:
            violations.append(
                {
                    "code": "DUPLICATE_BULLET_ID",
                    "bullet_id": b.id,
                    "detail": f"Existing playbook contains duplicate bullet id {b.id!r}",
                }
            )
        seen_existing.add(b.id)

    # 2. Static validation of ops & duplicate ID checks
    sim_ids: set[str] = set(seen_existing)
    op_errors = False
    for idx, op_spec in enumerate(ops):
        if not isinstance(op_spec, dict):
            violations.append(
                {
                    "code": "INVALID_OP",
                    "detail": f"ops[{idx}] must be a dict, got {type(op_spec).__name__}",
                }
            )
            op_errors = True
            continue
        kind = str(op_spec.get("op", "")).upper()
        bid = str(op_spec.get("id", "")).strip()
        if not bid:
            violations.append(
                {"code": "INVALID_OP", "detail": f"ops[{idx}] is missing required 'id'"}
            )
            op_errors = True
            continue

        if kind == "ADD":
            if bid in sim_ids:
                violations.append(
                    {
                        "code": "DUPLICATE_BULLET_ID",
                        "bullet_id": bid,
                        "detail": f"ops[{idx}] attempts to ADD duplicate bullet id {bid!r}",
                    }
                )
                op_errors = True
            sec = str(op_spec.get("section", "principle"))
            if sec not in VALID_SECTIONS:
                violations.append(
                    {
                        "code": "INVALID_SECTION",
                        "bullet_id": bid,
                        "detail": f"ops[{idx}] invalid section {sec!r}",
                    }
                )
                op_errors = True
            pool = str(op_spec.get("pool", "exploitation") or "exploitation").strip()
            if pool not in VALID_POOLS:
                violations.append(
                    {
                        "code": "INVALID_POOL",
                        "bullet_id": bid,
                        "detail": f"ops[{idx}] invalid pool {pool!r}",
                    }
                )
                op_errors = True
            if not str(op_spec.get("text", "")).strip():
                violations.append(
                    {
                        "code": "EMPTY_TEXT",
                        "bullet_id": bid,
                        "detail": f"ops[{idx}] ADD requires non-empty 'text'",
                    }
                )
                op_errors = True
            sim_ids.add(bid)
        elif kind in ("PATCH", "PRUNE", "CREDIT"):
            if bid not in sim_ids:
                violations.append(
                    {
                        "code": "UNKNOWN_BULLET_ID",
                        "bullet_id": bid,
                        "detail": f"ops[{idx}] {kind} targets unknown bullet id {bid!r}",
                    }
                )
                op_errors = True
            if kind == "PATCH":
                if "section" in op_spec and str(op_spec["section"]).strip() not in VALID_SECTIONS:
                    violations.append(
                        {
                            "code": "INVALID_SECTION",
                            "bullet_id": bid,
                            "detail": f"ops[{idx}] invalid section {op_spec['section']!r}",
                        }
                    )
                    op_errors = True
                if "pool" in op_spec and str(op_spec["pool"]).strip() not in VALID_POOLS:
                    violations.append(
                        {
                            "code": "INVALID_POOL",
                            "bullet_id": bid,
                            "detail": f"ops[{idx}] invalid pool {op_spec['pool']!r}",
                        }
                    )
                    op_errors = True
            if kind == "PRUNE":
                sim_ids.discard(bid)
        else:
            violations.append(
                {
                    "code": "INVALID_OP",
                    "bullet_id": bid,
                    "detail": f"ops[{idx}] unsupported op {kind!r}",
                }
            )
            op_errors = True

    # 3. Dry-run apply when structural ops are valid
    candidate: DomainPlaybook | None = None
    skill_text = ""
    skill_lines = 0
    if not op_errors:
        try:
            candidate, _ = apply_delta_ops(playbook, ops)
            skill_text = _render_skill_preview(candidate)
            skill_lines = len(skill_text.splitlines())
        except Exception as exc:
            violations.append({"code": "APPLY_ERROR", "detail": str(exc)})

    # 4. Forbidden benchmark terms check (on candidate bullets + rendered skill + raw ops)
    norm_forbidden = [str(t).strip() for t in forbidden_terms if str(t).strip()]
    if norm_forbidden:
        if candidate is not None:
            for b in candidate.bullets:
                haystack = " ".join([b.text, b.precondition, b.postcondition]).lower()
                for term in norm_forbidden:
                    if term.lower() in haystack:
                        violations.append(
                            {
                                "code": "FORBIDDEN_TERM",
                                "bullet_id": b.id,
                                "term": term,
                                "detail": f"Bullet {b.id!r} contains forbidden term {term!r}",
                            }
                        )
            skill_lower = skill_text.lower()
            for term in norm_forbidden:
                if term.lower() in skill_lower and not any(
                    v.get("code") == "FORBIDDEN_TERM" and v.get("term") == term for v in violations
                ):
                    violations.append(
                        {
                            "code": "FORBIDDEN_TERM",
                            "term": term,
                            "detail": f"Compiled SKILL.md contains forbidden term {term!r}",
                        }
                    )
        else:
            for idx, op_spec in enumerate(ops):
                if not isinstance(op_spec, dict):
                    continue
                haystack = " ".join(
                    str(op_spec.get(k, "") or "") for k in ("text", "precondition", "postcondition")
                ).lower()
                for term in norm_forbidden:
                    if term.lower() in haystack:
                        violations.append(
                            {
                                "code": "FORBIDDEN_TERM",
                                "bullet_id": str(op_spec.get("id", "")),
                                "term": term,
                                "detail": f"ops[{idx}] contains forbidden term {term!r}",
                            }
                        )

    # 4b. Target-leakage pattern check (reject benchmark/target-instance IDs in compiled instructions)
    if candidate is not None:
        for leak_tok in _find_target_leakage_tokens(candidate.description):
            violations.append(
                {
                    "code": "TARGET_LEAKAGE",
                    "token": leak_tok,
                    "detail": f"Playbook description contains target-leakage token {leak_tok!r}",
                }
            )
        for b in candidate.bullets:
            haystack = " ".join([b.text, b.precondition, b.postcondition])
            for leak_tok in _find_target_leakage_tokens(haystack):
                violations.append(
                    {
                        "code": "TARGET_LEAKAGE",
                        "bullet_id": b.id,
                        "token": leak_tok,
                        "detail": f"Bullet {b.id!r} contains target-leakage token {leak_tok!r}",
                    }
                )
    else:
        for idx, op_spec in enumerate(ops):
            if not isinstance(op_spec, dict):
                continue
            haystack = " ".join(
                str(op_spec.get(k, "") or "") for k in ("text", "precondition", "postcondition")
            )
            for leak_tok in _find_target_leakage_tokens(haystack):
                violations.append(
                    {
                        "code": "TARGET_LEAKAGE",
                        "bullet_id": str(op_spec.get("id", "")),
                        "token": leak_tok,
                        "detail": f"ops[{idx}] contains target-leakage token {leak_tok!r}",
                    }
                )

    # 4c. Physics Wiki knowledge_refs linkage check (when wiki or pack_dir is supplied)
    if resolved_wiki is not None:
        if candidate is not None:
            wiki_errors = validate_playbook_against_wiki(candidate, resolved_wiki)
            valid_wiki_ids = {
                str(e.get("entry_id", "")).strip()
                for e in (resolved_wiki.get("entries") or [])
                if isinstance(e, Mapping)
            }
            if wiki_errors and not any(b.knowledge_refs for b in candidate.bullets):
                for werr in wiki_errors:
                    violations.append({"code": "INVALID_PHYSICS_WIKI", "detail": werr})
            else:
                for b in candidate.bullets:
                    for ref_id in b.knowledge_refs:
                        if ref_id not in valid_wiki_ids:
                            violations.append(
                                {
                                    "code": "UNKNOWN_KNOWLEDGE_REF",
                                    "bullet_id": b.id,
                                    "knowledge_ref": ref_id,
                                    "detail": (
                                        f"Bullet {b.id!r} references unknown physics_wiki "
                                        f"entry_id {ref_id!r}"
                                    ),
                                }
                            )
        else:
            valid_wiki_ids = {
                str(e.get("entry_id", "")).strip()
                for e in (resolved_wiki.get("entries") or [])
                if isinstance(e, Mapping)
            }
            for idx, op_spec in enumerate(ops):
                if not isinstance(op_spec, dict):
                    continue
                for ref_id in op_spec.get("knowledge_refs") or ():
                    ref_s = str(ref_id).strip()
                    if ref_s and ref_s not in valid_wiki_ids:
                        violations.append(
                            {
                                "code": "UNKNOWN_KNOWLEDGE_REF",
                                "bullet_id": str(op_spec.get("id", "")),
                                "knowledge_ref": ref_s,
                                "detail": (
                                    f"ops[{idx}] references unknown physics_wiki "
                                    f"entry_id {ref_s!r}"
                                ),
                            }
                        )

    # 5. Contradiction check (identical normalized text across workflow/principle vs antipattern)
    if candidate is not None:
        wf_texts: dict[str, str] = {}
        pr_texts: dict[str, str] = {}
        ap_texts: dict[str, str] = {}
        same_sec_seen: dict[tuple[str, str], str] = {}

        for b in candidate.bullets:
            norm = _normalize_text(b.text)
            if not norm:
                continue
            key = (b.section, norm)
            if key in same_sec_seen:
                warnings.append(
                    f"Duplicate text in section {b.section!r}: {same_sec_seen[key]!r} and {b.id!r}"
                )
            else:
                same_sec_seen[key] = b.id

            if b.section == "workflow":
                wf_texts[norm] = b.id
            elif b.section == "principle":
                pr_texts[norm] = b.id
            elif b.section == "antipattern":
                ap_texts[norm] = b.id

        for norm, wf_id in wf_texts.items():
            if norm in ap_texts:
                ap_id = ap_texts[norm]
                violations.append(
                    {
                        "code": "CONTRADICTORY_BULLETS",
                        "bullet_id": wf_id,
                        "conflict_id": ap_id,
                        "detail": (
                            f"Contradictory identical text between workflow {wf_id!r} "
                            f"and antipattern {ap_id!r}"
                        ),
                    }
                )
        for norm, pr_id in pr_texts.items():
            if norm in ap_texts:
                ap_id = ap_texts[norm]
                violations.append(
                    {
                        "code": "CONTRADICTORY_BULLETS",
                        "bullet_id": pr_id,
                        "conflict_id": ap_id,
                        "detail": (
                            f"Contradictory identical text between principle {pr_id!r} "
                            f"and antipattern {ap_id!r}"
                        ),
                    }
                )

        # 6. Compiled SKILL.md line budget check
        if skill_lines > max_skill_lines:
            violations.append(
                {
                    "code": "SKILL_LINE_BUDGET_EXCEEDED",
                    "detail": (
                        f"Compiled SKILL.md has {skill_lines} lines, exceeding "
                        f"max_skill_lines={max_skill_lines}"
                    ),
                }
            )

    exploitation_count = (
        sum(1 for b in candidate.bullets if b.pool == "exploitation")
        if candidate is not None
        else sum(1 for b in playbook.bullets if b.pool == "exploitation")
    )
    exploration_count = (
        sum(1 for b in candidate.bullets if b.pool == "exploration")
        if candidate is not None
        else sum(1 for b in playbook.bullets if b.pool == "exploration")
    )

    return {
        "ok": len(violations) == 0,
        "schema": "md-evo-delta-verify/1",
        "pack_id": playbook.pack_id,
        "ops_count": len(ops),
        "skill_lines": skill_lines,
        "max_skill_lines": max_skill_lines,
        "exploitation_bullets": exploitation_count,
        "exploration_bullets": exploration_count,
        "errors": [v["detail"] for v in violations],
        "violations": violations,
        "warnings": warnings,
    }


def crossover_playbooks(
    parent_a: DomainPlaybook,
    parent_b: DomainPlaybook,
    *,
    new_variant_id: str,
    overrides: dict[str, str] | None = None,
) -> tuple[DomainPlaybook, dict[str, Any]]:
    """GEPA Pareto crossover: merge complementary high-credit bullets from two Pareto parents."""
    if parent_a.pack_id != parent_b.pack_id:
        raise ValueError(f"Cross-pack crossover forbidden: {parent_a.pack_id} vs {parent_b.pack_id}")

    map_a = parent_a.by_id()
    map_b = parent_b.by_id()
    ordered_ids = list(dict.fromkeys([b.id for b in parent_a.bullets] + [b.id for b in parent_b.bullets]))
    merged: list[PlaybookBullet] = []
    conflicts: list[dict[str, Any]] = []
    ov = overrides or {}

    for bid in ordered_ids:
        ba = map_a.get(bid)
        bb = map_b.get(bid)
        if ba is not None and bb is None:
            if ba.net_credit >= 0 or ba.section == "workflow":
                merged.append(PlaybookBullet.from_dict(ba.to_dict()))
        elif bb is not None and ba is None:
            if bb.net_credit >= 0 or bb.section == "workflow":
                merged.append(PlaybookBullet.from_dict(bb.to_dict()))
        elif ba is not None and bb is not None:
            # Evidence and harm counts belong to one exact rule, not a synthetic
            # combination of one parent's best credit and the other's least harm.
            chosen = ba if ba.net_credit >= bb.net_credit else bb
            child_bullet = PlaybookBullet.from_dict(chosen.to_dict())
            if ba.text != bb.text:
                source = parent_a.variant_id if chosen is ba else parent_b.variant_id
                if bid in ov:
                    source = "curator_override"
                    child_bullet.text = ov[bid].strip()
                    if child_bullet.text != chosen.text:
                        child_bullet.pool = "exploration"
                        child_bullet.helpful = child_bullet.harmful = 0
                        child_bullet.evidence.clear()
                conflicts.append(
                    {
                        "id": bid,
                        "parent_a_text": ba.text,
                        "parent_b_text": bb.text,
                        "chosen_source": source,
                        "chosen_text": child_bullet.text,
                    }
                )
            merged.append(child_bullet)

    child = DomainPlaybook(
        pack_id=parent_a.pack_id,
        domain=parent_a.domain,
        variant_id=new_variant_id,
        description=parent_a.description,
        parent_ids=[parent_a.variant_id, parent_b.variant_id],
        bullets=merged,
        schema=parent_a.schema,
        reflector_rules=json.loads(
            json.dumps(parent_a.reflector_rules or parent_b.reflector_rules)
        ),
        fitness_spec=json.loads(
            json.dumps(parent_a.fitness_spec or parent_b.fitness_spec)
        ),
    )
    report = {
        "parent_a": parent_a.variant_id,
        "parent_b": parent_b.variant_id,
        "child": new_variant_id,
        "bullet_count": len(merged),
        "conflicts_resolved": conflicts,
    }
    return child, report


def _wiki_tag(bullet: PlaybookBullet) -> str:
    if not bullet.knowledge_refs:
        return ""
    return f" `[wiki:{','.join(bullet.knowledge_refs)}]`"


def _render_skill_preview(playbook: DomainPlaybook) -> str:
    """Deterministically compile exploitation-pool Playbook bullets into a concise SKILL.md."""
    prod_bullets = [b for b in playbook.bullets if b.pool == "exploitation"]
    wf = [b for b in prod_bullets if b.section == "workflow"]
    pr = [b for b in prod_bullets if b.section == "principle"]
    ap = [b for b in prod_bullets if b.section == "antipattern"]
    contracts = [b for b in prod_bullets if b.precondition or b.postcondition]

    lines: list[str] = [
        "---",
        f"name: {playbook.pack_id}",
        f"description: {playbook.description}",
        "---",
        "",
        f"# Domain Pack: `{playbook.pack_id}` (`{playbook.variant_id}`)",
        "",
        "## 1. Exact Instrument Workflow",
    ]
    for idx, b in enumerate(wf, start=1):
        lines.append(f"{idx}. {b.text} `[id:{b.id}]`{_wiki_tag(b)}")

    lines.append("")
    lines.append(f"## 2. Evolved Domain Principles (`{playbook.variant_id}`)")
    for b in pr:
        credit = f" `(+{b.helpful}/-{b.harmful})`" if (b.helpful or b.harmful) else ""
        lines.append(f"- {b.text} `[id:{b.id}]{credit}`{_wiki_tag(b)}")

    lines.append("")
    lines.append("## 3. Falsified Anti-Patterns (Pruned by Evo)")
    for b in ap:
        lines.append(f"- {b.text} `[id:{b.id}]`{_wiki_tag(b)}")

    if contracts:
        lines.append("")
        lines.append("## 4. Falsifiable Domain Contracts")
        for b in contracts:
            pre = b.precondition or "step active"
            post = b.postcondition or "contract holds"
            lines.append(f"- `{b.id}`: **When** {pre} -> **Verify** {post}{_wiki_tag(b)}")

    return "\n".join(lines) + "\n"


def render_skill_from_playbook(playbook: DomainPlaybook) -> str:
    """Render supported rules. Publishing the result additionally requires admission."""
    for b in playbook.bullets:
        if b.pool == "exploitation" and (
            type(b.helpful) is not int or type(b.harmful) is not int
            or b.harmful < 0 or b.helpful <= b.harmful or not _evidence_refs(b.to_dict())
        ):
            raise ValueError(f"Production bullet {b.id!r} requires positive net credit and evidence")
    return _render_skill_preview(playbook)


def playbook_proposal_id(playbook: DomainPlaybook, pack_dir: Path) -> str:
    """Use this exact identifier as md-rsi record-decision --proposal-id."""
    skill = pack_dir / "SKILL.md"
    proposal = {
        "schema": "md-playbook-mutation/1",
        "base_skill_sha256": sha256_bytes(skill.read_bytes()) if skill.is_file() else None,
        "candidate": playbook.to_dict(),
        "skill_sha256": sha256_bytes(_render_skill_preview(playbook).encode()),
    }
    return "playbook:" + sha256_bytes(canonical_json_bytes(proposal))


def _signing_key() -> str:
    key = os.environ.get("MD_RSI_SIGNING_KEY")
    if not key or not key.strip():
        raise ValueError("MD_RSI_SIGNING_KEY is required to verify playbook admission")
    return key


def _release_signature(release: dict[str, str]) -> str:
    return hmac.digest(_signing_key().encode(), canonical_json_bytes(release), "sha256").hex()


def _antipatterns(playbook: DomainPlaybook) -> list[str]:
    return [b.text for b in playbook.bullets if b.section == "antipattern" and b.pool == "exploitation"][:3]


def _admission_record(path: Path, proposal_id: str) -> dict[str, Any]:
    """Read only authenticated decisions; never forward evaluator details to reflection or CLI."""
    key = _signing_key()
    try:
        data = path.read_bytes()
        check = verify_decision_log(path, signing_key=key)
        if not check["ok"] or path.read_bytes() != data:
            raise ValueError
        records = [json.loads(line) for line in data.splitlines() if line.strip()]
        record = next(r for r in reversed(records) if r.get("proposal_id") == proposal_id)
        comparison = record["comparison"]
        evidence = record["verification_evidence"]
        tasks = comparison["common_task_ids"]
        if (
            record["schema"] != DECISION_SCHEMA or record["signature_alg"] != "hmac-sha256"
            or record["track"] != "conditional_skill" or record["decision"] != "admit"
            or record["claims_verified"] is not True or not record["reviewer"].strip()
            or not isinstance(evidence, list) or not evidence
            or sha256_bytes("\n".join(evidence).encode()) != record["evidence_sha256"]
            or not isinstance(tasks, list) or not tasks or len(set(tasks)) != comparison["n_common"]
            or comparison.get("pairing_errors") or comparison["net_gain"] < 0
            or any(comparison[f"{side}_{kind}_task_ids"] for side in ("baseline", "candidate")
                   for kind in ("only", "duplicate"))
        ):
            raise ValueError
        pairs = comparison.get("screen_pairs", {})
        if pairs and (set(pairs) != set(tasks) or any(
            pair["protocol"]["split"] != "held_out" for pair in pairs.values()
        )):
            raise ValueError
        for role in ("baseline", "candidate"):
            refs = {ref for ref in evidence if re.fullmatch(rf"{role}:[0-9a-f]{{64}}", ref)}
            if not refs or (pairs and refs != {
                f"{role}:{p[role]['grade_receipt_sha256']}" for p in pairs.values()
            }):
                raise ValueError
    except (OSError, ValueError, TypeError, KeyError, AttributeError, StopIteration):
        raise ValueError("Expected a signed held-out conditional_skill admit for this exact mutation") from None
    return record


def _check_support(
    playbook: DomainPlaybook, base: DomainPlaybook | None, pack_dir: Path, comparison: dict[str, Any],
) -> None:
    """Resolve new rules' supporting references against successful development observations."""
    incumbent = base.by_id() if base is not None else {}
    archive = load_archive(pack_dir, playbook.pack_id)
    support: set[str] = set()
    held_out = set(comparison["common_task_ids"])
    for variant in archive["variants"]:
        for tid, fitness in variant["task_fitness"].items():
            if tid in held_out:
                raise ValueError("Admission and development evidence must be disjoint")
            if fitness["passed"] != 1:
                continue
            review = variant.get("screen_reviews", {}).get(tid)
            if review is not None:
                if review.get("split") != "dev" or not review.get("passed") or not comparison.get("screen_pairs"):
                    continue
                support.add(review["grade_receipt_sha256"])
            support.add(tid)
    for bullet in playbook.bullets:
        if bullet.pool != "exploitation" or incumbent.get(bullet.id) == bullet:
            continue
        if not support.intersection(bullet.evidence):
            raise ValueError(f"Production bullet {bullet.id!r} needs a passing development evidence reference")


def verified_pack_skill(pack_dir: Path, manifest: dict[str, Any]) -> str:
    """Check the exact production bytes, including the guardrail exported to AGENTS.md."""
    if not isinstance(manifest.get("generation"), str) or not manifest["generation"].strip():
        raise ValueError("Production playbooks require a pack generation")
    pb = load_playbook(pack_dir)
    text = render_skill_from_playbook(replace(pb, variant_id=manifest["generation"]))
    if (
        pb.pack_id != manifest.get("pack_id") or text.encode() != (pack_dir / "SKILL.md").read_bytes()
        or _antipatterns(pb) != manifest.get("pruned_antipatterns", [])
    ):
        raise ValueError("Production skill or guardrail does not match the playbook")
    digest = sha256_bytes(text.encode())
    if digest in _RELEASE_SKILLS:
        return text
    release = manifest.get("playbook_admission")
    if not isinstance(release, dict):
        raise ValueError("Production skill has no admission receipt")
    body = dict(release)
    signature = body.pop("signature", None)
    if (
        body.get("schema") != "md-playbook-admission/1" or body.get("skill_sha256") != digest
        or not isinstance(signature, str) or not re.fullmatch(r"[0-9a-f]{64}", signature)
        or not hmac.compare_digest(_release_signature(body), signature)
    ):
        raise ValueError("Invalid production playbook admission receipt")
    return text


def compile_playbook_to_pack(
    playbook: DomainPlaybook, pack_dir: Path, *, admission_receipt: Path | None = None,
) -> dict[str, Any]:
    """Persist exploration offline. Only deploy a production change after paired admission."""
    wiki_file = pack_dir / "physics_wiki.json"
    wiki_verified = False
    if wiki_file.is_file():
        wiki = load_physics_wiki(pack_dir)
        wiki_errors = validate_playbook_against_wiki(playbook, wiki)
        if wiki_errors:
            raise ValueError(
                "Playbook knowledge_refs failed physics_wiki.json verification: "
                + "; ".join(wiki_errors)
            )
        wiki_verified = True

    skill_path = pack_dir / "SKILL.md"
    pack_path = pack_dir / "pack.json"
    skill_text = render_skill_from_playbook(playbook)
    manifest = json.loads(pack_path.read_text(encoding="utf-8")) if pack_path.is_file() else {}
    if manifest.get("pack_id", playbook.pack_id) != playbook.pack_id:
        raise ValueError("Playbook and destination pack IDs differ")
    base = None
    changed = True
    if skill_path.is_file():
        incumbent = verified_pack_skill(pack_dir, manifest)
        base = load_playbook(pack_dir)
        # A draft variant name must not alter the runtime heading or pack generation.
        if render_skill_from_playbook(replace(playbook, variant_id=manifest["generation"])) == incumbent:
            changed = False
            skill_text = incumbent
    if changed:
        proposal_id = playbook_proposal_id(playbook, pack_dir)
        if admission_receipt is None:
            raise ValueError(f"Production change requires --admission-receipt for --proposal-id {proposal_id}")
        record = _admission_record(admission_receipt, proposal_id)
        _check_support(playbook, base, pack_dir, record["comparison"])
        if not manifest:
            raise ValueError("Production playbooks require a pack manifest")
        # The private decision log includes held-out task IDs and outcomes. Seal only
        # its commitment and the deployed artifact, never copy the log to the pack.
        release = {
            "schema": "md-playbook-admission/1", "proposal_id": proposal_id,
            "decision_sha256": record["record_sha256"], "skill_sha256": sha256_bytes(skill_text.encode()),
        }
        manifest["playbook_admission"] = {**release, "signature": _release_signature(release)}
        manifest["parent_generation"] = manifest.get("generation")
        manifest["generation"] = playbook.variant_id
        manifest["pruned_antipatterns"] = _antipatterns(playbook)

    save_playbook(playbook, pack_dir)
    if changed:
        skill_path.write_text(skill_text, encoding="utf-8")
        pack_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    exploitation_count = sum(1 for b in playbook.bullets if b.pool == "exploitation")
    exploration_count = sum(1 for b in playbook.bullets if b.pool == "exploration")
    return {
        "pack_id": playbook.pack_id,
        "variant_id": playbook.variant_id,
        "production_changed": changed,
        "production_generation": manifest["generation"],
        "skill_path": str(skill_path),
        "skill_lines": len(skill_text.splitlines()),
        "bullet_count": len(playbook.bullets),
        "exploitation_bullet_count": exploitation_count,
        "exploration_bullet_count": exploration_count,
        "wiki_verified": wiki_verified,
        "knowledge_ref_count": sum(len(b.knowledge_refs) for b in playbook.bullets),
    }
