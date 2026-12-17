"""Declarative scientific Domain Pack loader, modality router, and hash-chained RSI lineage."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from md_harness.host.profiles import (
    MAX_SKILL_LINES,
    SkillSpec,
    find_repo_root,
    parse_skill_frontmatter,
)

PACK_SCHEMA = "md-domain-pack/1"
LINEAGE_SCHEMA = "md-pack-lineage/1"
EXECUTOR_PROFILE_SCHEMA = "md-executor-profile/1"
MAX_PACK_SKILL_LINES = 60


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _as_float(raw: Any, default: float = 0.0) -> float:
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _as_lower_tuple(raw: Any) -> tuple[str, ...]:
    return tuple(str(x).strip().lower() for x in (raw or ()) if str(x).strip())


def compute_lineage_hash(record: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 over a lineage record excluding record_hash."""
    body = {k: v for k, v in record.items() if k != "record_hash"}
    return _sha256_bytes(_canonical_json(body).encode("utf-8"))


@dataclass(frozen=True)
class DomainPackSpec:
    schema: str
    pack_id: str
    domain: str
    generation: str
    parent_generation: str | None
    summary: str
    cli_tools: tuple[str, ...]
    primary_workflow: tuple[str, ...]
    verifier_cli: str
    invariants: tuple[str, ...]
    pruned_antipatterns: tuple[str, ...]
    routing_inputs: tuple[str, ...]
    routing_deliverable_exts: tuple[str, ...]
    routing_keywords: tuple[str, ...]
    skill_path: Path
    skill: SkillSpec
    pack_path: Path
    lineage_path: Path
    pack_sha256: str
    routing_required_basis: tuple[str, ...] = ()
    routing_exclusion_predicates: tuple[str, ...] = ()
    routing_min_score: float = 0.0
    routing_min_margin: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "pack_id": self.pack_id,
            "domain": self.domain,
            "generation": self.generation,
            "parent_generation": self.parent_generation,
            "summary": self.summary,
            "cli_tools": list(self.cli_tools),
            "primary_workflow": list(self.primary_workflow),
            "verifier_cli": self.verifier_cli,
            "invariants": list(self.invariants),
            "pruned_antipatterns": list(self.pruned_antipatterns),
            "routing": {
                "inputs": list(self.routing_inputs),
                "deliverable_exts": list(self.routing_deliverable_exts),
                "keywords": list(self.routing_keywords),
                "required_basis": list(self.routing_required_basis),
                "exclusion_predicates": list(self.routing_exclusion_predicates),
                "min_score": self.routing_min_score,
                "min_margin": self.routing_min_margin,
            },
            "skill": self.skill.to_dict(),
            "pack_path": str(self.pack_path),
            "lineage_path": str(self.lineage_path),
            "pack_sha256": self.pack_sha256,
        }


def _load_pack_skill(pack_dir: Path, pack_id: str) -> SkillSpec:
    skill_path = pack_dir / "SKILL.md"
    if not skill_path.is_file():
        raise FileNotFoundError(f"Domain pack {pack_id!r} missing SKILL.md at {skill_path}")
    raw = skill_path.read_bytes()
    text = raw.decode("utf-8")
    meta, body = parse_skill_frontmatter(text)
    name = meta.get("name", "").strip()
    desc = meta.get("description", "").strip()
    if not name or not desc:
        raise ValueError(f"Pack skill {skill_path} must declare frontmatter 'name' and 'description'")
    if not body.strip():
        raise ValueError(f"Pack skill {skill_path} body must be non-empty")
    line_count = len(text.splitlines())
    if line_count >= MAX_SKILL_LINES:
        raise ValueError(f"Pack skill {skill_path} has {line_count} lines (>= {MAX_SKILL_LINES})")
    return SkillSpec(
        rel_path=f"packs/{pack_id}",
        name=name,
        description=desc,
        source_path=skill_path,
        line_count=line_count,
        sha256=_sha256_bytes(raw),
    )


def load_pack(pack_id: str, repo_root: Path | str | None = None) -> DomainPackSpec:
    """Load and parse a declarative scientific domain pack from packs/<pack_id>/."""
    root = find_repo_root(repo_root)
    pack_dir = root / "packs" / pack_id
    pack_path = pack_dir / "pack.json"
    if not pack_path.is_file():
        raise FileNotFoundError(f"Domain pack {pack_id!r} not found at {pack_path}")
    raw_bytes = pack_path.read_bytes()
    raw = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Pack manifest {pack_path} must be a JSON object")
    if raw.get("schema") != PACK_SCHEMA:
        raise ValueError(
            f"Pack {pack_path} schema must be {PACK_SCHEMA!r}, got {raw.get('schema')!r}"
        )
    declared_id = str(raw.get("pack_id", "")).strip()
    if declared_id != pack_id:
        raise ValueError(f"Pack ID mismatch: dir {pack_id!r} != pack_id {declared_id!r}")

    routing = raw.get("routing") or {}
    skill_spec = _load_pack_skill(pack_dir, pack_id)
    lineage_path = pack_dir / "lineage.jsonl"

    return DomainPackSpec(
        schema=PACK_SCHEMA,
        pack_id=pack_id,
        domain=str(raw.get("domain", "")).strip(),
        generation=str(raw.get("generation", "gen0")).strip(),
        parent_generation=(
            str(raw["parent_generation"]).strip()
            if raw.get("parent_generation") is not None
            else None
        ),
        summary=str(raw.get("summary", "")).strip(),
        cli_tools=tuple(str(x) for x in (raw.get("cli_tools") or ())),
        primary_workflow=tuple(str(x) for x in (raw.get("primary_workflow") or ())),
        verifier_cli=str(raw.get("verifier_cli", "")).strip(),
        invariants=tuple(str(x) for x in (raw.get("invariants") or ())),
        pruned_antipatterns=tuple(str(x) for x in (raw.get("pruned_antipatterns") or ())),
        routing_inputs=tuple(str(x).lower() for x in (routing.get("inputs") or ())),
        routing_deliverable_exts=tuple(
            str(x).lower() for x in (routing.get("deliverable_exts") or ())
        ),
        routing_keywords=tuple(str(x).lower() for x in (routing.get("keywords") or ())),
        skill_path=pack_dir / "SKILL.md",
        skill=skill_spec,
        pack_path=pack_path,
        lineage_path=lineage_path,
        pack_sha256=_sha256_bytes(raw_bytes),
        routing_required_basis=_as_lower_tuple(routing.get("required_basis")),
        routing_exclusion_predicates=_as_lower_tuple(routing.get("exclusion_predicates")),
        routing_min_score=_as_float(routing.get("min_score"), 0.0),
        routing_min_margin=_as_float(routing.get("min_margin"), 0.0),
    )


def list_packs(repo_root: Path | str | None = None) -> list[DomainPackSpec]:
    """Discover and load all scientific domain packs under packs/."""
    root = find_repo_root(repo_root)
    packs_dir = root / "packs"
    if not packs_dir.is_dir():
        return []
    out: list[DomainPackSpec] = []
    for child in sorted(packs_dir.iterdir()):
        if child.is_dir() and (child / "pack.json").is_file():
            out.append(load_pack(child.name, repo_root=root))
    return out


def load_pack_lineage(pack_id: str, repo_root: Path | str | None = None) -> list[dict[str, Any]]:
    """Read append-only lineage.jsonl records for a domain pack."""
    root = find_repo_root(repo_root)
    path = root / "packs" / pack_id / "lineage.jsonl"
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            records.append(json.loads(stripped))
    return records


def verify_lineage_chain(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Verify hash-chain linkage and per-record integrity for a pack's lineage.jsonl."""
    errors: list[str] = []
    prev_hash: str | None = None
    for idx, rec in enumerate(records):
        if rec.get("schema") != LINEAGE_SCHEMA:
            errors.append(f"record[{idx}]: unexpected schema {rec.get('schema')!r}")
        expected_prev = rec.get("prev_hash")
        if expected_prev != prev_hash:
            errors.append(
                f"record[{idx}] ({rec.get('generation')}): prev_hash mismatch "
                f"(expected {prev_hash!r}, got {expected_prev!r})"
            )
        recomputed = compute_lineage_hash(rec)
        if rec.get("record_hash") != recomputed:
            errors.append(
                f"record[{idx}] ({rec.get('generation')}): record_hash mismatch "
                f"(stored {rec.get('record_hash')!r}, recomputed {recomputed!r})"
            )
        prev_hash = rec.get("record_hash")
    return {
        "valid": len(errors) == 0,
        "count": len(records),
        "head_hash": prev_hash,
        "errors": errors,
    }


def append_lineage_generation(
    pack_id: str,
    *,
    generation: str,
    verdict: str,
    diagnosis: str,
    mutations: dict[str, list[str]],
    pruned: list[str] | None = None,
    metrics: dict[str, Any] | None = None,
    reviewer: str = "md-rsi",
    update_pack_manifest: bool = False,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Append a hash-chained evolution generation record to packs/<pack_id>/lineage.jsonl."""
    pack = load_pack(pack_id, repo_root=repo_root)
    existing = load_pack_lineage(pack_id, repo_root=repo_root)
    chain_check = verify_lineage_chain(existing)
    if not chain_check["valid"]:
        raise ValueError(f"Refusing to append to corrupted lineage chain: {chain_check['errors']}")

    prev_hash = existing[-1]["record_hash"] if existing else None
    parent_gen = existing[-1]["generation"] if existing else None

    record: dict[str, Any] = {
        "schema": LINEAGE_SCHEMA,
        "pack_id": pack_id,
        "generation": generation,
        "parent_generation": parent_gen,
        "recorded_utc": _utc_now_iso(),
        "reviewer": reviewer,
        "verdict": verdict,
        "pack_sha256": pack.pack_sha256,
        "skill_sha256": pack.skill.sha256,
        "diagnosis": diagnosis,
        "mutations": mutations,
        "pruned": list(pruned or []),
        "metrics": dict(metrics or {}),
        "prev_hash": prev_hash,
    }
    record["record_hash"] = compute_lineage_hash(record)

    pack.lineage_path.parent.mkdir(parents=True, exist_ok=True)
    with pack.lineage_path.open("a", encoding="utf-8") as fh:
        fh.write(_canonical_json(record) + "\n")

    if update_pack_manifest and verdict in {"ADMIT", "CANDIDATE_READY", "BASELINE"}:
        manifest = json.loads(pack.pack_path.read_text(encoding="utf-8"))
        manifest["parent_generation"] = manifest.get("generation")
        manifest["generation"] = generation
        pack.pack_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return record


def validate_pack(pack_id: str, repo_root: Path | str | None = None) -> list[str]:
    """Validate a scientific domain pack's schema, skill line budget, and lineage hash chain."""
    errors: list[str] = []
    try:
        pack = load_pack(pack_id, repo_root=repo_root)
    except Exception as exc:
        return [f"Pack {pack_id!r} failed to load: {exc}"]

    if not pack.domain:
        errors.append(f"Pack {pack_id!r} missing non-empty 'domain'")
    if not pack.cli_tools:
        errors.append(f"Pack {pack_id!r} must mount at least 1 domain CLI tool")
    if not pack.primary_workflow:
        errors.append(f"Pack {pack_id!r} must declare 'primary_workflow'")
    if not pack.verifier_cli:
        errors.append(f"Pack {pack_id!r} must declare 'verifier_cli'")
    if pack.skill.line_count > MAX_PACK_SKILL_LINES:
        errors.append(
            f"Pack {pack_id!r} SKILL.md has {pack.skill.line_count} lines (> {MAX_PACK_SKILL_LINES})"
        )

    lineage = load_pack_lineage(pack_id, repo_root=repo_root)
    if lineage:
        chain = verify_lineage_chain(lineage)
        if not chain["valid"]:
            errors.extend(f"Pack {pack_id!r} lineage: {e}" for e in chain["errors"])
    return errors


def route_domain_pack(
    *,
    input_files: Sequence[str] = (),
    brief_text: str = "",
    deliverable: str = "",
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Route a task to a Domain Pack, or fail closed to lead-e2e when OOD/ambiguous.

    Routing combines modality signals with optional per-pack ``required_basis``,
    ``exclusion_predicates``, ``min_score`` and ``min_margin`` thresholds.  A
    matched pack that lacks required basis terms, hits an exclusion predicate, or
    fails the score/margin confidence gates is reported as ``OOD_UNSPANNED`` so a
    general end-to-end lead profile can take over without cross-domain leakage.
    """
    packs = list_packs(repo_root=repo_root)
    if not packs:
        return {"ok": False, "error": "NO_PACKS_FOUND", "pack_id": None}

    norm_inputs = [Path(f).name.lower() for f in input_files]
    norm_deliv = Path(deliverable).name.lower() if deliverable else ""
    deliv_ext = Path(norm_deliv).suffix.lower() if norm_deliv else ""
    text_l = brief_text.lower()

    scored: list[dict[str, Any]] = []
    for pack in packs:
        score = 0.0
        signals: list[str] = []

        for pat in pack.routing_inputs:
            if any(pat in fn for fn in norm_inputs):
                score += 4.0
                signals.append(f"input:{pat}")

        if deliv_ext and deliv_ext in pack.routing_deliverable_exts:
            score += 3.0
            signals.append(f"deliverable_ext:{deliv_ext}")

        kw_hits = 0
        for kw in pack.routing_keywords:
            if kw in text_l:
                score += 1.5
                kw_hits += 1
                if kw_hits <= 5:
                    signals.append(f"kw:{kw}")

        scored.append(
            {
                "pack_id": pack.pack_id,
                "domain": pack.domain,
                "generation": pack.generation,
                "score": round(score, 2),
                "signals": signals,
            }
        )

    scored.sort(key=lambda s: (-s["score"], s["pack_id"]))
    top = scored[0]
    runner_up = scored[1]["score"] if len(scored) > 1 else 0.0
    margin = round(top["score"] - runner_up, 2)
    matched = top["score"] > 0.0

    top_pack = next((p for p in packs if p.pack_id == top["pack_id"]), None)
    ood_reasons: list[str] = []
    if not matched:
        ood_reasons.append("NO_MODALITY_OR_BRIEF_SIGNAL")
    elif top_pack is not None:
        hits = [pred for pred in top_pack.routing_exclusion_predicates if pred in text_l]
        ood_reasons.extend(f"EXCLUSION_PREDICATE:{hit}" for hit in hits)

        if top_pack.routing_required_basis and not any(
            basis in text_l for basis in top_pack.routing_required_basis
        ):
            ood_reasons.append(
                "MISSING_REQUIRED_BASIS:" + ",".join(top_pack.routing_required_basis)
            )
        if top["score"] < top_pack.routing_min_score:
            ood_reasons.append(
                f"SCORE_BELOW_MIN:{top['score']}<{top_pack.routing_min_score}"
            )
        if margin < top_pack.routing_min_margin:
            ood_reasons.append(
                f"MARGIN_BELOW_MIN:{margin}<{top_pack.routing_min_margin}"
            )

    if ood_reasons:
        return {
            "ok": True,
            "schema": "md-pack-route/1",
            "route_status": "OOD_UNSPANNED",
            "pack_id": None,
            "domain": None,
            "generation": None,
            "fallback_profile": "lead-e2e",
            "ood_reasons": ood_reasons,
            "score": top["score"],
            "margin_over_runner_up": margin,
            "signals": top["signals"],
            "candidates": scored,
        }

    return {
        "ok": True,
        "schema": "md-pack-route/1",
        "route_status": "SPANNED_MATCH",
        "pack_id": top["pack_id"],
        "domain": top["domain"],
        "generation": top["generation"],
        "fallback_profile": None,
        "ood_reasons": [],
        "score": top["score"],
        "margin_over_runner_up": margin,
        "signals": top["signals"],
        "candidates": scored,
    }


def load_executor_profile(
    model_name: str,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Load a declarative EASE executor profile from ``profiles/executors/<model>.json``."""
    root = find_repo_root(repo_root)
    model = str(model_name).strip()
    if not model:
        raise ValueError("Executor model name must be non-empty")
    path = root / "profiles" / "executors" / f"{model}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Executor profile for model {model!r} not found at {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Executor profile {path} must be a JSON object")
    if raw.get("schema") != EXECUTOR_PROFILE_SCHEMA:
        raise ValueError(
            f"Executor profile {path} schema must be {EXECUTOR_PROFILE_SCHEMA!r}, "
            f"got {raw.get('schema')!r}"
        )
    if str(raw.get("model", "")).strip() != model:
        raise ValueError(
            f"Executor profile model mismatch: file {model!r} != model {raw.get('model')!r}"
        )
    return raw
