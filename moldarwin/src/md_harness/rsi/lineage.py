"""Per-Domain-Pack RSI diagnosis, paired generation recording, and evolution lineage rendering."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from md_harness.host.packs import (
    append_lineage_generation,
    list_packs,
    load_pack,
    load_pack_lineage,
    verify_lineage_chain,
)
from md_harness.rsi.episode import EpisodeBundle, summarize_episodes
from md_harness.rsi.ratchet import (
    compare_paired_episodes,
    comparison_to_observed_delta,
    evaluate_ratchet,
)

_TASK_PREFIX_TO_PACK: tuple[tuple[str, str], ...] = (
    ("_001_", "pack-ligand-sar"),
    ("_002_", "pack-pocket-mapping"),
    ("_003_", "pack-scaffold-hopping"),
    ("_004_", "pack-lead-optimization"),
    ("_005_", "pack-fbdd"),
)
_PROFILE_PACK_RE = re.compile(r"\b(pack-[a-z0-9][a-z0-9_-]*)\b")
_EMBEDDED_PACK_RE = re.compile(
    r"(?:^|[^a-z0-9-])(pack-[a-z0-9]+(?:-[a-z0-9]+)*)(?=$|[^a-z0-9-])"
)
_E2E_DMTA_PROFILES: frozenset[str] = frozenset({"lead-e2e", "sub-prism"})


def infer_episode_pack_id(episode: EpisodeBundle) -> str:
    """Infer the scientific Domain Pack ID for an episode from pack_id, profile, or task_id."""
    if isinstance(episode.pack_id, str) and episode.pack_id.strip():
        return episode.pack_id.strip()
    prof = episode.profile.lower()
    prof_match = _PROFILE_PACK_RE.search(prof) or _EMBEDDED_PACK_RE.search(prof)
    if prof_match is not None:
        return prof_match.group(1)
    tid_raw = episode.task_id.lower()
    tid = f"_{tid_raw}_"
    for token, pack_id in _TASK_PREFIX_TO_PACK:
        if token in tid:
            return pack_id
    tid_match = _EMBEDDED_PACK_RE.search(tid_raw) or _PROFILE_PACK_RE.search(tid_raw)
    if tid_match is not None:
        return tid_match.group(1)
    return "unclassified"


def _episode_matches_pack_ratchet(episode: EpisodeBundle, pack_id: str) -> bool:
    inferred = infer_episode_pack_id(episode)
    if inferred == pack_id:
        return True
    return inferred == "unclassified" and episode.profile.strip().lower() in _E2E_DMTA_PROFILES


def diagnose_pack_episodes(
    candidate_episodes: Sequence[EpisodeBundle],
    *,
    baseline_episodes: Sequence[EpisodeBundle] | None = None,
    pack_id: str | None = None,
) -> dict[str, Any]:
    """Group episodes by Domain Pack and compute paired wins/losses, cost ratios, and failure clusters."""
    cand_by_pack: dict[str, list[EpisodeBundle]] = defaultdict(list)
    for ep in candidate_episodes:
        pid = infer_episode_pack_id(ep)
        if pack_id is not None:
            if not _episode_matches_pack_ratchet(ep, pack_id):
                continue
            pid = pack_id
        cand_by_pack[pid].append(ep)

    base_by_pack: dict[str, list[EpisodeBundle]] = defaultdict(list)
    for ep in baseline_episodes or ():
        pid = infer_episode_pack_id(ep)
        if pack_id is not None:
            if not _episode_matches_pack_ratchet(ep, pack_id):
                continue
            pid = pack_id
        base_by_pack[pid].append(ep)

    all_pack_ids = sorted(set(cand_by_pack) | set(base_by_pack))
    pack_reports: list[dict[str, Any]] = []

    for pid in all_pack_ids:
        c_eps = cand_by_pack.get(pid, [])
        b_eps = base_by_pack.get(pid, [])
        c_sum = summarize_episodes(c_eps) if c_eps else None
        b_sum = summarize_episodes(b_eps) if b_eps else None

        paired: dict[str, Any] | None = None
        if c_eps and b_eps:
            c_map = {e.task_id: e for e in c_eps}
            b_map = {e.task_id: e for e in b_eps}
            comp = compare_paired_episodes(b_eps, c_eps, split=None)
            common = comp.common_task_ids
            wins = [t for t in common if c_map[t].passed and not b_map[t].passed]
            losses = [t for t in common if b_map[t].passed and not c_map[t].passed]
            c_wall = [float(c_map[t].cost.get("wall_s", 0.0)) for t in common]
            b_wall = [float(b_map[t].cost.get("wall_s", 0.0)) for t in common]
            mean_c_wall = sum(c_wall) / len(c_wall) if c_wall else 0.0
            mean_b_wall = sum(b_wall) / len(b_wall) if b_wall else 0.0
            paired = {
                "common_tasks": len(common),
                "baseline_passed": comp.baseline_pass,
                "candidate_passed": comp.candidate_pass,
                "net_gain": comp.net_gain,
                "wins": wins,
                "losses": losses,
                "both_pass": comp.both_pass,
                "both_fail": comp.both_fail,
                "mean_wall_s_baseline": round(mean_b_wall, 1),
                "mean_wall_s_candidate": round(mean_c_wall, 1),
                "wall_ratio": round(mean_c_wall / mean_b_wall, 3) if mean_b_wall > 0 else None,
                **comp.screen_summary(),
            }

        failure_counts: Counter[str] = Counter()
        for ep in c_eps:
            if not ep.passed:
                if ep.failures:
                    for fl in ep.failures:
                        failure_counts[fl] += 1
                else:
                    failure_counts[ep.status] += 1

        pack_reports.append(
            {
                "pack_id": pid,
                "candidate_summary": {
                    "total": c_sum["total_episodes"],
                    "passed": c_sum["passed"],
                    "pass_rate": round(c_sum["pass_rate"], 4),
                }
                if c_sum
                else None,
                "baseline_summary": {
                    "total": b_sum["total_episodes"],
                    "passed": b_sum["passed"],
                    "pass_rate": round(b_sum["pass_rate"], 4),
                }
                if b_sum
                else None,
                "paired": paired,
                "top_failures": [
                    {"failure": f, "count": c} for f, c in failure_counts.most_common(6)
                ],
            }
        )

    return {
        "ok": True,
        "schema": "md-rsi-pack-diagnosis/1",
        "pack_count": len(pack_reports),
        "packs": pack_reports,
    }


def record_pack_generation(
    pack_id: str,
    *,
    generation: str,
    diagnosis: str,
    mutations: dict[str, list[str]],
    pruned: list[str] | None = None,
    baseline_episodes: Sequence[EpisodeBundle] | None = None,
    candidate_episodes: Sequence[EpisodeBundle] | None = None,
    track: str = "conditional_skill",
    reviewer: str = "md-rsi",
    claims_verified: bool = False,
    verification_evidence: Sequence[str] = (),
    explicit_verdict: str | None = None,
    metrics_override: dict[str, Any] | None = None,
    update_pack_manifest: bool = True,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate a pack-scoped ratchet (if episodes provided) and append a signed lineage generation."""
    metrics: dict[str, Any] = dict(metrics_override or {})
    verdict = explicit_verdict

    if baseline_episodes is not None or candidate_episodes is not None:
        base_scoped = [e for e in baseline_episodes or () if _episode_matches_pack_ratchet(e, pack_id)]
        cand_scoped = [e for e in candidate_episodes or () if _episode_matches_pack_ratchet(e, pack_id)]
        has_screen = any(e.is_screen for side in (base_scoped, cand_scoped) for e in side)
        if (base_scoped and cand_scoped) or has_screen:
            ratchet = evaluate_ratchet(
                base_scoped,
                cand_scoped,
                proposal_id=f"{pack_id}-{generation}",
                track=track,
                claims_verified=claims_verified,
                verification_evidence=verification_evidence,
            )
            comp = ratchet.comparison
            verdict = explicit_verdict or ratchet.decision.upper()
            if has_screen:
                if comp.pairing_errors or verdict.strip().upper() == "ADMIT":
                    verdict = ratchet.decision.upper()
                metrics.update(comparison_to_observed_delta(comp))
            base_pass = comp.both_pass + comp.loss
            cand_pass = comp.both_pass + comp.gain
            metrics.update(
                {
                    "common_tasks": len(comp.common_task_ids),
                    "baseline_passed": base_pass,
                    "candidate_passed": cand_pass,
                    "wins": comp.gain,
                    "losses": comp.loss,
                    "net_gain": cand_pass - base_pass,
                    "mcnemar_p": None if comp.mcnemar_p_value is None else round(comp.mcnemar_p_value, 6),
                    "ratchet_reasons": list(ratchet.reasons),
                }
            )

    if verdict is None:
        verdict = "CANDIDATE_READY"

    record = append_lineage_generation(
        pack_id,
        generation=generation,
        verdict=verdict,
        diagnosis=diagnosis,
        mutations=mutations,
        pruned=pruned,
        metrics=metrics,
        reviewer=reviewer,
        update_pack_manifest=update_pack_manifest,
        repo_root=repo_root,
    )
    return {"ok": True, "record": record}


def render_pack_lineage(
    *,
    pack_id: str | None = None,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Collect and verify hash-chained evolution lineage across one or all Domain Packs."""
    packs = [load_pack(pack_id, repo_root=repo_root)] if pack_id else list_packs(repo_root=repo_root)
    entries: list[dict[str, Any]] = []
    all_valid = True

    for pk in packs:
        records = load_pack_lineage(pk.pack_id, repo_root=repo_root)
        chain = verify_lineage_chain(records)
        if not chain["valid"]:
            all_valid = False
        entries.append(
            {
                "pack_id": pk.pack_id,
                "domain": pk.domain,
                "current_generation": pk.generation,
                "cli_tools": list(pk.cli_tools),
                "chain_valid": chain["valid"],
                "chain_errors": chain["errors"],
                "generation_count": len(records),
                "head_hash": chain["head_hash"],
                "generations": records,
            }
        )

    return {
        "ok": all_valid,
        "schema": "md-rsi-lineage-report/1",
        "pack_count": len(entries),
        "all_chains_valid": all_valid,
        "packs": entries,
    }
