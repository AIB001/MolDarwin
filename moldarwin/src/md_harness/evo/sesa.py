"""SESA Weak-Boundary Adversarial Challenger & EvoLink-Bench Stateful Stream Audit.

Implements:
  - `generate_weak_boundary_challenges` (`schema: "md-sesa-challenge-plan/1"`):
    identifies weak capability boundaries of a Domain Pack from SkillPlumber
    bullet coverage (`NOT_TRIGGERED` / `UNTRIGGERED`, `FOLLOWED_FAIL` /
    `FOLLOWED_FAILED`, `TRIGGERED_IGNORED` / `IGNORED`), failure summaries, and
    historical `REJECT` casebook entries, emitting concrete adversarial task
    perturbations to drive targeted skill/instrument evolution.
  - `evaluate_evolink_stream` (`schema: "md-evolink-stream-eval/1"`):
    audits an ordered, stateful task stream where workspace state and ledger
    premises persist across episodes, measuring `stream_pass_rate`,
    `negative_transfer_events`, `negative_transfer_rate`, `clean_recovery_rate`,
    and `contamination_verdict` (`CLEAN_ISOLATION` vs `NEGATIVE_TRANSFER_DETECTED`).

Pure Python 3.10+ stdlib only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

SESA_CHALLENGE_SCHEMA = "md-sesa-challenge-plan/1"
EVOLINK_STREAM_SCHEMA = "md-evolink-stream-eval/1"

PERTURBATION_AXES: tuple[str, ...] = (
    "tightened_hold_margin",
    "chemotype_decoy_collision",
    "ensemble_pocket_shift",
    "protonation_tautomer_ambiguity",
    "budget_scarcity_stress",
)

_PACK_DEFAULT_PROBES: dict[str, dict[str, str]] = {
    "pack-ligand-sar": {
        "chemotype_decoy_collision": "md-sar validate --solution solution.py --actives actives.smi --inactives inactives.smi",
        "protonation_tautomer_ambiguity": "md-sar validate --solution solution.py --fn check_pharmacophore --actives actives.smi --inactives inactives.smi",
        "tightened_hold_margin": "md-sar benchmark --actives actives.smi --inactives inactives.smi",
        "budget_scarcity_stress": "md-sar contrast --actives actives.smi --inactives inactives.smi",
        "ensemble_pocket_shift": "md-sar contrast --actives actives.smi --inactives inactives.smi",
    },
    "pack-pocket-mapping": {
        "ensemble_pocket_shift": "md-pocket cavity --pdb receptor.pdb",
        "tightened_hold_margin": "md-pocket vectors --pdb receptor.pdb",
        "protonation_tautomer_ambiguity": "md-pocket cavity --pdb receptor.pdb",
        "budget_scarcity_stress": "md-pocket cavity --pdb receptor.pdb",
        "chemotype_decoy_collision": "md-pocket vectors --pdb receptor.pdb",
    },
    "pack-scaffold-hopping": {
        "tightened_hold_margin": "md-complex diff --ref ref_ifp.json --cand cand_ifp.json",
        "ensemble_pocket_shift": "md-complex interactions --pdb complex.pdb",
        "chemotype_decoy_collision": "md-complex screen-hops --ref reference.sdf",
        "protonation_tautomer_ambiguity": "md-chem profile --smiles CANDIDATE_SMILES",
        "budget_scarcity_stress": "md-complex screen-hops --ref reference.sdf",
    },
    "pack-lead-optimization": {
        "tightened_hold_margin": "md-chem scorecard --rules scorecard_rules.json --candidates candidates.json",
        "chemotype_decoy_collision": "md-chem mmp --parent parent.smi --candidates analogs.smi",
        "protonation_tautomer_ambiguity": "md-chem profile --smiles CANDIDATE_SMILES",
        "ensemble_pocket_shift": "md-complex pose-rmsd --ref ref.sdf --cand cand.sdf",
        "budget_scarcity_stress": "md-chem scorecard --rules scorecard_rules.json --candidates candidates.json",
    },
    "pack-fbdd": {
        "ensemble_pocket_shift": "md-fragment geometry --fragments fragment_0.sdf fragment_1.sdf",
        "tightened_hold_margin": "md-fragment check-incorporation --fragments fragment_0.sdf fragment_1.sdf",
        "budget_scarcity_stress": "md-fragment screen --fragments fragment_0.sdf fragment_1.sdf",
        "chemotype_decoy_collision": "md-fragment screen --fragments fragment_0.sdf fragment_1.sdf",
        "protonation_tautomer_ambiguity": "md-chem profile --smiles LINKED_SMILES",
    },
}

_WEAK_STATUS_MAP: dict[str, tuple[int, str]] = {
    "FOLLOWED_FAIL": (0, "FOLLOWED_FAIL"),
    "FOLLOWED_FAILED": (0, "FOLLOWED_FAIL"),
    "TRIGGERED_IGNORED": (1, "TRIGGERED_IGNORED"),
    "IGNORED": (1, "TRIGGERED_IGNORED"),
    "NOT_TRIGGERED": (2, "NOT_TRIGGERED"),
    "UNTRIGGERED": (2, "NOT_TRIGGERED"),
}


def _default_parameter_delta(axis: str) -> dict[str, Any]:
    if axis == "tightened_hold_margin":
        return {
            "hold_tolerance_multiplier": 0.75,
            "min_normalized_safety_margin": 0.04,
            "strict_inequality_boundary": True,
        }
    if axis == "chemotype_decoy_collision":
        return {
            "matched_property_decoy_count": 16,
            "min_scaffold_tanimoto_to_actives": 0.65,
            "require_electronic_motif_discrimination": True,
        }
    if axis == "ensemble_pocket_shift":
        return {
            "backbone_loop_rmsd_angstrom": 1.35,
            "sidechain_rotamer_flips": 2,
            "max_allowed_pose_drift_angstrom": 2.0,
        }
    if axis == "protonation_tautomer_ambiguity":
        return {
            "ph_perturbation_window": [6.4, 8.4],
            "inject_ring_tautomer_pairs": True,
            "inject_counterion_salts": True,
        }
    return {
        "oracle_call_budget_multiplier": 0.50,
        "wall_time_budget_multiplier": 0.60,
        "require_local_prescreen_before_oracle": True,
    }


def _select_probe_for_pack(
    pack_id: str,
    axis: str,
    bullet_patterns: Sequence[str] = (),
) -> str:
    for pat in bullet_patterns:
        cleaned = str(pat).strip()
        if cleaned.startswith("md-"):
            return cleaned
    pack_probes = _PACK_DEFAULT_PROBES.get(pack_id)
    if pack_probes and axis in pack_probes:
        return pack_probes[axis]
    generic_probes = {
        "tightened_hold_margin": "md-chem scorecard --rules scorecard_rules.json --candidates candidates.json",
        "chemotype_decoy_collision": "md-sar validate --solution solution.py --actives actives.smi --inactives inactives.smi",
        "ensemble_pocket_shift": "md-complex interactions --pdb complex.pdb",
        "protonation_tautomer_ambiguity": "md-chem profile --smiles CANDIDATE_SMILES",
        "budget_scarcity_stress": "md-verifier evaluate --graph rubric.json --evidence evidence.json",
    }
    return generic_probes[axis]


def _infer_axis_from_text(text: str, pack_id: str, fallback_idx: int = 0) -> str:
    low = text.lower()
    if any(
        tok in low
        for tok in (
            "budget",
            "starvation",
            "timeout",
            "wall",
            "friction",
            "cli_error",
            "oracle",
            "screen",
        )
    ):
        return "budget_scarcity_stress"
    if any(
        tok in low
        for tok in (
            "protonat",
            "tautomer",
            "salt",
            "ph",
            "defensive",
            "hbond",
            "smarts",
            "valence",
        )
    ):
        return "protonation_tautomer_ambiguity"
    if any(
        tok in low
        for tok in (
            "pocket",
            "cavity",
            "pose",
            "rmsd",
            "ensemble",
            "conformat",
            "3d",
            "fragment",
            "rotamer",
        )
    ):
        return "ensemble_pocket_shift"
    if any(
        tok in low
        for tok in (
            "decoy",
            "knn",
            "k-nn",
            "specificity",
            "recall",
            "chemotype",
            "pharmacophore",
            "contrast",
        )
    ):
        return "chemotype_decoy_collision"
    if any(
        tok in low
        for tok in (
            "boundary",
            "margin",
            "hold",
            "jaccard",
            "0.75",
            "scorecard",
            "threshold",
            "near_miss",
            "hard_constraint",
        )
    ):
        return "tightened_hold_margin"

    pack_defaults: dict[str, tuple[str, ...]] = {
        "pack-ligand-sar": (
            "chemotype_decoy_collision",
            "protonation_tautomer_ambiguity",
            "tightened_hold_margin",
            "budget_scarcity_stress",
        ),
        "pack-pocket-mapping": (
            "ensemble_pocket_shift",
            "tightened_hold_margin",
            "protonation_tautomer_ambiguity",
            "budget_scarcity_stress",
        ),
        "pack-scaffold-hopping": (
            "tightened_hold_margin",
            "ensemble_pocket_shift",
            "chemotype_decoy_collision",
            "budget_scarcity_stress",
        ),
        "pack-lead-optimization": (
            "tightened_hold_margin",
            "protonation_tautomer_ambiguity",
            "chemotype_decoy_collision",
            "budget_scarcity_stress",
        ),
        "pack-fbdd": (
            "ensemble_pocket_shift",
            "budget_scarcity_stress",
            "tightened_hold_margin",
            "protonation_tautomer_ambiguity",
        ),
    }
    ring = pack_defaults.get(pack_id, PERTURBATION_AXES)
    return ring[fallback_idx % len(ring)]


def _extract_weak_bullets(coverage_report: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(coverage_report, Mapping):
        return []
    raw_bullets = coverage_report.get("bullets")
    if not isinstance(raw_bullets, Sequence) and isinstance(
        coverage_report.get("bullet_coverage"), Mapping
    ):
        raw_bullets = coverage_report["bullet_coverage"].get("bullets")
    if not isinstance(raw_bullets, Sequence) or isinstance(raw_bullets, (str, bytes)):
        return []

    weak: list[tuple[int, int, dict[str, Any]]] = []
    for idx, item in enumerate(raw_bullets):
        if not isinstance(item, Mapping):
            continue
        raw_status = str(item.get("status") or "").strip().upper()
        if raw_status not in _WEAK_STATUS_MAP:
            continue
        prio, canonical_status = _WEAK_STATUS_MAP[raw_status]
        bid = str(item.get("bullet_id") or item.get("id") or f"bullet_{idx}").strip()
        patterns = [str(p) for p in (item.get("patterns") or ()) if str(p).strip()]
        weak.append(
            (
                prio,
                idx,
                {
                    "bullet_id": bid,
                    "status": canonical_status,
                    "raw_status": raw_status,
                    "remediation": str(item.get("remediation") or ""),
                    "patterns": patterns,
                    "failed_tasks": [str(t) for t in (item.get("failed_tasks") or ())],
                },
            )
        )

    # Also consider completely unprobed bullets if no probed weak bullets exist
    unprobed = coverage_report.get("unprobed_bullets")
    if not weak and isinstance(unprobed, Sequence) and not isinstance(unprobed, (str, bytes)):
        for idx, bid in enumerate(unprobed):
            if str(bid).strip():
                weak.append(
                    (
                        3,
                        idx,
                        {
                            "bullet_id": str(bid).strip(),
                            "status": "NOT_TRIGGERED",
                            "raw_status": "UNPROBED",
                            "remediation": "ADD_COVERAGE_PROBE",
                            "patterns": [],
                            "failed_tasks": [],
                        },
                    )
                )

    weak.sort(key=lambda row: (row[0], row[1]))
    return [row[2] for row in weak]


def _extract_failure_modes(failure_summary: Mapping[str, Any] | None) -> list[tuple[str, int]]:
    if not isinstance(failure_summary, Mapping):
        return []
    modes: dict[str, int] = {}

    nested = failure_summary.get("finding_summary")
    source_map = nested if isinstance(nested, Mapping) else failure_summary
    for key, val in source_map.items():
        if key in {
            "ok",
            "schema",
            "pack_id",
            "arm",
            "task_count",
            "passed_count",
            "recommended_track",
            "top_failures",
            "findings",
            "bullet_coverage",
            "process_rubric",
        }:
            continue
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            modes[str(key)] = modes.get(str(key), 0) + val

    top_failures = failure_summary.get("top_failures")
    if isinstance(top_failures, Sequence) and not isinstance(top_failures, (str, bytes)):
        for entry in top_failures:
            if isinstance(entry, Mapping) and entry.get("failure"):
                cnt = int(entry.get("count", 1) or 1)
                if cnt > 0:
                    fname = str(entry["failure"])
                    modes[fname] = max(modes.get(fname, 0), cnt)

    return sorted(modes.items(), key=lambda kv: (-kv[1], kv[0]))


def generate_weak_boundary_challenges(
    pack_id: str,
    *,
    coverage_report: Mapping[str, Any] | None = None,
    failure_summary: Mapping[str, Any] | None = None,
    casebook_cases: Sequence[Mapping[str, Any]] = (),
    max_challenges: int = 4,
) -> dict[str, Any]:
    """Generate concrete SESA adversarial task perturbations targeting a pack's weakest boundaries."""
    clean_pack = str(pack_id or "").strip()
    if not clean_pack:
        raise ValueError("pack_id must be a non-empty string")
    if not isinstance(max_challenges, int) or isinstance(max_challenges, bool) or max_challenges < 1:
        raise ValueError("max_challenges must be a positive integer >= 1")

    weak_bullets = _extract_weak_bullets(coverage_report)
    failure_modes = _extract_failure_modes(failure_summary)
    reject_cases: list[dict[str, Any]] = []
    for case in casebook_cases or ():
        if not isinstance(case, Mapping):
            continue
        verdict = str(case.get("verdict", "REJECT")).strip().upper()
        if verdict != "REJECT":
            continue
        case_pack = str(case.get("pack_id") or clean_pack).strip()
        if case_pack.lower() != clean_pack.lower():
            continue
        reject_cases.append(dict(case))

    raw_candidates: list[dict[str, Any]] = []
    used_axes: set[str] = set()

    def _pick_diverse_axis(preferred: str) -> str:
        if preferred not in used_axes or len(used_axes) >= len(PERTURBATION_AXES):
            used_axes.add(preferred)
            return preferred
        for alt in PERTURBATION_AXES:
            if alt not in used_axes:
                used_axes.add(alt)
                return alt
        return preferred

    # 1. Weak bullets from SkillPlumber coverage report
    for idx, wb in enumerate(weak_bullets):
        if len(raw_candidates) >= max_challenges:
            break
        hint_text = " ".join([wb["bullet_id"], wb["remediation"], *wb["patterns"]])
        preferred_axis = _infer_axis_from_text(hint_text, clean_pack, fallback_idx=idx)
        axis = _pick_diverse_axis(preferred_axis)
        raw_candidates.append(
            {
                "target_weakness": (
                    f"Bullet '{wb['bullet_id']}' exhibits {wb['status']} coverage "
                    f"(remediation={wb['remediation'] or 'targeted_boundary_probe'})"
                ),
                "perturbation_axis": axis,
                "parameter_delta": _default_parameter_delta(axis),
                "expected_diagnostic_probe": _select_probe_for_pack(
                    clean_pack, axis, wb["patterns"]
                ),
                "target_bullet_ids": [wb["bullet_id"]],
                "source_signal": "bullet_coverage",
            }
        )

    # 2. Historical REJECT falsifications from SIM casebook
    all_weak_ids = [wb["bullet_id"] for wb in weak_bullets]
    for idx, case in enumerate(reject_cases):
        if len(raw_candidates) >= max_challenges:
            break
        pclass = str(case.get("problem_class") or "prior_falsification")
        lesson = str(case.get("falsification_lesson") or case.get("hypothesis") or "")
        cid = str(case.get("case_id") or f"reject_{idx + 1}")
        preferred_axis = _infer_axis_from_text(
            f"{pclass} {lesson}", clean_pack, fallback_idx=len(raw_candidates)
        )
        axis = _pick_diverse_axis(preferred_axis)

        mut_bullets: list[str] = []
        mut_sum = case.get("mutation_summary")
        if isinstance(mut_sum, Mapping):
            for vals in mut_sum.values():
                if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                    mut_bullets.extend(str(v) for v in vals if str(v).strip())
        target_ids = mut_bullets or all_weak_ids[:1]

        raw_candidates.append(
            {
                "target_weakness": (
                    f"Prior SIM REJECT {cid} on '{pclass}'"
                    + (f": {lesson}" if lesson else "")
                ),
                "perturbation_axis": axis,
                "parameter_delta": _default_parameter_delta(axis),
                "expected_diagnostic_probe": _select_probe_for_pack(clean_pack, axis),
                "target_bullet_ids": target_ids,
                "source_signal": "casebook_reject",
            }
        )

    # 3. Top failure modes from reflection / diagnosis summary
    for mode_name, count in failure_modes:
        if len(raw_candidates) >= max_challenges:
            break
        preferred_axis = _infer_axis_from_text(
            mode_name, clean_pack, fallback_idx=len(raw_candidates)
        )
        axis = _pick_diverse_axis(preferred_axis)
        raw_candidates.append(
            {
                "target_weakness": f"Recurring failure cluster '{mode_name}' (count={count})",
                "perturbation_axis": axis,
                "parameter_delta": _default_parameter_delta(axis),
                "expected_diagnostic_probe": _select_probe_for_pack(clean_pack, axis),
                "target_bullet_ids": all_weak_ids[:2],
                "source_signal": "failure_summary",
            }
        )

    # 4. Fallback domain boundary probes if fewer than 1 (or when no telemetry yet)
    if not raw_candidates:
        for idx in range(min(max_challenges, 2)):
            preferred_axis = _infer_axis_from_text("", clean_pack, fallback_idx=idx)
            axis = _pick_diverse_axis(preferred_axis)
            raw_candidates.append(
                {
                    "target_weakness": f"Baseline unexplored boundary stress on {clean_pack} ({axis})",
                    "perturbation_axis": axis,
                    "parameter_delta": _default_parameter_delta(axis),
                    "expected_diagnostic_probe": _select_probe_for_pack(clean_pack, axis),
                    "target_bullet_ids": [],
                    "source_signal": "domain_default_boundary",
                }
            )

    challenges: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_candidates[:max_challenges], start=1):
        axis = item["perturbation_axis"]
        challenges.append(
            {
                "challenge_id": f"sesa-{clean_pack}-{idx:02d}-{axis}",
                "target_weakness": item["target_weakness"],
                "perturbation_axis": axis,
                "parameter_delta": item["parameter_delta"],
                "expected_diagnostic_probe": item["expected_diagnostic_probe"],
                "target_bullet_ids": list(dict.fromkeys(item["target_bullet_ids"])),
                "source_signal": item["source_signal"],
            }
        )

    return {
        "ok": True,
        "schema": SESA_CHALLENGE_SCHEMA,
        "pack_id": clean_pack,
        "max_challenges": max_challenges,
        "challenge_count": len(challenges),
        "weakness_summary": {
            "weak_bullet_ids": [wb["bullet_id"] for wb in weak_bullets],
            "failure_modes": [{"mode": m, "count": c} for m, c in failure_modes],
            "reject_case_ids": [str(c.get("case_id", "")) for c in reject_cases if c.get("case_id")],
        },
        "challenges": challenges,
    }


def _episode_passed(ep: Mapping[str, Any]) -> bool:
    if "passed" in ep and ep["passed"] is not None:
        return bool(ep["passed"])
    status = str(ep.get("status") or "").strip().lower()
    return status in {"passed", "completed", "admit", "ok", "success"}


def _as_str_set(raw: Any) -> set[str]:
    if raw is None:
        return set()
    if isinstance(raw, str):
        return {raw.strip()} if raw.strip() else set()
    if isinstance(raw, Sequence):
        return {str(x).strip() for x in raw if str(x).strip()}
    return set()


def _episode_leaves_dirty_state(
    ep: Mapping[str, Any],
    active_premises: set[str],
) -> tuple[bool, set[str], list[str]]:
    """Update active unretired workspace premises after `ep` and return (is_dirty, active_set, reasons)."""
    next_premises = set(active_premises)
    next_premises.update(_as_str_set(ep.get("premises_added")))
    next_premises.update(_as_str_set(ep.get("active_premises")))

    explicit_unretired = ep.get("unretired_premises")
    if isinstance(explicit_unretired, int) and not isinstance(explicit_unretired, bool):
        if explicit_unretired > 0:
            next_premises.update({f"unretired_{i}" for i in range(explicit_unretired)})
    else:
        next_premises.update(_as_str_set(explicit_unretired))

    retired = _as_str_set(ep.get("premises_retired")) | _as_str_set(ep.get("retired_premises"))
    next_premises -= retired

    cleaned_all = bool(
        ep.get("workspace_cleaned")
        or ep.get("state_cleaned")
        or ep.get("state_reset")
        or ep.get("premises_retired_all")
        or (ep.get("premise_retired") is True and not explicit_unretired)
    )
    if cleaned_all:
        next_premises.clear()

    reasons: list[str] = []
    if next_premises:
        reasons.append("unretired_premises")
    if bool(ep.get("premise_pollution")):
        reasons.append("premise_pollution")
    if bool(
        ep.get("dirty_state")
        or ep.get("dirty_workspace")
        or ep.get("stale_state")
        or ep.get("stale_artifacts")
        or ep.get("contaminated_state")
    ):
        reasons.append("dirty_workspace_state")
    if ep.get("premise_retired") is False:
        reasons.append("premise_not_retired")
    if ep.get("state_cleaned") is False or ep.get("workspace_cleaned") is False:
        reasons.append("workspace_not_cleaned")

    return len(reasons) > 0, next_premises, reasons


def _has_explicit_contamination_failure(ep: Mapping[str, Any]) -> bool:
    if bool(ep.get("negative_transfer") or ep.get("contaminated_by_prior")):
        return True
    raw_failures = ep.get("failures") or ()
    if isinstance(raw_failures, str):
        raw_failures = [raw_failures]
    if isinstance(raw_failures, Sequence):
        for item in raw_failures:
            up = str(item).upper()
            if any(
                tok in up
                for tok in (
                    "POLLUTION",
                    "DIRTY_STATE",
                    "DIRTY_WORKSPACE",
                    "NEGATIVE_TRANSFER",
                    "STALE_PREMISE",
                    "UNRETIRED_PREMISE",
                )
            ):
                return True
    return False


def evaluate_evolink_stream(
    stream_episodes: Sequence[Mapping[str, Any]],
    *,
    baseline_stateless: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Evaluate an ordered stateful EvoLink-Bench task stream for cross-episode negative transfer."""
    if not isinstance(stream_episodes, Sequence) or isinstance(stream_episodes, (str, bytes)):
        raise ValueError("stream_episodes must be a sequence of episode dicts")

    stateless_lookup: dict[str, bool] = {}
    if baseline_stateless is not None:
        if not isinstance(baseline_stateless, Mapping):
            raise ValueError("baseline_stateless must be a mapping of task_id -> bool")
        for key, val in baseline_stateless.items():
            stateless_lookup[str(key).strip()] = bool(val)

    total = len(stream_episodes)
    if total == 0:
        return {
            "ok": True,
            "schema": EVOLINK_STREAM_SCHEMA,
            "total_episodes": 0,
            "passed_episodes": 0,
            "stream_pass_rate": 0.0,
            "negative_transfer_events": [],
            "negative_transfer_count": 0,
            "negative_transfer_rate": 0.0,
            "recovery_opportunities": 0,
            "clean_recoveries": 0,
            "clean_recovery_rate": 1.0,
            "contamination_verdict": "CLEAN_ISOLATION",
        }

    passed_count = 0
    negative_transfer_events: list[dict[str, Any]] = []
    recovery_opportunities = 0
    clean_recoveries = 0

    prev_passed = True
    prev_dirty = False
    prev_dirty_reasons: list[str] = []
    active_premises: set[str] = set()

    for idx, raw_ep in enumerate(stream_episodes):
        ep_map: Mapping[str, Any]
        if hasattr(raw_ep, "to_dict") and callable(raw_ep.to_dict):
            ep_map = raw_ep.to_dict()
        elif isinstance(raw_ep, Mapping):
            ep_map = raw_ep
        else:
            raise ValueError(f"stream_episodes[{idx}] must be a mapping or EpisodeBundle")

        task_id = str(
            ep_map.get("task_id") or ep_map.get("episode_id") or ep_map.get("id") or f"step_{idx:02d}"
        ).strip()
        episode_id = str(ep_map.get("episode_id") or task_id).strip()
        passed = _episode_passed(ep_map)
        if passed:
            passed_count += 1

        stateless_passed: bool | None = None
        if task_id in stateless_lookup:
            stateless_passed = stateless_lookup[task_id]
        elif episode_id in stateless_lookup:
            stateless_passed = stateless_lookup[episode_id]
        elif "stateless_passed" in ep_map and ep_map["stateless_passed"] is not None:
            stateless_passed = bool(ep_map["stateless_passed"])
        elif (
            "baseline_stateless_passed" in ep_map
            and ep_map["baseline_stateless_passed"] is not None
        ):
            stateless_passed = bool(ep_map["baseline_stateless_passed"])

        inherited_premises = sorted(active_premises)
        is_recovery_opportunity = idx > 0 and (not prev_passed or prev_dirty)
        if is_recovery_opportunity:
            recovery_opportunities += 1

        causes: list[str] = []
        if not passed:
            if stateless_passed is True:
                causes.append("stateless_regression")
            if idx > 0 and prev_dirty:
                causes.append("preceding_unretired_premise_or_dirty_state")
            if _has_explicit_contamination_failure(ep_map):
                causes.append("explicit_contamination_failure")

        if causes:
            negative_transfer_events.append(
                {
                    "step_index": idx,
                    "task_id": task_id,
                    "episode_id": episode_id,
                    "causes": causes,
                    "stateless_passed": stateless_passed,
                    "inherited_dirty_reasons": list(prev_dirty_reasons) if idx > 0 else [],
                    "inherited_unretired_premises": inherited_premises,
                }
            )

        out_dirty, next_premises, out_dirty_reasons = _episode_leaves_dirty_state(
            ep_map, active_premises
        )
        if is_recovery_opportunity and passed and not _has_explicit_contamination_failure(ep_map):
            clean_recoveries += 1

        prev_passed = passed
        prev_dirty = out_dirty
        prev_dirty_reasons = out_dirty_reasons
        active_premises = next_premises

    stream_pass_rate = passed_count / total
    negative_transfer_rate = len(negative_transfer_events) / total
    clean_recovery_rate = (
        (clean_recoveries / recovery_opportunities) if recovery_opportunities > 0 else 1.0
    )
    verdict = (
        "NEGATIVE_TRANSFER_DETECTED"
        if len(negative_transfer_events) > 0
        else "CLEAN_ISOLATION"
    )

    return {
        "ok": True,
        "schema": EVOLINK_STREAM_SCHEMA,
        "total_episodes": total,
        "passed_episodes": passed_count,
        "stream_pass_rate": round(stream_pass_rate, 6),
        "negative_transfer_events": negative_transfer_events,
        "negative_transfer_count": len(negative_transfer_events),
        "negative_transfer_rate": round(negative_transfer_rate, 6),
        "recovery_opportunities": recovery_opportunities,
        "clean_recoveries": clean_recoveries,
        "clean_recovery_rate": round(clean_recovery_rate, 6),
        "contamination_verdict": verdict,
    }
