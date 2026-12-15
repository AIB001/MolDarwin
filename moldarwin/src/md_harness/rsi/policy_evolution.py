"""Level-2 Quantitative Active-Discovery Policy & Offline Pareto Evolution Engine.

Complements Level-3 open-ended Meta-Evolution (prose playbooks) by providing a
deterministic, executable active-learning acquisition policy (`md-acquisition-policy/1`)
shared identically between:
  1. Live runtime execution via `md-sar acquire` (zero train/serve skew), and
  2. Offline Leave-One-Campaign-Out (LOCO) evolutionary optimization & Pareto Ratchet
     over L0-verified historical campaign bundles.

Pure Python 3.10+ stdlib at import time (RDKit fingerprints loaded lazily when used).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from md_harness.rsi.meta_evolution import is_l0_corrupted_trace

ACQUISITION_POLICY_SCHEMA = "md-acquisition-policy/1"
POLICY_EVOLUTION_AUDIT_SCHEMA = "md-rsi-policy-evolution-audit/1"

DEFAULT_ACQUISITION_POLICY: dict[str, Any] = {
    "schema": ACQUISITION_POLICY_SCHEMA,
    "policy_id": "default_v1",
    "batch_size": 5,
    "explore_fraction": 0.30,
    "ucb_beta": 0.65,
    "sim_power": 3.0,
    "local_mmp_weight": 0.45,
    "local_mmp_sim_min": 0.50,
    "local_mmp_sim_max": 0.94,
    "plateau_patience_queries": 8,
    "plateau_min_gain": 0.25,
    "plateau_escape_quota": 3,
    "intra_batch_diversity_weight": 0.35,
    "scaffold_cap_per_batch": 2,
    "qed_floor": 0.40,
    "exclude_pains": True,
}

# Bounded safe search ranges for L2 coordinate evolution (never alters hard chemical gates!)
_MUTATION_GRID: dict[str, tuple[Any, ...]] = {
    "explore_fraction": (0.20, 0.30, 0.40),
    "ucb_beta": (0.35, 0.65, 1.00, 1.40),
    "sim_power": (2.0, 3.0, 4.5),
    "local_mmp_weight": (0.0, 0.35, 0.65, 1.00),
    "plateau_patience_queries": (6, 8, 12),
    "intra_batch_diversity_weight": (0.15, 0.35, 0.60),
    "scaffold_cap_per_batch": (1, 2, 3),
}


def _utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def normalize_acquisition_policy(raw: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge partial policy overrides onto canonical defaults with bounded validation."""
    pol = copy.deepcopy(DEFAULT_ACQUISITION_POLICY)
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            if k in pol and v is not None:
                pol[k] = v
    pol["schema"] = ACQUISITION_POLICY_SCHEMA
    pol["batch_size"] = max(1, min(15, int(pol["batch_size"])))
    pol["explore_fraction"] = max(0.0, min(0.80, float(pol["explore_fraction"])))
    pol["ucb_beta"] = max(0.0, min(3.0, float(pol["ucb_beta"])))
    pol["sim_power"] = max(1.0, min(8.0, float(pol["sim_power"])))
    pol["local_mmp_weight"] = max(0.0, min(2.0, float(pol["local_mmp_weight"])))
    pol["local_mmp_sim_min"] = max(0.20, min(0.90, float(pol["local_mmp_sim_min"])))
    pol["local_mmp_sim_max"] = max(pol["local_mmp_sim_min"] + 0.02, min(0.99, float(pol["local_mmp_sim_max"])))
    pol["plateau_patience_queries"] = max(3, min(20, int(pol["plateau_patience_queries"])))
    pol["plateau_min_gain"] = max(0.05, min(2.0, float(pol["plateau_min_gain"])))
    pol["plateau_escape_quota"] = max(1, min(10, int(pol["plateau_escape_quota"])))
    pol["intra_batch_diversity_weight"] = max(0.0, min(2.0, float(pol["intra_batch_diversity_weight"])))
    pol["scaffold_cap_per_batch"] = max(1, min(10, int(pol["scaffold_cap_per_batch"])))
    pol["qed_floor"] = max(0.0, min(0.95, float(pol["qed_floor"])))
    pol["exclude_pains"] = bool(pol["exclude_pains"])
    return pol


def smiles_shingle_fp(smiles: str, k: int = 3) -> frozenset[str]:
    """Deterministic pure-Python fallback fingerprint set when RDKit bit vectors are absent."""
    s = str(smiles or "").strip()
    if not s:
        return frozenset()
    if len(s) <= k:
        return frozenset({s})
    return frozenset(s[i : i + k] for i in range(len(s) - k + 1))


_RDKIT_DATASTRUCTS: Any = None
_RDKIT_CHECKED: bool = False


def _get_rdkit_datastructs() -> Any:
    global _RDKIT_DATASTRUCTS, _RDKIT_CHECKED
    if not _RDKIT_CHECKED:
        _RDKIT_CHECKED = True
        try:
            from rdkit import DataStructs as _ds

            _RDKIT_DATASTRUCTS = _ds
        except Exception:
            _RDKIT_DATASTRUCTS = None
    return _RDKIT_DATASTRUCTS


def fp_tanimoto(fp_a: Any, fp_b: Any) -> float:
    """Compute Tanimoto similarity seamlessly across RDKit ExplicitBitVect or Python sets."""
    if fp_a is None or fp_b is None:
        return 0.0
    if isinstance(fp_a, (set, frozenset)) and isinstance(fp_b, (set, frozenset)):
        if not fp_a and not fp_b:
            return 0.0
        inter = len(fp_a & fp_b)
        union = len(fp_a | fp_b)
        return float(inter) / float(union) if union else 0.0
    ds = _get_rdkit_datastructs()
    if ds is None:
        return 0.0
    return float(ds.TanimotoSimilarity(fp_a, fp_b))


def bulk_fp_tanimoto(query_fp: Any, ref_fps: Sequence[Any]) -> list[float]:
    """Vectorized bulk Tanimoto similarity (C++ RDKit BulkTanimotoSimilarity when available)."""
    if query_fp is None or not ref_fps:
        return [0.0] * len(ref_fps)
    if isinstance(query_fp, (set, frozenset)):
        if not query_fp:
            return [0.0] * len(ref_fps)
        out: list[float] = []
        for rf in ref_fps:
            if not rf:
                out.append(0.0)
            else:
                inter = len(query_fp & rf)
                union = len(query_fp | rf)
                out.append(float(inter) / float(union) if union else 0.0)
        return out
    ds = _get_rdkit_datastructs()
    if ds is None:
        return [0.0] * len(ref_fps)
    if all(rf is not None for rf in ref_fps):
        return [float(x) for x in ds.BulkTanimotoSimilarity(query_fp, list(ref_fps))]
    return [float(ds.TanimotoSimilarity(query_fp, rf)) if rf is not None else 0.0 for rf in ref_fps]


def _detect_plateau(
    observed_items: Sequence[Mapping[str, Any]],
    *,
    patience_queries: int,
    min_gain: float,
) -> dict[str, Any]:
    """Detect whether recent non-seed queries have plateaued without meaningful clean potency gain."""
    non_seed = [o for o in observed_items if not bool(o.get("is_seed", False))]
    n_obs = len(non_seed)
    if n_obs < patience_queries:
        return {"plateau_detected": False, "recent_gain": None, "n_non_seed": n_obs}

    vals = [float(o.get("value", o.get("pchembl", 0.0)) or 0.0) for o in non_seed]
    # Running best clean potency before the last `patience_queries` window vs now
    prior_best = max(vals[:-patience_queries]) if n_obs > patience_queries else vals[0]
    cur_best = max(vals)
    gain = cur_best - prior_best
    return {
        "plateau_detected": gain < float(min_gain),
        "recent_gain": round(gain, 4),
        "n_non_seed": n_obs,
    }


def select_acquisition_batch(
    pool_items: Sequence[Mapping[str, Any]],
    observed_items: Sequence[Mapping[str, Any]],
    policy: Mapping[str, Any] | None = None,
    *,
    total_budget: int = 30,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Deterministic budgeted active-learning acquisition kernel shared by runtime and L2 evolution.

    Each item in ``pool_items`` provides:
      ``compound_id``, ``smiles`` (optional), ``scaffold``, ``fp`` (RDKit BitVect or frozenset),
      ``qed`` (optional), ``pains`` (optional bool).
    Each item in ``observed_items`` provides:
      ``compound_id``, ``value`` (or ``pchembl``), ``fp``, ``scaffold`` (optional),
      ``is_seed`` (optional bool), ``clean`` (optional bool, default True).
    """
    pol = normalize_acquisition_policy(policy)
    req_batch = int(batch_size) if batch_size is not None else int(pol["batch_size"])

    observed_ids = {str(o.get("compound_id") or "") for o in observed_items if o.get("compound_id")}
    non_seed_obs = [o for o in observed_items if not bool(o.get("is_seed", False))]
    rem_budget = max(0, int(total_budget) - len(non_seed_obs))
    k_pick = min(max(0, req_batch), rem_budget)

    # Filter unmeasured clean pool items
    candidates: list[dict[str, Any]] = []
    n_pains_filtered = 0
    n_qed_filtered = 0
    for raw in pool_items:
        cid = str(raw.get("compound_id") or "").strip()
        if not cid or cid in observed_ids:
            continue
        if pol["exclude_pains"] and bool(raw.get("pains", False)):
            n_pains_filtered += 1
            continue
        qed_raw = raw.get("qed")
        if qed_raw is not None and float(qed_raw) < float(pol["qed_floor"]):
            n_qed_filtered += 1
            continue
        fp = raw.get("fp")
        if fp is None and raw.get("smiles"):
            fp = smiles_shingle_fp(str(raw["smiles"]))
        candidates.append(
            {
                "compound_id": cid,
                "scaffold": str(raw.get("scaffold") or raw.get("murcko_scaffold") or cid),
                "qed": float(qed_raw) if qed_raw is not None else 0.5,
                "mw": float(raw["mw"]) if raw.get("mw") is not None else None,
                "fp": fp,
            }
        )

    if not candidates or not k_pick:
        return {
            "ok": True,
            "schema": "md-sar-acquire/1",
            "policy_id": pol["policy_id"],
            "phase": "exhausted",
            "plateau_detected": False,
            "remaining_budget": rem_budget,
            "selected_batch": [],
            "pool_stats": {
                "eligible_unmeasured": len(candidates),
                "filtered_pains": n_pains_filtered,
                "filtered_low_qed": n_qed_filtered,
            },
        }

    # Build observed reference list (with fallback fingerprints if needed)
    obs_list: list[dict[str, Any]] = []
    for o in observed_items:
        fp = o.get("fp")
        if fp is None and o.get("smiles"):
            fp = smiles_shingle_fp(str(o["smiles"]))
        val = float(o.get("value", o.get("pchembl", 0.0)) or 0.0)
        obs_list.append(
            {
                "compound_id": str(o.get("compound_id") or ""),
                "value": val,
                "fp": fp,
                "scaffold": str(o.get("scaffold") or o.get("murcko_scaffold") or ""),
                "clean": bool(o.get("clean", True)),
                "is_seed": bool(o.get("is_seed", False)),
            }
        )
    obs_clean = [o for o in obs_list if o["clean"]] or obs_list
    best_obs = max(obs_clean, key=lambda x: x["value"]) if obs_clean else None
    obs_scaffolds = {o["scaffold"] for o in obs_list if o["scaffold"]}

    explore_quota = int(round(float(total_budget) * float(pol["explore_fraction"])))
    plateau_info = _detect_plateau(
        obs_list,
        patience_queries=int(pol["plateau_patience_queries"]),
        min_gain=float(pol["plateau_min_gain"]),
    )
    in_explore = len(non_seed_obs) < explore_quota
    in_plateau = (not in_explore) and bool(plateau_info["plateau_detected"])
    phase = "explore" if in_explore else ("plateau_escape" if in_plateau else "exploit_ucb")

    # Compute kernel surrogate (mu, sigma) and local MMP analog signal for every candidate
    p_pow = float(pol["sim_power"])
    mmp_lo = float(pol["local_mmp_sim_min"])
    mmp_hi = float(pol["local_mmp_sim_max"])
    mmp_w = float(pol["local_mmp_weight"])
    beta = float(pol["ucb_beta"])
    best_val = best_obs["value"] if best_obs else 0.0
    prior_mean = (sum(o["value"] for o in obs_list) / len(obs_list)) if obs_list else 6.0

    obs_fps = [o["fp"] for o in obs_list]
    obs_vals = [o["value"] for o in obs_list]
    best_obs_idx = obs_list.index(best_obs) if best_obs is not None else -1

    # Flip BulkTanimotoSimilarity axis: |obs| C++ bulk calls across all N candidates
    # instead of N calls across tiny obs_fps (10-30x faster with identical floats).
    cand_fps = [c["fp"] for c in candidates]
    sim_by_obs: list[list[float]] = (
        [bulk_fp_tanimoto(ofp, cand_fps) for ofp in obs_fps] if obs_list and cand_fps else []
    )

    scored: list[dict[str, Any]] = []
    for c_idx, c in enumerate(candidates):
        if obs_list:
            sims = [row[c_idx] for row in sim_by_obs]
            max_sim = max(sims)
            nearest_idx = sims.index(max_sim)
            nearest_id = obs_list[nearest_idx]["compound_id"]
            sim_best = sims[best_obs_idx] if best_obs_idx >= 0 else 0.0

            weights = [(s + 1e-4) ** p_pow for s in sims]
            w_tot = sum(weights)
            mu = sum(w * v for w, v in zip(weights, obs_vals)) / w_tot

            # Uncertainty combines distance to observed chemical space + local neighbor dispersion
            var_loc = sum(w * ((v - mu) ** 2) for w, v in zip(weights, obs_vals)) / w_tot
            sigma = (1.0 - max_sim) + 0.35 * math.sqrt(max(0.0, var_loc))
        else:
            max_sim = 0.0
            nearest_id = None
            sim_best = 0.0
            mu = prior_mean
            sigma = 1.0

        # Local MMP/analog signal around current best verified lead (peaked inside [mmp_lo, mmp_hi])
        mmp_bonus = 0.0
        if best_obs is not None and not best_obs["is_seed"] and mmp_lo <= sim_best <= mmp_hi:
            # Smooth bump highest near high-similarity single-point modifications
            mmp_bonus = (sim_best - mmp_lo) / max(1e-6, (mmp_hi - mmp_lo))

        ucb_score = mu + beta * sigma + mmp_w * mmp_bonus
        scored.append(
            {
                **c,
                "pred_mu": round(mu, 4),
                "pred_sigma": round(sigma, 4),
                "max_sim_observed": round(max_sim, 4),
                "sim_to_best_hit": round(sim_best, 4),
                "mmp_bonus": round(mmp_bonus, 4),
                "ucb_score": round(ucb_score, 4),
                "nearest_observed": nearest_id,
                "unseen_scaffold": c["scaffold"] not in obs_scaffolds,
            }
        )

    # Greedy submodular batch construction with intra-batch diversity penalty & scaffold cap
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    batch_scaf_counts: dict[str, int] = {}
    div_w = float(pol["intra_batch_diversity_weight"])
    scaf_cap = int(pol["scaffold_cap_per_batch"])
    escape_slots = int(pol["plateau_escape_quota"]) if in_plateau else 0

    # Maintain incremental max_sim_to_batch per candidate (1 BulkTanimoto call per selected slot = O(B*N)!)
    max_sim_to_batch = [0.0] * len(scored)
    scored_fps = [item["fp"] for item in scored]

    for slot_idx in range(min(k_pick, len(scored))):
        use_diversity_slot = in_explore or (slot_idx < escape_slots)
        best_idx = -1
        best_obj = -1e18

        for idx, item in enumerate(scored):
            cid = item["compound_id"]
            if cid in selected_ids:
                continue
            scaf = item["scaffold"]
            # Enforce scaffold diversity cap unless no other candidates remain
            if batch_scaf_counts.get(scaf, 0) >= scaf_cap:
                continue
            max_sim_batch = max_sim_to_batch[idx]
            if use_diversity_slot:
                # MaxMin distance to BOTH observed set and already-selected batch members,
                # strongly favoring unseen Bemis-Murcko scaffolds with healthy QED.
                min_dist = 1.0 - max(item["max_sim_observed"], max_sim_batch)
                scaf_novelty = 0.25 if (item["unseen_scaffold"] and batch_scaf_counts.get(scaf, 0) == 0) else 0.0
                obj = min_dist + scaf_novelty + 0.12 * item["qed"] + 0.03 * (item["pred_mu"] - prior_mean)
            else:
                obj = item["ucb_score"] - div_w * max_sim_batch

            if obj > best_obj:
                best_obj = obj
                best_idx = idx

        # Fallback if scaffold cap excluded all remaining candidates
        if best_idx < 0:
            rem_idxs = [i for i, x in enumerate(scored) if x["compound_id"] not in selected_ids]
            if not rem_idxs:
                break
            best_idx = max(rem_idxs, key=lambda i: scored[i]["ucb_score"])
            best_obj = scored[best_idx]["ucb_score"]

        best_cand = scored[best_idx]
        rationale: list[str] = []
        if use_diversity_slot:
            rationale.append("maxmin_scaffold_explore" if in_explore else "plateau_escape_scaffold_hop")
        else:
            rationale.append("ucb_surrogate_exploit")
            if best_cand["mmp_bonus"] > 0.0:
                rationale.append("local_mmp_analog")

        selected.append(best_cand)
        selected_ids.add(best_cand["compound_id"])
        batch_scaf_counts[best_cand["scaffold"]] = batch_scaf_counts.get(best_cand["scaffold"], 0) + 1
        best_cand["_selection_obj"] = round(best_obj, 4)
        best_cand["_rationale"] = rationale

        # Incremental C++ bulk update of max_sim_to_batch against newly chosen candidate
        if slot_idx + 1 < min(k_pick, len(scored)):
            new_sims = bulk_fp_tanimoto(best_cand["fp"], scored_fps)
            for j, sv in enumerate(new_sims):
                if sv > max_sim_to_batch[j]:
                    max_sim_to_batch[j] = sv

    out_batch = [
        {
            "compound_id": s["compound_id"],
            "scaffold": s["scaffold"][:64],
            "qed": round(s["qed"], 3),
            "mw": s["mw"],
            "pred_mu": s["pred_mu"],
            "pred_sigma": s["pred_sigma"],
            "ucb_score": s["ucb_score"],
            "selection_objective": s["_selection_obj"],
            "max_sim_observed": s["max_sim_observed"],
            "sim_to_best_hit": s["sim_to_best_hit"],
            "nearest_observed": s["nearest_observed"],
            "unseen_scaffold": s["unseen_scaffold"],
            "rationale_tags": s["_rationale"],
        }
        for s in selected
    ]

    return {
        "ok": True,
        "schema": "md-sar-acquire/1",
        "policy_id": pol["policy_id"],
        "phase": phase,
        "plateau_detected": bool(plateau_info["plateau_detected"]),
        "plateau_recent_gain": plateau_info["recent_gain"],
        "n_non_seed_observed": len(non_seed_obs),
        "explore_quota": explore_quota,
        "remaining_budget": rem_budget,
        "best_observed": (
            {"compound_id": best_obs["compound_id"], "value": round(best_val, 4)}
            if best_obs is not None
            else None
        ),
        "selected_batch": out_batch,
        "pool_stats": {
            "eligible_unmeasured": len(candidates),
            "filtered_pains": n_pains_filtered,
            "filtered_low_qed": n_qed_filtered,
        },
    }


def replay_policy_on_campaign(
    campaign: Mapping[str, Any],
    policy: Mapping[str, Any],
    *,
    budget: int = 30,
) -> dict[str, Any]:
    """Deterministically replay a candidate acquisition policy on one historical campaign bundle.

    ``campaign`` provides:
      ``target_id``, ``pool`` (list of dicts with ``compound_id, smiles/fp, scaffold, qed, pains, pchembl``),
      ``seed`` (dict with ``compound_id, smiles/fp, pchembl``), ``top5_hit_threshold``.
    """
    pol = normalize_acquisition_policy(policy)
    pool = list(campaign.get("pool") or [])
    truth_by_id = {str(r["compound_id"]): r for r in pool if r.get("compound_id")}
    seed = campaign.get("seed") or {}
    obs: list[dict[str, Any]] = []
    if seed.get("compound_id"):
        obs.append(
            {
                "compound_id": str(seed["compound_id"]),
                "value": float(seed.get("pchembl", seed.get("value", 5.5))),
                "fp": seed.get("fp") or smiles_shingle_fp(str(seed.get("smiles") or "")),
                "scaffold": str(seed.get("scaffold") or seed.get("murcko_scaffold") or ""),
                "clean": True,
                "is_seed": True,
            }
        )

    best_clean_so_far = float(seed.get("pchembl", seed.get("value", 5.5)))
    curve: list[float] = []
    clean_queries = 0
    total_queries = 0

    while total_queries < int(budget):
        step = select_acquisition_batch(
            pool,
            obs,
            pol,
            total_budget=budget,
            batch_size=min(int(pol["batch_size"]), int(budget) - total_queries),
        )
        batch = step.get("selected_batch") or []
        if not batch:
            break
        for pick in batch:
            cid = str(pick["compound_id"])
            rec = truth_by_id.get(cid)
            if rec is None:
                continue
            val = float(rec.get("pchembl", rec.get("value", 0.0)))
            is_clean = (not bool(rec.get("pains", False))) and (
                rec.get("qed") is None or float(rec["qed"]) >= float(pol["qed_floor"])
            )
            obs.append(
                {
                    "compound_id": cid,
                    "value": val,
                    "fp": rec.get("fp") or smiles_shingle_fp(str(rec.get("smiles") or "")),
                    "scaffold": str(rec.get("scaffold") or rec.get("murcko_scaffold") or ""),
                    "clean": is_clean,
                    "is_seed": False,
                }
            )
            total_queries += 1
            if is_clean:
                clean_queries += 1
                if val > best_clean_so_far:
                    best_clean_so_far = val
            curve.append(best_clean_so_far)
            if total_queries >= int(budget):
                break

    thr = float(campaign.get("top5_hit_threshold", 9.0))
    auc = (sum(curve) / len(curve)) if curve else best_clean_so_far
    return {
        "target_id": str(campaign.get("target_id") or "unknown"),
        "queries_used": total_queries,
        "best_clean_pchembl": round(best_clean_so_far, 4),
        "hit_top5_clean": best_clean_so_far >= thr,
        "learning_curve_auc": round(auc, 4),
        "clean_compliance_rate": round(clean_queries / max(1, total_queries), 4),
    }


def _evaluate_policy_suite(
    campaigns: Sequence[Mapping[str, Any]],
    policy: Mapping[str, Any],
    *,
    budget: int,
) -> dict[str, Any]:
    rows = [replay_policy_on_campaign(c, policy, budget=budget) for c in campaigns]
    n = max(1, len(rows))
    top5 = sum(1 for r in rows if r["hit_top5_clean"]) / n
    best = sum(r["best_clean_pchembl"] for r in rows) / n
    auc = sum(r["learning_curve_auc"] for r in rows) / n
    clean = sum(r["clean_compliance_rate"] for r in rows) / n
    # Multi-objective Pareto scalar (all metrics normalized to comparable scale)
    composite = 0.40 * top5 + 0.35 * (best / 10.0) + 0.25 * (auc / 10.0)
    return {
        "n_campaigns": len(rows),
        "top5_hit_rate": round(top5, 4),
        "mean_best_clean": round(best, 4),
        "mean_learning_curve_auc": round(auc, 4),
        "mean_clean_compliance": round(clean, 4),
        "pareto_composite": round(composite, 5),
        "per_campaign": rows,
    }


def evolve_acquisition_policy(
    train_campaigns: Sequence[Mapping[str, Any]],
    *,
    incumbent_policy: Mapping[str, Any] | None = None,
    budget: int = 30,
    max_rounds: int = 2,
    min_improvement: float = 0.002,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Level-2 Offline Policy Evolution with L0 Trace Quarantine & Strict Pareto Ratchet.

    Optimizes quantitative acquisition policy hyperparameters strictly on L0-verified
    historical campaigns, promoting a mutation ONLY when it improves the multi-objective
    Pareto score without regressing clean compliance or worst-case target performance.
    """
    verified: list[Mapping[str, Any]] = []
    quarantined_ids: list[str] = []
    for c in train_campaigns:
        if is_l0_corrupted_trace(c):
            quarantined_ids.append(str(c.get("target_id") or "unknown"))
        else:
            verified.append(c)

    cur_pol = normalize_acquisition_policy(incumbent_policy)
    if not verified:
        audit = {
            "schema": POLICY_EVOLUTION_AUDIT_SCHEMA,
            "generated_utc": _utc_iso(),
            "n_verified_campaigns": 0,
            "quarantined_campaigns": quarantined_ids,
            "promoted": False,
            "reason": "NO_L0_VERIFIED_CAMPAIGNS",
        }
        return cur_pol, audit

    base_eval = _evaluate_policy_suite(verified, cur_pol, budget=budget)
    best_pol = copy.deepcopy(cur_pol)
    best_eval = base_eval
    accepted_mutations: list[dict[str, Any]] = []
    candidates_evaluated = 1

    for rnd in range(1, max(1, int(max_rounds)) + 1):
        round_improved = False
        for param, grid in _MUTATION_GRID.items():
            best_param_val = best_pol[param]
            for cand_val in grid:
                if cand_val == best_pol[param]:
                    continue
                trial_pol = copy.deepcopy(best_pol)
                trial_pol[param] = cand_val
                trial_eval = _evaluate_policy_suite(verified, trial_pol, budget=budget)
                candidates_evaluated += 1

                # Strict Cross-Campaign Pareto Ratchet:
                # 1. Non-regressing clean compliance
                # 2. No single-campaign catastrophic collapse (> 0.35 pChEMBL)
                # 3. Cross-campaign consistency: must improve at least as many campaigns as it hurts
                #    (prevents overfitting a single lucky target on small training sets!)
                no_clean_reg = trial_eval["mean_clean_compliance"] >= best_eval["mean_clean_compliance"] - 1e-6
                deltas = [
                    (t["best_clean_pchembl"] - b["best_clean_pchembl"])
                    + 0.5 * (t["learning_curve_auc"] - b["learning_curve_auc"])
                    for b, t in zip(best_eval["per_campaign"], trial_eval["per_campaign"])
                ]
                worst_drop = max(
                    (b["best_clean_pchembl"] - t["best_clean_pchembl"])
                    for b, t in zip(best_eval["per_campaign"], trial_eval["per_campaign"])
                )
                n_helped = sum(1 for d in deltas if d > 0.02)
                n_hurt = sum(1 for d in deltas if d < -0.02)
                gain = trial_eval["pareto_composite"] - best_eval["pareto_composite"]
                if (
                    no_clean_reg
                    and worst_drop <= 0.35
                    and n_helped >= n_hurt
                    and n_helped >= 1
                    and gain >= float(min_improvement)
                ):
                    accepted_mutations.append(
                        {
                            "round": rnd,
                            "param": param,
                            "old_value": best_param_val,
                            "new_value": cand_val,
                            "pareto_gain": round(gain, 5),
                            "top5_hit_rate": trial_eval["top5_hit_rate"],
                            "mean_best_clean": trial_eval["mean_best_clean"],
                            "mean_auc": trial_eval["mean_learning_curve_auc"],
                        }
                    )
                    best_pol = trial_pol
                    best_eval = trial_eval
                    best_param_val = cand_val
                    round_improved = True
        if not round_improved:
            break

    promoted = len(accepted_mutations) > 0
    if promoted:
        digest = hashlib.sha256(
            json.dumps({k: best_pol[k] for k in sorted(_MUTATION_GRID)}, sort_keys=True).encode()
        ).hexdigest()[:8]
        best_pol["policy_id"] = f"l2_evolved_{digest}"
    best_pol["evolved_utc"] = _utc_iso()
    best_pol["verified_campaigns_count"] = len(verified)
    best_pol["policy_sha256"] = hashlib.sha256(
        json.dumps(best_pol, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    audit = {
        "schema": POLICY_EVOLUTION_AUDIT_SCHEMA,
        "generated_utc": _utc_iso(),
        "n_verified_campaigns": len(verified),
        "n_quarantined_campaigns": len(quarantined_ids),
        "quarantined_campaigns": sorted(quarantined_ids),
        "candidates_evaluated": candidates_evaluated,
        "promoted": promoted,
        "accepted_mutations": accepted_mutations,
        "baseline_metrics": {k: v for k, v in base_eval.items() if k != "per_campaign"},
        "evolved_metrics": {k: v for k, v in best_eval.items() if k != "per_campaign"},
        "policy_id": best_pol["policy_id"],
        "policy_sha256": best_pol["policy_sha256"],
    }
    return best_pol, audit
