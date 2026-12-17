"""MolCat Native Screening Engine: Content-Addressed Caching, Batched Multi-Mol GPU Rescoring,
L2 Engine-Weighted Consensus, Conditional Shortcut Debiasing & Causal Funnel Trace Emission.

Completes MolCat as a first-class deterministic scientific subsystem directly coupled to:
  - `md-gpu plan --workload docking` (hardware-adaptive batched execution)
  - `md-verifier verify-unified` (emits standardized `EvidenceAtom` records)
  - `md-verifier path-diff` (emits per-molecule `funnel_trace.jsonl` for RSI causal proofs)
  - `md-bridge cat-to-prism` (consumes L2 `router_calibration.json` `engine_weights` + CIs)

Pure Python 3.10+ stdlib at import time (RDKit/PoseBusters/GNINA loaded lazily only when invoked).
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .evidence_contracts import REPORT_SCHEMA as SCREENING_ENGINE_SCHEMA
from .evidence_contracts import CONTRACT_CARDS, engine_coverage, observed_checks
from .evidence_contracts import finite_score as _finite

FUNNEL_TRACE_SCHEMA = "molcat-funnel-trace/1"


def _utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def compute_content_cache_key(
    *,
    receptor_sha256: str,
    ligand_sha256: str,
    protocol_params: Mapping[str, Any],
) -> str:
    """Deterministic SHA-256 cache key so identical (receptor, ligand, protocol) never recomputes."""
    blob = json.dumps(
        {
            "receptor_sha256": str(receptor_sha256),
            "ligand_sha256": str(ligand_sha256),
            "protocol": dict(protocol_params),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class ContentAddressedScreeningCache:
    """Lightweight on-disk JSON cache preventing redundant docking/rescoring across campaigns."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.root = Path(cache_dir).expanduser().resolve()

    def _entry_path(self, cache_key: str) -> Path:
        return self.root / cache_key[:2] / f"{cache_key}.json"

    def get(self, cache_key: str) -> dict[str, Any] | None:
        p = self._entry_path(cache_key)
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def put(self, cache_key: str, record: Mapping[str, Any]) -> Path:
        p = self._entry_path(cache_key)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"cache_key": cache_key, "cached_utc": _utc_iso(), "record": dict(record)}
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(p)
        return p


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    denom = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    return (sum(a * b for a, b in zip(dx, dy)) / denom) if denom > 1e-12 else 0.0


def _robust_median_mad(vals: Sequence[float], floor: float = 0.35) -> tuple[float, float]:
    if not vals:
        return 0.0, floor
    med = float(statistics.median(vals))
    abs_devs = [abs(x - med) for x in vals]
    mad = 1.4826 * float(statistics.median(abs_devs))
    return med, max(mad, float(floor))


def _quantile_bin_index(val: float, cuts: Sequence[float]) -> int:
    for idx, c in enumerate(cuts):
        if val <= c:
            return idx
    return len(cuts)


def _compute_quantile_cuts(vals: Sequence[float], n_bins: int) -> list[float]:
    if len(vals) < n_bins or n_bins <= 1:
        return []
    sv = sorted(vals)
    cuts: list[float] = []
    for k in range(1, n_bins):
        pos = int(round((k / float(n_bins)) * (len(sv) - 1)))
        cuts.append(sv[max(0, min(len(sv) - 1, pos))])
    return cuts


def score_and_route_library(
    candidates: Sequence[Mapping[str, Any]],
    *,
    router_calibration: Mapping[str, Any] | None = None,
    shortcut_r_threshold: float = 0.45,
    pass_threshold: float = -8.5,
    fail_threshold: float = -6.5,
    adaptive_conformal: bool = False,
    robust_scale_fusion: bool = True,
    trace_out: str | Path | None = None,
) -> dict[str, Any]:
    """Run MolCat's full auditable scoring, unsupervised stratified conditional shortcut debiasing,
    MAD scale-normalized consensus with top-tail agreement boost, symmetric Top-K PoseBusters
    tiering, uncertainty estimation, and causal `funnel_trace.jsonl` emission.

    Each candidate dict supports:
      `candidate_id`, `unidock_score` (kcal/mol, lower better), `gnina_cnn_affinity` (pK, higher better),
      `gnina_vina_score` (kcal/mol, lower better), `mw`, `clogp`, `pains_alert`,
      `posebusters_valid`, `pose_3d_explicit_h_valid`.
    Each row requires a finite configured engine result or an explicit fallback `score`.
    Ranked rows and traces identify the actual contributors in `score_sources`.
    """
    rows = [dict(c) for c in candidates]
    if not rows:
        return {"ok": True, "schema": SCREENING_ENGINE_SCHEMA, "candidate_count": 0, "ranked": []}

    # 1. Load optional L2 learned engine weights & conformal parameters
    cal_active = bool(
        isinstance(router_calibration, Mapping)
        and router_calibration.get("calibrated", True) is not False
        and router_calibration.get("ok", True) is not False
    )
    eng_weights: dict[str, float] = (
        {
            str(k): float(v)
            for k, v in (router_calibration.get("engine_weights") or {}).items()
            if _finite(v) is not None and float(v) > 0.0
        }
        if cal_active and isinstance(router_calibration, Mapping)
        else {}
    )
    eff_pass = float(router_calibration.get("pass_threshold", pass_threshold)) if cal_active and isinstance(router_calibration, Mapping) else float(pass_threshold)
    eff_fail = float(router_calibration.get("fail_threshold", fail_threshold)) if cal_active and isinstance(router_calibration, Mapping) else float(fail_threshold)
    sigma_floor = float(router_calibration.get("empirical_sigma_floor", 0.20)) if cal_active and isinstance(router_calibration, Mapping) else 0.20
    infl = max(1.0, float(router_calibration.get("uncertainty_inflation_factor", 1.0))) if cal_active and isinstance(router_calibration, Mapping) else 1.0
    z_val = float(router_calibration.get("z", 1.645)) if cal_active and isinstance(router_calibration, Mapping) else 1.645

    # Default balanced kcal/mol weights when no L2 engine_weights supplied
    active_weights = eng_weights or {"unidock_score": 0.35, "gnina_cnn_affinity": 0.65}
    kcal_scales = CONTRACT_CARDS["molcat"]["engine_kcal_scales"]

    unsupported = active_weights.keys() - kcal_scales.keys()
    if unsupported:
        raise ValueError(f"No energy scale for engine(s): {sorted(unsupported)}")

    if not all(map(math.isfinite, (eff_pass, eff_fail, sigma_floor, infl, z_val))) or (
        eff_pass > eff_fail or sigma_floor < 0 or z_val <= 0
    ):
        raise ValueError("Invalid energy cutoffs or uncertainty calibration")

    # 2. Compute MAD-robust scale-normalized consensus kcal/mol + inter-engine epistemic uncertainty
    per_engine_vals: dict[str, list[float]] = {ek: [] for ek in active_weights}
    for r in rows:
        for ek in active_weights:
            ev = _finite(r.get(ek))
            if ev is not None:
                per_engine_vals[ek].append(ev * kcal_scales[ek])

    use_mad_fusion = bool(
        robust_scale_fusion
        and len(rows) >= 6
        and sum(1 for vs in per_engine_vals.values() if len(vs) >= 6) >= 2
    )
    eng_stats: dict[str, tuple[float, float]] = {
        ek: _robust_median_mad(vs) for ek, vs in per_engine_vals.items() if vs
    }
    if use_mad_fusion:
        # Project fused robust z-scores back onto the weighted anchor kcal distribution
        # so downstream kcal thresholds remain physically calibrated across libraries.
        w_tot = sum(active_weights[ek] for ek in eng_stats)
        anchor_med = sum(active_weights[ek] * eng_stats[ek][0] for ek in eng_stats) / max(w_tot, 1e-9)
        anchor_mad = sum(active_weights[ek] * eng_stats[ek][1] for ek in eng_stats) / max(w_tot, 1e-9)
    else:
        anchor_med, anchor_mad = -7.5, 1.0

    base_kcal: list[float] = []
    for r in rows:
        parts: list[tuple[float, float]] = []
        sources: list[str] = []
        z_parts: list[tuple[float, float]] = []
        raw_vals: list[float] = []
        for ek, ew in active_weights.items():
            ev = _finite(r.get(ek))
            if ev is not None:
                sources.append(ek)
                kcal = ev * kcal_scales[ek]
                parts.append((ew, kcal))
                raw_vals.append(kcal)
                if use_mad_fusion and ek in eng_stats:
                    em, es = eng_stats[ek]
                    z_parts.append((ew, (kcal - em) / es))
            elif ek in r:
                r[ek] = None

        r["score_sources"] = sorted(sources)
        if "score" in r and _finite(r["score"]) is None:
            r["score"] = None

        fallback_err = _finite(r.get("uncertainty"))
        if r.get("uncertainty") is not None and (fallback_err is None or fallback_err < 0):
            raise ValueError("Expected finite nonnegative uncertainty in kcal/mol")
        if fallback_err is None:
            fallback_err = 0.25
        if use_mad_fusion and len(z_parts) >= 2:
            wsum = sum(w for w, _ in z_parts)
            z_fused = sum(w * zv for w, zv in z_parts) / wsum
            z_vals = [zv for _, zv in z_parts]
            z_std = statistics.pstdev(z_vals)
            # Bounded top-tail consensus agreement bonus: rewards molecules all engines place in top tail
            agreement_bonus = 0.0
            if max(z_vals) < -0.5 and z_std < 0.75:
                agreement_bonus = -0.15 * min(1.5, -max(z_vals))
            score_kcal = anchor_med + anchor_mad * z_fused + agreement_bonus
            unc = round(max(statistics.pstdev(raw_vals), z_std * anchor_mad), 4)
        elif parts:
            wsum = sum(w for w, _ in parts)
            score_kcal = sum(w * v for w, v in parts) / wsum
            unc = (
                round(statistics.pstdev(raw_vals), 4)
                if len(raw_vals) >= 2
                else fallback_err
            )
        else:
            fallback = _finite(r.get("score"))
            if fallback is None:
                raise ValueError("Missing finite engine result or fallback score")
            score_kcal = fallback
            unc = fallback_err

        r["_raw_kcal"] = round(score_kcal, 4)
        r["_raw_uncertainty"] = unc
        base_kcal.append(-score_kcal)  # higher = more favorable for correlation audit

    # 3. Unsupervised Conditional Property-Shortcut Audit & Stratified Local Debiasing
    mws = [float(_finite(r.get("mw")) or 380.0) for r in rows]
    clogps = [float(_finite(r.get("clogp")) or 2.5) for r in rows]
    mw_r = round(_pearson_r(mws, base_kcal), 4)
    clogp_r = round(_pearson_r(clogps, base_kcal), 4)
    mw_triggered = abs(mw_r) > shortcut_r_threshold
    clogp_triggered = abs(clogp_r) > shortcut_r_threshold
    shortcut_triggered = mw_triggered or clogp_triggered

    debias_offsets = [0.0] * len(rows)
    debiasing_mode = "none"
    if shortcut_triggered:
        raw_scores = [float(r["_raw_kcal"]) for r in rows]
        global_med = float(statistics.median(raw_scores))
        if len(rows) >= 12:
            debiasing_mode = "stratified_conditional_quantile"
            n_bins = 4 if len(rows) >= 32 else 3
            mw_cuts = _compute_quantile_cuts(mws, n_bins) if mw_triggered else []
            lp_cuts = _compute_quantile_cuts(clogps, n_bins) if clogp_triggered else []
            strata: dict[tuple[int, int], list[int]] = {}
            for idx in range(len(rows)):
                b_mw = _quantile_bin_index(mws[idx], mw_cuts) if mw_cuts else 0
                b_lp = _quantile_bin_index(clogps[idx], lp_cuts) if lp_cuts else 0
                strata.setdefault((b_mw, b_lp), []).append(idx)
            # Remove damped cross-stratum shortcut baseline shift while preserving 100% of within-stratum ranking!
            for idxs in strata.values():
                if len(idxs) < 2:
                    continue
                bin_med = float(statistics.median(raw_scores[i] for i in idxs))
                shift = max(-1.5, min(1.5, 0.75 * (global_med - bin_med)))
                for i in idxs:
                    debias_offsets[i] = shift
            # Add gentle asymmetric tail guard ONLY outside normal drug-like space (MW > 520 or cLogP > 5.0)
            for idx in range(len(rows)):
                tail_pen = 0.003 * max(0.0, mws[idx] - 520.0) + 0.25 * max(0.0, clogps[idx] - 5.0)
                debias_offsets[idx] += tail_pen
        else:
            debiasing_mode = "small_batch_residual"
            for idx in range(len(rows)):
                pen = 0.0
                if mw_triggered:
                    pen += 0.004 * max(0.0, mws[idx] - 400.0)
                if clogp_triggered:
                    pen += 0.20 * max(0.0, clogps[idx] - 3.5)
                debias_offsets[idx] = pen

    # Symmetric Top-K PoseBusters floor (keeps PB-failed Top-K poses ranked right below valid Top-K)
    pb_audited_scores = [r["_raw_kcal"] + debias_offsets[i] for i, r in enumerate(rows) if "posebusters_valid" in r]
    topk_ceiling_kcal = max(pb_audited_scores) if pb_audited_scores else 0.0

    # Optional target-adaptive empirical quantile bands preventing 100% escalation degeneracy
    # on tight congeneric series when no target-specific L2 router_calibration thresholds exist.
    if adaptive_conformal and len(rows) >= 8 and not (cal_active and isinstance(router_calibration, Mapping) and "pass_threshold" in router_calibration):
        sorted_scores = sorted(float(r["_raw_kcal"]) + debias_offsets[i] for i, r in enumerate(rows))
        q25 = sorted_scores[max(0, int(0.25 * (len(sorted_scores) - 1)))]
        q70 = sorted_scores[min(len(sorted_scores) - 1, int(0.70 * (len(sorted_scores) - 1)))]
        if q70 > q25 + 0.2:
            eff_pass = q25
            eff_fail = q70
            z_val = min(z_val, 0.85)

    # 4. Final scoring + 3-Zone conformal routing + trace emission
    ranked: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    zone_counts = {"accept_high_conf": 0, "escalate_high_fidelity": 0, "reject_cheap": 0}
    probes_base: list[str] = []
    if shortcut_triggered:
        probes_base.append(f"conditional_shortcut_debias:{debiasing_mode}")

    for idx, r in enumerate(rows):
        cid = str(r.get("candidate_id") or r.get("ligand_id") or "unknown")
        score_kcal = float(r["_raw_kcal"]) + debias_offsets[idx]
        eff_err = max(float(r["_raw_uncertainty"]) * infl, sigma_floor)
        probes = list(probes_base)
        if eng_weights and r["score_sources"]:
            probes.append("l2_engine_weights")
        if use_mad_fusion and len(r["score_sources"]) >= 2:
            probes.append("mad_robust_consensus")
        if not r["score_sources"]:
            probes.append("fallback_score")

        pains = bool(r.get("pains_alert", False))
        pb_present = "posebusters_valid" in r
        pb_valid = bool(r.get("posebusters_valid", True))
        explicit_h = bool(r.get("pose_3d_explicit_h_valid", True))

        if pb_present and not pb_valid:
            # Symmetric penalty: demote just below audited Top-K valid band without crushing library tail
            score_kcal = max(score_kcal + 0.5, topk_ceiling_kcal + 0.05)
            probes.append("posebusters_symmetric_demote")
        if pains or not explicit_h:
            zone = "reject_cheap"
            probes.append("hard_chemistry_veto")
        else:
            ci_high = score_kcal + z_val * eff_err
            ci_low = score_kcal - z_val * eff_err
            if ci_high <= eff_pass:
                zone = "accept_high_conf"
            elif ci_low > eff_fail:
                zone = "reject_cheap"
            else:
                zone = "escalate_high_fidelity"

        zone_counts[zone] += 1
        item = {
            **{k: v for k, v in r.items() if not k.startswith("_")},
            "candidate_id": cid,
            "calibrated_score_kcal": round(score_kcal, 4),
            "effective_uncertainty": round(eff_err, 4),
            "zone": zone,
            "probes_fired": probes,
        }
        ranked.append(item)
        trace_rows.append(
            {
                "schema": FUNNEL_TRACE_SCHEMA,
                "entity_id": cid,
                "stage": "molcat_screening",
                "tool_used": "+".join(r["score_sources"]) or "fallback_score",
                "score_sources": r["score_sources"],
                "score_kcal": round(score_kcal, 4),
                "effective_uncertainty": round(eff_err, 4),
                "zone": zone,
                "probes_fired": probes,
                "utc": _utc_iso(),
            }
        )

    ranked.sort(key=lambda x: (0 if x["zone"] == "accept_high_conf" else (1 if x["zone"] == "escalate_high_fidelity" else 2), x["calibrated_score_kcal"]))

    post_scores = [-float(x["calibrated_score_kcal"]) for x in ranked]
    post_mws = [float(_finite(x.get("mw")) or 380.0) for x in ranked]
    post_lps = [float(_finite(x.get("clogp")) or 2.5) for x in ranked]

    if trace_out is not None:
        tp = Path(trace_out)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text("\n".join(json.dumps(tr, sort_keys=True) for tr in trace_rows) + "\n", encoding="utf-8")

    return {
        "ok": True,
        "schema": SCREENING_ENGINE_SCHEMA,
        "candidate_count": len(ranked),
        "l2_calibrated": cal_active,
        "mad_robust_fusion_active": use_mad_fusion,
        "active_engine_weights": active_weights,
        "engine_coverage": engine_coverage(ranked, active_weights),
        "shortcut_audit": {
            "mw_pearson_r": mw_r,
            "clogp_pearson_r": clogp_r,
            "post_debias_mw_pearson_r": round(_pearson_r(post_mws, post_scores), 4),
            "post_debias_clogp_pearson_r": round(_pearson_r(post_lps, post_scores), 4),
            "debiasing_triggered": shortcut_triggered,
            "debiasing_mode": debiasing_mode,
        },
        "zone_counts": zone_counts,
        "ranked": ranked,
        "trace_rows": trace_rows,
    }


def to_molcat_evidence_atom(scored_row: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a MolCat scored candidate row into a UnifiedEpistemicVerifier `EvidenceAtom` dict."""
    score_kcal = _finite(scored_row.get("calibrated_score_kcal", scored_row.get("score")))
    if score_kcal is None:
        raise ValueError("Missing finite MolCat score")
    # Standardize favorability so > 0 corresponds to favorable (<= -7.5 kcal/mol baseline)
    favorability = round((-score_kcal) - 7.5, 4)
    return {
        "entity_id": str(scored_row.get("candidate_id") or "unknown"),
        "pillar": "molcat",
        "claim_dim": "binding_viability",
        "favorability": favorability,
        "sigma": float(_finite(scored_row.get("effective_uncertainty")) or 0.85),
        "fidelity_tier": 2,
        "provenance_ok": True,
        "l0_passed": True,
        "premises": [f"molcat_pose:{scored_row.get('candidate_id')}"],
        "metrics": {
            "score_sources": scored_row.get("score_sources"),
            **observed_checks(scored_row),
            "mw": _finite(scored_row.get("mw")),
            "clogp": _finite(scored_row.get("clogp")),
            "strain_energy_kcal_mol": _finite(scored_row.get("strain_kcal_mol", scored_row.get("strain_energy_kcal_mol"))),
        },
    }
