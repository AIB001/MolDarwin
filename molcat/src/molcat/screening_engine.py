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
from .evidence_contracts import engine_coverage, observed_checks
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
    mx, my = math.fsum(xs) / n, math.fsum(ys) / n
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    denom = math.sqrt(math.fsum(a * a for a in dx) * math.fsum(b * b for b in dy))
    return (math.fsum(a * b for a, b in zip(dx, dy, strict=True)) / denom) if denom > 1e-12 else 0.0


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
    required_engines: Sequence[str] | None = None,
    shortcut_r_threshold: float = 0.45,
    pass_threshold: float = -8.5,
    fail_threshold: float = -6.5,
    adaptive_conformal: bool = False,
    robust_scale_fusion: bool = True,
    trace_out: str | Path | None = None,
) -> dict[str, Any]:
    """Run MolCat's full auditable scoring, unsupervised stratified conditional shortcut debiasing,
    MAD scale-normalized consensus, symmetric Top-K PoseBusters tiering, uncertainty
    estimation, and causal `funnel_trace.jsonl` emission.

    Each candidate dict supports:
      `candidate_id`, `unidock_score` (kcal/mol, lower better),
      `gnina_cnn_affinity` (pK, higher better),
      `gnina_vina_score` (kcal/mol, lower better), `mw`, `clogp`, `pains_alert`,
      `posebusters_valid`, `pose_3d_explicit_h_valid`.
    Each row requires a finite configured engine result or an explicit fallback `score`.
    Explicit weights require every positive-weight engine. Otherwise the input columns
    define the panel, or `required_engines` can pin it even if a whole column is absent.
    Incomplete rows retain diagnostic scores only and cannot enter a shortlist.
    """
    all_rows = [dict(c) for c in candidates]
    if not all_rows:
        return {"ok": True, "schema": SCREENING_ENGINE_SCHEMA, "candidate_count": 0, "ranked": []}

    # 1. A hand-configured panel is distinct from a fitted L2 artifact. Do not
    # silently apply an old or unvalidated fit, or accept via the default cutoff.
    config = router_calibration if isinstance(router_calibration, Mapping) else {}
    learned = str(config.get("schema", "")).startswith("md-router-calibration/") or (
        "target_false_accept_rate" in config
    )
    validation = config.get("validation")
    cal_active = (
        isinstance(router_calibration, Mapping)
        and config.get("calibrated", not learned) is True
        and config.get("ok", True) is True
        and (not learned or (isinstance(validation, Mapping) and validation.get("passed") is True))
    )
    cal = config if cal_active else {}
    fitted = learned and cal_active
    eng_weights = {
        str(k): float(v)
        for k, v in (cal.get("engine_weights") or {}).items()
        if _finite(v) is not None and float(v) > 0.0
    }
    # Keep the native ranking and blind cutoff on a lower-is-better axis.
    sign = -1 if cal.get("higher_is_better") is True else 1
    eff_pass = sign * float(cal["pass_threshold"]) if "pass_threshold" in cal else pass_threshold
    eff_fail = sign * float(cal["fail_threshold"]) if "fail_threshold" in cal else fail_threshold
    sigma_floor = float(cal.get("empirical_sigma_floor", 0.20))
    infl = max(1.0, float(cal.get("uncertainty_inflation_factor", 1.0)))
    z_val = float(cal.get("z", 1.645))

    # Default balanced kcal/mol weights when no L2 engine_weights supplied
    active_weights = eng_weights or {"unidock_score": 0.35, "gnina_cnn_affinity": 0.65}
    kcal_scales = {"gnina_cnn_affinity": -1.364, "unidock_score": 1.0, "gnina_vina_score": 1.0}
    if fitted and not cal["score_reweighted_for_calibration"]:
        raw_key = cal["raw_score_key"]
        eng_weights = {}
        if raw_key != "score":
            active_weights = {raw_key: 1.0}
            kcal_scales = {}
        elif any(k in r for k in active_weights for r in all_rows):
            raise ValueError("A raw score calibration cannot be applied to engine scores")

    if required_engines is not None:
        panel = set(required_engines)
        if (
            not panel or not panel <= active_weights.keys()
            or (eng_weights and panel != eng_weights.keys())
        ):
            raise ValueError("Required engines must match the configured scoring panel")
        active_weights = {k: w for k, w in active_weights.items() if k in panel}
    elif eng_weights or (fitted and cal["raw_score_key"] != "score"):
        panel = set(active_weights)
    else:
        panel = {k for k in active_weights if any(k in r for r in all_rows)}
        # With no declared panel, one engine and explicit fallback scores both
        # use the same untransformed kcal axis. No consensus is claimed.
        if len(panel) == 1 and any(not panel.intersection(r) for r in all_rows):
            panel = set()

    # A missing group must not change another row's scale, debiasing or adaptive bands.
    rows = []
    for r in all_rows:
        sources = []
        for key in active_weights:
            if _finite(r.get(key)) is not None:
                sources.append(key)
            elif key in r:
                r[key] = None
        if "score" in r and _finite(r["score"]) is None:
            r["score"] = None
        if not sources and r.get("score") is None:
            raise ValueError("Missing finite engine result or fallback score")
        r["score_sources"] = sorted(sources)
        r["missing_engines"] = sorted(panel.difference(sources))
        r["score_comparable"] = not r["missing_engines"]
        if r["score_comparable"]:
            rows.append(r)

    # 2. Compute MAD-robust scale-normalized consensus kcal/mol + inter-engine epistemic uncertainty
    use_mad_fusion = not fitted and robust_scale_fusion and len(rows) >= 6 and len(panel) >= 2
    if use_mad_fusion:
        eng_stats = {
            ek: _robust_median_mad([r[ek] * kcal_scales.get(ek, 1.0) for r in rows])
            for ek in sorted(panel)
        }
        # Use a common affine projection for all complete rows.
        w_tot = sum(active_weights[ek] for ek in eng_stats)
        anchor_med = sum(active_weights[ek] * eng_stats[ek][0] for ek in eng_stats) / w_tot
        anchor_mad = sum(active_weights[ek] * eng_stats[ek][1] for ek in eng_stats) / w_tot

    base_kcal: list[float] = []
    for r in all_rows:
        values = {ek: r[ek] * kcal_scales.get(ek, 1.0) for ek in r["score_sources"]}
        if use_mad_fusion and len(values) >= 2:
            wsum = sum(active_weights[k] for k in values)
            z_fused = sum(
                active_weights[k] * ((v - eng_stats[k][0]) / eng_stats[k][1])
                for k, v in values.items()
            ) / wsum
            score_kcal = anchor_med + anchor_mad * z_fused
        elif values:
            wsum = sum(active_weights[k] for k in values)
            score_kcal = sum(active_weights[k] * v for k, v in values.items()) / wsum
        else:
            score_kcal = float(r["score"])

        unc = _finite(r.get("uncertainty"))
        if fitted:
            # L2 was fit on fixed weights and supplied errors, not library MAD
            # statistics or per-row inter-engine dispersion.
            key = f"{cal['score_key']}_uncertainty"
            unc = max(0.0, _finite(r.get(key, r.get("uncertainty"))) or 0.0)
        elif len(values) >= 2:
            # A symmetric dispersion penalty can worsen the pessimistic bound
            # when a strong engine improves. Use the actual engine envelope.
            unc = unc or 0.0
        else:
            unc = unc or 0.25
        r["_raw_kcal"] = round(sign * score_kcal, 4)
        r["_raw_uncertainty"] = unc
        if not fitted and len(values) >= 2:
            oriented = [sign * v for v in values.values()]
            r["_engine_bounds"] = (min(oriented), max(oriented))
        else:
            r["_engine_bounds"] = None
        if r["score_comparable"]:
            base_kcal.append(-sign * score_kcal)  # higher = more favorable for correlation audit

    # 3. Unsupervised Conditional Property-Shortcut Audit & Stratified Local Debiasing
    mws = [float(_finite(r.get("mw")) or 380.0) for r in rows]
    clogps = [float(_finite(r.get("clogp")) or 2.5) for r in rows]
    mw_r = round(_pearson_r(mws, base_kcal), 4)
    clogp_r = round(_pearson_r(clogps, base_kcal), 4)
    mw_triggered = abs(mw_r) > shortcut_r_threshold
    clogp_triggered = abs(clogp_r) > shortcut_r_threshold
    shortcut_triggered = not fitted and (mw_triggered or clogp_triggered)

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
            # Shift each stratum as a unit to preserve its internal ranking.
            for idxs in strata.values():
                if len(idxs) < 2:
                    continue
                bin_med = float(statistics.median(raw_scores[i] for i in idxs))
                shift = max(-1.5, min(1.5, 0.75 * (global_med - bin_med)))
                for i in idxs:
                    debias_offsets[i] = shift
            # Apply the tail penalty only above MW 520 or cLogP 5.0.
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

    for r, offset in zip(rows, debias_offsets, strict=True):
        r["_offset"] = offset
    pb_audited_scores = [
        r["_raw_kcal"] + r["_offset"] for r in rows if "posebusters_valid" in r
    ]
    topk_ceiling_kcal = max(pb_audited_scores) if pb_audited_scores else 0.0

    # Optional target-adaptive empirical quantile bands preventing 100% escalation degeneracy
    # on tight congeneric series when no target-specific L2 router_calibration thresholds exist.
    if adaptive_conformal and len(rows) >= 8 and "pass_threshold" not in cal:
        sorted_scores = sorted(r["_raw_kcal"] + r["_offset"] for r in rows)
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

    for r in all_rows:
        cid = str(r.get("candidate_id") or r.get("ligand_id") or "unknown")
        score_kcal = float(r["_raw_kcal"]) + (r["_offset"] if r["score_comparable"] else 0.0)
        eff_err = round(max(float(r["_raw_uncertainty"]) * infl, sigma_floor), 4)
        probes = list(probes_base) if r["score_comparable"] else []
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
            # Demote failed poses just below the audited Top-K band.
            score_kcal = max(score_kcal + 0.5, topk_ceiling_kcal + 0.05)
            probes.append("posebusters_symmetric_demote")
        score_kcal = round(score_kcal, 4)
        low = high = score_kcal
        if r["_engine_bounds"] is not None:
            shift = score_kcal - r["_raw_kcal"]
            left, right = r["_engine_bounds"]
            low = min(low, round(left + shift, 4))
            high = max(high, round(right + shift, 4))
        ci_low = low - z_val * eff_err
        ci_high = high + z_val * eff_err
        if pains or not explicit_h:
            zone = "reject_cheap"
            probes.append("hard_chemistry_veto")
        elif not r["score_comparable"]:
            # Escalations are still selectable at the blind cutoff. Keep the finite
            # diagnostic in the trace, but withhold this row from ranking there.
            zone = "reject_cheap"
        elif learned and not cal_active:
            zone = "escalate_high_fidelity"
        else:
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
            "calibrated_score_kcal": score_kcal,
            "effective_uncertainty": eff_err,
            "routing_interval_kcal": [ci_low, ci_high] if r["score_comparable"] else None,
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
                "score_kcal": score_kcal,
                "effective_uncertainty": eff_err,
                "zone": zone,
                "probes_fired": probes,
                "utc": _utc_iso(),
            }
        )

    post_scores = [-x["calibrated_score_kcal"] for x in ranked if x["score_comparable"]]
    zone_order = {zone: i for i, zone in enumerate(zone_counts)}
    ranked.sort(
        key=lambda x: (zone_order[x["zone"]], x["calibrated_score_kcal"], x["candidate_id"])
    )

    if trace_out is not None:
        tp = Path(trace_out)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(
            "\n".join(json.dumps(tr, sort_keys=True) for tr in trace_rows) + "\n", encoding="utf-8"
        )

    return {
        "ok": True,
        "schema": SCREENING_ENGINE_SCHEMA,
        "candidate_count": len(ranked),
        "l2_calibrated": cal_active,
        "mad_robust_fusion_active": use_mad_fusion,
        "active_engine_weights": active_weights,
        "required_engines": sorted(panel),
        "comparable_count": len(rows),
        "engine_coverage": engine_coverage(ranked, active_weights),
        "shortcut_audit": {
            "mw_pearson_r": mw_r,
            "clogp_pearson_r": clogp_r,
            "post_debias_mw_pearson_r": round(_pearson_r(mws, post_scores), 4),
            "post_debias_clogp_pearson_r": round(_pearson_r(clogps, post_scores), 4),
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
        "favorability": favorability if scored_row.get("score_comparable", True) else 0.0,
        "sigma": float(_finite(scored_row.get("effective_uncertainty")) or 0.85),
        "fidelity_tier": 2,
        "provenance_ok": True,
        "l0_passed": scored_row.get("score_comparable", True),
        "premises": [f"molcat_pose:{scored_row.get('candidate_id')}"],
        "metrics": {
            "score_sources": scored_row.get("score_sources"),
            **observed_checks(scored_row),
            "mw": _finite(scored_row.get("mw")),
            "clogp": _finite(scored_row.get("clogp")),
            "strain_energy_kcal_mol": _finite(scored_row.get("strain_kcal_mol", scored_row.get("strain_energy_kcal_mol"))),
        },
    }
