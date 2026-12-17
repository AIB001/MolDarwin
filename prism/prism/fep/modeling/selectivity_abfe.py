"""Dual-Target Selectivity RBFE (`dddG`) & Boresch-Restraint ABFE Workflow Support.

Provides two high-ceiling free-energy workflows for lead optimization and scaffold hopping:
  1. Dual-Target Selectivity RBFE (`delta_delta_delta_G = ddG_on - ddG_off`):
       - Single-edge direct bound-leg cancellation (`dG_bound_on - dG_bound_off`, saving
         solvent-leg GPU hours and eliminating solvent noise!) AND full RBFE cycle mode
         (verifying unbound-leg consistency when both targets ran separate solvent legs).
       - Multi-ligand dual-target selectivity MLE network solver (`analyze_dual_target_selectivity_network`)
         producing per-ligand potency, off-target margin, selectivity fold-change, and Pareto leaders.
  2. Boresch-Restraint Absolute Binding Free Energy (ABFE) for scaffold hopping:
       - Automatic 3-protein + 3-ligand anchor selection with strict collinearity guard
         (`sin(theta_A) >= 0.35`, `sin(theta_B) >= 0.35`, preventing gimbal lock).
       - Exact Boresch et al. (J. Phys. Chem. B 2003, Eq. 32) analytical standard-state release
         correction `dG_restr_off` at `V^0 = 1660.539 A^3` (`1 M`) plus numerical-quadrature
         verification helper.
       - GROMACS `[ intermolecular_interactions ]` ITP block and staged ABFE lambda schedule
         (`restraint-lambdas -> coul-lambdas -> vdw-lambdas`).
       - End-to-end ABFE cycle combiner (`compute_abfe_binding_free_energy`).

Pure Python 3.10+ stdlib only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

SELECTIVITY_EDGE_SCHEMA = "md-prism-selectivity-edge/1"
SELECTIVITY_NETWORK_SCHEMA = "md-prism-selectivity-network/1"
ABFE_BORESCH_RESTRAINT_SCHEMA = "md-prism-abfe-boresch-restraint/1"
ABFE_READOUT_SCHEMA = "md-prism-abfe-readout/1"

R_KCAL_MOL_K: float = 0.0019872042586408316
R_KJ_MOL_K: float = 0.00831446261815324
KJ_PER_KCAL: float = 4.184
STANDARD_VOLUME_NM3: float = 1.6605390666  # 1 / (1 M * N_A) in nm^3 = 1660.539 A^3


# ---------------------------------------------------------------------------
# 1. Dual-Target Selectivity RBFE (delta-delta-delta-G)
# ---------------------------------------------------------------------------


def compute_selectivity_edge_dddg(
    on_target_readout: Mapping[str, Any],
    off_target_readout: Mapping[str, Any],
    *,
    from_id: str | None = None,
    to_id: str | None = None,
    on_target_name: str = "on_target",
    off_target_name: str = "off_target",
    temperature_k: float = 310.0,
    prefer_direct_bound_cancellation: bool = False,
    unbound_consistency_tol_kcal: float = 0.6,
    significance_z: float = 1.96,
) -> dict[str, Any]:
    """Compute selectivity RBFE `dddG(A -> B) = ddG_on(A -> B) - ddG_off(A -> B)`.

    Sign convention (standard thermodynamic binding affinity):
      - Negative `ddG_on` means ligand B binds STRONGER to the on-target than A.
      - Positive `ddG_off` means ligand B binds WEAKER to the off-target than A.
      - Therefore, **more negative `dddG`** means **greater selectivity gain for B over A**,
        with selectivity fold-change `Fold(A->B) = exp(-dddG / RT) > 1`.

    When `prefer_direct_bound_cancellation=True` and both readouts provide `bound_dg_kcal_mol`
    (or `dg_complex_kcal_mol`), directly computes `dG_bound_on - dG_bound_off` because the
    identical unbound solvent leg cancels analytically in the thermodynamic cycle.
    """
    fa = str(from_id or on_target_readout.get("from_id") or off_target_readout.get("from_id") or "A")
    fb = str(to_id or on_target_readout.get("to_id") or off_target_readout.get("to_id") or "B")

    def _get_float(rec: Mapping[str, Any], keys: tuple[str, ...]) -> float | None:
        for k in keys:
            v = rec.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                return float(v)
        return None

    b_on = _get_float(on_target_readout, ("bound_dg_kcal_mol", "dg_complex_kcal_mol"))
    b_on_err = _get_float(on_target_readout, ("dg_complex_err", "bound_dg_err_kcal_mol"))
    b_off = _get_float(off_target_readout, ("bound_dg_kcal_mol", "dg_complex_kcal_mol"))
    b_off_err = _get_float(off_target_readout, ("dg_complex_err", "bound_dg_err_kcal_mol"))

    u_on = _get_float(on_target_readout, ("unbound_dg_kcal_mol", "dg_solvent_kcal_mol"))
    u_off = _get_float(off_target_readout, ("unbound_dg_kcal_mol", "dg_solvent_kcal_mol"))

    ddg_on = _get_float(on_target_readout, ("ddg_kcal_mol", "pred_ddg_kcal_mol"))
    ddg_on_err = _get_float(on_target_readout, ("ddg_err_kcal_mol", "pred_ddg_err_kcal_mol", "uncertainty_kcal_mol"))
    ddg_off = _get_float(off_target_readout, ("ddg_kcal_mol", "pred_ddg_kcal_mol"))
    ddg_off_err = _get_float(off_target_readout, ("ddg_err_kcal_mol", "pred_ddg_err_kcal_mol", "uncertainty_kcal_mol"))

    warnings: list[str] = []
    unbound_gap: float | None = None
    if u_on is not None and u_off is not None:
        unbound_gap = abs(u_on - u_off)
        if unbound_gap > float(unbound_consistency_tol_kcal):
            warnings.append(
                f"UNBOUND_LEG_DISCREPANCY(|u_on-u_off|={unbound_gap:.3f}>{unbound_consistency_tol_kcal:.2f})"
            )

    can_direct = b_on is not None and b_off is not None
    if prefer_direct_bound_cancellation and can_direct:
        mode = "direct_bound_cancellation"
        dddg = float(b_on) - float(b_off)  # type: ignore[arg-type]
        err_on = float(b_on_err if b_on_err is not None else (ddg_on_err or 0.15))
        err_off = float(b_off_err if b_off_err is not None else (ddg_off_err or 0.15))
        dddg_err = math.sqrt(err_on ** 2 + err_off ** 2)
    elif ddg_on is not None and ddg_off is not None:
        mode = "full_rbfe_difference"
        dddg = float(ddg_on) - float(ddg_off)
        err_on = float(ddg_on_err if ddg_on_err is not None else 0.15)
        err_off = float(ddg_off_err if ddg_off_err is not None else 0.15)
        dddg_err = math.sqrt(err_on ** 2 + err_off ** 2)
    elif can_direct:
        mode = "direct_bound_cancellation"
        dddg = float(b_on) - float(b_off)  # type: ignore[arg-type]
        err_on = float(b_on_err or 0.15)
        err_off = float(b_off_err or 0.15)
        dddg_err = math.sqrt(err_on ** 2 + err_off ** 2)
    else:
        raise ValueError("Both on_target_readout and off_target_readout require bound_dg or ddg values")

    on_conv = bool(on_target_readout.get("converged", True))
    off_conv = bool(off_target_readout.get("converged", True))
    converged = on_conv and off_conv
    if not on_conv:
        warnings.append("ON_TARGET_UNCONVERGED")
    if not off_conv:
        warnings.append("OFF_TARGET_UNCONVERGED")

    rt = R_KCAL_MOL_K * float(temperature_k)
    # Clamp exponent to avoid overflow on extreme synthetic values
    exp_arg = max(-40.0, min(40.0, -dddg / rt))
    fold_change = math.exp(exp_arg)
    ci_half = float(significance_z) * dddg_err
    ci_lo = dddg - ci_half
    ci_hi = dddg + ci_half

    if not converged:
        verdict = "UNCONVERGED"
    elif ci_hi < 0.0:
        verdict = "SELECTIVITY_IMPROVED"
    elif ci_lo > 0.0:
        verdict = "SELECTIVITY_DEGRADED"
    else:
        verdict = "INDISTINGUISHABLE_WITHIN_CI"

    return {
        "schema": SELECTIVITY_EDGE_SCHEMA,
        "edge": f"{fa}->{fb}",
        "from_id": fa,
        "to_id": fb,
        "on_target": on_target_name,
        "off_target": off_target_name,
        "cycle_mode": mode,
        "temperature_k": float(temperature_k),
        "ddg_on_kcal_mol": round(ddg_on, 4) if ddg_on is not None else None,
        "ddg_off_kcal_mol": round(ddg_off, 4) if ddg_off is not None else None,
        "dddg_selectivity_kcal_mol": round(dddg, 4),
        "dddg_err_kcal_mol": round(dddg_err, 4),
        "ci_95_kcal_mol": [round(ci_lo, 4), round(ci_hi, 4)],
        "selectivity_fold_change": round(fold_change, 4),
        "unbound_leg_gap_kcal_mol": round(unbound_gap, 4) if unbound_gap is not None else None,
        "converged": converged,
        "verdict": verdict,
        "warnings": warnings,
    }


def _solve_mle_with_full_covariance(
    edges: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Solve WLS/MLE graph returning exact full Laplacian pseudoinverse covariance matrix."""
    valid: list[tuple[str, str, float, float]] = []
    ligs_set: set[str] = set()
    for e in edges:
        fa = e.get("from_id") or e.get("ligand_a")
        fb = e.get("to_id") or e.get("ligand_b")
        ddg = e.get("pred_ddg_kcal_mol", e.get("ddg_kcal_mol"))
        err = e.get("pred_ddg_err_kcal_mol", e.get("ddg_err_kcal_mol", 0.15))
        if not fa or not fb or ddg is None:
            continue
        try:
            ddg_f = float(ddg)
            err_f = max(0.05, float(err) if err is not None else 0.15)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(ddg_f) and math.isfinite(err_f)):
            continue
        fa_s, fb_s = str(fa), str(fb)
        valid.append((fa_s, fb_s, ddg_f, err_f))
        ligs_set.add(fa_s)
        ligs_set.add(fb_s)

    ligands = sorted(ligs_set)
    n = len(ligands)
    if n < 2 or not valid:
        return {"ok": False}

    idx = {lid: i for i, lid in enumerate(ligands)}
    L = [[0.0] * n for _ in range(n)]
    b = [0.0] * n
    for fa, fb, ddg, err in valid:
        i, j = idx[fa], idx[fb]
        w = 1.0 / (err * err)
        L[i][i] += w
        L[j][j] += w
        L[i][j] -= w
        L[j][i] -= w
        b[i] -= w * ddg
        b[j] += w * ddg

    m = n + 1
    inv_aug = [
        [L[r][c] if c < n else 1.0 for c in range(m)] + [1.0 if r == c else 0.0 for c in range(m)]
        for r in range(n)
    ]
    inv_aug.append([1.0 if c < n else 0.0 for c in range(m)] + [1.0 if n == c else 0.0 for c in range(m)])

    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(inv_aug[r][col]))
        if abs(inv_aug[piv][col]) < 1e-12:
            inv_aug[col][col] = 1e-9
        else:
            inv_aug[col], inv_aug[piv] = inv_aug[piv], inv_aug[col]
        diag = inv_aug[col][col]
        inv_aug[col] = [x / diag for x in inv_aug[col]]
        for r in range(m):
            if r != col:
                f = inv_aug[r][col]
                if f != 0.0:
                    inv_aug[r] = [inv_aug[r][c] - f * inv_aug[col][c] for c in range(2 * m)]

    cov = [[0.5 * (inv_aug[r][m + c] + inv_aug[c][m + r]) for c in range(n)] for r in range(n)]
    g = [sum(cov[r][c] * b[c] for c in range(n)) for r in range(n)]
    chi2 = sum((((g[idx[fb]] - g[idx[fa]]) - ddg) / err) ** 2 for fa, fb, ddg, err in valid)
    dof = max(1, len(valid) - (n - 1))
    return {
        "ok": True,
        "ligands": ligands,
        "idx": idx,
        "g": g,
        "cov": cov,
        "reduced_chi2": round(chi2 / dof, 4),
    }


def analyze_dual_target_selectivity_network(
    on_target_edges: Sequence[Mapping[str, Any]],
    off_target_edges: Sequence[Mapping[str, Any]],
    *,
    on_target_name: str = "on_target",
    off_target_name: str = "off_target",
    anchor_ligand: str | None = None,
    temperature_k: float = 310.0,
) -> dict[str, Any]:
    """Solve WLS/MLE networks for both on-target and off-target to rank ligands on potency & selectivity.

    Propagates exact anchor-relative contrast covariance:
        Var(g[i] - g[anchor]) = Sigma_ii + Sigma_aa - 2 * Sigma_ia
    so the anchor has exact 0.0 relative error and multi-hop ligands reflect true path/cycle covariance.
    """
    mle_on = _solve_mle_with_full_covariance(on_target_edges)
    mle_off = _solve_mle_with_full_covariance(off_target_edges)
    if not mle_on.get("ok") or not mle_off.get("ok"):
        return {
            "schema": SELECTIVITY_NETWORK_SCHEMA,
            "ok": False,
            "error": "mle_solve_failed_for_one_or_both_targets",
            "mle_on": {"ok": bool(mle_on.get("ok"))},
            "mle_off": {"ok": bool(mle_off.get("ok"))},
        }

    common_ligs = sorted(set(mle_on["ligands"]) & set(mle_off["ligands"]))
    if not common_ligs:
        return {
            "schema": SELECTIVITY_NETWORK_SCHEMA,
            "ok": False,
            "error": "no_overlapping_ligands_between_targets",
        }

    anchor = anchor_ligand if (anchor_ligand in common_ligs) else common_ligs[0]
    ia_on = mle_on["idx"][anchor]
    ia_off = mle_off["idx"][anchor]
    g_on_vec, cov_on = mle_on["g"], mle_on["cov"]
    g_off_vec, cov_off = mle_off["g"], mle_off["cov"]
    rt = R_KCAL_MOL_K * float(temperature_k)

    rows: list[dict[str, Any]] = []
    for lid in common_ligs:
        i_on = mle_on["idx"][lid]
        i_off = mle_off["idx"][lid]
        dg_on = g_on_vec[i_on] - g_on_vec[ia_on]
        var_on = (
            0.0
            if lid == anchor
            else max(0.0, cov_on[i_on][i_on] + cov_on[ia_on][ia_on] - 2.0 * cov_on[i_on][ia_on])
        )
        err_on = math.sqrt(var_on)

        dg_off = g_off_vec[i_off] - g_off_vec[ia_off]
        var_off = (
            0.0
            if lid == anchor
            else max(0.0, cov_off[i_off][i_off] + cov_off[ia_off][ia_off] - 2.0 * cov_off[i_off][ia_off])
        )
        err_off = math.sqrt(var_off)

        sel_ddg = dg_on - dg_off
        sel_err = math.sqrt(var_on + var_off)
        fold = math.exp(max(-40.0, min(40.0, -sel_ddg / rt)))
        rows.append(
            {
                "ligand_id": lid,
                "rel_dg_on_kcal_mol": round(dg_on, 4),
                "rel_dg_on_err_kcal_mol": round(err_on, 4),
                "rel_dg_off_kcal_mol": round(dg_off, 4),
                "rel_dg_off_err_kcal_mol": round(err_off, 4),
                "selectivity_ddg_kcal_mol": round(sel_ddg, 4),
                "selectivity_err_kcal_mol": round(sel_err, 4),
                "relative_selectivity_fold": round(fold, 4),
            }
        )

    # Identify 2D Pareto frontier minimizing BOTH rel_dg_on (potency) AND selectivity_ddg (selectivity)
    pareto_ids: list[str] = []
    for i, ri in enumerate(rows):
        dominated = False
        for j, rj in enumerate(rows):
            if i == j:
                continue
            if (
                rj["rel_dg_on_kcal_mol"] <= ri["rel_dg_on_kcal_mol"] + 1e-9
                and rj["selectivity_ddg_kcal_mol"] <= ri["selectivity_ddg_kcal_mol"] + 1e-9
                and (
                    rj["rel_dg_on_kcal_mol"] < ri["rel_dg_on_kcal_mol"] - 1e-9
                    or rj["selectivity_ddg_kcal_mol"] < ri["selectivity_ddg_kcal_mol"] - 1e-9
                )
            ):
                dominated = True
                break
        ri["pareto_optimal"] = not dominated
        if not dominated:
            pareto_ids.append(ri["ligand_id"])

    rows.sort(key=lambda r: (r["selectivity_ddg_kcal_mol"], r["rel_dg_on_kcal_mol"]))
    return {
        "schema": SELECTIVITY_NETWORK_SCHEMA,
        "ok": True,
        "on_target": on_target_name,
        "off_target": off_target_name,
        "anchor_ligand": anchor,
        "n_common_ligands": len(common_ligs),
        "pareto_optimal_ligands": pareto_ids,
        "ligands": rows,
        "mle_on_reduced_chi2": mle_on.get("reduced_chi2"),
        "mle_off_reduced_chi2": mle_off.get("reduced_chi2"),
    }


# ---------------------------------------------------------------------------
# 2. Boresch-Restraint Absolute Binding Free Energy (ABFE)
# ---------------------------------------------------------------------------


def _vec_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vec_norm(a: tuple[float, float, float]) -> float:
    return math.sqrt(max(0.0, _vec_dot(a, a)))


def _bond_length(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return _vec_norm(_vec_sub(b, a))


def _angle_rad(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
) -> float:
    v1 = _vec_sub(a, b)
    v2 = _vec_sub(c, b)
    n1, n2 = _vec_norm(v1), _vec_norm(v2)
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    cos_t = max(-1.0, min(1.0, _vec_dot(v1, v2) / (n1 * n2)))
    return math.acos(cos_t)


def _dihedral_rad(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
) -> float:
    b0 = _vec_sub(p0, p1)
    b1 = _vec_sub(p2, p1)
    b2 = _vec_sub(p3, p2)
    nb1 = _vec_norm(b1)
    if nb1 <= 1e-12:
        return 0.0
    b1u = (b1[0] / nb1, b1[1] / nb1, b1[2] / nb1)
    v = (
        b0[0] - _vec_dot(b0, b1u) * b1u[0],
        b0[1] - _vec_dot(b0, b1u) * b1u[1],
        b0[2] - _vec_dot(b0, b1u) * b1u[2],
    )
    w = (
        b2[0] - _vec_dot(b2, b1u) * b1u[0],
        b2[1] - _vec_dot(b2, b1u) * b1u[1],
        b2[2] - _vec_dot(b2, b1u) * b1u[2],
    )
    x = _vec_dot(v, w)
    y = _vec_dot(_vec_cross(b1u, v), w)
    return math.atan2(y, x)


@dataclass(frozen=True)
class BoreschRestraintSpec:
    """Six-DOF Boresch orientational/translational restraint specification (GROMACS units).

    - `protein_atoms`: 1-based global GROMACS indices `(P1, P2, P3)`
    - `ligand_atoms`: 1-based global GROMACS indices `(L1, L2, L3)`
    - `r0_nm`: equilibrium distance `|P1 - L1|` in nm
    - `theta_a_deg`, `theta_b_deg`: equilibrium angles `(P2-P1-L1)` and `(P1-L1-L2)` in degrees
    - `phi_a_deg`, `phi_b_deg`, `phi_c_deg`: equilibrium dihedrals in degrees
    - `k_r_kj_mol_nm2`: harmonic distance force constant (`kJ / (mol * nm^2)`)
    - `k_theta_*`, `k_phi_*`: harmonic angle/dihedral force constants (`kJ / (mol * rad^2)`)
    """

    protein_atoms: tuple[int, int, int]
    ligand_atoms: tuple[int, int, int]
    r0_nm: float
    theta_a_deg: float
    theta_b_deg: float
    phi_a_deg: float
    phi_b_deg: float
    phi_c_deg: float
    k_r_kj_mol_nm2: float = 4184.0       # ~10 kcal/(mol*A^2)
    k_theta_a_kj_mol_rad2: float = 41.84  # ~10 kcal/(mol*rad^2)
    k_theta_b_kj_mol_rad2: float = 41.84
    k_phi_a_kj_mol_rad2: float = 41.84
    k_phi_b_kj_mol_rad2: float = 41.84
    k_phi_c_kj_mol_rad2: float = 41.84

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_boresch_analytical_correction(
    spec: BoreschRestraintSpec,
    *,
    temperature_k: float = 310.0,
    min_sin_theta: float = 0.35,
) -> dict[str, Any]:
    """Exact Boresch et al. (2003, Eq. 32) analytical standard-state release free energy.

    Computes `dG_restr_off` (free energy of RELEASING the Boresch restraint from the decoupled
    ligand into standard state `1 M`, `V^0 = 1.660539 nm^3`), which is POSITIVE (unfavorable
    to impose, favorable to release -> in the ABFE cycle `dG_bind = dG_solv - dG_complex + dG_restr_off`
    Wait: let's keep the sign convention 100% explicit and unambiguous!):

      Let `dG_restr_on_ideal` be the free energy cost of IMPOSING the restraint on an ideal
      non-interacting ligand in standard volume `V^0`:
          `dG_restr_on_ideal = -RT * ln( (r0^2 sin(theta_A) sin(theta_B) / (8 pi^2 V^0)) * ((2 pi RT)^3 / sqrt(prod K)) ) > 0`.
      Then `dG_restr_off_ideal = -dG_restr_on_ideal < 0` (releasing the restraint to standard
      1 M state lowers free energy because the ligand gains translational + rotational entropy!).

    Both `dg_restr_release_kcal_mol` (`< 0`) and `dg_restr_impose_kcal_mol` (`> 0`) are returned
    explicitly so callers can never make a sign mistake.
    """
    r0 = float(spec.r0_nm)
    if r0 <= 1e-6 or not math.isfinite(r0):
        raise ValueError(f"r0_nm must be positive, got {r0}")
    ta = math.radians(float(spec.theta_a_deg))
    tb = math.radians(float(spec.theta_b_deg))
    sin_a = math.sin(ta)
    sin_b = math.sin(tb)
    if sin_a <= 1e-6 or sin_b <= 1e-6:
        raise ValueError("Collinear Boresch anchor angles (sin(theta) <= 0) cause gimbal singularity")

    ks = [
        float(spec.k_r_kj_mol_nm2),
        float(spec.k_theta_a_kj_mol_rad2),
        float(spec.k_theta_b_kj_mol_rad2),
        float(spec.k_phi_a_kj_mol_rad2),
        float(spec.k_phi_b_kj_mol_rad2),
        float(spec.k_phi_c_kj_mol_rad2),
    ]
    if any(k <= 0.0 or not math.isfinite(k) for k in ks):
        raise ValueError("All six Boresch harmonic force constants must be positive and finite")

    rt_kj = R_KJ_MOL_K * float(temperature_k)
    prod_k = 1.0
    for k in ks:
        prod_k *= k

    # Partition-function ratio Z_unrestrained(V0) / Z_restrained:
    # = (8 * pi^2 * V0) / (r0^2 * sin(ta) * sin(tb)) * sqrt(prod K) / (2 * pi * RT)^3
    ratio = (
        (8.0 * (math.pi ** 2) * STANDARD_VOLUME_NM3)
        / (r0 * r0 * sin_a * sin_b)
        * (math.sqrt(prod_k) / ((2.0 * math.pi * rt_kj) ** 3))
    )
    # Free energy of RELEASING restraints into 1 M standard state is -RT * ln(Z_free / Z_restr) < 0
    dg_release_kj = -rt_kj * math.log(ratio)
    dg_release_kcal = dg_release_kj / KJ_PER_KCAL
    dg_impose_kcal = -dg_release_kcal

    collinearity_ok = bool(sin_a >= float(min_sin_theta) and sin_b >= float(min_sin_theta))
    warnings: list[str] = []
    if not collinearity_ok:
        warnings.append(
            f"COLLINEARITY_RISK(sin_theta_a={sin_a:.3f},sin_theta_b={sin_b:.3f}<{min_sin_theta:.2f})"
        )

    return {
        "schema": ABFE_BORESCH_RESTRAINT_SCHEMA,
        "temperature_k": float(temperature_k),
        "standard_volume_nm3": STANDARD_VOLUME_NM3,
        "sin_theta_a": round(sin_a, 4),
        "sin_theta_b": round(sin_b, 4),
        "collinearity_safe": collinearity_ok,
        "dg_restr_release_kcal_mol": round(dg_release_kcal, 4),
        "dg_restr_impose_kcal_mol": round(dg_impose_kcal, 4),
        "dg_restr_release_kj_mol": round(dg_release_kj, 4),
        "spec": spec.to_dict(),
        "warnings": warnings,
    }


def compute_boresch_numerical_correction(
    spec: BoreschRestraintSpec,
    *,
    temperature_k: float = 310.0,
    n_grid: int = 400,
) -> float:
    """Numerical quadrature cross-check of Boresch 6-DOF integral (handles finite bounds exactly).

    Integrates:
      I_r      = int_0^{r0+6*sig_r} r^2 * exp(-0.5 * beta * K_r * (r - r0)^2) dr
      I_thetaA = int_0^pi sin(t) * exp(-0.5 * beta * K_tA * (t - tA)^2) dt
      I_thetaB = int_0^pi sin(t) * exp(-0.5 * beta * K_tB * (t - tB)^2) dt
      I_phi    = int_{-pi}^pi exp(-0.5 * beta * K_phi * dphi^2) dphi   (for phi_A, phi_B, phi_C)
    Returns `dg_restr_release_kcal_mol` (`< 0`).
    """
    rt_kj = R_KJ_MOL_K * float(temperature_k)
    beta = 1.0 / rt_kj

    def _trapz(fn: Any, lo: float, hi: float, steps: int) -> float:
        h = (hi - lo) / float(steps)
        acc = 0.5 * (fn(lo) + fn(hi))
        for k in range(1, steps):
            acc += fn(lo + k * h)
        return acc * h

    sig_r = 1.0 / math.sqrt(beta * float(spec.k_r_kj_mol_nm2))
    r_lo = max(0.0, float(spec.r0_nm) - 8.0 * sig_r)
    r_hi = float(spec.r0_nm) + 8.0 * sig_r
    i_r = _trapz(lambda r: r * r * math.exp(-0.5 * beta * spec.k_r_kj_mol_nm2 * (r - spec.r0_nm) ** 2), r_lo, r_hi, n_grid)

    ta0 = math.radians(float(spec.theta_a_deg))
    tb0 = math.radians(float(spec.theta_b_deg))
    i_ta = _trapz(lambda t: math.sin(t) * math.exp(-0.5 * beta * spec.k_theta_a_kj_mol_rad2 * (t - ta0) ** 2), 0.0, math.pi, n_grid)
    i_tb = _trapz(lambda t: math.sin(t) * math.exp(-0.5 * beta * spec.k_theta_b_kj_mol_rad2 * (t - tb0) ** 2), 0.0, math.pi, n_grid)

    def _phi_int(k_phi: float) -> float:
        return _trapz(lambda dp: math.exp(-0.5 * beta * k_phi * dp * dp), -math.pi, math.pi, n_grid)

    z_restr = i_r * i_ta * i_tb * _phi_int(spec.k_phi_a_kj_mol_rad2) * _phi_int(spec.k_phi_b_kj_mol_rad2) * _phi_int(spec.k_phi_c_kj_mol_rad2)
    z_free = 8.0 * (math.pi ** 2) * STANDARD_VOLUME_NM3
    dg_release_kj = -rt_kj * math.log(z_free / z_restr)
    return round(dg_release_kj / KJ_PER_KCAL, 4)


def select_boresch_anchors(
    protein_atoms: Sequence[Mapping[str, Any]],
    ligand_atoms: Sequence[Mapping[str, Any]],
    *,
    min_r_nm: float = 0.35,
    max_r_nm: float = 1.20,
    min_sin_theta: float = 0.50,
    min_internal_dist_nm: float = 0.14,
    k_r_kj_mol_nm2: float = 4184.0,
    k_angle_kj_mol_rad2: float = 41.84,
) -> BoreschRestraintSpec:
    """Select well-conditioned `(P1, P2, P3)` and `(L1, L2, L3)` Boresch anchors avoiding collinearity.

    Each atom dict requires `index` (1-based GROMACS global index) and `coord_nm` `(x, y, z)` in nm.
    Maximizes `min(sin(theta_A), sin(theta_B), sin(P3-P2-P1), sin(L1-L2-L3))` subject to distance
    bounds so dihedral angles stay far away from `0` / `180 deg` gimbal singularities.
    """
    def _is_heavy_atom(a: Mapping[str, Any]) -> bool:
        el = str(a.get("element") or "").strip().upper()
        if el:
            return el != "H"
        nm = "".join(ch for ch in str(a.get("name") or "").strip().upper() if ch.isalpha())
        if nm:
            return not (nm.startswith("H") and nm not in {"HE", "HF", "HG", "HO", "HS"})
        return True

    p_heavy = [a for a in protein_atoms if _is_heavy_atom(a)]
    l_heavy = [a for a in ligand_atoms if _is_heavy_atom(a)]
    p_src = p_heavy if len(p_heavy) >= 3 else list(protein_atoms)
    l_src = l_heavy if len(l_heavy) >= 3 else list(ligand_atoms)

    p_list = [(int(a["index"]), tuple(float(c) for c in a["coord_nm"])) for a in p_src]
    l_list = [(int(a["index"]), tuple(float(c) for c in a["coord_nm"])) for a in l_src]
    if len(p_list) < 3 or len(l_list) < 3:
        raise ValueError("Boresch anchor selection requires >= 3 protein atoms and >= 3 ligand atoms")

    # Limit candidate pool around ligand centroid for fast O(1) runtime even on large proteins,
    # and pick spatially diverse ligand heavy atoms (farthest-point sampling) for non-collinear triples.
    l_com = (
        sum(c[0] for _, c in l_list) / len(l_list),
        sum(c[1] for _, c in l_list) / len(l_list),
        sum(c[2] for _, c in l_list) / len(l_list),
    )
    p_near = sorted(p_list, key=lambda x: _bond_length(x[1], l_com))[:12]
    if len(l_list) <= 10:
        l_sub = l_list
    else:
        # Start from ligand atom closest to COM, then iteratively pick farthest remaining atom
        l_sorted = sorted(l_list, key=lambda x: _bond_length(x[1], l_com))
        l_sub = [l_sorted[0]]
        remaining_l = l_sorted[1:]
        while len(l_sub) < 10 and remaining_l:
            nxt = max(remaining_l, key=lambda cand: min(_bond_length(cand[1], sel[1]) for sel in l_sub))
            l_sub.append(nxt)
            remaining_l.remove(nxt)

    best_score = -1.0
    best_spec: BoreschRestraintSpec | None = None

    for i_p1, (idx_p1, c_p1) in enumerate(p_near):
        for i_l1, (idx_l1, c_l1) in enumerate(l_sub):
            r = _bond_length(c_p1, c_l1)
            if not (min_r_nm <= r <= max_r_nm):
                continue
            for i_p2, (idx_p2, c_p2) in enumerate(p_near):
                if i_p2 == i_p1 or _bond_length(c_p1, c_p2) < min_internal_dist_nm:
                    continue
                ta = _angle_rad(c_p2, c_p1, c_l1)
                sin_ta = math.sin(ta)
                if sin_ta < min_sin_theta:
                    continue
                for i_l2, (idx_l2, c_l2) in enumerate(l_sub):
                    if i_l2 == i_l1 or _bond_length(c_l1, c_l2) < min_internal_dist_nm:
                        continue
                    tb = _angle_rad(c_p1, c_l1, c_l2)
                    sin_tb = math.sin(tb)
                    if sin_tb < min_sin_theta:
                        continue
                    for i_p3, (idx_p3, c_p3) in enumerate(p_near):
                        if i_p3 in {i_p1, i_p2} or _bond_length(c_p2, c_p3) < min_internal_dist_nm:
                            continue
                        sin_p = math.sin(_angle_rad(c_p3, c_p2, c_p1))
                        if sin_p < min_sin_theta:
                            continue
                        for i_l3, (idx_l3, c_l3) in enumerate(l_sub):
                            if i_l3 in {i_l1, i_l2} or _bond_length(c_l2, c_l3) < min_internal_dist_nm:
                                continue
                            sin_l = math.sin(_angle_rad(c_l1, c_l2, c_l3))
                            if sin_l < min_sin_theta:
                                continue
                            # Prefer orthogonality (~90 deg -> sin=1) and moderate anchor distance (~0.6 nm)
                            angle_quality = min(sin_ta, sin_tb, sin_p, sin_l)
                            dist_penalty = abs(r - 0.65) * 0.25
                            score = angle_quality - dist_penalty
                            if score > best_score:
                                best_score = score
                                best_spec = BoreschRestraintSpec(
                                    protein_atoms=(idx_p1, idx_p2, idx_p3),
                                    ligand_atoms=(idx_l1, idx_l2, idx_l3),
                                    r0_nm=round(r, 5),
                                    theta_a_deg=round(math.degrees(ta), 3),
                                    theta_b_deg=round(math.degrees(tb), 3),
                                    phi_a_deg=round(math.degrees(_dihedral_rad(c_p3, c_p2, c_p1, c_l1)), 3),
                                    phi_b_deg=round(math.degrees(_dihedral_rad(c_p2, c_p1, c_l1, c_l2)), 3),
                                    phi_c_deg=round(math.degrees(_dihedral_rad(c_p1, c_l1, c_l2, c_l3)), 3),
                                    k_r_kj_mol_nm2=float(k_r_kj_mol_nm2),
                                    k_theta_a_kj_mol_rad2=float(k_angle_kj_mol_rad2),
                                    k_theta_b_kj_mol_rad2=float(k_angle_kj_mol_rad2),
                                    k_phi_a_kj_mol_rad2=float(k_angle_kj_mol_rad2),
                                    k_phi_b_kj_mol_rad2=float(k_angle_kj_mol_rad2),
                                    k_phi_c_kj_mol_rad2=float(k_angle_kj_mol_rad2),
                                )

    if best_spec is None:
        raise ValueError(
            f"No non-collinear Boresch anchor triple satisfied min_sin_theta={min_sin_theta} "
            f"and r in [{min_r_nm}, {max_r_nm}] nm"
        )
    return best_spec


def render_boresch_intermolecular_itp(spec: BoreschRestraintSpec) -> str:
    """Render a valid GROMACS `[ intermolecular_interactions ]` Boresch restraint ITP block.

    IMPORTANT GROMACS SEMANTICS:
      - Must be included AFTER `[ molecules ]` in `topol.top` using 1-based global atom indices.
      - `[ bonds ]` type 6, `[ angles ]` type 1, and `[ dihedrals ]` type 2 are governed by
        **`bonded-lambdas`** in GROMACS `mdrun` (NOT `restraint-lambdas` alone!). Always set
        `bonded-lambdas` in your ABFE `.mdp` (emitted automatically by `generate_abfe_lambda_schedule`).
      - State A (`bonded-lambda = 0`): force constants = 0 (unrestrained).
      - State B (`bonded-lambda = 1`): full harmonic force constants active.
    """
    p1, p2, p3 = spec.protein_atoms
    l1, l2, l3 = spec.ligand_atoms
    return (
        "; PRISM-ABFE Boresch Orientational & Translational Restraints\n"
        "; Include AFTER [ molecules ] in topol.top; controlled by bonded-lambdas in GROMACS .mdp\n"
        "; State A: unrestrained (k = 0), State B: full harmonic Boresch restraints\n"
        "[ intermolecular_interactions ]\n"
        "[ bonds ]\n"
        "; ai     aj   type     r0_A(nm)       k_A     r0_B(nm)          k_B\n"
        f"{p1:6d} {l1:6d}      6   {spec.r0_nm:10.5f}    0.0000   {spec.r0_nm:10.5f} {spec.k_r_kj_mol_nm2:12.4f}\n"
        "\n"
        "[ angles ]\n"
        "; ai     aj     ak   type   theta0_A      k_A   theta0_B          k_B\n"
        f"{p2:6d} {p1:6d} {l1:6d}      1  {spec.theta_a_deg:9.3f}   0.0000  {spec.theta_a_deg:9.3f} {spec.k_theta_a_kj_mol_rad2:12.4f}\n"
        f"{p1:6d} {l1:6d} {l2:6d}      1  {spec.theta_b_deg:9.3f}   0.0000  {spec.theta_b_deg:9.3f} {spec.k_theta_b_kj_mol_rad2:12.4f}\n"
        "\n"
        "[ dihedrals ]\n"
        "; ai     aj     ak     al   type     phi0_A      k_A     phi0_B          k_B\n"
        f"{p3:6d} {p2:6d} {p1:6d} {l1:6d}      2  {spec.phi_a_deg:9.3f}   0.0000  {spec.phi_a_deg:9.3f} {spec.k_phi_a_kj_mol_rad2:12.4f}\n"
        f"{p2:6d} {p1:6d} {l1:6d} {l2:6d}      2  {spec.phi_b_deg:9.3f}   0.0000  {spec.phi_b_deg:9.3f} {spec.k_phi_b_kj_mol_rad2:12.4f}\n"
        f"{p1:6d} {l1:6d} {l2:6d} {l3:6d}      2  {spec.phi_c_deg:9.3f}   0.0000  {spec.phi_c_deg:9.3f} {spec.k_phi_c_kj_mol_rad2:12.4f}\n"
    )


def generate_abfe_lambda_schedule(
    *,
    leg: str = "complex",
    n_restraint_windows: int = 8,
    n_coul_windows: int = 10,
    n_vdw_windows: int = 16,
) -> dict[str, Any]:
    """Generate staged GROMACS ABFE lambda schedule (`bonded/restraint -> coul -> vdw` for complex leg).

    Emits `bonded-lambdas` synchronized with `restraint-lambdas` because GROMACS controls
    `[ intermolecular_interactions ]` `[ bonds ]` type 6, `[ angles ]` type 1, and `[ dihedrals ]`
    type 2 via `bonded-lambdas` (leaving internal ligand bonds untouched under `couple-moltype`).
    """
    leg_norm = str(leg).strip().lower()
    if leg_norm not in {"complex", "bound", "solvent", "unbound"}:
        raise ValueError(f"Unsupported ABFE leg {leg!r}; expected complex|solvent")
    if leg_norm in {"complex", "bound"} and int(n_restraint_windows) < 2:
        raise ValueError("n_restraint_windows must be >= 2 for complex leg")
    if int(n_coul_windows) < 2 or int(n_vdw_windows) < 2:
        raise ValueError("n_coul_windows and n_vdw_windows must be >= 2")

    def _linspace(n: int) -> list[float]:
        return [round(i / float(n - 1), 4) for i in range(n)]

    restr: list[float] = []
    coul: list[float] = []
    vdw: list[float] = []

    if leg_norm in {"complex", "bound"}:
        # Stage 1: turn on Boresch restraints quadratically (dense near 0 where volume contracts sharply)
        r_vals = [round((i / float(n_restraint_windows - 1)) ** 2, 4) for i in range(n_restraint_windows)]
        for rv in r_vals:
            restr.append(rv)
            coul.append(0.0)
            vdw.append(0.0)
        # Stage 2: turn off electrostatics while restraints stay at 1.0
        for cv in _linspace(n_coul_windows)[1:]:
            restr.append(1.0)
            coul.append(cv)
            vdw.append(0.0)
        # Stage 3: turn off VDW with soft-core while restraints & coul remain decoupled
        for vv in _linspace(n_vdw_windows)[1:]:
            restr.append(1.0)
            coul.append(1.0)
            vdw.append(vv)
    else:
        for cv in _linspace(n_coul_windows):
            restr.append(0.0)
            coul.append(cv)
            vdw.append(0.0)
        for vv in _linspace(n_vdw_windows)[1:]:
            restr.append(0.0)
            coul.append(1.0)
            vdw.append(vv)

    lam_restr_str = " ".join(f"{x:.4f}" for x in restr)
    return {
        "leg": leg_norm,
        "n_windows": len(vdw),
        "bonded_lambdas": list(restr),
        "restraint_lambdas": restr,
        "coul_lambdas": coul,
        "vdw_lambdas": vdw,
        "mdp_lines": {
            "bonded-lambdas": lam_restr_str,
            "restraint-lambdas": lam_restr_str,
            "coul-lambdas": " ".join(f"{x:.4f}" for x in coul),
            "vdw-lambdas": " ".join(f"{x:.4f}" for x in vdw),
            "couple-lambda0": "vdw-q",
            "couple-lambda1": "none",
            "couple-intramol": "no",
        },
    }


def compute_abfe_binding_free_energy(
    *,
    dg_complex_decouple_kcal_mol: float,
    dg_complex_err_kcal_mol: float,
    dg_solvent_decouple_kcal_mol: float,
    dg_solvent_err_kcal_mol: float,
    boresch_spec: BoreschRestraintSpec,
    temperature_k: float = 310.0,
    dg_charge_correction_kcal_mol: float = 0.0,
    dg_charge_err_kcal_mol: float = 0.0,
    ligand_id: str = "LIG",
    complex_converged: bool = True,
    solvent_converged: bool = True,
) -> dict[str, Any]:
    """Assemble exact standard-state absolute binding free energy `dG_bind^0` (Boresch cycle).

    Thermodynamic cycle:
      1. Solvent leg decouples ligand from water to vacuum: `+dG_solvent_decouple` (typically > 0 for polar ligands)
      2. Vacuum ligand has Boresch restraints imposed: `+dG_restr_impose` (`= -dG_restr_release > 0`)
      3. Reverse complex leg couples restrained ligand into pocket and removes restraints: `-dG_complex_decouple`
      => `dG_bind^0 = dG_solvent_decouple - dG_complex_decouple - dG_restr_release + dG_charge_corr`
      Wait — let's verify the sign carefully!
      Follow the closed cycle from (Protein + Ligand in solvent at 1 M) -> (Bound Complex):
        Step A (Solvent -> Vacuum, 1 M):                  +dG_solvent_decouple
        Step B (Vacuum 1 M -> Vacuum restrained):         +dG_restr_impose  (= -dG_restr_release > 0)
        Step C (Vacuum restrained -> Bound restrained):   -dG_complex_couple_from_vac = -dG_complex_decouple_vdw_coul
        Step D (Bound restrained -> Bound unrestrained):  -dG_complex_restr_impose
      Since `dG_complex_decouple` (measured in GROMACS from `lambda=0` bound unrestrained to
      `lambda=1` vacuum restrained) equals `dG_complex_restr_impose + dG_complex_decouple_vdw_coul`,
      we have `-(Step C + Step D) = +dG_complex_decouple`, so:
        `dG_bind^0 = dG_solvent_decouple + dG_restr_impose - dG_complex_decouple + dG_charge_corr`
                   = `dG_solvent_decouple - dG_complex_decouple - dG_restr_release + dG_charge_corr`.
      Sanity check:
        If a tight binder has `dG_complex_decouple = +22 kcal/mol` (costs 22 kcal/mol to pull out of pocket + restrain),
        `dG_solvent_decouple = +6 kcal/mol` (costs 6 kcal/mol to pull out of water),
        and `dG_restr_impose = +7 kcal/mol` (entropic penalty of confining 1 M ligand to Boresch restraint volume),
        then `dG_bind^0 = +6 + 7 - 22 = -9 kcal/mol` (favorable nanomolar binding!).
        Matches Boresch et al. (2003) & Alchemical Best Practices (Mey et al., LiveCoMS 2020) identically!
    """
    corr = compute_boresch_analytical_correction(boresch_spec, temperature_k=temperature_k)
    dg_restr_impose = float(corr["dg_restr_impose_kcal_mol"])
    dg_bind = (
        float(dg_solvent_decouple_kcal_mol)
        - float(dg_complex_decouple_kcal_mol)
        + dg_restr_impose
        + float(dg_charge_correction_kcal_mol)
    )
    dg_bind_err = math.sqrt(
        float(dg_complex_err_kcal_mol) ** 2
        + float(dg_solvent_err_kcal_mol) ** 2
        + float(dg_charge_err_kcal_mol) ** 2
    )
    rt = R_KCAL_MOL_K * float(temperature_k)
    kd_molar = math.exp(max(-60.0, min(60.0, dg_bind / rt)))
    kd_nm = kd_molar * 1e9

    warnings = list(corr.get("warnings") or [])
    if not complex_converged:
        warnings.append("COMPLEX_LEG_UNCONVERGED")
    if not solvent_converged:
        warnings.append("SOLVENT_LEG_UNCONVERGED")

    return {
        "schema": ABFE_READOUT_SCHEMA,
        "ligand_id": str(ligand_id),
        "temperature_k": float(temperature_k),
        "dg_bind_kcal_mol": round(dg_bind, 4),
        "dg_bind_err_kcal_mol": round(dg_bind_err, 4),
        "predicted_kd_nM": round(kd_nm, 4) if kd_nm < 1e12 else None,
        "components_kcal_mol": {
            "dg_solvent_decouple": round(float(dg_solvent_decouple_kcal_mol), 4),
            "dg_complex_decouple": round(float(dg_complex_decouple_kcal_mol), 4),
            "dg_boresch_restraint_impose": round(dg_restr_impose, 4),
            "dg_boresch_restraint_release": round(float(corr["dg_restr_release_kcal_mol"]), 4),
            "dg_charge_correction": round(float(dg_charge_correction_kcal_mol), 4),
        },
        "boresch_restraint": corr,
        "converged": bool(complex_converged and solvent_converged and corr["collinearity_safe"]),
        "warnings": warnings,
    }
