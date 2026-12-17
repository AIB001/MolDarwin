"""End-State ML/MM Delta-Learning Reweighting Module (`MM -> ML/MM`) for PRISM RBFE/ABFE.

Implements statistically rigorous thermodynamic end-state corrections on lambda=0 and lambda=1
snapshots sampled under a classical molecular-mechanics (MM) force field, reweighted onto a
Machine-Learning Interatomic Potential (MLIP) such as MACE-OFF, AIMNet2, or ANI-2x:

  ddG_{ML/MM}(A -> B) = ddG_{MM}(A -> B)
                        + [dG_{MM->ML}^{bound}(B)   - dG_{MM->ML}^{bound}(A)]
                        - [dG_{MM->ML}^{unbound}(B) - dG_{MM->ML}^{unbound}(A)]

Core guarantees:
  1. Numerically stable log-sum-exp Zwanzig exponential averaging AND bidirectional BAR when
     both MM and ML/MM ensembles are supplied.
  2. Strict thermodynamic sanity & overlap/ESS fail-closed gating:
       - Kish effective sample size (`ess >= min_ess` and `ess_fraction >= min_ess_fraction`)
       - Single-snapshot weight dominance (`max_weight <= max_single_weight`)
       - Energy-gap spread check (`sigma_du_kt <= max_sigma_kt`, detecting exponential-bias regime)
       - 2nd-order Gaussian cumulant vs exact Zwanzig discrepancy diagnostic
       - Bootstrap uncertainty propagation
  3. Pluggable MLIP backend registry (`mace_off`, `aimnet2`, `ani2x`, or custom callable)
     with lazy imports so core PRISM has zero mandatory MLIP runtime dependency.

Pure Python 3.10+ stdlib at import time.
"""

from __future__ import annotations

import importlib
import inspect
import math
import random
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MLMM_ENDSTATE_SCHEMA = "md-prism-mlmm-endstate/1"
MLMM_RBFE_CORRECTION_SCHEMA = "md-prism-mlmm-rbfe-correction/1"

R_KCAL_MOL_K: float = 0.0019872042586408316
EV_TO_KCAL_MOL: float = 23.06054783061903
HARTREE_TO_KCAL_MOL: float = 627.5094740631
KJ_TO_KCAL_MOL: float = 1.0 / 4.184


def _kbt_kcal(temperature_k: float) -> float:
    t = float(temperature_k)
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature_k must be positive and finite, got {temperature_k!r}")
    return R_KCAL_MOL_K * t


def _logsumexp(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("Cannot compute logsumexp of empty sequence")
    m = max(values)
    if not math.isfinite(m):
        return m
    return m + math.log(sum(math.exp(v - m) for v in values))


def _validate_finite_energies(values: Sequence[float], name: str) -> list[float]:
    out: list[float] = []
    for idx, v in enumerate(values):
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{name}[{idx}] is not finite: {v!r}")
        out.append(fv)
    if not out:
        raise ValueError(f"{name} must be non-empty")
    return out


def compute_zwanzig_endstate_correction(
    u_mm_kcal: Sequence[float],
    u_ml_kcal: Sequence[float],
    *,
    temperature_k: float = 310.0,
    min_samples: int = 20,
    min_ess: float = 10.0,
    min_ess_fraction: float = 0.05,
    max_single_weight: float = 0.25,
    max_sigma_kt: float = 4.0,
    n_bootstrap: int = 200,
    bootstrap_seed: int = 42,
    statistical_inefficiency: float = 1.0,
    state_label: str = "endstate",
) -> dict[str, Any]:
    """Compute one-step Zwanzig `dG(MM -> ML/MM)` with Kish ESS, cumulant, and bootstrap diagnostics.

    Notes
    -----
    Adding any constant energy offset `C` to `u_ml_kcal` shifts `dg_correction_kcal_mol` by
    exactly `+C` while leaving importance weights, Kish ESS, variance, and bootstrap uncertainty
    100% invariant. Constant offsets cancel identically in the RBFE thermodynamic cycle.
    """
    mm = _validate_finite_energies(u_mm_kcal, "u_mm_kcal")
    ml = _validate_finite_energies(u_ml_kcal, "u_ml_kcal")
    if len(mm) != len(ml):
        raise ValueError(f"Length mismatch: len(u_mm_kcal)={len(mm)} != len(u_ml_kcal)={len(ml)}")

    n = len(mm)
    kbt = _kbt_kcal(temperature_k)
    beta = 1.0 / kbt
    g_ineff = max(1.0, float(statistical_inefficiency))

    du = [ml_i - mm_i for mm_i, ml_i in zip(mm, ml, strict=True)]
    mean_du = sum(du) / float(n)
    var_du = sum((x - mean_du) ** 2 for x in du) / float(max(1, n - 1)) if n > 1 else 0.0
    std_du = math.sqrt(max(0.0, var_du))
    sigma_kt = std_du * beta

    # Shift delta-U by its mean before exponentiation for rock-solid numerical stability:
    # dG = mean_du - kBT * ln( (1/N) * sum_i exp(-beta * (du_i - mean_du)) )
    neg_beta_centered = [-beta * (x - mean_du) for x in du]
    lse = _logsumexp(neg_beta_centered)
    dg_zwanzig = mean_du - kbt * (lse - math.log(float(n)))

    # Normalized importance weights w_i = exp(-beta * du_i) / sum_j exp(-beta * du_j)
    log_weights = [val - lse for val in neg_beta_centered]
    weights = [math.exp(lw) for lw in log_weights]
    sum_w2 = sum(w * w for w in weights)
    kish_ess = (1.0 / sum_w2) if sum_w2 > 0.0 else 0.0
    ess_effective = kish_ess / g_ineff
    ess_fraction = ess_effective / float(n)
    max_weight = max(weights)

    # Second-order Gaussian cumulant approximation cross-check
    dg_cumulant2 = mean_du - 0.5 * beta * var_du
    cumulant_gap = abs(dg_zwanzig - dg_cumulant2)

    # Shannon weight entropy relative to uniform distribution: H / ln(N) in [0, 1]
    shannon_h = -sum(w * math.log(w) for w in weights if w > 0.0)
    normalized_entropy = (shannon_h / math.log(float(n))) if n > 1 else 0.0

    # Deterministic bootstrap standard error (scaled by sqrt(statistical_inefficiency))
    if n >= 2 and int(n_bootstrap) > 0:
        rng = random.Random(int(bootstrap_seed))
        boot_vals: list[float] = []
        for _ in range(int(n_bootstrap)):
            sample_du = [du[rng.randrange(n)] for _ in range(n)]
            m_s = sum(sample_du) / float(n)
            nb_s = [-beta * (x - m_s) for x in sample_du]
            dg_s = m_s - kbt * (_logsumexp(nb_s) - math.log(float(n)))
            boot_vals.append(dg_s)
        b_mean = sum(boot_vals) / float(len(boot_vals))
        b_var = sum((v - b_mean) ** 2 for v in boot_vals) / float(max(1, len(boot_vals) - 1))
        dg_err = math.sqrt(max(0.0, b_var) * g_ineff)
    else:
        dg_err = 0.0

    warnings: list[str] = []
    if n < int(min_samples):
        warnings.append(f"INSUFFICIENT_SAMPLES(n={n}<{int(min_samples)})")
    if ess_effective < float(min_ess):
        warnings.append(f"LOW_KISH_ESS(ess={ess_effective:.2f}<{float(min_ess):.1f})")
    if ess_fraction < float(min_ess_fraction):
        warnings.append(f"LOW_ESS_FRACTION(frac={ess_fraction:.4f}<{float(min_ess_fraction):.3f})")
    if max_weight > float(max_single_weight):
        warnings.append(f"SINGLE_SNAPSHOT_DOMINANCE(w_max={max_weight:.3f}>{float(max_single_weight):.2f})")
    if sigma_kt > float(max_sigma_kt):
        warnings.append(
            f"HIGH_VARIANCE_SWITCHING_REQUIRED(sigma_du={sigma_kt:.2f}kT>{float(max_sigma_kt):.1f}kT)"
        )

    reliable = len(warnings) == 0
    return {
        "schema": MLMM_ENDSTATE_SCHEMA,
        "estimator": "zwanzig_fep",
        "state_label": state_label,
        "temperature_k": float(temperature_k),
        "n_samples": n,
        "statistical_inefficiency": g_ineff,
        "dg_correction_kcal_mol": round(dg_zwanzig, 4),
        "dg_err_kcal_mol": round(dg_err, 4),
        "mean_du_kcal_mol": round(mean_du, 4),
        "std_du_kcal_mol": round(std_du, 4),
        "sigma_du_kt": round(sigma_kt, 4),
        "dg_cumulant2_kcal_mol": round(dg_cumulant2, 4),
        "cumulant_discrepancy_kcal_mol": round(cumulant_gap, 4),
        "kish_ess": round(ess_effective, 3),
        "raw_kish_ess": round(kish_ess, 3),
        "ess_fraction": round(ess_fraction, 4),
        "max_weight": round(max_weight, 4),
        "normalized_weight_entropy": round(normalized_entropy, 4),
        "reweighting_reliable": reliable,
        "recommended_action": (
            "ACCEPT_ONE_STEP_REWEIGHTING"
            if reliable
            else "USE_NON_EQUILIBRIUM_SWITCHING_OR_INTERMEDIATE_ML_LAMBDA"
        ),
        "warnings": warnings,
    }


def _fermi(x: float) -> float:
    if x >= 40.0:
        return 0.0
    if x <= -40.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(x))


def compute_bar_endstate_correction(
    du_forward_mm_kcal: Sequence[float],
    du_reverse_ml_kcal: Sequence[float],
    *,
    temperature_k: float = 310.0,
    min_overlap: float = 0.03,
    state_label: str = "endstate_bar",
) -> dict[str, Any]:
    """Bidirectional Bennett Acceptance Ratio (BAR) for `MM -> ML/MM` end-state correction.

    Parameters
    ----------
    du_forward_mm_kcal:
        `U_ML(x) - U_MM(x)` evaluated on configurations sampled from the MM ensemble.
    du_reverse_ml_kcal:
        `U_MM(x) - U_ML(x)` evaluated on configurations sampled from the ML/MM ensemble.
    """
    fwd = _validate_finite_energies(du_forward_mm_kcal, "du_forward_mm_kcal")
    rev = _validate_finite_energies(du_reverse_ml_kcal, "du_reverse_ml_kcal")
    kbt = _kbt_kcal(temperature_k)
    beta = 1.0 / kbt
    n_f, n_r = len(fwd), len(rev)
    w_f = [beta * x for x in fwd]
    w_r = [beta * x for x in rev]
    ln_ratio = math.log(float(n_f) / float(n_r))

    # Fixed-point / bracketed root solve of BAR implicit equation in dimensionless beta*dG:
    #   sum_i f(w_f_i - C) = sum_j f(w_r_j + C)
    # Detailed balance gives p_1(x)/p_0(x) = exp(beta*dG - w_f(x)), so:
    #   N_f * E_0[f(w_f - C)] = N_r * exp(beta*dG - C) * E_0[f(w_f - C)]
    #   => C* = beta*dG - ln(N_f / N_r)  =>  beta*dG = C* + ln(N_f / N_r).
    def _residual(c: float) -> float:
        lhs = sum(_fermi(w - c) for w in w_f)
        rhs = sum(_fermi(w + c) for w in w_r)
        return lhs - rhs

    # Bracket robustly around midpoint of forward and negative reverse means.
    # _residual(c) = sum f(w_f - c) - sum f(w_r + c) is STRICTLY INCREASING in c,
    # because f(x) = 1/(1+exp(x)) decreases with x.
    c_init = 0.5 * (sum(w_f) / n_f - sum(w_r) / n_r) - ln_ratio
    span = max(10.0, max(abs(x) for x in w_f) + max(abs(x) for x in w_r) + abs(ln_ratio) + 10.0)
    lo, hi = c_init - span, c_init + span
    for _ in range(20):
        if _residual(lo) <= 0.0 and _residual(hi) >= 0.0:
            break
        span *= 2.0
        lo, hi = c_init - span, c_init + span
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _residual(mid) > 0.0:
            hi = mid
        else:
            lo = mid
        if abs(hi - lo) < 1e-11:
            break
    c_star = 0.5 * (lo + hi)
    df_kt = c_star + ln_ratio
    dg_kcal = df_kt * kbt

    # Asymptotic BAR variance (Shirts et al., PRL 2003, Eq. 10-12)
    f_fwd = [_fermi(w - c_star) for w in w_f]
    f_rev = [_fermi(w + c_star) for w in w_r]
    denom_f = sum(f * (1.0 - f) for f in f_fwd)
    denom_r = sum(f * (1.0 - f) for f in f_rev)
    info = denom_f + denom_r
    if info > 1e-12:
        var_kt = max(0.0, (1.0 / info) - (1.0 / n_f + 1.0 / n_r))
        dg_err = math.sqrt(var_kt) * kbt
    else:
        dg_err = float("inf")

    # Sample-size-invariant symmetrized Bennett phase-space overlap in [0, 1]
    # Evaluated at df_kt (free of ln(N_f/N_r) offset): equals 1.0 for identical distributions
    # regardless of N_f / N_r ratio, and -> 0.0 when ensembles do not overlap.
    mean_sym_fwd = sum(_fermi(w - df_kt) for w in w_f) / float(n_f)
    mean_sym_rev = sum(_fermi(w + df_kt) for w in w_r) / float(n_r)
    overlap = max(0.0, min(1.0, mean_sym_fwd + mean_sym_rev))

    warnings: list[str] = []
    if overlap < float(min_overlap):
        warnings.append(f"LOW_BAR_OVERLAP(overlap={overlap:.4f}<{float(min_overlap):.3f})")
    if not math.isfinite(dg_err):
        warnings.append("DEGENERATE_BAR_VARIANCE")

    return {
        "schema": MLMM_ENDSTATE_SCHEMA,
        "estimator": "bar_bidirectional",
        "state_label": state_label,
        "temperature_k": float(temperature_k),
        "n_forward_samples": n_f,
        "n_reverse_samples": n_r,
        "dg_correction_kcal_mol": round(dg_kcal, 4),
        "dg_err_kcal_mol": round(dg_err, 4) if math.isfinite(dg_err) else None,
        "phase_space_overlap": round(overlap, 4),
        "reweighting_reliable": len(warnings) == 0,
        "warnings": warnings,
    }


def apply_mlmm_rbfe_correction(
    ddg_mm_kcal_mol: float,
    ddg_mm_err_kcal_mol: float,
    *,
    bound_a: Mapping[str, Any],
    bound_b: Mapping[str, Any],
    unbound_a: Mapping[str, Any] | None = None,
    unbound_b: Mapping[str, Any] | None = None,
    fallback_to_mm_if_unreliable: bool = True,
) -> dict[str, Any]:
    """Combine end-state `MM -> ML/MM` corrections into a cycle-consistent `ddG_{ML/MM}(A -> B)`.

    Strictly enforces fail-closed gating: if any required end-state fails ESS/overlap/variance
    checks, `mlmm_reliable=False` and `effective_ddg_kcal_mol` preserves the MM estimate when
    `fallback_to_mm_if_unreliable=True` (never silently corrupting RBFE with noisy exponential tails).
    """
    if (unbound_a is None) != (unbound_b is None):
        raise ValueError("Provide both unbound_a and unbound_b, or omit both")

    has_unbound = unbound_a is not None and unbound_b is not None
    states: list[tuple[str, Mapping[str, Any]]] = (
        [("bound_a", bound_a), ("bound_b", bound_b), ("unbound_a", unbound_a), ("unbound_b", unbound_b)]  # type: ignore[list-item]
        if has_unbound
        else [("bound_a", bound_a), ("bound_b", bound_b)]
    )

    def _extract_endstate_dg(st: Mapping[str, Any]) -> tuple[float | None, float]:
        raw_dg = st.get("dg_correction_kcal_mol")
        if raw_dg is None or isinstance(raw_dg, bool):
            return None, 0.0
        dg_val = float(raw_dg)
        if not math.isfinite(dg_val):
            return None, 0.0
        raw_err = st.get("dg_err_kcal_mol")
        err_val = float(raw_err) if isinstance(raw_err, (int, float)) and not isinstance(raw_err, bool) and math.isfinite(float(raw_err)) else 0.0
        return dg_val, err_val

    dg_ba, err_ba = _extract_endstate_dg(bound_a)
    dg_bb, err_bb = _extract_endstate_dg(bound_b)
    if has_unbound:
        dg_ua, err_ua = _extract_endstate_dg(unbound_a)  # type: ignore[arg-type]
        dg_ub, err_ub = _extract_endstate_dg(unbound_b)  # type: ignore[arg-type]
    else:
        dg_ua = dg_ub = 0.0
        err_ua = err_ub = 0.0

    missing_energy_states = [
        lbl
        for lbl, val in (
            ("bound_a", dg_ba),
            ("bound_b", dg_bb),
            *( [("unbound_a", dg_ua), ("unbound_b", dg_ub)] if has_unbound else [] ),
        )
        if val is None
    ]
    if missing_energy_states:
        if not fallback_to_mm_if_unreliable:
            raise ValueError(f"Missing finite dg_correction_kcal_mol for endstate(s): {missing_energy_states}")
        warnings = [f"ENDSTATE_UNAVAILABLE:{lbl}" for lbl in missing_energy_states]
        if not has_unbound:
            warnings.append("UNBOUND_ENDSTATE_OMITTED_INTRAMOLECULAR_CANCELLATION_INCOMPLETE")
        return {
            "schema": MLMM_RBFE_CORRECTION_SCHEMA,
            "ddg_mm_kcal_mol": round(float(ddg_mm_kcal_mol), 4),
            "ddg_mm_err_kcal_mol": round(float(ddg_mm_err_kcal_mol), 4),
            "bound_delta_correction_kcal_mol": None,
            "unbound_delta_correction_kcal_mol": None,
            "net_mlmm_correction_kcal_mol": None,
            "ddg_mlmm_kcal_mol": None,
            "ddg_mlmm_err_kcal_mol": None,
            "effective_ddg_kcal_mol": round(float(ddg_mm_kcal_mol), 4),
            "effective_ddg_err_kcal_mol": round(float(ddg_mm_err_kcal_mol), 4),
            "mlmm_applied": False,
            "mlmm_reliable": False,
            "min_endstate_kish_ess": None,
            "warnings": warnings,
        }

    delta_bound = float(dg_bb) - float(dg_ba)  # type: ignore[arg-type]
    delta_unbound = float(dg_ub) - float(dg_ua)  # type: ignore[arg-type]
    net_correction = delta_bound - delta_unbound
    ddg_mlmm = float(ddg_mm_kcal_mol) + net_correction
    ddg_mlmm_err = math.sqrt(
        float(ddg_mm_err_kcal_mol) ** 2 + err_ba ** 2 + err_bb ** 2 + err_ua ** 2 + err_ub ** 2
    )

    warnings: list[str] = []
    min_ess_seen: float | None = None
    for label, st in states:
        if not bool(st.get("reweighting_reliable", False)):
            warnings.append(f"ENDSTATE_UNRELIABLE:{label}")
        ess = st.get("kish_ess")
        if isinstance(ess, (int, float)) and math.isfinite(float(ess)):
            min_ess_seen = float(ess) if min_ess_seen is None else min(min_ess_seen, float(ess))
    if not has_unbound:
        warnings.append("UNBOUND_ENDSTATE_OMITTED_INTRAMOLECULAR_CANCELLATION_INCOMPLETE")

    reliable = all(bool(st.get("reweighting_reliable", False)) for _, st in states) and has_unbound
    effective_ddg = ddg_mlmm if (reliable or not fallback_to_mm_if_unreliable) else float(ddg_mm_kcal_mol)
    effective_err = ddg_mlmm_err if (reliable or not fallback_to_mm_if_unreliable) else float(ddg_mm_err_kcal_mol)

    return {
        "schema": MLMM_RBFE_CORRECTION_SCHEMA,
        "ddg_mm_kcal_mol": round(float(ddg_mm_kcal_mol), 4),
        "ddg_mm_err_kcal_mol": round(float(ddg_mm_err_kcal_mol), 4),
        "bound_delta_correction_kcal_mol": round(delta_bound, 4),
        "unbound_delta_correction_kcal_mol": round(delta_unbound, 4) if has_unbound else None,
        "net_mlmm_correction_kcal_mol": round(net_correction, 4),
        "ddg_mlmm_kcal_mol": round(ddg_mlmm, 4),
        "ddg_mlmm_err_kcal_mol": round(ddg_mlmm_err, 4),
        "effective_ddg_kcal_mol": round(effective_ddg, 4),
        "effective_ddg_err_kcal_mol": round(effective_err, 4),
        "mlmm_applied": bool(reliable or not fallback_to_mm_if_unreliable),
        "mlmm_reliable": reliable,
        "min_endstate_kish_ess": round(min_ess_seen, 3) if min_ess_seen is not None else None,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Pluggable MLIP Backend Interface & Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SnapshotGeometry:
    """Single molecular snapshot for MLIP single-point energy evaluation (Angstrom coordinates)."""

    elements: tuple[str, ...]
    coords_angstrom: tuple[tuple[float, float, float], ...]
    total_charge: int = 0
    mm_energy_kcal_mol: float | None = None

    def __post_init__(self) -> None:
        if len(self.elements) == 0 or len(self.elements) != len(self.coords_angstrom):
            raise ValueError("elements and coords_angstrom must be non-empty and equal length")


class MLIPPotentialBackend(ABC):
    """Abstract interface for pluggable ML interatomic potential backends."""

    backend_name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the required third-party MLIP runtime is importable."""

    @abstractmethod
    def evaluate_energy_kcal_mol(self, snapshot: SnapshotGeometry) -> float:
        """Evaluate single-point potential energy in kcal/mol for one snapshot."""

    def evaluate_batch_kcal_mol(self, snapshots: Sequence[SnapshotGeometry]) -> list[float]:
        """Evaluate potential energies in kcal/mol across a trajectory of snapshots."""
        return [self.evaluate_energy_kcal_mol(snap) for snap in snapshots]


class CallableMLIPBackend(MLIPPotentialBackend):
    """Pluggable backend wrapping any Python energy callable `(elements, coords_A, charge) -> kcal/mol`."""

    backend_name = "callable"

    def __init__(
        self,
        energy_fn: Callable[[tuple[str, ...], tuple[tuple[float, float, float], ...], int], float],
        *,
        name: str = "callable",
    ) -> None:
        self._energy_fn = energy_fn
        self.backend_name = name

    def is_available(self) -> bool:
        return True

    def evaluate_energy_kcal_mol(self, snapshot: SnapshotGeometry) -> float:
        val = float(self._energy_fn(snapshot.elements, snapshot.coords_angstrom, snapshot.total_charge))
        if not math.isfinite(val):
            raise ValueError(f"MLIP backend {self.backend_name!r} returned non-finite energy: {val!r}")
        return val


class MACEOFFBackend(MLIPPotentialBackend):
    """Lazy MACE-OFF23/24 MLIP backend (`mace.calculators.mace_off`, eV -> kcal/mol)."""

    backend_name = "mace_off"

    def __init__(self, model: str = "medium", device: str = "cuda", default_dtype: str = "float64") -> None:
        self.model = str(model)
        self.device = str(device)
        self.default_dtype = str(default_dtype)
        self._calc: Any = None

    def is_available(self) -> bool:
        try:
            importlib.import_module("mace.calculators")
            importlib.import_module("ase")
            return True
        except Exception:
            return False

    def _get_calculator(self) -> Any:
        if self._calc is None:
            mace_calc = importlib.import_module("mace.calculators")
            self._calc = mace_calc.mace_off(
                model=self.model,
                device=self.device,
                default_dtype=self.default_dtype,
            )
        return self._calc

    def evaluate_energy_kcal_mol(self, snapshot: SnapshotGeometry) -> float:
        if snapshot.total_charge != 0:
            raise ValueError(
                f"MACE-OFF supports neutral systems only (got total_charge={snapshot.total_charge}); use AIMNet2 for charged ligands."
            )
        ase = importlib.import_module("ase")
        atoms = ase.Atoms(symbols=list(snapshot.elements), positions=[list(c) for c in snapshot.coords_angstrom])
        atoms.calc = self._get_calculator()
        return float(atoms.get_potential_energy()) * EV_TO_KCAL_MOL


_ATOMIC_NUMBERS: dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18,
    "K": 19, "Ca": 20, "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27,
    "Ni": 28, "Cu": 29, "Zn": 30, "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35, "Kr": 36,
    "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41, "Mo": 42, "Tc": 43, "Ru": 44, "Rh": 45,
    "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50, "Sb": 51, "Te": 52, "I": 53, "Xe": 54,
}


class AIMNet2Backend(MLIPPotentialBackend):
    """Lazy AIMNet2 MLIP backend (`aimnet2calc.AIMNet2Calculator`, supports charged ligands, eV -> kcal/mol)."""

    backend_name = "aimnet2"

    def __init__(self, model: str = "aimnet2") -> None:
        self.model = str(model)
        self._calc: Any = None

    def is_available(self) -> bool:
        try:
            importlib.import_module("aimnet2calc")
            importlib.import_module("numpy")
            return True
        except Exception:
            return False

    def _get_calculator(self) -> Any:
        if self._calc is None:
            mod = importlib.import_module("aimnet2calc")
            self._calc = mod.AIMNet2Calculator(self.model)
        return self._calc

    def evaluate_energy_kcal_mol(self, snapshot: SnapshotGeometry) -> float:
        np = importlib.import_module("numpy")
        z_list: list[int] = []
        for el in snapshot.elements:
            norm_el = str(el).strip().capitalize()
            if norm_el not in _ATOMIC_NUMBERS:
                raise ValueError(f"Unsupported element symbol for AIMNet2: {el!r}")
            z_list.append(_ATOMIC_NUMBERS[norm_el])
        numbers = np.array(z_list, dtype=np.int64)
        coord = np.array(snapshot.coords_angstrom, dtype=np.float64)
        res = self._get_calculator()({"coord": coord, "numbers": numbers, "charge": float(snapshot.total_charge)})
        raw_e = float(np.asarray(res["energy"]).reshape(-1)[0])
        energy_kcal = raw_e * EV_TO_KCAL_MOL
        if not math.isfinite(energy_kcal):
            raise ValueError(f"AIMNet2 returned non-finite energy: {raw_e!r}")
        return energy_kcal


class ANI2xBackend(MLIPPotentialBackend):
    """Lazy TorchANI ANI-2x backend (`torchani.models.ANI2x`, neutral CHNOFSCl, Hartree -> kcal/mol)."""

    backend_name = "ani2x"
    PRECISIONS = ("float32", "float64")
    DEFAULT_PRECISION = "float32"
    SUPPORTED_ELEMENTS = frozenset({"H", "C", "N", "O", "F", "S", "Cl"})

    _Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "S": 16, "Cl": 17}

    def __init__(self, device: str = "cpu", *, batch_size: int = 1, precision: str = DEFAULT_PRECISION) -> None:
        if precision not in self.PRECISIONS:
            raise ValueError("precision must be float32 or float64")
        self.precision = precision
        self.device = str(device)
        self.batch_size = self.validate_batch_size(batch_size)
        self._model: Any = None

    @staticmethod
    def validate_batch_size(value: int) -> int:
        if type(value) is not int or not 1 <= value <= 256:
            raise ValueError("batch_size must be an integer in [1, 256]")
        return value

    def is_available(self) -> bool:
        try:
            importlib.import_module("torchani")
            importlib.import_module("torch")
            return True
        except Exception:
            return False

    def _get_model(self) -> Any:
        if self._model is None:
            torchani = importlib.import_module("torchani")
            model = torchani.models.ANI2x(periodic_table_index=True)
            if self.precision == "float64":
                model = model.double()
            self._model = model.to(self.device).eval()
        return self._model

    @classmethod
    def validate_snapshot(cls, snapshot: SnapshotGeometry) -> None:
        if snapshot.total_charge != 0:
            raise ValueError(f"ANI-2x requires neutral total_charge=0 (got {snapshot.total_charge})")
        unsupported = sorted(set(snapshot.elements) - cls.SUPPORTED_ELEMENTS)
        if unsupported:
            raise ValueError(f"ANI-2x does not support elements: {unsupported}")
        if any(len(row) != 3 or not all(math.isfinite(x) for x in row) for row in snapshot.coords_angstrom):
            raise ValueError("Each atom needs three finite coordinates in Angstrom")

    def evaluate_energy_kcal_mol(self, snapshot: SnapshotGeometry) -> float:
        return self.evaluate_batch_kcal_mol([snapshot])[0]

    def evaluate_batch_kcal_mol(
        self, snapshots: Sequence[SnapshotGeometry], *, batch_size: int | None = None
    ) -> list[float]:
        """Group equal atom counts without padding. Restore input order before returning."""
        size = self.batch_size if batch_size is None else self.validate_batch_size(batch_size)
        groups: dict[int, list[int]] = {}
        for i, snapshot in enumerate(snapshots):
            self.validate_snapshot(snapshot)
            groups.setdefault(len(snapshot.elements), []).append(i)
        if not groups:
            return []
        torch = importlib.import_module("torch")
        model = self._get_model()
        result = [0.0] * len(snapshots)
        dtype = getattr(torch, self.precision)
        if next(model.parameters()).dtype != dtype:
            raise RuntimeError("ANI-2x model precision differs from requested precision")
        with torch.no_grad(), torch.autocast(device_type=torch.device(self.device).type, enabled=False):
            for atoms, indices in groups.items():
                # Bound the all-pairs work per forward for larger snapshots.
                step = min(size, max(1, 65536 // (atoms * atoms)))
                for start in range(0, len(indices), step):
                    ids = indices[start:start + step]
                    species = torch.tensor(
                        [[self._Z[el] for el in snapshots[i].elements] for i in ids],
                        dtype=torch.long, device=self.device,
                    )
                    coords = torch.tensor(
                        [snapshots[i].coords_angstrom for i in ids], dtype=dtype, device=self.device
                    )
                    energies = model((species, coords)).energies.detach().cpu().tolist()
                    if len(energies) != len(ids):
                        raise ValueError("Unexpected ANI-2x energy count")
                    for idx, hartree in zip(ids, energies):
                        value = float(hartree) * HARTREE_TO_KCAL_MOL
                        if not math.isfinite(value):
                            raise ValueError("ANI-2x returned a non-finite energy")
                        result[idx] = value
        return result


_MLIP_REGISTRY: dict[str, type[MLIPPotentialBackend]] = {
    "mace_off": MACEOFFBackend,
    "aimnet2": AIMNet2Backend,
    "ani2x": ANI2xBackend,
}


def register_mlip_backend(name: str, backend_cls: type[MLIPPotentialBackend]) -> None:
    """Register a concrete backend without silently replacing an existing implementation."""
    key = name.strip().lower() if isinstance(name, str) else ""
    if not key:
        raise ValueError("Backend name must be non-empty")
    if key in _MLIP_REGISTRY:
        raise ValueError(f"MLIP backend already registered: {key}")
    if not isinstance(backend_cls, type) or not issubclass(backend_cls, MLIPPotentialBackend) or inspect.isabstract(backend_cls):
        raise TypeError("Expected a concrete MLIPPotentialBackend subclass")
    _MLIP_REGISTRY[key] = backend_cls


def list_mlip_backends() -> dict[str, dict[str, Any]]:
    """List registered MLIP backends and their local runtime availability."""
    out: dict[str, dict[str, Any]] = {}
    for name, cls in sorted(_MLIP_REGISTRY.items()):
        try:
            inst = cls()
            avail = bool(inst.is_available())
        except Exception:
            avail = False
        out[name] = {
            "backend": name, "available": avail, "class": cls.__name__,
            "inference_verified": False,
        }
    return out


def get_mlip_backend(name: str, **kwargs: Any) -> MLIPPotentialBackend:
    """Instantiate a registered MLIP backend by name."""
    key = str(name or "").strip().lower()
    if key not in _MLIP_REGISTRY:
        raise KeyError(f"Unknown MLIP backend {name!r}; registered: {sorted(_MLIP_REGISTRY)}")
    return _MLIP_REGISTRY[key](**kwargs)


def reweight_snapshots_with_backend(
    snapshots: Sequence[SnapshotGeometry],
    backend: MLIPPotentialBackend,
    *,
    u_mm_kcal: Sequence[float] | None = None,
    temperature_k: float = 310.0,
    state_label: str = "endstate",
    **zwanzig_kwargs: Any,
) -> dict[str, Any]:
    """Evaluate `backend` across MM snapshots and compute Zwanzig `MM -> ML/MM` correction."""
    if not snapshots:
        raise ValueError("snapshots must be non-empty")
    if not backend.is_available():
        return {
            "schema": MLMM_ENDSTATE_SCHEMA,
            "ok": False,
            "backend": backend.backend_name,
            "state_label": state_label,
            "reweighting_reliable": False,
            "error": f"mlip_backend_unavailable:{backend.backend_name}",
            "warnings": [f"MLIP_BACKEND_UNAVAILABLE:{backend.backend_name}"],
        }
    mm_vals: list[float] = (
        [float(x) for x in u_mm_kcal]
        if u_mm_kcal is not None
        else [
            float(s.mm_energy_kcal_mol)
            if s.mm_energy_kcal_mol is not None
            else (_ for _ in ()).throw(ValueError("Missing mm_energy_kcal_mol on snapshot"))
            for s in snapshots
        ]
    )
    ml_vals = backend.evaluate_batch_kcal_mol(snapshots)
    result = compute_zwanzig_endstate_correction(
        mm_vals,
        ml_vals,
        temperature_k=temperature_k,
        state_label=state_label,
        **zwanzig_kwargs,
    )
    result["ok"] = True
    result["backend"] = backend.backend_name
    return result
