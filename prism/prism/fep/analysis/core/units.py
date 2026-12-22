"""Energy metadata shared by FEP fits, profiles and diagnostics."""

import math
from dataclasses import dataclass
from itertools import chain
from numbers import Real
from typing import Any, Iterable

import pandas as pd

R_KJ_MOL_K = 0.00831446261815324
KJ_PER_KCAL = 4.184


class AnalysisDataError(ValueError):
    """Invalid analysis data must not be treated as a recoverable fit failure."""


def validate_temperature(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise AnalysisDataError(f"Expected a positive finite temperature in kelvin, got {value!r}")
    return float(value)


def valid_error(value: object) -> float | None:
    """Unreported or invalid uncertainties are unavailable, not measured zeros."""
    if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
        return float(value)
    return None


def format_error(value: object, digits: int = 2) -> str:
    error = valid_error(value)
    return "N/A" if error is None else f"{error:.{digits}f}"


@dataclass(frozen=True)
class EnergyMetadata:
    energy_unit: str
    temperature: float

    def __post_init__(self) -> None:
        if not isinstance(self.energy_unit, str) or self.energy_unit not in ("kT", "kJ/mol", "kcal/mol"):
            raise AnalysisDataError(f"Missing or unsupported energy_unit: {self.energy_unit!r}")
        validate_temperature(self.temperature)

    def to_kcal(self, value: float) -> float:
        """Convert one energy or uncertainty using the source frame's units."""
        if isinstance(value, bool) or not isinstance(value, Real):
            raise AnalysisDataError(f"Expected a finite energy, got {value!r}")
        kcal = float(value)
        if self.energy_unit == "kT":
            kcal *= R_KJ_MOL_K * self.temperature / KJ_PER_KCAL
        elif self.energy_unit == "kJ/mol":
            kcal /= KJ_PER_KCAL
        if not math.isfinite(kcal):
            raise AnalysisDataError(f"Expected a finite energy, got {value!r}")
        return float(kcal)

    def error_kcal(self, value: object) -> float | None:
        error = valid_error(value)
        return None if error is None else self.to_kcal(error)


def energy_metadata(frames: Iterable[pd.DataFrame], temperature: float | None = None) -> EnergyMetadata:
    """Check before concatenation, which can discard conflicting frame attributes."""
    expected = None
    if temperature is not None:
        temperature = validate_temperature(temperature)
    for frame in frames:
        attrs = getattr(frame, "attrs", {})
        current = EnergyMetadata(attrs.get("energy_unit"), attrs.get("temperature"))
        if temperature is not None and current.temperature != temperature:
            raise AnalysisDataError(f"Frame temperature {current.temperature} K differs from requested {temperature} K")
        if expected is not None and current != expected:
            raise AnalysisDataError(f"Inconsistent energy_unit or temperature: {expected} vs {current}")
        expected = current
    if expected is None:
        raise AnalysisDataError("No energy frames supplied")
    return expected


def fitted_frames(model: Any) -> list[pd.DataFrame]:
    """Only pair uncertainties with the same ordered states as the energy matrix."""
    delta = getattr(model, "delta_f_", None)
    errors = getattr(model, "d_delta_f_", None)
    if errors is not None and (
        delta is None or not delta.index.equals(errors.index) or not delta.columns.equals(errors.columns)
    ):
        raise AnalysisDataError("Free energy and uncertainty states do not match")
    return [frame for frame in (delta, errors, getattr(model, "dhdl", None)) if frame is not None]


def validate_legs(bound: list, unbound: list, temperature: float | None = None) -> None:
    """Check all windows, repeats and both legs before combining estimates."""
    energy_metadata(chain.from_iterable(chain(bound, unbound)), temperature)
