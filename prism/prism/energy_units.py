"""Energy conventions shared by native FEP analysis and the lightweight readout."""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

KJ_PER_KCAL = 4.184
R_KCAL_MOL_K = 8.31446261815324 / (1000.0 * KJ_PER_KCAL)
_UNIT = re.compile(r"\b(kcal/mol|kJ/mol|kT)\b", re.I)
_TEMPERATURE = re.compile(r"\bT\s*=\s*([+\-.\deE]+)\s*\(?K\b", re.I)


def kelvin(value: Any) -> float:
    """Require an explicit, positive absolute temperature for reduced quantities."""
    try:
        temp = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid temperature in kelvin: {value!r}") from exc
    if not math.isfinite(temp) or temp <= 0:
        raise ValueError(f"Invalid temperature in kelvin: {value!r}")
    return temp


def kcal_scale(unit: str, temperature: float | None = None) -> float:
    """Return the multiplier from a declared energy unit to kcal/mol."""
    key = str(unit).strip().lower()
    if key == "kt":
        return R_KCAL_MOL_K * kelvin(temperature)
    if key == "kj/mol":
        return 1.0 / KJ_PER_KCAL
    if key == "kcal/mol":
        return 1.0
    raise ValueError(f"Unsupported or missing energy unit: {unit!r}")


def matrix_scale(matrix: Any, *, temperature: float | None = None, reference: Any = None) -> float:
    """Honor alchemlyb metadata. Associated errors may inherit the fit's metadata."""
    attrs = getattr(matrix, "attrs", {})
    source = getattr(reference, "attrs", {})
    unit = attrs.get("energy_unit", source.get("energy_unit"))
    temp = attrs.get("temperature", source.get("temperature", temperature))
    if temp is not None:
        temp = kelvin(temp)
        for expected in (temperature, source.get("temperature")):
            if expected is not None and not math.isclose(temp, kelvin(expected)):
                raise ValueError(f"Conflicting energy matrix temperatures: {temp} and {expected} K")
    return kcal_scale(unit, temp)


def fitted_free_energy_kcal(fitted: Any, *, temperature: float | None = None) -> tuple[float, float | None]:
    """Read endpoints without mutating the fitted matrices or inventing missing precision."""
    delta = fitted.delta_f_
    value = float(delta.iloc[0, -1]) * matrix_scale(delta, temperature=temperature)
    if not math.isfinite(value):
        raise ValueError("Non-finite free energy")
    errors = getattr(fitted, "d_delta_f_", None)
    if errors is None:
        return value, None
    error = float(errors.iloc[0, -1]) * matrix_scale(errors, temperature=temperature, reference=delta)
    # BAR explicitly leaves non-neighbour uncertainties undefined due to covariance.
    if math.isnan(error):
        return value, None
    if not math.isfinite(error) or error < 0:
        raise ValueError(f"Invalid free energy uncertainty: {error}")
    return value, error


def xvg_unit(path: Path, temperature: float) -> str:
    """Check GROMACS XVG headers before a parser applies its own temperature or units."""
    requested = kelvin(temperature)
    unit = "kJ/mol"  # Native GROMACS convention for files without a y-axis label.
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line = line.strip()
            if not line or line.startswith(("#", ";")):
                continue
            if not line.startswith("@"):
                break
            tag = line.lstrip("@").lstrip().lower()
            if tag.startswith("subtitle"):
                match = _TEMPERATURE.search(line)
                if match and not math.isclose(kelvin(match[1]), requested, abs_tol=0.001):
                    raise ValueError(f"{path}: XVG temperature {match[1]} K differs from {requested} K")
            elif re.match(r"yaxis\s+label\b", tag):
                units = {name.lower() for name in _UNIT.findall(line)}
                if len(units) > 1:
                    raise ValueError(f"{path}: ambiguous energy units in {line!r}")
                if units:
                    unit = next(iter(units))
                elif "(" in tag or "[" in tag:
                    raise ValueError(f"{path}: unrecognized energy unit in {line!r}")
    return unit
