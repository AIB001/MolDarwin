"""Standard-library FEP protocol checks shared by the builder and standalone worker."""

from __future__ import annotations

import configparser
import math
from pathlib import Path

_COMPONENTS = ("coul", "vdw", "bonded", "mass")


def _number(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _validate_lambda_states(columns: dict, count: int) -> None:
    if type(count) is not int or count < 2:
        raise ValueError("A lambda schedule needs at least two windows")
    for name, values in columns.items():
        if not isinstance(values, (list, tuple)) or len(values) != count:
            raise ValueError(f"{name} lambdas must have exactly {count} values")
        if any(not 0 <= _number(name, value) <= 1 for value in values):
            raise ValueError(f"{name} lambdas must be in [0, 1]")
        if values[0] != 0 or values[-1] != 1:
            raise ValueError(f"{name} lambdas must include both endpoints (0 to 1)")
        if any(a > b for a, b in zip(values, values[1:])):
            raise ValueError(f"{name} lambdas must be nondecreasing")
    if len(set(zip(*columns.values()))) != count:
        raise ValueError("Lambda states must be distinct across all components")


def _read_mdp(path: Path) -> dict[str, str]:
    # Reject duplicate assignments, including mixed spellings such as ref-t and ref_t.
    parser = configparser.ConfigParser(delimiters=("=",), interpolation=None)
    parser.optionxform = lambda key: key.lower().replace("_", "-")
    try:
        lines = (line.partition(";")[0].strip() for line in path.read_text().splitlines())
        parser.read_string("[mdp]\n" + "\n".join(lines), source=str(path))
    except (OSError, configparser.Error) as exc:
        raise ValueError(f"Cannot read unambiguous MDP settings from {path}: {exc}") from exc
    return dict(parser["mdp"])


def validate_fep_mdps(output_dir: Path, protocol: dict) -> None:
    """Check generated or patched MDPs against the independently retained protocol."""
    directory = Path(output_dir)
    count = protocol["n_windows"]
    columns = {name: list(map(float, protocol[f"{name}_lambdas"].split())) for name in _COMPONENTS}
    _validate_lambda_states(columns, count)
    if set(protocol["stages"]) != {"em", "nvt", "npt", "em_short", "npt_short", "prod"}:
        raise ValueError("INVALID_FEP_PROTOCOL_STAGES")
    window_settings = {
        "free-energy": "yes", "delta-lambda": 0, "separate-dhdl-file": "yes",
        **{f"{key}-lambdas": values for key, values in columns.items()},
        **{f"sc-{key}": protocol[f"soft_core_{key}"] for key in ("alpha", "sigma", "power", "coul")},
    }
    for stage, settings in protocol["stages"].items():
        per_window = stage in ("em_short", "npt_short", "prod")
        if per_window:
            names = {f"{stage}_{i:02d}.mdp" for i in range(count)}
            actual = {p.name for p in directory.glob(f"{stage}_*.mdp")}
            if actual != names:
                raise ValueError(f"Unexpected or missing {stage} windows in {directory}: {sorted(names ^ actual)}")
        for index in range(count if per_window else 1):
            path = directory / (f"{stage}_{index:02d}.mdp" if per_window else f"{stage}.mdp")
            expected = dict(settings)
            if per_window:
                expected.update(window_settings)
                expected["init-lambda-state"] = index
            mdp = _read_mdp(path)
            for key in mdp.keys() - expected.keys():
                if key.endswith("-lambdas") or key in ("init-lambda", "init-lambda-state", "free-energy"):
                    raise ValueError(f"{path}: unexpected {key}")
            for key, value in expected.items():
                raw = mdp.get(key, "")
                try:
                    if isinstance(value, list):
                        actual_value = list(map(float, raw.split()))
                    elif isinstance(value, (int, float)):
                        actual_value = type(value)(raw)
                    else:
                        actual_value = raw
                except ValueError:
                    actual_value = None
                if actual_value != value:
                    raise ValueError(f"{path}: expected {key}={value}, got {raw!r}")
