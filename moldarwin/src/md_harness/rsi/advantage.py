"""Small, group-balanced estimates of quality change relative to a fixed comparator."""

from __future__ import annotations

import re
from collections import defaultdict
from math import isclose
from statistics import fmean

from md_harness.dispatch.recipes import symbol, symbols

SCHEMA = "md-advantage/1"
MIN_GROUPS = 3
_MARGIN = 0.125
_DEPTH = 3


def _bounded(x, low=0):
    return type(x) in (int, float) and low <= x <= 1


def _vector(state):
    if (
        not isinstance(state, dict)
        or not 1 <= len(state) <= 32
        or not all(_bounded(v) for v in state.values())
    ):
        raise ValueError("Expected normalized numeric decision features")
    return tuple(float(state[k]) for k in sorted(symbols(list(state), 32)))


def _effect(rows, index=2):
    # Related tasks share a single vote, even when a source dominates the log.
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[1]].append(row[index])
    return len(grouped), fmean(fmean(values) for values in grouped.values())


def _split(rows, ranges):
    """Prefer supported contrasts to splitting on unrelated dimensions."""
    best, score = None, (0.0, 0.0)
    for axis, (lo, hi) in enumerate(ranges):
        if lo == hi:
            continue
        left, right = [], []
        mid = (lo + hi) / 2
        for row in rows:
            (left if row[0][axis] <= mid else right).append(row)
        if not left or not right:
            continue
        # Also separate disconnected support, even when average effects agree.
        gap = min(r[0][axis] for r in right) - max(r[0][axis] for r in left)
        nl, ml = _effect(left)
        nr, mr = _effect(right)
        contrast = 0.0
        if min(nl, nr) >= MIN_GROUPS:
            contrast = (ml - mr) ** 2 * nl * nr / (nl + nr)
        rank = (contrast, max(0.0, gap - 2 * _MARGIN))
        if rank > score:
            best, score = (left, right), rank
    return best


def _regions(rows, prior, depth=0):
    """Fit a shallow partition with equal weight for each independent group."""
    n, mean = _effect(rows)
    if n < MIN_GROUPS:
        return
    coordinates = zip(*(row[0] for row in rows), strict=True)
    ranges = [[min(values), max(values)] for values in coordinates]
    if depth < _DEPTH and (split := _split(rows, ranges)):
        for branch in split:
            yield from _regions(branch, prior, depth + 1)
        return
    # A borrowed prior must not reverse the observed direction of local evidence.
    pooled = (mean * n + prior * MIN_GROUPS) / (n + MIN_GROUPS)
    cell = {"bounds": ranges, "groups": n, "gain": pooled if mean * pooled > 0 else 0.0}
    if all(row[3] is not None for row in rows):
        cell["baseline_loss"] = _effect(rows, 3)[1]
    yield cell


def fit(rows: list[dict]) -> dict:
    """Refit from eligible paired development rows. Retain only aggregated support."""
    if not isinstance(rows, list):
        raise ValueError("Expected decision observations")
    by_action = defaultdict(list)
    features = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) - {"baseline_loss"} != {"state", "action", "group", "delta"}
            or ("baseline_loss" in row and not _bounded(row["baseline_loss"]))
            or not isinstance(row["group"], str)
            or not re.fullmatch("[a-f0-9]{64}", row["group"])
            or not _bounded(row["delta"], -1)
        ):
            raise ValueError("Invalid decision observation")
        vector = _vector(row["state"])
        names = sorted(row["state"])
        if features and names != features:
            raise ValueError("Inconsistent decision feature schema")
        features = names
        by_action[symbol(row["action"])].append(
            (vector, row["group"], row["delta"], row.get("baseline_loss"))
        )

    actions = {}
    for action, samples in sorted(by_action.items()):
        n, mean = _effect(samples)
        prior = n * mean / (n + MIN_GROUPS)
        regions = list(_regions(samples, prior))
        if regions:
            actions[action] = regions
    model = {"schema": SCHEMA, "features": features, "actions": actions}
    check_model(model)
    return model


def check_model(model: dict) -> None:
    """Validate the finite, bounded artifact before deployment or inference."""
    if (
        not isinstance(model, dict)
        or set(model) != {"schema", "features", "actions"}
        or model["schema"] != SCHEMA
        or not isinstance(model["actions"], dict)
        or len(model["actions"]) > 32
        or model["features"] != sorted(symbols(model["features"], 32))
        or (model["actions"] and not model["features"])
    ):
        raise ValueError("Invalid decision model")
    for action, regions in model["actions"].items():
        symbol(action)
        if not isinstance(regions, list) or not 1 <= len(regions) <= 2**_DEPTH:
            raise ValueError("Invalid support regions")
        for i, cell in enumerate(regions):
            if (
                not isinstance(cell, dict)
                or set(cell) - {"baseline_loss"} != {"bounds", "groups", "gain"}
                or ("baseline_loss" in cell and not _bounded(cell["baseline_loss"]))
                or type(cell["groups"]) is not int
                or cell["groups"] < MIN_GROUPS
                or not _bounded(cell["gain"], -1)
                or not isinstance(cell["bounds"], list)
                or len(cell["bounds"]) != len(model["features"])
                or any(
                    not isinstance(pair, list)
                    or len(pair) != 2
                    or not all(_bounded(v) for v in pair)
                    or pair[1] < pair[0]
                    for pair in cell["bounds"]
                )
            ):
                raise ValueError("Invalid decision region")
            for other in regions[:i]:
                axes = zip(cell["bounds"], other["bounds"], strict=True)
                if all(lo <= end and start <= hi for (lo, hi), (start, end) in axes):
                    raise ValueError("Overlapping decision regions")


def estimate(model: dict, state: dict[str, float], action: str) -> dict | None:
    """Use the nearest supported region. Abstain on novel or ambiguous states."""
    check_model(model)
    if isinstance(state, dict) and not state:
        return None
    point = _vector(state)
    if sorted(state) != model["features"]:
        return None
    nearest, radius = None, _MARGIN
    for cell in model["actions"].get(symbol(action), []):
        distance = max(
            max(lo - x, x - hi, 0) for x, (lo, hi) in zip(point, cell["bounds"], strict=True)
        )
        if isclose(distance, radius, abs_tol=1e-12):
            nearest = None
        elif distance < radius:
            nearest, radius = cell, distance
    if nearest is None:
        return None
    return {k: v for k, v in nearest.items() if k != "bounds"}
