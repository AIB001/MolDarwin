"""Resolve bounded FEP device pools before launching either leg."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_DEVICE = re.compile(r"(?:0|[1-9][0-9]*|GPU-[0-9A-Fa-f-]+|MIG-(?:GPU-)?[0-9A-Fa-f-]+(?:/\d+/\d+)?)")


def _ids(values: Sequence[str | int]) -> tuple[str, ...]:
    tokens = tuple(str(v).strip() for v in values)
    if not tokens or not all(_DEVICE.fullmatch(v) for v in tokens) or len(set(tokens)) != len(tokens):
        raise ValueError(f"Invalid or duplicate GPU identifiers {tokens}")
    return tokens


@dataclass(frozen=True)
class DevicePlan:
    """CUDA tokens refer to physical devices in the parent environment."""

    pool: tuple[str, ...]
    bound: tuple[str, ...]
    unbound: tuple[str, ...]
    concurrent: bool

    def environment(self, base: Mapping[str, str], leg: str | None = None, *, equil: bool = False) -> dict[str, str]:
        if leg not in (None, "bound", "unbound"):
            raise ValueError("Unknown FEP leg")
        devices = self.pool if leg is None else getattr(self, leg)
        if equil:
            devices = devices[:1]
        visible = ",".join(devices)
        env = dict(base)
        env.update(
            CUDA_VISIBLE_DEVICES=visible,
            MOLDARWIN_GPU_IDS=visible,
            PRISM_GPU_IDS=visible,
            PRISM_TARGET_GPU_ID=devices[0] if devices else "",
            PRISM_GPU_ID="0" if devices else "",
            PRISM_NUM_GPUS=str(max(1, len(devices))),  # A CPU leg uses one logical scheduler slot.
        )
        return env


def plan_devices(
    env: Mapping[str, str],
    requested: Sequence[str | int] | None = None,
    *,
    cpu_only: bool = False,
    unbound_on_cpu: bool = False,
    parallel_legs: bool = False,
) -> DevicePlan:
    """Honor both lease and visibility. Use disjoint devices for concurrent GPU legs."""
    if cpu_only:
        return DevicePlan((), (), (), parallel_legs)
    allowed = None
    for key in ("MOLDARWIN_GPU_IDS", "CUDA_VISIBLE_DEVICES"):
        if key not in env:
            continue
        if env[key].strip() in ("", "-1"):
            raise ValueError(f"GPU access disabled by {key}. Use CPU mode or obtain a GPU lease.")
        current = _ids(env[key].split(","))
        allowed = current if allowed is None else tuple(v for v in allowed if v in current)
        if not allowed:
            raise ValueError("GPU lease and CUDA visibility do not intersect")
    if requested is not None:
        pool = _ids(requested)
    elif env.get("PRISM_GPU_IDS"):
        pool = _ids(env["PRISM_GPU_IDS"].split(","))
    else:
        pool = (allowed or ("0",))[:1]
    if allowed is not None and not set(pool).issubset(allowed):
        raise ValueError(f"Requested GPU pool {pool} exceeds the available lease {allowed}")
    if unbound_on_cpu:
        return DevicePlan(pool, pool, (), parallel_legs)
    if parallel_legs and len(pool) >= 2:
        return DevicePlan(pool, pool[::2], pool[1::2], True)
    return DevicePlan(pool, pool, pool, False)
