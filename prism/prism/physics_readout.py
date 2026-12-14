"""Installed-package re-export of standalone ``prism/physics_readout.py``.

Allows both ``import prism.physics_readout`` (when ``prism`` is editable-installed
via ``pip install -e ./prism``) and direct ``import physics_readout`` (when
``prism/`` is on ``sys.path``) to share a single source of truth without duplicating
code or depending on ``etalon/``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SOURCE_PATH = Path(__file__).resolve().parent.parent / "physics_readout.py"
_CACHE_KEY = "_prism_standalone_physics_readout_impl"

_impl = sys.modules.get(_CACHE_KEY)
if _impl is None:
    _spec = importlib.util.spec_from_file_location(_CACHE_KEY, _SOURCE_PATH)
    if _spec is None or _spec.loader is None:
        raise ImportError(f"Unable to load standalone physics_readout from {_SOURCE_PATH}")
    _impl = importlib.util.module_from_spec(_spec)
    sys.modules[_CACHE_KEY] = _impl
    _spec.loader.exec_module(_impl)

for _name in dir(_impl):
    if _name in {"__name__", "__package__", "__loader__", "__spec__", "__file__", "__cached__"}:
        continue
    globals()[_name] = getattr(_impl, _name)

__all__ = [n for n in dir(_impl) if not n.startswith("_")]
