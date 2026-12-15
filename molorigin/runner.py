"""Compatibility entry point for the packaged MolOrigin pillar runner."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from runpy import run_path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# With only the repository root on sys.path, importing molorigin.runner reaches
# this file through a namespace package. Load the real package initializer.
_package = sys.modules.get("molorigin")
if _package is not None and getattr(_package, "__file__", None) is None:
    importlib.reload(_package)

_impl = run_path(str(_SRC / "molorigin" / "runner.py"))
globals().update({name: value for name, value in _impl.items() if not name.startswith("__")})

if __name__ == "__main__":
    raise SystemExit(_impl["main"]())
