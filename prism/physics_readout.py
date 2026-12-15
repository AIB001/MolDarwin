"""Source-tree compatibility entry point for the packaged PRISM physics_readout."""

from pathlib import Path
from runpy import run_path

_impl = run_path(str(Path(__file__).resolve().parent / "prism" / "physics_readout.py"))
globals().update({key: value for key, value in _impl.items() if not key.startswith("__")})
