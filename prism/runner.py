"""Source-tree compatibility entry point for the packaged PRISM runner."""

from pathlib import Path
from runpy import run_path

_impl = run_path(str(Path(__file__).resolve().parent / "prism" / "runner.py"))
globals().update({key: value for key, value in _impl.items() if not key.startswith("__")})

if __name__ == "__main__":
    raise SystemExit(_impl["main"]())
