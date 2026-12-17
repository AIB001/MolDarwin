"""MolOrigin: discover data sources, query evidence, download source artifacts."""

from ._version import __version__
from .errors import MolOriginError

LOCAL_COMMANDS = frozenset({
    "capabilities", "review-feedback", "audit-evidence", "categories", "skills", "skill",
    "sources", "describe",
})

__all__ = ["MolOrigin", "MolOriginError", "__version__"]


def __getattr__(name: str):
    if name != "MolOrigin":
        raise AttributeError(name)
    from .client import MolOrigin

    globals()[name] = MolOrigin
    return MolOrigin


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
