"""MolCat public package interface."""

from molcat._version import __version__

LOCAL_COMMANDS = frozenset({
    "capabilities", "plugins", "init-cascade", "validate", "doctor", "status", "audit-scores",
    "assets", "model-bundle",
})

__all__ = ["__version__"]

