"""Isolated orchestration for structure-based ligand generation models."""

from .handoff import MDCandidate, export_md_inputs, select_for_md
from .types import GenerationRequest, ModelRunResult, PocketSpec

__all__ = [
    "GenerationRequest",
    "GenerationRunner",
    "MDCandidate",
    "ModelRunResult",
    "PocketSpec",
    "export_md_inputs",
    "select_for_md",
]


def __getattr__(name):
    """Keep offline model discovery independent of YAML and simulation packages."""
    if name == "GenerationRunner":
        from .runner import GenerationRunner

        return GenerationRunner
    raise AttributeError(name)
