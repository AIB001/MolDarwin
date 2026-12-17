import math
from pathlib import Path
from typing import Any, Mapping

from ..errors import ConfigurationError, InputError
from ..pocket import reference_heavy_atoms
from ..types import GenerationRequest, PocketSpec
from .base import ModelAdapter


class Pocket2MolAdapter(ModelAdapter):
    model_id = "pocket2mol"
    supports_cpu = False
    accepted_pocket_kinds = {"center", "reference_ligand", "structure"}

    def prepare_inputs(
        self,
        _request: GenerationRequest,
        pocket: PocketSpec,
        _run_dir: Path,
        staged_paths: Mapping[str, Path],
    ) -> Mapping[str, Path]:
        if staged_paths["protein"].suffix.lower() != ".pdb":
            raise InputError("Pocket2Mol custom-pocket inference requires a PDB protein")
        if pocket.center is None:
            raise InputError("Pocket2Mol requires a pocket center")
        return staged_paths

    def command_context(
        self,
        _request: GenerationRequest,
        pocket: PocketSpec,
        _prepared_paths: Mapping[str, Path],
    ) -> Mapping[str, Any]:
        configured = self.config.get("default_bbox_size", 23.0)
        if isinstance(configured, bool):
            raise ConfigurationError("Pocket2Mol 'default_bbox_size' must be positive")
        try:
            default_bbox = float(configured)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError("Pocket2Mol 'default_bbox_size' must be positive") from exc
        if not math.isfinite(default_bbox) or default_bbox <= 0:
            raise ConfigurationError("Pocket2Mol 'default_bbox_size' must be positive")

        # The official entry point accepts one cubic side length. A requested
        # radius takes precedence; otherwise never crop tighter than the
        # official 23 Å default or the normalized pocket's largest extent.
        if pocket.radius is not None:
            bbox_size = 2.0 * pocket.radius
        elif pocket.bbox_size is not None:
            bbox_size = max(default_bbox, *pocket.bbox_size)
        else:
            bbox_size = default_bbox
        return {
            "bbox_size": bbox_size,
            "pocket2mol_target_heavy_atoms": reference_heavy_atoms(pocket.reference_ligand),
        }
