import os
import logging
import numpy as np
from typing import Tuple
from .config import AnalysisConfig
import MDAnalysis as mda
from MDAnalysis.lib.distances import distance_array

logger = logging.getLogger(__name__)


class MultiSystemAnalyzer:
    """Multi-system analysis module with fixed implementation"""

    def __init__(self, config: AnalysisConfig):
        self.config = config

    @staticmethod
    def _contacts(universe, sel1: str, sel2: str, cutoff_nm: float):
        """Yield atom-residue contacts in the periodic box of each frame."""
        group1 = universe.select_atoms(sel1)
        group2 = universe.select_atoms(sel2)
        if not len(group1) or not len(group2):
            raise ValueError(f"Empty contact selection: {sel1} or {sel2}")
        if not np.isfinite(cutoff_nm) or cutoff_nm <= 0:
            raise ValueError("The contact cutoff must be finite and positive")
        for frame in universe.trajectory:
            distances = distance_array(group1.positions, group2.positions, box=universe.dimensions)
            if not np.isfinite(distances).all():
                raise ValueError(f"Invalid distances at frame {frame.frame}")
            # MDAnalysis coordinates are in angstroms. Residue numbers can repeat across chains.
            indices = np.where(distances < cutoff_nm * 10.0)
            yield {(group1[i].index, group2[j].resindex) for i, j in zip(*indices)}

    def calculate_unique_contacts(self, universe, sel1: str, sel2: str, cutoff_nm: float) -> np.ndarray:
        """Count unique contacts accumulated through each frame."""
        seen = set()
        counts = []
        for current in self._contacts(universe, sel1, sel2, cutoff_nm):
            seen.update(current)
            counts.append(len(seen))
        return np.asarray(counts, dtype=int)

    def track_initial_contacts(self, universe, sel1: str, sel2: str, cutoff_nm: float) -> np.ndarray:
        """Count contacts shared with the initial frame."""
        initial = None
        counts = []
        for current in self._contacts(universe, sel1, sel2, cutoff_nm):
            if initial is None:
                initial = current
            counts.append(len(initial & current))
        return np.asarray(counts, dtype=int)

    def extract_molecular_weight(self, prod_dir: str, name: str, ligand_resname: str) -> float:
        """Extract molecular weight from topology file"""
        tpr_path = os.path.join(prod_dir, "md.tpr")
        if not os.path.exists(tpr_path):
            return 0.0

        try:
            u = mda.Universe(tpr_path)
            ligand = u.select_atoms(f"resname {ligand_resname}")
            if len(ligand) == 0:
                # Try to find non-standard residues
                ligand = u.select_atoms("not (protein or resname SOL HOH WAT NA CL K MG CA ZN)")
                if len(ligand) == 0:
                    logger.warning(f"No ligand found for {name}")
                    return 0.0

            return float(ligand.masses.sum()) if len(ligand) > 0 else 0.0
        except Exception as e:
            logger.warning(f"Failed to extract MW for {name}: {e}")
            return 0.0

    def process_single_system(
        self,
        name: str,
        traj_path: str,
        prod_dir: str,
        top_path: str,
        analysis_type: str,
        selection1: str,
        selection2: str,
        cutoff_nm: float,
        timestep: float,
        ligand_resname: str,
    ) -> Tuple[str, np.ndarray, np.ndarray, float]:
        """Process a single system for multi-system analysis"""
        try:
            logger.warning(f"Processing system: {name}")
            u = mda.Universe(top_path, traj_path)

            if analysis_type == "overview":
                contacts = self.calculate_unique_contacts(u, selection1, selection2, cutoff_nm)
            else:  # decay
                contacts = self.track_initial_contacts(u, selection1, selection2, cutoff_nm)

            times = np.arange(len(contacts)) * timestep
            weight = self.extract_molecular_weight(prod_dir, name, ligand_resname)

            return name, contacts, times, weight
        except Exception as e:
            logger.error(f"Analysis failed for {name}: {e}")
            return name, np.array([]), np.array([]), 0.0
