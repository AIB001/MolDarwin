#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PRISM Builder - System Preparation Mixin

Handles protein cleaning/preparation, MDP file generation, model building,
local run script generation, and cleanup operations.
"""

import os
import glob
import shutil
from pathlib import Path

from ..utils.colors import (
    print_subheader,
)


class SystemPreparationMixin:
    """Mixin providing protein preparation, MDP generation, and script utilities."""

    def _extract_ligand_heavy_coords(self):
        """Parse heavy-atom 3D coordinates (Angstroms) from configured ligand files."""
        import numpy as np

        coords = []
        raw_paths = getattr(self, "ligand_paths", None) or []
        if isinstance(raw_paths, (str, Path)):
            raw_paths = [raw_paths]
        for lp in raw_paths:
            p = Path(lp)
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            try:
                lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            if ext == ".mol2":
                in_atom = False
                for ln in lines:
                    s = ln.strip()
                    if s.startswith("@<TRIPOS>ATOM"):
                        in_atom = True
                        continue
                    if s.startswith("@<TRIPOS>"):
                        in_atom = False
                        continue
                    if in_atom and s:
                        parts = s.split()
                        if len(parts) >= 6:
                            atype = parts[5].split(".")[0].upper()
                            if atype != "H":
                                try:
                                    coords.append((float(parts[2]), float(parts[3]), float(parts[4])))
                                except ValueError:
                                    pass
            elif ext in {".sdf", ".mol"}:
                if len(lines) >= 4:
                    try:
                        n_atoms = int(lines[3][0:3].strip())
                    except ValueError:
                        n_atoms = 0
                    for ln in lines[4 : 4 + n_atoms]:
                        parts = ln.split()
                        if len(parts) >= 4 and parts[3].upper() != "H":
                            try:
                                coords.append((float(parts[0]), float(parts[1]), float(parts[2])))
                            except ValueError:
                                pass
            elif ext == ".pdb":
                for ln in lines:
                    if ln.startswith(("ATOM", "HETATM")) and len(ln) >= 54:
                        elem = (ln[76:78].strip() if len(ln) >= 78 else ln[12:16].strip()[:1]).upper()
                        if elem != "H":
                            try:
                                coords.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
                            except ValueError:
                                pass
        if not coords:
            return None
        return np.asarray(coords, dtype=float)

    def clean_protein(self, ion_mode=None, distance_cutoff=None, keep_crystal_water=None, remove_artifacts=None):
        """
        Clean the protein PDB file with intelligent metal ion handling.

        Parameters
        ----------
        ion_mode : str, optional
            Ion handling mode. Options:
            - 'keep_all': Keep all metal ions (except water unless keep_crystal_water=True)
            - 'smart' (default): Keep structural metals (Zn, Mg, Ca, Fe, etc.), remove non-structural ions (Na, Cl, etc.)
            - 'remove_all': Remove all metal ions
            If not specified, reads from config or defaults to 'smart'
        distance_cutoff : float, optional
            Maximum distance (Angstroms) from protein for keeping metals.
            Metals farther than this will be removed even if they are structural.
            If not specified, reads from config or defaults to 5.0 A
        keep_crystal_water : bool or str, optional
            Use pocket, all or none. A boolean selects all or none.
            Omission uses the configured policy, with pocket as the default.
        remove_artifacts : bool, optional
            Whether to remove crystallization artifacts (GOL, EDO, PEG, NAG, etc.). Default: True
            If False, crystallization artifacts are kept in the output.
            If not specified, reads from config or defaults to True

        Returns
        -------
        str
            Path to cleaned (and optionally protonated) PDB file
        """
        from ..utils.cleaner import ProteinCleaner

        print_subheader("Cleaning Protein")

        cleaned_pdb = os.path.join(self.output_dir, f"{self.protein_name}_clean.pdb")

        ptm_config = getattr(self, "ptm_config", None)
        ptm_requests = list(getattr(ptm_config, "requests", []) or [])

        from ..preparation_options import normalize

        prep = dict(self.config.get("protein_preparation", {}))
        for field, value in (
            ("ion_handling_mode", ion_mode), ("metal_distance_cutoff", distance_cutoff),
            ("keep_crystal_water", keep_crystal_water), ("remove_crystallization_artifacts", remove_artifacts),
        ):
            if value is not None:
                prep[field] = value
        prep = normalize(prep)
        if os.path.exists(cleaned_pdb) and not self.overwrite and not ptm_requests:
            self._check_preparation_cache(prep)
            print(f"Using existing cleaned protein: {cleaned_pdb}")
            return cleaned_pdb

        # Extract ligand heavy-atom coordinates (Angstroms) for pocket-proximity crystal-water retention
        ligand_coords = self._extract_ligand_heavy_coords()

        cleaner = ProteinCleaner(
            ion_mode=prep.get("ion_handling_mode", "smart"),
            distance_cutoff=prep.get("metal_distance_cutoff", 5.0),
            keep_crystal_water=prep.get("keep_crystal_water", "pocket"),
            remove_artifacts=prep.get("remove_crystallization_artifacts", True),
            keep_custom_metals=prep.get("keep_custom_metals") or None,
            remove_custom_metals=prep.get("remove_custom_metals") or None,
            verbose=True,
            drop_nterm_met=prep.get("nterm_met", "keep"),
            forcefield_name=self.forcefield["name"] if self.forcefield else None,
            ligand_coords=ligand_coords,
            water_ligand_cutoff=prep.get("crystal_water_cutoff", 8.0),
        )

        # Deposited modified amino acids are normally HETATM records. The
        # cleaner otherwise moves all non-metal HETATM records after the chain's
        # TER record, permanently breaking PTM backbone continuity. Promote only
        # explicitly requested PTM positions in a temporary input copy so their
        # original chain order is retained during cleaning.
        protein_input = self.protein_path
        ptm_preclean = None
        if ptm_requests:
            from ..ptm import promote_requested_ptm_records

            ptm_preclean = os.path.join(self.output_dir, f".{self.protein_name}_ptm_preclean.pdb")
            promoted = promote_requested_ptm_records(self.protein_path, ptm_preclean, ptm_config)
            if promoted:
                protein_input = ptm_preclean
            else:
                os.remove(ptm_preclean)
                ptm_preclean = None

        try:
            cleaner.clean_pdb(protein_input, cleaned_pdb)
        finally:
            if ptm_preclean and os.path.exists(ptm_preclean):
                os.remove(ptm_preclean)

        # Some prepared receptors keep non-canonical terminal cap atoms
        # (e.g. CAY/CY/OY or CAT/NT) on standard amino-acid residue names.
        # Strip them immediately so downstream pdbfixer/pdb2gmx sees a
        # canonical protein backbone.
        from prism.utils.cleaner import fix_terminal_atoms

        fix_terminal_atoms(
            cleaned_pdb,
            cleaned_pdb,
            force_field=self.forcefield["name"] if self.forcefield else None,
            verbose=True,
        )

        # Post-process: Fix terminal hydrogen names for AMBER compatibility
        self._fix_hydrogen_names(cleaned_pdb)

        print(f"Protein cleaned and saved to: {cleaned_pdb}")

        # Note: PROPKA HIS renaming (if --protonation propka) is applied later
        # in system.py's build() AFTER pdbfixer, to avoid pdbfixer reverting names.
        return cleaned_pdb

    def _fix_hydrogen_names(self, pdb_file: str) -> None:
        """
        Fix terminal hydrogen names for AMBER compatibility.

        AMBER force fields expect specific naming for N-terminal hydrogens:
        H1, H2, H3 instead of HN1, HN2, HN3
        """
        with open(pdb_file, "r") as f:
            lines = f.readlines()

        fixed_lines = []
        for line in lines:
            if line.startswith("ATOM"):
                # Fix terminal hydrogen names
                if "HN1" in line:
                    line = line.replace("HN1", "H1 ")
                elif "HN2" in line:
                    line = line.replace("HN2", "H2 ")
                elif "HN3" in line:
                    line = line.replace("HN3", "H3 ")
            fixed_lines.append(line)

        with open(pdb_file, "w") as f:
            f.writelines(fixed_lines)

    def apply_ptm(self, cleaned_protein: str) -> str:
        """Apply PTM / disulfide staging to the cleaned protein before pdb2gmx.

        Renames modified residues to their force-field residue codes, detects
        disulfide bonds, and (for CHARMM36) stages a local ``residuetypes.dat``
        into the model directory where ``pdb2gmx`` runs. Returns the path to the
        PTM-staged PDB (or the unchanged input when PTM is disabled).
        """
        ptm_config = getattr(self, "ptm_config", None)
        if ptm_config is None or not ptm_config.enabled:
            return cleaned_protein

        from ..ptm import PTMStager

        print_subheader("Applying post-translational modifications")

        staged_pdb = os.path.join(self.output_dir, f"{self.protein_name}_ptm.pdb")
        ff_name = self.forcefield["name"] if self.forcefield else None
        ff_dir = (self.forcefield or {}).get("dir") or (self.forcefield or {}).get("path")
        # pdb2gmx runs with cwd = model_dir, so residuetypes.dat is staged there.
        model_dir = str(self.system_builder.model_dir)

        stager = PTMStager(
            ptm_config,
            forcefield_name=ff_name,
            forcefield_dir=ff_dir,
            gmx_command=self.gromacs_env.gmx_command,
            verbose=True,
        )
        result = stager.apply(cleaned_protein, staged_pdb, work_dir=model_dir)

        # Stash for downstream reference (e.g. logging / provenance).
        self._ptm_result = result

        if result.amber_route_required:
            print_subheader("Note: AMBER PTM route")
            print(
                "  Phosphorylation on an AMBER force field needs the tleap+phosaa "
                "-> ParmEd/ACPYPE route. The structure has been staged, but for a "
                "fully automated pdb2gmx build use --forcefield charmm36-jul2022."
            )

        return staged_pdb

    def build_model(self, cleaned_protein: str):
        """Build the GROMACS model with support for multiple ligands"""
        return self.system_builder.build(
            cleaned_protein,
            self.lig_ff_dirs,  # Now a list of force field directories
            self.forcefield_idx,
            self.water_model_idx,
            self.forcefield,  # Pass full force field info (name, dir, path)
            self.water_model,  # Pass full water model info
            nter=self.nter,  # N-terminal type
            cter=self.cter,  # C-terminal type
            source_receptor=self.protein_path,
        )

    def generate_mdp_files(self):
        """Generate MDP files for MD simulations"""
        self.mdp_generator.generate_all()

    def _check_preparation_cache(self, prep):
        """Bind cached receptor files to their inputs before replacing the saved configuration."""
        import yaml

        from ..forcefield.parameter_cache import digest, key

        root = Path(self.output_dir)
        ligands = getattr(self, "ligand_paths", []) or []
        if isinstance(ligands, (str, Path)):
            ligands = [ligands]
        identity = key({
            "schema": 1,
            "protein": digest(self.protein_path),
            "ligands": [digest(path) for path in ligands],
            "preparation": prep,
            "forcefield": self.forcefield["name"] if self.forcefield else None,
            "ptm": repr(getattr(self, "ptm_config", None)),
        })
        cached = (root / f"{self.protein_name}_clean.pdb").exists()
        model = root / "GMX_PROLIG_MD"
        if not self.overwrite and (cached or (model / "fixed_clean_protein.pdb").exists() or any(model.glob("*.gro"))):
            path = root / "prism_config.yaml"
            previous = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None
            if not isinstance(previous, dict) or previous.get("preparation_sha256") != identity:
                raise FileExistsError(
                    f"Cannot verify cached protein preparation in {root}. Use a fresh output directory."
                )
        return identity

    def save_config(self):
        """Check for stale preparation artifacts before recording the current request."""
        from ..preparation_options import normalize

        config_file = os.path.join(self.output_dir, "prism_config.yaml")
        prep = normalize(self.config.get("protein_preparation", {}))
        self.config["preparation_sha256"] = self._check_preparation_cache(prep)
        self.config_manager.save_config(config_file)
        print(f"Configuration saved to: {config_file}")

    def cleanup(self):
        """Clean up temporary files"""
        print_subheader("Cleaning up temporary files")

        # Cleanup directories for GAFF, GAFF2, and OpenFF
        cleanup_dirs = ["forcefield", "temp_openff"]

        for dir_name in cleanup_dirs:
            cleanup_dir = os.path.join(self.output_dir, dir_name)
            if os.path.exists(cleanup_dir):
                if self.ligand_forcefield in ["gaff", "gaff2"]:
                    temp_patterns = [
                        "*.frcmod",
                        "*.prep",
                        "*.prmtop",
                        "*.rst7",
                        "*.log",
                        "*.in",
                        "ANTECHAMBER*",
                        "ATOMTYPE*",
                        "PREP*",
                        "NEWPDB*",
                        "sqm*",
                        "leap*",
                    ]

                    for pattern in temp_patterns:
                        for file_path in Path(cleanup_dir).glob(pattern):
                            try:
                                os.remove(file_path)
                            except Exception:
                                pass
                else:
                    # For OpenFF, remove the temporary directory entirely
                    try:
                        shutil.rmtree(cleanup_dir)
                    except Exception:
                        pass

        print("Cleanup completed")

    def generate_localrun_script(self):
        """Generate localrun.sh script for easy MD execution"""
        gmx_md_dir = os.path.join(self.output_dir, "GMX_PROLIG_MD")
        if not os.path.exists(gmx_md_dir):
            print("Warning: GMX_PROLIG_MD directory not found, skipping localrun.sh generation")
            return None

        # Clean up Emacs backup files (#topol.top.1#, #topol.top.2#, etc.)
        backup_pattern = os.path.join(gmx_md_dir, "#*#")
        backup_files = glob.glob(backup_pattern)
        if backup_files:
            print(f"Cleaning up {len(backup_files)} Emacs backup file(s)...")
            for backup_file in backup_files:
                try:
                    os.remove(backup_file)
                    print(f"  Removed: {os.path.basename(backup_file)}")
                except Exception as e:
                    print(f"  Warning: Could not remove {backup_file}: {e}")

        script_path = os.path.join(gmx_md_dir, "localrun.sh")

        script_content = """#!/bin/bash

######################################################
# SIMULATION PART
######################################################

# --- Hardware detection (portable; nothing about this host is hardcoded) ---
# Threads: respect OMP_NUM_THREADS if set, else use all logical cores.
NTOMP="${OMP_NUM_THREADS:-$(nproc 2>/dev/null || echo 1)}"
# GPU: offload only if an NVIDIA GPU is actually present, else run CPU-only.
# On a multi-GPU host, export CUDA_VISIBLE_DEVICES=<id> to pick a device.
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    GPU_ARGS="-nb gpu -bonded gpu -pme gpu -gpu_id 0"
else
    GPU_ARGS=""
fi
echo "GROMACS run: NTOMP=$NTOMP, ${GPU_ARGS:+GPU offload}${GPU_ARGS:-CPU-only}"

# Energy Minimization (EM)
mkdir -p em
if [ -f ./em/em.gro ]; then
    echo "EM already completed, skipping..."
elif [ -f ./em/em.tpr ]; then
    echo "EM tpr file found, continuing from checkpoint..."
    gmx mdrun -s ./em/em.tpr -deffnm ./em/em -ntmpi 1 -ntomp $NTOMP $GPU_ARGS -v -cpi ./em/em.cpt
else
    echo "Starting EM from scratch..."
    gmx grompp -f ../mdps/em.mdp -c solv_ions.gro -r solv_ions.gro -p topol.top -o ./em/em.tpr -maxwarn 999
    gmx mdrun -s ./em/em.tpr -deffnm ./em/em -ntmpi 1 -ntomp $NTOMP $GPU_ARGS -v
fi

# NVT Equilibration
mkdir -p nvt
if [ -f ./nvt/nvt.gro ]; then
    echo "NVT already completed, skipping..."
elif [ -f ./nvt/nvt.tpr ]; then
    echo "NVT tpr file found, continuing from checkpoint..."
    gmx mdrun -ntmpi 1 -ntomp $NTOMP $GPU_ARGS -s ./nvt/nvt.tpr -deffnm ./nvt/nvt -v -cpi ./nvt/nvt.cpt
else
    echo "Starting NVT from scratch..."
    gmx grompp -f ../mdps/nvt.mdp -c ./em/em.gro -r ./em/em.gro -p topol.top -o ./nvt/nvt.tpr -maxwarn 999
    gmx mdrun -ntmpi 1 -ntomp $NTOMP $GPU_ARGS -s ./nvt/nvt.tpr -deffnm ./nvt/nvt -v
fi

# NPT Equilibration
mkdir -p npt
if [ -f ./npt/npt.gro ]; then
    echo "NPT already completed, skipping..."
elif [ -f ./npt/npt.tpr ]; then
    echo "NPT tpr file found, continuing from checkpoint..."
    gmx mdrun -ntmpi 1 -ntomp $NTOMP $GPU_ARGS -s ./npt/npt.tpr -deffnm ./npt/npt -v -cpi ./npt/npt.cpt
else
    echo "Starting NPT from scratch..."
    gmx grompp -f ../mdps/npt.mdp -c ./nvt/nvt.gro -r ./nvt/nvt.gro -t ./nvt/nvt.cpt -p topol.top -o ./npt/npt.tpr -maxwarn 999
    gmx mdrun -ntmpi 1 -ntomp $NTOMP $GPU_ARGS -s ./npt/npt.tpr -deffnm ./npt/npt -v
fi

# Production MD
mkdir -p prod
if [ -f ./prod/md.gro ]; then
    echo "Production MD already completed, skipping..."
elif [ -f ./prod/md.tpr ]; then
    echo "Production MD tpr file found, continuing from checkpoint..."
    gmx mdrun -ntmpi 1 -ntomp $NTOMP $GPU_ARGS -s ./prod/md.tpr -deffnm ./prod/md -v -cpi ./prod/md.cpt
else
    echo "Starting Production MD from scratch..."
    gmx grompp -f ../mdps/md.mdp -c ./npt/npt.gro -r ./npt/npt.gro -p topol.top -o ./prod/md.tpr -maxwarn 999
    gmx mdrun -ntmpi 1 -ntomp $NTOMP $GPU_ARGS -s ./prod/md.tpr -deffnm ./prod/md -v
fi
"""

        with open(script_path, "w") as f:
            f.write(script_content)

        # Make script executable
        os.chmod(script_path, 0o755)

        print(f"Local run script generated: {script_path}")
        return script_path
