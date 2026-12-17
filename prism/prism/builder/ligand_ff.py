#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PRISM Builder - Ligand Force Field Mixin

Handles ligand force field generation for all supported force field types
(GAFF, GAFF2, OpenFF, CGenFF, OPLS, MMFF, MATCH, Hybrid) including
RESP charge workflow (Gaussian or pre-computed).
"""

import os
import re
import shutil
import tempfile
import concurrent.futures
from pathlib import Path

from ..utils.colors import (
    print_subheader,
    print_success,
    print_error,
    print_warning,
    print_info,
    success,
    path,
    number,
)
from ..forcefield import get_generator_class
from ..forcefield.ligand_files import rename_gro, rename_topology, synchronize_amber_charges
from ..forcefield.parameter_cache import _install, record_derivation
from ..forcefield.registry import get_primary_forcefield_output_subdir


class LigandForceFieldMixin:
    """Mixin providing ligand force field generation capabilities."""

    def generate_ligand_forcefield(self):
        """Generate ligand force fields for all ligands using selected force field generator"""
        print_subheader(f"Generating Ligand Force Fields ({self.ligand_forcefield.upper()})")
        print(f"Processing {number(self.ligand_count)} ligand(s)...")

        # Protein-only builds (membrane / PTM) carry no ligands to parameterize.
        # Returning early avoids ThreadPoolExecutor(max_workers=0) further down.
        if self.ligand_count == 0 or not self.ligand_paths:
            self.lig_ff_dirs = []
            print_info("No ligands to parameterize (protein-only build).")
            return

        if self.gaussian_method and self.ligand_forcefield not in {"gaff", "gaff2"}:
            raise ValueError("Gaussian RESP generation requires GAFF or GAFF2")
        primary_output_dir = get_primary_forcefield_output_subdir(self.ligand_forcefield)

        # Create base directory for ligand force fields
        # Single ligand: place directly in output_dir (backward compatibility)
        # Multi-ligand: place in Ligand_Forcefield/ subdirectory (new feature)
        if self.ligand_count == 1:
            ligand_ff_base_dir = self.output_dir
        else:
            ligand_ff_base_dir = os.path.join(self.output_dir, "Ligand_Forcefield")
            os.makedirs(ligand_ff_base_dir, exist_ok=True)

        def generate_single_ligand_ff(ligand_idx, ligand_path):
            """Generate force field for a single ligand"""
            ligand_num = ligand_idx + 1  # 1-based numbering
            print(
                f"\n{success('→')} Processing ligand {number(ligand_num)}/{number(self.ligand_count)}: {path(os.path.basename(ligand_path))}"
            )

            Path(self.output_dir).mkdir(parents=True, exist_ok=True)
            suffix = "" if self.ligand_count == 1 else f"_{ligand_num}"
            final = Path(ligand_ff_base_dir) / (primary_output_dir + suffix)
            if final.exists() and not self.overwrite:
                raise FileExistsError(f"Ligand force field directory already exists: {final}. Use a clean directory or --overwrite.")
            with tempfile.TemporaryDirectory(prefix=f".ligand-{ligand_num}-", dir=self.output_dir) as temp:
                return generate_staged(ligand_idx, ligand_path, temp, final)

        def generate_staged(ligand_idx, ligand_path, temp_output_dir, final):
            ligand_num = ligand_idx + 1
            # Check for existing or provided RESP file
            resp_mol2 = self._find_resp_file(ligand_path, ligand_idx)

            # Determine charge mode for GAFF/GAFF2
            # Use 'gas' (fast) if RESP charges will be applied, 'bcc' otherwise
            if resp_mol2 or self.gaussian_method:
                charge_mode = "gas"
                print("  Staging ligand topology for validated RESP charges")
            else:
                charge_mode = "bcc"

            # Check optional content-addressed ligand FF cache (avoids duplicate sqm/AM1-BCC runs)
            bilayer_enabled = bool(self.config.get("membrane", {}).get("enabled", False)) or (
                os.environ.get("PRISM_BUILD_BILAYER_LIB") == "1"
            )
            # Each generator resolves its own effective parameters before cache lookup.
            generator_type = get_generator_class(self.ligand_forcefield)
            kwargs = {"overwrite": self.overwrite}
            ff_path = None
            if self.ligand_forcefield in {"rtf", "charmm-gui", "cgenff"} and self.forcefield_paths:
                ff_path = self.forcefield_paths[ligand_idx]
            if self.ligand_forcefield in {"gaff", "gaff2"}:
                kwargs.update(charge_mode=charge_mode, build_bilayer_lib=bilayer_enabled)
            elif self.ligand_forcefield in {"openff", "opls"}:
                kwargs.update(charge=self.config["ligand_forcefield"]["charge"])
            elif self.ligand_forcefield == "cgenff":
                kwargs.update(cgenff_dir=ff_path)
            elif self.ligand_forcefield == "charmm-gui":
                kwargs.update(charmm_gui_dir=ff_path)
            if self.ligand_forcefield == "rtf":
                generator = generator_type(
                    **self._rtf_inputs(ligand_path, ff_path), output_dir=temp_output_dir, **kwargs
                )
            else:
                generator = generator_type(ligand_path, temp_output_dir, **kwargs)
            if resp_mol2 or self.gaussian_method:
                generator.disable_shared_cache = True
            final_ff_dir = generator.run()
            if not Path(final_ff_dir).resolve().is_relative_to(Path(temp_output_dir).resolve()):
                raise ValueError("Generator did not stage the ligand in the requested directory")

            # Only rename if we have multiple ligands (ligand_count > 1)
            # Single ligand keeps the name "LIG" for backward compatibility
            if self.ligand_count > 1:
                self._rename_multi_ligand_files(final_ff_dir, ligand_num)

            # Verify required files exist
            required_files = ["LIG.itp", "LIG.gro"]
            for filename in required_files:
                filepath = os.path.join(final_ff_dir, filename)
                if not os.path.exists(filepath):
                    raise FileNotFoundError(f"Required file not found: {filepath}")

            # Handle RESP charges
            if resp_mol2:
                # Apply existing RESP charges
                self._apply_resp_charges(final_ff_dir, resp_mol2, ligand_num)
            elif self.gaussian_method and self.ligand_forcefield in ["gaff", "gaff2"]:
                # Generate Gaussian RESP workflow files
                resp_mol2 = self._handle_gaussian_workflow(ligand_path, final_ff_dir, ligand_idx)
                if not resp_mol2:
                    raise RuntimeError("Gaussian RESP is incomplete. Supply --respfile before using this topology.")
                self._apply_resp_charges(final_ff_dir, resp_mol2, ligand_num)

            if self.ligand_count > 1 or resp_mol2:
                record_derivation(
                    final_ff_dir, residue=f"LIG_{ligand_num}" if self.ligand_count > 1 else "LIG", resp_file=resp_mol2
                )
            _install(Path(final_ff_dir), final, self.overwrite)
            final_ff_dir = str(final)
            print_success(f"  Ligand {number(ligand_num)} force field generated: {path(final_ff_dir)}")
            return final_ff_dir

        # Generate force fields in parallel using ThreadPoolExecutor
        print_info("Generating force fields in parallel...")
        self.lig_ff_dirs = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(self.ligand_count, 4)) as executor:
            futures = {executor.submit(generate_single_ligand_ff, i, lp): i for i, lp in enumerate(self.ligand_paths)}

            for future in concurrent.futures.as_completed(futures):
                ligand_idx = futures[future]
                try:
                    ff_dir = future.result()
                    self.lig_ff_dirs.append((ligand_idx, ff_dir))
                except Exception as e:
                    print_error(f"Failed to generate force field for ligand {ligand_idx + 1}: {e}")
                    raise

        # Sort by ligand index to maintain order
        self.lig_ff_dirs.sort(key=lambda x: x[0])
        self.lig_ff_dirs = [ff_dir for _, ff_dir in self.lig_ff_dirs]

        print_success(f"All {number(self.ligand_count)} ligand force fields generated successfully")
        print(f"Force field directory: {path(ligand_ff_base_dir)}")

        return ligand_ff_base_dir

    @staticmethod
    def _rtf_inputs(ligand_path, forcefield_path):
        """Select one parameter set without mixing unrelated files in the same folder."""
        ligand = Path(ligand_path)
        root = Path(forcefield_path) if forcefield_path else (ligand if ligand.is_dir() else ligand.parent)
        if not root.is_dir():
            raise FileNotFoundError(f"RTF directory not found: {root}")
        selected = {}
        for ext in ("rtf", "prm", "pdb"):
            paths = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() == "." + ext]
            preferred = [p for p in paths if not ligand.is_dir() and p.stem == ligand.stem]
            choices = preferred or paths
            if len(choices) != 1:
                raise ValueError(f"Expected one unambiguous .{ext} file for {ligand} in {root}")
            selected[ext + "_file"] = str(choices[0])
        return selected

    def _rename_multi_ligand_files(self, final_ff_dir: str, ligand_num: int) -> None:
        """Rename LIG residue to LIG_N in ITP and GRO files for multi-ligand systems."""
        itp = Path(final_ff_dir) / "LIG.itp"
        gro = Path(final_ff_dir) / "LIG.gro"
        residue = f"LIG_{ligand_num}"
        itp.write_text(rename_topology(itp.read_text(), residue))
        gro.write_text(rename_gro(gro.read_text(), residue))
        top = Path(final_ff_dir) / "LIG.top"
        if top.is_file():
            top.write_text(rename_topology(top.read_text(), residue))

    def _find_resp_file(self, ligand_path: str, ligand_idx: int):
        """
        Find RESP mol2 file for a ligand.

        Checks in order:
        1. Explicitly provided via --respfile
        2. Auto-detect ligand_resp.mol2 in same directory as ligand
        """
        # Check --respfile parameter
        if self.resp_files and ligand_idx < len(self.resp_files):
            resp_file = self.resp_files[ligand_idx]
            if os.path.exists(resp_file):
                print_info(f"  Using provided RESP file: {path(resp_file)}")
                return resp_file
            else:
                raise FileNotFoundError(f"RESP file not found: {resp_file}")

        # Auto-detect ligand_resp.mol2 in same directory
        ligand_dir = os.path.dirname(ligand_path)
        auto_resp = os.path.join(ligand_dir, "ligand_resp.mol2")
        if self.ligand_forcefield in {"gaff", "gaff2"} and os.path.exists(auto_resp):
            if self.ligand_count > 1 or getattr(self, "mutant_ligand", None):
                raise ValueError("Ambiguous ligand_resp.mol2 in a multi-ligand build. Provide ordered --respfile inputs.")
            print_info(f"  Auto-detected RESP file: {path(auto_resp)}")
            return auto_resp

        return None

    def _handle_gaussian_workflow(self, ligand_path: str, ff_dir: str, ligand_idx: int):
        """
        Handle Gaussian RESP workflow for a ligand.

        If Gaussian (g16) is available, runs the calculation automatically.
        Otherwise, generates input files and a run script for manual execution.
        """
        try:
            from ..gaussian import GaussianRESPWorkflow, check_gaussian_available
        except ImportError:
            print_error("Gaussian module not available")
            return None

        print_info("  Setting up Gaussian RESP workflow...")
        if ligand_idx is not None:
            print_info(f"  Ligand index: {ligand_idx}")

        # Keep manual Gaussian inputs available even after the staged gas
        # topology is discarded. Never reuse a log from another calculation.
        base = Path(self.output_dir) / "gaussian_resp"
        base.mkdir(parents=True, exist_ok=True)
        gaussian_dir = tempfile.mkdtemp(prefix=f"ligand-{ligand_idx + 1}-", dir=base)
        # The incoming compound may be SDF or PDB. Use the verified typed MOL2
        # with the same identities and net charge as the pending topology.
        source = shutil.copy2(Path(ff_dir) / "ligand.mol2", gaussian_dir)
        workflow = GaussianRESPWorkflow(
            ligand_path=source,
            output_dir=gaussian_dir,
            method=self.gaussian_method,
            do_optimization=self.do_optimization,
            nproc=self.gaussian_nproc,
            mem=self.gaussian_mem,
            verbose=True,
        )

        # Check if Gaussian is available
        if check_gaussian_available():
            print_info("  Gaussian (g16) detected, running RESP calculation...")
            resp_mol2 = workflow.run()
            if resp_mol2:
                print_success(f"  RESP charges calculated: {path(resp_mol2)}")
                return resp_mol2
            else:
                print_warning("  Gaussian calculation failed")
                return None
        else:
            # Generate files for manual execution
            files = workflow.prepare_files()
            print_warning("  Gaussian (g16) not found in PATH")
            print_warning(f"  Generated Gaussian input files in: {path(gaussian_dir)}")
            print_warning("  To calculate RESP charges:")
            print_warning(f"    1. Run: bash {files['script']}")
            print_warning(f"    2. Re-run PRISM with: --respfile {os.path.join(gaussian_dir, 'ligand_resp.mol2')}")
            return None

    def _apply_resp_charges(self, ff_dir: str, resp_mol2: str, ligand_num: int) -> None:
        """Apply RESP charges to ITP file."""
        try:
            from ..gaussian import RESPChargeReplacer
        except ImportError:
            raise ImportError("Gaussian module not available for charge replacement")

        itp_path = os.path.join(ff_dir, "LIG.itp")
        if not os.path.exists(itp_path):
            raise FileNotFoundError(f"ITP file not found: {itp_path}")

        print_info(f"  Applying RESP charges to ligand {number(ligand_num)}...")

        try:
            replacer = RESPChargeReplacer(resp_mol2, verbose=False)
            replacer.replace_itp_charges(itp_path, backup=False)
            top = Path(ff_dir) / "LIG.top"
            if top.exists() and re.search(r"(?im)^\s*\[\s*atoms\s*\]", top.read_text()):
                replacer.replace_itp_charges(top, backup=False)
            if self.ligand_forcefield in {"gaff", "gaff2"}:
                synchronize_amber_charges(ff_dir, resp=True)
            print_success(f"  RESP charges applied from: {path(resp_mol2)}")
        except Exception as e:
            raise RuntimeError(f"Failed to apply RESP charges: {e}") from e
