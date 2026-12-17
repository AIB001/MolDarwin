#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
OpenFF force field generator wrapper for PRISM
"""

import hashlib
import copy

if __package__:
    from .parameter_cache import REQUIRED, generate_bundle
else:
    from parameter_cache import REQUIRED, generate_bundle
import json
import os
import tempfile
import shutil
from pathlib import Path

# Import the base class
try:
    from .base import ForceFieldGeneratorBase
    from .common.units import nm_xyz_to_angstrom
except ImportError:
    from base import ForceFieldGeneratorBase
    from common.units import nm_xyz_to_angstrom

# Import color utilities
try:
    from ..utils.colors import print_success, print_info, print_warning, print_error, success, error, path, number
except ImportError:
    try:
        from prism.utils.colors import (
            print_success,
            print_info,
            print_warning,
            print_error,
            success,
            error,
            path,
            number,
        )
    except ImportError:
        # Fallback if colors not available
        def print_success(x, **kwargs):
            prefix = kwargs.get("prefix", "")
            print(f"{prefix}✓ {x}")

        def print_info(x, **kwargs):
            prefix = kwargs.get("prefix", "")
            print(f"{prefix}ℹ {x}")

        def print_warning(x, **kwargs):
            prefix = kwargs.get("prefix", "")
            print(f"{prefix}⚠ {x}")

        def print_error(x, **kwargs):
            prefix = kwargs.get("prefix", "")
            print(f"{prefix}✗ {x}")

        def success(x):
            return f"✓ {x}"

        def error(x):
            return f"✗ {x}"

        def path(x):
            return x

        def number(x):
            return x


# This module is loaded only for OpenFF. Import errors are surfaced by the registry.
from openff.toolkit import Molecule, ForceField
from openff.interchange import Interchange
from openff.units import unit
import numpy as np


class OpenFFForceFieldGenerator(ForceFieldGeneratorBase):
    """OpenFF force field generator wrapper (Sage 2.2 + fast NAGL GNN AM1-BCC when available)."""

    def __init__(
        self,
        ligand_path,
        output_dir,
        charge=0,
        forcefield="openff-2.2.1",
        overwrite=False,
        charge_method=None,
    ):
        """
        Initialize OpenFF force field generator

        Parameters:
        -----------
        ligand_path : str
            Path to the ligand file (SDF/MOL2)
        output_dir : str
            Directory where output files will be stored
        charge : int
            Charge hint for the antechamber MOL2 fallback (default: 0).
        forcefield : str
            OpenFF force field version (default: "openff-2.2.1", falls back to 2.2.0 / 2.1.0)
        overwrite : bool
            Whether to overwrite existing files
        charge_method : str
            Partial charge method: "auto" (prefers fast NAGL GNN AM1-BCC when installed,
            falling back to OpenFF AM1-BCC), "nagl", or "am1bcc".
        """
        super().__init__(ligand_path, output_dir, overwrite)

        self.charge = charge
        self.forcefield_name = forcefield
        self.charge_method = str(charge_method or os.environ.get("PRISM_OPENFF_CHARGE_METHOD", "auto")).strip().lower()
        if self.charge_method not in {"auto", "nagl", "am1bcc"}:
            raise ValueError(f"Unknown OpenFF charge method: {self.charge_method}")
        self.box_size = 1.0  # nm

        # Output directory for OpenFF files
        self.lig_ff_dir = os.path.join(self.output_dir, self.get_output_dir_name())

        print(f"\n{'='*60}")
        print_info("Initialized OpenFF Force Field Generator")
        print(f"{'='*60}")
        print(f"  Ligand: {path(self.ligand_path)}")
        print(f"  Configured charge hint: {number(self.charge)}")
        print(f"  Force field: {self.forcefield_name}")
        print(f"  Output directory: {path(self.output_dir)}")

    def get_output_dir_name(self):
        """Get the output directory name for OpenFF"""
        return "LIG.openff2gmx"

    @property
    def capabilities(self):
        """OpenFF force field capabilities"""
        return {
            "supports_fep": True,
            "supports_pmf": True,
            "requires_external": False,
            "has_protein_ff": False,
            "charge_method": "AM1-BCC",  # OpenFF uses AM1-BCC by default
        }

    def _parameter_identity(self, mol, ff, resolved_name, nagl_model):
        """Fingerprint the parameters actually selected, including automatic fallbacks."""
        identity = {
            "schema": "prism-openff-parameters/2",
            "interaction_order": "independent-terms/1",
            "ligand_sha256": hashlib.sha256(Path(self.ligand_path).read_bytes()).hexdigest(),
            "ligand_format": Path(self.ligand_path).suffix.lower(),
            "configured_charge": self.charge,
            "charge": None,
            "forcefield": resolved_name,
            "charge_method": "nagl" if nagl_model else "interchange-default",
        }
        try:
            # A single configured hint can apply to multiple ligands with different formal charges.
            formal_charge = float(mol.total_charge.m_as(unit.elementary_charge))
            if not formal_charge.is_integer():
                raise ValueError("Unknown or nonintegral molecular formal charge")
            identity["charge"] = int(formal_charge)
            if identity["charge"] != self.charge:
                print_info(f"OpenFF uses the loaded molecule's formal charge of {identity['charge']:+d} e")
            # A locally modified OFFXML or model may keep its original filename.
            xml = ff.to_string()
            if not xml:
                raise ValueError("Empty force field serialization")
            identity["offxml_sha256"] = hashlib.sha256(xml.encode("utf-8")).hexdigest()
            if nagl_model:
                identity["nagl_model"] = nagl_model.name
                identity["nagl_model_sha256"] = hashlib.sha256(nagl_model.read_bytes()).hexdigest()
            elif "ToolkitAM1BCC" in xml:
                identity["charge_method"] = "am1bcc"
            else:
                raise ValueError("Unidentified Interchange charge handler")
        except Exception as exc:
            # Fingerprinting must never change the scientific fallback or block a new run.
            print_warning(f"OpenFF cache disabled: {exc}")
            return identity, None
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
        return identity, f"openff_{digest}"

    def run(self):
        """Run the OpenFF force field generation workflow."""
        print(f"\n{'='*60}")
        print_info("Starting OpenFF Force Field Generation")
        print(f"{'='*60}")

        try:
            # Resolution must precede both local and shared cache lookup. The same
            # request can select different Sage versions or charge models on two hosts.
            mol = self._load_molecule()
            ff, resolved_name = self._resolve_openff_forcefield()
            nagl_model = self._assign_fast_nagl_charges(mol)
            identity, cache_key = self._parameter_identity(mol, ff, resolved_name, nagl_model)
            def build(work):
                generator = copy.copy(self)
                output = work / self.get_output_dir_name()
                output.mkdir()
                generator.lig_ff_dir = str(output)
                generator.output_dir = str(work)
                print(f"  Generating parameters with {resolved_name}...")
                generator._generate_parameters(mol, ff, used_nagl=nagl_model is not None)
                (output / "openff_parameters.json").write_text(
                    json.dumps(identity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
                return output

            generate_bundle(
                self.lig_ff_dir, self.ligand_path, dict(model="openff", **identity), build,
                overwrite=self.overwrite, cacheable=cache_key is not None,
                required=REQUIRED + ("openff_parameters.json",),
            )
            print_success("OpenFF force field generation completed!")
            print(f"{'='*60}")
            print(f"\nOutput files are in: {path(self.lig_ff_dir)}")
            print("\nGenerated files:")
            for f in sorted(os.listdir(self.lig_ff_dir)):
                print(f"  - {f}")

            return self.lig_ff_dir

        except Exception as e:
            print(f"\nError during force field generation: {e}")
            import traceback

            traceback.print_exc()
            raise

    def _load_molecule(self):
        """Load molecule from file - IMPROVED VERSION"""
        print("Loading molecule...")

        file_ext = Path(self.ligand_path).suffix.lower()

        if file_ext == ".sdf":
            return self._load_sdf()
        elif file_ext == ".mol2":
            return self._load_mol2()
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")

    def _load_sdf(self):
        """Load molecule from SDF file - IMPROVED VERSION"""
        try:
            mol = Molecule.from_file(self.ligand_path)
            print(f"Loaded molecule from SDF: {mol.n_atoms} atoms")
            return mol
        except Exception as e:
            print(f"Failed to load SDF directly: {e}")
            print("Trying RDKit loading method...")

            try:
                from rdkit import Chem

                supplier = Chem.SDMolSupplier(self.ligand_path)
                rdmol = supplier[0] if supplier else None

                if not rdmol:
                    raise ValueError("No valid molecule found in SDF")

                mol = Molecule.from_rdkit(rdmol)
                print(f"Loaded molecule via RDKit: {mol.n_atoms} atoms")
                return mol
            except ImportError:
                raise RuntimeError("RDKit is required for this SDF file. Please install it.")
            except Exception as rdkit_e:
                raise RuntimeError(f"Both OpenFF and RDKit failed to load SDF: {e}, {rdkit_e}")

    def _load_mol2(self):
        """Load molecule from MOL2 file (fast RDKit path first; avoids redundant sqm!)."""
        try:
            from rdkit import Chem

            rdmol = Chem.MolFromMol2File(self.ligand_path, sanitize=True, removeHs=False)
            if rdmol is not None:
                mol = Molecule.from_rdkit(rdmol, allow_undefined_stereo=True)
                print(f"Loaded MOL2 directly via RDKit (no sqm): {mol.n_atoms} atoms")
                return mol
        except Exception as rd_err:
            print(f"RDKit MOL2 fast-path skipped ({rd_err}); falling back to Open Babel/antechamber...")

        print("Converting MOL2 to SDF for OpenFF...")

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_mol2 = os.path.join(temp_dir, "input.mol2")
            temp_sdf = os.path.join(temp_dir, "output.sdf")
            shutil.copy2(self.ligand_path, temp_mol2)

            # Prefer fast Open Babel conversion before slow antechamber -c bcc
            try:
                import subprocess

                cmd = ["obabel", "-i", "mol2", "input.mol2", "-o", "sdf", "-O", "output.sdf"]
                result = subprocess.run(cmd, capture_output=True, text=True, cwd=temp_dir, timeout=60)
                if result.returncode == 0 and os.path.exists(temp_sdf):
                    mol = Molecule.from_file(temp_sdf, allow_undefined_stereo=True)
                    print(f"Converted MOL2 to SDF using Open Babel: {mol.n_atoms} atoms")
                    return mol
            except Exception as ob_err:
                print(f"Open Babel fast conversion skipped ({ob_err}); trying antechamber...")

            # Fallback to antechamber
            try:
                import subprocess

                cmd = [
                    "antechamber",
                    "-i",
                    "input.mol2",
                    "-fi",
                    "mol2",
                    "-o",
                    "output.sdf",
                    "-fo",
                    "sdf",
                    "-nc",
                    str(self.charge),
                ]
                result = subprocess.run(cmd, capture_output=True, text=True, cwd=temp_dir, timeout=300)
                if result.returncode == 0 and os.path.exists(temp_sdf):
                    mol = Molecule.from_file(temp_sdf, allow_undefined_stereo=True)
                    print(f"Converted MOL2 to SDF using antechamber: {mol.n_atoms} atoms")
                    return mol
            except Exception as e:
                print(f"Antechamber conversion failed: {e}")

            raise RuntimeError(
                "Could not convert MOL2 file for OpenFF via RDKit, Open Babel, or antechamber."
            )

    def _assign_fast_nagl_charges(self, mol):
        """Return the actual NAGL model path after assignment, or None for Interchange."""
        if self.charge_method not in ("auto", "nagl"):
            return None
        try:
            from openff.nagl import GNNModel
            from openff.nagl_models import list_available_nagl_models

            models = [str(m) for m in list_available_nagl_models() if "am1bcc" in str(m).lower()]
            if not models:
                raise RuntimeError("No AM1-BCC NAGL model found")
            # Prefer highest versioned production AM1-BCC NAGL model
            model_path = sorted(models)[-1]
            model = GNNModel.load(model_path, eval_mode=True)
            charges = model.compute_property(mol, as_numpy=True)
            # Ensure exact formal-charge conservation
            formal_q = float(mol.total_charge.m_as(unit.elementary_charge))
            delta = (formal_q - float(np.sum(charges))) / max(1, len(charges))
            charges = np.asarray(charges, dtype=float) + delta
            mol.partial_charges = charges * unit.elementary_charge
            print_success(f"Assigned fast NAGL GNN AM1-BCC charges ({Path(model_path).name})", prefix="  ")
            return Path(model_path)
        except Exception as exc:
            if self.charge_method == "nagl":
                raise RuntimeError(f"Explicit NAGL charge assignment failed: {exc}") from exc
            print_warning(f"NAGL fast charges unavailable ({exc}); falling back to OpenFF AM1-BCC", prefix="  ")
            return None

    def _resolve_openff_forcefield(self):
        """Load requested OpenFF force field with graceful Sage 2.2 -> 2.1 fallback."""
        candidates = [self.forcefield_name]
        for fb in ("openff-2.2.1", "openff-2.2.0", "openff-2.1.0"):
            if fb not in candidates:
                candidates.append(fb)
        last_err = None
        for name in candidates:
            fname = name if name.endswith(".offxml") else f"{name}.offxml"
            try:
                ff = ForceField(fname)
                if name != self.forcefield_name:
                    print_info(f"Resolved OpenFF force field: {fname}")
                return ff, fname
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Unable to load any OpenFF force field ({candidates}): {last_err}")

    def _generate_parameters(self, mol, ff, *, used_nagl):
        """Generate OpenFF parameters (Sage 2.2 + NAGL fast charges when available) and write GROMACS files."""
        print("Generating OpenFF parameters...")

        print("Creating OpenFF Interchange...")
        if used_nagl:
            interchange = Interchange.from_smirnoff(ff, [mol], charge_from_molecules=[mol])
        else:
            interchange = Interchange.from_smirnoff(ff, [mol])

        # Add box vectors
        interchange = self._add_box_vectors(interchange)

        # Write GROMACS files
        print("Writing GROMACS files...")
        self._write_gromacs_files(interchange)

    def _add_box_vectors(self, interchange):
        """Add box vectors to the system"""
        coords = interchange.positions.m_as(unit.angstrom)
        min_c, max_c = np.min(coords, axis=0), np.max(coords, axis=0)
        box_nm = (max_c - min_c + 2 * self.box_size * 10) * 0.1
        interchange.box = np.diag(box_nm) * unit.nanometer
        return interchange

    def _write_gromacs_files(self, interchange):
        """Write GROMACS format files with original atom names"""
        output_prefix = os.path.join(self.lig_ff_dir, "LIG")

        # Write GRO file
        interchange.to_gro(f"{output_prefix}.gro")

        # Write TOP file
        interchange.to_top(f"{output_prefix}.top")

        # Restore original atom names via coordinate matching
        atom_mapping = None
        if self.ligand_path.endswith(".mol2"):
            try:
                mol2_atoms = self._read_mol2_atoms(self.ligand_path)
                atom_mapping = self._match_atoms_by_coordinates(f"{output_prefix}.gro", mol2_atoms)
                self._apply_atom_names_to_gro(f"{output_prefix}.gro", atom_mapping)
                print_success(f"Restored {len(atom_mapping)} atom names from MOL2", prefix="  ")
            except Exception as e:
                print_warning(f"Could not restore atom names: {e}", prefix="  ")

        # Process the topology files
        self._process_topology_files(output_prefix, atom_mapping)

    def _read_mol2_atoms(self, mol2_file):
        """
        Read atom names and coordinates from MOL2 file

        Returns:
            list of dict: [{'name': 'CG', 'coord': [x, y, z]}, ...]
        """
        atoms = []
        in_atom_section = False

        with open(mol2_file, "r") as f:
            for line in f:
                if "@<TRIPOS>ATOM" in line:
                    in_atom_section = True
                    continue
                elif "@<TRIPOS>BOND" in line:
                    break
                elif in_atom_section and line.strip():
                    parts = line.split()
                    if len(parts) >= 6:
                        atoms.append(
                            {
                                "name": parts[1],  # Atom name
                                "coord": [float(parts[2]), float(parts[3]), float(parts[4])],  # Å
                            }
                        )

        return atoms

    def _match_atoms_by_coordinates(self, gro_file, mol2_atoms):
        """
        Match GRO atoms to MOL2 atoms by 3D coordinates

        Returns:
            dict: {gro_index: mol2_atom_name}
        """
        # Read GRO coordinates (in nm)
        gro_coords = []
        with open(gro_file, "r") as f:
            lines = f.readlines()
            for i in range(2, len(lines) - 1):  # Skip header and box
                # GRO format: columns 20-28, 28-36, 36-44 (nm)
                import numpy as np

                x_nm = float(lines[i][20:28])
                y_nm = float(lines[i][28:36])
                z_nm = float(lines[i][36:44])
                xyz_nm = np.array([x_nm, y_nm, z_nm])
                xyz_angstrom = nm_xyz_to_angstrom(xyz_nm)
                gro_coords.append(xyz_angstrom.tolist())  # Convert nm → Å using common utility

        # Match each GRO atom to closest MOL2 atom
        mapping = {}
        used_mol2_indices = set()

        for gro_idx, gro_coord in enumerate(gro_coords):
            min_dist = float("inf")
            best_match_idx = None

            for mol2_idx, mol2_atom in enumerate(mol2_atoms):
                if mol2_idx in used_mol2_indices:
                    continue

                mol2_coord = mol2_atom["coord"]
                dist = sum((a - b) ** 2 for a, b in zip(gro_coord, mol2_coord)) ** 0.5

                if dist < min_dist:
                    min_dist = dist
                    best_match_idx = mol2_idx

            if min_dist < 0.1:  # 0.1 Å tolerance
                mapping[gro_idx] = mol2_atoms[best_match_idx]["name"]
                used_mol2_indices.add(best_match_idx)
            else:
                print_warning(f"GRO atom {gro_idx} has no close match (min_dist={min_dist:.3f} Å)", prefix="    ")

        return mapping

    def _apply_atom_names_to_gro(self, gro_file, atom_mapping):
        """Replace generic atom names in GRO file"""
        with open(gro_file, "r") as f:
            lines = f.readlines()

        modified_lines = []
        for i, line in enumerate(lines):
            if i == 0 or i == 1 or i == len(lines) - 1:
                modified_lines.append(line)
            else:
                atom_idx = i - 2
                if atom_idx in atom_mapping:
                    # GRO atom name: columns 10-15 (5 chars)
                    new_name = atom_mapping[atom_idx][:5].ljust(5)
                    line = line[:10] + new_name + line[15:]
                modified_lines.append(line)

        with open(gro_file, "w") as f:
            f.writelines(modified_lines)

    def _process_topology_files(self, output_prefix, atom_mapping=None):
        """Process and split topology files"""
        top_file = f"{output_prefix}.top"

        with open(top_file, "r") as f:
            top_content = f.read()

        # Extract different sections
        atomtypes_content = self._extract_atomtypes_content(top_content)
        from prism.gromacs_topology import ordered_interactions

        itp_content = ordered_interactions(self._extract_itp_content(top_content))

        # Modify ITP content to use LIG as resname
        modified_itp_content = self._modify_resname_to_lig(itp_content)

        # Apply atom names to ITP if mapping provided
        if atom_mapping:
            modified_itp_content = self._apply_atom_names_to_itp(modified_itp_content, atom_mapping)

        # Count atoms for position restraints
        atom_count = self._count_atoms_in_itp(modified_itp_content)

        # Add position restraints include at the end of ITP
        while modified_itp_content.endswith("\n\n"):
            modified_itp_content = modified_itp_content[:-1]
        modified_itp_content += '\n\n#ifdef POSRES\n#include "posre_LIG.itp"\n#endif\n'

        # Write ITP file
        itp_file = f"{output_prefix}.itp"
        with open(itp_file, "w") as f:
            f.write(modified_itp_content)

        # Write atomtypes file
        atomtypes_file = os.path.join(self.lig_ff_dir, "atomtypes_LIG.itp")
        with open(atomtypes_file, "w") as f:
            f.write(atomtypes_content)

        # Write position restraints file
        posre_file = os.path.join(self.lig_ff_dir, "posre_LIG.itp")
        self._write_position_restraints(posre_file, atom_count)

        # Rebuild top file
        self._rebuild_top_file(top_content, itp_file, output_prefix)

        # Modify GRO file to use LIG residue name
        self._modify_gro_file(output_prefix)

    def _extract_atomtypes_content(self, top_content):
        """Extract atomtypes section from topology"""
        lines = top_content.split("\n")
        atomtypes_lines = []
        in_section = False

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("[ atomtypes ]"):
                in_section = True
                atomtypes_lines.append(line)
            elif stripped.startswith("[") and in_section:
                in_section = False
            elif in_section:
                atomtypes_lines.append(line)

        return "\n".join(atomtypes_lines)

    def _extract_itp_content(self, top_content):
        """Extract moleculetype section from topology"""
        lines = top_content.split("\n")
        itp_lines = []
        in_section = False

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("[ moleculetype ]"):
                in_section = True
            elif stripped.startswith(("[ system ]", "[ molecules ]")):
                in_section = False

            if in_section:
                itp_lines.append(line)

        return "\n".join(itp_lines)

    def _modify_resname_to_lig(self, itp_content):
        """Modify residue names to LIG - FIXED VERSION"""
        lines = itp_content.split("\n")
        modified_lines = []
        current_section = None

        for line in lines:
            stripped = line.strip()

            # Detect section changes
            if stripped.startswith("[") and stripped.endswith("]"):
                current_section = stripped[1:-1].strip()
                modified_lines.append(line)
                continue

            # Skip comments and empty lines
            if not stripped or stripped.startswith(";"):
                modified_lines.append(line)
                continue

            # Handle different sections
            if current_section == "moleculetype":
                # Replace molecule name with LIG
                parts = line.split()
                if len(parts) >= 1:
                    # Keep the original formatting but replace the first part with LIG
                    remaining_parts = " ".join(parts[1:]) if len(parts) > 1 else ""
                    line = f"LIG              {remaining_parts}".rstrip()
                modified_lines.append(line)

            elif current_section == "atoms":
                # Replace resname with LIG in atoms section
                parts = line.split()
                if len(parts) >= 8:
                    # Format: index, atom_type, resnum, resname, name, cgnr, charge, mass
                    parts[3] = "LIG"  # resname is the 4th field
                    # Reconstruct line with proper formatting
                    line = f"{parts[0]:>6} {parts[1]:<15} {parts[2]:>4} {parts[3]:<7} {parts[4]:<10} {parts[5]:>4} {parts[6]:>17} {parts[7]:>17}"
                modified_lines.append(line)

            else:
                # For all other sections (bonds, angles, dihedrals, etc.), keep the line as is
                # This is crucial - no modifications should be made to other sections
                modified_lines.append(line)

        return "\n".join(modified_lines)

    def _apply_atom_names_to_itp(self, itp_content, atom_mapping):
        """
        Replace generic atom names in ITP [ atoms ] section

        Parameters:
            itp_content: ITP file content as string
            atom_mapping: dict mapping {gro_index: atom_name}

        Returns:
            Modified ITP content with original atom names
        """
        lines = itp_content.split("\n")
        modified_lines = []
        in_atoms_section = False
        atom_idx = 0

        for line in lines:
            stripped = line.strip()

            # Detect atoms section
            if stripped.startswith("[") and "atoms" in stripped:
                in_atoms_section = True
                modified_lines.append(line)
                continue
            elif stripped.startswith("["):
                in_atoms_section = False
                modified_lines.append(line)
                continue

            # Process atom lines
            if in_atoms_section and stripped and not stripped.startswith(";"):
                parts = line.split()
                if len(parts) >= 5 and atom_idx in atom_mapping:
                    # Replace atom name (5th column, index 4)
                    parts[4] = atom_mapping[atom_idx]
                    # Reconstruct line with proper formatting
                    line = f"{parts[0]:>6} {parts[1]:<15} {parts[2]:>4} {parts[3]:<7} {parts[4]:<10}"
                    if len(parts) > 5:
                        line += f" {parts[5]:>4}"
                    if len(parts) > 6:
                        line += f" {parts[6]:>17}"
                    if len(parts) > 7:
                        line += f" {parts[7]:>17}"
                atom_idx += 1
                modified_lines.append(line)
            else:
                modified_lines.append(line)

        return "\n".join(modified_lines)

    def _count_atoms_in_itp(self, itp_content):
        """Count atoms in ITP file"""
        lines = itp_content.split("\n")
        current_section = None
        atom_count = 0

        for line in lines:
            stripped = line.strip()

            # Detect section changes
            if stripped.startswith("[") and stripped.endswith("]"):
                current_section = stripped[1:-1].strip()
                continue

            # Only count in atoms section
            if current_section == "atoms" and stripped and not stripped.startswith(";"):
                parts = stripped.split()
                if len(parts) >= 8:
                    try:
                        atom_index = int(parts[0])
                        atom_count = max(atom_count, atom_index)
                    except (ValueError, IndexError):
                        pass

        return atom_count

    def _write_position_restraints(self, posre_file, atom_count):
        """Write position restraints file"""
        content = "[ position_restraints ]\n"
        content += "; atom  type      fx      fy      fz\n"

        for i in range(1, atom_count + 1):
            content += f"{i:>6}     1  1000  1000  1000\n"

        with open(posre_file, "w") as f:
            f.write(content)

    def _rebuild_top_file(self, top_content, itp_file, output_prefix):
        """Rebuild topology file with proper includes"""
        itp_name = os.path.basename(itp_file)
        lines = top_content.split("\n")
        new_lines = []
        skip_section = False
        skip_atomtypes = False
        added_includes = False

        for line in lines:
            stripped = line.strip()

            # Skip atomtypes section
            if stripped.startswith("[ atomtypes ]"):
                skip_atomtypes = True
                if not added_includes:
                    # Add includes after defaults section
                    new_lines.append("")
                    new_lines.append('#include "atomtypes_LIG.itp"')
                    new_lines.append(f'#include "{itp_name}"')
                    new_lines.append("")
                    added_includes = True
                continue
            elif skip_atomtypes and stripped.startswith("[") and not stripped.startswith("[ atomtypes ]"):
                skip_atomtypes = False

            # Skip moleculetype and related sections
            if stripped.startswith("[ moleculetype ]"):
                skip_section = True
                continue
            elif stripped.startswith(("[ system ]", "[ molecules ]")):
                skip_section = False
                new_lines.append(line)
            elif not skip_section and not skip_atomtypes:
                new_lines.append(line)

        # Fix molecules section to use LIG
        final_lines = []
        in_molecules = False
        in_system = False
        for line in new_lines:
            if line.strip().startswith("[ system ]"):
                in_system = True
                final_lines.append(line)
            elif in_system and line.strip() and not line.strip().startswith(";"):
                # Replace system name
                final_lines.append("LIG system")
                in_system = False
            elif line.strip().startswith("[ molecules ]"):
                in_molecules = True
                final_lines.append(line)
            elif in_molecules and line.strip() and not line.strip().startswith(";"):
                # Replace molecule name with LIG
                parts = line.split()
                if len(parts) >= 2:
                    line = f"LIG              {parts[1]}"
                final_lines.append(line)
                in_molecules = False
            else:
                final_lines.append(line)

        with open(f"{output_prefix}.top", "w") as f:
            f.write("\n".join(final_lines))

    def _modify_gro_file(self, output_prefix):
        """Modify GRO file to use LIG residue name"""
        gro_file = f"{output_prefix}.gro"

        with open(gro_file, "r") as f:
            lines = f.readlines()

        # Modify residue names in GRO file
        modified_lines = []
        for i, line in enumerate(lines):
            if i == 0:
                # First line is the title
                modified_lines.append("LIG system\n")
            elif i >= 2 and i < len(lines) - 1:  # Skip header and box vectors
                # GRO format: residue name is columns 6-10 (0-indexed: 5-10)
                if len(line) > 10:
                    line = line[:5] + "LIG".ljust(5) + line[10:]
                modified_lines.append(line)
            else:
                modified_lines.append(line)

        with open(gro_file, "w") as f:
            f.writelines(modified_lines)
