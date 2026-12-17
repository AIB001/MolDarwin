#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Hybrid topology package builder for FEP calculations.

This module handles the assembly of hybrid ligand force field files (ITP, GRO, atomtypes)
from reference and mutant ligand components.
"""

import shutil
from pathlib import Path
from typing import Dict, Optional

from prism.fep.common.coordinates import nm_xyz_to_angstrom
from prism.fep.common.io import _load_structure_coordinates, read_ligand_from_prism
from prism.fep.gromacs.itp_builder import ITPBuilder
from prism.forcefield.registry import iter_known_ligand_output_subdirs, resolve_ligand_artifact
from prism.forcefield.adapters import CGenFFAdapter


class HybridPackageBuilder:
    """
    Builder for hybrid ligand force field packages.

    Assembles hybrid.itp, atomtypes_hybrid.itp, ff_hybrid.itp, hybrid.gro,
    and ligand_seed.pdb from reference and mutant ligand directories.
    """

    def __init__(
        self,
        hybrid_itp_filename: str = "hybrid.itp",
        hybrid_atomtypes_filename: str = "atomtypes_hybrid.itp",
        hybrid_forcefield_filename: str = "ff_hybrid.itp",
        hybrid_defaults_filename: str = "defaults_hybrid.itp",
        hybrid_posre_filename: str = "posre_hybrid.itp",
        hybrid_gro_filename: str = "hybrid.gro",
        molecule_name: str = "HYB",
    ):
        """
        Initialize with customizable filenames.

        Parameters
        ----------
        hybrid_itp_filename : str
            Filename for hybrid ITP file (default: "hybrid.itp")
        hybrid_atomtypes_filename : str
            Filename for hybrid atomtypes file (default: "atomtypes_hybrid.itp")
        hybrid_forcefield_filename : str
            Filename for hybrid forcefield file (default: "ff_hybrid.itp")
        hybrid_defaults_filename : str
            Filename for hybrid defaults file (default: "defaults_hybrid.itp")
        hybrid_posre_filename : str
            Filename for hybrid position restraint file (default: "posre_hybrid.itp")
        hybrid_gro_filename : str
            Filename for hybrid GRO file (default: "hybrid.gro")
        molecule_name : str
            Molecule name for hybrid topology (default: "HYB")
        """
        # Filenames for hybrid assets
        self.hybrid_itp_filename = hybrid_itp_filename
        self.hybrid_atomtypes_filename = hybrid_atomtypes_filename
        self.hybrid_forcefield_filename = hybrid_forcefield_filename
        self.hybrid_defaults_filename = hybrid_defaults_filename
        self.hybrid_posre_filename = hybrid_posre_filename
        self.hybrid_gro_filename = hybrid_gro_filename
        self.molecule_name = molecule_name

    def prepare_hybrid_package_from_components(
        self,
        hybrid_dir: Path,
        hybrid_itp: Path,
        reference_ligand_dir: Path,
        mutant_ligand_dir: Optional[Path],
        seed_gro: Path,
    ) -> None:
        """
        Build complete hybrid ligand package from components.

        Parameters
        ----------
        hybrid_dir : Path
            Output directory for hybrid assets
        hybrid_itp : Path
            Path to hybrid ITP file (atom mapping)
        reference_ligand_dir : Path
            Directory containing reference ligand force field
        mutant_ligand_dir : Optional[Path]
            Directory containing mutant ligand force field (None for single-topology)
        seed_gro : Path
            Reference GRO file for coordinates
        """
        # Normalize and write hybrid ITP
        normalized_itp = self._normalize_hybrid_itp(hybrid_itp.read_text(), self.molecule_name)
        normalized_itp = self._dedupe_moleculetype_sections(normalized_itp)
        hybrid_itp_output = hybrid_dir / self.hybrid_itp_filename
        hybrid_itp_output.write_text(normalized_itp)

        # Add bonded sections if needed
        if self._itp_needs_bonded_sections(normalized_itp):

            def _resolve_ligand_itp(ligand_dir: Path) -> str:
                """Resolve ligand ITP path, handling PRISM output subdirectories."""
                resolved = resolve_ligand_artifact(ligand_dir, "LIG.itp")
                if resolved is None:
                    raise FileNotFoundError(f"Cannot find LIG.itp in {ligand_dir} or known PRISM ligand subdirectories")
                return str(resolved)

            ligand_a_itp = _resolve_ligand_itp(reference_ligand_dir)
            ligand_b_itp = _resolve_ligand_itp(mutant_ligand_dir) if mutant_ligand_dir else ligand_a_itp

            # Extract atom types for CHARMM force field dihedral handling
            atom_types_a = self._parse_atom_types_from_itp(ligand_a_itp)
            atom_types_b = self._parse_atom_types_from_itp(ligand_b_itp)

            ITPBuilder.write_complete_hybrid_itp(
                output_path=str(hybrid_itp_output),
                hybrid_itp=str(hybrid_itp_output),
                ligand_a_itp=ligand_a_itp,
                ligand_b_itp=ligand_b_itp,
                molecule_name=self.molecule_name,
                atom_types_a=atom_types_a,
                atom_types_b=atom_types_b,
            )
            # Read back the newly written complete ITP for subsequent atomtypes collection
            normalized_itp = self._dedupe_moleculetype_sections(hybrid_itp_output.read_text())
            hybrid_itp_output.write_text(normalized_itp)

        # Build atomtypes file
        atomtypes = self._collect_atomtypes(reference_ligand_dir, mutant_ligand_dir)
        base_ff_atomtypes = self._collect_cgenff_base_atomtypes(reference_ligand_dir, mutant_ligand_dir)
        atomtypes_content = self._build_hybrid_atomtypes_itp(normalized_itp, atomtypes, base_ff_atomtypes)
        (hybrid_dir / self.hybrid_atomtypes_filename).write_text(atomtypes_content)

        defaults_block = self._extract_defaults_block(reference_ligand_dir, mutant_ligand_dir)
        (hybrid_dir / self.hybrid_defaults_filename).write_text(defaults_block)

        cgenff_supplement = self._build_cgenff_hybrid_bonded_itp(reference_ligand_dir, mutant_ligand_dir)
        if cgenff_supplement:
            (hybrid_dir / "cgenff_bonded_hybrid.itp").write_text(cgenff_supplement)

        # Build force field file WITHOUT [ defaults ] block.
        # The standalone unbound topology includes defaults_hybrid.itp before
        # this file; PRISM-built bound/unbound topologies already carry the
        # forcefield defaults and only need atomtypes here.
        ff_hybrid = f'#include "{self.hybrid_atomtypes_filename}"\n'
        if cgenff_supplement:
            ff_hybrid += '#include "cgenff_bonded_hybrid.itp"\n'
        (hybrid_dir / self.hybrid_forcefield_filename).write_text(ff_hybrid)

        # Build hybrid GRO file
        mutant_gro = resolve_ligand_artifact(mutant_ligand_dir, "LIG.gro") if mutant_ligand_dir else None

        # IMPORTANT: Do NOT use mapping_state_a.pdb/mapping_state_b.pdb as coordinate sources!
        # These mapping files are generated for HTML visualization and may have
        # generic atom names that don't match the hybrid topology atom names.
        # Always use the original ligand GRO files which have correct atom name → coordinate mappings.
        # reference_coords_file = hybrid_dir / "mapping_state_a.pdb"  # DISABLED
        # mutant_coords_file = hybrid_dir / "mapping_state_b.pdb"    # DISABLED
        reference_coords_file = seed_gro  # Use original reference ligand GRO
        mutant_coords_file = mutant_gro  # Use original mutant ligand GRO

        reference_itp = self._resolve_source_ligand_itp(reference_ligand_dir)
        mutant_itp = self._resolve_source_ligand_itp(mutant_ligand_dir) if mutant_ligand_dir else None

        hybrid_gro_content = self._build_hybrid_gro(
            hybrid_itp_content=normalized_itp,
            reference_gro=seed_gro,
            mutant_gro=mutant_gro,
            reference_coords_file=reference_coords_file,
            mutant_coords_file=mutant_coords_file,
            reference_itp=reference_itp,
            mutant_itp=mutant_itp,
        )
        (hybrid_dir / self.hybrid_gro_filename).write_text(hybrid_gro_content)

        # Convert to PDB for visualization
        (hybrid_dir / "ligand_seed.pdb").write_text(self._gro_to_pdb(hybrid_dir / self.hybrid_gro_filename))

        # Copy position restraints if available
        # Auto-discover posre file (handle LIG.amb2gmx/ subdirectory)
        ref_posre = resolve_ligand_artifact(reference_ligand_dir, "posre_LIG.itp")

        if ref_posre and ref_posre.exists():
            shutil.copy2(ref_posre, hybrid_dir / self.hybrid_posre_filename)

        # Write topology template
        self._write_hybrid_top_template(hybrid_dir / "hybrid.top")

    def _resolve_source_ligand_itp(self, ligand_dir: Optional[Path]) -> Optional[Path]:
        """Resolve the primary source ligand ITP from a PRISM ligand directory."""
        if ligand_dir is None:
            return None
        return resolve_ligand_artifact(ligand_dir, "LIG.itp")

    def _normalize_hybrid_itp(self, content: str, molecule_name: str) -> str:
        """
        Normalize hybrid ITP content.

        - Replace moleculetype name with molecule_name
        - Normalize atom lines to ensure consistent formatting
        """
        lines = []
        in_moleculetype = False
        in_atoms = False

        for line in content.splitlines():
            stripped = line.strip()

            if stripped.lower() == "[ moleculetype ]":
                in_moleculetype = True
                lines.append(line)
                continue

            if in_moleculetype and stripped and not stripped.startswith(";"):
                parts = stripped.split()
                if len(parts) >= 2:
                    lines.append(f"{molecule_name}  {parts[1]}")
                    in_moleculetype = False
                    continue

            if stripped.lower() == "[ atoms ]":
                in_atoms = True
                lines.append(line)
                continue

            if in_atoms and stripped.startswith("["):
                in_atoms = False

            if in_atoms and stripped and not stripped.startswith(";"):
                lines.append(self._normalize_hybrid_atom_line(line))
                continue

            lines.append(line)

        return "\n".join(lines) + "\n"

    def _normalize_hybrid_atom_line(self, line: str) -> str:
        """Normalize hybrid atom line formatting."""
        return line.rstrip()

    def _dedupe_moleculetype_sections(self, content: str) -> str:
        """Keep only the first ``[ moleculetype ]`` block in a hybrid ITP.

        Some historical hybrid ITPs have been observed to carry a duplicated
        ``[ moleculetype ]`` header/name block, which makes GROMACS report
        ``moleculetype HYB is redefined``. The valid hybrid topology must only
        contain a single such block before the bonded sections.
        """

        lines = content.splitlines()
        cleaned = []
        seen_moleculetype = False
        i = 0

        while i < len(lines):
            line = lines[i]
            stripped = line.strip().lower()

            if stripped == "[ moleculetype ]":
                if seen_moleculetype:
                    i += 1
                    while i < len(lines):
                        current = lines[i].strip()
                        if current.startswith("["):
                            break
                        i += 1
                    continue

                seen_moleculetype = True

            cleaned.append(line)
            i += 1

        return "\n".join(cleaned) + "\n"

    def _itp_needs_bonded_sections(self, content: str) -> bool:
        """Check if ITP file is missing bonded sections."""
        lower = content.lower()
        return "[ bonds ]" not in lower and "[ angles ]" not in lower and "[ dihedrals ]" not in lower

    def _collect_atomtypes(self, reference_ligand_dir: Path, mutant_ligand_dir: Optional[Path]) -> Dict[str, str]:
        """
        Collect atomtype definitions from ligand directories.

        Returns
        -------
        Dict[str, str]
            Mapping of atomtype name to full definition line
        """
        atomtypes = {}
        for ligand_dir in [reference_ligand_dir, mutant_ligand_dir]:
            if ligand_dir is None:
                continue

            atomtypes_file = resolve_ligand_artifact(ligand_dir, "atomtypes_LIG.itp")
            if atomtypes_file is None or not atomtypes_file.exists():
                continue

            for atomtype_name, line in self._parse_atomtypes_file(atomtypes_file).items():
                self._register_atomtype(atomtypes, atomtype_name, line, atomtypes_file)
        return atomtypes

    @staticmethod
    def _register_atomtype(table, name, line, path):
        # A GROMACS type name has one meaning throughout the entire topology.
        def signature(row):
            result = []
            for token in row.partition(";")[0].split()[1:]:
                try:
                    result.append(float(token))
                except ValueError:
                    result.append(token)
            return tuple(result)

        if name in table and signature(table[name]) != signature(line):
            raise ValueError(f"Conflicting ligand atom type {name!r} in {path}. Use distinct type names.")
        table.setdefault(name, line)

    def _parse_atomtypes_file(self, atomtypes_file: Path) -> Dict[str, str]:
        """Parse atomtypes ITP file."""
        atomtypes = {}
        in_section = False
        for line in atomtypes_file.read_text().splitlines():
            stripped = line.strip()
            if stripped.startswith("["):
                in_section = stripped.partition(";")[0].strip("[] ").lower() == "atomtypes"
                continue
            if not in_section or not stripped or stripped.startswith((";", "#")):
                continue
            self._register_atomtype(atomtypes, stripped.split()[0], stripped, atomtypes_file)
        return atomtypes

    def _parse_atom_types_from_itp(self, itp_path: str) -> Dict[int, str]:
        """
        Parse atom types from ligand ITP file.

        Returns
        -------
        Dict[int, str]
            Mapping of atom ID to atom type
        """
        atom_types = {}
        in_atoms = False
        for line in Path(itp_path).read_text().splitlines():
            stripped = line.strip()
            if stripped.lower() == "[ atoms ]":
                in_atoms = True
                continue
            if in_atoms and stripped.startswith("["):
                break
            if not in_atoms or not stripped or stripped.startswith(";"):
                continue
            parts = stripped.split()
            if len(parts) >= 2:
                try:
                    atom_id = int(parts[0])
                    atom_type = parts[1]
                    atom_types[atom_id] = atom_type
                except ValueError:
                    continue
        return atom_types

    def _build_cgenff_hybrid_bonded_itp(
        self,
        reference_ligand_dir: Path,
        mutant_ligand_dir: Optional[Path],
    ) -> str:
        """Merge ligand-specific CGenFF bonded supplements when present."""
        supplement_files = []
        for ligand_dir in filter(None, [reference_ligand_dir, mutant_ligand_dir]):
            candidate = resolve_ligand_artifact(ligand_dir, "cgenff_bonded_LIG.itp")
            if candidate is not None:
                supplement_files.append(candidate)

        if not supplement_files:
            return ""

        section_names = ("bondtypes", "pairtypes", "angletypes", "dihedraltypes")
        merged = {section: [] for section in section_names}
        seen = {section: set() for section in section_names}
        current_section = None

        for file_path in supplement_files:
            for raw_line in file_path.read_text().splitlines():
                stripped = raw_line.strip()
                if stripped.startswith("[") and stripped.endswith("]"):
                    current_section = stripped.strip("[] ").lower()
                    continue
                if current_section not in merged:
                    continue
                if not stripped or stripped.startswith(";"):
                    continue
                if raw_line not in seen[current_section]:
                    merged[current_section].append(raw_line.rstrip() + "\n")
                    seen[current_section].add(raw_line)

        parts = [
            "; Auto-generated hybrid CGenFF supplement\n",
            "; Merged from ligand-specific bonded supplement files.\n",
            "\n",
        ]
        wrote_any = False
        for section in section_names:
            lines = merged[section]
            if not lines:
                continue
            wrote_any = True
            parts.append(f"[ {section} ]\n")
            parts.extend(lines)
            parts.append("\n")
        return "".join(parts) if wrote_any else ""

    def _collect_cgenff_base_atomtypes(
        self,
        reference_ligand_dir: Path,
        mutant_ligand_dir: Optional[Path],
    ) -> set[str]:
        atomtypes = set()
        for ligand_dir in filter(None, [reference_ligand_dir, mutant_ligand_dir]):
            charmm_ff_dir = self._find_nearby_charmm_ff_dir(ligand_dir)

            if not charmm_ff_dir:
                continue

            for candidate in (
                charmm_ff_dir / "ffnonbonded.itp",
                charmm_ff_dir / "charmm36.itp",
            ):
                if not candidate.exists():
                    continue
                in_section = False
                for line in candidate.read_text().splitlines():
                    stripped = line.strip()
                    if stripped.lower() == "[ atomtypes ]":
                        in_section = True
                        continue
                    if in_section and stripped.startswith("["):
                        break
                    if not in_section or not stripped or stripped.startswith(";"):
                        continue
                    atomtypes.add(stripped.split()[0])
                break
        return atomtypes

    def _find_nearby_charmm_ff_dir(self, ligand_dir: Path) -> Optional[Path]:
        """Locate a CHARMM force-field directory near a ligand output directory."""

        def _ff_dir_from_topology(top_path: Path) -> Optional[Path]:
            for line in top_path.read_text(errors="ignore").splitlines():
                stripped = line.strip()
                if not stripped.startswith('#include "') or "forcefield.itp" not in stripped:
                    continue
                include_path = stripped.split('"', 2)[1]
                candidate = Path(include_path)
                if not candidate.is_absolute():
                    candidate = (top_path.parent / candidate).resolve()
                if candidate.exists():
                    ff_dir = candidate.parent
                    if any((ff_dir / name).exists() for name in ("ffnonbonded.itp", "charmm36.itp", "forcefield.itp")):
                        return ff_dir
            return None

        # 1. Direct ligand-local layouts.
        charmm_ff_dir = CGenFFAdapter.find_charmm_ff_dir(ligand_dir)
        if charmm_ff_dir:
            return charmm_ff_dir

        # 2. Nested layouts such as LIG.amb2gmx/charmm*.ff.
        for subdir_name in iter_known_ligand_output_subdirs():
            subdir = ligand_dir / subdir_name
            if not subdir.is_dir():
                continue
            charmm_ff_dir = CGenFFAdapter.find_charmm_ff_dir(subdir)
            if charmm_ff_dir:
                return charmm_ff_dir

        # 3. Nearby system build layouts. MMFF/SwissParam cases often keep the
        # force field under bound|unbound/repeat*/<ff>.ff rather than the ligand dir.
        search_roots = []
        seen_roots = set()
        for candidate in [ligand_dir, *ligand_dir.parents[:4]]:
            if candidate not in seen_roots:
                search_roots.append(candidate)
                seen_roots.add(candidate)
            for sibling_name in ("GMX_PROLIG_FEP", "GMX_PROLIG_MD", "bound", "unbound", "common"):
                sibling = candidate / sibling_name
                if sibling not in seen_roots:
                    search_roots.append(sibling)
                    seen_roots.add(sibling)

        for root in search_roots:
            if not root.exists() or not root.is_dir():
                continue
            for top_path in root.glob("**/topol.top"):
                ff_dir = _ff_dir_from_topology(top_path)
                if ff_dir:
                    return ff_dir
            for ff_dir in root.glob("**/*.ff"):
                if not ff_dir.is_dir():
                    continue
                for candidate in (ff_dir / "ffnonbonded.itp", ff_dir / "charmm36.itp"):
                    if candidate.exists():
                        return ff_dir

        # 4. Bundled PRISM CHARMM force fields used by fixture-style test cases.
        bundled_root = Path(__file__).resolve().parents[2] / "configs" / "forcefield"
        if bundled_root.exists():
            for ff_dir in bundled_root.glob("charmm*.ff"):
                if not ff_dir.is_dir():
                    continue
                for candidate in (ff_dir / "ffnonbonded.itp", ff_dir / "charmm36.itp", ff_dir / "forcefield.itp"):
                    if candidate.exists():
                        return ff_dir

        return None

    def _build_hybrid_atomtypes_itp(
        self,
        hybrid_itp_content: str,
        source_atomtypes: Dict[str, str],
        base_forcefield_atomtypes: Optional[set[str]] = None,
    ) -> str:
        """
        Build atomtypes ITP file for hybrid ligand.

        Extracts used atomtypes from hybrid ITP and generates definitions,
        including dummy atomtypes (DUM_*) with zero LJ parameters.
        """
        used_types = self._parse_used_atomtypes(hybrid_itp_content)
        base_forcefield_atomtypes = base_forcefield_atomtypes or set()
        lines = [
            "[ atomtypes ]",
            "; merged atomtypes for hybrid ligand",
        ]

        written = set()
        dummy_requests = set()

        # Collect real and dummy atomtypes.
        # Real atomtypes are written here so unbound leg (ligand-only, no protein FF)
        # can find them. Bound leg topology inlines them separately from PRISM build,
        # so duplication is avoided by grompp's deduplication (same values = no error).
        real_requests = set()
        for atomtype in used_types:
            if atomtype.startswith("DUM_"):
                dummy_requests.add(atomtype)
            else:
                real_requests.add(atomtype)

        # Write real atomtypes first
        for atomtype in sorted(real_requests):
            if atomtype in written:
                continue
            base_line = source_atomtypes.get(atomtype)
            if base_line and atomtype not in base_forcefield_atomtypes:
                # Atomtype not in base force field, write it
                lines.append(base_line)
                written.add(atomtype)
            elif base_line and atomtype in base_forcefield_atomtypes:
                # Atomtype IS in base force field, but we still need to write it if:
                # 1. source uses bond_type format (needed for ligand topology)
                # 2. base force field might use incompatible format (e.g., atnum)
                # Check if source_line uses bond_type format (2nd column is atomtype name, not atomic number)
                fields = base_line.strip().split()
                if len(fields) >= 2:
                    # bond_type format: name bonded_type mass charge ptype sigma epsilon
                    # atnum format: name atnum mass charge ptype sigma epsilon
                    # bonded_type is usually string > 3 chars, atnum is integer <= 118
                    bonded_type = fields[1]
                    # Heuristic: if 2nd field looks like an atomtype name (not atomic number), write it
                    # This handles RTF/CGenFF ligands that redefine force field types with bond_type format
                    try:
                        atnum = int(bonded_type)
                        # It's an atomic number, skip (use base force field definition)
                        pass
                    except ValueError:
                        # It's a bonded type name (string), write it to ensure ligand topology compatibility
                        lines.append(base_line)
                        written.add(atomtype)

        # Write dummy atomtypes
        for dummy_atomtype in sorted(dummy_requests):
            if dummy_atomtype in written:
                continue
            base_type = dummy_atomtype[4:]
            base_line = source_atomtypes.get(base_type)
            bond_type = base_type
            if base_line:
                bond_type = base_line.split()[1]
            lines.append(
                f"{dummy_atomtype:<8s} {bond_type:<8s} 0.00000 0.00000 A 0.00000e+00 0.00000e+00 ; dummy from {base_type}"
            )
            written.add(dummy_atomtype)

        # Check for missing atomtypes
        missing_non_dummy = sorted(
            atomtype
            for atomtype in used_types
            if not atomtype.startswith("DUM_")
            and atomtype not in source_atomtypes
            and atomtype not in base_forcefield_atomtypes
        )
        if missing_non_dummy:
            raise ValueError(f"Missing atomtype definitions for: {', '.join(missing_non_dummy)}")

        return "\n".join(lines) + "\n"

    def _extract_defaults_block(self, reference_ligand_dir: Path, mutant_ligand_dir: Optional[Path]) -> str:
        """
        Extract [ defaults ] block from ligand topologies.

        Falls back to inference if not found.
        """
        defaults_blocks = []
        for ligand_dir in [reference_ligand_dir, mutant_ligand_dir]:
            if ligand_dir is None:
                continue
            top_file = ligand_dir / "LIG.top"
            if not top_file.exists():
                continue
            block = self._parse_defaults_block(top_file.read_text())
            if block:
                defaults_blocks.append(block)

        if not defaults_blocks:
            return self._infer_defaults_block(reference_ligand_dir, mutant_ligand_dir)

        first = defaults_blocks[0]
        for block in defaults_blocks[1:]:
            if block != first:
                raise ValueError("Inconsistent [ defaults ] blocks between ligand topologies")
        return first

    def _infer_defaults_block(self, reference_ligand_dir: Path, mutant_ligand_dir: Optional[Path]) -> str:
        """Infer [ defaults ] block from atomtype naming conventions."""
        atomtypes = self._collect_atomtypes(reference_ligand_dir, mutant_ligand_dir)
        if atomtypes and all(name.startswith("opls_") or name.startswith("DUM_opls_") for name in atomtypes):
            return (
                "[ defaults ]\n"
                "; nbfunc        comb-rule       gen-pairs       fudgeLJ fudgeQQ\n"
                "1               3               yes             0.5     0.5\n"
            )
        return (
            "[ defaults ]\n"
            "; nbfunc        comb-rule       gen-pairs       fudgeLJ fudgeQQ\n"
            "1               2               yes             0.5     0.8333\n"
        )

    def _parse_defaults_block(self, top_content: str) -> str:
        """Parse [ defaults ] block from topology file."""
        lines = []
        in_section = False
        for line in top_content.splitlines():
            stripped = line.strip()
            if stripped.lower() == "[ defaults ]":
                in_section = True
                lines.append(line)
                continue
            if in_section:
                if stripped.startswith("[") or stripped.startswith("#include"):
                    break
                lines.append(line)
        return "\n".join(lines) + "\n" if lines else ""

    def _build_hybrid_gro(
        self,
        hybrid_itp_content: str,
        reference_gro: Path,
        mutant_gro: Optional[Path],
        reference_coords_file: Optional[Path] = None,
        mutant_coords_file: Optional[Path] = None,
        reference_itp: Optional[Path] = None,
        mutant_itp: Optional[Path] = None,
    ) -> str:
        """
        Build hybrid GRO file with coordinates from reference/mutant.

        Parameters
        ----------
        hybrid_itp_content : str
            Content of hybrid ITP file
        reference_gro : Path
            Reference ligand GRO file
        mutant_gro : Optional[Path]
            Mutant ligand GRO file (None for single-topology)

        Returns
        -------
        str
            Complete GRO file content
        """
        reference_coord_source = reference_coords_file if reference_coords_file else reference_gro
        mutant_coord_source = mutant_coords_file if mutant_coords_file else mutant_gro

        def coordinates(path, itp, state):
            if path and itp and path.suffix.lower() != ".gro":
                # Apply the same source-graph remap as used by the mapper.
                values = read_ligand_from_prism(str(itp), str(path), state=state)
                return self._coordinate_tables((v.index, v.name, v.coord) for v in values)
            return self._parse_gro_atoms(path)[:2]

        ref_coords, ref_coords_by_index = coordinates(reference_coord_source, reference_itp, "a")
        mut_coords, mut_coords_by_index = coordinates(mutant_coord_source, mutant_itp, "b")
        ref_type_index = self._build_unique_type_index_map(reference_itp)
        mut_type_index = self._build_unique_type_index_map(mutant_itp)
        ref_box = self._read_gro_box(reference_gro)
        hybrid_atoms, correspondence = self._parse_hybrid_atoms(hybrid_itp_content)

        if not hybrid_atoms:
            raise ValueError("No hybrid ligand atoms available for coordinate assignment")

        lines = [
            "Hybrid ligand structure",
            f"{len(hybrid_atoms):5d}",
        ]

        for idx, atom in enumerate(hybrid_atoms, start=1):
            x, y, z = self._resolve_hybrid_atom_coordinates(
                atom,
                ref_coords,
                mut_coords,
                correspondence,
                ref_coords_by_index,
                mut_coords_by_index,
                ref_type_index,
                mut_type_index,
            )
            lines.append(f"{1:5d}{self.molecule_name:<5s}{atom['name'][:5]:>5s}{idx:5d}{x:8.3f}{y:8.3f}{z:8.3f}")

        lines.append(self._normalize_box_line(ref_box))
        return "\n".join(lines) + "\n"

    def _read_gro_box(self, gro_path: Optional[Path]) -> Optional[str]:
        """Read the raw box line from a GRO file without coordinate-source fallbacks."""
        if gro_path is None or not gro_path.exists():
            return None
        lines = gro_path.read_text().splitlines()
        if len(lines) < 3:
            return None
        try:
            natoms = int(lines[1].strip())
        except ValueError:
            return None
        box_idx = 2 + natoms
        if box_idx >= len(lines):
            return None
        return lines[box_idx]

    def _build_unique_type_index_map(self, itp_path: Optional[Path]) -> Dict[str, int]:
        """Return atomtype -> source atom index for types that occur exactly once."""
        if itp_path is None or not itp_path.exists():
            return {}
        type_to_indices: Dict[str, list[int]] = {}
        in_atoms = False
        for line in itp_path.read_text().splitlines():
            stripped = line.strip()
            if stripped.lower() == "[ atoms ]":
                in_atoms = True
                continue
            if in_atoms and stripped.startswith("["):
                break
            if not in_atoms or not stripped or stripped.startswith(";"):
                continue
            parts = stripped.split()
            if len(parts) < 2:
                continue
            try:
                atom_index = int(parts[0])
            except ValueError:
                continue
            atom_type = parts[1]
            type_to_indices.setdefault(atom_type, []).append(atom_index)
        return {atom_type: indices[0] for atom_type, indices in type_to_indices.items() if len(indices) == 1}

    @staticmethod
    def _coordinate_tables(values):
        by_name, by_index = {}, {}
        for idx, name, xyz in values:
            row = dict(zip(("x", "y", "z"), map(float, xyz)))
            by_index[idx] = row
            by_name.setdefault(name, []).append(row)
        return by_name, by_index

    def _parse_gro_atoms(self, gro_path: Optional[Path]):
        """Read the requested file. A sibling structure may use a different atom order."""
        if gro_path is None:
            return {}, {}, None
        values, names, _ = _load_structure_coordinates(str(gro_path))
        is_gro = gro_path.suffix.lower() == ".gro"
        if is_gro:
            lines = gro_path.read_text().splitlines()
            label = {i: line[10:15].strip() for i, line in enumerate(lines[2:-1], 1)}
        else:
            by_id = {id(x): n for n, x in names.items()}
            label = {i: by_id.get(id(x), f"#{i}") for i, x in values.items()}
        by_name, by_index = self._coordinate_tables((i, label[i], xyz) for i, xyz in values.items())
        return by_name, by_index, lines[-1] if is_gro else None

    def _parse_hybrid_atoms(self, hybrid_itp_content: str) -> tuple[list[Dict[str, str]], Dict[str, str]]:
        """
        Parse [ atoms ] section from hybrid ITP.

        Also extracts FEbuilder correspondence comments.

        Returns
        -------
        tuple[list[Dict[str, str]], Dict[str, str]]
            (List of atom dictionaries, correspondence map)
            correspondence map: state A name -> state B name
        """
        atoms = []
        correspondence = {}
        in_atoms = False
        pending_correspondence = None
        pending_source_a_index = None
        pending_source_b_index = None

        for line in hybrid_itp_content.splitlines():
            stripped = line.strip()

            # Check for FEbuilder correspondence comment
            if stripped.startswith(";") and "name_b (state B):" in stripped:
                pending_correspondence = stripped.split("name_b (state B):", 1)[1].strip()
                continue
            if stripped.startswith(";") and "source_a_index:" in stripped:
                try:
                    pending_source_a_index = int(stripped.split("source_a_index:", 1)[1].strip())
                except ValueError:
                    pending_source_a_index = None
                continue
            if stripped.startswith(";") and "source_b_index:" in stripped:
                try:
                    pending_source_b_index = int(stripped.split("source_b_index:", 1)[1].strip())
                except ValueError:
                    pending_source_b_index = None
                continue

            if stripped.lower() == "[ atoms ]":
                in_atoms = True
                continue
            if in_atoms and stripped.startswith("["):
                break
            if not in_atoms or not stripped or stripped.startswith(";"):
                continue

            parts = stripped.split()
            if len(parts) < 5:
                continue

            atom_name = parts[4]
            atoms.append(
                {
                    "name": atom_name,
                    "type": parts[1],
                    "resname": parts[3],
                    "source_a_index": pending_source_a_index,
                    "source_b_index": pending_source_b_index,
                    "type_b": parts[8] if len(parts) >= 9 else None,
                }
            )

            # Record correspondence if available
            if pending_correspondence:
                correspondence[atom_name] = pending_correspondence
                pending_correspondence = None
            pending_source_a_index = None
            pending_source_b_index = None

        return atoms, correspondence

    def _resolve_hybrid_atom_coordinates(
        self,
        atom: Dict[str, str],
        ref_coords: Dict[str, list[Dict[str, float]]],
        mut_coords: Dict[str, list[Dict[str, float]]],
        correspondence: Dict[str, str],
        ref_coords_by_index: Optional[Dict[int, Dict[str, float]]] = None,
        mut_coords_by_index: Optional[Dict[int, Dict[str, float]]] = None,
        ref_type_index: Optional[Dict[str, int]] = None,
        mut_type_index: Optional[Dict[str, int]] = None,
        resolved_coords: list[tuple[float, float, float]] = None,
    ) -> tuple[float, float, float]:
        """Resolve real A atoms against A, and B-only atoms against B."""
        name = atom["name"]
        use_b = atom["type"].startswith("DUM_")
        side = "b" if use_b else "a"
        source = mut_coords if use_b else ref_coords
        indices = mut_coords_by_index if use_b else ref_coords_by_index
        types = mut_type_index if use_b else ref_type_index
        kind = atom.get("type_b") if use_b else atom["type"]
        index = atom.get(f"source_{side}_index")
        if index is None and types:
            index = types.get(kind)
        if index is not None:
            if not indices or index not in indices:
                raise ValueError(f"Missing coordinate for state {side.upper()} source atom {index} ({name})")
            coord = indices[index]
        else:
            # Legacy input without source comments may still have a unique name.
            key = correspondence.get(name, name) if use_b else name
            suffix = "B" if use_b else "A"
            if key not in source and key.endswith(suffix):
                key = key[:-1]
            if len(source.get(key, ())) != 1:
                raise ValueError(f"Missing or ambiguous coordinate for state {side.upper()} atom {name}")
            coord = source[key][0]
        return coord["x"], coord["y"], coord["z"]

    def _normalize_box_line(self, box_line: Optional[str]) -> str:
        """Normalize GRO box line."""
        if box_line is None:
            return "   5.00000   5.00000   5.00000"
        return box_line.strip()

    def _parse_used_atomtypes(self, hybrid_itp_content: str) -> set[str]:
        """
        Extract all atomtypes used in hybrid ITP [ atoms ] section.

        Returns
        -------
        set[str]
            Set of atomtype names
        """
        used_types = set()
        in_atoms = False

        for line in hybrid_itp_content.splitlines():
            stripped = line.strip()
            if stripped.lower() == "[ atoms ]":
                in_atoms = True
                continue
            if in_atoms and stripped.startswith("["):
                break
            if not in_atoms or not stripped or stripped.startswith(";"):
                continue

            parts = stripped.split()
            if len(parts) >= 2:
                used_types.add(parts[1])  # typeA
            if len(parts) >= 9:
                used_types.add(parts[8])  # typeB (dual-topology)

        return used_types

    def _looks_like_float(self, value: str) -> bool:
        """Check if string looks like a float."""
        try:
            float(value)
            return True
        except ValueError:
            return False

    def _write_hybrid_top_template(self, output_path: Path) -> None:
        """Write hybrid topology template file."""
        content = f"""
; Hybrid ligand topology template
; This file is for reference only - actual topology is built by PRISM

#include "{self.hybrid_forcefield_filename}"
#include "{self.hybrid_itp_filename}"

[ system ]
Hybrid ligand

[ molecules ]
{self.molecule_name}  1
"""
        output_path.write_text(content.lstrip())

    def _gro_to_pdb(self, gro_file: Path) -> str:
        """
        Convert GRO file to PDB format.

        Simple conversion for visualization purposes.
        """
        lines = gro_file.read_text().splitlines()
        pdb_lines = ["REMARK   Generated from LIG.gro for PRISM-FEP scaffold"]
        atom_lines = lines[2:-1]

        for serial, line in enumerate(atom_lines, start=1):
            if len(line) < 44:
                continue
            resnum = int(line[:5].strip())
            resname = line[5:10].strip() or "LIG"
            atom_name = line[10:15].strip() or f"A{serial}"
            x, y, z = nm_xyz_to_angstrom(
                float(line[20:28].strip()),
                float(line[28:36].strip()),
                float(line[36:44].strip()),
            )
            element = "".join([c for c in atom_name if c.isalpha()])[:1].upper() or "C"
            pdb_lines.append(
                f"HETATM{serial:5d} {atom_name:>4s} {resname:>3s} A{resnum:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}"
            )

        pdb_lines.append("END")
        return "\n".join(pdb_lines) + "\n"
