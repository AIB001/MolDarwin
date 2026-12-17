#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FEP leg directory writer and topology manager.

This module handles writing bound/unbound leg directories, copying PRISM systems,
modifying topologies, and managing coordinate files.
"""

from collections import Counter
from decimal import Decimal, InvalidOperation
import math
import os
import re
import shutil
import subprocess
from pathlib import Path


class LegWriter:
    """
    Writer for FEP leg directories (bound/unbound).

    Handles copying PRISM-built systems, replacing ligands with hybrid ligands,
    modifying topologies, and generating position restraints.
    """

    def __init__(self, output_dir: Path, molecule_name: str = "HYB"):
        """
        Initialize leg writer.

        Parameters
        ----------
        output_dir : Path
            Root output directory for FEP scaffold
        molecule_name : str
            Hybrid molecule name (default: "HYB")
        """
        self.output_dir = output_dir
        self.molecule_name = molecule_name

    def copy_prism_system_to_leg(self, prism_system_dir: Path, leg_dir: Path, leg_name: str) -> None:
        """
        Copy files from PRISM-built system to FEP leg directory.

        Parameters
        ----------
        prism_system_dir : Path
            Path to GMX_PROLIG_MD directory from PRISM
        leg_dir : Path
            Target FEP leg directory (bound or unbound)
        leg_name : str
            "bound" or "unbound"
        """
        print(f"\n{'='*70}")
        print(f"Copying {leg_name} leg from PRISM system")
        print(f"{'='*70}")

        # Check source files exist
        solv_ions_gro = prism_system_dir / "solv_ions.gro"
        topol_top = prism_system_dir / "topol.top"

        if not solv_ions_gro.exists():
            raise FileNotFoundError(f"solv_ions.gro not found in {prism_system_dir}")
        if not topol_top.exists():
            raise FileNotFoundError(f"topol.top not found in {prism_system_dir}")

        # Check if hybrid GRO exists
        hybrid_gro = self.output_dir / "common" / "hybrid" / "hybrid.gro"
        if hybrid_gro.exists():
            # Replace ligand atoms with hybrid ligand atoms
            self.replace_ligand_with_hybrid(solv_ions_gro, leg_dir / "input" / "conf.gro", hybrid_gro)
            print(f"  ✓ Replaced ligand with hybrid ligand → {leg_name}/input/conf.gro")
        else:
            # Copy coordinate file as-is
            shutil.copy2(solv_ions_gro, leg_dir / "input" / "conf.gro")
            print(f"  ✓ Copied solv_ions.gro → {leg_name}/input/conf.gro")

        # Copy all topology ITP files (chain topologies, posre files, etc.)
        self.copy_topology_itp_files(prism_system_dir, leg_dir)
        from prism.zinc import RECEIPT

        if leg_name == "bound" and (prism_system_dir / RECEIPT).is_file():
            shutil.copy2(prism_system_dir / RECEIPT, leg_dir / RECEIPT)

        # Copy and modify topology to use hybrid ligand
        self.copy_and_modify_topology(topol_top, leg_dir / "topol.top")

        if leg_name == "unbound":
            # Establish the pre-pruning count even for four- or five-site water.
            self.sync_unbound_molecules_with_conf(leg_dir / "topol.top", leg_dir / "input" / "conf.gro")

        if hybrid_gro.exists():
            removed_sol = self.prune_overlapping_solvent(leg_dir / "input" / "conf.gro", leg_dir / "topol.top")
            if removed_sol:
                print(f"  ✓ Removed {removed_sol} overlapping SOL molecules after hybrid replacement")

        # Compensate for an integral ligand charge change using bulk salt.
        coion_info = self.apply_alchemical_coion(leg_dir, leg_name)
        if coion_info is not None:
            print(
                f"  ✓ Applied alchemical co-ion {coion_info['coion_name']} x{coion_info['count']} "
                f"(Δq_lig={coion_info['ligand_delta_q']:+.2f}, dist={coion_info['min_distance_to_ligand_nm']:.2f} nm)"
            )

        print(f"  ✓ Copied and modified topol.top → {leg_name}/topol.top")

        # Generate position restraint file for protein
        self.generate_posre_file(leg_dir, leg_name)

        print(f"  ✓ {leg_name.capitalize()} leg system ready")
        print(f"{'='*70}\n")

    def copy_topology_itp_files(self, source_dir: Path, target_dir: Path) -> None:
        """
        Copy all topology ITP files from source to target directory.

        This includes chain topology files (topol_Protein_*.itp) and
        position restraint files (posre_*.itp) that are referenced by topol.top.

        Preserve project-local force fields referenced by this topology.
        Installed force fields continue to use the GROMACS search path.

        Parameters
        ----------
        source_dir : Path
            Source directory (GMX_PROLIG_MD)
        target_dir : Path
            Target directory (bound/unbound leg)
        """
        from prism.forcefield_snapshot import stage_leg_forcefields

        if (source_dir / "topol.top").is_file():
            stage_leg_forcefields(source_dir, target_dir)
        # Primary FEP ligand ITPs (LIG or LIG_1) will be replaced with hybrid versions;
        # preserve any additional cofactor ITPs (LIG_2, LIG_3, ...).
        _lig_itps = {
            "LIG.itp", "posre_LIG.itp", "atomtypes_LIG.itp", "defaults_LIG.itp",
            "LIG_1.itp", "posre_LIG_1.itp", "atomtypes_LIG_1.itp", "defaults_LIG_1.itp",
        }
        copied_count = 0
        for itp_file in source_dir.glob("*.itp"):
            if itp_file.name not in _lig_itps:
                shutil.copy2(itp_file, target_dir / itp_file.name)
                copied_count += 1
        if copied_count:
            print(f"  ✓ Copied {copied_count} topology ITP files")

    def generate_posre_file(self, leg_dir: Path, leg_name: str) -> None:
        """
        Generate position restraint file for protein atoms.

        For bound leg: extracts protein atoms from GRO, generates restraints with molecule-relative indices.
        For unbound leg: creates empty posre.itp to satisfy topology include.

        Parameters
        ----------
        leg_dir : Path
            FEP leg directory (bound or unbound)
        leg_name : str
            "bound" or "unbound"
        """
        posre_file = leg_dir / "posre.itp"
        conf_gro = leg_dir / "input" / "conf.gro"

        if not conf_gro.exists():
            print(f"  ⚠ Warning: {conf_gro} not found, skipping posre.itp generation")
            return

        # For unbound leg, create empty posre.itp
        if leg_name != "bound":
            with open(posre_file, "w") as f:
                f.write("; Position restraint file (empty for unbound leg)\n")
                f.write("[ position_restraints ]\n")
                f.write("; Empty - no position restraints for unbound leg\n")
            print(f"  ✓ Created empty posre.itp for {leg_name} leg")
            return

        # For bound leg: extract protein atoms manually from GRO, then generate posre
        try:
            protein_gro = leg_dir / "protein_only.gro"

            # Read conf.gro and extract protein atoms (skip hybrid ligand)
            lines = conf_gro.read_text().splitlines()
            if len(lines) < 3:
                raise ValueError("Invalid GRO file format")

            title = lines[0]
            n_atoms = int(lines[1].strip())
            atom_lines = lines[2 : 2 + n_atoms]
            box_line = lines[2 + n_atoms] if len(lines) > 2 + n_atoms else "   10.00000   10.00000   10.00000"

            # Filter protein atoms (residue name not HYB/LIG/SOL/ions)
            protein_atoms = []
            for line in atom_lines:
                if len(line) < 20:
                    continue
                resname = line[5:10].strip()
                if (
                    resname not in ["HYB", "LIG", "SOL", "HOH", "NA", "CL", "K", "MG", "CA", "ALCH_NA", "ALCH_CL", "ACNA", "ACCL"]
                    and not resname.startswith("LIG_")
                ):
                    protein_atoms.append(line)

            if not protein_atoms:
                print(f"  ⚠ Warning: No protein atoms found in {conf_gro}")
                # Create empty posre
                with open(posre_file, "w") as f:
                    f.write("; Position restraint file (no protein found)\n")
                    f.write("[ position_restraints ]\n")
                return

            # Write protein-only GRO
            with open(protein_gro, "w") as f:
                f.write(f"{title} (protein only)\n")
                f.write(f"{len(protein_atoms)}\n")
                for line in protein_atoms:
                    f.write(line + "\n")
                f.write(box_line + "\n")

            # Generate posre from protein-only GRO (indices will be 1-based within protein)
            cmd_genrestr = [
                "gmx",
                "genrestr",
                "-f",
                str(protein_gro),
                "-o",
                str(posre_file),
                "-fc",
                "1000",
                "1000",
                "1000",
            ]
            subprocess.run(cmd_genrestr, input="0\n", text=True, capture_output=True, check=True, timeout=30)

            # Clean up temporary file
            if protein_gro.exists():
                protein_gro.unlink()

            print(f"  ✓ Generated posre.itp for {leg_name} leg (protein restraints)")

        except subprocess.CalledProcessError as e:
            print(f"  ⚠ Warning: Failed to generate posre.itp: {e}")
            # Create empty file to avoid topology errors
            with open(posre_file, "w") as f:
                f.write("; Position restraint file (fallback)\n")
                f.write("[ position_restraints ]\n")
                f.write("; Failed to generate - empty restraints\n")
        except Exception as e:
            print(f"  ⚠ Warning: Error generating posre.itp: {e}")

    def replace_ligand_with_hybrid(self, source_gro: Path, target_gro: Path, hybrid_gro: Path) -> None:
        """
        Replace ligand atoms in coordinate file with hybrid ligand atoms.

        Parameters
        ----------
        source_gro : Path
            Source GRO file (solv_ions.gro)
        target_gro : Path
            Target GRO file to write
        hybrid_gro : Path
            Hybrid ligand GRO file
        """
        source = source_gro.read_text().splitlines()
        hybrid = hybrid_gro.read_text().splitlines()
        for file, lines in ((source_gro, source), (hybrid_gro, hybrid)):
            if len(lines) < 4 or int(lines[1]) != len(lines) - 3:
                raise ValueError(f"Invalid GRO atom count in {file}")

        # Keep cofactors (LIG_2 etc.) intact. Only one contiguous primary ligand is valid.
        ligand_names = {"LIG", "LIG_1", self.molecule_name}
        indices = [i for i, row in enumerate(source[2:-1], 2) if row[5:10].strip() in ligand_names]
        if not indices:
            raise ValueError(f"No primary ligand in {source_gro}")
        start, end = indices[0], indices[-1]
        if end - start + 1 != len(indices) or len({source[i][:10] for i in indices}) != 1:
            raise ValueError(f"Ambiguous primary ligand in {source_gro}")

        atoms = hybrid[2:-1]
        shift = self._compute_ligand_shift(source, start, end, atoms, hybrid_gro.with_suffix(".itp"))
        residue = int(source[start][:5])
        first = int(source[start][15:20])
        result = source[:start]
        for i, row in enumerate(atoms):
            # Keep the whole ligand in the receptor image. Independent x/y/z wrapping
            # is not a lattice translation in a triclinic or dodecahedral cell.
            xyz = [value + delta for value, delta in zip(self._gro_xyz(row), shift)]
            result.append(
                f"{residue:5d}{self.molecule_name:<5s}{row[10:15]}{(first+i)%100000:5d}"
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
            )
        result.extend(source[end + 1:])
        result[1] = str(len(result) - 3)
        target_gro.write_text("\n".join(result) + "\n")

    @staticmethod
    def _gro_xyz(row: str) -> tuple[float, ...]:
        xyz = tuple(float(row[i:i + 8]) for i in (20, 28, 36))
        if not all(map(math.isfinite, xyz)):
            raise ValueError("Non-finite GRO coordinate in ligand")
        return xyz

    @staticmethod
    def _state_a_pairs(itp: Path, hybrid_atoms: list[str]) -> list[tuple[int, int]]:
        """Return zero-based (source, hybrid) offsets, excluding state-A dummies."""
        if not itp.is_file():
            return []
        pairs = []
        in_atoms = False
        source = None
        count = real = 0
        for line in itp.read_text().splitlines():
            body, _, comment = line.partition(";")
            body = body.strip()
            if body.startswith("["):
                if in_atoms:
                    break
                in_atoms = body.strip("[] ").lower() == "atoms"
                continue
            if not in_atoms or body.startswith("#"):
                continue
            if not body:
                if comment.strip().startswith("source_a_index:"):
                    if source is not None:
                        raise ValueError("Duplicate source_a_index annotation")
                    source = int(comment.split(":", 1)[1])
                continue
            fields = body.split()
            count += 1
            if int(fields[0]) != count or count > len(hybrid_atoms):
                raise ValueError("Hybrid topology and GRO atom order disagree")
            if fields[1].startswith("DUM_"):
                if source is not None:
                    raise ValueError("Unexpected source_a_index on a state-A dummy")
            else:
                real += 1
                if source is not None:
                    pairs.append((source - 1, count - 1))
            source = None
        if count != len(hybrid_atoms) or source is not None or (pairs and len(pairs) != real):
            raise ValueError("Incomplete hybrid topology or source_a_index mapping")
        return pairs

    def _compute_ligand_shift(
        self,
        source_lines: list,
        ligand_start: int,
        ligand_end: int,
        hybrid_atoms: list,
        hybrid_itp: Path | None = None,
    ) -> tuple:
        """Recover the rigid editconf translation from explicit source-A correspondence."""
        source = source_lines[ligand_start:ligand_end + 1]
        src_names = [line[10:15].strip() for line in source]
        hyb_names = [line[10:15].strip() for line in hybrid_atoms]
        if source[0][5:10].strip() == self.molecule_name:
            if src_names != hyb_names:
                raise ValueError("Staged hybrid atom order disagrees with hybrid.gro")
            pairs = [(i, i) for i in range(len(source))]
        else:
            itp = hybrid_itp or self.output_dir / "common" / "hybrid" / "hybrid.itp"
            pairs = self._state_a_pairs(itp, hybrid_atoms)
            if pairs:
                if sorted(i for i, _ in pairs) != list(range(len(source))):
                    raise ValueError("source_a_index must cover each primary ligand atom exactly once")
            else:
                # Legacy hybrids without annotations may use unambiguous common names.
                # Never collapse OpenFF's repeated C, H, N, O into one arbitrary pair.
                src_count, hyb_count = Counter(src_names), Counter(hyb_names)
                pairs = [(i, hyb_names.index(name)) for i, name in enumerate(src_names)
                         if name and src_count[name] == hyb_count[name] == 1]
                if len(pairs) < min(2, len(source)):
                    raise ValueError("Cannot verify ligand translation without a source_a_index mapping")

        offsets = [
            tuple(a - b for a, b in zip(self._gro_xyz(source[i]), self._gro_xyz(hybrid_atoms[j])))
            for i, j in pairs
        ]
        shift = tuple(sum(axis) / len(offsets) for axis in zip(*offsets))
        # Coordinates are rounded to 0.001 nm in both GRO files.
        error = max(math.dist(offset, shift) for offset in offsets)
        if error > 0.003:
            raise ValueError(f"Inconsistent hybrid ligand translation (max residual {error:.5f} nm)")
        print(f"  Ligand coord shift: ({shift[0]:+.3f}, {shift[1]:+.3f}, {shift[2]:+.3f}) nm "
              f"[{len(pairs)} matched atoms, max residual {error:.5f} nm]")
        return shift

    def prune_overlapping_solvent(self, conf_gro: Path, topol_top: Path, clash_cutoff_nm: float = 0.23) -> int:
        """Prune oxygen clashes with active state-A heavy atoms in nm."""
        from prism.fep_solvent import coordinates, oxygen_clashes, water_blocks
        from prism.gromacs_topology import records

        title, parsed, box_line = coordinates(conf_gro)
        hybrid = [a for a in parsed if a["resname"] == self.molecule_name]
        if not hybrid:
            return 0
        # Dummy and real sites may share atom names. Use the ordered atom
        # table so a dummy cannot suppress a real atom with the same name.
        itp = self.output_dir / "common" / "hybrid" / "hybrid.itp"
        if itp.is_file():
            atoms = [row for _, section, row in records(itp) if section == "atoms"]
            if len(hybrid) != len(atoms):
                raise ValueError("Hybrid atom count mismatch during water placement")
            heavy = []
            for i, (atom, row) in enumerate(zip(hybrid, atoms), 1):
                if int(row[0]) != i or row[4] != atom["atomname"]:
                    raise ValueError(f"Hybrid GRO/ITP name or index mismatch at atom {i}")
                if not row[1].upper().startswith("DUM") and float(row[7]) > 3:
                    heavy.append(atom)
        else:
            heavy = [a for a in hybrid if not a["atomname"].lstrip("0123456789").startswith("H")]
        if not heavy:
            raise ValueError("No active state-A heavy atoms for water placement")

        removed = set()
        losses = Counter()
        for block, indices in water_blocks(parsed, topol_top):
            # Water hydrogens can form short, favorable contacts and can be
            # reoriented by pdb2gmx. Only the oxygen defines the clash.
            if oxygen_clashes(parsed[indices[0]], heavy, box_line, clash_cutoff_nm):
                removed.update(indices)
                losses[block] += 1
        if not removed:
            return 0
        kept = [atom["line"] for i, atom in enumerate(parsed) if i not in removed]
        count = sum(losses.values())
        self._decrement_molecule_blocks(topol_top, "SOL", losses, count)
        conf_gro.write_text("\n".join([title, str(len(kept)), *kept, box_line]) + "\n")
        return count

    def _decrement_molecule_blocks(
        self,
        topol_top: Path,
        molecule_name: str,
        removed_per_block: dict[int, int],
        total_removed: int,
    ) -> None:
        """Update the exact molecule blocks affected by coordinate changes."""
        from prism.fep_solvent import update_counts

        update_counts(topol_top, molecule_name, removed_per_block, total_removed)

    def _decrement_molecule_count(self, topol_top: Path, molecule_name: str, removed_count: int) -> None:
        """Decrease a `[ molecules ]` entry after deleting solvent molecules."""
        self._decrement_molecule_blocks(topol_top, molecule_name, {}, removed_count)

    @staticmethod
    def _atomtype_rows(path: Path, stack: tuple[Path, ...] = ()):
        """Read atom types from PRISM's local force-field include tree."""
        path = path.resolve()
        if path in stack:
            raise ValueError(f"Cyclic atomtype include in {path}")
        section = ""
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            text = line.partition(";")[0].strip()
            if not text:
                continue
            include = re.fullmatch(r'#\s*include\s+["<]([^">]+)[">]', text)
            if include:
                yield from LegWriter._atomtype_rows(path.parent / include[1], stack + (path,))
            elif text.startswith("["):
                section = text.strip("[] ").lower()
            elif section == "atomtypes" and not text.startswith("#"):
                parts = text.split()
                # The optional bonded type and atomic number precede the five fixed fields.
                # Compare every field, allowing only equivalent decimal spellings.
                try:
                    if not 6 <= len(parts) <= 8:
                        raise ValueError
                    numeric = tuple(Decimal(parts[i]) for i in (-5, -4, -2, -1))
                    if not all(value.is_finite() for value in numeric):
                        raise ValueError
                except (ValueError, InvalidOperation) as exc:
                    raise ValueError(f"Invalid atomtype at {path}:{lineno}: {text}") from exc
                signature = (tuple(parts[1:-5]), parts[-3], numeric)
                yield parts[0], signature, line.rstrip(), f"{path}:{lineno}"

    def copy_and_modify_topology(self, source_top: Path, target_top: Path) -> None:
        """
        Copy topology file and modify to use hybrid ligand.

        Replaces ligand ITP include with hybrid ligand ITP and renames LIG to HYB in molecules section.
        Also adds hybrid atomtypes includes for unbound leg.
        """
        content = source_top.read_text()
        hybrid_prefix = self._hybrid_include_prefix(target_top.parent)
        hybrid_include = f'#include "{hybrid_prefix}/hybrid.itp"'
        hybrid_ff_include = f'#include "{hybrid_prefix}/ff_hybrid.itp"'

        # Check if we need to add hybrid atomtypes (for unbound leg)
        hybrid_ff_path = self.output_dir / "common" / "hybrid" / "ff_hybrid.itp"
        needs_hybrid_ff = hybrid_ff_path.exists()
        self._repair_hybrid_forcefield_include(hybrid_ff_path)

        # Stage any additional non-perturbed cofactor ITPs (e.g. LIG.amb2gmx_2/LIG.itp)
        # into target_top.parent before _build/ cleanup removes them, and collect unique
        # cofactor atomtypes that are not already defined in ff_hybrid.itp.
        existing_atomtypes = {}
        cofactor_atomtype_lines: list[str] = []
        cofactor_idx = 0

        def _register_types(path: Path, *, cofactor: bool) -> None:
            for name, signature, line, origin in self._atomtype_rows(path):
                if name in existing_atomtypes:
                    previous, location = existing_atomtypes[name]
                    if signature != previous:
                        raise ValueError(f"Conflicting atomtype {name!r} in {location} and {origin}")
                    continue
                existing_atomtypes[name] = (signature, origin)
                if cofactor:
                    cofactor_atomtype_lines.append(line)

        def _rewrite_lig_include(match: re.Match[str]) -> str:
            nonlocal cofactor_idx
            inc_rel = match.group(1).replace("\\", "/")
            if not re.search(r"_(?:[2-9]|\d{2,})(?:/LIG\.itp|\.itp)$", inc_rel):
                return hybrid_include
            if cofactor_idx == 0 and needs_hybrid_ff:
                _register_types(hybrid_ff_path, cofactor=False)
            cofactor_idx += 1
            src_itp = (source_top.parent / inc_rel).resolve()
            if not src_itp.is_file():
                raise FileNotFoundError(f"Missing cofactor topology: {src_itp}")
            src_at = src_itp.with_name(f"atomtypes_{src_itp.name}")
            if not src_at.is_file():
                raise FileNotFoundError(f"Missing cofactor atomtypes: {src_at}")
            _register_types(src_at, cofactor=True)
            dst_name = f"cofactor_{cofactor_idx + 1}.itp"
            itp_text = src_itp.read_text(encoding="utf-8")
            src_posre = src_itp.with_name(f"posre_{src_itp.name}")
            if src_posre.name in itp_text:
                posre_dst_name = f"posre_cofactor_{cofactor_idx + 1}.itp"
                shutil.copy2(src_posre, target_top.parent / posre_dst_name)
                itp_text = itp_text.replace(src_posre.name, posre_dst_name)
            (target_top.parent / dst_name).write_text(itp_text, encoding="utf-8")
            return f'#include "{dst_name}"'

        # Replace primary ligand ITP include with hybrid ligand while preserving cofactor ITPs
        content = re.sub(
            r'(?m)^[ \t]*#\s*include\s+"((?:[^"\n]*[/\\])?LIG(?:_\d+)?\.itp)"',
            _rewrite_lig_include,
            content,
        )
        if cofactor_atomtype_lines:
            cof_at_path = target_top.parent / "cofactor_atomtypes.itp"
            cof_at_path.write_text(
                "; Non-perturbed cofactor atomtypes (deduplicated against ff_hybrid.itp)\n"
                "[ atomtypes ]\n"
                + "\n".join(cofactor_atomtype_lines)
                + "\n",
                encoding="utf-8",
            )
            cof_at_include = '#include "cofactor_atomtypes.itp"'
            if cof_at_include not in content:
                lines = content.splitlines()
                for i, line in enumerate(lines):
                    if hybrid_ff_include in line or "forcefield.itp" in line or "force_field.itp" in line:
                        lines.insert(i + 1, cof_at_include)
                        break
                content = "\n".join(lines) + "\n"

        # Deduplicate hybrid.itp includes (can happen if source topology was already modified)
        if content.count(hybrid_include) > 1:
            lines = content.splitlines()
            seen = False
            deduped = []
            for line in lines:
                if line.strip() == hybrid_include:
                    if not seen:
                        deduped.append(line)
                        seen = True
                else:
                    deduped.append(line)
            content = "\n".join(deduped) + "\n"

        # Add hybrid force field include if needed (after forcefield.itp)
        # Note: Must be after forcefield.itp to ensure [ defaults ] comes before [ atomtypes ]
        if needs_hybrid_ff and hybrid_ff_include not in content:
            # Find forcefield.itp include and insert after it
            lines = content.splitlines()
            for i, line in enumerate(lines):
                if "forcefield.itp" in line or "force_field.itp" in line:
                    # Insert after this line
                    lines.insert(i + 1, hybrid_ff_include)
                    break
            content = "\n".join(lines) + "\n"

        # Strip the ligand-specific [ atomtypes ] block that PRISM inserts for the
        # original ligand. The hybrid package already contributes a merged atomtype
        # include, so keeping both definitions triggers duplicate-atomtype warnings
        # in the bound leg grompp check.
        content = self._remove_top_level_atomtypes_block(content)

        # Ensure the hybrid topology include still exists after topology cleanup.
        if hybrid_include not in content:
            lines = content.splitlines()
            insert_idx = -1
            for i, line in enumerate(lines):
                if line.strip() == hybrid_ff_include:
                    insert_idx = i + 1
                    break
            if insert_idx == -1:
                for i, line in enumerate(lines):
                    if "forcefield.itp" in line or "force_field.itp" in line:
                        insert_idx = i + 1
                        break
            if insert_idx != -1:
                lines.insert(insert_idx, hybrid_include)
                content = "\n".join(lines) + "\n"

        # Some protein+ligand source topologies inline a ligand moleculetype name
        # immediately before the protein moleculetype entry. Once the hybrid ligand
        # is provided via `hybrid.itp`, keeping that stray HYB/LIG entry causes
        # `moleculetype ... is redefined` in grompp.
        content = self._remove_redundant_ligand_moleculetype_entries(content)

        content = self._replace_ligands_in_molecules_section(content)

        # Add posre.itp include if not present
        if "#ifdef POSRES" not in content:
            # Find [ moleculetype ] section for protein
            lines = content.splitlines()
            in_protein_moleculetype = False
            insert_idx = -1

            for i, line in enumerate(lines):
                if "[ moleculetype ]" in line.lower():
                    in_protein_moleculetype = True
                elif in_protein_moleculetype and "[ atoms ]" in line.lower():
                    # Insert before [ atoms ]
                    insert_idx = i
                    break

            if insert_idx > 0:
                posre_block = [
                    "",
                    "; Include Position restraint file",
                    "#ifdef POSRES",
                    '#include "posre.itp"',
                    "#endif",
                    "",
                ]
                for j, posre_line in enumerate(posre_block):
                    lines.insert(insert_idx + j, posre_line)
                content = "\n".join(lines) + "\n"

        target_top.write_text(content)

    def _repair_hybrid_forcefield_include(self, hybrid_ff_path: Path) -> None:
        """Backfill stale ff_hybrid.itp files that forgot the CGenFF bonded supplement include."""
        if not hybrid_ff_path.exists():
            return
        supplement = hybrid_ff_path.with_name("cgenff_bonded_hybrid.itp")
        if not supplement.exists():
            return
        content = hybrid_ff_path.read_text()
        include_line = '#include "cgenff_bonded_hybrid.itp"'
        if include_line in content:
            return
        lines = [line for line in content.splitlines() if line.strip()]
        if not lines:
            lines = ['#include "atomtypes_hybrid.itp"']
        lines.append(include_line)
        hybrid_ff_path.write_text("\n".join(lines) + "\n")

    def _remove_redundant_ligand_moleculetype_entries(self, content: str) -> str:
        """Drop stray HYB/LIG names embedded in a protein `[ moleculetype ]` section."""
        lines = content.splitlines()
        cleaned = []
        i = 0

        while i < len(lines):
            line = lines[i]
            cleaned.append(line)

            if line.strip().lower() != "[ moleculetype ]":
                i += 1
                continue

            i += 1
            section_lines = []
            while i < len(lines):
                current = lines[i]
                stripped = current.strip()
                if stripped.startswith("[") and stripped.lower() != "[ moleculetype ]":
                    break
                section_lines.append(current)
                i += 1

            entry_lines = []
            for offset, section_line in enumerate(section_lines):
                stripped = section_line.strip()
                if not stripped or stripped.startswith(";"):
                    continue
                parts = stripped.split()
                if len(parts) >= 2:
                    entry_lines.append((offset, parts[0]))

            remove_offsets = set()
            if len(entry_lines) > 1:
                non_ligand_entries = [name for _, name in entry_lines if name not in {self.molecule_name, "LIG"}]
                if non_ligand_entries:
                    remove_offsets = {offset for offset, name in entry_lines if name in {self.molecule_name, "LIG"}}

            for offset, section_line in enumerate(section_lines):
                if offset not in remove_offsets:
                    cleaned.append(section_line)

        return "\n".join(cleaned).rstrip() + "\n"

    def _remove_top_level_atomtypes_block(self, content: str) -> str:
        """Remove a standalone top-level [ atomtypes ] block from a copied topology."""
        lines = content.splitlines()
        cleaned = []
        in_atomtypes = False

        for line in lines:
            stripped = line.strip().lower()
            if stripped == "[ atomtypes ]":
                in_atomtypes = True
                continue
            if in_atomtypes and (
                stripped.startswith("#include") or (stripped.startswith("[") and stripped != "[ atomtypes ]")
            ):
                in_atomtypes = False
                cleaned.append(line)
                continue
            if in_atomtypes:
                continue
            cleaned.append(line)

        return "\n".join(cleaned).rstrip() + "\n"

    def _replace_ligands_in_molecules_section(self, content: str) -> str:
        """Replace LIG* entries with a single hybrid ligand entry inside [ molecules ]."""
        lines = content.splitlines()
        molecules_idx = -1
        section_end = len(lines)

        for i, line in enumerate(lines):
            if line.strip().lower() == "[ molecules ]":
                molecules_idx = i
                break

        if molecules_idx == -1:
            return content

        for i in range(molecules_idx + 1, len(lines)):
            stripped = lines[i].strip()
            if stripped.startswith("[") and stripped.lower() != "[ molecules ]":
                section_end = i
                break

        section_lines = lines[molecules_idx + 1 : section_end]
        filtered_section = []
        ligand_count = 0
        inserted_hybrid = False

        for line in section_lines:
            stripped = line.strip()
            if not stripped or stripped.startswith(";"):
                filtered_section.append(line)
                continue

            if re.match(r"^\s*LIG(?:_1)?\s+\d+", line):
                ligand_count += 1
                if not inserted_hybrid:
                    parts = stripped.split()
                    count = parts[1] if len(parts) > 1 else "1"
                    filtered_section.append(f"{self.molecule_name:<8} {count}")
                    inserted_hybrid = True
                continue

            filtered_section.append(line)

        if ligand_count > 0 and not inserted_hybrid:
            filtered_section.append(f"{self.molecule_name:<8} 1")

        rebuilt = lines[: molecules_idx + 1] + filtered_section + lines[section_end:]
        return "\n".join(rebuilt).rstrip() + "\n"

    def _hybrid_include_prefix(self, leg_dir: Path) -> str:
        """Return the relative include path from a leg directory to common/hybrid."""
        relative = os.path.relpath(self.output_dir / "common" / "hybrid", leg_dir)
        return relative.replace("\\", "/")

    def sync_unbound_molecules_with_conf(self, topol_path: Path, conf_gro_path: Path) -> None:
        """
        Synchronize [ molecules ] section with actual molecule counts in GRO file.

        For unbound leg, PRISM ligand-only builder may not add solvent/ions to topology.
        This method counts molecules in the GRO file and rebuilds the [ molecules ] section.

        Parameters
        ----------
        topol_path : Path
            Path to topology file
        conf_gro_path : Path
            Path to coordinate file (conf.gro)
        """
        if not conf_gro_path.exists():
            return

        from prism.fep_solvent import coordinates, waters

        _, atoms, _ = coordinates(conf_gro_path)
        water_count = len(waters(atoms))
        mol_counts = Counter()
        for atom in atoms:
            name = atom["resname"]
            if name == "SOL":
                mol_counts[name] = water_count
            elif name in ("NA", "CL", "K", "MG", "CA"):
                mol_counts[name] += 1
            elif name in (self.molecule_name, "LIG"):
                mol_counts[self.molecule_name] = 1
            elif name in ("ACNA", "ACCL"):
                mol_counts[{"ACNA": "ALCH_NA", "ACCL": "ALCH_CL"}[name]] += 1
            else:
                raise ValueError(f"Unrecognized solvent leg component {name!r}")

        # Rebuild [ molecules ] section
        content = topol_path.read_text()
        lines = content.splitlines()

        # Find [ molecules ] section
        molecules_idx = -1
        for i, line in enumerate(lines):
            if line.strip().lower() == "[ molecules ]":
                molecules_idx = i
                break

        if molecules_idx == -1:
            return

        # Remove old [ molecules ] content
        new_lines = lines[: molecules_idx + 1]
        new_lines.append("; Compound        #mols")

        # Add molecules in standard order
        for molname in [self.molecule_name, "SOL", "NA", "CL", "K", "MG", "CA", "ALCH_NA", "ALCH_CL"]:
            if molname in mol_counts and mol_counts[molname] > 0:
                new_lines.append(f"{molname:<16s} {mol_counts[molname]}")

        topol_path.write_text("\n".join(new_lines) + "\n")

    @staticmethod
    def compute_hybrid_charge_delta(hybrid_itp: Path) -> tuple[float, float, float]:
        """Return the verified charges of both hybrid ligand endpoints and their difference."""
        from prism.fep_ions import endpoint_charges

        return endpoint_charges(hybrid_itp)

    def apply_alchemical_coion(
        self,
        leg_dir: Path,
        leg_name: str,
        *,
        hybrid_itp: Path | None = None,
        min_distance_nm: float = 1.2,
    ) -> dict | None:
        """Use a matched existing ion from the selected GROMACS force field."""
        from prism.fep_ions import apply

        path = hybrid_itp or self.output_dir / "common" / "hybrid" / "hybrid.itp"
        return apply(leg_dir, leg_name, self.molecule_name, path, min_distance_nm)

    def write_complete_topology(
        self,
        output_path: Path,
        forcefield: str,
        water_model: str,
        molecules: list,
        include_protein: bool = True,
    ) -> None:
        """
        Write complete topology file for FEP leg.

        Parameters
        ----------
        output_path : Path
            Output topology file path
        forcefield : str
            Force field name
        water_model : str
            Water model name
        molecules : list
            List of (molecule_name, count) tuples
        include_protein : bool
            Whether to include protein topology
        """
        hybrid_prefix = self._hybrid_include_prefix(output_path.parent)
        lines = [
            "; Topology for FEP calculation",
            "",
            f'#include "{forcefield}.ff/forcefield.itp"',
            f'#include "{hybrid_prefix}/ff_hybrid.itp"',
            "",
        ]

        if include_protein:
            lines.extend(
                [
                    "; Include protein topology",
                    '#include "protein.itp"',
                    "",
                    "; Include Position restraint file",
                    "#ifdef POSRES",
                    '#include "posre.itp"',
                    "#endif",
                    "",
                ]
            )

        lines.extend(
            [
                "; Include hybrid ligand topology",
                f'#include "{hybrid_prefix}/hybrid.itp"',
                "",
                f"; Include water topology",
                f'#include "{forcefield}.ff/{water_model}.itp"',
                "",
                "#ifdef POSRES_WATER",
                "; Position restraint for each water oxygen",
                "[ position_restraints ]",
                ";  i funct       fcx        fcy        fcz",
                "   1    1       1000       1000       1000",
                "#endif",
                "",
                "; Include topology for ions",
                f'#include "{forcefield}.ff/ions.itp"',
                "",
                "[ system ]",
                "FEP system",
                "",
                "[ molecules ]",
                "; Compound        #mols",
            ]
        )

        for mol_name, count in molecules:
            lines.append(f"{mol_name:<16s} {count}")

        output_path.write_text("\n".join(lines) + "\n")

    def extract_molecules_from_topology(self, topol_path: Path) -> list:
        """
        Extract [ molecules ] section from topology file.

        Returns
        -------
        list
            List of (molecule_name, count) tuples
        """
        if not topol_path.exists():
            return []

        content = topol_path.read_text()
        molecules = []
        in_molecules = False

        for line in content.splitlines():
            stripped = line.strip()
            if stripped.lower() == "[ molecules ]":
                in_molecules = True
                continue
            if in_molecules:
                if stripped.startswith("["):
                    break
                if not stripped or stripped.startswith(";"):
                    continue
                parts = stripped.split()
                if len(parts) >= 2:
                    try:
                        molecules.append((parts[0], int(parts[1])))
                    except ValueError:
                        continue

        return molecules

    def write_complex_seed(self, receptor_pdb: Path, ligand_pdb: Path, output_pdb: Path) -> None:
        """
        Combine receptor and ligand PDB files into complex seed.

        Parameters
        ----------
        receptor_pdb : Path
            Receptor PDB file
        ligand_pdb : Path
            Ligand PDB file
        output_pdb : Path
            Output complex PDB file
        """
        receptor_records = self.extract_pdb_records(receptor_pdb)
        ligand_records = self.extract_pdb_records(ligand_pdb)

        merged = ["REMARK   PRISM-FEP bound-leg seed complex"]
        serial = 1
        for record in receptor_records + ligand_records:
            merged.append(record[:6] + f"{serial:5d}" + record[11:])
            serial += 1
        merged.append("END")
        output_pdb.write_text("\n".join(merged) + "\n")

    def extract_pdb_records(self, pdb_path: Path) -> list[str]:
        """Extract ATOM/HETATM records from PDB file."""
        records = []
        for line in pdb_path.read_text().splitlines():
            if line.startswith(("ATOM", "HETATM")):
                records.append(line)
        return records

    def prepare_protein_for_system_builder(self, protein_path: Path, leg_dir: Path) -> Path:
        """
        Prepare protein PDB for PRISM system builder.

        For unbound leg, creates a dummy protein file.

        Parameters
        ----------
        protein_path : Path
            Original protein PDB path (None for unbound)
        leg_dir : Path
            Leg directory

        Returns
        -------
        Path
            Path to prepared protein file
        """
        if protein_path is None:
            return self.create_dummy_protein(leg_dir)
        return protein_path

    def create_dummy_protein(self, leg_dir: Path) -> Path:
        """Create dummy protein PDB for unbound leg."""
        dummy_pdb = leg_dir / "dummy_protein.pdb"
        with open(dummy_pdb, "w") as f:
            f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
            f.write("END\n")
        return dummy_pdb

    def get_forcefield_indices(self, config: dict) -> tuple:
        """Get force field and water model indices from config."""
        ff_idx = config.get("forcefield_index", 14)  # amber14sb
        water_idx = config.get("water_model_index", 1)  # tip3p
        return ff_idx, water_idx

    def get_forcefield_info(self, _config: dict, ff_idx: int) -> dict:
        """Get force field information."""
        return {"name": "amber14sb", "index": ff_idx}

    def get_water_info(self, _conf, water_idx: int) -> dict:
        """Get water model information."""
        return {"name": "tip3p", "index": water_idx}
