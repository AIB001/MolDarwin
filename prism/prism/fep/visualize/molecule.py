#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Molecule processing utilities for FEP visualization.

Handles conversion from PDB files to RDKit Mol objects with proper
atom labeling, bond order correction, and charge annotation.
"""

from typing import TYPE_CHECKING, List, Optional
from pathlib import Path
import re

if TYPE_CHECKING:
    from rdkit import Chem

# Constants for coordinate matching
COORDINATE_MATCH_TOLERANCE_ANGSTROM = 1.0  # Max distance (Å) for atom coordinate matching


def _normalize_atom_name(name: str) -> str:
    """Return a normalized atom name for cross-force-field matching."""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", name.strip())
    return re.sub(r"[AB]$", "", cleaned)


def _assign_atom_metadata(rdkit_atom: "Chem.Atom", atom) -> None:
    """Copy name and charge metadata from a topology atom onto an RDKit atom."""
    rdkit_atom.SetProp("atomLabel", atom.name)
    rdkit_atom.SetProp("name", atom.name)
    rdkit_atom.SetIntProp("sourceIndex", int(getattr(atom, "index", rdkit_atom.GetIdx() + 1)))
    rdkit_atom.SetProp("atomNote", f"{atom.charge:+.4f}")


_COVALENT_RADII_A = {
    "H": 0.31,
    "B": 0.84,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "SI": 1.11,
    "P": 1.07,
    "S": 1.05,
    "CL": 1.02,
    "BR": 1.20,
    "I": 1.39,
}


def _create_mol_from_atoms(atoms: List) -> "Chem.Mol":
    """
    Create RDKit Mol object from a list of Atom objects.

    This function creates an RDKit molecule directly from atoms, bypassing
    PDB file parsing. This is necessary for hybrid topology atoms whose names
    (N00A, C01A, etc.) are not in standard PDB format.

    Parameters
    ----------
    atoms : List[Atom]
        List of Atom objects with name, element, coord (nm in PRISM), etc.

    Returns
    -------
    Chem.Mol
        RDKit Mol object with atoms and Angstrom coordinates
    """
    from rdkit import Chem

    # Create empty molecule
    mol = Chem.RWMol()

    # Add atoms
    for atom in atoms:
        rdkit_atom = Chem.Atom(atom.element)  # Create atom from element symbol
        mol.AddAtom(rdkit_atom)

    # Set conformer in Angstroms (PRISM Atom.coord is in nanometers)
    from prism.fep.common.coordinates import nm_xyz_to_angstrom
    conf = Chem.Conformer(len(atoms))
    for i, atom in enumerate(atoms):
        conf.SetAtomPosition(i, nm_xyz_to_angstrom(*atom.coord))
    mol.AddConformer(conf)

    # Add bonds based on covalent-radius distance heuristic in Angstroms.
    # This will be overwritten by assign_bond_orders_from_mol2 if MOL2 is available.
    _add_bonds_by_distance(mol, atoms)

    # Return as regular Mol
    return mol.GetMol()


def _add_bonds_by_distance(
    mol: "Chem.RWMol",
    atoms: List,
    tolerance: Optional[float] = None,
    *,
    coord_scale: Optional[float] = None,
) -> None:
    """
    Add bonds to mol based on Angstrom interatomic distances and element covalent radii.

    This is a fallback for when a MOL2 template is not available. Coordinates stored in
    PRISM's internal nanometer units are automatically scaled to Angstroms so large
    ligands never collapse into dense complete graphs.
    """
    from rdkit import Chem

    from prism.fep.common.coordinates import ANGSTROM_PER_NM

    scale = ANGSTROM_PER_NM if coord_scale is None else float(coord_scale)
    n = len(atoms)
    coords_a = [
        (float(a.coord[0]) * scale, float(a.coord[1]) * scale, float(a.coord[2]) * scale) for a in atoms
    ]
    elems = [str(getattr(a, "element", "") or "C").strip().upper() for a in atoms]

    # Collect candidate bonds sorted by distance so hydrogens bond only to their single closest partner
    candidates: List[tuple[float, int, int]] = []
    for i in range(n):
        xi, yi, zi = coords_a[i]
        ei = elems[i]
        ri = _COVALENT_RADII_A.get(ei, 0.80)
        for j in range(i + 1, n):
            ej = elems[j]
            xj, yj, zj = coords_a[j]
            dist = ((xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2) ** 0.5
            if dist <= 0.40:
                continue
            if ei == "H" and ej == "H":
                continue
            else:
                rj = _COVALENT_RADII_A.get(ej, 0.80)
                cutoff = ri + rj + 0.40
                if tolerance is not None:
                    cutoff = min(cutoff, float(tolerance))
            if dist < cutoff:
                candidates.append((dist, i, j))

    candidates.sort(key=lambda item: item[0])
    caps = {"H": 1, "C": 4, "N": 4, "O": 3, "F": 1, "CL": 1, "BR": 1, "I": 1}
    for _dist, i, j in candidates:
        if any(mol.GetAtomWithIdx(k).GetDegree() >= caps.get(elems[k], 6) for k in (i, j)):
            continue
        if mol.GetBondBetweenAtoms(i, j) is None:
            mol.AddBond(i, j, Chem.BondType.SINGLE)


def _assign_bond_orders_from_mol2_to_atoms_mol(
    target_mol: "Chem.Mol",
    mol2_file: str,
    coord_threshold: Optional[float] = None,
) -> "Chem.Mol":
    """
    Transfer an explicit connectivity template only after a complete
    element-preserving coordinate match. A partial template cannot silently
    remove the remaining bonds or change the simulated atom correspondence.
    """
    from rdkit import Chem

    suffix = Path(mol2_file).suffix.lower()
    if suffix in {".sdf", ".sd"}:
        records = Chem.SDMolSupplier(str(mol2_file), sanitize=False, removeHs=False)
        template = records[0] if len(records) == 1 else None
    elif suffix == ".mol":
        template = Chem.MolFromMolFile(str(mol2_file), sanitize=False, removeHs=False)
    else:
        template = Chem.MolFromMol2File(str(mol2_file), sanitize=False, removeHs=False)
    if template is None or template.GetNumAtoms() != target_mol.GetNumAtoms():
        raise ValueError(f"Missing or incomplete visualization template {mol2_file}")
    cutoff = COORDINATE_MATCH_TOLERANCE_ANGSTROM if coord_threshold is None else coord_threshold
    target = target_mol.GetConformer()
    original = template.GetConformer()
    indices = []
    for atom in target_mol.GetAtoms():
        pos = target.GetAtomPosition(atom.GetIdx())
        candidates = sorted(
            (pos.Distance(original.GetAtomPosition(other.GetIdx())), other.GetIdx())
            for other in template.GetAtoms() if atom.GetAtomicNum() == other.GetAtomicNum()
        )
        if not candidates or not candidates[0][0] < cutoff or (
            len(candidates) > 1 and candidates[1][0] - candidates[0][0] <= 1e-5
        ):
            raise ValueError("Missing or ambiguous atom in visualization template")
        indices.append(candidates[0][1])
    if len(set(indices)) != len(indices):
        raise ValueError("Non-bijective visualization template")
    result = Chem.RenumberAtoms(template, indices)
    result.RemoveAllConformers()
    result.AddConformer(Chem.Conformer(target))
    return result


def pdb_to_mol(pdb_file: str) -> "Chem.Mol":
    """
    Convert PDB file to RDKit Mol object with proper labeling.

    Parameters
    ----------
    pdb_file : str
        Path to PDB file

    Returns
    -------
    Chem.Mol
        RDKit Mol object with:
        - Atom name labels from PDB
        - Inferred bond orders and aromaticity
        - 2D coordinates for depiction

    Examples
    --------
    >>> mol = pdb_to_mol('ligand.pdb')
    >>> from rdkit import Chem
    >>> Chem.MolToSmiles(mol)  # Get SMILES
    """
    try:
        from rdkit import Chem  # noqa: F401
        from rdkit.Chem import AllChem
    except ImportError as e:
        raise ImportError(
            "RDKit is required for FEP visualization. " "Install with: conda install -c conda-forge rdkit"
        ) from e

    if not Path(pdb_file).exists():
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")

    # Read PDB file
    # IMPORTANT: Use removeHs=False to keep all atoms (including explicit hydrogens)
    # CHARMM-GUI PDB files already have all hydrogens explicitly defined
    # We do NOT call Chem.AddHs() because it adds extra implicit hydrogens
    # that create gray atoms in visualization (names like "Atom32", "Atom33")
    mol = Chem.MolFromPDBFile(pdb_file, removeHs=False)
    if mol is None:
        raise ValueError(f"Failed to read PDB file: {pdb_file}")

    # DO NOT add hydrogens - CHARMM-GUI files already have all hydrogens
    # Chem.AddHs() adds implicit hydrogens that don't match the mapping data
    # if not remove_hs:
    #     mol = Chem.AddHs(mol)  # <-- REMOVED to fix gray atom bug

    # Sanitize: infer bond orders, aromaticity, hybridization
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        # If sanitization fails, try kekulization only
        try:
            Chem.Kekulize(mol, clearAromaticFlags=True)
        except Exception:
            pass  # Proceed with unsanitized mol

    # Add atom name labels from PDB
    for atom in mol.GetAtoms():
        pdb_info = atom.GetPDBResidueInfo()
        if pdb_info:
            name = pdb_info.GetName().strip()
            atom.SetProp("atomLabel", name)
            atom.SetProp("name", name)

    # Generate 2D coordinates for depiction
    try:
        AllChem.Compute2DCoords(mol)
    except Exception:
        # If 2D coord generation fails, keep 3D coords
        pass

    return mol


def assign_bond_orders_from_mol2(
    pdb_file: str,
    mol2_file: str,
) -> "Chem.Mol":
    """
    Assign bond orders to PDB molecule using mol2 file as template.

    Uses RDKit's MolFromMol2File to read correct bond orders from mol2,
    then assigns those bond orders to the PDB structure.

    Parameters
    ----------
    pdb_file : str
        Path to PDB file with coordinates
    mol2_file : str
        Path to mol2 file with correct bond orders

    Returns
    -------
    Chem.Mol
        RDKit Mol object with corrected bond orders and stereochemistry

    Examples
    --------
    >>> mol = assign_bond_orders_from_mol2('ligand.pdb', 'ligand.mol2')
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import rdmolops
        from rdkit.Chem.AllChem import AssignBondOrdersFromTemplate
    except ImportError as e:
        raise ImportError("RDKit is required. Install with: conda install -c conda-forge rdkit") from e

    if not Path(mol2_file).exists():
        raise FileNotFoundError(f"Mol2 file not found: {mol2_file}")
    if not Path(pdb_file).exists():
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")

    # Read mol2 file to get bond order template
    try:
        mol2_template = Chem.MolFromMol2File(mol2_file, sanitize=True, removeHs=False)
    except Exception as e:
        raise ValueError(f"Failed to read mol2 file {mol2_file}: {e}")

    # Read PDB file with coordinates
    # Use sanitize=False for hybrid topologies with unusual valence states
    pdb_mol = Chem.MolFromPDBFile(pdb_file, sanitize=False, removeHs=False)
    if pdb_mol is None:
        raise ValueError(f"Failed to read PDB file: {pdb_file}")

    # Assign bond orders from mol2 template to PDB structure
    try:
        pdb_mol = AssignBondOrdersFromTemplate(mol2_template, pdb_mol)
    except Exception as e:
        raise ValueError(f"Failed to assign bond orders from template: {e}")

    # Assign stereochemistry from 3D coordinates
    try:
        rdmolops.AssignStereochemistryFrom3D(pdb_mol)
    except Exception:
        pass  # Stereochemistry assignment may fail, continue

    return pdb_mol


def assign_bond_orders_from_mol2_by_coords(
    pdb_file: str,
    mol2_file: str,
    coord_threshold: Optional[float] = None,
) -> "Chem.Mol":
    """
    Assign bond orders to PDB molecule using mol2 file as template with coordinate-based matching.

    This function is designed for cases where atom names differ between PDB and MOL2 files
    (e.g., OPLS-AA force field uses different naming than original MOL2).

    Strategy:
    1. Read the entire molecule from MOL2 - this already has correct bond orders
    2. Match atoms from MOL2 to PDB by 3D coordinates (coordinates are identical or very close)
    3. Transfer the coordinates from PDB to MOL2 molecule
    4. This preserves all bond order information from MOL2

    This is the most reliable approach when PDB coordinates are receptor-aligned
    but the original MOL2 already contains correct bond order information.

    Parameters
    ----------
    pdb_file : str
        Path to PDB file with (receptor-aligned) coordinates
    mol2_file : str
        Path to mol2 file with correct bond orders
    coord_threshold : float, optional
        Distance threshold for coordinate matching.
        If not provided, uses the global `COORDINATE_MATCH_TOLERANCE_ANGSTROM`.

    Returns
    -------
    Chem.Mol
        RDKit Mol object with corrected bond orders and stereochemistry

    Examples
    --------
    >>> mol = assign_bond_orders_from_mol2_by_coords('ligand.pdb', 'ligand.mol2')
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import rdmolops
        import numpy as np
    except ImportError as e:
        raise ImportError("RDKit is required. Install with: conda install -c conda-forge rdkit") from e

    if not Path(mol2_file).exists():
        raise FileNotFoundError(f"Mol2 file not found: {mol2_file}")
    if not Path(pdb_file).exists():
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")

    # Use default tolerance if not specified
    if coord_threshold is None:
        coord_threshold = COORDINATE_MATCH_TOLERANCE_ANGSTROM

    # Read MOL2 - this already has correct bond orders
    # Use sanitize=False because we do it later anyway, and sanitize can remove bonds
    # that RDKit considers invalid but are actually valid for the hybrid topology
    try:
        mol = Chem.MolFromMol2File(mol2_file, sanitize=False, removeHs=False)
    except Exception as e:
        raise ValueError(f"Failed to read mol2 file {mol2_file}: {e}")

    if mol is None:
        raise ValueError(f"RDKit could not parse MOL2: {mol2_file}")

    # Read PDB to get receptor-aligned coordinates
    pdb_mol = Chem.MolFromPDBFile(pdb_file, sanitize=False, removeHs=False)
    if pdb_mol is None:
        raise ValueError(f"Failed to read PDB file: {pdb_file}")

    mol_count = mol.GetNumAtoms()
    pdb_count = pdb_mol.GetNumAtoms()

    print(f"  MOL2 atoms: {mol_count}, PDB atoms: {pdb_count}")

    mol_conf = mol.GetConformer()
    pdb_conf = pdb_mol.GetConformer()

    matched = 0
    unmatched = 0

    # Always use coordinate-based matching
    # Even when atom counts match, the order may differ (PDB from hybrid topology,
    # MOL2 from original ligand). Coordinate matching is more robust.
    print(f"  Using coordinate matching with threshold {coord_threshold} Å")
    for mol_idx in range(mol.GetNumAtoms()):
        mol_atom = mol.GetAtomWithIdx(mol_idx)
        mol_elem = mol_atom.GetSymbol()
        mol_pos = np.array(mol_conf.GetAtomPosition(mol_idx))

        # Find matching atom in PDB by element and coordinate
        best_match = None
        best_dist = float("inf")

        for pdb_idx in range(pdb_mol.GetNumAtoms()):
            pdb_atom = pdb_mol.GetAtomWithIdx(pdb_idx)
            pdb_elem = pdb_atom.GetSymbol()

            if mol_elem != pdb_elem:
                continue

            pdb_pos = np.array(pdb_conf.GetAtomPosition(pdb_idx))
            dist = np.linalg.norm(mol_pos - pdb_pos)

            if dist < best_dist and dist < coord_threshold:
                best_dist = dist
                best_match = pdb_idx

        if best_match is not None:
            # Update MOL2 atom position with PDB (receptor-aligned) coordinates
            pdb_pos = pdb_conf.GetAtomPosition(best_match)
            mol_conf.SetAtomPosition(mol_idx, pdb_pos)
            matched += 1
        else:
            unmatched += 1

    if unmatched > 0:
        print(f"  Warning: {unmatched} MOL2 atoms could not be matched to PDB coordinates")

    print(f"  ✓ Matched {matched}/{mol_count} atoms, transferred PDB coordinates to MOL2")

    # The MOL2 already has correct bond orders - we just transferred PDB coordinates.
    # But we need to copy the PDB atom names (which match the hybrid topology naming)
    # back to the molecule so that downstream label matching works correctly.
    # PDB atom names are like C0A, C02, N00A (for hybrid topology), while MOL2 has original names.
    for mol_idx in range(mol.GetNumAtoms()):
        if mol_idx < pdb_mol.GetNumAtoms():
            pdb_atom = pdb_mol.GetAtomWithIdx(mol_idx)
            pdb_info = pdb_atom.GetPDBResidueInfo()
            if pdb_info:
                mol_atom = mol.GetAtomWithIdx(mol_idx)
                # Copy the entire PDB residue info object - it already contains
                # the correct atom name that matches the hybrid topology atom list
                mol_atom.SetPDBResidueInfo(pdb_info)

    # The MOL2 already has correct bond orders - just assign stereochemistry
    try:
        rdmolops.AssignStereochemistryFrom3D(mol)
    except Exception:
        pass  # Stereochemistry assignment may fail, continue

    return mol


def auto_detect_mol2(pdb_file: str, search_dir: Optional[str] = None, charmm_gui: bool = False) -> Optional[str]:
    """
    Automatically detect a MOL2 file corresponding to the given PDB file.

    Search strategy:
    1. A same-stem ``.mol2`` in the current directory
    2. ``basename + '_3D.mol2'`` in the current directory (only when
       ``charmm_gui=True``)
    3. Special basename handling such as ``39_matched -> 39`` (only when
       ``charmm_gui=True``)
    4. A same-stem file in the parent directory
    5. A matching file in the optional search directory

    Strategy 2/3 (`_3D.mol2` naming) is a CHARMM-GUI convention. For GAFF/OpenFF/OPLS
    workflows the user should name the MOL2 file with the same stem as the PDB (Strategy 1)
    so that bond order templates are found reliably without picking up unrelated files.

    Parameters
    ----------
    pdb_file : str
        PDB file path
    search_dir : str, optional
        Optional extra search directory
    charmm_gui : bool, optional
        Enable CHARMM-GUI/CGenFF search strategies (``_3D.mol2`` pattern).
        Default False.

    Returns
    -------
    str or None
        Path to the detected MOL2 file, or ``None`` if no match is found

    Examples
    --------
    >>> auto_detect_mol2("/path/to/42.pdb")           # finds 42.mol2 only
    >>> auto_detect_mol2("/path/to/39.pdb", charmm_gui=True)  # also finds 39_3D.mol2
    >>> auto_detect_mol2("/path/to/output/39_matched.pdb", charmm_gui=True)
    "/path/to/39_3D.mol2"
    """
    from pathlib import Path

    pdb_path = Path(pdb_file)
    search_paths = []
    parent_dir = pdb_path.parent

    # Strategy 1: same-stem .mol2 in the current directory.
    search_paths.append(pdb_path.with_suffix(".mol2"))

    if charmm_gui:
        # Strategy 2: basename_3D.mol2 in the current directory (CHARMM-GUI convention).
        search_paths.append(parent_dir / f"{pdb_path.stem}_3D.mol2")

        # Strategy 3: strip common suffixes such as "_matched" and search again.
        basename = pdb_path.stem
        for suffix in ["_matched", "_aligned", "_processed", "_generated"]:
            if basename.endswith(suffix):
                base_stem = basename[: -len(suffix)]
                # Search both the current directory and its parent.
                search_paths.append(parent_dir / f"{base_stem}.mol2")
                search_paths.append(parent_dir / f"{base_stem}_3D.mol2")
                search_paths.append(parent_dir.parent / f"{base_stem}.mol2")
                search_paths.append(parent_dir.parent / f"{base_stem}_3D.mol2")
                break

    # Strategy 4: search for a same-stem file in the parent directory.
    if parent_dir != parent_dir.parent:
        search_paths.append(parent_dir.parent / f"{pdb_path.stem}.mol2")
        if charmm_gui:
            search_paths.append(parent_dir.parent / f"{pdb_path.stem}_3D.mol2")

    # Strategy 5: search the optional extra directory.
    if search_dir:
        search_dir = Path(search_dir)
        search_paths.append(search_dir / f"{pdb_path.stem}.mol2")
        if charmm_gui:
            search_paths.append(search_dir / f"{pdb_path.stem}_3D.mol2")

    # Return the first existing candidate.
    for path in search_paths:
        if path.exists():
            return str(path)

    return None


def prepare_mol_with_charges_and_labels(
    pdb_file: str,
    mol2_file: Optional[str],
    atoms: List,  # List of Atom objects from prism.fep.core.mapping
    charmm_gui: bool = False,
) -> "Chem.Mol":
    """
    Prepare RDKit Mol object with correct bond orders, atom names and charge labels.

    Coordinates come from the topology atom list in nanometers. Use an
    original SDF, MOL or MOL2 only to transfer connectivity. Keep this
    operation independent of the force field and alchemical atom map.
    """
    from rdkit.Chem import AllChem

    # Coordinate-only visualizations have no topology indices. In that case
    # label the display in input order without mutating any source records.
    supplied = [a.index for a in atoms if hasattr(a, "index")]
    if not atoms or (supplied and (len(supplied) != len(atoms) or len(set(map(int, supplied))) != len(atoms))):
        raise ValueError("Expected a nonempty list of uniquely indexed topology atoms")
    if mol2_file is None:
        mol2_file = auto_detect_mol2(pdb_file, charmm_gui=charmm_gui)
    mol = _create_mol_from_atoms(atoms)
    mol.SetProp("bondSource", "distance")
    if mol2_file and Path(mol2_file).is_file():
        try:
            mol = _assign_bond_orders_from_mol2_to_atoms_mol(mol, mol2_file)
            mol.SetProp("bondSource", Path(mol2_file).suffix.lower().lstrip("."))
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Using inferred visualization bonds. {exc}")

    for idx, atom in enumerate(atoms):
        _assign_atom_metadata(mol.GetAtomWithIdx(idx), atom)

    # Avoid sending an invalid high-degree graph to the RDKit layout engine.
    if mol.GetNumBonds() > max(3 * mol.GetNumAtoms(), 16) or any(a.GetDegree() > 8 for a in mol.GetAtoms()):
        raise ValueError("Excessive bond density in mapping visualization")
    mol.UpdatePropertyCache(strict=False)
    AllChem.Compute2DCoords(mol)
    return mol
