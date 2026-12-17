#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PNG visualization for FEP atom mapping.

Generates side-by-side 2D structure images with color-coded atom
classification highlighting. Replicates FEbuilder's visualization style.
"""

from pathlib import Path
from typing import Optional, Tuple

from rdkit import Chem
from rdkit.Chem import Draw

from prism.fep.core.mapping import AtomMapping
from .molecule import prepare_mol_with_charges_and_labels
from .highlight import create_highlight_info


def _align_mols_2d(mol_a: Chem.Mol, mol_b: Chem.Mol, mapping: AtomMapping) -> bool:
    """Rigidly align the existing drawings using the actual mapped heavy atoms."""
    import numpy as np

    def indices(mol):
        return {atom.GetIntProp("sourceIndex"): atom.GetIdx() for atom in mol.GetAtoms()}

    left, right = indices(mol_a), indices(mol_b)
    mapped = [*mapping.common, *zip(mapping.surrounding_a, mapping.surrounding_b, strict=True)]
    pairs = [
        (left[a.index], right[b.index]) for a, b in mapped
        if a.index in left and b.index in right and a.element != "H" and b.element != "H"
    ]
    if len(pairs) < 2:
        return False
    ii, jj = zip(*pairs)
    xy_a = mol_a.GetConformer().GetPositions()[:, :2]
    xy_b = mol_b.GetConformer().GetPositions()[:, :2]
    a = xy_a[list(ii)]
    b = xy_b[list(jj)]
    center_a, center_b = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((b - center_b).T @ (a - center_a))
    rotation = u @ np.diag([1, np.linalg.det(u @ vt)]) @ vt
    for idx, (x, y) in enumerate((xy_b - center_b) @ rotation + center_a):
        mol_b.GetConformer().SetAtomPosition(idx, (float(x), float(y), 0.0))
    return True


def visualize_mapping_png(
    mapping: AtomMapping,
    pdb_a: str,
    pdb_b: str,
    mol2_a: Optional[str],
    mol2_b: Optional[str],
    output_path: Optional[str] = None,
    edge: int = 600,
    legends: Tuple[str, str] = ("Reference", "Mutant"),
) -> None:
    """
    Generate PNG visualization of atom mapping.

    Replicates FEbuilder's see_common() function with three-color
    highlighting:
    - Green: Common atoms
    - Red: Transformed atoms
    - Blue: Surrounding atoms

    Parameters
    ----------
    mapping : AtomMapping
        Atom mapping result from DistanceAtomMapper
    pdb_a : str
        Path to reference ligand PDB file
    pdb_b : str
        Path to mutant ligand PDB file
    output_path : str, optional
        Output PNG file path (default: mapping_visualization.png)
    edge : int, optional
        Height of single ligand figure in pixels (default: 600)
    legends : Tuple[str, str], optional
        Figure legends for (reference, mutant) (default: ('Reference', 'Mutant'))

    Examples
    --------
    >>> from prism.fep.core.mapping import DistanceAtomMapper
    >>> from prism.fep.common.io import read_rtf_for_fep
    >>> from prism.fep.visualize import visualize_mapping_png
    >>> lig_a = read_rtf_for_fep('25.rtf', '25.pdb')
    >>> lig_b = read_rtf_for_fep('36.rtf', '36.pdb')
    >>> mapper = DistanceAtomMapper()
    >>> mapping = mapper.map(lig_a, lig_b)
    >>> visualize_mapping_png(mapping, '25.pdb', '36.pdb', '25_3D.mol2', '36_3D.mol2', '25-36_mapping.png')
    """
    # Collect all atoms from both ligands for charge labeling
    atoms_a = [a for a, _ in mapping.common] + mapping.transformed_a + mapping.surrounding_a
    atoms_b = [b for _, b in mapping.common] + mapping.transformed_b + mapping.surrounding_b

    # Generate RDKit Mol objects with bond order correction and charge labels (FEbuilder style)
    mol_a = prepare_mol_with_charges_and_labels(pdb_a, mol2_a, atoms_a)
    mol_b = prepare_mol_with_charges_and_labels(pdb_b, mol2_b, atoms_b)

    # Generic force fields can reuse a name for multiple atoms. Source
    # indices remain unique even for identical carbon and hydrogen labels.
    highlight_a = create_highlight_info(
        mol_a, [a.index for a, _ in mapping.common],
        [a.index for a in mapping.transformed_a], [a.index for a in mapping.surrounding_a],
    )
    highlight_b = create_highlight_info(
        mol_b, [b.index for _, b in mapping.common],
        [b.index for b in mapping.transformed_b], [b.index for b in mapping.surrounding_b],
    )
    _align_mols_2d(highlight_a["mol"], highlight_b["mol"], mapping)

    # Configure drawing options (FEbuilder style)
    opts = Draw.MolDrawOptions()
    opts.centreMoleculesBeforeDrawing = True
    opts.baseFontSize = 0.45
    opts.annotationFontScale = 0.6
    opts.legendFraction = 0.3
    opts.legendFontSize = int(edge / 15)

    # Generate side-by-side image
    img = Draw.MolsToGridImage(
        [highlight_a["mol"], highlight_b["mol"]],
        subImgSize=(edge, edge),
        molsPerRow=2,
        legends=list(legends),
        highlightAtomLists=[highlight_a["hlist"], highlight_b["hlist"]],
        highlightAtomColors=[highlight_a["hmap"], highlight_b["hmap"]],
        drawOptions=opts,
    )

    # Save image
    if output_path is None:
        output_path = "mapping_visualization.png"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    img.save(str(output_path))
    print(f"  ✓ PNG saved to {output_path}")
