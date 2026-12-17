#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Hybrid topology construction for GROMACS single-topology FEP.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Union
from .mapping import AtomMapping, normalize_charge_reception, Atom
from .atomic import get_atomic_mass


@dataclass
class HybridAtom:
    """
    Hybrid atom containing A/B states for FEP calculations

    Maps directly to a row in GROMACS ITP file.

    Attributes
    ----------
    name : str
        Atom name in state A (original for common, tagged like 'C1A'/'C1B' for transformed)
    name_b : Optional[str]
        Atom name in state B (for common atoms with different names in A/B)
    index : int
        Atom index (starts from 1, GROMACS convention)
    state_a_type : str
        Force field type for state A
    state_a_charge : float
        Charge for state A
    state_b_type : Optional[str], optional
        Force field type for state B (None for common atoms)
    state_b_charge : Optional[float], optional
        Charge for state B (None for common atoms)
    element : str, optional
        Element symbol (for mass lookup)
    mass : float, optional
        Atomic mass for state A
    mass_b : Optional[float], optional
        Atomic mass for state B (for pmx protein mutation topologies)
    is_perturbed : bool, optional
        Whether this atom is perturbed (transformed or surrounding).
        If True, B-state columns MUST be written even if A/B values are identical.
    source_a_index : Optional[int], optional
        Original atom index in source ligand A (for ITP bond mapping).
        This enables direct index-based mapping instead of name-based matching.
    source_b_index : Optional[int], optional
        Original atom index in source ligand B (for ITP bond mapping).
        This enables direct index-based mapping instead of name-based matching.
    """

    name: str
    index: int
    state_a_type: str
    state_a_charge: float
    state_b_type: Optional[str] = None
    state_b_charge: Optional[float] = None
    element: str = ""
    mass: float = 0.0
    mass_b: Optional[float] = None
    name_b: Optional[str] = None
    is_perturbed: bool = False
    source_a_index: Optional[int] = None
    source_b_index: Optional[int] = None


@dataclass
class LigandTopologyInput:
    """
    Canonical topology-parameter view for one ligand state.

    The builder historically accepted loosely structured dictionaries. This
    dataclass preserves that flexibility while giving the rest of the module a
    single, explicit internal schema.
    """

    masses: Dict[str, float]
    bonds: List[Any]
    pairs: List[Any]
    angles: List[Any]
    dihedrals: List[Any]
    impropers: List[Any]
    masses_by_index: Dict[int, float] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: Optional[Union["LigandTopologyInput", Dict[str, Any]]]) -> "LigandTopologyInput":
        """Normalize legacy dict inputs into the canonical topology schema."""
        if isinstance(data, cls):
            return data
        mapping = data or {}
        return cls(
            masses=dict(mapping.get("masses", {})),
            masses_by_index=dict(mapping.get("masses_by_index", {})),
            bonds=list(mapping.get("bonds", [])),
            pairs=list(mapping.get("pairs", [])),
            angles=list(mapping.get("angles", [])),
            dihedrals=list(mapping.get("dihedrals", [])),
            impropers=list(mapping.get("impropers", [])),
        )


class HybridTopologyBuilder:
    """
    Builds hybrid topology for GROMACS FEP calculations

    Creates GROMACS ITP files with typeB/chargeB columns encoding
    both reference and mutant states using single-topology approach.

    Parameters
    ----------
    charge_strategy : str, optional
        Strategy for handling common atom charges (default: 'mean')
        - 'mean': Use average of reference and mutant charges
        - 'ref': Use reference ligand charges
        - 'mut': Use mutant ligand charges
        - 'none': Keep original charges (no modification)

    charge_reception : str, optional
        Strategy for charge redistribution (default: 'surround')
        - 'surround': Only surrounding atoms receive redistributed charge
        - 'unique': Only transformed atoms present in the respective state
        - 'none': No charge redistribution

    recharge_hydrogen : bool, optional
        Whether to include hydrogen atoms in charge redistribution (default: False)

    Notes
    -----
    GROMACS uses single-topology approach: one topology with typeB/chargeB
    columns to encode both states. This is different from NAMD's dual-topology
    approach which requires two separate topologies.

    Charge redistribution is necessary after applying charge_strategy to common atoms
    to maintain system neutrality. The redistribution is state-specific:
    - State A: Only affects atoms that exist in state A (excludes transformed B)
    - State B: Only affects atoms that exist in state B (excludes transformed A)
    """

    def __init__(
        self, charge_strategy: str = "none", charge_reception: str = "surround", recharge_hydrogen: bool = False
    ):
        if charge_strategy not in ["ref", "mut", "mean", "none"]:
            raise ValueError(f"Invalid charge_strategy: {charge_strategy}")
        charge_reception = normalize_charge_reception(charge_reception)
        if charge_reception not in ["unique", "surround", "surround_ext", "none"]:
            raise ValueError(f"Invalid charge_reception: {charge_reception}")
        self.charge_strategy = charge_strategy
        self.charge_reception = charge_reception
        if not isinstance(recharge_hydrogen, bool):
            raise ValueError("recharge_hydrogen must be a boolean")
        self.recharge_hydrogen = recharge_hydrogen
        self.hybrid_atoms = []

    def build(
        self,
        mapping: AtomMapping,
        params_a: Union[LigandTopologyInput, Dict[str, Any]],
        params_b: Union[LigandTopologyInput, Dict[str, Any]],
        atoms_a: List,
        atoms_b: List,
    ) -> List[HybridAtom]:
        """
        Build hybrid topology with charge redistribution

        Parameters
        ----------
        mapping : AtomMapping
            Atom mapping classification
        params_a : LigandTopologyInput or Dict
            Force field parameters for ligand A.
        params_b : LigandTopologyInput or Dict
            Force field parameters for ligand B.
        atoms_a : List[Atom]
            Original atoms from ligand A (for charge calculation)
        atoms_b : List[Atom]
            Original atoms from ligand B (for charge calculation)

        Returns
        -------
        List[HybridAtom]
            List of hybrid atoms with typeB/chargeB encoding
        """
        self.hybrid_atoms = []
        index = 1  # GROMACS uses 1-based indexing

        params_a = LigandTopologyInput.from_mapping(params_a)
        params_b = LigandTopologyInput.from_mapping(params_b)

        def mass(source, atom):
            value = source.masses_by_index.get(atom.index, source.masses.get(atom.atom_type))
            if value is None:
                value = self._get_default_mass(atom.element)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid ligand mass for source atom {atom.index}")
            return value

        if len(mapping.surrounding_a) != len(mapping.surrounding_b):
            raise ValueError("Unequal surrounding atom counts for the two endpoints")
        for state, source, assigned in (
            ("A", atoms_a, [a for a, _ in mapping.common] + mapping.surrounding_a + mapping.transformed_a),
            ("B", atoms_b, [b for _, b in mapping.common] + mapping.surrounding_b + mapping.transformed_b),
        ):
            by_index = {atom.index: atom for atom in source}
            if (
                not by_index or len(by_index) != len(source) or len(assigned) != len(source)
                or set(by_index) != {atom.index for atom in assigned}
                or any(atom != by_index[atom.index] or not math.isfinite(atom.charge) for atom in assigned)
            ):
                raise ValueError(f"Expected a complete one-to-one source mapping for endpoint {state}")

        # Sharing a partial charge never implies sharing an atom type, LJ parameters or mass.
        for atom_a, atom_b in mapping.common:
            qa, qb = atom_a.charge, atom_b.charge
            if self.charge_strategy != "none":
                qa = qb = self._resolve_charge(qa, qb)
            self.hybrid_atoms.append(
                HybridAtom(
                    name=atom_a.name,
                    name_b=atom_b.name if atom_b.name != atom_a.name else None,
                    index=index,
                    state_a_type=atom_a.atom_type,
                    state_a_charge=qa,
                    state_b_type=atom_b.atom_type,
                    state_b_charge=qb,
                    element=atom_a.element,
                    mass=mass(params_a, atom_a),
                    mass_b=mass(params_b, atom_b),
                    source_a_index=atom_a.index,
                    source_b_index=atom_b.index,
                )
            )
            index += 1

        # 2. Transformed A atoms (disappear: A -> dummy)
        for atom_a in mapping.transformed_a:
            dummy_type = self._get_dummy_type(atom_a.atom_type)

            self.hybrid_atoms.append(
                HybridAtom(
                    name=f"{atom_a.name}A",  # Add suffix for clarity
                    index=index,
                    state_a_type=atom_a.atom_type,
                    state_a_charge=atom_a.charge,
                    state_b_type=dummy_type,  # Dummy in state B
                    state_b_charge=0.0,
                    element=atom_a.element,
                    mass=mass(params_a, atom_a),
                    mass_b=mass(params_a, atom_a),
                    is_perturbed=True,  # MUST write B-state columns
                    source_a_index=atom_a.index,  # Store source A index for bond mapping
                    source_b_index=None,  # No source B index (atom is dummy in B)
                )
            )
            index += 1

        # 3. Transformed B atoms (appear: dummy -> B)
        for atom_b in mapping.transformed_b:
            dummy_type = self._get_dummy_type(atom_b.atom_type)

            self.hybrid_atoms.append(
                HybridAtom(
                    name=f"{atom_b.name}B",  # Add suffix for clarity
                    index=index,
                    state_a_type=dummy_type,  # Dummy in state A
                    state_a_charge=0.0,
                    state_b_type=atom_b.atom_type,
                    state_b_charge=atom_b.charge,
                    element=atom_b.element,
                    mass=mass(params_b, atom_b),
                    mass_b=mass(params_b, atom_b),
                    is_perturbed=True,  # MUST write B-state columns
                    source_a_index=None,  # No source A index (atom is dummy in A)
                    source_b_index=atom_b.index,  # Store source B index for bond mapping
                )
            )
            index += 1

        # 4. Surrounding atoms (same position, different charges/types)
        # CRITICAL: Surrounding atoms MUST have typeB/chargeB because their charges
        # will be different in states A and B after charge redistribution
        for atom_a, atom_b in zip(mapping.surrounding_a, mapping.surrounding_b):
            self.hybrid_atoms.append(
                HybridAtom(
                    name=atom_a.name,
                    name_b=atom_b.name if atom_b.name != atom_a.name else None,
                    index=index,
                    state_a_type=atom_a.atom_type,
                    state_a_charge=atom_a.charge,  # Will be adjusted by redistribution
                    state_b_type=atom_b.atom_type,  # MUST have typeB
                    state_b_charge=atom_b.charge,  # MUST have chargeB (different!)
                    element=atom_a.element,
                    mass=mass(params_a, atom_a),
                    mass_b=mass(params_b, atom_b),
                    is_perturbed=True,  # MUST write B-state columns
                    source_a_index=atom_a.index,  # Store source A index for bond mapping
                    source_b_index=atom_b.index,  # Store source B index for bond mapping
                )
            )
            index += 1

        if self.charge_strategy != "none":
            self._redistribute_charges(mapping, atoms_a, atoms_b)

        for state, source, total in (
            ("A", atoms_a, calculate_hybrid_charge_state_a),
            ("B", atoms_b, calculate_hybrid_charge_state_b),
        ):
            if not math.isclose(total(self.hybrid_atoms), calculate_total_charge(source), abs_tol=1e-9, rel_tol=0):
                raise ValueError(f"Charge conservation failed for endpoint {state}")
        self._reorder_hybrid_atoms(atoms_a, atoms_b)
        return self.hybrid_atoms

    def _redistribute_charges(self, mapping: AtomMapping, atoms_a: List[Atom], atoms_b: List[Atom]) -> None:
        """Restore each source total once, changing only eligible real atoms."""
        for state, source, total in (
            ("a", atoms_a, calculate_hybrid_charge_state_a),
            ("b", atoms_b, calculate_hybrid_charge_state_b),
        ):
            delta = calculate_total_charge(source) - total(self.hybrid_atoms)
            if abs(delta) <= 1e-10:
                continue
            candidates = self._get_modify_list_for_state(mapping, state.upper())
            if self.charge_reception == "surround_ext" and (not candidates or abs(delta / len(candidates)) >= 0.02):
                candidates.extend(
                    a for a in self.hybrid_atoms[:len(mapping.common)]
                    if self.recharge_hydrogen or a.element.upper() != "H"
                )
            if not candidates:
                raise ValueError(
                    f"Cannot conserve charge for state {state.upper()} using {self.charge_reception!r}: "
                    f"no eligible recipients for {delta:+.8g} e. Use charge_strategy='none' to keep source charges."
                )
            for atom in candidates:
                if state == "a":
                    atom.state_a_charge += delta / len(candidates)
                else:
                    atom.state_b_charge += delta / len(candidates)

    def _get_modify_list_for_state(self, mapping: AtomMapping, state: str) -> List[HybridAtom]:
        """Match the documented receiver group by source index, never by a name suffix."""
        if state not in {"A", "B"}:
            raise ValueError(f"Unknown ligand state {state}")
        if self.charge_reception == "none":
            return []
        side = state.lower()
        category = "transformed" if self.charge_reception == "unique" else "surrounding"
        ids = {a.index for a in getattr(mapping, f"{category}_{side}")}
        return [
            a for a in self.hybrid_atoms
            if getattr(a, f"source_{side}_index") in ids and (self.recharge_hydrogen or a.element.upper() != "H")
        ]

    def _reorder_hybrid_atoms(self, atoms_a: List[Atom], atoms_b: List[Atom]) -> None:
        """Keep A in source order, then B-only atoms. Repeated element names are legal."""
        real = {a.source_a_index: a for a in self.hybrid_atoms if a.source_a_index is not None}
        extra = {a.source_b_index: a for a in self.hybrid_atoms if a.source_a_index is None}
        ordered = [real[a.index] for a in atoms_a] + [extra[b.index] for b in atoms_b if b.index in extra]
        if len(ordered) != len(self.hybrid_atoms):
            raise ValueError("Hybrid atom ordering omitted a source atom")
        for i, atom in enumerate(ordered, 1):
            atom.index = i
        self.hybrid_atoms = ordered

    def _resolve_charge(self, charge_a: float, charge_b: float) -> float:
        """
        Resolve charge for common atoms

        Parameters
        ----------
        charge_a : float
            Charge from ligand A
        charge_b : float
            Charge from ligand B

        Returns
        -------
        float
            Resolved charge based on strategy
        """
        if self.charge_strategy == "ref":
            return charge_a
        elif self.charge_strategy == "mut":
            return charge_b
        else:  # mean
            return (charge_a + charge_b) / 2.0

    def _get_dummy_type(self, original_type: str) -> str:
        """
        Get dummy atom type for transformed atoms

        For GROMACS FEP, dummy atoms need special atom types.
        Convention: DUM_<original_type>

        Parameters
        ----------
        original_type : str
            Original atom type

        Returns
        -------
        str
            Dummy atom type
        """
        # Simple convention: DUM_<type>
        # In practice, this should match the force field's dummy type definitions
        return f"DUM_{original_type}"

    def _get_default_mass(self, element: str) -> float:
        """
        Get default atomic mass for element.

        Delegates to get_atomic_mass() from prism.fep.atomic module.

        Parameters
        ----------
        element : str
            Element symbol (H, C, N, O, etc.)

        Returns
        -------
        float
            Atomic mass in amu
        """
        return get_atomic_mass(element)


# ---------------------------------------------------------------------------
# Module-level utility functions for charge calculations
# ---------------------------------------------------------------------------


def calculate_total_charge(atoms: List[Union[Atom, HybridAtom]]) -> float:
    """
    Calculate total charge from a list of atoms.

    For Atom objects (original ligand), uses atom.charge.
    For HybridAtom objects (hybrid topology), uses state_a_charge.

    Parameters
    ----------
    atoms : List[Union[Atom, HybridAtom]]
        List of Atom or HybridAtom objects

    Returns
    -------
    float
        Total charge

    Examples
    --------
    >>> from prism.fep.common.io import read_ligand_from_prism
    >>> atoms = read_ligand_from_prism("LIG.itp", "LIG.gro")
    >>> total = calculate_total_charge(atoms)
    """
    if not atoms:
        return 0.0

    # Check if first atom is HybridAtom (has state_a_charge attribute)
    if hasattr(atoms[0], "state_a_charge"):
        return sum(atom.state_a_charge for atom in atoms)
    else:
        return sum(atom.charge for atom in atoms)


def calculate_hybrid_charge_state_a(hybrid_atoms: List[HybridAtom]) -> float:
    """
    Calculate total charge for state A from hybrid topology.

    State A includes all atoms with their state_a_charge.
    Transformed B atoms contribute 0 (they are dummy in state A).

    Parameters
    ----------
    hybrid_atoms : List[HybridAtom]
        List of HybridAtom objects

    Returns
    -------
    float
        Total charge for state A

    Examples
    --------
    >>> builder = HybridTopologyBuilder()
    >>> hybrid_atoms = builder.build(mapping, params_a, params_b, atoms_a, atoms_b)
    >>> charge_a = calculate_hybrid_charge_state_a(hybrid_atoms)
    """
    return sum(atom.state_a_charge for atom in hybrid_atoms)


def calculate_hybrid_charge_state_b(hybrid_atoms: List[HybridAtom]) -> float:
    """
    Calculate total charge for state B from hybrid topology.

    State B uses state_b_charge if available, otherwise falls back to
    state_a_charge (for common atoms without typeB/chargeB).
    Transformed A atoms contribute 0 (they are dummy in state B).

    Parameters
    ----------
    hybrid_atoms : List[HybridAtom]
        List of HybridAtom objects

    Returns
    -------
    float
        Total charge for state B

    Examples
    --------
    >>> builder = HybridTopologyBuilder()
    >>> hybrid_atoms = builder.build(mapping, params_a, params_b, atoms_a, atoms_b)
    >>> charge_b = calculate_hybrid_charge_state_b(hybrid_atoms)
    """
    return sum(atom.state_b_charge if atom.state_b_charge is not None else atom.state_a_charge for atom in hybrid_atoms)
