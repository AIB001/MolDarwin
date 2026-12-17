"""Hydrogen mass repartitioning for PRISM soluble GROMACS topologies.

A protein can appear directly in topol.top or in one or more chain
includes. Work on independent molecule tables, preserving both endpoint
mass sums and leaving water and the force-field library untouched.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path

_LIGHT = (Decimal("0.9"), Decimal("1.2"))
_INCLUDE = re.compile(r'(?m)^[ \t]*#\s*include\s+["<]([^">]+)[">]')
_SIBLING = re.compile(r"\.\./(?:Ligand_Forcefield/)?LIG\.\w+2gmx(?:_\d+)?/[\w.-]+\.itp")


@dataclass
class _Molecule:
    name: str = ""
    atoms: dict[int, tuple[int, list[str]]] = field(default_factory=dict)
    neighbors: dict[int, set[int]] = field(default_factory=lambda: defaultdict(set))
    water: bool = False


def _tables(lines: list[str]) -> list[_Molecule]:
    table = _Molecule()
    tables = [table]
    section = ""
    for i, line in enumerate(lines):
        code = line.partition(";")[0].strip()
        if not code or code.startswith("#"):
            continue
        if code.startswith("["):
            section = code.strip("[] ").lower()
            if section == "moleculetype":
                table = _Molecule()
                tables.append(table)
            continue
        cols = code.split()
        if section == "moleculetype":
            table.name = cols[0]
        elif section == "settles":
            table.water = True
        elif section == "atoms":
            if len(cols) not in (8, 11):
                raise ValueError(f"HMR requires explicit atom masses at line {i + 1}")
            idx = int(cols[0])
            if idx in table.atoms:
                raise ValueError(f"Repeated atom index {idx} in {table.name}")
            table.atoms[idx] = (i, cols)
        elif section in {"bonds", "constraints"}:
            a, b = map(int, cols[:2])
            table.neighbors[a].add(b)
            table.neighbors[b].add(a)
    return [t for t in tables if t.atoms and not t.water and t.name.upper() not in {"SOL", "TIP3", "WAT", "HOH"}]


def _masses(t: _Molecule) -> dict[int, list[Decimal]]:
    try:
        values = {i: [Decimal(c[7]), Decimal(c[10] if len(c) == 11 else c[7])]
                  for i, (_, c) in t.atoms.items()}
    except InvalidOperation as exc:
        raise ValueError(f"Cannot resolve atom masses for {t.name}") from exc
    if any(not v.is_finite() or v < 0 for pair in values.values() for v in pair):
        raise ValueError(f"Invalid atom mass in {t.name}")
    return values


def _target(mass: float) -> Decimal:
    if not math.isfinite(mass) or not 1.2 < mass <= 4:
        raise ValueError("Expected a finite repartitioned H mass above 1.2 and at most 4 u")
    return Decimal(str(mass))


def _modify(path: Path, mass: float, minimum: float, *, strict: bool) -> tuple[str, int]:
    target = _target(mass)
    if not math.isfinite(minimum) or minimum < 0:
        raise ValueError("Invalid minimum heavy-atom mass")
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    changed = 0
    for table in _tables(lines):
        values = _masses(table)
        original = {idx: pair.copy() for idx, pair in values.items()}
        for idx, (a, b) in original.items():
            if not (_LIGHT[0] <= a <= _LIGHT[1]):
                continue
            heavy = [n for n in table.neighbors[idx] if n in original and min(original[n]) > 6]
            if a != b or len(heavy) != 1 or original[heavy[0]][0] != original[heavy[0]][1]:
                if strict:
                    raise ValueError(f"Unresolved HMR neighbor or unequal A/B masses in {path}, atom {idx}")
                continue
            donor = heavy[0]
            after = values[donor][0] - (target - a)
            if after <= Decimal(str(minimum)):
                if strict:
                    raise ValueError(f"Insufficient heavy atom mass in {path}, atom {donor}")
                continue
            values[donor] = [after, after]
            values[idx] = [target, target]
            changed += 1
        if strict:
            _validate_table(table, values, target)
        for state in (0, 1):
            if sum(v[state] for v in original.values()) != sum(v[state] for v in values.values()):
                raise ValueError(f"HMR mass imbalance in {path}, state {state}")
        for idx, pair in values.items():
            if pair == original[idx]:
                continue
            line, cols = table.atoms[idx]
            fields = list(re.finditer(r"\S+", lines[line].partition(";")[0]))
            for pos in ((10, 7) if len(cols) == 11 else (7,)):
                match = fields[pos]
                lines[line] = lines[line][:match.start()] + format(pair[int(pos == 10)], "f") + lines[line][match.end():]
    return "".join(lines), changed


def _hydrogen(name: str, value: Decimal) -> bool:
    return _LIGHT[0] <= value <= _LIGHT[1] or (
        0 < value < 5 and name.lstrip("0123456789").upper().startswith("H")
    )


def _validate_table(t: _Molecule, values: dict[int, list[Decimal]], target: Decimal) -> int:
    count = 0
    for idx, (a, b) in values.items():
        if a != b:
            raise ValueError(f"Unequal A/B masses in {t.name} at atom {idx}")
        name = t.atoms[idx][1][4]
        if _hydrogen(name, a):
            if abs(a - target) > Decimal("0.00001"):
                raise ValueError(f"Unrepartitioned {t.name} atom {idx} ({a} u)")
            count += 1
    return count


def repartition_file(path: Path, mass: float, minimum: float) -> dict:
    """Repartition eligible H atoms in a standalone table. Preserve perturbed masses."""
    text, n = _modify(path, mass, minimum, strict=False)
    if n:
        path.write_text(text, encoding="utf-8")
    return {"itp": str(path), "repartitioned_h_atoms": n, "h_mass_amu": mass}


def _sources(root: Path, tops: list[Path]) -> set[Path]:
    """Walk local solute includes only. Reject references outside the prepared system."""
    seen: set[Path] = set()
    todo = list(tops)
    while todo:
        src = todo.pop()
        if src in seen:
            continue
        if src.is_symlink() or not src.is_file() or not src.resolve().is_relative_to(root):
            raise ValueError(f"Unresolved or external HMR topology {src}")
        seen.add(src)
        for include in _INCLUDE.findall(src.read_text(encoding="utf-8")):
            name = Path(include)
            if name.name.startswith("posre") or any(part.endswith(".ff") for part in name.parts):
                continue
            child = src.parent / name
            if child.is_symlink():
                raise ValueError(f"Linked HMR input {child}")
            todo.append(child.resolve())
    return seen


def _stage_md_siblings(root: Path, tops: list[Path]) -> dict[Path, str]:
    """Keep a supplied sibling ligand directory immutable and localize its includes."""
    changes = {}
    for top in tops:
        if top.parent != root or top.is_symlink():
            continue
        text = top.read_text(encoding="utf-8")
        for include in _INCLUDE.findall(text):
            if not _SIBLING.fullmatch(include):
                continue
            folder = (root / include).parent
            if not folder.resolve().is_relative_to(root.parent) or folder.is_symlink():
                raise ValueError(f"External MD topology {folder}")
            local = root / "prism_hmr" / folder.name
            if not local.resolve().is_relative_to(root):
                raise ValueError(f"External HMR output {local}")
            local.mkdir(parents=True, exist_ok=True)
            for source in folder.glob("*.itp"):
                dest = local / source.name
                if source.is_symlink() or dest.is_symlink() or dest.exists() and dest.read_bytes() != source.read_bytes():
                    raise ValueError(f"Conflicting HMR staging file {dest}")
                if not dest.exists():
                    dest.write_bytes(source.read_bytes())
            text = text.replace(include, (local / Path(include).name).relative_to(root).as_posix())
        if text != top.read_text(encoding="utf-8"):
            changes[top] = text
    return changes


def repartition_tree(root: Path, mass: float, *, fep: bool) -> list[dict]:
    """Validate each molecule before installing changes in the generated system."""
    _target(mass)
    root = root.resolve()
    tops = sorted(root.glob("*/repeat*/topol.top")) if fep else sorted(root.rglob("topol.top"))
    original = {}
    try:
        if not fep:
            for path, text in _stage_md_siblings(root, tops).items():
                if path.stat().st_nlink != 1:
                    raise ValueError(f"Shared mutable HMR topology {path}")
                original[path] = path.read_bytes()
                path.write_text(text, encoding="utf-8")
        inputs = _sources(root, tops)
        if not tops:
            # A partial scaffold can be patched before topol.top is generated.
            inputs.update(p for p in root.rglob("*.itp") if not p.name.startswith("posre") and not p.name.endswith("_temp.itp"))
        changes = []
        for path in sorted(inputs):
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError(f"External HMR input {path}")
            text, n = _modify(path, mass, 2.0, strict=bool(tops))
            if n:
                if path.stat().st_nlink != 1:
                    raise ValueError(f"Shared mutable HMR topology {path}")
                changes.append((path, text, n))
        for path, text, _ in changes:
            original.setdefault(path, path.read_bytes())
            path.write_text(text, encoding="utf-8")
        return [{"itp": str(p.relative_to(root)), "repartitioned_h_atoms": n} for p, _, n in changes]
    except Exception:
        for path, before in original.items():
            path.write_bytes(before)
        raise


def audit_solute(root: Path, leg: Path, mass: float) -> dict[str, int]:
    """Inspect the actual inline and included solute mass tables of a 4 fs leg."""
    counts = {}
    for path in sorted(_sources(root.resolve(), [leg.resolve() / "topol.top"])):
        for table in _tables(path.read_text(encoding="utf-8").splitlines()):
            if table.name in counts:
                raise ValueError(f"Repeated HMR molecule {table.name}")
            counts[table.name] = _validate_table(table, _masses(table), _target(mass))
    if not counts or not any(counts.values()):
        raise ValueError("No resolved solute H masses")
    return counts
