"""Keep the selected GROMACS force-field tree intact across build and FEP stages."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path


def forcefield_digest(directory: Path) -> str:
    """Hash a local force field by relative file names and raw bytes, independent of its location."""
    if not (directory / "forcefield.itp").is_file():
        raise ValueError(f"Missing forcefield.itp in {directory}")
    entries = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and not path.name.startswith(("#", ".")):
            entries.append((path.relative_to(directory).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()))
    return hashlib.sha256(json.dumps(entries).encode()).hexdigest()


def stage_forcefield(source: Path, destination: Path, *, copy: bool = True) -> None:
    """Reject stale copies, including a local tree shadowing a selected installation."""
    if source.resolve() == destination.resolve():
        return
    if destination.exists() or destination.is_symlink():
        if forcefield_digest(source) != forcefield_digest(destination):
            raise ValueError(f"Force field in {destination} differs from {source}. Use a fresh build directory.")
    elif copy:
        shutil.copytree(source, destination)
        if forcefield_digest(source) != forcefield_digest(destination):
            raise ValueError(f"Incomplete force-field copy in {destination}")


def referenced_directories(topology: Path) -> set[str]:
    """Only match relative force-field includes with an unambiguous directory name."""
    return set(re.findall(
        r'(?m)^[ \t]*#\s*include[ \t]+["<](?:\./)?([\w.+-]+\.ff)/', topology.read_text()
    ))


def stage_leg_forcefields(source: Path, destination: Path) -> None:
    """Preserve vendored fields in FEP legs. Installed fields can still use the search path."""
    for name in referenced_directories(source / "topol.top"):
        if (source / name).is_dir():
            stage_forcefield(source / name, destination / name)
        elif (destination / name).exists():
            raise ValueError(f"Stale local force field would shadow installed {name}")


def local_forcefields(leg: Path) -> dict[str, str]:
    """Identify the exact vendored inputs without depending on an analysis host's installation."""
    return {
        name: forcefield_digest(leg / name)
        for name in sorted(referenced_directories(leg / "topol.top"))
        if (leg / name).is_dir()
    }
