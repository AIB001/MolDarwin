"""Verified parameter bundles shared by the standalone ligand generators.

Only an exact request and a complete content manifest can authorize reuse.
Generate in a private directory, validate there and publish complete directories.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import shutil
import tempfile
import warnings
from pathlib import Path

MANIFEST = "prism_parameters.json"
REQUIRED = ("LIG.gro", "LIG.itp", "LIG.top", "atomtypes_LIG.itp", "posre_LIG.itp")
SCHEMA = "prism-parameter-bundle/1"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def key(data):
    encoded = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def ligand_request(ligand, model, **options):
    path = Path(ligand)
    return dict(model=model, ligand_sha256=digest(path), ligand_format=path.suffix.lower(), **options)


def toolchain(model, charge_mode=None):
    """Record accessible tool and parameter versions without invoking an executable."""
    info = {}
    packages = {
        "openff": ("openff-toolkit", "openff-interchange", "openff-nagl", "rdkit"),
        "opls": ("rdkit",),
    }.get(model, ("acpype", "rdkit"))
    for name in packages:
        try:
            info["package/" + name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    if model not in {"gaff", "gaff2"}:
        return info

    commands = ["antechamber", "parmchk2", "tleap", "acpype"]
    if charge_mode == "bcc":
        commands.append("sqm")
    for command in commands:
        executable = shutil.which(command)
        if executable:
            info["bin/" + command] = digest(executable)
    home = os.environ.get("AMBERHOME")
    if not home and shutil.which("antechamber"):
        home = Path(shutil.which("antechamber")).resolve().parent.parent
    if home:
        # Conda distributions may put the implementation behind thin launchers.
        # Hash both so a changed binary or GAFF data file invalidates the entry.
        for relative in (Path("bin"), Path("bin/wrapped_progs")):
            for command in (*commands, "teLeap", "prepgen", "atomtype", "bondtype", "am1bcc"):
                file = Path(home) / relative / command
                if file.is_file():
                    info["amber/" + (relative / command).as_posix()] = digest(file)
        root = Path(home) / "dat"
        patterns = [
            f"leap/cmd/leaprc.{model}", f"leap/parm/{model}.dat", "leap/cmd/leaprc.protein.ff14SB",
            "antechamber/*.DEF", "antechamber/*.DAT", "antechamber/*.TAB",
            "antechamber/*.TPL", "antechamber/*.TYPE", "leap/parm/frcmod.ff14SB",
            "leap/parm/parm10.dat",
        ]
        for pattern in patterns:
            for file in root.glob(pattern):
                if file.is_file():
                    info["data/" + file.relative_to(root).as_posix()] = digest(file)
    return info


def _contents(directory, required):
    files = {}
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Refusing symlink in parameter bundle: {path}")
        if path.is_file() and path != directory / MANIFEST:
            files[path.relative_to(directory).as_posix()] = digest(path)
    for name in required:
        if name not in files or not (directory / name).stat().st_size:
            raise ValueError(f"Incomplete parameter bundle {directory}: missing or empty {name}")
    return files


def verified(directory, request, tools, required=REQUIRED):
    try:
        directory = Path(directory)
        if directory.is_symlink() or not directory.is_dir() or (directory / MANIFEST).is_symlink():
            return False
        data = json.loads((directory / MANIFEST).read_text())
        if not isinstance(data, dict) or data.get("schema") != SCHEMA or data.get("request") != request:
            return False
        before = data.get("tools")
        if not isinstance(before, dict) or any(before.get(k) != v for k, v in tools.items()):
            return False
        return data.get("files") == _contents(directory, required)
    except (OSError, ValueError, TypeError):
        return False


def _install(staged, destination, overwrite):
    if destination.is_symlink():
        raise FileExistsError(f"Refusing to replace a symlink: {destination}")
    if destination.exists():
        if not destination.is_dir() or (not overwrite and any(destination.iterdir())):
            raise FileExistsError(f"Output already exists: {destination}")
        # Retain the prior bundle until replacement succeeds.
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".previous-") as tmp:
            previous = Path(tmp) / "old"
            destination.rename(previous)
            try:
                staged.rename(destination)
            except BaseException:
                previous.rename(destination)
                raise
    else:
        staged.rename(destination)


def _publish(source, target, request, tools, required):
    if target.exists():
        return
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".publishing-") as tmp:
            staged = Path(tmp) / "verified"
            shutil.copytree(source, staged, symlinks=True)
            if not verified(staged, request, tools, required):
                raise ValueError(f"Parameter bundle changed during publication: {source}")
            staged.rename(target)
    except OSError as exc:
        # Concurrent writers create distinct staging directories. Only the first
        # complete directory wins and new work never edits an existing cache.
        if not verified(target, request, tools, required):
            warnings.warn(f"Could not publish parameter cache: {exc}", RuntimeWarning, stacklevel=2)


def generate_bundle(
    output,
    ligand,
    request,
    build,
    *,
    overwrite=False,
    required=REQUIRED,
    share=True,
    remote=False,
    cacheable=True,
    legacy_entries=(),
):
    """Run build(private_work_dir) on a miss and return the final parameter directory."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model = request["model"]
    tools = toolchain(model, request.get("charge_mode"))
    if output.is_symlink():
        raise FileExistsError(f"Refusing symlink parameter directory: {output}")
    if output.exists() and not overwrite and (not output.is_dir() or any(output.iterdir())):
        if cacheable and verified(output, request, tools, required):
            print(f"Reused verified {model} parameters in {output}")
            return str(output)
        raise FileExistsError(
            f"Existing {model} parameter data have unknown or mismatched provenance in {output}. "
            "Choose a fresh output directory or explicitly regenerate with overwrite=True."
        )

    cache = os.environ.get("PRISM_LIGAND_FF_CACHE", "").strip()
    group = Path(cache) / f"{model}_v1_{key(request)}" if cache and share and cacheable else None
    candidate = group / key(tools) if group else None
    with tempfile.TemporaryDirectory(prefix=".parameters-", dir=output.parent) as tmp:
        work = Path(tmp)
        if group and not overwrite:
            entries = [p for p in group.glob("*") if not p.name.startswith(".")]
            hits = [p for p in entries if verified(p, request, tools, required)]
            # Offline reuse is possible when only one toolchain is compatible.
            hit = candidate if candidate in hits else (hits[0] if len(hits) == 1 else None)
            if hit is not None:
                staged = work / "cached"
                shutil.copytree(hit, staged, symlinks=True)
                if not verified(staged, request, tools, required):
                    raise ValueError(f"Cached {model} parameters changed during copy")
                _install(staged, output, False)
                print(f"Cache hit ({model}): {hit} -> {output}")
                return str(output)
            if remote and (entries or any((Path(cache) / name).exists() for name in legacy_entries)):
                raise ValueError("Unverified remote parameter cache. No ligand was uploaded. Explicit regeneration required.")

        staged = Path(build(work))
        if staged.is_symlink() or not staged.resolve().is_relative_to(work.resolve()) or staged.resolve() == work.resolve():
            raise ValueError("The parameter generator must produce a private directory")
        if digest(ligand) != request["ligand_sha256"] or toolchain(model, request.get("charge_mode")) != tools:
            raise ValueError("Ligand or parameterization environment changed during the build")
        files = _contents(staged, required)
        record = dict(schema=SCHEMA, request=request, tools=tools, files=files)
        (staged / MANIFEST).write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
        _install(staged, output, overwrite)
        if candidate is not None:
            _publish(output, candidate, request, tools, required)
    return str(output)


def record_derivation(directory, *, residue=None, resp_file=None):
    """Identify renamed or RESP-modified copies separately from the reusable source."""
    directory = Path(directory)
    manifest = directory / MANIFEST
    if not manifest.is_file():
        return
    data = json.loads(manifest.read_text())
    data["source_files"] = data["files"]
    data["request"]["derived"] = {
        "residue": residue,
        "resp_sha256": digest(resp_file) if resp_file else None,
    }
    data["files"] = _contents(directory, REQUIRED)
    manifest.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")

