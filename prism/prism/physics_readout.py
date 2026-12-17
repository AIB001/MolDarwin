"""Pure-Python 3.10+ stdlib GROMACS 2026 hardening & raw PRISM MD/FEP physics readout.

Zero mandatory third-party packages:
- Input & build hardening: blank-title SDF repair (V2000/V3000), fixed-column ``.gro``
  integrity checks, SDF-vs-GRO 3D fidelity verification, GROMACS 2026 CPU-PME EM /
  GPU-update MD script & POSRES patching, invariant dummy-atom mass enforcement in
  ``hybrid.itp``, and finite-runtime / MBAR-ready FEP ``prod_*.mdp`` patching.
- Raw trajectory & ``dhdl.xvg`` post-processing: pure-Python multi-frame ``.gro``
  trajectory analyzer (PBC minimum-image wrapping + 4x4 Jacobi Horn quaternion Kabsch
  backbone superposition + ``.log`` parser), optional lazy ``MDAnalysis`` ``.xtc``
  accelerator (with GROMACS 2026 ``TPR v138 -> gmx trjconv`` fallback), pure-Python
  BAR + TI + 2-state MBAR/Gaussian phase-space overlap + block-averaging uncertainty +
  half-trajectory hysteresis (with optional lazy ``alchemlyb`` MBAR support), pure-Python
  Gaussian-elimination weighted MLE FEP network cycle-closure solver, positive crystal
  control gate, and ``md-prism-summary/1`` compiler directly consumable by
  ``md_harness.bridges.prism_to_cat.extract_prism_measurements()``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import shutil
import sys
import subprocess
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_Point = tuple[float, float, float]
_Box = tuple[float, ...]  # Ax, By, Cz and optional Bx, Cx, Cy in angstroms
_GroAtom = tuple[int, str, str, int]  # Residue ID, residue name, atom name, atom ID

SDF_SANITIZATION_SCHEMA = "md-sdf-sanitization/1"
GRO_VALIDATION_SCHEMA = "md-gro-integrity/1"
SDF_GRO_MATCH_SCHEMA = "md-sdf-gro-match/1"
GMX2026_MD_PATCH_SCHEMA = "md-gmx2026-md-patch/1"
FEP_INVARIANT_MASS_SCHEMA = "md-fep-invariant-masses/1"
FEP_TOPOLOGY_L0_SCHEMA = "md-fep-topology-l0-audit/1"
FEP_MDP_PATCH_SCHEMA = "md-prism-fep-mdp-patch/1"
MD_READOUT_SCHEMA = "md-prism-md-readout/1"
FEP_EDGE_READOUT_SCHEMA = "md-prism-fep-edge-readout/1"
FEP_NETWORK_SCHEMA = "md-prism-fep-network/1"
CONTROL_GATE_SCHEMA = "md-prism-control-gate/1"
PRISM_SUMMARY_SCHEMA = "md-prism-summary/1"

KJ_PER_KCAL: float = 4.184
R_KCAL_MOL_K: float = 0.0019872042586408316  # 8.314462618e-3 / 4.184

DEFAULT_MIN_Z_SPREAD_A: float = 1e-4
DEFAULT_SDF_GRO_TOL_A: float = 0.02
DEFAULT_POCKET_CUTOFF_A: float = 4.5
DEFAULT_HBOND_DIST_A: float = 3.5
# The standalone reader and the packaged verifier share the pillar-owned thresholds.
if __package__:
    from . import evidence_contracts as _evidence
else:
    from runpy import run_path

    from types import SimpleNamespace

    _evidence = SimpleNamespace(**run_path(str(Path(__file__).with_name("evidence_contracts.py"))))

_fep_limits = {node["metric"]: node["threshold"] for node in _evidence.CONTRACT_CARDS["prism_fep"]["nodes"]}
DEFAULT_CYCLE_CLOSURE_LIMIT_KCAL: float = _fep_limits["cycle_closure_error_kcal_mol"]
DEFAULT_MAX_EDGE_UNCERTAINTY_KCAL: float = 1.0
DEFAULT_MIN_OVERLAP_THRESHOLD: float = _fep_limits["phase_space_overlap"]
DEFAULT_FEP_HYSTERESIS_LIMIT_KCAL: float = _fep_limits["fep_hysteresis_kcal_mol"]
DEFAULT_MAX_CHARGE_CHANGE: float = _fep_limits["abs_net_charge_change"]

_SAFE_TITLE_RE = re.compile(r"[^A-Za-z0-9_]+")
_GRO_TIME_RE = re.compile(r"\bt\s*=\s*([0-9eE+\-.]+)", re.IGNORECASE)
_MAX_FORCE_RE = re.compile(r"Maximum\s+force\s*=\s*([0-9eE+\-.]+)", re.IGNORECASE)
_FMAX_EQ_RE = re.compile(r"\bFmax\s*=\s*([0-9eE+\-.]+)", re.IGNORECASE)
_EM_NOT_CONVERGED_RE = re.compile(r"did\s+not\s+reach\s+the\s+requested\s+Fmax", re.IGNORECASE)
_FORBIDDEN_LOG_PATTERNS: dict[str, re.Pattern[str]] = {
    "LOG_LINCS_WARNING": re.compile(r"LINCS\s+warning", re.IGNORECASE),
    "LOG_NAN": re.compile(r"\bNaN\b"),
    "LOG_STEP_SIZE_TOO_SMALL": re.compile(r"step\s+size\s+too\s+small", re.IGNORECASE),
}
_XVG_SERIES_RE = re.compile(r"^@\s*s(\d+)\s+legend\s+\"(.*)\"\s*$", re.IGNORECASE)
_XVG_YAXIS_RE = re.compile(r"^@\s*yaxis\s+label\s+\"(.*)\"\s*$", re.IGNORECASE)
_XVG_SUBTITLE_RE = re.compile(r"^@\s*subtitle\s+\"(.*)\"\s*$", re.IGNORECASE)
_FLOAT_TOKEN_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

_BASE_AMINO_ACIDS = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
        "ASH",
        "ASX",
        "CYM",
        "CYX",
        "GLH",
        "GLX",
        "HID",
        "HIE",
        "HIP",
        "HSD",
        "HSE",
        "HSP",
        "LYN",
        "MSE",
        "SEC",
        "PYL",
        "SEP",
        "TPO",
        "PTR",
        "ACE",
        "NME",
        "NHE",
        "NH2",
        "FOR",
    }
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_finite_float_str(token: str) -> bool:
    try:
        return math.isfinite(float(token))
    except ValueError:
        return False


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _clean_title(raw: str, fallback: str = "LIG") -> str:
    cleaned = _SAFE_TITLE_RE.sub("_", raw.strip()).strip("_")[:16]
    if not cleaned or not cleaned[0].isalpha():
        fb = _SAFE_TITLE_RE.sub("_", fallback.strip()).strip("_")[:16] or "LIG"
        cleaned = fb if fb[0].isalpha() else f"L_{fb}"[:16]
    return cleaned


def _split_raw_sdf_records(raw: str) -> list[str]:
    """Split raw SDF text on '$$$$' while preserving blank first title lines."""
    parts = raw.split("$$$$")
    records: list[str] = []
    for idx, part in enumerate(parts):
        if not part.strip():
            continue
        rec = part
        if idx > 0:
            if rec.startswith("\r\n"):
                rec = rec[2:]
            elif rec.startswith("\n"):
                rec = rec[1:]
        records.append(rec)
    return records


def _parse_sdf_record_atoms(block: str) -> tuple[list[tuple[str, float, float, float]], str]:
    """Parse ``[(symbol, x_A, y_A, z_A), ...]`` and raw title from one V2000/V3000 record."""
    lines = block.splitlines()
    if len(lines) < 4:
        raise ValueError("SDF record has fewer than 4 header/counts lines")
    title = lines[0]
    counts = lines[3]
    coords: list[tuple[str, float, float, float]] = []

    if "V3000" in counts.upper():
        in_atoms = False
        found_atoms = False
        for line in lines[4:]:
            s = line.strip()
            if s == "M  V30 BEGIN ATOM":
                in_atoms = True
                found_atoms = True
                continue
            if s == "M  V30 END ATOM":
                break
            if in_atoms and s.startswith("M  V30"):
                parts = s.split()
                if len(parts) < 7:
                    raise ValueError(f"Malformed V3000 atom line: {line!r}")
                x, y, z = float(parts[4]), float(parts[5]), float(parts[6])
                if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                    raise ValueError(f"Non-finite V3000 coordinates in {line!r}")
                coords.append((parts[3].strip(), x, y, z))
        if not found_atoms:
            raise ValueError("V3000 SDF record missing 'M  V30 BEGIN ATOM'")
        return coords, title

    n_atoms: int | None = None
    try:
        n_atoms = int(counts[0:3].strip())
    except ValueError:
        parts = counts.split()
        if parts:
            try:
                n_atoms = int(parts[0])
            except ValueError:
                n_atoms = None
    if n_atoms is None or n_atoms <= 0:
        raise ValueError(f"Unreadable V2000 atom count line: {counts!r}")
    if len(lines) < 4 + n_atoms:
        raise ValueError(f"Truncated V2000 atom block: expected {n_atoms} atoms")

    for line in lines[4 : 4 + n_atoms]:
        sym = ""
        x = y = z = 0.0
        parsed_fixed = False
        if len(line) >= 34:
            try:
                x = float(line[0:10].strip())
                y = float(line[10:20].strip())
                z = float(line[20:30].strip())
                sym = line[31:34].strip()
                parsed_fixed = bool(sym)
            except ValueError:
                parsed_fixed = False
        if not parsed_fixed:
            parts = line.split()
            if len(parts) < 4:
                raise ValueError(f"Malformed V2000 atom line: {line!r}")
            x, y, z, sym = float(parts[0]), float(parts[1]), float(parts[2]), parts[3].strip()
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise ValueError(f"Non-finite V2000 coordinates in {line!r}")
        coords.append((sym, x, y, z))
    return coords, title


def sanitize_ligand_sdf(
    sdf_path: str | Path,
    out_path: str | Path | None = None,
    *,
    fallback_name: str = "LIG",
) -> dict[str, Any]:
    """Repair blank/unsafe SDF title lines on V2000/V3000 records and check H & 3D z-spread.

    Prevents PRISM's word-boundary name standardizer from substituting empty titles into
    fixed-width ``.gro`` coordinate columns (``'IG  L'``). Never mutates ``sdf_path`` in-place
    unless ``out_path`` explicitly resolves to ``sdf_path``.
    """
    src = Path(sdf_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Ligand SDF not found: {src}")
    raw = src.read_text(encoding="utf-8", errors="replace")
    if not raw.strip():
        raise ValueError(f"Ligand SDF is empty: {src}")

    records = _split_raw_sdf_records(raw)
    if not records:
        raise ValueError(f"No SDF molecule records found in {src}")

    repaired_records: list[str] = []
    safe_titles: list[str] = []
    titles_repaired = 0
    total_atoms = 0
    hydrogen_count = 0
    max_z_spread = 0.0
    elements: set[str] = set()

    for idx, rec in enumerate(records):
        lines = rec.splitlines()
        coords, orig_title = _parse_sdf_record_atoms(rec)
        if not coords:
            raise ValueError(f"SDF record {idx} contains zero atoms")
        total_atoms += len(coords)
        zs = [c[3] for c in coords]
        z_spread = max(zs) - min(zs)
        max_z_spread = max(max_z_spread, z_spread)
        for sym, _, _, _ in coords:
            norm_sym = sym[0].upper() + sym[1:].lower() if sym else ""
            if norm_sym:
                elements.add(norm_sym)
            if sym.upper() == "H":
                hydrogen_count += 1

        desired_fb = fallback_name if len(records) == 1 else f"{fallback_name}{idx + 1}"
        safe_title = _clean_title(orig_title, fallback=desired_fb)
        safe_titles.append(safe_title)
        if orig_title.strip() != safe_title or orig_title != safe_title:
            if orig_title.strip() != safe_title:
                titles_repaired += 1
            lines[0] = safe_title
        repaired_records.append("\n".join(lines) + "\n$$$$")

    source_sha = _sha256_file(src)
    written = out_path is not None
    if out_path is not None:
        dest = Path(out_path).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("\n".join(repaired_records) + "\n", encoding="utf-8")
        out_sha = _sha256_file(dest)
    else:
        dest = src
        out_sha = source_sha

    return {
        "schema": SDF_SANITIZATION_SCHEMA,
        "source_path": str(src),
        "source_sha256": source_sha,
        "output_path": str(dest),
        "output_sha256": out_sha,
        "record_count": len(records),
        "total_atoms": total_atoms,
        "hydrogen_count": hydrogen_count,
        "elements": sorted(elements),
        "has_explicit_hydrogens": hydrogen_count > 0,
        "z_spread": round(max_z_spread, 6),
        "is_3d": max_z_spread >= DEFAULT_MIN_Z_SPREAD_A,
        "z_span_threshold_A": DEFAULT_MIN_Z_SPREAD_A,
        "titles_repaired": titles_repaired,
        "safe_titles": safe_titles,
        "written": written,
    }


def validate_gro_integrity(gro_path: str | Path) -> dict[str, Any]:
    """Fixed-column GROMACS ``.gro`` validator (supports single- and multi-frame ``.gro``).

    Validates atom count headers, fixed-width integer/float columns ``[0:5]``, ``[15:20]``,
    ``[20:28]``, ``[28:36]``, ``[36:44]`` (catching ``'IG  L'`` column corruption), and box
    vector lines (``3`` or ``9`` finite floats).
    """
    path = Path(gro_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"GRO file not found: {path}")

    file_sha = _sha256_file(path)
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    while raw_lines and not raw_lines[-1].strip():
        raw_lines.pop()

    bad_lines: list[dict[str, Any]] = []
    if len(raw_lines) < 3:
        bad_lines.append(
            {"line": max(1, len(raw_lines)), "reason": "truncated_gro", "text": "\n".join(raw_lines)[:60]}
        )
        return {
            "schema": GRO_VALIDATION_SCHEMA,
            "path": str(path),
            "sha256": file_sha,
            "declared_atoms": 0,
            "frame_count": 0,
            "valid": False,
            "errors": bad_lines,
        }

    try:
        declared_atoms = int(raw_lines[1].strip())
    except ValueError:
        bad_lines.append({"line": 2, "reason": "corrupted_atom_count", "text": raw_lines[1][:60]})
        return {
            "schema": GRO_VALIDATION_SCHEMA,
            "path": str(path),
            "sha256": file_sha,
            "declared_atoms": 0,
            "frame_count": 0,
            "valid": False,
            "errors": bad_lines,
        }

    if declared_atoms <= 0:
        bad_lines.append({"line": 2, "reason": "non_positive_atom_count", "text": raw_lines[1][:60]})
        return {
            "schema": GRO_VALIDATION_SCHEMA,
            "path": str(path),
            "sha256": file_sha,
            "declared_atoms": declared_atoms,
            "frame_count": 0,
            "valid": False,
            "errors": bad_lines,
        }

    frame_span = declared_atoms + 3
    if len(raw_lines) % frame_span != 0:
        bad_lines.append(
            {
                "line": len(raw_lines),
                "reason": "atom_count_mismatch",
                "text": f"declared={declared_atoms}, total_lines={len(raw_lines)}",
            }
        )
        frame_count = max(1, len(raw_lines) // frame_span)
    else:
        frame_count = len(raw_lines) // frame_span

    for frame_idx in range(frame_count):
        base = frame_idx * frame_span
        if base + 2 >= len(raw_lines):
            break
        try:
            frame_atoms = int(raw_lines[base + 1].strip())
        except ValueError:
            bad_lines.append(
                {"line": base + 2, "reason": "corrupted_atom_count", "text": raw_lines[base + 1][:60]}
            )
            break
        if frame_atoms != declared_atoms:
            bad_lines.append(
                {
                    "line": base + 2,
                    "reason": "inconsistent_frame_atom_count",
                    "text": f"frame_atoms={frame_atoms}, expected={declared_atoms}",
                }
            )
            break

        atom_end = min(len(raw_lines) - 1, base + 2 + declared_atoms)
        for offset, line in enumerate(raw_lines[base + 2 : atom_end]):
            line_no = base + 3 + offset
            if len(line) < 44:
                bad_lines.append({"line": line_no, "reason": "short_line", "text": line[:60]})
            else:
                try:
                    int(line[0:5].strip())
                    resname = line[5:10].strip()
                    atom_name = line[10:15].strip()
                    int(line[15:20].strip())
                    x = float(line[20:28].strip())
                    y = float(line[28:36].strip())
                    z = float(line[36:44].strip())
                    if not resname or not atom_name:
                        raise ValueError("blank residue or atom name")
                    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                        raise ValueError("non-finite coordinate")
                except ValueError:
                    bad_lines.append({"line": line_no, "reason": "corrupted_columns", "text": line[:60]})
            if len(bad_lines) >= 10:
                break

        box_idx = base + 2 + declared_atoms
        if box_idx < len(raw_lines):
            box_line = raw_lines[box_idx]
            box_parts = box_line.split()
            box_ok = len(box_parts) in {3, 9} and all(_is_finite_float_str(tok) for tok in box_parts)
            if not box_ok:
                bad_lines.append(
                    {"line": box_idx + 1, "reason": "corrupted_box_vector", "text": box_line[:60]}
                )
        if len(bad_lines) >= 10:
            break

    return {
        "schema": GRO_VALIDATION_SCHEMA,
        "path": str(path),
        "sha256": file_sha,
        "declared_atoms": declared_atoms,
        "frame_count": frame_count if not bad_lines else 0,
        "valid": not bad_lines,
        "errors": bad_lines,
    }


def verify_sdf_matches_gro(
    sdf_path: str | Path,
    gro_path: str | Path,
    *,
    tol_A: float = DEFAULT_SDF_GRO_TOL_A,
) -> dict[str, Any]:
    """Verify atom count, element prefix order, and 3D displacement ``<= tol_A`` (``nm -> Å``)."""
    sdf_p = Path(sdf_path).expanduser().resolve()
    gro_p = Path(gro_path).expanduser().resolve()
    if not sdf_p.is_file():
        raise FileNotFoundError(f"SDF file not found: {sdf_p}")
    if not gro_p.is_file():
        raise FileNotFoundError(f"GRO file not found: {gro_p}")

    errors: list[dict[str, Any]] = []
    gro_chk = validate_gro_integrity(gro_p)
    if not gro_chk["valid"]:
        errors.append(
            {
                "code": "CORRUPTED_GRO",
                "message": f"GRO failed column integrity check: {gro_chk['errors'][:3]}",
            }
        )
        return {
            "schema": SDF_GRO_MATCH_SCHEMA,
            "sdf": str(sdf_p),
            "gro": str(gro_p),
            "gro_sha256": gro_chk["sha256"],
            "valid": False,
            "ok": False,
            "sdf_atoms": 0,
            "gro_atoms": gro_chk["declared_atoms"],
            "atoms": gro_chk["declared_atoms"],
            "tol_A": float(tol_A),
            "max_displacement_A": None,
            "errors": errors,
        }

    records = _split_raw_sdf_records(sdf_p.read_text(encoding="utf-8", errors="replace"))
    if not records:
        raise ValueError(f"No SDF records found in {sdf_p}")
    sdf_atoms_raw, _ = _parse_sdf_record_atoms(records[0])
    sdf_atoms = [(sym.upper(), x, y, z) for sym, x, y, z in sdf_atoms_raw]

    gro_lines = gro_p.read_text(encoding="utf-8", errors="replace").splitlines()
    n_gro = int(gro_lines[1].strip())
    gro_atoms: list[tuple[str, float, float, float]] = []
    for line in gro_lines[2 : 2 + n_gro]:
        atom_name = line[10:15].strip()
        letters = re.sub(r"[^A-Za-z]", "", atom_name).upper()
        gx = 10.0 * float(line[20:28].strip())
        gy = 10.0 * float(line[28:36].strip())
        gz = 10.0 * float(line[36:44].strip())
        gro_atoms.append((letters, gx, gy, gz))

    if len(sdf_atoms) != len(gro_atoms):
        errors.append(
            {
                "code": "ATOM_COUNT_MISMATCH",
                "message": f"SDF has {len(sdf_atoms)} atoms vs GRO {len(gro_atoms)} atoms.",
            }
        )

    max_shift = 0.0
    if not errors:
        for idx, ((s_sym, sx, sy, sz), (g_sym, gx, gy, gz)) in enumerate(
            zip(sdf_atoms, gro_atoms, strict=True)
        ):
            if not g_sym.startswith(s_sym):
                errors.append(
                    {
                        "code": "ELEMENT_ORDER_MISMATCH",
                        "atom_index": idx,
                        "message": f"Atom {idx} element mismatch: SDF {s_sym!r} vs GRO {g_sym!r}.",
                    }
                )
                break
            dist = math.sqrt((sx - gx) ** 2 + (sy - gy) ** 2 + (sz - gz) ** 2)
            max_shift = max(max_shift, dist)

        if not errors and max_shift > float(tol_A):
            errors.append(
                {
                    "code": "COORDINATE_DRIFT_EXCEEDED",
                    "max_displacement_A": round(max_shift, 5),
                    "tol_A": float(tol_A),
                    "message": f"Max 3D displacement {max_shift:.5f} A exceeds tolerance {float(tol_A):.5f} A.",
                }
            )

    ok = len(errors) == 0
    return {
        "schema": SDF_GRO_MATCH_SCHEMA,
        "sdf": str(sdf_p),
        "gro": str(gro_p),
        "gro_sha256": gro_chk["sha256"],
        "valid": ok,
        "ok": ok,
        "sdf_atoms": len(sdf_atoms),
        "gro_atoms": len(gro_atoms),
        "atoms": len(gro_atoms),
        "tol_A": float(tol_A),
        "max_displacement_A": round(max_shift, 5),
        "errors": errors,
    }


def _stage_sibling_mdps(md_dir: Path) -> list[str]:
    """Copy PRISM sibling ``../mdps/*.mdp`` files into ``md_dir`` when absent locally."""
    staged: list[str] = []
    sibling_mdps = md_dir.parent / "mdps"
    if not sibling_mdps.is_dir():
        return staged
    for src in sorted(sibling_mdps.glob("*.mdp")):
        dest = md_dir / src.name
        if not dest.exists():
            shutil.copy2(src, dest)
            staged.append(src.name)
    return staged


def _ensure_ligand_posre_include(md_dir: Path, ligand_resname: str = "LIG") -> dict[str, Any]:
    """Ensure ``#ifdef POSRES`` ``#include "posre_<LIG>.itp"`` is present in ligand ``.itp``."""
    search_dirs: list[Path] = [md_dir]
    for sibling in (
        md_dir.parent / f"{ligand_resname}.amb2gmx",
        md_dir.parent / f"{ligand_resname.lower()}.amb2gmx",
        *sorted(md_dir.parent.glob("*.amb2gmx")),
        *sorted(md_dir.glob("*.amb2gmx")),
    ):
        if sibling.is_dir() and sibling not in search_dirs:
            search_dirs.append(sibling)

    posre_names = (
        f"posre_{ligand_resname}.itp",
        f"posre_{ligand_resname.lower()}.itp",
        "posre_LIG.itp",
        "posre_lig.itp",
    )
    posre_file: Path | None = None
    for directory in search_dirs:
        existing = {p.name: p for p in directory.iterdir() if p.is_file()}
        posre_file = next((existing[name] for name in posre_names if name in existing), None)
        if posre_file is not None:
            break
    if posre_file is None:
        return {"status": "no_posre_file_found", "patched": False}

    itp_names = (
        f"{ligand_resname}.itp",
        f"{ligand_resname.lower()}.itp",
        "LIG.itp",
        "lig.itp",
        "topol.top",
    )
    itp_candidates: list[Path] = []
    ordered_dirs = [posre_file.parent, *(d for d in search_dirs if d != posre_file.parent)]
    for directory in ordered_dirs:
        for name in itp_names:
            candidate = directory / name
            if candidate.is_file() and candidate not in itp_candidates:
                itp_candidates.append(candidate)

    for target in itp_candidates:
        text = target.read_text(encoding="utf-8", errors="replace")
        if posre_file.name in text:
            return {
                "status": "already_included",
                "target": str(target),
                "posre": str(posre_file),
                "patched": False,
            }

    for target in itp_candidates:
        if target.suffix.lower() == ".itp":
            text = target.read_text(encoding="utf-8", errors="replace")
            block = (
                "\n; Staged by PRISM GROMACS 2026 guard\n"
                "#ifdef POSRES\n"
                f'#include "{posre_file.name}"\n'
                "#endif\n"
            )
            target.write_text(text.rstrip() + "\n" + block, encoding="utf-8")
            return {
                "status": "patched_ligand_itp",
                "target": str(target),
                "posre": str(posre_file),
                "patched": True,
            }

    return {"status": "no_ligand_itp_found", "posre": str(posre_file), "patched": False}


def _trajectory_stride(text: str, steps: int, dt_ps: float, frames: int) -> tuple[str, int]:
    """Preserve finer sampling and unify legacy GROMACS compressed-output aliases."""
    if not math.isfinite(dt_ps) or dt_ps <= 0:
        raise ValueError("Production time step must be positive and finite")
    pattern = re.compile(r"(?im)^[ \t]*(?:nstxtcout|nstxout[-_]compressed)[ \t]*=[ \t]*(-?\d+)[^\n]*$")
    old = [int(v) for v in pattern.findall(text) if int(v) > 0]
    stride = max(1, min(steps // frames, int(10 / dt_ps), *old))
    text = pattern.sub("", text).rstrip()
    return text + f"\nnstxout-compressed = {stride}\n", stride


def patch_gromacs2026_md_dir(
    md_dir: str | Path,
    *,
    ligand_resname: str = "LIG",
    gmx_bin: str = "gmx",
    em_pme: str = "cpu",
    prod_ns: float | None = None,
    staged_equilibration: bool = False,
) -> dict[str, Any]:
    """Harden a generated PRISM MD directory for GROMACS 2026 live-GPU execution."""
    root = Path(md_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"MD directory not found: {root}")
    if em_pme not in {"cpu", "gpu"}:
        raise ValueError("em_pme must be 'cpu' or 'gpu'")

    staged_mdps = _stage_sibling_mdps(root)
    posre_info = _ensure_ligand_posre_include(root, ligand_resname=ligand_resname)

    # Stock soluble-system restraints use literal constants. Keep macros if
    # the topology consumes them, including membrane and customized ITPs.
    unused = {"POSRES_FC_BB", "POSRES_FC_SC"}
    for topology in (root / "topol.top", *root.rglob("*.itp")):
        if topology.is_file():
            text = topology.read_text(encoding="utf-8", errors="replace")
            unused = {key for key in unused if key not in text}
    removed = set()
    for filename in ("em.mdp", "minim.mdp", "nvt.mdp", "npt.mdp"):
        path = root / filename
        if not path.is_file():
            continue
        original = text = path.read_text(encoding="utf-8")
        for key in unused:
            text, count = re.subn(rf"(?im)^([ \t]*define[ \t]*=[^;\n]*?)[ \t]+-D{key}=[^;\s]+", r"\1", text)
            if count:
                removed.add(key)
        if text != original:
            path.write_text(text, encoding="utf-8")

    mdp_patched = False
    md_nsteps: int | None = None
    trajectory_stride: int | None = None
    md_mdp = root / "md.mdp"
    if prod_ns is not None and md_mdp.is_file():
        if prod_ns <= 0 or not math.isfinite(prod_ns):
            raise ValueError("prod_ns must be finite and positive")
        text = md_mdp.read_text(encoding="utf-8", errors="replace")
        dt_match = re.search(r"(?im)^\s*dt\s*=\s*([0-9.eE+-]+)", text)
        dt_ps = float(dt_match.group(1)) if dt_match else 0.002
        if not math.isfinite(dt_ps) or dt_ps <= 0:
            raise ValueError("Invalid production time step")
        md_nsteps = max(1, round((prod_ns * 1000.0) / dt_ps))
        if re.search(r"(?im)^\s*nsteps\s*=", text):
            new_text = re.sub(r"(?im)^(\s*nsteps\s*=\s*)-?[0-9]+", rf"\g<1>{md_nsteps}", text)
        else:
            new_text = text.rstrip() + f"\nnsteps = {md_nsteps}\n"
        new_text, trajectory_stride = _trajectory_stride(new_text, md_nsteps, dt_ps, 100)
        md_mdp.write_text(new_text, encoding="utf-8")
        mdp_patched = True

    from prism.md_stages import render_driver, write_release_stages

    release_steps = write_release_stages(root) if staged_equilibration else {}
    gro_candidates = ("solv_ions.gro", "complex_solv_ions.gro", "system.gro", "complex.gro")
    start_gro = next((name for name in gro_candidates if (root / name).is_file()), "solv_ions.gro")
    em_mdp = next((name for name in ("em.mdp", "minim.mdp") if (root / name).is_file()), "em.mdp")
    script_path = root / "run_md_gmx2026.sh"
    script_path.write_text(render_driver(
        binary=gmx_bin, em_mdp=em_mdp, em_pme=em_pme, start_gro=start_gro, taper=bool(release_steps)
    ), encoding="utf-8")
    script_path.chmod(0o755)

    return {
        "schema": GMX2026_MD_PATCH_SCHEMA,
        "md_dir": str(root),
        "staged_mdps": staged_mdps,
        "posre": posre_info,
        "md_mdp_patched": mdp_patched,
        "removed_unused_restraint_macros": sorted(removed),
        "md_nsteps": md_nsteps,
        "trajectory_stride_steps": trajectory_stride,
        "staged_equilibration": bool(release_steps),
        "npt_stage_steps": release_steps,
        "script_path": str(script_path),
        "script_sha256": _sha256_file(script_path),
        "em_pme": em_pme,
        "start_gro": start_gro,
    }


def enforce_invariant_dummy_masses(hybrid_itp: str | Path) -> dict[str, Any]:
    """Keep dummy-atom (``DUM_*``) masses invariant across state A/B in ``[ atoms ]`` of ``hybrid.itp``.

    Backs up the untouched PRISM file to ``.itp.prism_original`` before patching so
    GROMACS 2026 allows ``-update gpu``.
    """
    path = Path(hybrid_itp).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Hybrid ITP not found: {path}")

    source_sha = _sha256_file(path)
    in_atoms = False
    out_lines: list[str] = []
    changes: list[dict[str, Any]] = []

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        clean, sep, comment = line.partition(";")
        stripped = clean.strip()
        if stripped.startswith("["):
            in_atoms = stripped.replace(" ", "").lower() == "[atoms]"
        vals = stripped.split()
        if in_atoms and len(vals) >= 11 and vals[0].isdigit():
            type_a, type_b = vals[1], vals[8]
            mass_a, mass_b = float(vals[7]), float(vals[10])
            if abs(mass_a - mass_b) > 1e-6 and (type_a.startswith("DUM_") ^ type_b.startswith("DUM_")):
                if type_a.startswith("DUM_"):
                    vals[7] = vals[10]
                    new_mass = mass_b
                else:
                    vals[10] = vals[7]
                    new_mass = mass_a
                changes.append(
                    {
                        "index": int(vals[0]),
                        "atom": vals[4],
                        "type_a": type_a,
                        "type_b": type_b,
                        "mass_a": mass_a,
                        "mass_b": mass_b,
                        "new_mass": new_mass,
                    }
                )
                padded = (
                    f"{int(vals[0]):6d} {vals[1]:>12s} {int(vals[2]):6d} {vals[3]:>6s} "
                    f"{vals[4]:>6s} {int(vals[5]):6d} {float(vals[6]):10.6f} {float(vals[7]):10.5f}  "
                    f"{vals[8]:>12s} {float(vals[9]):10.6f} {float(vals[10]):10.5f}"
                )
                line = f"{padded} ;{comment}" if sep else padded
        out_lines.append(line)

    backup = path.with_suffix(".itp.prism_original")
    if changes:
        if not backup.exists():
            backup.write_bytes(path.read_bytes())
        path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    return {
        "schema": FEP_INVARIANT_MASS_SCHEMA,
        "path": str(path),
        "backup_path": str(backup) if backup.exists() else None,
        "source_sha256": source_sha,
        "patched_sha256": _sha256_file(path),
        "changed_atoms": len(changes),
        "changes": changes,
    }


FEP_INVARIANT_BOND_SCHEMA = "md-prism-fep-invariant-bonds/1"


def enforce_invariant_vanishing_bond_lengths(hybrid_itp: str | Path) -> dict[str, Any]:
    """Keep equilibrium bond lengths/angles invariant when force constants vanish in A or B.

    In GROMACS dual-topology FEP, setting ``b0_B = 0.0`` alongside ``kb_B = 0.0`` shrinks the
    equilibrium bond length ``b0(lambda) = (1 - lambda) * b0_A`` toward ``0 nm`` as
    ``lambda -> 1``, creating a massive spurious harmonic cliff (~250 kJ/mol) at the endpoints
    that collapses MBAR phase-space overlap to ``~0.0001``. Preserving ``b0_B = b0_A`` while
    scaling only ``kb -> 0`` eliminates this endpoint catastrophe cleanly.
    """
    path = Path(hybrid_itp).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Hybrid ITP not found: {path}")

    source_sha = _sha256_file(path)
    section = ""
    out_lines: list[str] = []
    changes: list[dict[str, Any]] = []

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        clean, sep, comment = line.partition(";")
        stripped = clean.strip()
        if stripped.startswith("["):
            section = stripped.replace(" ", "").lower()
            out_lines.append(line)
            continue
        vals = stripped.split()
        if section == "[bonds]" and len(vals) >= 7 and vals[0].isdigit() and vals[1].isdigit():
            try:
                b0_a, kb_a = float(vals[3]), float(vals[4])
                b0_b, kb_b = float(vals[5]), float(vals[6])
            except ValueError:
                out_lines.append(line)
                continue
            fixed = False
            if abs(kb_b) < 1e-12 and abs(b0_b) < 1e-12 and b0_a > 1e-6:
                vals[5] = vals[3]
                fixed = True
            elif abs(kb_a) < 1e-12 and abs(b0_a) < 1e-12 and b0_b > 1e-6:
                vals[3] = vals[5]
                fixed = True
            if fixed:
                changes.append(
                    {
                        "section": "bonds",
                        "atoms": [int(vals[0]), int(vals[1])],
                        "b0_a": float(vals[3]),
                        "kb_a": kb_a,
                        "b0_b": float(vals[5]),
                        "kb_b": kb_b,
                    }
                )
                padded = (
                    f"{int(vals[0]):6d} {int(vals[1]):6d} {int(vals[2]):6d} "
                    f"{float(vals[3]):12.6e} {float(vals[4]):12.6e} "
                    f"{float(vals[5]):12.6e} {float(vals[6]):12.6e}"
                )
                line = f"{padded} ;{comment}" if sep else padded
        elif section == "[angles]" and len(vals) >= 8 and vals[0].isdigit() and vals[1].isdigit() and vals[2].isdigit():
            try:
                th_a, kth_a = float(vals[4]), float(vals[5])
                th_b, kth_b = float(vals[6]), float(vals[7])
            except ValueError:
                out_lines.append(line)
                continue
            fixed = False
            if abs(kth_b) < 1e-12 and abs(th_b) < 1e-12 and th_a > 1e-6:
                vals[6] = vals[4]
                fixed = True
            elif abs(kth_a) < 1e-12 and abs(th_a) < 1e-12 and th_b > 1e-6:
                vals[4] = vals[6]
                fixed = True
            if fixed:
                changes.append(
                    {
                        "section": "angles",
                        "atoms": [int(vals[0]), int(vals[1]), int(vals[2])],
                        "th0_a": float(vals[4]),
                        "kth_a": kth_a,
                        "th0_b": float(vals[6]),
                        "kth_b": kth_b,
                    }
                )
                padded = (
                    f"{int(vals[0]):6d} {int(vals[1]):6d} {int(vals[2]):6d} {int(vals[3]):6d} "
                    f"{float(vals[4]):12.6e} {float(vals[5]):12.6e} "
                    f"{float(vals[6]):12.6e} {float(vals[7]):12.6e}"
                )
                line = f"{padded} ;{comment}" if sep else padded
        out_lines.append(line)

    backup = path.with_suffix(".itp.prism_original")
    if changes:
        if not backup.exists():
            backup.write_bytes(path.read_bytes())
        path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    return {
        "schema": FEP_INVARIANT_BOND_SCHEMA,
        "path": str(path),
        "backup_path": str(backup) if backup.exists() else None,
        "source_sha256": source_sha,
        "patched_sha256": _sha256_file(path),
        "changed_terms": len(changes),
        "changes": changes,
    }


def audit_hybrid_topology_l0(hybrid_itp: str | Path) -> dict[str, Any]:
    """First-principles L0 pre-flight topology audit for alchemical hybrid ITPs.

    Verifies four physical invariants required for unbiased RBFE free energies
    (Boresch & Karplus 1999; Mey et al., LiveCoMS 2020; Fleck et al., JCTC 2021):
      1. Boresch-Karplus dummy-bridge separability: every connected component of
         dummy atoms in State A (and State B) has at most ONE active (k > 0) bond
         to real atoms (tree/pendant attachment, never bridging >= 2 real atoms).
      2. Zero teleported real-real bonds: no bond between two atoms that are real
         in both State A and State B toggles force constant between 0 and > 0.
      3. Zero vanishing-bond zero-length cliffs: no bond with k = 0 has b0 = 0.
      4. Net charge conservation within the pillar tolerance and near-integer endpoint charge.
    """
    path = Path(hybrid_itp).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Hybrid ITP not found: {path}")

    atoms: dict[int, tuple[bool, bool, float, float]] = {}  # idx -> (dumA, dumB, qA, qB)
    bonds: list[tuple[int, int, float, float, float, float]] = []
    section: str | None = None

    reasons: list[str] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8", errors="strict").splitlines(), 1):
        code = raw.split(";", 1)[0].strip()
        if not code or code.startswith("#"):
            continue
        if code.startswith("[") and code.endswith("]"):
            section = code[1:-1].strip().lower()
            continue
        parts = code.split()
        if section == "atoms":
            try:
                if not 7 <= len(parts) <= 11:
                    raise ValueError
                idx = int(parts[0])
                t_a = parts[1]
                t_b = parts[8] if len(parts) >= 9 else t_a
                q_a = float(parts[6])
                q_b = float(parts[9]) if len(parts) >= 10 else q_a
                masses = [float(parts[k]) for k in (7, 10) if k < len(parts)]
                if (idx <= 0 or idx in atoms or not all(map(math.isfinite, (q_a, q_b, *masses)))
                        or any(m < 0 for m in masses)):
                    raise ValueError
            except ValueError:
                reasons.append(f"INVALID_HYBRID_ATOM:{line_no}")
                continue
            dum_a, dum_b = t_a.upper().startswith("DUM"), t_b.upper().startswith("DUM")
            if (dum_a and abs(q_a) > 1e-6) or (dum_b and abs(q_b) > 1e-6):
                reasons.append(f"CHARGED_DUMMY:{idx}")
            atoms[idx] = (dum_a, dum_b, q_a, q_b)
        elif section == "bonds":
            # PRISM writes explicit endpoint parameters. A force-field
            # lookup or a different functional form cannot be audited here.
            try:
                if len(parts) not in (5, 7) or int(parts[2]) != 1:
                    raise ValueError
                i, j = int(parts[0]), int(parts[1])
                b_a, k_a = float(parts[3]), float(parts[4])
                b_b, k_b = (float(parts[5]), float(parts[6])) if len(parts) == 7 else (b_a, k_a)
                if i == j or not all(math.isfinite(x) and x >= 0 for x in (b_a, k_a, b_b, k_b)):
                    raise ValueError
            except ValueError:
                reasons.append(f"INVALID_HYBRID_BOND:{line_no}")
                continue
            bonds.append((i, j, b_a, k_a, b_b, k_b))

    if not atoms or sorted(atoms) != list(range(1, len(atoms) + 1)):
        reasons.append("INVALID_HYBRID_ATOM_SET")
    if len(atoms) > 1 and not bonds:
        reasons.append("MISSING_HYBRID_BONDS")
    if any(i not in atoms or j not in atoms for i, j, *_ in bonds):
        reasons.append("UNKNOWN_HYBRID_BOND_ATOM")
    q_a_tot = math.fsum(v[2] for v in atoms.values())
    q_b_tot = math.fsum(v[3] for v in atoms.values())
    for endpoint, charge in (("A", q_a_tot), ("B", q_b_tot)):
        if abs(round(charge - round(charge), 12)) > DEFAULT_MAX_CHARGE_CHANGE:
            reasons.append(f"NONINTEGER_ENDPOINT_CHARGE:{endpoint}:{charge:+.5f}")
    # Avoid a representation-dependent veto at exactly the published limit.
    net_charge_change = round(q_b_tot - q_a_tot, 12)

    dummy_bridges: list[dict[str, Any]] = []
    for state_idx, state_name in ((0, "A"), (1, "B")):
        dum_nodes = {u for u, info in atoms.items() if info[state_idx]}
        if not dum_nodes:
            continue
        adj: dict[int, list[int]] = {u: [] for u in dum_nodes}
        real_links: dict[int, list[int]] = {u: [] for u in dum_nodes}
        for i, j, _ba, k_a, _bb, k_b in bonds:
            k = k_a if state_idx == 0 else k_b
            if k <= 0.0:
                continue
            if i in dum_nodes and j in dum_nodes:
                adj[i].append(j)
                adj[j].append(i)
            elif i in dum_nodes and j in atoms and j not in dum_nodes:
                real_links[i].append(j)
            elif j in dum_nodes and i in atoms and i not in dum_nodes:
                real_links[j].append(i)
        visited: set[int] = set()
        for u in sorted(dum_nodes):
            if u in visited:
                continue
            comp: list[int] = []
            stack = [u]
            visited.add(u)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in adj[cur]:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            links = [[d, r] for d in sorted(comp) for r in sorted(real_links[d])]
            if len(links) >= 2:
                dummy_bridges.append(
                    {
                        "state": state_name,
                        "dummy_component_size": len(comp),
                        "dummy_atoms": sorted(comp)[:8],
                        "real_attachments": links[:8],
                        "attachment_count": len(links),
                    }
                )

    teleported_real_bonds: list[list[int]] = []
    zero_length_vanishing_bonds: list[list[int]] = []
    for i, j, b_a, k_a, b_b, k_b in bonds:
        ia = atoms.get(i)
        ja = atoms.get(j)
        if ia and ja and (not ia[0]) and (not ia[1]) and (not ja[0]) and (not ja[1]):
            if (k_a > 0.0) != (k_b > 0.0):
                teleported_real_bonds.append([i, j])
        if (abs(k_b) < 1e-12 and abs(b_b) < 1e-12 and b_a > 1e-6) or (
            abs(k_a) < 1e-12 and abs(b_a) < 1e-12 and b_b > 1e-6
        ):
            zero_length_vanishing_bonds.append([i, j])

    if dummy_bridges:
        reasons.append(f"BORESCH_KARPLUS_DUMMY_BRIDGE:{len(dummy_bridges)}")
    if teleported_real_bonds:
        reasons.append(f"TELEPORTED_REAL_BOND:{len(teleported_real_bonds)}")
    if zero_length_vanishing_bonds:
        reasons.append(f"ZERO_LENGTH_VANISHING_BOND:{len(zero_length_vanishing_bonds)}")
    if abs(net_charge_change) > DEFAULT_MAX_CHARGE_CHANGE:
        reasons.append(f"NET_CHARGE_CHANGE:{net_charge_change:+.8g}")

    return {
        "schema": FEP_TOPOLOGY_L0_SCHEMA,
        "path": str(path),
        "n_atoms": len(atoms),
        "n_dummy_atoms": sum(1 for v in atoms.values() if v[0] or v[1]),
        "q_state_a": round(q_a_tot, 4),
        "q_state_b": round(q_b_tot, 4),
        "net_charge_change": net_charge_change,
        "dummy_bridge_count": len(dummy_bridges),
        "dummy_bridges": dummy_bridges,
        "teleported_real_bond_count": len(teleported_real_bonds),
        "teleported_real_bonds": teleported_real_bonds[:10],
        "zero_length_vanishing_bond_count": len(zero_length_vanishing_bonds),
        "reasons": reasons,
        "passed": len(reasons) == 0,
    }


def patch_prism_fep_mdps(
    fep_dir: str | Path,
    *,
    prod_ns: float | None = 2.0,
    calc_lambda_neighbors: int = -1,
    zero_trr: bool = True,
    coupled_lambdas: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Patch PRISM-FEP production MDPs for finite ``prod_ns``, MBAR ``dhdl.xvg``, and zero ``.trr``."""
    root = Path(fep_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"FEP directory not found: {root}")

    from prism.fep_execution import mdp_fields
    from prism.fep_settings import (
        coupled_string, maintain_cadence, positive, require_unstarted, resize_windows, set_mdp_key, steps,
        update_schedule_metadata,
    )

    require_unstarted(root)
    if prod_ns is not None:
        prod_ns = positive(prod_ns, "prod_ns")
    if type(calc_lambda_neighbors) is not int or calc_lambda_neighbors < -1:
        raise ValueError("Invalid calc-lambda-neighbors")
    lam_str = coupled_string(coupled_lambdas) if coupled_lambdas is not None else None
    added, obsolete = resize_windows(root, len(coupled_lambdas)) if lam_str is not None else ({}, set())
    paths = set(added)
    for path in root.rglob("*.mdp"):
        if re.fullmatch(r"(?:prod|npt_short|em_short)(?:_\d+)?\.mdp", path.name):
            if not any(x.startswith("window_") or x in {"build", "input"} for x in path.relative_to(root).parts):
                paths.add(path)

    edits = {}
    prod_mdps = []
    lengths = set()
    for mdp in sorted(paths - obsolete):
        original = None if mdp in added else mdp.read_text(encoding="utf-8")
        text = added.get(mdp, original)
        if lam_str is not None:
            match = re.search(r"_(\d+)\.mdp$", mdp.name)
            if match:
                index = int(match[1])
                text = set_mdp_key(text, "init-lambda-state", str(index))
                text = re.sub(r"(?im)^; Lambda window [^\n]+", f"; Lambda window {index} at {lam_str.split()[index]}", text)
            for key in ("coul", "vdw", "bonded", "mass"):
                text = set_mdp_key(text, f"{key}-lambdas", lam_str)
            text = re.sub(r"(?im)^; Lambda schedules \(strategy: [^)]+\)", "; Lambda schedules (strategy: coupled)", text)
        if mdp.name.startswith("prod"):
            prod_mdps.append(mdp)
            source = mdp if original is not None else mdp.with_name("prod_00.mdp")
            fields = mdp_fields(source)
            if prod_ns is not None:
                nsteps = steps(prod_ns * 1000.0, float(fields.get("dt", "0.002")), "production duration")
                lengths.add(nsteps)
                text = set_mdp_key(text, "nsteps", str(nsteps))
                if not 0 < int(fields.get("nstdhdl", "1")) <= nsteps:
                    raise ValueError("Production needs at least one nonzero dH/dlambda interval")
            text = set_mdp_key(text, "calc-lambda-neighbors", str(calc_lambda_neighbors))
            if zero_trr:
                for name in ("nstxout", "nstvout", "nstfout"):
                    text = set_mdp_key(text, name, "0")
            text = maintain_cadence(text, text)
        if original != text:
            edits[mdp] = text
    if len(lengths) > 1:
        raise ValueError("Inconsistent production time steps")
    target_nsteps = next(iter(lengths), None)
    for mdp, text in edits.items():
        mdp.write_text(text, encoding="utf-8")
    for extra in obsolete:
        extra.unlink()
    if lam_str is not None:
        update_schedule_metadata(root, lam_str, "custom")
    patched_files = [str(mdp) for mdp in prod_mdps if mdp in edits]

    return {
        "schema": FEP_MDP_PATCH_SCHEMA,
        "fep_dir": str(root),
        "prod_mdp_count": len(prod_mdps),
        "patched_count": len(patched_files),
        "patched_files": patched_files,
        "prod_ns": prod_ns,
        "target_nsteps": target_nsteps,
        "calc_lambda_neighbors": int(calc_lambda_neighbors),
        "zero_trr": bool(zero_trr),
        "coupled_lambdas_applied": list(coupled_lambdas) if coupled_lambdas is not None else None,
    }


FEP_HARDWARE_PATCH_SCHEMA = "md-prism-fep-hardware-patch/1"


def apply_hmr_to_itp(
    itp_path: str | Path,
    *,
    h_mass_amu: float = 3.024,
    min_heavy_mass_after: float = 2.0,
) -> dict[str, Any]:
    """Conserve each molecule's A/B mass and skip perturbed hydrogen masses."""
    from prism.hmr import repartition_file

    return repartition_file(Path(itp_path), h_mass_amu, min_heavy_mass_after)


def patch_prism_fep_for_hardware(
    fep_dir: str | Path,
    *,
    prod_ns: float = 0.5,
    n_windows: int = 21,
    equil_ps: float = 50.0,
    window_equil_ps: float = 25.0,
    schedule_mode: str = "scurve",
    min_cutoff_nm: float = 1.0,
    omp_threads: int | None = None,
    blackwell_override: bool | None = None,
    unbound_on_cpu: bool = False,
    bound_on_cpu: bool = False,
    hmr: bool = True,
    h_mass_amu: float = 3.024,
    restore_hbond_constraints: bool = True,
    bonded_gpu: bool = False,
    nstdhdl: int = 250,
    parallel_windows: int | None = None,
    drop_fep_xtc: bool = True,
    keep_bound_endpoints: bool = False,
    trajectory_ps: float | None = None,
    softcore: str | None = None,
    gapsys_scale_q: float | None = None,
    vdw_potential_switch: bool = True,
    adaptive_windows: bool = False,
    execution_mode: str = "standard",
    replex_steps: int = 250,
) -> dict[str, Any]:
    """Prepare a coupled FEP schedule and record its numerical and hardware controls.

    Preserve configured production soft-core controls unless explicitly
    overridden. Check stability and convergence after any change in timestep
    or masses. The Gapsys electrostatic scale is in nm/e².
    """
    from prism.fep_settings import (
        cosine_grid, integer, maintain_cadence, positive, require_unstarted, resize_windows, set_mdp_key as _set_mdp_key,
        soft_core_for_patch, steps, update_schedule_metadata, validate_lambdas,
    )

    root = Path(fep_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"FEP directory not found: {root}")

    if trajectory_ps is not None and (not math.isfinite(trajectory_ps) or trajectory_ps <= 0):
        raise ValueError("Expected a positive trajectory interval in ps")
    soft = soft_core_for_patch(root, softcore, gapsys_scale_q)
    softcore = soft.function
    nstdhdl = integer(nstdhdl, "nstdhdl")
    prod_ns = positive(prod_ns, "production duration")
    equil_ps = positive(equil_ps, "equilibration duration")
    window_equil_ps = positive(window_equil_ps, "window relaxation duration")
    min_cutoff_nm = positive(min_cutoff_nm, "minimum cutoff")
    sched_norm = str(schedule_mode).strip().lower()
    cosine_grid(2, sched_norm)
    if n_windows > 0:
        n_windows = integer(n_windows, "lambda windows", 2)
    if any("prod_2fs_fallback" in script.read_text(encoding="utf-8", errors="replace")
           for script in root.glob("*/repeat*/run_prod_*.sh")):
        raise ValueError("Legacy scripts can change individual window protocols. Rebuild the FEP scaffold.")
    require_unstarted(root)

    plan: dict[str, Any] = {}
    try:
        from md_harness.dispatch.gpu_lease import compute_execution_plan

        plan = compute_execution_plan(workload="fep", n_tasks=1)
    except Exception:
        plan = {}

    is_blackwell = (
        bool(blackwell_override)
        if blackwell_override is not None
        else bool(plan.get("blackwell_detected", False))
    )
    eff_omp = int(omp_threads or plan.get("omp_threads_per_job") or 4)
    bonded_flag = "-bonded gpu" if bonded_gpu else "-bonded cpu"
    default_bound_flags = f"-nb gpu {bonded_flag} -pme gpu -update cpu -pin off"
    raw_plan_bound = str(plan.get("gromacs_fep_bound_flags") or default_bound_flags)
    if bonded_gpu:
        bound_flags = raw_plan_bound.replace("-bonded cpu", "-bonded gpu")
    else:
        bound_flags = raw_plan_bound.replace("-bonded gpu", "-bonded cpu")
    cpu_flags = "-nb cpu -bonded cpu -pme cpu -update cpu -pin off"
    unbound_flags = cpu_flags if unbound_on_cpu else bound_flags
    if bound_on_cpu:
        bound_flags = cpu_flags

    mass_fixes: list[dict[str, Any]] = []
    bond_length_fixes: list[dict[str, Any]] = []
    from prism.hmr import repartition_tree

    topology_l0_audits: list[dict[str, Any]] = []
    for itp in sorted(root.rglob("hybrid.itp")):
        mres = enforce_invariant_dummy_masses(itp)
        if int(mres.get("changed_atoms", 0)) > 0:
            mass_fixes.append({"itp": str(itp.relative_to(root)), "changed_atoms": mres["changed_atoms"]})
        bres = enforce_invariant_vanishing_bond_lengths(itp)
        if int(bres.get("changed_terms", 0)) > 0:
            bond_length_fixes.append({"itp": str(itp.relative_to(root)), "changed_terms": bres["changed_terms"]})
    hmr_fixes = repartition_tree(root, float(h_mass_amu), fep=True) if hmr else []
    for itp in sorted(root.rglob("hybrid.itp")):
        topology_l0_audits.append(audit_hybrid_topology_l0(itp))

    adaptive_rec: dict[str, Any] | None = None
    if adaptive_windows or int(n_windows) <= 0:
        first_hybrid = next(iter(sorted(root.rglob("hybrid.itp"))), None)
        if first_hybrid is not None:
            adaptive_rec = recommend_fep_windows(first_hybrid, default_windows=max(2, int(n_windows or 21)))
            n_win = int(adaptive_rec["recommended_windows"])
        else:
            n_win = max(2, int(n_windows or 21))
    else:
        n_win = max(2, int(n_windows))
    lam_vals = cosine_grid(n_win, sched_norm)
    lam_str = " ".join(f"{v:.4f}" for v in lam_vals)
    if len(set(lam_str.split())) != n_win:
        lam_str = " ".join(f"{v:.10g}" for v in lam_vals)
    validate_lambdas(lam_str.split())

    added, obsolete = resize_windows(root, n_win)
    planned_edits = {}

    eff_mode = str(execution_mode or "standard").strip().lower()
    if eff_mode not in {"standard", "repex"}:
        raise ValueError(f"Unsupported execution_mode {execution_mode!r}; expected 'standard' or 'repex'")
    eff_replex = max(1, int(replex_steps))

    patched_mdps = 0
    cutoff_val = max(1.0, float(min_cutoff_nm))
    eff_dt_recorded = 0.004 if hmr else 0.002
    prod_nsteps_recorded = round(prod_ns * 1000.0 / eff_dt_recorded)

    def _bump_cutoff(text: str, key: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            cur = float(m.group(2))
            return f"{m.group(1)}{max(cur, cutoff_val):.2f}"

        return re.sub(rf"(?im)^(\s*{key}\s*=\s*)([0-9]+(?:\.[0-9]+)?)", _repl, text)

    for mdp in sorted((set(root.rglob("*.mdp")) | set(added)) - obsolete):
        if not re.fullmatch(r"(?:prod|npt_short|em_short)(?:_\d+)?\.mdp|(?:nvt|npt|em)\.mdp", mdp.name):
            continue
        if any(p in {"build", "input"} or p.startswith("window_") for p in mdp.relative_to(root).parts):
            continue
        txt = added[mdp] if mdp in added else mdp.read_text(encoding="utf-8")
        new_txt = txt
        new_txt = _bump_cutoff(new_txt, "rcoulomb")
        new_txt = _bump_cutoff(new_txt, "rvdw")
        is_em = mdp.name in ("em.mdp",) or mdp.name.startswith("em_short")
        if vdw_potential_switch and not is_em:
            m_rvdw = re.search(r"(?im)^\s*rvdw\s*=\s*([0-9]+(?:\.[0-9]+)?)", new_txt)
            eff_rvdw = float(m_rvdw.group(1)) if m_rvdw else cutoff_val
            rvdw_switch = max(0.80, round(eff_rvdw - 0.10, 2))
            new_txt = _set_mdp_key(new_txt, "vdwtype", "Cut-off")
            new_txt = _set_mdp_key(new_txt, "vdw-modifier", "Potential-switch")
            new_txt = _set_mdp_key(new_txt, "rvdw-switch", f"{rvdw_switch:.2f}")
        unconstrained = bool(re.search(r"(?im)^\s*constraints\s*=\s*none\b", new_txt))
        if unconstrained and restore_hbond_constraints and not is_em:
            new_txt = _set_mdp_key(new_txt, "constraints", "h-bonds")
            new_txt = _set_mdp_key(new_txt, "lincs-order", "6")
            new_txt = _set_mdp_key(new_txt, "lincs-iter", "2")
            unconstrained = False
        elif hmr and not is_em:
            if not re.search(r"(?im)^\s*constraints\s*=\s*(?:h-bonds|all-bonds|h-angles|all-angles)\b", new_txt):
                new_txt = _set_mdp_key(new_txt, "constraints", "h-bonds")
            new_txt = _set_mdp_key(new_txt, "lincs-order", "6")
            new_txt = _set_mdp_key(new_txt, "lincs-iter", "2")

        if unconstrained:
            eff_dt = 0.0005
        elif hmr:
            eff_dt = 0.004
        else:
            eff_dt = 0.002

        if re.search(r"(?im)^[ \t]*coul[-_]lambdas[ \t]*=", new_txt) and re.search(
            r"(?im)^[ \t]*vdw[-_]lambdas[ \t]*=", new_txt
        ):
            match = re.fullmatch(r"(?:prod|em_short|npt_short)_(\d+)\.mdp", mdp.name)
            if match:
                index = int(match[1])
                new_txt = _set_mdp_key(new_txt, "init-lambda-state", str(index))
                new_txt = re.sub(r"(?im)^; Lambda schedules \(strategy: [^)]+\)", "; Lambda schedules (strategy: coupled)", new_txt)
                new_txt = re.sub(r"(?im)^; Lambda window [^\n]+", f"; Lambda window {index} at {lam_vals[index]:.4f}", new_txt)
            for key in ("coul-lambdas", "vdw-lambdas", "bonded-lambdas", "mass-lambdas"):
                new_txt = _set_mdp_key(new_txt, key, lam_str)
            new_txt = soft.replace(new_txt)
            if mdp.name.startswith("prod"):
                new_txt = _set_mdp_key(new_txt, "calc-lambda-neighbors", "-1")
                new_txt = _set_mdp_key(new_txt, "nstdhdl", str(int(nstdhdl)))
                # Otherwise grompp silently rounds e.g. a requested 250 to 300.
                new_txt = _set_mdp_key(new_txt, "nstcalcenergy", str(math.gcd(100, int(nstdhdl))))
            else:
                # Equilibration / EM windows discard dhdl.xvg; skip wasted foreign-state evaluations.
                new_txt = _set_mdp_key(new_txt, "nstdhdl", "0")
                new_txt = _set_mdp_key(new_txt, "calc-lambda-neighbors", "0")

        if is_em:
            new_txt = re.sub(r"(?im)^(\s*emstep\s*=\s*).*$", r"\g<1>0.005", new_txt)
            new_txt = re.sub(r"(?im)^(\s*nsteps\s*=\s*)-?[0-9]+", r"\g<1>50000", new_txt)
            if mdp.name.startswith("em_short"):
                new_txt = re.sub(r"(?im)^(\s*emtol\s*=\s*).*$", r"\g<1>5000.0", new_txt)
        elif mdp.name in ("nvt.mdp", "npt.mdp"):
            equil_dt = min(eff_dt, 0.002)
            equil_nsteps = steps(equil_ps, equil_dt, "equilibration duration")
            new_txt = re.sub(r"(?im)^(\s*dt\s*=\s*).*$", rf"\g<1>{equil_dt:g}", new_txt)
            new_txt = re.sub(r"(?im)^(\s*nsteps\s*=\s*)-?[0-9]+", rf"\g<1>{equil_nsteps}", new_txt)
            new_txt = _set_mdp_key(new_txt, "nstlist", "40")
            new_txt = re.sub(r"(?im)^(\s*nstxout\s*=\s*)-?[0-9]+", r"\g<1>0", new_txt)
            new_txt = re.sub(r"(?im)^(\s*nstvout\s*=\s*)-?[0-9]+", r"\g<1>0", new_txt)
            new_txt = _set_mdp_key(new_txt, "nstxout-compressed", "0")
            if mdp.name == "npt.mdp":
                # Prevent period-2 barostat resonance in compact dodecahedron boxes under -DPOSRES
                new_txt = _set_mdp_key(new_txt, "refcoord_scaling", "com")
                new_txt = _set_mdp_key(new_txt, "tau_p", "5.0")
                new_txt = _set_mdp_key(new_txt, "continuation", "yes")
                new_txt = _set_mdp_key(new_txt, "gen_vel", "no")
        elif mdp.name.startswith("npt_short"):
            win_dt = min(eff_dt, 0.002)
            win_equil_nsteps = steps(window_equil_ps, win_dt, "window relaxation duration")
            new_txt = re.sub(r"(?im)^(\s*dt\s*=\s*).*$", rf"\g<1>{win_dt:g}", new_txt)
            new_txt = re.sub(r"(?im)^(\s*nsteps\s*=\s*)-?[0-9]+", rf"\g<1>{win_equil_nsteps}", new_txt)
            new_txt = _set_mdp_key(new_txt, "nstlist", "40")
            new_txt = _set_mdp_key(new_txt, "refcoord_scaling", "com")
            if re.search(r"(?im)^[ \t]*pcoupl[ \t]*=[ \t]*(?!no\b)\S+", new_txt):
                new_txt = _set_mdp_key(new_txt, "tau_p", "5.0")
            new_txt = re.sub(r"(?im)^(\s*nstxout\s*=\s*)-?[0-9]+", r"\g<1>0", new_txt)
            new_txt = re.sub(r"(?im)^(\s*nstvout\s*=\s*)-?[0-9]+", r"\g<1>0", new_txt)
            new_txt = _set_mdp_key(new_txt, "nstxout-compressed", "0")
        elif mdp.name.startswith("prod"):
            prod_nsteps = steps(prod_ns * 1000.0, eff_dt, "production duration")
            if nstdhdl > prod_nsteps:
                raise ValueError("Production is shorter than one dH/dlambda interval")
            prod_nsteps_recorded = prod_nsteps
            eff_dt_recorded = eff_dt
            # Keep Verlet pair-list interval <= 0.20 ps so HMR 4 fs never inflates rlist
            # beyond half the shortest box vector on compact unbound dodecahedron boxes.
            safe_nstlist = 40 if eff_dt >= 0.0035 else 80
            if eff_mode == "repex":
                # A common divisor preserves the requested work and exchange cadences.
                common = math.gcd(eff_replex, nstdhdl)
                cap = 50 if eff_dt >= 0.0035 else 80
                safe_nstlist = max(d for d in range(1, min(cap, common) + 1) if common % d == 0)
                new_txt = _set_mdp_key(new_txt, "nstcalcenergy", str(safe_nstlist))
            new_txt = re.sub(r"(?im)^(\s*dt\s*=\s*).*$", rf"\g<1>{eff_dt:g}", new_txt)
            new_txt = re.sub(r"(?im)^(\s*nsteps\s*=\s*)-?[0-9]+", rf"\g<1>{prod_nsteps}", new_txt)
            new_txt = _set_mdp_key(new_txt, "nstlist", str(safe_nstlist))
            new_txt = re.sub(r"(?im)^(\s*nstxout\s*=\s*)-?[0-9]+", r"\g<1>0", new_txt)
            new_txt = re.sub(r"(?im)^(\s*nstvout\s*=\s*)-?[0-9]+", r"\g<1>0", new_txt)
            state = re.search(r"(?im)^\s*init[-_]lambda[-_]state\s*=\s*(\d+)", new_txt)
            new_txt = _set_mdp_key(new_txt, "continuation", "yes")
            new_txt = _set_mdp_key(new_txt, "gen-vel", "no")
            if trajectory_ps is not None:
                stride = round(trajectory_ps / eff_dt)
                if not 1 <= stride <= prod_nsteps or not math.isclose(stride * eff_dt, trajectory_ps):
                    raise ValueError("Trajectory interval must be an integer number of production steps within the run")
                new_txt = _set_mdp_key(new_txt, "nstxout-compressed", str(stride))
            elif (keep_bound_endpoints and "bound" in mdp.relative_to(root).parts and state
                    and int(state[1]) in {0, n_win - 1}):
                new_txt, _ = _trajectory_stride(new_txt, prod_nsteps, eff_dt, 50)
            elif drop_fep_xtc:
                new_txt = _set_mdp_key(new_txt, "nstxout-compressed", "0")
        new_txt = re.sub(r"(?im)^(\s*pcoupl\s*=\s*)Parrinello-Rahman\b", r"\g<1>C-rescale", new_txt)
        if not is_em:
            new_txt = maintain_cadence(
                txt, new_txt, preserve_trajectory=(
                    mdp.name.startswith("prod") and trajectory_ps is None and not drop_fep_xtc
                    and not (keep_bound_endpoints and "bound" in mdp.relative_to(root).parts
                             and state and int(state[1]) in {0, n_win - 1})
                ),
            )
        if new_txt != txt or mdp in added:
            planned_edits[mdp] = new_txt

    for mdp, contents in planned_edits.items():
        mdp.write_text(contents, encoding="utf-8")
    patched_mdps = len(planned_edits)
    for extra in obsolete:
        extra.unlink()
    update_schedule_metadata(root, lam_str, sched_norm, **soft.metadata())

    eff_parallel_win = (
        max(1, int(parallel_windows))
        if parallel_windows is not None
        else max(1, int(plan.get("fep_parallel_windows_per_gpu") or 1))
    )

    patched_scripts: list[str] = []
    master_sh = root / "run_fep.sh"
    if master_sh.is_file():
        mtxt = master_sh.read_text(encoding="utf-8", errors="replace")
        mnew = re.sub(r"MDRUN_GPU_ARGS=.*", f'MDRUN_GPU_ARGS="{bound_flags}"', mtxt)
        mnew = re.sub(r"DEFAULT_OMP_THREADS=\d+", f"DEFAULT_OMP_THREADS={eff_omp}", mnew)
        mnew = re.sub(r"DEFAULT_PARALLEL_WINDOWS=\d+", f"DEFAULT_PARALLEL_WINDOWS={eff_parallel_win}", mnew)
        mnew = re.sub(
            r'EXECUTION_MODE="\$\{PRISM_FEP_MODE:-[^}]+\}"',
            f'EXECUTION_MODE="${{PRISM_FEP_MODE:-{eff_mode}}}"',
            mnew,
        )
        mnew = mnew.replace(
            'export CUDA_VISIBLE_DEVICES="${gpu_id}"',
            'export CUDA_VISIBLE_DEVICES="${PRISM_TARGET_GPU_ID:-${gpu_id}}"',
        )
        mnew = re.sub(r'-pin on -pinoffset "[^"]*" -pinstride 1', "-pin off", mnew)
        mnew = re.sub(r'-pinoffset "[^"]*" -pinstride 1', "", mnew)
        if mnew != mtxt:
            master_sh.write_text(mnew, encoding="utf-8")
            patched_scripts.append("run_fep.sh")

    for leg, flags in (("unbound", unbound_flags), ("bound", bound_flags)):
        leg_dir = root / leg
        if not leg_dir.is_dir():
            continue
        for sh in sorted(leg_dir.rglob("run_prod_*.sh")):
            txt = sh.read_text(encoding="utf-8", errors="replace")
            new_txt = re.sub(r"MDRUN_GPU_ARGS=.*", f'MDRUN_GPU_ARGS="{flags}"', txt)
            if "-nb cpu" in flags and sh.name == "run_prod_standard.sh":
                new_txt = new_txt.replace('local em_gpu_args="-pin off"', 'local em_gpu_args="-nb cpu -pme cpu -pin off"')
                new_txt = new_txt.replace('export CUDA_VISIBLE_DEVICES="${gpu_id}"', 'export CUDA_VISIBLE_DEVICES=""')
            new_txt = re.sub(r"DEFAULT_OMP_THREADS=\d+", f"DEFAULT_OMP_THREADS={eff_omp}", new_txt)
            new_txt = re.sub(r"DEFAULT_PARALLEL_WINDOWS=\d+", f"DEFAULT_PARALLEL_WINDOWS={eff_parallel_win}", new_txt)
            if sh.name == "run_prod_repex.sh":
                new_txt = re.sub(
                    r'REPLEX_STEPS="\$\{PRISM_REPLEX_STEPS:-\d+\}"',
                    f'REPLEX_STEPS="${{PRISM_REPLEX_STEPS:-{eff_replex}}}"',
                    new_txt,
                )
            if "PRISM_GPU_IDS" not in new_txt:
                new_txt = new_txt.replace(
                    'export CUDA_VISIBLE_DEVICES="${gpu_id}"',
                    'export CUDA_VISIBLE_DEVICES="${PRISM_TARGET_GPU_ID:-${gpu_id}}"',
                )
            new_txt = re.sub(r'\s+-pinoffset "[^"]*" -pinstride 1', "", new_txt)
            # Preserve shell builtins such as command -v in executable discovery.
            # Do not suppress topology or charge warnings for production.
            new_txt = re.sub(r"[ \t]+-maxwarn[ \t]+\d+", "", new_txt)
            if new_txt != txt:
                sh.write_text(new_txt, encoding="utf-8")
                patched_scripts.append(str(sh.relative_to(root)))

            rep_dir = sh.parent
            if (rep_dir / "mdps" / "em.mdp").is_file() and (rep_dir / "input" / "conf.gro").is_file():
                equil_sh = rep_dir / "run_build_equil.sh"
                gpu_opt = "" if "-nb cpu" in flags else "-gpu_id 0"
                em_gpu_opt = "-nb cpu -pme cpu" if "-nb cpu" in flags else "-nb gpu -pme cpu"
                equil_body = f"""#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS="${{PRISM_OMP_THREADS:-{eff_omp}}}"
export GMX_MAXBACKUP=-1
GMX="${{GMX_BIN:-gmx}}"
mkdir -p build
if [ ! -f build/em.gro ]; then
  "$GMX" grompp -f mdps/em.mdp -c input/conf.gro -p topol.top -o build/em.tpr
  "$GMX" mdrun -deffnm build/em -ntmpi 1 -ntomp "$OMP_NUM_THREADS" {em_gpu_opt} -pin off
fi
if [ ! -f build/nvt.gro ]; then
  "$GMX" grompp -f mdps/nvt.mdp -c build/em.gro -r build/em.gro -p topol.top -o build/nvt.tpr
  "$GMX" mdrun -deffnm build/nvt -ntmpi 1 -ntomp "$OMP_THREADS" {flags} {gpu_opt}
fi
if [ ! -f build/npt.gro ]; then
  "$GMX" grompp -f mdps/npt.mdp -c build/nvt.gro -r build/nvt.gro -t build/nvt.cpt -p topol.top -o build/npt.tpr
  "$GMX" mdrun -deffnm build/npt -ntmpi 1 -ntomp "$OMP_THREADS" {flags} {gpu_opt}
fi
"""
                equil_body = equil_body.replace('"$OMP_THREADS"', '"$OMP_NUM_THREADS"')
                from prism.gromacs_runtime import portable_mdrun

                equil_sh.write_text(portable_mdrun(equil_body, assigned_binary=True), encoding="utf-8")
                equil_sh.chmod(0o755)
                patched_scripts.append(str(equil_sh.relative_to(root)))

    return {
        "schema": FEP_HARDWARE_PATCH_SCHEMA,
        "fep_dir": str(root),
        "blackwell_detected": is_blackwell,
        "unbound_on_cpu": bool(unbound_on_cpu),
        "bound_on_cpu": bool(bound_on_cpu),
        "bound_flags": bound_flags,
        "unbound_flags": unbound_flags,
        "omp_threads": eff_omp,
        "prod_ns": float(prod_ns),
        "dt_ps": eff_dt_recorded,
        "hmr_enabled": bool(hmr),
        "h_mass_amu": float(h_mass_amu) if hmr else None,
        "nstdhdl": int(nstdhdl),
        "trajectory_ps": trajectory_ps,
        "parallel_windows_recommended": eff_parallel_win,
        "n_windows": n_win,
        "softcore": softcore,
        **soft.metadata(),
        "adaptive_windows": adaptive_rec,
        "vdw_potential_switch": bool(vdw_potential_switch),
        "schedule_mode": str(schedule_mode),
        "execution_mode": eff_mode,
        "replex_steps": eff_replex,
        "min_cutoff_nm": cutoff_val,
        "nsteps_per_window": prod_nsteps_recorded,
        "patched_mdps": patched_mdps,
        "patched_scripts": patched_scripts,
        "mass_fixes": mass_fixes,
        "bond_length_fixes": bond_length_fixes,
        "hmr_fixes": hmr_fixes,
        "topology_l0_passed": all(bool(a.get("passed")) for a in topology_l0_audits) if topology_l0_audits else True,
        "topology_l0_audits": topology_l0_audits,
    }


def _hybrid_parameter_changes(path: Path) -> tuple[dict, set[int], set[int]]:
    """Resolve per-atom LJ aliases only with explicit, unambiguous parameters.

    Missing coefficients or a mixing override make type identity significant
    again. This diagnostic never merges atom types in the Hamiltonian.
    """
    types = {}
    changed: set[int] = set()
    unresolved: set[int] = set()
    table = path.with_name("atomtypes_hybrid.itp")
    if not table.is_file():
        return types, changed, unresolved
    widths = {"bonds": (2, 2), "constraints": (2, 1), "angles": (3, 2), "dihedrals": (4, 3)}
    for file in (table, path):
        section = ""
        for line in file.read_text(encoding="utf-8", errors="replace").splitlines():
            text = line.partition(";")[0].strip()
            if not text or text.startswith("#"):
                continue
            if text.startswith("["):
                section = text.strip("[] ").lower()
                continue
            fields = text.split()
            if section in ("nonbond_params", "pairtypes"):
                return {}, changed, unresolved
            if section == "atomtypes":
                if len(fields) < 6 or fields[0] in types:
                    return {}, changed, unresolved
                # Keep the bonded-type, atomic number (where present), mass
                # and particle type. The [ atoms ] section supplies the charge.
                params = tuple(map(float, (fields[-5], fields[-2], fields[-1])))
                if not all(map(math.isfinite, params)):
                    raise ValueError("Invalid hybrid atom-type parameters")
                types[fields[0]] = (tuple(fields[1:-5]), fields[-3], params)
            elif section in widths:
                size, width = widths[section]
                ids = set(map(int, fields[:size]))
                values = fields[size + 1:]
                if len(values) != 2 * width:
                    unresolved.update(ids)
                else:
                    if any(float(u) != float(v) for u, v in zip(values[:width], values[width:], strict=True)):
                        changed.update(ids)
    return types, changed, unresolved


def recommend_fep_windows(
    hybrid_itp_path: str | Path,
    *,
    default_windows: int = 21,
) -> dict[str, Any]:
    """Recommend adaptive coupled-FEP lambda window count from hybrid topology complexity.

    Counts explicit nonbonded and bonded changes, significant charge changes,
    dummy atoms and the net charge change ``|delta_q|``:
      - ``<= 6`` perturbed neutral atoms (e.g. H -> F/Cl/Me): 12 windows
      - ``7..15`` perturbed neutral atoms: 16 windows
      - ``16..30`` perturbed neutral atoms: 21 windows
      - ``> 30`` perturbed atoms or charge-changing (``|delta_q| >= 1e-3``): 24 windows
    Include small charge changes in the window budget separately from bridge complexity.
    Flags ``bridge_recommended=True`` when ``n_dummy_atoms > 16`` or ``n_perturbed_heavy > 14``.
    """
    p = Path(hybrid_itp_path)
    if not p.is_file():
        return {
            "recommended_windows": max(2, int(default_windows)),
            "n_perturbed_atoms": 0,
            "n_type_aliases": 0,
            "n_sampling_atoms": 0,
            "n_small_charge_changes": 0,
            "n_explicit_bonded_changes_atoms": 0,
            "n_perturbed_heavy": 0,
            "n_dummy_atoms": 0,
            "delta_q": 0.0,
            "bridge_recommended": False,
            "tier": "default",
        }

    types, bonded, unresolved = _hybrid_parameter_changes(p)
    renamed = 0
    small_charges = 0
    sampled = 0
    in_atoms = False
    n_pert = 0
    n_pert_heavy = 0
    n_dummy = 0
    q_a = 0.0
    q_b = 0.0
    for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s or s.startswith(";") or s.startswith("#"):
            continue
        if s.startswith("["):
            in_atoms = s.strip("[] ").lower() == "atoms"
            continue
        if not in_atoms:
            continue
        cols = raw.split(";", 1)[0].split()
        if len(cols) < 8:
            continue
        atype_a = cols[1]
        try:
            qa = float(cols[6])
            ma = float(cols[7])
        except ValueError:
            continue
        if len(cols) >= 11:
            atype_b = cols[8]
            try:
                qb = float(cols[9])
                mb = float(cols[10])
            except ValueError:
                qb, mb = qa, ma
        else:
            atype_b, qb, mb = atype_a, qa, ma
        q_a += qa
        q_b += qb
        is_dum = atype_a.startswith("DUM_") or atype_b.startswith("DUM_")
        atom = int(cols[0])
        # OpenFF gives every ligand its own type namespace. Different names
        # alone do not imply different Lennard-Jones or bonded parameters.
        alias = (
            not is_dum and atype_a != atype_b and atom not in unresolved
            and atype_a in types and types[atype_a] == types.get(atype_b)
        )
        renamed += int(alias)
        is_type_diff = atype_a != atype_b and not alias
        is_q_diff = abs(qa - qb) >= 0.05
        small_charges += int(qa != qb and not is_q_diff and not is_dum)
        changed = is_dum or is_type_diff or is_q_diff or atom in bonded or ma != mb
        # Even a small charge change on a retained polar hydrogen can affect
        # soft-core sampling. Never shorten a path by ignoring such changes.
        sampled += int(changed or qa != qb)
        if changed:
            n_pert += 1
            if is_dum:
                n_dummy += 1
            if max(ma, mb) > 4.0:
                n_pert_heavy += 1

    delta_q = abs(q_b - q_a)
    if delta_q >= 1e-3 or sampled > 30:
        rec = 24
        tier = "charge_or_large"
    elif sampled <= 6 and n_dummy <= 6:
        rec = 12
        tier = "small"
    elif sampled <= 15 and n_dummy <= 12:
        rec = 16
        tier = "medium"
    else:
        rec = 21
        tier = "standard"

    return {
        "recommended_windows": rec,
        "n_perturbed_atoms": n_pert,
        "n_type_aliases": renamed,
        "n_sampling_atoms": sampled,
        "n_explicit_bonded_changes_atoms": len(bonded),
        "n_small_charge_changes": small_charges,
        "n_perturbed_heavy": n_pert_heavy,
        "n_dummy_atoms": n_dummy,
        "delta_q": round(delta_q, 4),
        "bridge_recommended": bool(n_dummy > 16 or n_pert_heavy > 14),
        "tier": tier,
    }


def _fep_edge_vetoed(edge: Mapping[str, Any]) -> bool:
    """Respect explicit FEP vetoes, including legacy inputs with no convergence field."""
    if not _readout_passed({"converged": True, **edge}):
        return True
    for source in (edge, edge.get("metadata", {})):
        if source.get("l0_passed", True) is not True:
            return True
        if _evidence.topology_failed(source) or _evidence.network_failed(source):
            return True
    return False


def _fep_quality_issues(
    row: Mapping[str, Any], uncertainty: float, max_uncertainty: float, min_overlap: float,
) -> list[str]:
    """Apply the same physical ranges and cutoffs to both network solvers."""
    issues: list[str] = []
    if uncertainty > max_uncertainty:
        issues.append(f"uncertainty_{uncertainty:.2f}_exceeds_{max_uncertainty}")
    for field in ("overlap_min", "phase_space_overlap", "min_phase_space_overlap", "bound_min_overlap", "unbound_min_overlap"):
        value = row.get(field)
        if value is not None and (not _is_finite_number(value) or not min_overlap <= value <= 1):
            issues.append(f"invalid_or_insufficient_{field}")
    for field in ("hysteresis_kcal_mol", "bound_hysteresis_kcal_mol", "unbound_hysteresis_kcal_mol"):
        value = row.get(field)
        if value is not None and (
            not _is_finite_number(value) or not 0 <= value <= DEFAULT_FEP_HYSTERESIS_LIMIT_KCAL
        ):
            issues.append(f"invalid_or_excessive_{field}")
    return issues


def solve_cycle_closure_mle(
    edges: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Variance-weighted maximum-likelihood (DiffNet / WLS) cycle-closure solver.

    Solves ``min_g sum_e w_e * ((g[to_e] - g[from_e]) - ddg_e)^2`` subject to
    ``mean(g) = 0``, where ``w_e = 1 / max(err_e, 0.05)^2``. Returns globally
    consistent per-ligand ``dg_mle``, reconciled per-edge ``ddg_mle``, and
    cycle-closure residuals.
    """
    valid: list[tuple[str, str, float, float]] = []
    ligs_set: set[str] = set()
    for e in edges:
        if _fep_edge_vetoed(e):
            continue
        try:
            fa_s, fb_s, ddg_f, err_f = _repeats.edge_measurement(e)
        except (TypeError, ValueError):
            continue
        valid.append((fa_s, fb_s, ddg_f, max(0.05, err_f)))
        ligs_set.add(fa_s)
        ligs_set.add(fb_s)

    ligands = sorted(ligs_set)
    n = len(ligands)

    def unavailable(reason: str) -> dict[str, Any]:
        return {
            "ok": False,
            "reason": reason,
            "n_ligands": n,
            "n_edges": len(valid),
            "ligands": {},
            "edges": [],
            "chi2": None,
            "max_residual_kcal_mol": None,
        }

    if any("run_protocol" in row for row in edges):
        from prism.fep_protocol import cycle_protocol_errors

        errors = cycle_protocol_errors(list(edges))
        if errors:
            return {**unavailable("invalid_run_protocol"), "protocol_errors": errors}
    if n < 2 or not valid:
        return unavailable("no_usable_edges")
    if len(valid) != len(edges):
        return unavailable("incomplete_valid_edge_set")
    if any(_fep_quality_issues(row, fit[3], DEFAULT_MAX_EDGE_UNCERTAINTY_KCAL, DEFAULT_MIN_OVERLAP_THRESHOLD)
           for row, fit in zip(edges, valid, strict=True)):
        return unavailable("flagged_edges")
    repeats, failures = _repeat_network_checks(edges)
    if failures:
        return {**unavailable("invalid_repeat_network"), "repeat_errors": failures, "repeats": repeats}
    if repeats and "repeat_results" not in edges[0]:
        return solve_cycle_closure_mle(_repeats.network_means(edges))

    raw_cycles = _cycles.cycle_summary(
        [{"from_id": u, "to_id": v, "ddg_kcal_mol": y} for u, v, y, _ in valid],
        DEFAULT_CYCLE_CLOSURE_LIMIT_KCAL,
    )
    if raw_cycles["cycles_exceeding_limit"]:
        return {**unavailable("raw_cycle_outside_limit"), "raw_cycles": raw_cycles}

    idx = {lid: i for i, lid in enumerate(ligands)}
    # Build weighted Laplacian L = A^T W A and RHS b = A^T W y in pure Python + Gauss-Jordan
    # (avoids heavy numpy requirement and handles graphs up to hundreds of ligands in <1 ms).
    L = [[0.0] * n for _ in range(n)]
    b = [0.0] * n
    for fa, fb, ddg, err in valid:
        i, j = idx[fa], idx[fb]
        w = 1.0 / (err * err)
        L[i][i] += w
        L[j][j] += w
        L[i][j] -= w
        L[j][i] -= w
        b[i] -= w * ddg
        b[j] += w * ddg

    # Fix zero-mean gauge via Lagrange multiplier row/col (n+1 x n+1 augmented linear system)
    m = n + 1
    aug = [[0.0] * (m + 1) for _ in range(m)]
    for r in range(n):
        for c in range(n):
            aug[r][c] = L[r][c]
        aug[r][n] = 1.0
        aug[n][r] = 1.0
        aug[r][m] = b[r]

    # Solve augmented system with partial pivoting + extract covariance diagonals
    inv_aug = [[aug[r][c] for c in range(m)] + [1.0 if r == c else 0.0 for c in range(m)] for r in range(m)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(inv_aug[r][col]))
        if abs(inv_aug[piv][col]) < 1e-12:
            return unavailable("disconnected_or_singular_network")
        inv_aug[col], inv_aug[piv] = inv_aug[piv], inv_aug[col]
        diag = inv_aug[col][col]
        inv_aug[col] = [x / diag for x in inv_aug[col]]
        for r in range(m):
            if r != col:
                f = inv_aug[r][col]
                if f != 0.0:
                    inv_aug[r] = [inv_aug[r][c] - f * inv_aug[col][c] for c in range(2 * m)]

    cov = [[inv_aug[r][m + c] for c in range(n)] for r in range(n)]
    g = [sum(cov[r][c] * b[c] for c in range(n)) for r in range(n)]
    g_mean = sum(g) / n
    g = [v - g_mean for v in g]

    lig_out: dict[str, dict[str, float]] = {}
    for lid, i in idx.items():
        var = max(0.0, cov[i][i])
        lig_out[lid] = {
            "dg_mle_kcal_mol": round(g[i], 4),
            "dg_mle_err_kcal_mol": round(math.sqrt(var), 4),
        }

    edge_out: list[dict[str, Any]] = []
    chi2 = 0.0
    max_res = 0.0
    for fa, fb, ddg, err in valid:
        i, j = idx[fa], idx[fb]
        ddg_mle = g[j] - g[i]
        res = ddg_mle - ddg
        var_edge = max(0.0, cov[i][i] + cov[j][j] - 2.0 * cov[i][j])
        chi2 += (res / err) ** 2
        max_res = max(max_res, abs(res))
        edge_out.append(
            {
                "edge": f"{fa}->{fb}",
                "from_id": fa,
                "to_id": fb,
                "raw_ddg_kcal_mol": round(ddg, 4),
                "mle_ddg_kcal_mol": round(ddg_mle, 4),
                "mle_err_kcal_mol": round(math.sqrt(var_edge), 4),
                "residual_kcal_mol": round(res, 4),
            }
        )

    dof = len(valid) - (n - 1)
    return {
        "ok": True,
        "n_ligands": n,
        "n_edges": len(valid),
        "dof": dof,
        "raw_cycles": raw_cycles,
        "chi2": round(chi2, 4),
        "reduced_chi2": round(chi2 / dof, 4) if dof else None,
        "max_residual_kcal_mol": round(max_res, 4),
        "ligands": lig_out,
        "edges": edge_out,
    }


def _fep_snapshot(path: Path) -> tuple[list[_GroAtom], list[_Point], _Box]:
    """Read one periodic endpoint snapshot. All downstream lengths are in angstroms."""
    atoms, frames, boxes, _ = _parse_gro_frames(path)
    if len(frames) != 1 or boxes[0] is None:
        raise ValueError(f"Expected one periodic GRO frame in {path}")
    return atoms, frames[0], boxes[0]


def _center_pocket(points: Sequence[_Point]) -> tuple[_Point, list[_Point]]:
    """A proper rotation needs at least three noncollinear corresponding sites."""
    if len(points) < 3:
        raise ValueError("Fewer than three pocket C-alpha atoms")
    center = _centroid(points)
    centered = [_relative(point, center) for point in points]
    a, b, c = max(centered, key=lambda p: math.hypot(*p))
    if not any(math.hypot(b * z - c * y, c * x - a * z, a * y - b * x) > 1e-6 for x, y, z in centered):
        raise ValueError("Collinear pocket C-alpha atoms")
    return center, centered


def _fep_windows(leg_dir: Path) -> tuple[dict[int, Path], set[int]]:
    """Return numeric lambda directories and the window IDs planned by PRISM."""
    windows: dict[int, Path] = {}
    for directory in leg_dir.glob("window_*"):
        match = re.fullmatch(r"window_(\d+)", directory.name)
        if match and directory.is_dir():
            index = int(match[1])
            if index in windows:
                raise ValueError(f"Duplicate lambda window {index}")
            windows[index] = directory
    planned = {
        int(match[1]) for path in (leg_dir / "mdps").glob("prod_*.mdp")
        if (match := re.fullmatch(r"prod_(\d+)\.mdp", path.name))
    }
    return windows, planned or set(windows)


def _fep_endpoints(bound_rep: Path) -> list[Path]:
    """Use the planned end states even if a production file or directory is absent."""
    windows, indices = _fep_windows(bound_rep)
    if set(windows) - indices:
        raise ValueError("Production windows exceed the declared lambda plan")
    if len(indices) < 2 or 0 not in indices:
        raise ValueError("Missing lambda end states")
    last = max(indices)
    if 0 not in windows or last not in windows:
        raise ValueError(f"Expected windows 0 and {last}")
    return [windows[i] / "prod.gro" for i in (0, last)]


def _audit_bound_geometry(bound_rep: Path, ref_gro: Path, report: dict[str, Any]) -> float:
    """Measure ligand centroid displacement after fitting the fixed reference pocket.

    Only protein coordinates determine the rotation. Moving the ligand cannot
    change the pocket selection or pull the ligand back into a fitted pose.
    """
    atoms, ref, ref_box = _fep_snapshot(ref_gro)
    ca_indices, lig_indices, water_indices = [], [], []
    cofactors = set()
    for i, (_, name, atom, _) in enumerate(atoms):
        name, atom = name.upper(), atom.upper()
        if name in {"HYB", "LIG", "LIG_1"}:
            if not _is_hydrogen_atom_name(atom):
                lig_indices.append(i)
        elif _is_protein_resname(name) and atom == "CA":
            ca_indices.append(i)
        elif name in {"SOL", "HOH", "WAT"} and atom.startswith("O"):
            water_indices.append(i)
        elif name.startswith("LIG_") or name in {"COF", "ADP", "ATP", "NAD", "NAP", "FAD"}:
            cofactors.add(name)
    report["cofactor_resnames"] = sorted(cofactors)
    if len({atoms[i][:2] for i in lig_indices}) != 1:
        raise ValueError("Missing or ambiguous FEP ligand")
    raw_lig = [ref[i] for i in lig_indices]
    ref_lig = [_nearest_image(p, raw_lig[0], ref_box) for p in raw_lig]
    ref_center = _centroid(ref_lig)
    # Cull distant waters by the triangle inequality before checking atom pairs.
    max_dist = 8.0 + max(math.dist(p, ref_center) for p in ref_lig)
    report["pocket_water_count_8A"] = sum(
        _pbc_dist_sq(ref[i], ref_center, ref_box) <= max_dist**2
        and any(_pbc_dist_sq(ref[i], p, ref_box) <= 8.0**2 for p in ref_lig)
        for i in water_indices
    )
    pocket = [i for i in ca_indices if _pbc_dist_sq(ref[i], ref_center, ref_box) <= 12.0**2]
    report.update(ligand_heavy_atoms=len(lig_indices), pocket_ca_count=len(pocket))
    ref_pocket = [_nearest_image(ref[i], ref_center, ref_box) for i in pocket]
    origin, centered = _center_pocket(ref_pocket)
    anchor = min(pocket, key=lambda i: _pbc_dist_sq(ref[i], ref_center, ref_box))
    # Dummy sites can drift independently. Compare the same physical atoms at
    # each endpoint, while keeping one fixed set of pocket C-alpha atoms.
    endpoint_indices = [lig_indices, lig_indices]
    itp = (bound_rep.parent.parent if bound_rep.name.startswith("repeat") else bound_rep.parent) / "common/hybrid/hybrid.itp"
    if itp.is_file():
        from prism.fep_protocol import _parameter_rows

        ligand_atoms = [i for i, (_, res, _, _) in enumerate(atoms) if res.upper() in {"HYB", "LIG", "LIG_1"}]
        rows = list(_parameter_rows(itp, "atoms"))
        if len(rows) != len(ligand_atoms) or any(len(r) < 8 or int(r[0]) != i for i, r in enumerate(rows, 1)):
            raise ValueError("Hybrid atom order or count mismatch")
        endpoint_indices = [
            [i for i, row in zip(ligand_atoms, rows) if i in lig_indices
             and not row[8 if side and len(row) >= 11 else 1].upper().startswith("DUM")]
            for side in (0, 1)
        ]
        if not all(endpoint_indices):
            raise ValueError("Missing real endpoint heavy atoms")
    drifts = []
    for path, selected in zip(_fep_endpoints(bound_rep), endpoint_indices):
        ref_offset = _relative(_centroid([_nearest_image(ref[i], raw_lig[0], ref_box) for i in selected]), origin)
        raw_offset = _relative(_centroid([ref[i] for i in selected]), _centroid([ref[i] for i in ca_indices]))
        cur_atoms, cur, box = _fep_snapshot(path)
        if cur_atoms != atoms:
            raise ValueError(f"GRO atom identities differ from reference in {path}")
        cur_pocket = [_nearest_image(cur[i], cur[anchor], box) for i in pocket]
        cur_origin, cur_centered = _center_pocket(cur_pocket)
        rotation = _kabsch_rotation_matrix_3x3(cur_centered, centered)
        lig = [cur[i] for i in selected]
        whole = _wrap_ligand_to_protein_pbc(lig, cur_pocket, box)
        aligned = _apply_rot([_centroid(whole)], cur_origin, rotation)[0]
        drift = math.dist(aligned, ref_offset)
        drifts.append(drift)
        cur_raw = _relative(_centroid(lig), _centroid([cur[i] for i in ca_indices]))
        report["endpoints"].append({
            "window": path.parent.name,
            "real_heavy_atoms": len(selected),
            "box_type": "triclinic" if len(box) == 6 else "orthorhombic",
            "raw_relative_centroid_shift_angstrom": round(math.dist(raw_offset, cur_raw), 3),
            "pocket_fit_rmsd_angstrom": round(_rmsd_no_superposition(
                _apply_rot(cur_pocket, cur_origin, rotation), centered
            ), 3),
            "ligand_centroid_drift_angstrom": round(drift, 3),
        })
    return max(drifts)


def audit_fep_physics_l0_plus(
    edge_dir: str | Path,
    *,
    expected_cofactor: bool = False,
    max_ligand_drift_angstrom: float = 3.5,
    repeat: int = 1,
) -> dict[str, Any]:
    """L0+ physics quality auditor for an FEP edge (water, cofactor, drift, complexity, stability)."""
    ed = Path(edge_dir)
    fep_root = ed / "GMX_PROLIG_FEP" if (ed / "GMX_PROLIG_FEP").is_dir() else ed
    flags: list[str] = []

    hyb_itp = fep_root / "common" / "hybrid" / "hybrid.itp"
    complexity = recommend_fep_windows(hyb_itp)
    if complexity.get("bridge_recommended"):
        flags.append(
            f"LARGE_PERTURBATION_BRIDGE_RECOMMENDED(n_dummy={complexity['n_dummy_atoms']},n_heavy={complexity['n_perturbed_heavy']})"
        )

    if not math.isfinite(max_ligand_drift_angstrom) or max_ligand_drift_angstrom <= 0:
        raise ValueError("Expected a positive finite drift threshold in angstroms")
    bound_rep = fep_root / "bound" / f"repeat{repeat}"
    if repeat == 1 and not bound_rep.is_dir() and any(bound_rep.parent.glob("window_*")):
        bound_rep = bound_rep.parent
    ref_gro = bound_rep / "build" / "npt.gro"
    if not ref_gro.is_file():
        ref_gro = bound_rep / "input" / "conf.gro"
    geometry: dict[str, Any] = {
        "method": "minimum_image_pocket_ca_kabsch_ligand_heavy_centroid",
        "reference": str(ref_gro.relative_to(fep_root)),
        "pocket_radius_angstrom": 12.0,
        "threshold_angstrom": float(max_ligand_drift_angstrom),
        "endpoints": [],
    }
    max_drift_a: float | None = None
    try:
        max_drift_a = _audit_bound_geometry(bound_rep, ref_gro, geometry)
    except (OSError, ValueError, OverflowError) as exc:
        geometry["error"] = str(exc)
        flags.append("BOUND_LIGAND_DRIFT_UNAVAILABLE")
    cofactors = geometry.get("cofactor_resnames", [])
    if expected_cofactor and not cofactors:
        flags.append("MISSING_EXPECTED_COFACTOR")
    if max_drift_a is not None and max_drift_a > float(max_ligand_drift_angstrom):
        flags.append(f"BOUND_LIGAND_DRIFT_EXCEEDED({max_drift_a:.2f}A>{max_ligand_drift_angstrom:.1f}A)")

    # Scan equilibration and production logs for LINCS or severe barostat warnings
    lincs_warnings = 0
    barostat_warnings = 0
    solvent = fep_root / "unbound" / f"repeat{repeat}"
    if repeat == 1 and not solvent.is_dir():
        solvent = solvent.parent
    for lg in (p for leg in (bound_rep, solvent) for pattern in ("build/*.log", "window_*/prod.log") for p in leg.glob(pattern)):
        txt = lg.read_text(encoding="utf-8", errors="ignore")
        lincs_warnings += txt.count("LINCS WARNING")
        barostat_warnings += txt.count("pressure scaling more than 1%")
    if lincs_warnings > 0:
        flags.append(f"LINCS_WARNINGS({lincs_warnings})")
    if barostat_warnings > 5:
        flags.append(f"BAROSTAT_OSCILLATION_WARNINGS({barostat_warnings})")

    coion_meta: dict[str, Any] | None = None
    from prism.fep_ions import validate_coions

    if (hyb_itp.is_file() or any(fep_root.glob("*/**/coion_metadata.json"))
            or any(fep_root.glob("*/**/alchemical_coion*.itp"))):
        try:
            coion_meta = validate_coions(fep_root, repeat).get("bound")
        except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError):
            flags.append("INVALID_COION_METADATA")

    hydration_audit: dict[str, Any] | None = None
    with contextlib.suppress(Exception):
        from prism.fep.analysis.hydration import analyze_fep_edge_hydration

        hyd = analyze_fep_edge_hydration(fep_root, repeat=repeat)
        if hyd.get("ok"):
            hydration_audit = hyd
            if hyd.get("water_displacement_detected"):
                flags.append(
                    f"WATER_DISPLACEMENT_HYSTERESIS_RISK(delta={hyd.get('delta_pocket_waters'):+.1f})"
                )

    return {
        "schema": "md-fep-physics-l0-plus-audit/1",
        "passed": len(
            [
                f
                for f in flags
                if not f.startswith(("LARGE_PERTURBATION", "WATER_DISPLACEMENT_HYSTERESIS_RISK"))
            ]
        )
        == 0,
        "flags": flags,
        "complexity": complexity,
        "pocket_water_count_8A": geometry.get("pocket_water_count_8A"),
        "bound_geometry": geometry,
        "hydration_audit": hydration_audit,
        "cofactor_resnames": cofactors,
        "cofactor_present": bool(cofactors),
        "coion_applied": bool(coion_meta is not None),
        "coion_metadata": coion_meta,
        "max_endstate_ligand_drift_angstrom": round(max_drift_a, 3) if max_drift_a is not None else None,
        "lincs_warnings": lincs_warnings,
        "barostat_warnings": barostat_warnings,
    }


def preflight_fep_edge_and_suggest_bridge(
    lig_a_input: str | Path,
    lig_b_input: str | Path,
    *,
    from_id: str = "lig_a",
    to_id: str = "lig_b",
    receptor_pdb: str | Path | None = None,
    cofactor_path: str | Path | None = None,
    max_perturbed_heavy: int = 14,
    water_proximity_angstrom: float = 5.0,
) -> dict[str, Any]:
    """Pre-flight L0+ edge complexity, pocket-water proximity, and automatic bridge-molecule splitter.

    Inspects an RBFE perturbation BEFORE running GROMACS:
      1. Computes ring-preserving RDKit MCS, perturbed heavy-atom counts, ring-breaking,
         and formal net-charge delta (``requires_coion``).
      2. When 3D ligand coordinates and ``receptor_pdb``/``cofactor_path`` are available,
         counts crystallographic waters and cofactor atoms within ``5.0 A`` of perturbed atoms.
      3. When ``total_perturbed_heavy > max_perturbed_heavy`` or ``ring_breaking_detected``,
         synthesizes a valid intermediate bridge SMILES (retaining the shared MCS core plus
         half of the differing substituents) so a hard edge splits into two high-overlap hops.
    """
    import importlib

    try:
        Chem = importlib.import_module("rdkit.Chem")
        rdFMCS = importlib.import_module("rdkit.Chem.rdFMCS")
    except Exception:
        return {
            "schema": "md-fep-preflight-bridge/1",
            "ok": False,
            "error": "rdkit_unavailable",
            "bridge_recommended": False,
            "warnings": ["RDKit unavailable for FEP preflight"],
        }

    def _load(src: str | Path) -> Any | None:
        raw = str(src).strip()
        p = Path(raw)
        if p.is_file():
            suf = p.suffix.lower()
            if suf in {".sdf", ".sd", ".mol"}:
                suppl = Chem.SDMolSupplier(str(p), removeHs=True, sanitize=True)
                return next((m for m in suppl if m is not None), None)
            if suf == ".mol2":
                m = Chem.MolFromMol2File(str(p), removeHs=True, sanitize=True)
                if m is not None:
                    return m
            if suf == ".pdb":
                return Chem.MolFromPDBFile(str(p), removeHs=True, sanitize=True)
        return Chem.MolFromSmiles(raw)

    mol_a = _load(lig_a_input)
    mol_b = _load(lig_b_input)
    if mol_a is None or mol_b is None:
        return {
            "schema": "md-fep-preflight-bridge/1",
            "ok": False,
            "error": "ligand_parse_failed",
            "bridge_recommended": False,
            "warnings": ["Could not parse one or both ligands for preflight"],
        }

    mcs = rdFMCS.FindMCS(
        [mol_a, mol_b],
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        timeout=5,
    )
    mcs_smarts = mcs.smartsString if mcs and mcs.numAtoms > 0 else ""
    mcs_mol = Chem.MolFromSmarts(mcs_smarts) if mcs_smarts else None
    match_a = set(mol_a.GetSubstructMatch(mcs_mol)) if mcs_mol is not None else set()
    match_b = set(mol_b.GetSubstructMatch(mcs_mol)) if mcs_mol is not None else set()

    heavy_a = mol_a.GetNumHeavyAtoms()
    heavy_b = mol_b.GetNumHeavyAtoms()
    mcs_atoms = len(match_a)
    pert_a = max(0, heavy_a - mcs_atoms)
    pert_b = max(0, heavy_b - len(match_b))
    total_pert = pert_a + pert_b

    rings_a = mol_a.GetRingInfo().NumRings()
    rings_b = mol_b.GetRingInfo().NumRings()
    mcs_ring_atoms_a = sum(1 for idx in match_a if mol_a.GetAtomWithIdx(idx).IsInRing())
    total_ring_atoms_a = sum(1 for a in mol_a.GetAtoms() if a.IsInRing())
    total_ring_atoms_b = sum(1 for a in mol_b.GetAtoms() if a.IsInRing())
    ring_breaking = (
        abs(rings_a - rings_b) > 0
        or (total_ring_atoms_a - mcs_ring_atoms_a) >= 4
        or (total_ring_atoms_b - sum(1 for idx in match_b if mol_b.GetAtomWithIdx(idx).IsInRing())) >= 4
    )

    qa = int(Chem.GetFormalCharge(mol_a))
    qb = int(Chem.GetFormalCharge(mol_b))
    delta_q = qb - qa
    requires_coion = abs(delta_q) > 0

    # Check 3D crystallographic waters and cofactor atoms within water_proximity_angstrom of perturbed atoms
    waters_near_pert = 0
    cofactor_near_pert = False
    pert_pts_a: list[tuple[float, float, float]] = []
    for m, m_match in ((mol_a, match_a), (mol_b, match_b)):
        if m.GetNumConformers() > 0:
            conf = m.GetConformer()
            for idx in range(m.GetNumAtoms()):
                if idx not in m_match:
                    pos = conf.GetAtomPosition(idx)
                    pert_pts_a.append((float(pos.x), float(pos.y), float(pos.z)))

    cutoff2 = float(water_proximity_angstrom) ** 2
    if pert_pts_a and receptor_pdb and Path(receptor_pdb).is_file():
        for line in Path(receptor_pdb).read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.startswith(("HETATM", "ATOM")):
                continue
            resname = line[17:20].strip().upper()
            aname = line[12:16].strip().upper()
            if resname in {"HOH", "WAT", "SOL"} and aname.startswith("O"):
                try:
                    wx, wy, wz = float(line[30:38]), float(line[38:46]), float(line[46:54])
                except ValueError:
                    continue
                if any((wx - px) ** 2 + (wy - py) ** 2 + (wz - pz) ** 2 <= cutoff2 for px, py, pz in pert_pts_a):
                    waters_near_pert += 1

    if pert_pts_a and cofactor_path and Path(cofactor_path).is_file():
        cof_mol = _load(cofactor_path)
        if cof_mol is not None and cof_mol.GetNumConformers() > 0:
            cconf = cof_mol.GetConformer()
            for idx in range(cof_mol.GetNumAtoms()):
                cpos = cconf.GetAtomPosition(idx)
                if any(
                    (float(cpos.x) - px) ** 2 + (float(cpos.y) - py) ** 2 + (float(cpos.z) - pz) ** 2 <= cutoff2
                    for px, py, pz in pert_pts_a
                ):
                    cofactor_near_pert = True
                    break

    bridge_recommended = bool(
        total_pert > int(max_perturbed_heavy) or ring_breaking or max(pert_a, pert_b) > 10
    )

    bridge_smiles: str | None = None
    split_edges: list[dict[str, Any]] = []
    if bridge_recommended and mcs_mol is not None and mcs_atoms >= 4:
        # Synthesize an intermediate bridge molecule by trimming half of the larger differing
        # branch back toward the shared MCS core (keeps all MCS atoms + closest half of non-MCS atoms).
        larger_mol, larger_match = (mol_b, match_b) if pert_b >= pert_a else (mol_a, match_a)
        non_mcs = [idx for idx in range(larger_mol.GetNumAtoms()) if idx not in larger_match]
        # BFS order from MCS boundary so we keep the proximal half and drop the distal half
        dist_from_mcs: dict[int, int] = {idx: 0 for idx in larger_match}
        frontier = list(larger_match)
        while frontier:
            nxt: list[int] = []
            for cur in frontier:
                for nb in larger_mol.GetAtomWithIdx(cur).GetNeighbors():
                    ni = nb.GetIdx()
                    if ni not in dist_from_mcs:
                        dist_from_mcs[ni] = dist_from_mcs[cur] + 1
                        nxt.append(ni)
            frontier = nxt
        non_mcs_sorted = sorted(non_mcs, key=lambda i: (dist_from_mcs.get(i, 999), i))
        # Try keeping half of non-MCS atoms, falling back to pure MCS core if ring cut fails sanitization
        for keep_n in (max(0, len(non_mcs_sorted) // 2), 0):
            drop_set = set(non_mcs_sorted[keep_n:])
            # Never leave a broken half-ring: if any atom of a non-MCS ring is dropped, drop all non-MCS atoms of that ring
            ring_info = larger_mol.GetRingInfo().AtomRings()
            changed = True
            while changed:
                changed = False
                for ring in ring_info:
                    rset = set(ring)
                    if (rset & drop_set) and not rset.issubset(drop_set | larger_match):
                        extra = rset - larger_match - drop_set
                        if extra:
                            drop_set.update(extra)
                            changed = True
            rw = Chem.RWMol(larger_mol)
            for idx in sorted(drop_set, reverse=True):
                rw.RemoveAtom(idx)
            cand = rw.GetMol()
            try:
                Chem.SanitizeMol(cand)
                frags = Chem.GetMolFrags(cand, asMols=True, sanitizeFrags=True)
                if frags:
                    main_frag = max(frags, key=lambda fm: fm.GetNumHeavyAtoms())
                    can_smi = Chem.MolToSmiles(main_frag, isomericSmiles=True, canonical=True)
                    smi_a = Chem.MolToSmiles(mol_a, isomericSmiles=True, canonical=True)
                    smi_b = Chem.MolToSmiles(mol_b, isomericSmiles=True, canonical=True)
                    if can_smi and can_smi not in {smi_a, smi_b}:
                        bridge_smiles = can_smi
                        break
            except Exception:
                continue

        if bridge_smiles:
            bridge_id = f"bridge_{from_id}_{to_id}"
            bm = Chem.MolFromSmiles(bridge_smiles)
            b_heavy = bm.GetNumHeavyAtoms() if bm is not None else mcs_atoms
            split_edges = [
                {
                    "from_id": from_id,
                    "to_id": bridge_id,
                    "est_perturbed_heavy": max(1, abs(heavy_a - b_heavy) + max(0, pert_a - max(0, b_heavy - mcs_atoms))),
                },
                {
                    "from_id": bridge_id,
                    "to_id": to_id,
                    "est_perturbed_heavy": max(1, abs(heavy_b - b_heavy) + max(0, pert_b - max(0, b_heavy - mcs_atoms))),
                },
            ]

    warnings: list[str] = []
    if bridge_recommended:
        warnings.append(
            f"Hard perturbation ({total_pert} perturbed heavy atoms, ring_breaking={ring_breaking}); bridge split recommended"
        )
    if waters_near_pert > 0:
        warnings.append(f"{waters_near_pert} crystal water(s) within {water_proximity_angstrom:.1f} A of perturbed atoms")
    if cofactor_near_pert:
        warnings.append(f"Cofactor within {water_proximity_angstrom:.1f} A of perturbed atoms (must retain in bound leg)")
    if requires_coion:
        warnings.append(f"Net charge change delta_q={delta_q:+d} (alchemical co-ion enabled)")

    return {
        "schema": "md-fep-preflight-bridge/1",
        "ok": True,
        "from_id": str(from_id),
        "to_id": str(to_id),
        "mcs_heavy_atoms": mcs_atoms,
        "perturbed_heavy_a": pert_a,
        "perturbed_heavy_b": pert_b,
        "total_perturbed_heavy": total_pert,
        "ring_breaking_detected": bool(ring_breaking),
        "delta_formal_charge": delta_q,
        "requires_coion": requires_coion,
        "waters_within_5A_of_perturbation": waters_near_pert,
        "cofactor_within_5A_of_perturbation": cofactor_near_pert,
        "bridge_recommended": bridge_recommended,
        "bridge_molecule_smiles": bridge_smiles,
        "recommended_split_edges": split_edges,
        "warnings": warnings,
    }


def record_fep_calibration_to_ledger(
    ledger_dir: str | Path,
    edge_record: Mapping[str, Any],
    *,
    protonation_audit: Mapping[str, Any] | None = None,
    preflight_audit: Mapping[str, Any] | None = None,
    source: str = "prism_fep_calibration",
) -> dict[str, Any]:
    """Persist verified RBFE convergence & L0+ physics calibration metrics into ``md-ledger``.

    Allows downstream RSI policy evolution to distinguish true low binding affinity from
    unconverged sampling (low overlap / high hysteresis), ligand unbinding drift, or
    setup defects (missing cofactor / protonation mismatch / LINCS instability).
    """
    try:
        from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir
    except ImportError:
        harness_src = Path(__file__).resolve().parents[2] / "moldarwin" / "src"
        if str(harness_src) not in sys.path:
            sys.path.insert(0, str(harness_src))
        from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir

    from_id = str(edge_record.get("from_id") or edge_record.get("ligand_a") or "ref")
    to_id = str(edge_record.get("to_id") or edge_record.get("ligand_b") or edge_record.get("parent_id") or "mut")
    edge_id = str(edge_record.get("edge_id") or edge_record.get("edge") or f"{from_id}->{to_id}")
    ddg = edge_record.get("ddg_kcal_mol", edge_record.get("pred_ddg_kcal_mol"))
    ddg_err = edge_record.get("ddg_err_kcal_mol", edge_record.get("pred_ddg_err_kcal_mol"))
    overlap = edge_record.get("min_phase_space_overlap", edge_record.get("phase_space_overlap"))
    hyst = edge_record.get("hysteresis_kcal_mol")
    l0_plus = edge_record.get("physics_l0_plus_audit") or {}
    drift_a = l0_plus.get("max_endstate_ligand_drift_angstrom")
    pocket_waters = l0_plus.get("pocket_water_count_8A")
    cofactor_present = l0_plus.get("cofactor_present")
    if cofactor_present is None and "cofactor_resnames" in l0_plus:
        cofactor_present = bool(l0_plus["cofactor_resnames"])
    coion_applied = l0_plus.get("coion_applied")
    l0_plus_passed = l0_plus.get("passed") is True
    converged = edge_record.get("converged") is True and not _fep_edge_vetoed(edge_record)

    # A displaced ligand or absent snapshot alone does not diagnose a build defect.
    failure_modes: list[str] = []
    if "run_protocol" in edge_record and (edge_record.get("run_protocol") or {}).get("passed") is not True:
        failure_modes.append("unverified_run_protocol")
        converged = False
    geometry = l0_plus.get("bound_geometry") or {}
    flags = list(l0_plus.get("flags") or [])
    if "BOUND_LIGAND_DRIFT_UNAVAILABLE" in flags:
        failure_modes.append("geometry_unavailable")
    elif any(flag.startswith("BOUND_LIGAND_DRIFT_EXCEEDED") for flag in flags) or (
        drift_a is not None and float(drift_a) > float(geometry.get("threshold_angstrom", 3.5))
    ):
        failure_modes.append("ligand_drift")
    phase_hyst = [edge_record.get(f"{leg}_hysteresis_kcal_mol") for leg in ("bound", "unbound")]
    if ((overlap is not None and not DEFAULT_MIN_OVERLAP_THRESHOLD <= float(overlap) <= 1)
            or (ddg_err is not None and not 0 < float(ddg_err) <= DEFAULT_MAX_EDGE_UNCERTAINTY_KCAL)
            or any(v is not None and not 0 <= float(v) <= DEFAULT_FEP_HYSTERESIS_LIMIT_KCAL
                   for v in [hyst, *phase_hyst])):
        failure_modes.append("unconverged_sampling")
        converged = False
    if any(flag.startswith(("LINCS_WARNINGS", "BAROSTAT_OSCILLATION_WARNINGS")) for flag in flags):
        failure_modes.append("simulation_instability")
    if "MISSING_EXPECTED_COFACTOR" in flags or "INVALID_COION_METADATA" in flags or (
        isinstance(protonation_audit, Mapping) and protonation_audit.get("any_charge_mismatch")
    ):
        failure_modes.append("build_defect")
    if any(isinstance(check, Mapping) and check.get("error") for check in (protonation_audit, preflight_audit)):
        failure_modes.append("incomplete_preflight")
    if not l0_plus_passed and not failure_modes:
        failure_modes.append("physics_audit_failed")
    if failure_modes:
        converged = False
    failure_mode = ",".join(failure_modes) if failure_modes else "none"

    meta = {
        "diagnostic_only": True,
        "edge_id": edge_id,
        "summary_sha256": edge_record.get("summary_sha256"),
        "l0_passed": edge_record.get("l0_passed"),
        "from_id": from_id,
        "to_id": to_id,
        "ddg_err_kcal_mol": ddg_err,
        "converged": converged,
        "l0_plus_passed": l0_plus_passed,
        "failure_mode": failure_mode,
        "l0_plus_flags": flags,
        "n_repeats": edge_record.get("n_repeats", 1),
        "repeat_pocket_water_counts_8A": l0_plus.get("repeat_pocket_water_counts_8A"),
        "bound_hysteresis_kcal_mol": phase_hyst[0],
        "unbound_hysteresis_kcal_mol": phase_hyst[1],
        "drift_method": geometry.get("method"),
        "drift_threshold_angstrom": geometry.get("threshold_angstrom"),
        "protonation_mismatch": bool(protonation_audit.get("any_charge_mismatch"))
        if isinstance(protonation_audit, Mapping)
        else False,
        "bridge_recommended": bool(preflight_audit.get("bridge_recommended"))
        if isinstance(preflight_audit, Mapping)
        else False,
    }

    ledger = WorkspaceLedger(resolve_ledger_dir(ledger_dir=Path(ledger_dir).expanduser()))
    ledger.init()
    written = 0
    metrics_to_write: list[tuple[str, Any]] = [
        ("fep_ddg_kcal_mol", ddg),
        ("fep_phase_space_overlap", overlap),
        ("fep_hysteresis_kcal_mol", hyst),
        ("fep_bound_ligand_drift_angstrom", drift_a),
        ("fep_pocket_water_count", pocket_waters),
        ("fep_cofactor_present", int(cofactor_present) if type(cofactor_present) is bool else None),
        ("fep_coion_applied", int(coion_applied) if type(coion_applied) is bool else None),
        ("fep_l0_plus_passed", 1 if (converged and l0_plus_passed) else 0),
    ]
    with ledger.batch_write():
        previous = {
            (r.endpoint, r.value) for r in ledger.list_measurements(parent_id=to_id)
            if r.source == source and r.metadata == meta and meta["summary_sha256"]
        }
        for endpoint, val in metrics_to_write:
            if val is None or (endpoint, val) in previous:
                continue
            ledger.record_measurement(
                parent_id=to_id,
                endpoint=endpoint,
                value=val,
                evidence_class="predicted_model",
                source=source,
                metadata=meta,
            )
            written += 1
        ledger.append_event(
            "prism_fep_calibration",
            {
                "edge_id": edge_id,
                "parent_id": to_id,
                "failure_mode": failure_mode,
                "converged": converged,
                "l0_plus_passed": l0_plus_passed,
                "measurements_written": written,
            },
        )
    return {
        "ok": True,
        "edge_id": edge_id,
        "parent_id": to_id,
        "failure_mode": failure_mode,
        "measurements_written": written,
    }


def patch_standard_md_for_hardware(
    md_dir: str | Path,
    *,
    hmr: bool = True,
    h_mass_amu: float = 3.024,
    update_gpu: bool = True,
    vdw_potential_switch: bool = True,
    omp_threads: int = 4,
) -> dict[str, Any]:
    """Harden & accelerate standard non-FEP PRISM MD (HMR 4 fs, Potential-switch, -update gpu)."""
    root = Path(md_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"MD directory not found: {root}")

    from prism.hmr import repartition_tree

    if any(root.rglob("md.cpt")) or any(root.rglob("md.log")):
        raise ValueError("MD production exists. Use a fresh directory before changing the protocol.")
    hmr_fixes = repartition_tree(root, float(h_mass_amu), fep=False) if hmr else []

    def _set_key(text: str, key: str, value: str) -> str:
        pat = re.compile(rf"(?im)^(\s*{key.replace('-', '[-_]')}\s*=\s*).*$")
        if pat.search(text):
            return pat.sub(rf"\g<1>{value}", text)
        return text.rstrip() + f"\n{key} = {value}\n"

    patched_mdps = 0
    for mdp in sorted(root.rglob("*.mdp")):
        txt = mdp.read_text(encoding="utf-8", errors="replace")
        new_txt = txt
        is_em = "em" in mdp.stem.lower()
        if not is_em:
            if vdw_potential_switch:
                m_rvdw = re.search(r"(?im)^\s*rvdw\s*=\s*([0-9]+(?:\.[0-9]+)?)", new_txt)
                eff_rvdw = float(m_rvdw.group(1)) if m_rvdw else 1.0
                new_txt = _set_key(new_txt, "vdwtype", "Cut-off")
                new_txt = _set_key(new_txt, "vdw-modifier", "Potential-switch")
                new_txt = _set_key(new_txt, "rvdw-switch", f"{max(0.80, round(eff_rvdw - 0.10, 2)):.2f}")
            if "npt" in mdp.stem.lower():
                new_txt = _set_key(new_txt, "refcoord_scaling", "com")
                new_txt = _set_key(new_txt, "tau_p", "5.0")
                new_txt = _set_key(new_txt, "nstlist", "40")
            elif "md" in mdp.stem.lower() or "prod" in mdp.stem.lower():
                if hmr:
                    m_dt = re.search(r"(?im)^\s*dt\s*=\s*([0-9.]+)", new_txt)
                    m_ns = re.search(r"(?im)^\s*nsteps\s*=\s*([0-9]+)", new_txt)
                    old_dt = float(m_dt.group(1)) if m_dt else 0.002
                    old_ns = int(m_ns.group(1)) if m_ns else 500000
                    total_ps = old_dt * old_ns
                    new_ns = max(1000, int(round(total_ps / 0.004)))
                    new_txt = _set_key(new_txt, "dt", "0.004")
                    new_txt = _set_key(new_txt, "nsteps", str(new_ns))
                    new_txt = _set_key(new_txt, "nstlist", "40")
                    new_txt = _set_key(new_txt, "constraints", "h-bonds")
        if new_txt != txt:
            mdp.write_text(new_txt, encoding="utf-8")
            patched_mdps += 1

    upd_flag = "-update gpu" if update_gpu else "-update cpu"
    md_flags = f"-nb gpu -bonded gpu -pme gpu {upd_flag} -pin off"
    patched_scripts: list[str] = []
    for sh in sorted(root.rglob("*.sh")):
        txt = sh.read_text(encoding="utf-8", errors="replace")
        new_txt = txt.replace("-update cpu", upd_flag).replace("-bonded cpu", "-bonded gpu")
        if new_txt != txt:
            sh.write_text(new_txt, encoding="utf-8")
            patched_scripts.append(str(sh.relative_to(root)))

    return {
        "schema": "md-standard-hardware-patch/1",
        "md_dir": str(root),
        "hmr_enabled": bool(hmr),
        "update_gpu": bool(update_gpu),
        "mdrun_flags": md_flags,
        "omp_threads": int(omp_threads),
        "patched_mdps": patched_mdps,
        "patched_scripts": patched_scripts,
        "hmr_fixes": hmr_fixes,
    }


# ---------------------------------------------------------------------------
# Pure-Python 3D Geometry, PBC Wrapping, Horn Quaternion Kabsch, & Log Parser
# ---------------------------------------------------------------------------


def _is_protein_resname(resname: str) -> bool:
    up = resname.strip().upper()
    if up in _BASE_AMINO_ACIDS:
        return True
    return len(up) == 4 and up[0] in {"N", "C"} and up[1:] in _BASE_AMINO_ACIDS


def _is_hydrogen_atom_name(atom_name: str) -> bool:
    s = atom_name.strip().upper()
    if not s:
        return False
    if s[0] == "H":
        return True
    return len(s) >= 2 and s[0].isdigit() and s[1] == "H"


def _is_polar_atom_name(atom_name: str, *, include_halogen_f: bool) -> bool:
    s = re.sub(r"^[0-9]+", "", atom_name.strip().upper())
    if not s:
        return False
    if s.startswith(("N", "O", "S")):
        return True
    return bool(include_halogen_f and s.startswith("F") and not s.startswith("FE"))


def _jacobi_max_eigenvector_4x4(mat: list[list[float]]) -> tuple[float, float, float, float]:
    """Compute unit eigenvector for the maximum eigenvalue of a 4x4 real symmetric matrix."""
    a = [[float(mat[r][c]) for c in range(4)] for r in range(4)]
    v = [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]

    for _ in range(30):
        max_off = 0.0
        for p in range(4):
            for q in range(p + 1, 4):
                max_off = max(max_off, abs(a[p][q]))
        if max_off < 1e-14:
            break

        for p in range(4):
            for q in range(p + 1, 4):
                apq = a[p][q]
                if abs(apq) < 1e-15:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c

                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0

                for r in range(4):
                    if r != p and r != q:
                        arp = a[r][p]
                        arq = a[r][q]
                        a[r][p] = c * arp - s * arq
                        a[p][r] = a[r][p]
                        a[r][q] = s * arp + c * arq
                        a[q][r] = a[r][q]

                for r in range(4):
                    vrp = v[r][p]
                    vrq = v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq

    best_col = max(range(4), key=lambda col: a[col][col])
    q0, q1, q2, q3 = v[0][best_col], v[1][best_col], v[2][best_col], v[3][best_col]
    norm = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
    if norm < 1e-15:
        return (1.0, 0.0, 0.0, 0.0)
    return (q0 / norm, q1 / norm, q2 / norm, q3 / norm)


def _kabsch_rotation_matrix_3x3(
    cur_centered: Sequence[tuple[float, float, float]],
    ref_centered: Sequence[tuple[float, float, float]],
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Optimal proper rotation R in SO(3) minimizing sum ||R * cur_i - ref_i||^2 (Horn 1987)."""
    sxx = sxy = sxz = syx = syy = syz = szx = szy = szz = 0.0
    for (px, py, pz), (qx, qy, qz) in zip(cur_centered, ref_centered, strict=True):
        sxx += px * qx
        sxy += px * qy
        sxz += px * qz
        syx += py * qx
        syy += py * qy
        syz += py * qz
        szx += pz * qx
        szy += pz * qy
        szz += pz * qz

    f_mat = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, szy + syz],
        [sxy - syx, szx + sxz, szy + syz, -sxx - syy + szz],
    ]
    q0, q1, q2, q3 = _jacobi_max_eigenvector_4x4(f_mat)
    r00 = q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3
    r01 = 2.0 * (q1 * q2 - q0 * q3)
    r02 = 2.0 * (q1 * q3 + q0 * q2)
    r10 = 2.0 * (q1 * q2 + q0 * q3)
    r11 = q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3
    r12 = 2.0 * (q2 * q3 - q0 * q1)
    r20 = 2.0 * (q1 * q3 - q0 * q2)
    r21 = 2.0 * (q2 * q3 + q0 * q1)
    r22 = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3
    return ((r00, r01, r02), (r10, r11, r12), (r20, r21, r22))


def _centroid(pts: Sequence[tuple[float, float, float]]) -> tuple[float, float, float]:
    n = len(pts)
    if n == 0:
        return (0.0, 0.0, 0.0)
    sx = sy = sz = 0.0
    for x, y, z in pts:
        sx += x
        sy += y
        sz += z
    inv = 1.0 / n
    return (sx * inv, sy * inv, sz * inv)


def _apply_rot(
    pts: Sequence[tuple[float, float, float]],
    center: tuple[float, float, float],
    rot: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
) -> list[tuple[float, float, float]]:
    cx, cy, cz = center
    (r00, r01, r02), (r10, r11, r12), (r20, r21, r22) = rot
    out: list[tuple[float, float, float]] = []
    for x, y, z in pts:
        vx, vy, vz = x - cx, y - cy, z - cz
        out.append(
            (
                r00 * vx + r01 * vy + r02 * vz,
                r10 * vx + r11 * vy + r12 * vz,
                r20 * vx + r21 * vy + r22 * vz,
            )
        )
    return out


def _rmsd_no_superposition(
    a: Sequence[tuple[float, float, float]],
    b: Sequence[tuple[float, float, float]],
) -> float:
    if not a:
        return 0.0
    acc = 0.0
    for (ax, ay, az), (bx, by, bz) in zip(a, b, strict=True):
        dx, dy, dz = ax - bx, ay - by, az - bz
        acc += dx * dx + dy * dy + dz * dz
    return math.sqrt(acc / len(a))


def _gro_box_angstrom(values: Sequence[float]) -> _Box | None:
    """Decode GROMACS a.x, b.y, c.z, a.y, a.z, b.x, b.z, c.x, c.y in nm."""
    if not any(values):
        return None  # Nonperiodic MD snapshot. FEP requires an explicit box.
    ax, by, cz = values[:3]
    if min(ax, by, cz) <= 0:
        raise ValueError("Non-positive periodic box length")
    if len(values) == 9:
        ay, az, bx, bz, cx, cy = values[3:]
        if ay or az or bz:
            raise ValueError("Invalid GROMACS box orientation")
        if bx or cx or cy:
            return 10 * ax, 10 * by, 10 * cz, 10 * bx, 10 * cx, 10 * cy
    return 10 * ax, 10 * by, 10 * cz


def _nearest_image(point: _Point, origin: _Point, box: _Box | None) -> _Point:
    """Image point nearest origin, retaining the shear of a triclinic GRO cell."""
    if box is None:
        return point
    x, y, z = point
    dx, dy, dz = x - origin[0], y - origin[1], z - origin[2]
    ax, by, cz = box[:3]
    if len(box) == 3:
        return x - round(dx / ax) * ax, y - round(dy / by) * by, z - round(dz / cz) * cz

    # A reduced GROMACS box is triangular. Bound the candidate c and b
    # translations by the best distance so far. For each, a is determined
    # by rounding along x. Independent fractional rounding can miss a neighbor.
    bx, cx, cy = box[3:]
    k0 = round(dz / cz)
    j0 = round((dy - k0 * cy) / by)
    i0 = round((dx - k0 * cx - j0 * bx) / ax)
    best = (x - k0 * cx - j0 * bx - i0 * ax, y - k0 * cy - j0 * by, z - k0 * cz)
    radius = math.dist(best, origin)
    for k in range(math.ceil((dz - radius) / cz), math.floor((dz + radius) / cz) + 1):
        rz = dz - k * cz
        if abs(rz) >= radius:
            continue
        limit = math.sqrt(max(0.0, radius * radius - rz * rz))
        rem_y = dy - k * cy
        for j in range(math.ceil((rem_y - limit) / by), math.floor((rem_y + limit) / by) + 1):
            if k == k0 and j == j0:
                continue
            i = round((dx - k * cx - j * bx) / ax)
            candidate = (x - k * cx - j * bx - i * ax, y - k * cy - j * by, z - k * cz)
            distance = math.dist(candidate, origin)
            if distance < radius:
                best, radius = candidate, distance
    return best


def _whole_backbone(points: Sequence[_Point], box: _Box | None) -> list[_Point]:
    """Follow the ordered backbone through the cell instead of fitting split chains."""
    whole = [points[0]]
    for point in points[1:]:
        whole.append(_nearest_image(point, whole[-1], box))
    return whole


def _wrap_ligand_to_protein_pbc(
    lig_pts: Sequence[_Point], bb_pts: Sequence[_Point], box_A: _Box | None,
) -> list[_Point]:
    """Keep a compact ligand intact and move its centroid into the protein image."""
    if not lig_pts or box_A is None:
        return list(lig_pts)
    whole_lig = [_nearest_image(pt, lig_pts[0], box_A) for pt in lig_pts]
    center = _centroid(whole_lig)
    image = _nearest_image(center, _centroid(bb_pts), box_A)
    dx, dy, dz = _relative(image, center)
    return [(x + dx, y + dy, z + dz) for x, y, z in whole_lig]


def _relative(point: _Point, center: _Point) -> _Point:
    return point[0] - center[0], point[1] - center[1], point[2] - center[2]


def _pbc_dist_sq(p1: _Point, p2: _Point, box_A: _Box | None) -> float:
    dx, dy, dz = _relative(_nearest_image(p1, p2, box_A), p2)
    return dx * dx + dy * dy + dz * dz


def _parse_gromacs_logs(work_dir: Path) -> dict[str, Any]:
    """Extract ``em_max_force``, logged ``sim_ns``, and divergence tokens from ``*.log``."""
    log_files = sorted(work_dir.glob("*.log"))
    if not log_files and work_dir.parent.is_dir():
        log_files = sorted(work_dir.parent.glob("*.log"))

    em_max_force: float | None = None
    em_not_converged = False
    divergence_codes: set[str] = set()
    max_prod_time_ps: float | None = None

    em_logs = [p for p in log_files if p.name.lower().startswith(("em", "minim"))]
    other_logs = [p for p in log_files if p not in em_logs]

    for path in [*em_logs, *other_logs]:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        for code, pattern in _FORBIDDEN_LOG_PATTERNS.items():
            if pattern.search(text):
                divergence_codes.add(code)

        if path in em_logs or em_max_force is None:
            matches = list(_MAX_FORCE_RE.finditer(text)) or list(_FMAX_EQ_RE.finditer(text))
            if matches:
                try:
                    val = float(matches[-1].group(1))
                    if math.isfinite(val):
                        em_max_force = val
                except ValueError:
                    pass
            if path in em_logs and _EM_NOT_CONVERGED_RE.search(text):
                em_not_converged = True

        if path.name.lower() == "md.log":
            lines = text.splitlines()
            for i, ln in enumerate(lines[:-1]):
                hdr = ln.split()
                if hdr == ["Step", "Time"]:
                    vals = lines[i + 1].split()
                    if len(vals) >= 2:
                        try:
                            t_ps = float(vals[1])
                            if math.isfinite(t_ps):
                                max_prod_time_ps = (
                                    t_ps if max_prod_time_ps is None else max(max_prod_time_ps, t_ps)
                                )
                        except ValueError:
                            pass

    return {
        "em_max_force": em_max_force,
        "em_not_converged": em_not_converged,
        "divergence_codes": sorted(divergence_codes),
        "log_sim_ns": round(max_prod_time_ps / 1000.0, 4) if max_prod_time_ps is not None else None,
        "log_files": [str(p) for p in log_files],
    }


def _parse_gro_frames(
    gro_path: Path,
) -> tuple[list[_GroAtom], list[list[_Point]], list[_Box | None], list[float | None]]:
    """Parse one or more concatenated frames from a GROMACS ``.gro`` file (converting ``nm -> Å``)."""
    chk = validate_gro_integrity(gro_path)
    if not chk["valid"]:
        raise ValueError(f"Corrupted GRO file {gro_path}: {chk['errors'][:3]}")

    lines = gro_path.read_text(encoding="utf-8", errors="replace").splitlines()
    while lines and not lines[-1].strip():
        lines.pop()

    n_atoms = chk["declared_atoms"]
    span = n_atoms + 3
    n_frames = len(lines) // span

    topology: list[_GroAtom] = []
    frames_coords: list[list[_Point]] = []
    frames_boxes: list[_Box | None] = []
    frames_times_ps: list[float | None] = []

    for f_idx in range(n_frames):
        base = f_idx * span
        title = lines[base]
        t_match = _GRO_TIME_RE.search(title)
        t_ps = float(t_match.group(1)) if t_match else None
        frames_times_ps.append(t_ps)

        coords: list[tuple[float, float, float]] = []
        for i, line in enumerate(lines[base + 2 : base + 2 + n_atoms]):
            atom = (int(line[:5]), line[5:10].strip(), line[10:15].strip(), int(line[15:20]))
            if f_idx == 0:
                topology.append(atom)
            elif atom != topology[i]:
                raise ValueError(f"Inconsistent GRO atom identity in {gro_path}, frame {f_idx}, atom {i + 1}")
            coords.append(
                (
                    10.0 * float(line[20:28].strip()),
                    10.0 * float(line[28:36].strip()),
                    10.0 * float(line[36:44].strip()),
                )
            )
        frames_coords.append(coords)

        box_parts = [float(tok) for tok in lines[base + 2 + n_atoms].split()]
        frames_boxes.append(_gro_box_angstrom(box_parts))

    return topology, frames_coords, frames_boxes, frames_times_ps


def _collect_pure_python_gro_trajectory(
    work_dir: Path,
) -> tuple[
    Path,
    Path,
    str,
    list[_GroAtom],
    list[list[_Point]],
    list[_Box | None],
    list[float | None],
]:
    """Locate multi-frame ``.gro`` or assemble chronological stage snapshots in pure Python."""
    traj_candidates = [
        work_dir / "md_traj.gro",
        work_dir / "traj.gro",
        work_dir / "md_frames.gro",
        work_dir / "md_whole_moldarwin.gro",
        work_dir / "md_whole.gro",
        work_dir / "md.gro",
    ]
    for cand in traj_candidates:
        if cand.is_file():
            topo, frames, boxes, times = _parse_gro_frames(cand)
            if len(frames) >= 2:
                return cand, cand, "pure_python_multiframe_gro", topo, frames, boxes, times

    stage_order = (
        "solv_ions.gro",
        "complex_solv_ions.gro",
        "system.gro",
        "complex.gro",
        "em.gro",
        "nvt.gro",
        "npt.gro",
        "npt_release.gro",
        "md.gro",
    )
    existing_stages = [work_dir / name for name in stage_order if (work_dir / name).is_file()]
    if not existing_stages:
        any_gros = sorted(work_dir.glob("*.gro"))
        if not any_gros:
            raise FileNotFoundError(f"No .gro or readable .xtc trajectory found in {work_dir}")
        existing_stages = any_gros

    # Prefer starting from em.gro when multiple stage files exist so pre-minimization
    # clashes don't distort reference coordinates; include initial gro if only md.gro + start exist.
    em_and_later = [
        p
        for p in existing_stages
        if p.name in {"em.gro", "nvt.gro", "npt.gro", "npt_release.gro", "md.gro"}
    ]
    selected_files = em_and_later if len(em_and_later) >= 2 else existing_stages

    ref_topo: list[_GroAtom] | None = None
    all_frames: list[list[_Point]] = []
    all_boxes: list[_Box | None] = []
    all_times: list[float | None] = []
    used_files: list[Path] = []

    # Anchor atom count to the latest stage file (typically md.gro).
    anchor_topo, _, _, _ = _parse_gro_frames(selected_files[-1])
    target_n_atoms = len(anchor_topo)

    for gpath in selected_files:
        topo, frames, boxes, times = _parse_gro_frames(gpath)
        if len(topo) != target_n_atoms:
            continue
        if topo != anchor_topo:
            raise ValueError(f"Inconsistent GRO atom identities between {gpath} and {selected_files[-1]}")
        if ref_topo is None:
            ref_topo = topo
        all_frames.extend(frames)
        all_boxes.extend(boxes)
        all_times.extend(times)
        used_files.append(gpath)

    assert ref_topo is not None and used_files
    backend = (
        "pure_python_stage_snapshots_gro" if len(used_files) > 1 else "pure_python_single_gro"
    )
    return used_files[0], used_files[-1], backend, ref_topo, all_frames, all_boxes, all_times


def _export_whole_gro_xtc(
    work_dir: Path,
    tpr_path: Path,
    xtc_path: Path,
    gmx_bin: str,
    *,
    ligand_resname: str | None = None,
) -> tuple[Path, Path]:
    """Export whole-molecule solute ``GRO + XTC`` via ``gmx trjconv`` on GROMACS 2026 TPR v138.

    Writes ``Protein + ligand`` only (skipping 90%+ bulk water atoms) whenever ``gmx make_ndx``
    succeeds, falling back transparently to ``System`` if custom index creation fails.
    """
    # Do not reuse unprovenanced exports from a previous run in the same directory.
    import tempfile

    work_dir = Path(tempfile.mkdtemp(prefix=".prism-trajectory-", dir=work_dir))
    whole_gro = work_dir / "md_whole_moldarwin.gro"
    whole_xtc = work_dir / "md_whole_moldarwin.xtc"
    gmx = shutil.which(gmx_bin) or gmx_bin
    ndx_path = work_dir / "md_solute_moldarwin.ndx"
    sel_group = "System"
    extra_ndx: list[str] = []
    if ligand_resname and (not whole_gro.is_file() or not whole_xtc.is_file()):
        try:
            mk = subprocess.run(
                [gmx, "make_ndx", "-f", str(tpr_path), "-o", str(ndx_path)],
                input=f'"Protein" | r {ligand_resname}\nq\n',
                text=True,
                capture_output=True,
                timeout=60,
            )
            if mk.returncode == 0 and ndx_path.is_file():
                group_names = re.findall(r"^\[\s*([^\]]+?)\s*\]", ndx_path.read_text(encoding="utf-8", errors="ignore"), re.M)
                if group_names:
                    sel_group = group_names[-1]
                    extra_ndx = ["-n", str(ndx_path)]
        except Exception:
            sel_group = "System"
            extra_ndx = []

    if not whole_gro.is_file():
        subprocess.run(
            [
                gmx,
                "trjconv",
                "-s",
                str(tpr_path),
                "-f",
                str(xtc_path),
                *extra_ndx,
                "-o",
                str(whole_gro),
                "-dump",
                "0",
                "-pbc",
                "whole",
            ],
            input=f"{sel_group}\n",
            text=True,
            capture_output=True,
            check=True,
            timeout=120,
        )
    if not whole_xtc.is_file():
        subprocess.run(
            [
                gmx,
                "trjconv",
                "-s",
                str(tpr_path),
                "-f",
                str(xtc_path),
                *extra_ndx,
                "-o",
                str(whole_xtc),
                "-pbc",
                "whole",
            ],
            input=f"{sel_group}\n",
            text=True,
            capture_output=True,
            check=True,
            timeout=300,
        )
    return whole_gro, whole_xtc


def _try_extract_with_mdanalysis(
    work_dir: Path,
    *,
    xtc_path: Path,
    ligand_resname: str,
    pocket_cutoff_A: float,
    hbond_dist_A: float,
    gmx_bin: str,
) -> dict[str, Any] | None:
    """Lazy-load ``MDAnalysis`` when installed; return ``None`` if ``MDAnalysis`` is absent."""
    try:
        import MDAnalysis as mda
        import numpy as np
        from MDAnalysis.analysis import align, rms
        from MDAnalysis.lib import distances
    except ImportError:
        return None

    tpr_path = work_dir / "md.tpr" if (work_dir / "md.tpr").is_file() else None
    whole_export = xtc_path.name in {"md_whole_moldarwin.xtc", "md_whole.xtc"}
    candidates = ([xtc_path.with_suffix(".gro")] if whole_export else []) + [
        work_dir / name for name in ("md.gro", "npt_release.gro", "npt.gro", "em.gro", "solv_ions.gro")
    ]
    fallback_gro = next((p for p in candidates if p.is_file()), None)

    # An existing whole-molecule export can contain only the solute. Bind it
    # to its own topology. Prefer the raw production trajectory when present.
    if whole_export and xtc_path.with_suffix(".gro").is_file():
        tpr_path = None
    if tpr_path is not None:
        try:
            u = mda.Universe(str(tpr_path), str(xtc_path))
            topo_used = tpr_path
            backend = "mdanalysis_tpr_xtc"
        except (ValueError, OSError, NotImplementedError, EOFError) as exc:
            if fallback_gro is not None:
                u = mda.Universe(str(fallback_gro), str(xtc_path))
                backend = f"mdanalysis_gro_xtc_existing_after_{type(exc).__name__}"
                topo_used = fallback_gro
            elif shutil.which(gmx_bin) is not None:
                whole_gro, whole_xtc = _export_whole_gro_xtc(
                    work_dir, tpr_path, xtc_path, gmx_bin, ligand_resname=ligand_resname
                )
                u = mda.Universe(str(whole_gro), str(whole_xtc))
                backend = f"mdanalysis_gro_xtc_fallback_after_{type(exc).__name__}"
                topo_used = whole_gro
                xtc_path = whole_xtc
            else:
                raise
    elif fallback_gro is not None:
        u = mda.Universe(str(fallback_gro), str(xtc_path))
        backend = "mdanalysis_gro_xtc"
        topo_used = fallback_gro
    else:
        return None

    protein_bb = u.select_atoms("protein and name N CA C")
    if len(protein_bb) == 0:
        raise ValueError("Trajectory topology contains no protein backbone atoms")
    ligand_heavy = u.select_atoms(f"resname {ligand_resname} and not name H* [0-9]H*")
    if len(ligand_heavy) == 0:
        raise ValueError(f"No heavy atoms found for ligand resname {ligand_resname!r}")
    protein_heavy = u.select_atoms("protein and not name H* [0-9]H*")
    lig_polar = u.select_atoms(f"resname {ligand_resname} and (name N* O* F* S*)")
    prot_polar = u.select_atoms("protein and (name N* O* S*)")

    def whole_coordinates(box: Any) -> tuple[Any, Any]:
        bb = protein_bb.positions.astype(float)
        lig = ligand_heavy.positions.astype(float)
        if not (np.isfinite(bb).all() and np.isfinite(lig).all()):
            raise ValueError("Non-finite trajectory coordinates")
        if box is not None:
            # MDAnalysis accepts the full six-component cell including angles.
            # Resolve individual atom jumps before matching the molecular images.
            steps = distances.minimize_vectors(np.diff(bb, axis=0), box)
            bb[1:] = bb[0] + np.cumsum(steps, axis=0)
            lig = lig[0] + distances.minimize_vectors(lig - lig[0], box)
            delta = lig.mean(axis=0) - bb.mean(axis=0)
            lig += distances.minimize_vectors(delta[None, :], box)[0] - delta
        return bb, lig

    u.trajectory[0]
    ref_bb, ref_lig = whole_coordinates(u.trajectory.ts.dimensions)
    ref_bb_center = ref_bb.mean(axis=0)
    ref_bb_centered = ref_bb - ref_bb_center
    ref_lig_centered = ref_lig - ref_bb_center

    bb_rmsds: list[float] = []
    lig_rmsds: list[float] = []
    times_ps: list[float] = []
    residue_contact_frames: dict[str, int] = {}
    any_pocket_contact_frames = 0
    polar_contact_frames = 0
    prot_res_ids = [f"{a.resname}{a.resid}" for a in protein_heavy]

    for ts in u.trajectory:
        times_ps.append(float(ts.time))
        cur_bb, cur_lig = whole_coordinates(ts.dimensions)
        cur_bb_center = cur_bb.mean(axis=0)
        rot, _ = align.rotation_matrix(cur_bb - cur_bb_center, ref_bb_centered)
        aligned_bb = (cur_bb - cur_bb_center) @ rot.T
        aligned_lig = (cur_lig - cur_bb_center) @ rot.T

        bb_rmsds.append(float(rms.rmsd(aligned_bb, ref_bb_centered, superposition=False)))
        lig_rmsds.append(float(rms.rmsd(aligned_lig, ref_lig_centered, superposition=False)))

        pairs = distances.capped_distance(
            protein_heavy.positions,
            ligand_heavy.positions,
            max_cutoff=pocket_cutoff_A,
            box=ts.dimensions,
            method="pkdtree",
            return_distances=False,
        )
        hit_labels = {prot_res_ids[int(idx)] for idx in pairs[:, 0]} if len(pairs) > 0 else set()
        if hit_labels:
            any_pocket_contact_frames += 1
            for label in hit_labels:
                residue_contact_frames[label] = residue_contact_frames.get(label, 0) + 1

        if len(lig_polar) > 0 and len(prot_polar) > 0:
            polar_pairs = distances.capped_distance(
                prot_polar.positions,
                lig_polar.positions,
                max_cutoff=hbond_dist_A,
                box=ts.dimensions,
                method="pkdtree",
                return_distances=False,
            )
            if len(polar_pairs) > 0:
                polar_contact_frames += 1

    assert topo_used is not None
    return {
        "topology_path": topo_used,
        "trajectory_path": xtc_path,
        "analysis_backend": backend,
        "n_atoms": len(u.atoms),
        "universe": u if xtc_path.name == "md.xtc" else None,
        "ligand_heavy_atoms": len(ligand_heavy),
        "bb_rmsds": bb_rmsds,
        "lig_rmsds": lig_rmsds,
        "times_ps": times_ps,
        "residue_contact_frames": residue_contact_frames,
        "any_pocket_contact_frames": any_pocket_contact_frames,
        "polar_contact_frames": polar_contact_frames,
    }


MD_TRAJECTORIES = (
    "md.xtc", "traj_comp.xtc", "md_whole_moldarwin.xtc", "md_whole.xtc",
    "md_traj.gro", "traj.gro", "md_frames.gro", "md_whole_moldarwin.gro", "md_whole.gro", "md.gro",
)


def md_production_dir(outer: Path) -> Path:
    """Locate native localrun.sh production data or a flat hardened MD trajectory."""
    base = outer / "GMX_PROLIG_MD"
    if not base.is_dir():
        base = outer
    for folder in (base / "prod", base, outer):
        if any((folder / name).is_file() for name in MD_TRAJECTORIES):
            return folder
    return base


def extract_md_readout(
    md_dir: str | Path,
    *,
    parent_id: str | None = None,
    ligand_resname: str = "LIG",
    pocket_cutoff_A: float = DEFAULT_POCKET_CUTOFF_A,
    hbond_dist_A: float = DEFAULT_HBOND_DIST_A,
    gmx_bin: str = "gmx",
) -> dict[str, Any]:
    """Extract standardized ``md-prism-md-readout/1`` physical diagnostics from a GROMACS MD run."""
    outer = Path(md_dir).expanduser().resolve()
    if not outer.is_dir():
        raise FileNotFoundError(f"MD directory not found: {outer}")
    work_dir = md_production_dir(outer)

    resolved_parent = (
        str(parent_id).strip()
        if parent_id and str(parent_id).strip()
        else (outer.parent.name if outer.name == "GMX_PROLIG_MD" else outer.name)
    )
    log_info = _parse_gromacs_logs(work_dir)

    if not all(_is_finite_number(v) and v > 0 for v in (pocket_cutoff_A, hbond_dist_A)):
        raise ValueError("Expected positive contact cutoffs in angstroms")
    if not re.fullmatch(r"[A-Za-z0-9_+.-]+", ligand_resname):
        raise ValueError("Expected one explicit ligand residue name")
    xtc_file = next((
        work_dir / name for name in MD_TRAJECTORIES
        if name.endswith(".xtc") and (work_dir / name).is_file()
    ), None)

    mda_res: dict[str, Any] | None = None
    if xtc_file is not None:
        mda_res = _try_extract_with_mdanalysis(
            work_dir,
            xtc_path=xtc_file,
            ligand_resname=ligand_resname,
            pocket_cutoff_A=pocket_cutoff_A,
            hbond_dist_A=hbond_dist_A,
            gmx_bin=gmx_bin,
        )

    if mda_res is not None:
        topo_used = mda_res["topology_path"]
        traj_used = mda_res["trajectory_path"]
        backend = mda_res["analysis_backend"]
        n_atoms = mda_res["n_atoms"]
        lig_heavy_count = mda_res["ligand_heavy_atoms"]
        bb_rmsds = mda_res["bb_rmsds"]
        lig_rmsds = mda_res["lig_rmsds"]
        times_ps_valid = [t for t in mda_res["times_ps"] if t is not None]
        n_frames = len(lig_rmsds)
        residue_contact_frames = mda_res["residue_contact_frames"]
        any_pocket_contact_frames = mda_res["any_pocket_contact_frames"]
        polar_contact_frames = mda_res["polar_contact_frames"]
    else:
        topo_used, traj_used, backend, topo, frames, boxes, raw_times = (
            _collect_pure_python_gro_trajectory(work_dir)
        )
        n_atoms = len(topo)
        target_res = ligand_resname.strip().upper()

        bb_idx: list[int] = []
        prot_heavy_idx: list[int] = []
        prot_heavy_labels: list[str] = []
        prot_polar_idx: list[int] = []
        lig_heavy_idx: list[int] = []
        lig_polar_idx: list[int] = []

        for idx, (resid, resname, atom_name, _) in enumerate(topo):
            res_up = resname.strip().upper()
            atom_up = atom_name.strip().upper()
            is_h = _is_hydrogen_atom_name(atom_up)
            if res_up == target_res:
                if not is_h:
                    lig_heavy_idx.append(idx)
                    if _is_polar_atom_name(atom_up, include_halogen_f=True):
                        lig_polar_idx.append(idx)
            elif _is_protein_resname(res_up):
                if atom_up in {"N", "CA", "C"}:
                    bb_idx.append(idx)
                if not is_h:
                    prot_heavy_idx.append(idx)
                    prot_heavy_labels.append(f"{res_up}{resid}")
                    if _is_polar_atom_name(atom_up, include_halogen_f=False):
                        prot_polar_idx.append(idx)

        if not bb_idx:
            raise ValueError(f"Trajectory {topo_used} contains no protein backbone (N/CA/C) atoms")
        if not lig_heavy_idx:
            raise ValueError(
                f"No heavy atoms found for ligand resname {ligand_resname!r} in {topo_used}"
            )

        lig_heavy_count = len(lig_heavy_idx)
        lig_polar_local = [lig_heavy_idx.index(i) for i in lig_polar_idx]

        f0 = frames[0]
        box0 = boxes[0]
        ref_bb = _whole_backbone([f0[i] for i in bb_idx], box0)
        ref_lig = _wrap_ligand_to_protein_pbc([f0[i] for i in lig_heavy_idx], ref_bb, box0)
        ref_center = _centroid(ref_bb)
        ref_bb_centered = [
            (x - ref_center[0], y - ref_center[1], z - ref_center[2]) for x, y, z in ref_bb
        ]
        ref_lig_centered = [
            (x - ref_center[0], y - ref_center[1], z - ref_center[2]) for x, y, z in ref_lig
        ]

        bb_rmsds = []
        lig_rmsds = []
        residue_contact_frames = {}
        any_pocket_contact_frames = 0
        polar_contact_frames = 0
        pocket_sq = float(pocket_cutoff_A) * float(pocket_cutoff_A)
        hbond_sq = float(hbond_dist_A) * float(hbond_dist_A)

        for coords, box_A in zip(frames, boxes, strict=True):
            cur_bb = _whole_backbone([coords[i] for i in bb_idx], box_A)
            cur_lig = _wrap_ligand_to_protein_pbc([coords[i] for i in lig_heavy_idx], cur_bb, box_A)
            cur_center = _centroid(cur_bb)
            cur_bb_centered = [
                (x - cur_center[0], y - cur_center[1], z - cur_center[2]) for x, y, z in cur_bb
            ]
            rot = _kabsch_rotation_matrix_3x3(cur_bb_centered, ref_bb_centered)
            aligned_bb = _apply_rot(cur_bb, cur_center, rot)
            aligned_lig = _apply_rot(cur_lig, cur_center, rot)

            bb_rmsds.append(_rmsd_no_superposition(aligned_bb, ref_bb_centered))
            lig_rmsds.append(_rmsd_no_superposition(aligned_lig, ref_lig_centered))

            hit_labels: set[str] = set()
            for p_atom_idx, res_label in zip(prot_heavy_idx, prot_heavy_labels, strict=True):
                p_pt = coords[p_atom_idx]
                if any(_pbc_dist_sq(p_pt, l_pt, box_A) <= pocket_sq for l_pt in cur_lig):
                    hit_labels.add(res_label)
            if hit_labels:
                any_pocket_contact_frames += 1
                for label in hit_labels:
                    residue_contact_frames[label] = residue_contact_frames.get(label, 0) + 1

            if lig_polar_local and prot_polar_idx:
                cur_lig_polar = [cur_lig[k] for k in lig_polar_local]
                has_hbond = False
                for pp_idx in prot_polar_idx:
                    pp_pt = coords[pp_idx]
                    if any(_pbc_dist_sq(pp_pt, lp_pt, box_A) <= hbond_sq for lp_pt in cur_lig_polar):
                        has_hbond = True
                        break
                if has_hbond:
                    polar_contact_frames += 1

        n_frames = len(frames)
        times_ps_valid = [t for t in raw_times if t is not None]

    if n_frames == 0:
        raise ValueError(f"Trajectory in {work_dir} yielded zero frames")

    if len(times_ps_valid) >= 2:
        sim_ns = round(max(0.0, (times_ps_valid[-1] - times_ps_valid[0]) / 1000.0), 4)
    elif log_info["log_sim_ns"] is not None:
        sim_ns = float(log_info["log_sim_ns"])
    elif len(times_ps_valid) == 1 and times_ps_valid[0] > 0.0:
        sim_ns = round(times_ps_valid[0] / 1000.0, 4)
    else:
        sim_ns = 0.0

    tail_start = max(0, math.floor(n_frames * 0.8))
    tail_slice = lig_rmsds[tail_start:] or lig_rmsds
    lig_mean = sum(lig_rmsds) / n_frames
    lig_tail = sum(tail_slice) / len(tail_slice)
    lig_final = lig_rmsds[-1]
    lig_max = max(lig_rmsds)

    bb_mean = sum(bb_rmsds) / n_frames
    bb_final = bb_rmsds[-1]
    bb_max = max(bb_rmsds)

    contact_occ = round(any_pocket_contact_frames / n_frames, 4)
    hbond_occ = round(polar_contact_frames / n_frames, 4)
    per_res_occ = {
        k: round(v / n_frames, 4)
        for k, v in sorted(residue_contact_frames.items(), key=lambda kv: (-kv[1], kv[0]))[:15]
    }

    from prism.md_trajectory import audit_md_trajectory

    trajectory_audit = audit_md_trajectory(
        work_dir, backend=backend, times=times_ps_valid, frames=n_frames, xtc=xtc_file,
        universe=mda_res.get("universe") if mda_res is not None else None,
    )
    if trajectory_audit["passed"] and "duration_ps" in trajectory_audit:
        sim_ns = trajectory_audit["duration_ps"] / 1000.0
    if "NO_PRODUCTION_TRAJECTORY" in trajectory_audit["errors"]:
        sim_ns = 0.0
    divergence_codes = sorted(set(log_info["divergence_codes"] + trajectory_audit["errors"]))
    em_force = log_info["em_max_force"]
    converged = (
        len(divergence_codes) == 0
        and not log_info["em_not_converged"]
        and (em_force is None or em_force <= 2000.0)
    )
    status = "ok" if converged else "diverged"

    # Biophysical pose-stability classification: guard against mislabeling global protein
    # conformational drift (high protein backbone RMSD with intact pocket contacts) as unbinding.
    if not trajectory_audit["passed"]:
        status = "insufficient_frames" if n_frames < 2 else "unverified"
        binding_stability_class = "INDETERMINATE"
        pose_falsification_reason = None
    elif contact_occ < 0.30:
        binding_stability_class = "KINETIC_TRAP_CONTACT_LOSS"
        pose_falsification_reason = f"pocket_contact_occupancy={contact_occ:.3f}<0.30"
    elif lig_tail > 3.5 and bb_mean > 3.0 and contact_occ >= 0.70:
        binding_stability_class = "PROTEIN_CONFORMATIONAL_DRIFT"
        pose_falsification_reason = (
            f"protein_rmsd={bb_mean:.2f}A>3.0A with intact contacts ({contact_occ:.2f}); "
            "requires pocket-frame alignment or longer equilibration rather than unbinding veto"
        )
    elif lig_tail > 3.5:
        binding_stability_class = "POSE_UNBINDING"
        pose_falsification_reason = (
            f"ligand_tail_rmsd={lig_tail:.2f}A>3.5A (protein_rmsd={bb_mean:.2f}A); "
            "docked pose hypothesis falsified in explicit solvent"
        )
    else:
        binding_stability_class = "STABLE_BOUND"
        pose_falsification_reason = None

    return {
        "schema": MD_READOUT_SCHEMA,
        "parent_id": resolved_parent,
        "md_dir": str(work_dir),
        "topology_path": str(topo_used),
        "topology_sha256": _sha256_file(topo_used),
        "trajectory_path": str(traj_used),
        "trajectory_sha256": _sha256_file(traj_used),
        "trajectory_audit": trajectory_audit,
        "analysis_backend": backend,
        "n_atoms": n_atoms,
        "ligand_resname": ligand_resname,
        "ligand_heavy_atoms": lig_heavy_count,
        "n_frames": n_frames,
        "ligand_rmsd_angstrom": round(lig_tail, 3),
        "ligand_rmsd_last_20pct_A": round(lig_tail, 3),
        "protein_rmsd_angstrom": round(bb_mean, 3),
        "contact_occupancy": contact_occ,
        "pocket_contact_occupancy": contact_occ,
        "hbond_occupancy": hbond_occ,
        "polar_hbond_proxy_occupancy": hbond_occ,
        "binding_stability_class": binding_stability_class,
        "pose_falsification_reason": pose_falsification_reason,
        "simulation_ns": sim_ns,
        "em_max_force": round(em_force, 3) if em_force is not None else None,
        "converged": converged,
        "status": status,
        "divergence_codes": divergence_codes,
        "protein_backbone_rmsd_A": {
            "mean": round(bb_mean, 3),
            "final": round(bb_final, 3),
            "max": round(bb_max, 3),
        },
        "ligand_heavy_rmsd_A": {
            "mean": round(lig_mean, 3),
            "final": round(lig_final, 3),
            "max": round(lig_max, 3),
            "last_20pct_mean": round(lig_tail, 3),
        },
        "per_residue_contact_occupancy": per_res_occ,
        "thresholds": {
            "pocket_cutoff_A": float(pocket_cutoff_A),
            "hbond_dist_A": float(hbond_dist_A),
        },
    }


# ---------------------------------------------------------------------------
# Pure-Python GROMACS dhdl.xvg Parser & BAR / TI / MBAR-Overlap / Hysteresis
# ---------------------------------------------------------------------------


def _logistic_fermi(x: float) -> float:
    """Overflow-safe Fermi function ``1 / (1 + exp(x))``."""
    if x >= 60.0:
        return 0.0
    if x <= -60.0:
        return 1.0
    if x >= 0.0:
        z = math.exp(-x)
        return z / (1.0 + z)
    return 1.0 / (1.0 + math.exp(x))


def _solve_bar_pair_kt(
    w_forward: Sequence[float],
    w_reverse: Sequence[float],
) -> tuple[float, float]:
    """Solve exact Bennett Acceptance Ratio free energy (kT) and 2-state MBAR overlap in [0, 0.5].

    ``w_forward[i] = beta * (H_{k+1}(x_i) - H_k(x_i))`` sampled in state ``k``,
    ``w_reverse[j] = beta * (H_k(y_j) - H_{k+1}(y_j))`` sampled in state ``k+1``.
    """
    n0 = len(w_forward)
    n1 = len(w_reverse)
    if n0 == 0 or n1 == 0:
        raise ValueError("BAR requires non-empty forward and reverse work arrays")

    if not all(map(math.isfinite, w_forward)) or not all(map(math.isfinite, w_reverse)):
        raise ValueError("BAR requires finite work values")
    # Solve for C = beta * delta_G + log(N_reverse / N_forward).
    log_ratio = math.log(n1 / n0)

    def _residual(c_val: float) -> float:
        s0 = sum(_logistic_fermi(wf - c_val) for wf in w_forward)
        s1 = sum(_logistic_fermi(wr + c_val) for wr in w_reverse)
        return s0 - s1

    lo = min(min(w_forward), min(-wr for wr in w_reverse)) + log_ratio - 50.0
    hi = max(max(w_forward), max(-wr for wr in w_reverse)) + log_ratio + 50.0
    f_lo = _residual(lo)
    f_hi = _residual(hi)
    expand = 0
    while f_lo > 0.0 and expand < 10:
        lo -= 100.0
        f_lo = _residual(lo)
        expand += 1
    expand = 0
    while f_hi < 0.0 and expand < 10:
        hi += 100.0
        f_hi = _residual(hi)
        expand += 1

    c_star = 0.5 * (lo + hi)
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        val = _residual(mid)
        if abs(val) < 1e-12 or (hi - lo) < 1e-12:
            c_star = mid
            break
        if val < 0.0:
            lo = mid
        else:
            hi = mid
        c_star = 0.5 * (lo + hi)

    delta_f_kt = c_star - log_ratio

    # In two-state MBAR the off-diagonals share the numerator sum(p0*p1).
    # Average both directions, as in the multi-state estimator below.
    ov_acc = 0.0
    for wf in w_forward:
        fw = _logistic_fermi(wf - c_star)
        ov_acc += (1.0 - fw) * fw
    for wr in w_reverse:
        fr = _logistic_fermi(wr + c_star)
        ov_acc += fr * (1.0 - fr)
    overlap = min(0.5, max(0.0, 0.5 * ov_acc * (1.0 / n0 + 1.0 / n1)))
    return delta_f_kt, overlap


def _gaussian_dhdl_overlap(
    dhdl_a: Sequence[float],
    dhdl_b: Sequence[float],
    d_lambda: float,
    kt_kcal: float,
) -> float:
    """Estimate adjacent-window overlap in [0, 0.5] from TI ``dH/dλ`` distributions."""
    na, nb = len(dhdl_a), len(dhdl_b)
    if na == 0 or nb == 0 or kt_kcal <= 0.0:
        return 0.0
    scale = abs(d_lambda) / kt_kcal
    if scale < 1e-12:
        return 0.5
    ua = [x * scale for x in dhdl_a]
    ub = [x * scale for x in dhdl_b]
    ma = sum(ua) / na
    mb = sum(ub) / nb
    va = max(sum((x - ma) ** 2 for x in ua) / max(1, na - 1), 1e-4)
    vb = max(sum((x - mb) ** 2 for x in ub) / max(1, nb - 1), 1e-4)
    sa, sb = math.sqrt(va), math.sqrt(vb)
    bc = math.sqrt((2.0 * sa * sb) / (va + vb)) * math.exp(-((ma - mb) ** 2) / (4.0 * (va + vb)))
    return max(0.0, min(1.0, 0.5 * bc))


# Source-tree wrappers execute this file via run_path without a package context.
if __package__:
    from . import energy_units as _energy_units, fep_cycles as _cycles, fep_repeats as _repeats
else:
    from runpy import run_path
    from types import SimpleNamespace

    _energy_units = SimpleNamespace(**run_path(str(Path(__file__).with_name("energy_units.py"))))
    _repeats = SimpleNamespace(**run_path(str(Path(__file__).with_name("fep_repeats.py"))))
    _cycles = SimpleNamespace(**run_path(str(Path(__file__).with_name("fep_cycles.py"))))


def _find_window_xvg(window_dir: Path) -> Path | None:
    candidates = [p for p in (*sorted(window_dir.glob("*dhdl*.xvg")), window_dir / "prod.xvg",
                             window_dir / "prod/dhdl.xvg") if p.is_file()]
    if len({p.resolve() for p in candidates}) > 1:
        raise ValueError(f"Ambiguous work series in {window_dir}")
    return candidates[0] if candidates else None


def _parse_dhdl_xvg_stdlib(xvg_path: Path, *, temp_k: float = 310.0) -> dict[str, Any]:
    """Parse GROMACS ``dhdl.xvg`` headers (``@ s* legend``, ``@ yaxis``) and numerical rows."""
    legends: dict[int, str] = {}
    subtitle = ""
    rows: list[list[float]] = []

    for raw_line in xvg_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw_line.strip()
        if not s or s.startswith(("#", ";", "&")):
            continue
        if s.startswith("@"):
            m_ser = _XVG_SERIES_RE.match(s)
            if m_ser:
                series = int(m_ser.group(1))
                if series in legends:
                    raise ValueError(f"Duplicate series legend in {xvg_path}")
                legends[series] = m_ser.group(2)
                continue
            m_sub = _XVG_SUBTITLE_RE.match(s)
            if m_sub:
                if subtitle and subtitle != m_sub.group(1):
                    raise ValueError(f"Conflicting XVG states in {xvg_path}")
                subtitle = m_sub.group(1)
            continue

        parts = s.split()
        try:
            vals = [float(tok) for tok in parts]
        except ValueError as exc:
            raise ValueError(f"Invalid numerical row in {xvg_path}: {raw_line!r}") from exc
        if vals:
            rows.append(vals)

    if not rows:
        raise ValueError(f"No data rows found in {xvg_path}")
    n_cols = len(rows[0])
    if n_cols < 2:
        raise ValueError(f"XVG {xvg_path} has fewer than 2 columns")
    if any(index >= n_cols - 1 for index in legends):
        raise ValueError(f"Missing data for an XVG legend in {xvg_path}")
    for idx, row in enumerate(rows):
        if not all(map(math.isfinite, row)):
            raise ValueError(f"Nonfinite XVG value in {xvg_path} row {idx}")
        if idx and row[0] <= rows[idx - 1][0]:
            raise ValueError(f"Unordered or duplicated XVG time in {xvg_path} row {idx}")
        if len(row) != n_cols:
            raise ValueError(f"Inconsistent column count in {xvg_path} row {idx}: {len(row)} vs {n_cols}")

    unit_to_kcal = _energy_units.kcal_scale(_energy_units.xvg_unit(xvg_path, temp_k), temp_k)
    scaled_rows = [
        [row[0], *(v * unit_to_kcal for v in row[1:])]
        for row in rows
    ]

    dhdl_cols: list[tuple[int, str, float | None]] = []
    delta_h_cols: list[tuple[int, str, tuple[float, ...] | None, int | None]] = []

    for s_idx in range(n_cols - 1):
        col_idx = s_idx + 1
        leg = legends.get(s_idx, "")
        low = leg.strip().lower()
        if low.startswith("pv"):
            continue
        is_deriv = any(tok in low for tok in ("dh/d", "dv/d", "dvpot/d", "dekin/d"))
        is_delta = (not is_deriv) and any(
            tok in low
            for tok in ("\\xd", "delta h", "deltah", "\\delta h", "δh", "Δh".lower(), "dh to", "dh (", "dh(")
        )
        if not legends and s_idx == 0:
            is_deriv = True

        if is_deriv:
            nums = [float(x) for x in _FLOAT_TOKEN_RE.findall(leg)]
            lam_val = nums[-1] if nums else None
            dhdl_cols.append((col_idx, leg, lam_val))
        elif is_delta:
            state_match = re.search(r"(?:lambda_|state\s*)(\d+)", low)
            explicit_state = int(state_match.group(1)) if state_match else None
            # Strip trailing state/index markers before extracting float vector if state_match hit
            cleaned_leg = re.sub(r"\\?lambda_\d+", "", leg, flags=re.IGNORECASE)
            nums = tuple(float(x) for x in _FLOAT_TOKEN_RE.findall(cleaned_leg))
            delta_h_cols.append((col_idx, leg, nums if nums else None, explicit_state))

    if not dhdl_cols and not delta_h_cols:
        raise ValueError(f"No free energy observable in {xvg_path}")

    state_from_sub: int | None = None
    sub_state_m = re.search(r"state\s+(\d+)", subtitle, re.IGNORECASE)
    if sub_state_m:
        state_from_sub = int(sub_state_m.group(1))

    return {
        "path": str(xvg_path),
        "rows": scaled_rows,
        "n_cols": n_cols,
        "dhdl_cols": dhdl_cols,
        "delta_h_cols": delta_h_cols,
        "subtitle_state": state_from_sub,
    }


def _validate_work_layout(windows: Sequence[Mapping[str, Any]]) -> None:
    """Bind declared XVG states to their files and foreign-state columns before fitting."""
    n = len(windows)
    if n < 2:
        raise ValueError("FEP needs at least two states")
    own = []
    for index, win in enumerate(windows):
        if win["subtitle_state"] not in (None, index):
            raise ValueError(f"Wrong XVG state for window {index} in {win['path']}")
        lambdas = tuple(v for _, _, v in win["dhdl_cols"])
        own.append(lambdas if lambdas and None not in lambdas else None)
    if any(own) and (not all(own) or len({len(v) for v in own if v}) != 1):
        raise ValueError("Inconsistent lambda component labels between windows")
    if any(own) and len(set(own)) != n:
        raise ValueError("Repeated XVG lambda state")
    # Some exports suppress all derivatives. In that case a complete set of
    # explicitly labelled foreign energies can still declare the state order.
    if not any(own):
        for win in windows:
            values = [v for _, _, v, _ in win["delta_h_cols"]]
            if len(values) == n and all(values):
                if len(set(values)) != n:
                    raise ValueError("Repeated target lambda in XVG work")
                own = values
                break

    for index, win in enumerate(windows):
        columns = win["delta_h_cols"]
        targets = []
        for col, _, vector, explicit in columns:
            if explicit is not None:
                target = explicit
                if not 0 <= target < n:
                    raise ValueError(f"Invalid target state in {win['path']}")
            elif vector is not None and all(own):
                matches = [
                    k for k, values in enumerate(own)
                    if len(vector) == len(values)
                    and all(math.isclose(a, b, rel_tol=0, abs_tol=5.1e-5) for a, b in zip(vector, values))
                ]
                if len(matches) != 1:
                    raise ValueError(f"Ambiguous or unknown target lambda in {win['path']}")
                target = matches[0]
            elif vector is not None:
                raise ValueError(f"Cannot identify target lambda in {win['path']}")
            else:
                raise ValueError(f"Missing target label in {win['path']}")
            if target == index and any(abs(row[col]) > 1.0e-8 for row in win["rows"]):
                raise ValueError(f"Nonzero self-state work in {win['path']}")
            targets.append(target)
        if len(targets) != len(set(targets)):
            raise ValueError(f"Duplicate target state in {win['path']}")
        if targets and len(targets) == n and targets != list(range(n)):
            raise ValueError(f"Wrong target-state order in {win['path']}")
        if targets and any(0 <= k < n and k not in targets for k in (index - 1, index + 1)):
            raise ValueError(f"Missing adjacent state in {win['path']}")


def validate_work_series(files: Sequence[Path], temperature: float) -> None:
    """Run the same state checks in the standalone and native GROMACS routes."""
    _validate_work_layout([_parse_dhdl_xvg_stdlib(path, temp_k=temperature) for path in files])


def _resolve_target_delta_col(
    parsed_win: Mapping[str, Any],
    *,
    win_idx: int,
    target_idx: int,
    n_windows: int,
    window_lambdas: Sequence[tuple[float, ...]],
) -> int | None:
    """Locate column index in ``parsed_win['rows']`` giving ``ΔH(λ_win -> λ_target)``."""
    delta_cols: Sequence[tuple[int, str, tuple[float, ...] | None, int | None]] = parsed_win[
        "delta_h_cols"
    ]
    if not delta_cols:
        return None
    if len(delta_cols) == n_windows:
        return delta_cols[target_idx][0]
    for col_idx, _leg, _nums, explicit_state in delta_cols:
        if explicit_state == target_idx:
            return col_idx
    target_vec = window_lambdas[target_idx]
    best_col: int | None = None
    best_dist = 1e-3
    for col_idx, _leg, nums, _st in delta_cols:
        if nums is None or len(nums) != len(target_vec):
            continue
        dist = max(abs(a - b) for a, b in zip(nums, target_vec, strict=True))
        if dist < best_dist:
            best_dist = dist
            best_col = col_idx
    if best_col is not None:
        return best_col
    # Relative neighbor ordering when calc-lambda-neighbors = 1 (left, self, right or left, right)
    if win_idx == 0 and target_idx == 1 and len(delta_cols) >= 1:
        # Either [self=0, right] or [right]
        for col_idx, _, _, _ in delta_cols:
            if any(abs(r[col_idx]) > 1e-12 for r in parsed_win["rows"][:10]):
                return col_idx
        return delta_cols[-1][0]
    if win_idx == n_windows - 1 and target_idx == n_windows - 2 and len(delta_cols) >= 1:
        return delta_cols[0][0]
    if len(delta_cols) in {2, 3} and abs(target_idx - win_idx) == 1:
        return delta_cols[0][0] if target_idx < win_idx else delta_cols[-1][0]
    return None


def _estimate_leg_from_sliced_rows(
    parsed_windows: Sequence[Mapping[str, Any]],
    sliced_rows_per_win: Sequence[Sequence[Sequence[float]]],
    window_lambdas: Sequence[tuple[float, ...]],
    *,
    temp_k: float,
) -> dict[str, Any]:
    """Compute leg ΔG (kcal/mol) and per-pair overlaps on a given slice of rows per window."""
    k_win = len(parsed_windows)
    kt_kcal = R_KCAL_MOL_K * float(temp_k)
    beta = 1.0 / kt_kcal

    # 1. Thermodynamic Integration (TI) across all derivative components (if present)
    has_ti = all(bool(w["dhdl_cols"]) for w in parsed_windows)
    n_comp = len(parsed_windows[0]["dhdl_cols"]) if has_ti else 0
    if has_ti and any(len(w["dhdl_cols"]) != n_comp for w in parsed_windows):
        has_ti = False

    dg_ti = 0.0
    ti_overlaps: list[float] = []
    if has_ti:
        for k in range(k_win - 1):
            rows_a = sliced_rows_per_win[k]
            rows_b = sliced_rows_per_win[k + 1]
            lam_a = window_lambdas[k]
            lam_b = window_lambdas[k + 1]
            pair_d_lam_norm = 0.0
            for c_idx in range(n_comp):
                col_a = parsed_windows[k]["dhdl_cols"][c_idx][0]
                col_b = parsed_windows[k + 1]["dhdl_cols"][c_idx][0]
                mean_a = sum(r[col_a] for r in rows_a) / len(rows_a)
                mean_b = sum(r[col_b] for r in rows_b) / len(rows_b)
                d_lam = (
                    (lam_b[c_idx] - lam_a[c_idx])
                    if c_idx < len(lam_a) and c_idx < len(lam_b)
                    else (1.0 / max(1, k_win - 1))
                )
                dg_ti += 0.5 * (mean_a + mean_b) * d_lam
                pair_d_lam_norm += abs(d_lam)
            col0_a = parsed_windows[k]["dhdl_cols"][0][0]
            col0_b = parsed_windows[k + 1]["dhdl_cols"][0][0]
            sum_a = [
                sum(r[col_info[0]] for col_info in parsed_windows[k]["dhdl_cols"]) for r in rows_a
            ]
            sum_b = [
                sum(r[col_info[0]] for col_info in parsed_windows[k + 1]["dhdl_cols"])
                for r in rows_b
            ]
            _ = (col0_a, col0_b)
            ti_overlaps.append(
                _gaussian_dhdl_overlap(
                    sum_a,
                    sum_b,
                    pair_d_lam_norm / max(1, n_comp),
                    kt_kcal,
                )
            )

    # 2. Bennett Acceptance Ratio (BAR) + exact 2-state MBAR overlap across adjacent pairs
    has_bar = True
    dg_bar = 0.0
    bar_overlaps: list[float] = []
    for k in range(k_win - 1):
        f_col = _resolve_target_delta_col(
            parsed_windows[k],
            win_idx=k,
            target_idx=k + 1,
            n_windows=k_win,
            window_lambdas=window_lambdas,
        )
        r_col = _resolve_target_delta_col(
            parsed_windows[k + 1],
            win_idx=k + 1,
            target_idx=k,
            n_windows=k_win,
            window_lambdas=window_lambdas,
        )
        if f_col is None or r_col is None:
            has_bar = False
            break
        wf = [beta * r[f_col] for r in sliced_rows_per_win[k]]
        wr = [beta * r[r_col] for r in sliced_rows_per_win[k + 1]]
        df_kt, ov = _solve_bar_pair_kt(wf, wr)
        dg_bar += df_kt * kt_kcal
        bar_overlaps.append(ov)

    if has_bar:
        return {
            "estimator": "BAR_stdlib",
            "dg_kcal_mol": dg_bar,
            "dg_ti_kcal_mol": dg_ti if has_ti else None,
            "adjacent_lambda_overlap": bar_overlaps,
            "overlap_min": min(bar_overlaps) if bar_overlaps else 0.0,
        }
    if has_ti:
        return {
            "estimator": "TI_stdlib",
            "dg_kcal_mol": dg_ti,
            "dg_ti_kcal_mol": dg_ti,
            # Similar derivatives cannot establish phase-space overlap.
            "adjacent_lambda_overlap": [],
            "overlap_min": None,
            "ti_gradient_similarity": ti_overlaps,
        }
    raise ValueError("Neither BAR ΔH columns nor TI dH/dλ columns could be extracted from XVG files")


def _estimate_leg_stdlib(
    xvg_files: Sequence[Path],
    *,
    leg_dir: Path,
    discard_fraction: float,
    temp_k: float,
) -> dict[str, Any]:
    """Full pure-Python stdlib FEP leg estimator with block-averaging error & half-split."""
    parsed_windows = [_parse_dhdl_xvg_stdlib(p, temp_k=temp_k) for p in xvg_files]
    _validate_work_layout(parsed_windows)
    k_win = len(parsed_windows)

    window_lambdas: list[tuple[float, ...]] = []
    for idx, pw in enumerate(parsed_windows):
        vals = [c[2] for c in pw["dhdl_cols"] if c[2] is not None]
        if vals:
            window_lambdas.append(tuple(vals))
        else:
            window_lambdas.append((idx / max(1, k_win - 1),))

    trimmed_rows: list[list[list[float]]] = []
    for pw in parsed_windows:
        rows = pw["rows"]
        start = int(len(rows) * float(discard_fraction))
        kept = rows[start:] if (len(rows) - start) >= 4 else rows
        trimmed_rows.append(kept)

    full = _estimate_leg_from_sliced_rows(
        parsed_windows, trimmed_rows, window_lambdas, temp_k=temp_k
    )

    # Block-averaging statistical uncertainty across correlated time series
    min_samples = min(len(r) for r in trimmed_rows)
    n_blocks = min(5, min_samples // 2) if min_samples >= 4 else 0
    if n_blocks >= 2:
        block_dgs: list[float] = []
        for b in range(n_blocks):
            blk_slice: list[Sequence[Sequence[float]]] = []
            for r in trimmed_rows:
                n_r = len(r)
                s_i = (b * n_r) // n_blocks
                e_i = ((b + 1) * n_r) // n_blocks
                blk_slice.append(r[s_i:e_i] or r)
            blk_est = _estimate_leg_from_sliced_rows(
                parsed_windows, blk_slice, window_lambdas, temp_k=temp_k
            )
            block_dgs.append(blk_est["dg_kcal_mol"])
        mean_blk = sum(block_dgs) / n_blocks
        var_mean = sum((x - mean_blk) ** 2 for x in block_dgs) / (n_blocks * (n_blocks - 1))
        unc = math.sqrt(max(0.0, var_mean))
    else:
        # Analytical fallback for ultra-short (<4 frame) synthetic series
        col0 = parsed_windows[0]["dhdl_cols"][0][0] if parsed_windows[0]["dhdl_cols"] else 1
        var_acc = 0.0
        for r in trimmed_rows:
            vals = [row[col0] for row in r]
            m = sum(vals) / len(vals)
            v = sum((x - m) ** 2 for x in vals) / max(1, len(vals) * max(1, len(vals) - 1))
            var_acc += v / max(1, (k_win - 1) ** 2)
        unc = math.sqrt(max(0.0, var_acc))

    # First-half vs second-half trajectory estimates for hysteresis check
    first_half: list[Sequence[Sequence[float]]] = []
    second_half: list[Sequence[Sequence[float]]] = []
    for r in trimmed_rows:
        mid = max(1, len(r) // 2)
        first_half.append(r[:mid])
        second_half.append(r[mid:] if len(r[mid:]) >= 1 else r[-1:])
    est_first = _estimate_leg_from_sliced_rows(
        parsed_windows, first_half, window_lambdas, temp_k=temp_k
    )
    est_second = _estimate_leg_from_sliced_rows(
        parsed_windows, second_half, window_lambdas, temp_k=temp_k
    )

    return {
        "leg_dir": str(leg_dir),
        "windows": k_win,
        "estimator": full["estimator"],
        "dg_kcal_mol": round(full["dg_kcal_mol"], 4),
        "dg_ti_kcal_mol": (
            round(full["dg_ti_kcal_mol"], 4) if full["dg_ti_kcal_mol"] is not None else None
        ),
        "uncertainty_kcal_mol": round(unc, 4),
        "overlap_min": round(full["overlap_min"], 4) if full["overlap_min"] is not None else None,
        "overlap_method": "two_state_mbar_symmetric" if full["estimator"] == "BAR_stdlib" else None,
        "ti_gradient_similarity": full.get("ti_gradient_similarity"),
        "adjacent_lambda_overlap": [round(v, 4) for v in full["adjacent_lambda_overlap"]],
        "dg_first_half_kcal_mol": round(est_first["dg_kcal_mol"], 4),
        "dg_second_half_kcal_mol": round(est_second["dg_kcal_mol"], 4),
        "temp_k": float(temp_k),
        "discard_fraction": float(discard_fraction),
    }


def _try_estimate_leg_alchemlyb(
    xvg_files: Sequence[Path],
    *,
    leg_dir: Path,
    discard_fraction: float,
    temp_k: float,
    max_samples_per_window: int = 500,
) -> dict[str, Any] | None:
    """Use ``alchemlyb`` MBAR when installed; fall back cleanly to stdlib on ImportError.

    Caps per-window samples via uniform equidistant striding (default ``max_samples_per_window=500``
    for the full fit and ``250`` per half-split) so non-JAX ``pymbar`` converges in seconds rather
    than stalling multi-GPU pipelines for hours on 100k+ correlated frames.
    """
    try:
        import numpy as np
        import pandas as pd
        from alchemlyb.estimators import MBAR
        from alchemlyb.parsing.gmx import extract_u_nk
    except ImportError:
        return None

    try:
        from alchemlyb.preprocessing.subsampling import statistical_inefficiency
    except ImportError:
        statistical_inefficiency = None  # type: ignore[assignment]

    def _stride_cap(df: Any, cap: int) -> Any:
        n = len(df)
        if cap > 0 and n > cap:
            idx = np.linspace(0, n - 1, num=cap, dtype=int)
            return df.iloc[idx]
        return df

    def _fit_mbar(slices: Sequence[Any]) -> tuple[float, float, list[float]]:
        combined = pd.concat(list(slices))
        mbar = MBAR(maximum_iterations=500).fit(combined)
        dg, err = _energy_units.fitted_free_energy_kcal(mbar, temperature=temp_k)
        if err is None:
            raise ValueError("MBAR did not provide an endpoint uncertainty")
        off_diag: list[float] = []
        ov = np.asarray(getattr(mbar, "overlap_matrix", []), dtype=float)
        if ov.ndim == 2 and ov.shape[0] >= 2:
            # Use symmetric adjacent overlap 0.5*(O[i,i+1] + O[i+1,i]) so unequal
            # post-subsampling sample counts N_i != N_{i+1} do not artificially suppress O[i,i+1].
            off_diag = [
                0.5 * (float(ov[i, i + 1]) + float(ov[i + 1, i]))
                for i in range(ov.shape[0] - 1)
            ]
        return dg, err, off_diag

    # alchemlyb's GROMACS parser always interprets raw energies as kJ/mol.
    if any(_energy_units.xvg_unit(path, temp_k).lower() != "kj/mol" for path in xvg_files):
        return None

    try:
        full_dfs = []
        first_dfs = []
        second_dfs = []
        half_cap = max(50, int(max_samples_per_window) // 2)
        for xvg in xvg_files:
            u_nk = extract_u_nk(str(xvg), T=temp_k)
            n_rows = len(u_nk)
            start = int(n_rows * discard_fraction)
            u_trim = u_nk.iloc[start:] if (n_rows - start) >= 4 else u_nk
            if statistical_inefficiency is not None:
                with contextlib.suppress(Exception):
                    # Use total alchemical work dU(lambda_0 -> lambda_1) instead of column 0
                    # (which is identically 0.0 in window_00 and causes bogus high g_0 subsampling).
                    decorr_series = (
                        u_trim.iloc[:, -1] - u_trim.iloc[:, 0]
                        if u_trim.shape[1] >= 2
                        else u_trim.iloc[:, 0]
                    )
                    if float(decorr_series.std()) > 1e-12:
                        u_sub = statistical_inefficiency(u_trim, decorr_series)
                        if len(u_sub) >= 20:
                            u_trim = u_sub
            mid = max(1, len(u_trim) // 2)
            first_slice = u_trim.iloc[:mid]
            second_slice = u_trim.iloc[mid:] if len(u_trim) - mid >= 1 else u_trim.iloc[-1:]
            first_dfs.append(_stride_cap(first_slice, half_cap))
            second_dfs.append(_stride_cap(second_slice, half_cap))
            full_dfs.append(_stride_cap(u_trim, int(max_samples_per_window)))

        dg, err, off_diag = _fit_mbar(full_dfs)
        dg_first, _, _ = _fit_mbar(first_dfs)
        dg_second, _, _ = _fit_mbar(second_dfs)
        if not (
            math.isfinite(dg)
            and math.isfinite(err)
            and err >= 0.0
            and math.isfinite(dg_first)
            and math.isfinite(dg_second)
        ):
            return None
        clean_off_diag = [v if math.isfinite(v) else 0.0 for v in off_diag]
    except (ArithmeticError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        return None

    return {
        "leg_dir": str(leg_dir),
        "windows": len(xvg_files),
        "estimator": "MBAR_alchemlyb",
        "dg_kcal_mol": round(dg, 4),
        "dg_ti_kcal_mol": None,
        "uncertainty_kcal_mol": round(err, 4),
        "overlap_min": round(min(clean_off_diag), 4) if clean_off_diag else None,
        "overlap_method": "multistate_mbar_symmetric",
        "adjacent_lambda_overlap": [round(v, 4) for v in clean_off_diag],
        "dg_first_half_kcal_mol": round(dg_first, 4),
        "dg_second_half_kcal_mol": round(dg_second, 4),
        "temp_k": float(temp_k),
        "discard_fraction": float(discard_fraction),
    }


def _resolve_fep_leg_dir(root: Path, leg_name: str, repeat: int) -> tuple[Path, list[Path]]:
    base = root / leg_name
    directory = base / f"repeat{repeat}"
    # Standalone exports can omit the repeat1 subdirectory. Never substitute
    # a different physical replica or combine nonadjacent lambda windows.
    if repeat == 1 and not directory.is_dir():
        directory = base
    windows, indices = _fep_windows(directory)
    if len(indices) < 2 or indices != set(range(len(indices))) or set(windows) != indices:
        raise FileNotFoundError(f"Incomplete or inconsistent lambda window set in {directory}")
    files: list[Path] = []
    for i in sorted(indices):
        xvg = _find_window_xvg(windows[i])
        if xvg is None:
            raise FileNotFoundError(f"Missing lambda window dhdl.xvg in {windows[i]}")
        files.append(xvg)
    return directory, files


def extract_fep_edge_readout(
    fep_dir: str | Path,
    *,
    from_id: str = "ref",
    to_id: str = "mut",
    repeat: int | None = None,
    discard_fraction: float = 0.2,
    temp_k: float = 310.0,
) -> dict[str, Any]:
    """Read all paired repeats of one edge, or a specific one for diagnostics.

    A missing window, failed repeat or duplicate work series cannot be silently
    dropped from the aggregate. Each repeat is fit independently.
    """
    if not math.isfinite(discard_fraction) or not 0 <= discard_fraction < 1:
        raise ValueError("Expected a finite discard fraction in [0, 1)")
    if not math.isfinite(temp_k) or temp_k <= 0:
        raise ValueError("Expected a positive finite temperature in kelvin")
    outer = Path(fep_dir).expanduser().resolve()
    if not outer.is_dir():
        raise FileNotFoundError(f"FEP directory not found: {outer}")
    root = (
        outer / "GMX_PROLIG_FEP"
        if (outer / "GMX_PROLIG_FEP").is_dir() and not (outer / "bound").is_dir()
        else outer
    )

    if repeat is None:
        numbers = _repeats.repeat_numbers(root)
        if len(numbers) > 1:
            _repeats.verify_series([
                _resolve_fep_leg_dir(root, leg, n)[1]
                for n in numbers for leg in ("bound", "unbound")
            ])
            rows = [
                extract_fep_edge_readout(root, from_id=from_id, to_id=to_id, repeat=n,
                                         discard_fraction=discard_fraction, temp_k=temp_k)
                for n in numbers
            ]
            combined = _repeats.aggregate_repeats(rows)
            if not 0 < combined["ddg_err_kcal_mol"] <= DEFAULT_MAX_EDGE_UNCERTAINTY_KCAL:
                combined["converged"] = False
            return combined
        repeat = 1
    if type(repeat) is not int or repeat < 1:
        raise ValueError("Expected a positive integer FEP repeat")
    bound_dir, bound_xvgs = _resolve_fep_leg_dir(root, "bound", repeat)
    unbound_dir, unbound_xvgs = _resolve_fep_leg_dir(root, "unbound", repeat)
    if len(bound_xvgs) != len(unbound_xvgs):
        raise ValueError("Bound and unbound window counts do not match")
    validate_work_series(bound_xvgs, temp_k)
    validate_work_series(unbound_xvgs, temp_k)

    bound = _try_estimate_leg_alchemlyb(
        bound_xvgs, leg_dir=bound_dir, discard_fraction=discard_fraction, temp_k=temp_k
    )
    if bound is None:
        bound = _estimate_leg_stdlib(
            bound_xvgs, leg_dir=bound_dir, discard_fraction=discard_fraction, temp_k=temp_k
        )

    unbound = _try_estimate_leg_alchemlyb(
        unbound_xvgs, leg_dir=unbound_dir, discard_fraction=discard_fraction, temp_k=temp_k
    )
    if unbound is None:
        unbound = _estimate_leg_stdlib(
            unbound_xvgs, leg_dir=unbound_dir, discard_fraction=discard_fraction, temp_k=temp_k
        )

    ddg = round(bound["dg_kcal_mol"] - unbound["dg_kcal_mol"], 4)
    ddg_err = round(
        math.sqrt(bound["uncertainty_kcal_mol"] ** 2 + unbound["uncertainty_kcal_mol"] ** 2),
        4,
    )
    overlaps = [x for x in (bound["overlap_min"], unbound["overlap_min"]) if x is not None]
    phase_overlap = round(min(overlaps), 4) if len(overlaps) == 2 else 0.0

    b_adj = bound.get("adjacent_lambda_overlap") or []
    u_adj = unbound.get("adjacent_lambda_overlap") or []
    if b_adj and u_adj and len(b_adj) == len(u_adj):
        pair_overlaps = [round(min(a, b), 4) for a, b in zip(b_adj, u_adj, strict=True)]
    else:
        pair_overlaps = list(b_adj or u_adj)

    # Identify exact bottleneck adjacent window pair & leg for targeted adaptive lambda insertion
    bottleneck_window_pair: list[int] | None = None
    bottleneck_leg: str | None = None
    if pair_overlaps:
        min_idx = min(range(len(pair_overlaps)), key=lambda i: pair_overlaps[i])
        bottleneck_window_pair = [min_idx, min_idx + 1]
        b_v = b_adj[min_idx] if min_idx < len(b_adj) else None
        u_v = u_adj[min_idx] if min_idx < len(u_adj) else None
        if b_v is not None and u_v is not None:
            bottleneck_leg = "bound" if b_v <= u_v else "unbound"
        elif b_v is not None:
            bottleneck_leg = "bound"
        elif u_v is not None:
            bottleneck_leg = "unbound"

    bound_hyst = round(abs(bound["dg_first_half_kcal_mol"] - bound["dg_second_half_kcal_mol"]), 4)
    unbound_hyst = round(abs(unbound["dg_first_half_kcal_mol"] - unbound["dg_second_half_kcal_mol"]), 4)
    ddg_first = bound["dg_first_half_kcal_mol"] - unbound["dg_first_half_kcal_mol"]
    ddg_second = bound["dg_second_half_kcal_mol"] - unbound["dg_second_half_kcal_mol"]
    hysteresis = round(abs(ddg_first - ddg_second), 4)

    topology_l0_audit: dict[str, Any] | None = None
    canonical = root / "common" / "hybrid" / "hybrid.itp"
    candidates = [canonical] if canonical.exists() else sorted(root.rglob("hybrid.itp"))
    if len(candidates) > 1:
        raise ValueError("Multiple hybrid topologies without a canonical common/hybrid/hybrid.itp")
    if candidates:
        topology_l0_audit = audit_hybrid_topology_l0(candidates[0])
    topo_ok = topology_l0_audit is None or topology_l0_audit["passed"] is True

    converged = (
        len(overlaps) == 2
        and all(DEFAULT_MIN_OVERLAP_THRESHOLD <= x <= 1.0 for x in overlaps)
        and all(leg["uncertainty_kcal_mol"] > 0.0 for leg in (bound, unbound))
        and 0.0 < ddg_err <= DEFAULT_MAX_EDGE_UNCERTAINTY_KCAL
        and bound["estimator"] == unbound["estimator"]
        and max(hysteresis, bound_hyst, unbound_hyst) <= DEFAULT_FEP_HYSTERESIS_LIMIT_KCAL
        and topo_ok
    )

    physics_l0_plus_audit: dict[str, Any] | None = None
    # A bare XVG export supports thermodynamic analysis only. A native run
    # with setup or endpoint artifacts must provide both valid snapshots.
    if any((bound_dir / name).exists() for name in ("build", "input", "mdps")) or any(
        bound_dir.glob("window_*/*.gro")
    ):
        physics_l0_plus_audit = audit_fep_physics_l0_plus(root, repeat=repeat)
        converged = converged and physics_l0_plus_audit.get("passed") is True

    protocol = {}
    if (any((root / name).exists() for name in ("fep_scaffold.json", "common/protein/receptor.pdb"))
            or any((leg / "topol.top").exists() or any(leg.glob("window_*/prod.log")) for leg in (bound_dir, unbound_dir))):
        from prism.fep_protocol import audit_run_protocol

        protocol = {"run_protocol": audit_run_protocol(root, repeat=repeat)}
        audit = protocol["run_protocol"]
        if any(state["temperature_K"] != [temp_k] for leg in audit["legs"].values() for state in leg["settings"]):
            audit["errors"].append("READOUT_TEMPERATURE_MISMATCH")
            audit["passed"] = False
        converged = converged and audit["passed"]

    hrex_diagnostics: dict[str, Any] | None = None
    with contextlib.suppress(Exception):
        from prism.fep.modeling.hrex import parse_hrex_exchange_log

        hrex_legs: dict[str, Any] = {}
        for leg_label, ldir in (("bound", bound_dir), ("unbound", unbound_dir)):
            w0_log = ldir / "window_00" / "prod.log"
            if w0_log.is_file():
                parsed_h = parse_hrex_exchange_log(w0_log)
                if parsed_h.get("is_hrex"):
                    hrex_legs[leg_label] = parsed_h
        if hrex_legs:
            hrex_diagnostics = hrex_legs

    return {
        "schema": FEP_EDGE_READOUT_SCHEMA,
        **protocol,
        "edge_id": f"{from_id}->{to_id}",
        "parent_id": str(to_id),
        "from_id": str(from_id),
        "to_id": str(to_id),
        "ligand_a": str(from_id),
        "ligand_b": str(to_id),
        "fep_dir": str(root),
        "repeat": int(repeat),
        "status": "ok",
        "converged": converged,
        "topology_l0_passed": topo_ok,
        "topology_l0_audit": topology_l0_audit,
        "physics_l0_plus_audit": physics_l0_plus_audit,
        "hrex_diagnostics": hrex_diagnostics,
        "estimator": bound["estimator"] if bound["estimator"] == unbound["estimator"] else "mixed",
        "ddg_kcal_mol": ddg,
        "ddg_err_kcal_mol": ddg_err,
        "uncertainty_kcal_mol": ddg_err,
        "dg_complex_kcal_mol": bound["dg_kcal_mol"],
        "dg_complex_err": bound["uncertainty_kcal_mol"],
        "dg_solvent_kcal_mol": unbound["dg_kcal_mol"],
        "dg_solvent_err": unbound["uncertainty_kcal_mol"],
        "bound_dg_kcal_mol": bound["dg_kcal_mol"],
        "unbound_dg_kcal_mol": unbound["dg_kcal_mol"],
        "bound_min_overlap": bound["overlap_min"],
        "unbound_min_overlap": unbound["overlap_min"],
        "bound_hysteresis_kcal_mol": bound_hyst,
        "unbound_hysteresis_kcal_mol": unbound_hyst,
        "bottleneck_window_pair": bottleneck_window_pair,
        "bottleneck_leg": bottleneck_leg,
        "phase_space_overlap": phase_overlap,
        "overlap_min": phase_overlap,
        "adjacent_lambda_overlap": pair_overlaps,
        "hysteresis_kcal_mol": hysteresis,
        "ddg_first_half_kcal_mol": round(ddg_first, 4),
        "ddg_second_half_kcal_mol": round(ddg_second, 4),
        "bound": bound,
        "unbound": unbound,
    }


# ---------------------------------------------------------------------------
# FEP Perturbation Network MLE & Cycle-Closure Audit + Positive Control Gate
# ---------------------------------------------------------------------------


def _solve_weighted_mle(
    nodes: Sequence[str],
    edges: Sequence[Mapping[str, Any]],
    anchor: str,
    *,
    errors: dict[str, float] | None = None,
) -> dict[str, float]:
    """Pure-Python weighted least squares with conditional errors anchored at ``anchor = 0.0``."""
    unknowns = [n for n in nodes if n != anchor]
    idx = {n: i for i, n in enumerate(unknowns)}
    m = len(unknowns)
    if errors is not None:
        errors[anchor] = 0.0
    if m == 0:
        return {anchor: 0.0}

    ata = [[0.0] * m for _ in range(m)]
    atb = [0.0] * m

    for e in edges:
        u, v = str(e["from_id"]), str(e["to_id"])
        ddg = float(e["ddg_kcal_mol"])
        unc = max(float(e["uncertainty_kcal_mol"]), 0.05)
        w = 1.0 / (unc * unc)
        iu = idx.get(u)
        iv = idx.get(v)
        if iv is not None:
            ata[iv][iv] += w
            atb[iv] += w * ddg
        if iu is not None:
            ata[iu][iu] += w
            atb[iu] -= w * ddg
        if iu is not None and iv is not None:
            ata[iu][iv] -= w
            ata[iv][iu] -= w

    # For independent edge errors the inverse reduced Laplacian is
    # the covariance conditional on the reference. It includes every path.
    aug = [row + [atb[i]] + [float(i == j) for j in range(m)] for i, row in enumerate(ata)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        if not math.isfinite(diag) or diag == 0.0:
            raise ValueError("Singular weighted network")
        aug[col] = [x / diag for x in aug[col]]
        for r in range(m):
            factor = aug[r][col]
            if r != col and factor:
                aug[r] = [v - factor * pivot for v, pivot in zip(aug[r], aug[col], strict=True)]

    out = {anchor: 0.0}
    for node, i in idx.items():
        out[node] = round(aug[i][m], 4)
        if errors is not None:
            variance = aug[i][m + 1 + i]
            if not math.isfinite(variance) or variance < 0:
                raise ValueError("Invalid conditional network variance")
            errors[node] = round(math.sqrt(variance), 4)
    return out


def _repeat_network_checks(edges, **thresholds):
    """Read each matched network independently. A failed repeat vetoes its mean."""
    try:
        groups = _repeats.split_network(edges)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        return [], [str(exc)]
    audits, errors = [], []
    for repeat, group in groups.items():
        report = analyze_fep_network(group, **thresholds)
        audits.append({"repeat": repeat, **{key: report[key] for key in (
            "network_converged", "n_edges_failed", "flagged_edges", "failed_edges", "protocol_errors",
            "cycles_checked", "cycles_exceeding_limit", "max_cycle_closure_abs_kcal_mol", "cycles",
        )}})
        if not report["network_converged"]:
            errors.append(f"FAILED_FEP_REPEAT_{repeat}")
    return audits, errors


def analyze_fep_network(
    edges: Sequence[Mapping[str, Any]],
    *,
    anchor_ligand: str | None = None,
    cycle_closure_limit_kcal: float = DEFAULT_CYCLE_CLOSURE_LIMIT_KCAL,
    max_edge_uncertainty_kcal: float = DEFAULT_MAX_EDGE_UNCERTAINTY_KCAL,
    min_overlap_threshold: float = DEFAULT_MIN_OVERLAP_THRESHOLD,
) -> dict[str, Any]:
    """Check the raw cycle basis and each repeat before estimating relative free energies."""
    if (not _is_finite_number(cycle_closure_limit_kcal) or cycle_closure_limit_kcal <= 0
            or not _is_finite_number(max_edge_uncertainty_kcal) or max_edge_uncertainty_kcal <= 0
            or not _is_finite_number(min_overlap_threshold) or not 0 <= min_overlap_threshold <= 1):
        raise ValueError("Invalid FEP network thresholds")
    repeat_audits, repeat_errors = _repeat_network_checks(
        edges, anchor_ligand=anchor_ligand, cycle_closure_limit_kcal=cycle_closure_limit_kcal,
        max_edge_uncertainty_kcal=max_edge_uncertainty_kcal, min_overlap_threshold=min_overlap_threshold,
    )
    n_observations = len(edges)
    if repeat_audits and not repeat_errors and "repeat_results" not in edges[0]:
        edges = _repeats.network_means(edges)
    valid_edges: list[dict[str, Any]] = []
    failed_edges: list[dict[str, Any]] = []
    flagged_edges: list[dict[str, Any]] = []

    for i, raw in enumerate(edges):
        eid = str(raw.get("edge_id") or f"{raw.get('from_id')}->{raw.get('to_id')}_{i}")
        status = str(raw.get("status", "ok")).lower()
        if status != "ok":
            failed_edges.append({"edge_id": eid, "status": status})
            continue
        raw_unc = raw.get("uncertainty_kcal_mol", raw.get("ddg_err_kcal_mol", raw.get("pred_ddg_err_kcal_mol")))
        if raw_unc is None or _fep_edge_vetoed(raw):
            reason = "missing_uncertainty" if raw_unc is None else "failed_validation"
            failed_edges.append({"edge_id": eid, "status": reason})
            continue
        try:
            u, v, ddg, unc = _repeats.edge_measurement(raw)
        except ValueError as exc:
            failed_edges.append({"edge_id": eid, "status": "invalid_measurement", "reason": str(exc)})
            continue
        ov_raw = raw.get("overlap_min", raw.get("phase_space_overlap", raw.get("min_phase_space_overlap")))
        ov_val = float(ov_raw) if _is_finite_number(ov_raw) else None
        hyst_raw = raw.get("hysteresis_kcal_mol")
        hyst_val = float(hyst_raw) if _is_finite_number(hyst_raw) else None
        rec = {
            "edge_id": eid,
            "from_id": u,
            "to_id": v,
            "bound_dg_kcal_mol": raw.get("bound_dg_kcal_mol", raw.get("dg_complex_kcal_mol")),
            "unbound_dg_kcal_mol": raw.get("unbound_dg_kcal_mol", raw.get("dg_solvent_kcal_mol")),
            "ddg_kcal_mol": ddg,
            "uncertainty_kcal_mol": unc,
            "overlap_min": ov_val,
            "hysteresis_kcal_mol": hyst_val,
        }
        valid_edges.append(rec)
        reasons = _fep_quality_issues(raw, unc, max_edge_uncertainty_kcal, min_overlap_threshold)
        if reasons:
            flagged_edges.append({"edge_id": eid, "reasons": reasons})

    nodes_set = {e[name] for e in valid_edges for name in ("from_id", "to_id")}
    nodes = sorted(nodes_set)
    residuals = _cycles.cycle_summary(valid_edges, cycle_closure_limit_kcal)
    components = residuals["connected_components"]
    cycles_failed = residuals["cycles_exceeding_limit"]

    mle: dict[str, float] | None = None
    mle_errors: dict[str, float] = {}
    anchor_used: str | None = None
    mle_status = "not_taken_empty_or_disconnected"
    if cycles_failed:
        mle_status = "withheld_failed_raw_cycle"
    elif flagged_edges:
        mle_status = "withheld_flagged_edges"
    elif anchor_ligand is not None and anchor_ligand not in nodes_set:
        mle_status = "withheld_missing_anchor"
    elif nodes and components == 1:
        if anchor_ligand and anchor_ligand in nodes_set:
            anchor_used = anchor_ligand
        elif valid_edges:
            anchor_used = valid_edges[0]["from_id"]
        else:
            anchor_used = nodes[0]
        try:
            mle = _solve_weighted_mle(nodes, valid_edges, anchor=anchor_used, errors=mle_errors)
            mle_status = f"weighted_mle_anchored_at_{anchor_used}"
            if failed_edges:
                mle_status = "diagnostic_partial_network"
        except ValueError:
            mle_status = "withheld_singular_network"

    protocol_errors = []
    if any("run_protocol" in edge for edge in edges):
        from prism.fep_protocol import cycle_protocol_errors

        protocol_errors = cycle_protocol_errors(list(edges))
        if protocol_errors:
            mle, mle_status = None, "withheld_inconsistent_protocol"

    if repeat_errors:
        mle, mle_status = None, "withheld_invalid_repeats"
    return {
        "schema": FEP_NETWORK_SCHEMA,
        "repeat_audits": repeat_audits,
        "repeat_errors": repeat_errors,
        "input_rows": n_observations,
        "max_repeat_closure_abs_kcal_mol": max(
            (r["max_cycle_closure_abs_kcal_mol"] for r in repeat_audits
             if r["max_cycle_closure_abs_kcal_mol"] is not None), default=None
        ),
        "protocol_errors": protocol_errors,
        "anchor_ligand": anchor_used,
        "n_ligands": len(nodes),
        "n_edges_total": len(edges),
        "n_edges_valid": len(valid_edges),
        "n_edges_failed": len(failed_edges),
        "failed_edges": failed_edges,
        "flagged_edges": flagged_edges,
        **residuals,
        "relative_dg_kcal_mol": mle,
        "relative_dg_err_kcal_mol": mle_errors if mle is not None else None,
        "relative_dg_status": mle_status,
        "network_converged": bool(
            valid_edges
            and not failed_edges
            and not flagged_edges
            and not cycles_failed
            and not protocol_errors
            and not repeat_errors
            and mle is not None
            and components == 1
        ),
        "thresholds": {
            "cycle_closure_limit_kcal": float(cycle_closure_limit_kcal),
            "max_edge_uncertainty_kcal": float(max_edge_uncertainty_kcal),
            "min_overlap_threshold": float(min_overlap_threshold),
        },
    }


def _readout_passed(row: Mapping[str, Any]) -> bool:
    """Require an explicit convergence result and preserve every reported veto."""
    metadata = row.get("metadata", {})
    if not isinstance(metadata, Mapping) or row.get("converged") is not True:
        return False
    for source in (row, metadata):
        if _evidence.failed_execution_audits(source):
            return False
        if str(source.get("status", "ok")).lower() != "ok":
            return False
        for flag in ("converged", "control_gate_passed", "topology_l0_passed", "l0_plus_passed", "quality_passed"):
            if source.get(flag, True) is not True:
                return False
        if source.get("diagnostic_only", False) is not False or source.get("convergence_unreported", False) is not False:
            return False
        for key in ("topology_l0_audit", "physics_l0_plus_audit"):
            audit = source.get(key)
            if audit is not None and (not isinstance(audit, Mapping) or audit.get("passed", True) is not True):
                return False
    return True


def evaluate_md_control_gate(
    control_readouts: Sequence[Mapping[str, Any]],
    *,
    max_median_tail_rmsd_A: float = 2.5,
    min_median_occupancy: float = 0.80,
    min_replicas: int = 2,
) -> dict[str, Any]:
    """Positive crystal control gate verifying ``>= min_replicas`` replicas remain stably bound."""
    if not control_readouts:
        raise ValueError("control_readouts must contain at least one MD readout")

    rmsds: list[float] = []
    occs: list[float] = []
    sources: set[str] = set()
    duplicates = 0
    for rec in control_readouts:
        source = rec.get("trajectory_sha256") or rec.get("trajectory_path")
        if source:
            if source in sources:
                duplicates += 1
                continue
            sources.add(source)
        r = rec.get("ligand_rmsd_angstrom")
        if r is None:
            r = rec.get("ligand_rmsd_last_20pct_A")
        if r is None:
            r = rec.get("tail_rmsd_A")
        if r is None and isinstance(rec.get("ligand_heavy_rmsd_A"), Mapping):
            r = rec["ligand_heavy_rmsd_A"].get("last_20pct_mean")

        o = rec.get("contact_occupancy")
        if o is None:
            o = rec.get("pocket_contact_occupancy")

        # Never pair an RMSD with an occupancy from another replica.
        if _is_finite_number(r) and _is_finite_number(o) and r >= 0 and 0 <= o <= 1:
            rmsds.append(float(r))
            occs.append(float(o))

    def _median(vals: Sequence[float]) -> float | None:
        if not vals:
            return None
        s = sorted(vals)
        mid = len(s) // 2
        return s[mid] if len(s) % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])

    med_rmsd = _median(rmsds)
    med_occ = _median(occs)
    n_rep = len(rmsds)
    checks = {
        "complete_pairs": n_rep == len(control_readouts) - duplicates,
        "distinct_sources": duplicates == 0,
        "controls_converged": all(_readout_passed(row) for row in control_readouts),
        "sufficient_replicas": n_rep >= int(min_replicas),
        "median_tail_rmsd_passed": med_rmsd is not None and med_rmsd <= float(max_median_tail_rmsd_A),
        "median_occupancy_passed": med_occ is not None and med_occ >= float(min_median_occupancy),
    }
    passed = all(checks.values())
    return {
        "schema": CONTROL_GATE_SCHEMA,
        "replicas_supplied": len(control_readouts),
        "duplicate_sources": duplicates,
        "replicas_evaluated": n_rep,
        "replica_tail_rmsds_A": [round(x, 3) for x in rmsds],
        "replica_occupancies": [round(x, 4) for x in occs],
        "median_tail_rmsd_A": round(med_rmsd, 3) if med_rmsd is not None else None,
        "max_tail_rmsd_A": round(max(rmsds), 3) if rmsds else None,
        "median_pocket_occupancy": round(med_occ, 4) if med_occ is not None else None,
        "checks": checks,
        "passed_gate": passed,
        "diagnosis": (
            "control_stable_protocol_calibrated"
            if passed
            else "control_unstable_check_protonation_waters_or_equilibration"
        ),
        "thresholds": {
            "max_median_tail_rmsd_A": float(max_median_tail_rmsd_A),
            "min_median_occupancy": float(min_median_occupancy),
            "min_replicas": int(min_replicas),
        },
    }



# These estimators and sampling diagnostics have different scientific meanings.
# Keep separate rows even if they refer to the same parent molecule.
METHOD_DIRS = {name: "GMX_PROLIG_" + name.upper() for name in ("mmpbsa", "pmf", "rest2")}


def _numeric_rows(path: Path) -> list[list[float]]:
    rows: list[list[float]] = []
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if not line.strip() or line.lstrip().startswith(("#", "@", "&")):
                continue
            row = [float(token) for token in line.split()]
            if len(row) < 2 or (rows and len(row) != len(rows[0])) or not all(map(math.isfinite, row)):
                raise ValueError(f"Invalid numeric data in {path.name}")
            rows.append(row)
    if len(rows) < 2:
        raise ValueError(f"Insufficient data in {path}")
    return rows


def _pbsa_metrics(report: Path) -> dict[str, float]:
    """Read AmberTools and gmx_MMPBSA PB totals in tabular or keyed form."""
    pb = None
    totals = []
    with report.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            title = line.strip().upper()
            if "GENERALIZED BORN" in title:
                pb = False
            if "POISSON BOLTZMANN" in title.replace("-", " "):
                pb = True
            if pb is False:
                continue
            match = re.match(r"^\s*(?:DELTA|Δ)\s*TOTAL\s*(?:=|:)?\s*(.*)$", line, re.I)
            if not match:
                continue
            parts = match[1].replace("+/-", " ").replace("±", " ").split()
            if not parts:
                raise ValueError("Empty MM/PBSA total")
            values = [float(v) for v in parts]
            if not all(map(math.isfinite, values)) or any(v < 0 for v in values[1:]):
                raise ValueError("Invalid MM/PBSA value or uncertainty")
            totals.append(values)
    if len(totals) != 1:
        raise ValueError("Expected one unambiguous MM/PBSA DELTA TOTAL")
    values = totals[0]
    metrics = {"mmpbsa_kcal_mol": values[0]}
    if len(values) > 1:
        # gmx_MMPBSA can report both propagated and sample SD, then both SEMs.
        metrics["mmpbsa_std"] = values[2] if len(values) == 5 else values[1]
    return metrics


def _pmf_energy_scale(profile: Path) -> float:
    """Use the WHAM energy axis if present, with PRISM's kCal default for unlabeled data."""
    with profile.open(encoding="utf-8") as stream:
        headers = [line.strip() for line in stream if line.lstrip().startswith("@")]
    labels = [match[1] for line in headers if (match := _XVG_YAXIS_RE.match(line))]
    unit_pattern = re.compile(r"\b(?:k?j|k?cal|k(?:_?b)?\s*t)\b")
    units = set(unit_pattern.findall(" ".join(labels).lower()) or unit_pattern.findall(" ".join(headers).lower()))
    if len(units) > 1 or units - {"kj", "kcal"}:
        raise ValueError("Ambiguous or unsupported PMF energy units, expected kcal/mol or kJ/mol")
    return KJ_PER_KCAL if "kj" in units else 1.0


def _pmf_metrics(profile: Path, histogram: Path) -> dict[str, float]:
    """Describe the sampled profile along the given coordinate without a standard-state correction."""
    rows = _numeric_rows(profile)
    if any(b[0] <= a[0] for a, b in zip(rows, rows[1:])):
        raise ValueError("Non-increasing PMF reaction coordinate")
    scale = _pmf_energy_scale(profile)
    values = [r[1] / scale for r in rows]
    hist = _numeric_rows(histogram)
    if any(b[0] <= a[0] for a, b in zip(hist, hist[1:])):
        raise ValueError("Non-increasing histogram reaction coordinate")
    if len(hist[0]) < 3 or any(v < 0 for row in hist for v in row[1:]):
        raise ValueError("Expected non-negative histograms for multiple umbrella windows")
    columns = list(zip(*hist))[1:]
    sums = [sum(col) for col in columns]
    if any(not math.isfinite(total) or total <= 0 for total in sums):
        raise ValueError("Empty or invalid umbrella histogram")
    overlaps = [
        sum(min(a / sums[i], b / sums[i + 1]) for a, b in zip(left, right))
        for i, (left, right) in enumerate(zip(columns, columns[1:]))
    ]
    minimum = min(values)
    after_minimum = values[values.index(minimum) + 1 :]
    # Match analyze_pmf_profile's final 10% reference, excluding the minimum and earlier bins.
    reference_bins = min(max(1, len(values) // 10), len(after_minimum))
    metrics = {
        "pmf_span_kcal_mol": max(values) - minimum,
        "pmf_bins": len(rows),
        "pmf_windows": len(columns),
        "pmf_min_overlap": min(overlaps),
        "pmf_reference_bins": reference_bins,
    }
    if reference_bins:
        tail = after_minimum[-reference_bins:]
        metrics["pmf_well_depth_kcal_mol"] = math.fsum((v - minimum) / reference_bins for v in tail)
        metrics["pmf_barrier_kcal_mol"] = max(after_minimum) - minimum
    return metrics


def _rest2_metrics(root: Path, files: list[Path], expected: int | None) -> dict[str, int]:
    replicas = sorted(int(p.name[8:]) for p in root.glob("replica_*") if p.name[8:].isdigit() and p.is_dir())
    ladder = root / "temperature_ladder.txt"
    if ladder.exists():
        files.append(ladder)
        rows = _numeric_rows(ladder)
        if [row[0] for row in rows] != replicas or any(len(row) != 3 or min(row[1:]) <= 0 for row in rows):
            raise ValueError("REST2 ladder and replicas disagree")
    if len(replicas) < 2 or replicas != list(range(len(replicas))) or (expected and len(replicas) != expected):
        raise ValueError("Incomplete REST2 replica set")
    # GROMACS repeats exchange records across ranks. Count a single stream.
    attempts = accepted = 0
    for i in replicas:
        log = root / f"replica_{i}" / "prod.log"
        files.append(log)
        finished = False
        events = swaps = 0
        with log.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if "Finished mdrun" in line:
                    finished = True
                if "Fatal error:" in line or "LINCS WARNING" in line.upper():
                    raise ValueError(f"REST2 failed in replica {i}")
                if re.match(r"^\s*Repl\s+ex\s+", line):
                    labels = re.findall(r"\d+", line)
                    if list(map(int, labels)) != replicas:
                        raise ValueError("Inconsistent REST2 exchange record")
                    events += 1
                    swaps += len(re.findall(r"\bx\b", line))
        if not finished:
            raise ValueError(f"Incomplete REST2 production in replica {i}")
        if events > attempts:
            attempts, accepted = events, swaps
    if not attempts:
        raise ValueError("Missing REST2 exchange evidence")
    return {"rest2_replicas": len(replicas), "rest2_exchange_events": attempts, "rest2_accepted_swaps": accepted}


def _pbsa_sampling(script: Path) -> dict[str, Any]:
    """Read the sampling plan from a native PRISM driver, without running it."""
    unknown = {"sampling": "unknown", "trajectory_ns": None}
    if not script.is_file():
        return unknown
    with script.open(encoding="utf-8", errors="replace") as stream:
        header = stream.read(1024)
    match = re.search(
        r"^# Runs: EM -> NVT -> NPT -> (?:Production MD \(([\d.eE+-]+) ns\) -> )?"
        r"(AMBER MMPBSA\.py|gmx_MMPBSA)( \(single-frame\))?\s*$",
        header,
        re.MULTILINE,
    )
    if not match or bool(match[1]) == bool(match[3]):
        return unknown
    duration = float(match[1]) if match[1] else None
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise ValueError("Invalid MM/PBSA trajectory duration")
    return {
        "sampling": "trajectory" if duration is not None else "single_frame",
        "trajectory_ns": duration,
        "backend": match[2].removeprefix("AMBER "),
    }


def extract_method_readout(
    method: str,
    directory: str | Path,
    *,
    parent_id: str | None = None,
    expected_replicas: int | None = None,
    mmpbsa_protocol: str | None = None,
) -> dict[str, Any]:
    """Read method-specific evidence without treating a completed run as converged binding."""
    root = Path(directory).expanduser().resolve()
    subdir = METHOD_DIRS[method]
    if (root / subdir).is_dir():
        root = root / subdir
    pid = (parent_id or (root.parent.name if root.name == subdir else root.name)).strip()
    if not pid:
        raise ValueError("Missing parent ID")
    files: list[Path] = []
    metadata: dict[str, Any] = {}
    if mmpbsa_protocol is not None:
        if method != "mmpbsa" or not isinstance(mmpbsa_protocol, str) or not mmpbsa_protocol.strip():
            raise ValueError("A nonempty MM/PBSA protocol label requires an MM/PBSA readout")
        metadata["mmpbsa_protocol"] = mmpbsa_protocol.strip()
    if method == "mmpbsa":
        files.append(root / "FINAL_RESULTS_MMPBSA.dat")
        metrics = _pbsa_metrics(files[0])
        driver = root / "mmpbsa_run.sh"
        metadata.update(_pbsa_sampling(driver))
        files.extend(path for path in (driver, root / "mmpbsa.in") if path.is_file())
        passed = True
    elif method == "pmf":
        files.extend(root / "umbrella" / name for name in ("pmf.xvg", "histo.xvg"))
        metrics = _pmf_metrics(*files)
        passed = metrics["pmf_min_overlap"] > 0
    else:
        metrics = _rest2_metrics(root, files, expected_replicas)
        passed = metrics["rest2_accepted_swaps"] > 0
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("Non-finite method result")
    return {
        "parent_id": pid,
        "method": method,
        "result_type": f"prism_{method}",
        "status": "ok" if passed else "failed_quality",
        "quality_passed": passed,
        "metrics": metrics,
        "metadata": {
            **metadata,
            "diagnostic_only": True,
            "convergence_unreported": True,
            "artifacts": [{"path": str(path), "sha256": _sha256_file(path)} for path in files],
        },
    }


def compile_prism_bridge_summary(
    md_readouts: Sequence[Mapping[str, Any]] = (),
    fep_edges: Sequence[Mapping[str, Any]] = (),
    *,
    fep_network: Mapping[str, Any] | None = None,
    control_gate: Mapping[str, Any] | None = None,
    method_readouts: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Compile MD, FEP and specialized readouts into ``md-prism-summary/1`` compatible with ``prism_to_cat``.

    Each MD run and unaggregated FEP edge has its own record. A fitted FEP
    network reports one estimate per non-anchor node with its supporting edges.
    A parent ID identifies a candidate and can therefore occur in multiple rows.

    If ``control_gate`` is provided and ``control_gate["passed_gate"] is False``, marks every
    record ``"converged": False`` and ``"status": "protocol_control_failed"`` so
    ``prism_to_cat.extract_prism_measurements()`` demotes them to diagnostic ``predicted_model``
    instead of falsely committing ``measured_here`` unbinding.
    """
    resolved_network: dict[str, Any] | None = (
        dict(fep_network)
        if isinstance(fep_network, Mapping)
        else (analyze_fep_network(fep_edges) if fep_edges else None)
    )
    if resolved_network and _evidence.network_failed(resolved_network):
        resolved_network["network_converged"] = False
    if isinstance(fep_network, Mapping) and resolved_network is not None and any(
        "repeat_results" in edge or edge.get("n_repeats", 1) != 1
        or (fep_network and (edge.get("repeat", 1) != 1 or any(
            key in edge for key in ("run_protocol", "ddg_err_kcal_mol", "uncertainty_kcal_mol", "pred_ddg_err_kcal_mol")
        ))) for edge in fep_edges
    ):
        # Recompute supplied fits when the underlying weighted observations are available.
        checked = dict(analyze_fep_network(fep_edges, anchor_ligand=resolved_network.get("anchor_ligand")))
        checked.setdefault("repeat_audits", [])
        checked.setdefault("repeat_errors", [])
        for key in ("relative_dg_kcal_mol", "relative_dg_err_kcal_mol", "repeat_audits"):
            if key in resolved_network and resolved_network[key] != checked.get(key):
                checked["network_converged"] = False
                checked["repeat_errors"].append(
                    "STALE_FEP_REPEAT_NETWORK" if checked["repeat_audits"] else "STALE_FEP_NETWORK"
                )
                break
        if resolved_network.get("network_converged", True) is not True or _evidence.network_failed(checked):
            checked["network_converged"] = False
        if not checked["network_converged"] and resolved_network.get("relative_dg_kcal_mol"):
            # Keep the supplied estimate visible as a failed diagnostic.
            resolved_network.update(network_converged=False, repeat_audits=checked["repeat_audits"],
                                    repeat_errors=checked["repeat_errors"])
            resolved_network.pop("relative_dg_err_kcal_mol", None)
        else:
            resolved_network = checked
    resolved_gate: dict[str, Any] | None = (
        dict(control_gate) if isinstance(control_gate, Mapping) else None
    )
    if control_gate is not None:
        if resolved_gate is None or type(resolved_gate.get("passed_gate")) is not bool:
            raise ValueError("Invalid control gate")
        checks = resolved_gate.get("checks")
        inconsistent = "checks" in resolved_gate and (
            not isinstance(checks, Mapping) or not checks or not all(v is True for v in checks.values())
        )
        arrays = ("replica_tail_rmsds_A", "replica_occupancies")
        if "replicas_evaluated" in resolved_gate or any(k in resolved_gate for k in arrays):
            n = resolved_gate.get("replicas_evaluated")
            inconsistent |= type(n) is not int or n <= 0 or any(
                not isinstance(resolved_gate.get(k), list) or len(resolved_gate[k]) != n for k in arrays
            )
            if not inconsistent:
                inconsistent = any(
                    not _is_finite_number(value) or not 0 <= value <= limit
                    for key, limit in (("replica_tail_rmsds_A", math.inf), ("replica_occupancies", 1))
                    for value in resolved_gate[key]
                )
        if inconsistent and resolved_gate["passed_gate"]:
            resolved_gate["passed_gate"] = False
            resolved_gate["diagnosis"] = "control_evidence_inconsistent"
    control_failed = bool(resolved_gate is not None and not resolved_gate["passed_gate"])

    records: list[dict[str, Any]] = []

    def _new_record(pid: str, result_type: str) -> dict[str, Any]:
        rec = {"parent_id": pid, "result_type": result_type, "converged": True, "status": "ok", "metadata": {}}
        records.append(rec)
        return rec

    def _source_fields(source: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
        meta = source.get("metadata")
        fields = {}
        for key in ("source_id", "run_id", "replica_id", "seed", "repeat", *keys):
            value = source.get(key, meta.get(key) if isinstance(meta, Mapping) else None)
            if value is not None:
                fields[key] = str(value) if isinstance(value, Path) else value
        return fields

    def _merge_flags(rec: dict[str, Any], source: Mapping[str, Any]) -> None:
        if not _readout_passed(source) or _evidence.topology_failed(source):
            rec["converged"] = False
        meta = source.get("metadata")
        for data in (source, meta):
            if not isinstance(data, Mapping):
                continue
            unreported = data.get("convergence_unreported", False)
            if type(unreported) is not bool:
                raise ValueError("Invalid flag convergence_unreported")
            if "converged" not in source or unreported:
                rec["metadata"]["convergence_unreported"] = True
            for flag in ("control_gate_passed", "topology_l0_passed", "l0_plus_passed", "quality_passed"):
                if data.get(flag, True) is not True:
                    rec[flag] = False
            for key, flag in (("topology_l0_audit", "topology_l0_passed"), ("physics_l0_plus_audit", "l0_plus_passed")):
                audit = data.get(key)
                if (isinstance(audit, Mapping) and audit.get("passed", True) is not True
                        or key == "topology_l0_audit" and _evidence.topology_failed(data)):
                    rec[flag] = False
                    rec["converged"] = False

    leg_metrics = (
        "dg_complex_kcal_mol", "dg_complex_err", "dg_solvent_kcal_mol", "dg_solvent_err",
        "bound_min_overlap", "unbound_min_overlap", "bound_hysteresis_kcal_mol", "unbound_hysteresis_kcal_mol",
    )

    def _copy_edge_details(rec: dict[str, Any], edge: Mapping[str, Any]) -> None:
        for key in leg_metrics:
            if _is_finite_number(edge.get(key)):
                rec[key] = float(edge[key])
        for key in ("topology_l0_audit", "physics_l0_plus_audit", "bottleneck_window_pair", "bottleneck_leg"):
            if edge.get(key) is not None:
                rec[key] = edge[key]
        if "topology_l0_passed" in edge:
            rec.setdefault("topology_l0_passed", edge["topology_l0_passed"] is True)
        if isinstance(edge.get("premise_scope"), Mapping):
            rec["premise_scope"] = dict(edge["premise_scope"])

    def _merge_edges(rec: dict[str, Any], edges: Sequence[Mapping[str, Any]]) -> None:
        names = set()
        sources = []
        for edge in edges:
            _merge_flags(rec, edge)
            name = edge.get("estimator")
            names.add(name.strip() if isinstance(name, str) else "")
            info = _source_fields(edge, (
                "edge_id", "from_id", "to_id", "fep_dir", "estimator", "status", "converged",
                "n_repeats", "repeat_results", "repeat_statistics", "bottleneck_repeat",
                "ddg_kcal_mol", "ddg_err_kcal_mol", "uncertainty_kcal_mol", "phase_space_overlap",
                "hysteresis_kcal_mol", "topology_l0_passed", "l0_plus_passed", "premise_scope",
                "control_gate_passed", "quality_passed", "diagnostic_only", "convergence_unreported", *leg_metrics,
            ))
            for key in ("topology_l0_audit", "physics_l0_plus_audit"):
                audit = edge.get(key)
                if isinstance(audit, Mapping):
                    info[key] = {k: audit[k] for k in ("passed", "reasons", "flags") if k in audit}
            sources.append(info)
        rec["metadata"]["edge_sources"] = sources
        # A single estimator describes an aggregate only if every source agrees.
        if len(names) == 1 and "" not in names:
            rec["estimator"] = next(iter(names))
        elif len(names) > 1:
            rec["metadata"]["estimator_sources"] = sorted(names - {""})

    for md in md_readouts:
        pid = str(md.get("parent_id") or Path(str(md.get("md_dir", "ligand"))).name).strip()
        rec = _new_record(pid, "prism_md")
        rec["metadata"] = _source_fields(md, (
            "md_dir", "trajectory_path", "trajectory_sha256", "topology_path", "topology_sha256", "trajectory_audit",
            "n_frames", "divergence_codes", "pose_falsification_reason",
        ))
        if md.get("binding_stability_class"):
            rec["binding_stability_class"] = str(md["binding_stability_class"])
        for key in (
            "ligand_rmsd_angstrom",
            "protein_rmsd_angstrom",
            "contact_occupancy",
            "hbond_occupancy",
            "simulation_ns",
        ):
            val = md.get(key)
            if _is_finite_number(val):
                rec[key] = float(val)
        if _is_finite_number(md.get("em_max_force")):
            rec["metadata"]["em_max_force"] = float(md["em_max_force"])
        if md.get("analysis_backend"):
            rec["backend"] = str(md["analysis_backend"])
        _merge_flags(rec, md)
        if not rec["converged"] and rec["status"] == "ok":
            status = str(md.get("status") or "ok")
            if status.lower() == "ok":
                status = "diverged" if md.get("converged") is False else "unverified"
            rec["status"] = status
        if isinstance(md.get("premise_scope"), Mapping):
            rec.setdefault("premise_scope", {}).update(dict(md["premise_scope"]))

    mle_map = (
        resolved_network.get("relative_dg_kcal_mol")
        if isinstance(resolved_network, Mapping)
        else None
    )
    anchor_id = (
        str(resolved_network.get("anchor_ligand"))
        if isinstance(resolved_network, Mapping) and resolved_network.get("anchor_ligand")
        else None
    )
    net_cycle_hyst = (
        float(resolved_network["max_cycle_closure_abs_kcal_mol"])
        if isinstance(resolved_network, Mapping)
        and _is_finite_number(resolved_network.get("max_cycle_closure_abs_kcal_mol"))
        else None
    )

    # Keep vetoed observations visible when the fit covers only the surviving subgraph.
    if isinstance(mle_map, Mapping) and mle_map and not resolved_network.get("n_edges_failed"):
        incident_edges: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for edge in fep_edges:
            for key in ("from_id", "to_id"):
                if edge.get(key) is not None:
                    incident_edges[str(edge[key])].append(edge)

        cycle_hyst_by_node: dict[str, float] = {}
        if isinstance(resolved_network, Mapping):
            for cyc in resolved_network.get("cycles") or []:
                if not isinstance(cyc, Mapping):
                    continue
                res_abs = abs(float(cyc.get("closure_residual_kcal_mol", 0.0)))
                for n in cyc.get("nodes") or []:
                    nid = str(n)
                    cycle_hyst_by_node[nid] = max(cycle_hyst_by_node.get(nid, 0.0), res_abs)

        for lig_id, rel_dg in mle_map.items():
            lid = str(lig_id)
            if lid == anchor_id and len(mle_map) > 1:
                # The fixed reference value is not an independent FEP observation.
                continue
            rec = _new_record(lid, "prism_fep")
            if anchor_id:
                rec["metadata"]["anchor_ligand"] = anchor_id
            if _is_finite_number(rel_dg):
                rec["ddg_kcal_mol"] = float(rel_dg)

            incident = incident_edges.get(lid, [])
            _merge_edges(rec, incident)
            if not incident or resolved_network.get("network_converged", True) is not True:
                rec["converged"] = False
            inc = [edge for edge in incident if str(edge.get("status", "ok")).lower() == "ok"]
            errors = resolved_network.get("relative_dg_err_kcal_mol")
            if isinstance(errors, Mapping) and _is_finite_number(errors.get(lid)) and errors[lid] >= 0:
                rec["ddg_err_kcal_mol"] = float(errors[lid])
                rec["metadata"]["uncertainty_source"] = "anchored_network_covariance"
            elif len(incident) == 1 and anchor_id in (incident[0].get("from_id"), incident[0].get("to_id")):
                # A single direct observation is its own reference difference.
                err = incident[0].get("ddg_err_kcal_mol", incident[0].get("uncertainty_kcal_mol"))
                if _is_finite_number(err) and err >= 0:
                    rec["ddg_err_kcal_mol"] = float(err)

            ovs = [
                float(e.get("phase_space_overlap", e.get("overlap_min")))
                for e in inc
                if _is_finite_number(e.get("phase_space_overlap", e.get("overlap_min")))
            ]
            if ovs:
                min_ov = round(min(ovs), 4)
                rec["phase_space_overlap"] = min_ov
                if min_ov < DEFAULT_MIN_OVERLAP_THRESHOLD:
                    rec["converged"] = False

            edge_hysts = [
                float(e["hysteresis_kcal_mol"])
                for e in inc
                if _is_finite_number(e.get("hysteresis_kcal_mol"))
            ]
            node_cyc_hyst = cycle_hyst_by_node.get(lid, net_cycle_hyst)
            hyst_candidates = [*edge_hysts]
            if node_cyc_hyst is not None:
                hyst_candidates.append(node_cyc_hyst)
            if hyst_candidates:
                max_h = round(max(hyst_candidates), 4)
                rec["hysteresis_kcal_mol"] = max_h
                if max_h > DEFAULT_FEP_HYSTERESIS_LIMIT_KCAL:
                    rec["converged"] = False

            # Multiple incoming edges have distinct legs and potentially different scopes.
            # Keep their details with the supporting sources instead of choosing the first.
            incoming = [e for e in inc if str(e.get("to_id")) == lid]
            if len(incoming) == 1:
                _copy_edge_details(rec, incoming[0])
            elif incoming:
                scope = incoming[0].get("premise_scope")
                if isinstance(scope, Mapping) and all(e.get("premise_scope") == scope for e in incoming):
                    rec["premise_scope"] = dict(scope)
    else:
        for edge in fep_edges:
            pid = str(edge.get("to_id") or edge.get("parent_id") or edge.get("edge_id") or "mut")
            rec = _new_record(pid, "prism_fep")
            for src_key, dst_key in (
                ("ddg_kcal_mol", "ddg_kcal_mol"),
                ("ddg_err_kcal_mol", "ddg_err_kcal_mol"),
                ("uncertainty_kcal_mol", "ddg_err_kcal_mol"),
                ("phase_space_overlap", "phase_space_overlap"),
                ("overlap_min", "phase_space_overlap"),
                ("hysteresis_kcal_mol", "hysteresis_kcal_mol"),
            ):
                if dst_key not in rec and _is_finite_number(edge.get(src_key)):
                    rec[dst_key] = float(edge[src_key])
            _merge_edges(rec, [edge])
            _copy_edge_details(rec, edge)
            if resolved_network and resolved_network.get("network_converged", True) is not True:
                rec["converged"] = False
            if str(edge.get("status", "ok")).lower() != "ok":
                rec["status"] = str(edge["status"])

    for rec in records:
        if control_failed:
            rec["converged"] = False
            rec["status"] = "protocol_control_failed"
            meta = dict(rec.get("metadata") or {})
            meta["control_gate_passed"] = False
            meta["control_diagnosis"] = resolved_gate.get("diagnosis") if resolved_gate else None
            rec["metadata"] = meta
        elif not rec["converged"] and rec["status"] == "ok":
            rec["status"] = "unverified"
        if not rec.get("metadata"):
            rec.pop("metadata", None)

    for item in method_readouts:
        row = dict(item)
        if control_failed:
            row.update(status="protocol_control_failed", control_gate_passed=False, quality_passed=False, converged=False)
        records.append(row)

    return {
        "schema": PRISM_SUMMARY_SCHEMA,
        "engine": "prism-gromacs",
        "control_gate": resolved_gate,
        "fep_network": resolved_network,
        "records": records,
        "results": records,
    }


FEP_REFINEMENT_PLAN_SCHEMA = "md-prism-adaptive-refinement-plan/1"


def plan_adaptive_fep_refinement(
    edges_or_report: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    base_n_windows: int = 21,
    base_window_ns: float = 0.25,
    overlap_target: float = 0.04,
    hysteresis_target_kcal: float = 0.50,
    cycle_closure_target_kcal: float = DEFAULT_CYCLE_CLOSURE_LIMIT_KCAL,
    max_window_ns: float = 2.0,
) -> dict[str, Any]:
    """First-principles statistical-mechanics adaptive FEP refinement planner (ZERO ground-truth peeking).

    Inspects ONLY thermodynamic/topological diagnostics (`topology_l0_passed`, `dummy_bridge_count`,
    `teleported_real_bond_count`, `phase_space_overlap`, `bottleneck_window_pair`,
    `hysteresis_kcal_mol`, and `cycle_closure_error_kcal_mol`) to prescribe exact minimal
    per-edge compute escalation:
      - Topology L0 corruption -> ``REBUILD_TOPOLOGY_REQUIRED`` (never waste GPU hours on broken graphs)
      - Low adjacent overlap (< overlap_target) -> ``DENSIFY_WINDOWS_AND_EXTEND`` (31 windows + midpoint insertions)
      - High hysteresis or cycle non-closure -> ``EXTEND_EQUILIBRATION_AND_SAMPLING`` (200 ps equil + 1.0-2.0 ns/win)
      - All physics gates satisfied -> ``CONVERGED_NO_REFINEMENT_NEEDED``
    """
    if isinstance(edges_or_report, Mapping):
        edges = list(edges_or_report.get("edges") or [])
        closures = [edges_or_report.get(k) for k in (
            "cycle_closure_error_kcal_mol", "max_cycle_closure_abs_kcal_mol", "max_repeat_closure_abs_kcal_mol",
        )]
        cycle_closure = max((float(c) for c in closures if _is_finite_number(c)), default=None, key=abs)
        cur_n_win = int(edges_or_report.get("n_windows") or base_n_windows)
        cur_win_ns = float(edges_or_report.get("window_ns") or base_window_ns)
        target = str(edges_or_report.get("target") or "unknown")
    else:
        edges = list(edges_or_report)
        cycle_closure = None
        cur_n_win = int(base_n_windows)
        cur_win_ns = float(base_window_ns)
        target = "unknown"

    cycle_non_closed = cycle_closure is not None and abs(cycle_closure) >= float(cycle_closure_target_kcal)
    severe_non_closed = cycle_closure is not None and abs(cycle_closure) > (2.0 * float(cycle_closure_target_kcal))

    edge_plans: list[dict[str, Any]] = []
    n_rebuild = 0
    n_densify = 0
    n_extend = 0
    n_converged = 0

    for idx, e in enumerate(edges):
        eid = str(e.get("edge_id") or f"{e.get('from_id', 'A')}->{e.get('to_id', 'B')}")
        topo_audit = e.get("topology_l0_audit") if isinstance(e.get("topology_l0_audit"), Mapping) else {}
        br = int(topo_audit.get("dummy_bridge_count", 0) or 0)
        tele = int(topo_audit.get("teleported_real_bond_count", 0) or 0)
        topo_ok = not _evidence.topology_failed(e)

        ov_raw = e.get("min_phase_space_overlap", e.get("phase_space_overlap", e.get("overlap_min")))
        ov = float(ov_raw) if _is_finite_number(ov_raw) else None
        hyst_raw = e.get("hysteresis_kcal_mol")
        hyst = float(hyst_raw) if _is_finite_number(hyst_raw) else None
        b_pair = e.get("bottleneck_window_pair")
        b_leg = e.get("bottleneck_leg")

        triggers: list[str] = []
        rec_n_win = cur_n_win
        rec_win_ns = cur_win_ns
        rec_equil_ps = 50.0
        lambda_insertions: list[float] = []

        if not topo_ok:
            action = "REBUILD_TOPOLOGY_REQUIRED"
            if br or tele:
                triggers.append(f"BORESCH_KARPLUS_L0_FAIL:br={br},tele={tele}")
            else:
                triggers.append("TOPOLOGY_L0_FAILED")
            n_rebuild += 1
        else:
            low_ov = ov is not None and ov < float(overlap_target)
            high_hyst = hyst is not None and hyst > float(hysteresis_target_kcal)
            if low_ov:
                triggers.append(f"LOW_MBAR_OVERLAP:{ov:.4f}<{overlap_target:.2f}")
            if high_hyst:
                triggers.append(f"HIGH_HALF_SPLIT_HYSTERESIS:{hyst:.4f}>{hysteresis_target_kcal:.2f}")
            if cycle_non_closed:
                triggers.append(f"CYCLE_NON_CLOSURE:{abs(cycle_closure):.4f}>={cycle_closure_target_kcal:.2f}")

            if low_ov:
                action = "DENSIFY_WINDOWS_AND_EXTEND"
                rec_n_win = max(31, cur_n_win + 10)
                rec_win_ns = min(float(max_window_ns), max(1.0, cur_win_ns * 4.0))
                rec_equil_ps = 150.0
                if isinstance(b_pair, (list, tuple)) and len(b_pair) == 2 and cur_n_win >= 2:
                    l_a = int(b_pair[0]) / float(cur_n_win - 1)
                    l_b = int(b_pair[1]) / float(cur_n_win - 1)
                    lambda_insertions = [
                        round(l_a + (l_b - l_a) * frac, 4) for frac in (0.25, 0.50, 0.75)
                    ]
                n_densify += 1
            elif high_hyst or cycle_non_closed:
                action = "EXTEND_EQUILIBRATION_AND_SAMPLING"
                rec_equil_ps = 200.0
                scale = 8.0 if (severe_non_closed or (hyst is not None and hyst > 0.70)) else 4.0
                rec_win_ns = min(float(max_window_ns), max(1.0, cur_win_ns * scale))
                n_extend += 1
            else:
                action = "CONVERGED_NO_REFINEMENT_NEEDED"
                n_converged += 1

        edge_plans.append(
            {
                "edge_index": idx,
                "edge_id": eid,
                "from_id": str(e.get("from_id") or ""),
                "to_id": str(e.get("to_id") or ""),
                "action": action,
                "triggers": triggers,
                "observed": {
                    "topology_l0_passed": topo_ok,
                    "min_phase_space_overlap": ov,
                    "hysteresis_kcal_mol": hyst,
                    "bottleneck_window_pair": b_pair,
                    "bottleneck_leg": b_leg,
                },
                "recommended_protocol": {
                    "n_windows": int(rec_n_win),
                    "window_ns": round(float(rec_win_ns), 3),
                    "window_equil_ps": round(float(rec_equil_ps), 1),
                    "suggested_lambda_insertions": lambda_insertions,
                },
            }
        )

    return {
        "schema": FEP_REFINEMENT_PLAN_SCHEMA,
        "target": target,
        "cycle_closure_error_kcal_mol": cycle_closure,
        "needs_refinement": bool(n_rebuild + n_densify + n_extend > 0),
        "counts": {
            "total_edges": len(edge_plans),
            "rebuild_topology": n_rebuild,
            "densify_windows": n_densify,
            "extend_sampling": n_extend,
            "converged": n_converged,
        },
        "thresholds": {
            "overlap_target": float(overlap_target),
            "hysteresis_target_kcal": float(hysteresis_target_kcal),
            "cycle_closure_target_kcal": float(cycle_closure_target_kcal),
        },
        "edge_plans": edge_plans,
    }
