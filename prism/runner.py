"""Thin PRISM pillar runner: cat_to_prism H/3D preflight + md-gpu + md-job -> <=3072B receipt."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import os
import re
import shlex
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    from datetime import UTC, datetime
except ImportError:  # pragma: no cover - Python 3.10 fallback
    from datetime import datetime, timezone

    UTC = timezone.utc  # type: ignore[misc,assignment]  # noqa: UP017

ROLE = "prism"
ENV_PRISM_BIN = "PRISM_BIN"
ENV_CONFIDENTIAL_MODE = "MD_GUARD_CONFIDENTIAL_MODE"
ENV_MOLDARWIN_LEDGER_DIR = "MOLDARWIN_LEDGER_DIR"

PREFIX_CERTIFICATE_SCHEMA = "md-prefix-certificate/1"

R3_LOCAL_FORCEFIELDS = frozenset(
    {"gaff", "gaff2", "openff", "openff-2.0.0", "openff_unconstrained", "smirnoff"}
)
R4_EXTERNAL_FORCEFIELDS: dict[str, str] = {
    "cgenff": "CGenFF (ParamChem)",
    "opls": "LigParGen/OPLS",
    "opls-aa": "LigParGen/OPLS-AA",
    "opls_aa": "LigParGen/OPLS-AA",
    "ligpargen": "LigParGen",
    "swissparam": "SwissParam",
}
_R4_PREFIXES = ("cgenff", "opls", "ligpargen", "swissparam")
_R3_PREFIXES = ("gaff", "openff", "smirnoff")
_REMEDIATION_ORDER = ("halve_timestep_1fs", "softcore_equilibration", "insert_intermediate_lambda")
_PREFIX_STAGES = frozenset({"em", "nvt", "npt", "md", "fep", "all"})

_MAX_FORCE_RE = re.compile(r"Maximum force\s*=\s*([0-9eE+\-.]+)", re.IGNORECASE)
_FMAX_CONVERGED_RE = re.compile(r"Fmax\s*<\s*([0-9eE+\-.]+)", re.IGNORECASE)
_FORBIDDEN_LOG_TOKENS = {
    "LOG_LINCS_WARNING": re.compile(r"LINCS\s+warning", re.IGNORECASE),
    "LOG_NAN": re.compile(r"\bNaN\b"),
    "LOG_STEP_SIZE_TOO_SMALL": re.compile(r"step\s+size\s+too\s+small", re.IGNORECASE),
}
_PREFIX_METRIC_FILENAMES = (
    "prefix_metrics.json",
    "stage_metrics.json",
    "certificate_inputs.json",
    "md_metrics.json",
)


def _load_physics_readout() -> Any:
    try:
        from . import physics_readout as mod  # type: ignore[import-not-found]

        return mod
    except ImportError as exc:
        cached = sys.modules.get("prism_physics_readout")
        if cached is not None:
            return cached
        mod_path = Path(__file__).resolve().parent / "physics_readout.py"
        spec = importlib.util.spec_from_file_location("prism_physics_readout", mod_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load {mod_path}") from exc
        module = importlib.util.module_from_spec(spec)
        sys.modules["prism_physics_readout"] = module
        spec.loader.exec_module(module)
        return module


def _load_harness() -> tuple[Any, ...]:
    try:
        from md_harness.bridges.cat_to_prism import (
            summarize_rejection_codes,
            validate_cat_to_prism,
            validate_pdb_file,
        )
        from md_harness.dispatch.gpu_lease import GpuLeaseError, GpuLeaseManager
        from md_harness.dispatch.job_manager import JobManager, JobManagerError
        from md_harness.dispatch.subagent_runner import (
            build_bounded_receipt,
            sha256_file,
            write_receipt,
        )
    except ImportError:
        harness_src = Path(__file__).resolve().parent.parent / "moldarwin" / "src"
        if str(harness_src) not in sys.path:
            sys.path.insert(0, str(harness_src))
        from md_harness.bridges.cat_to_prism import (
            summarize_rejection_codes,
            validate_cat_to_prism,
            validate_pdb_file,
        )
        from md_harness.dispatch.gpu_lease import GpuLeaseError, GpuLeaseManager
        from md_harness.dispatch.job_manager import JobManager, JobManagerError
        from md_harness.dispatch.subagent_runner import (
            build_bounded_receipt,
            sha256_file,
            write_receipt,
        )
    return (
        summarize_rejection_codes,
        validate_cat_to_prism,
        validate_pdb_file,
        GpuLeaseError,
        GpuLeaseManager,
        JobManager,
        JobManagerError,
        build_bounded_receipt,
        sha256_file,
        write_receipt,
    )


def _load_harness_ledger() -> tuple[Any, Any, Any]:
    try:
        from md_harness.ledger.models import ARTIFACT_KINDS
        from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir
    except ImportError:
        harness_src = Path(__file__).resolve().parent.parent / "moldarwin" / "src"
        if str(harness_src) not in sys.path:
            sys.path.insert(0, str(harness_src))
        from md_harness.ledger.models import ARTIFACT_KINDS
        from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir
    return ARTIFACT_KINDS, WorkspaceLedger, resolve_ledger_dir


def _infer_artifact_kind(path: Path, raw_kind: Any, allowed_kinds: Any) -> str:
    if isinstance(raw_kind, str) and raw_kind in allowed_kinds:
        return raw_kind
    suffix = path.suffix.lower()
    if suffix == ".pdb" and "pdb" in allowed_kinds:
        return "pdb"
    if suffix in {".sdf", ".mol", ".sd"} and "sdf" in allowed_kinds:
        return "sdf"
    if suffix in {".cif", ".mmcif"} and "cif" in allowed_kinds:
        return "cif"
    if suffix == ".parquet" and "parquet" in allowed_kinds:
        return "parquet"
    return "other"


def _commit_receipt_to_ledger(
    receipt: Mapping[str, Any],
    ledger_dir_raw: str | Path | None,
) -> None:
    resolved_raw = ledger_dir_raw
    if resolved_raw is None or (isinstance(resolved_raw, str) and not resolved_raw.strip()):
        env_val = os.environ.get(ENV_MOLDARWIN_LEDGER_DIR, "").strip()
        resolved_raw = env_val or None
    if resolved_raw is None:
        return

    allowed_kinds, ledger_cls, resolve_fn = _load_harness_ledger()
    ledger = ledger_cls(resolve_fn(ledger_dir=Path(resolved_raw).expanduser()))
    ledger.init()
    ledger.record_receipt(dict(receipt))

    existing_paths = {
        str(Path(a.path).resolve()) for a in ledger.list_artifacts(producer=ROLE)
    }
    for item in receipt.get("artifacts") or []:
        if isinstance(item, Mapping):
            raw_path = item.get("path")
            raw_kind = item.get("kind")
        elif isinstance(item, str):
            raw_path = item
            raw_kind = None
        else:
            continue
        if not raw_path or not str(raw_path).strip():
            continue
        art_path = Path(str(raw_path)).expanduser()
        if not art_path.is_file():
            continue
        resolved_art = str(art_path.resolve())
        if resolved_art in existing_paths:
            continue
        kind = _infer_artifact_kind(art_path, raw_kind, allowed_kinds)
        ledger.attach_artifact(art_path, kind=kind, producer=ROLE)
        existing_paths.add(resolved_art)


def _utc_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def classify_forcefield(name: str | None) -> dict[str, Any]:
    """Classify a force field as local R3 or external-web-server R4."""
    raw = str(name or "").strip()
    lowered = raw.lower()
    if lowered in R3_LOCAL_FORCEFIELDS or lowered.startswith(_R3_PREFIXES):
        return {
            "forcefield": raw,
            "tier": "R3",
            "local": True,
            "external_server": None,
        }
    if lowered in R4_EXTERNAL_FORCEFIELDS or lowered.startswith(_R4_PREFIXES):
        server = R4_EXTERNAL_FORCEFIELDS.get(lowered)
        if server is None:
            server = next(
                (label for key, label in R4_EXTERNAL_FORCEFIELDS.items() if lowered.startswith(key)),
                "external web server",
            )
        return {
            "forcefield": raw,
            "tier": "R4",
            "local": False,
            "external_server": server,
        }
    return {
        "forcefield": raw,
        "tier": "R3",
        "local": True,
        "external_server": None,
        "unknown_forcefield": True,
    }


def _confidential_mode(args: argparse.Namespace) -> bool:
    if bool(getattr(args, "local_only", False)):
        return True
    return os.environ.get(ENV_CONFIDENTIAL_MODE, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def guard_external_forcefield_upload(args: argparse.Namespace) -> dict[str, Any] | None:
    """Zero-trust guard blocking R4 force-field uploads in confidential/local-only mode."""
    if not _confidential_mode(args):
        return None
    if bool(getattr(args, "allow_external_upload", False)):
        return None
    classified: list[dict[str, Any]] = []
    for key in ("ligand_ff", "forcefield"):
        value = getattr(args, key, None)
        if value:
            classified.append(classify_forcefield(str(value)))
    external = [item for item in classified if not item["local"]]
    if not external:
        return None
    return {
        "code": "EXTERNAL_FORCEFIELD_UPLOAD_BLOCKED",
        "message": (
            "Confidential/local-only mode forbids uploading receptor/ligand data to "
            "external force-field web servers; rerun with --allow-external-upload or a "
            "local force field."
        ),
        "blocked_forcefields": [item["forcefield"] for item in external],
        "external_servers": sorted(
            {str(item["external_server"]) for item in external if item["external_server"]}
        ),
        "recommended_forcefields": ["gaff2", "openff"],
        "confidential_mode": "env" if not bool(getattr(args, "local_only", False)) else "flag",
    }


def _load_generation_helpers() -> tuple[Any, Any]:
    try:
        from md_harness.bridges.cat_to_prism import parse_molblock, split_sdf_records
    except ImportError:
        harness_src = Path(__file__).resolve().parent.parent / "moldarwin" / "src"
        if str(harness_src) not in sys.path:
            sys.path.insert(0, str(harness_src))
        from md_harness.bridges.cat_to_prism import parse_molblock, split_sdf_records
    return split_sdf_records, parse_molblock


def count_valid_hydrogenated_molecules(output_dir: Path) -> int:
    """Count valid, 3D, explicitly-hydrogenated SDF molecules under molecules_h/."""
    split_sdf_records, parse_molblock = _load_generation_helpers()
    count = 0
    for path in sorted(output_dir.rglob("*.sdf")):
        if "molecules_h" not in path.parts:
            continue
        try:
            blocks = split_sdf_records(path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        for block in blocks:
            parsed = parse_molblock(block)
            if (
                parsed.parse_error is None
                and parsed.finite_coordinates
                and parsed.hydrogen_count > 0
            ):
                count += 1
    return count


def count_valid_prepare_md_exports(output_dir: Path) -> tuple[int, list[Path]]:
    """Count valid 3D explicitly-hydrogenated SDFs exported by ``prism prepare-md``."""
    split_sdf_records, parse_molblock = _load_generation_helpers()
    lig_dir = output_dir / "ligands"
    sdf_paths = (
        sorted(lig_dir.glob("*.sdf"))
        if lig_dir.is_dir()
        else sorted(p for p in output_dir.rglob("*.sdf") if ".sanitized_inputs" not in p.parts)
    )
    count = 0
    valid_files: list[Path] = []
    for path in sdf_paths:
        try:
            blocks = split_sdf_records(path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        file_valid = False
        for block in blocks:
            parsed = parse_molblock(block)
            if (
                parsed.parse_error is None
                and parsed.finite_coordinates
                and parsed.hydrogen_count > 0
                and parsed.z_spread >= 1e-4
            ):
                count += 1
                file_valid = True
        if file_valid:
            valid_files.append(path)
    return count, valid_files


def evaluate_silent_zero_generation(output_dir: Path) -> dict[str, Any]:
    """Sauron guard: exit_code 0 but zero valid hydrogenated molecules is an error."""
    valid = count_valid_hydrogenated_molecules(output_dir)
    empty = valid == 0
    return {
        "valid_molecule_count": valid,
        "empty_generation_output": empty,
        "code": "EMPTY_GENERATION_OUTPUT" if empty else None,
    }


def _read_prefix_metrics(output_dir: Path) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for name in _PREFIX_METRIC_FILENAMES:
        path = output_dir / name
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        merged.update(data)
        # Flatten one level of stage containers (e.g. {"nvt": {"ligand_rmsd_angstrom": ...}}).
        stage_blocks: dict[str, Any] = {}
        stages = data.get("stages")
        if isinstance(stages, Mapping):
            stage_blocks.update(stages)
        for stage_key in ("em", "nvt", "npt", "fep", "md"):
            block = data.get(stage_key)
            if isinstance(block, Mapping):
                stage_blocks[stage_key] = block
        for stage_name, block in stage_blocks.items():
            if not isinstance(block, Mapping):
                continue
            for key, value in block.items():
                merged[f"{stage_name}_{key}"] = value
                merged.setdefault(str(key), value)
    return merged


def _collect_log_texts(output_dir: Path) -> dict[str, str]:
    logs: dict[str, str] = {}
    for path in sorted(output_dir.rglob("*.log")):
        try:
            logs[str(path)] = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    return logs


def _max_force_from_logs(logs: dict[str, str]) -> float | None:
    best: float | None = None
    for text in logs.values():
        for match in _MAX_FORCE_RE.finditer(text):
            try:
                value = float(match.group(1))
            except ValueError:
                continue
            if math.isfinite(value):
                best = value if best is None else max(best, value)
        for match in _FMAX_CONVERGED_RE.finditer(text):
            try:
                value = float(match.group(1))
            except ValueError:
                continue
            if math.isfinite(value):
                best = value if best is None else max(best, value)
    return best


def _metric_number(metrics: dict[str, Any], keys: Sequence[str]) -> float | None:
    for key in keys:
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        numeric = float(value)
        if math.isfinite(numeric):
            return numeric
    return None


def _min_lambda_overlap(metrics: dict[str, Any]) -> float | None:
    for key in ("adjacent_lambda_overlap", "lambda_overlap", "phase_space_overlap"):
        value = metrics.get(key)
        if isinstance(value, (list, tuple)):
            values = [
                float(item)
                for item in value
                if isinstance(item, (int, float))
                and not isinstance(item, bool)
                and math.isfinite(float(item))
            ]
            if values:
                return min(values)
        elif (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ):
            return float(value)
    return None


def evaluate_prefix_certificate(
    output_dir: str | Path,
    *,
    stage: str,
    max_fmax: float = 1000.0,
    max_rmsd_angstrom: float = 3.0,
    min_lambda_overlap: float = 0.03,
) -> dict[str, Any]:
    """Speculative-prefix certificate: EM convergence, log health, RMSD, and FEP overlap."""
    root = Path(output_dir).expanduser().resolve()
    normalized_stage = str(stage or "all").strip().lower()
    if normalized_stage not in _PREFIX_STAGES:
        normalized_stage = "all"

    metrics = _read_prefix_metrics(root)
    logs = _collect_log_texts(root)
    failures: list[dict[str, Any]] = []

    require_em = normalized_stage in {"em", "all"}
    require_rmsd = normalized_stage in {"nvt", "npt", "md", "all"}
    require_overlap = normalized_stage in {"fep", "all"}

    em_force = _metric_number(metrics, ("em_max_force", "max_fmax", "fmax"))
    if em_force is None:
        em_force = _max_force_from_logs(logs)
    if require_em:
        if em_force is None:
            failures.append(
                {
                    "code": "EM_FORCE_METRIC_MISSING",
                    "message": "No EM maximum-force value found in metrics or GROMACS logs.",
                    "metric": "em_max_force",
                    "value": None,
                    "threshold": float(max_fmax),
                }
            )
        elif em_force > float(max_fmax):
            failures.append(
                {
                    "code": "EM_FORCE_DIVERGED",
                    "message": f"EM maximum force {em_force:g} exceeds {float(max_fmax):g}.",
                    "metric": "em_max_force",
                    "value": em_force,
                    "threshold": float(max_fmax),
                }
            )

    for code, pattern in _FORBIDDEN_LOG_TOKENS.items():
        for log_path, text in logs.items():
            if pattern.search(text):
                failures.append(
                    {
                        "code": code,
                        "message": f"Divergence token detected in {log_path}.",
                        "metric": "log",
                        "value": log_path,
                        "threshold": None,
                    }
                )
                break

    rmsd_values = [
        value
        for value in (
            _metric_number(metrics, ("nvt_ligand_rmsd_angstrom",)),
            _metric_number(metrics, ("npt_ligand_rmsd_angstrom",)),
            _metric_number(metrics, ("ligand_rmsd_angstrom", "md_ligand_rmsd_angstrom")),
        )
        if value is not None
    ]
    rmsd = max(rmsd_values) if rmsd_values else None
    if require_rmsd:
        if rmsd is None:
            failures.append(
                {
                    "code": "LIGAND_RMSD_METRIC_MISSING",
                    "message": "No NVT/NPT ligand RMSD value found in metrics.",
                    "metric": "ligand_rmsd_angstrom",
                    "value": None,
                    "threshold": float(max_rmsd_angstrom),
                }
            )
        elif rmsd > float(max_rmsd_angstrom):
            failures.append(
                {
                    "code": "LIGAND_RMSD_EXCEEDED",
                    "message": f"Ligand RMSD {rmsd:g} exceeds {float(max_rmsd_angstrom):g}A.",
                    "metric": "ligand_rmsd_angstrom",
                    "value": rmsd,
                    "threshold": float(max_rmsd_angstrom),
                }
            )

    overlap = _min_lambda_overlap(metrics)
    if require_overlap:
        if overlap is None:
            failures.append(
                {
                    "code": "LAMBDA_OVERLAP_METRIC_MISSING",
                    "message": "No adjacent-lambda phase-space overlap found in metrics.",
                    "metric": "adjacent_lambda_overlap",
                    "value": None,
                    "threshold": float(min_lambda_overlap),
                }
            )
        elif overlap < float(min_lambda_overlap):
            failures.append(
                {
                    "code": "FEP_LAMBDA_OVERLAP_LOW",
                    "message": (
                        f"Adjacent-lambda overlap {overlap:g} < {float(min_lambda_overlap):g}."
                    ),
                    "metric": "adjacent_lambda_overlap",
                    "value": overlap,
                    "threshold": float(min_lambda_overlap),
                }
            )

    failure_codes = {failure["code"] for failure in failures}
    remediation: set[str] = set()
    divergence = {"LOG_LINCS_WARNING", "LOG_NAN", "LOG_STEP_SIZE_TOO_SMALL", "EM_FORCE_DIVERGED"}
    if failure_codes & {"LOG_NAN", "LOG_STEP_SIZE_TOO_SMALL", "EM_FORCE_DIVERGED"}:
        remediation.add("halve_timestep_1fs")
    if failure_codes & {"LOG_LINCS_WARNING", "LIGAND_RMSD_EXCEEDED"}:
        remediation.add("halve_timestep_1fs")
        remediation.add("softcore_equilibration")
    if failure_codes & {"LOG_NAN", "LOG_STEP_SIZE_TOO_SMALL"}:
        remediation.add("softcore_equilibration")
    if "FEP_LAMBDA_OVERLAP_LOW" in failure_codes:
        remediation.add("insert_intermediate_lambda")
    ordered_remediation = [action for action in _REMEDIATION_ORDER if action in remediation]

    ok = not failures
    arbiter: dict[str, Any] | None = None
    if failures:
        arbiter = {
            "kind": "arbiter_counterexample",
            "stage": normalized_stage,
            "divergence_codes": sorted(failure_codes & divergence) or sorted(failure_codes),
            "observed": {
                "em_max_force": em_force,
                "ligand_rmsd_angstrom": rmsd,
                "adjacent_lambda_overlap": overlap,
            },
            "thresholds": {
                "max_fmax": float(max_fmax),
                "max_rmsd_angstrom": float(max_rmsd_angstrom),
                "min_lambda_overlap": float(min_lambda_overlap),
            },
            "remediation": ordered_remediation,
            "recommended_actions": ordered_remediation,
        }

    return {
        "schema": PREFIX_CERTIFICATE_SCHEMA,
        "stage": normalized_stage,
        "ok": ok,
        "output_dir": str(root),
        "thresholds": {
            "max_fmax": float(max_fmax),
            "max_rmsd_angstrom": float(max_rmsd_angstrom),
            "min_lambda_overlap": float(min_lambda_overlap),
        },
        "metrics": {
            "em_max_force": em_force,
            "ligand_rmsd_angstrom": rmsd,
            "adjacent_lambda_overlap": overlap,
        },
        "log_files": sorted(logs),
        "failures": failures,
        "remediation": ordered_remediation,
        "arbiter_counterexample": arbiter,
    }


def _resolve_fep_ligands(args: argparse.Namespace) -> tuple[Path | None, Path | None]:
    """Resolve reference and mutant ligand paths for PRISM FEP build mode."""
    ref_arg = getattr(args, "reference", None)
    mut_arg = getattr(args, "mutant", None)
    ligs = [Path(p) for p in (getattr(args, "ligand", None) or [])]

    if ref_arg is not None and mut_arg is not None:
        return Path(ref_arg), Path(mut_arg)
    if len(ligs) >= 2:
        return ligs[0], (Path(mut_arg) if mut_arg is not None else ligs[1])
    if len(ligs) == 1 and mut_arg is not None:
        return ligs[0], Path(mut_arg)
    return (Path(ref_arg) if ref_arg is not None else (ligs[0] if ligs else None)), None


def _sanitize_sdf_for_prism(
    lig_path: Path,
    output_dir: Path,
    *,
    slot_tag: str,
    fallback_name: str,
    reports_out: list[dict[str, Any]] | None = None,
) -> Path:
    """Pre-sanitize ``.sdf``/``.mol`` titles into ``output_dir / '.sanitized_inputs'``."""
    resolved = Path(lig_path).expanduser().resolve()
    if resolved.suffix.lower() not in {".sdf", ".mol"} or not resolved.is_file():
        return resolved
    phys = _load_physics_readout()
    sanitized_dir = output_dir / ".sanitized_inputs"
    dest = sanitized_dir / f"{slot_tag}_{resolved.name}"
    report = phys.sanitize_ligand_sdf(resolved, out_path=dest, fallback_name=fallback_name)
    if reports_out is not None:
        reports_out.append(report)
    return dest


def _build_prism_command(
    args: argparse.Namespace,
    output_dir: Path,
    *,
    sanitization_reports: list[dict[str, Any]] | None = None,
) -> list[str]:
    cli_tokens = shlex.split(getattr(args, "cli_bin", None) or os.environ.get(ENV_PRISM_BIN) or "prism")
    if args.command == "generate":
        cmd = [*cli_tokens, "generate"]
        for model in args.model:
            cmd.extend(["--model", model])
        cmd.extend(
            [
                "--protein",
                str(Path(args.protein).expanduser().resolve()),
                "--pocket",
                str(Path(args.pocket).expanduser().resolve()),
                "-o",
                str(output_dir),
                "--num-samples",
                str(args.num_samples),
                "--seed",
                str(args.seed),
            ]
        )
        if args.reference_ligand is not None:
            cmd.extend(["--reference-ligand", str(Path(args.reference_ligand).expanduser().resolve())])
    elif args.command == "prepare-md":
        cmd = [
            *cli_tokens,
            "prepare-md",
            str(Path(args.run_dir).expanduser().resolve()),
            "-o",
            str(output_dir),
        ]
        for model in getattr(args, "model", None) or []:
            cmd.extend(["--model", str(model)])
        if getattr(args, "only_pass", False):
            cmd.append("--only-pass")
        if getattr(args, "limit", None) is not None:
            cmd.extend(["--limit", str(int(args.limit))])
        if getattr(args, "overwrite", False):
            cmd.append("--overwrite")
    elif args.command == "md":
        cmd = [*cli_tokens, "-pf", str(Path(args.protein).expanduser().resolve())]
        for idx, lig in enumerate(args.ligand):
            fb = "LIG" if idx == 0 else f"LIG{idx + 1}"
            staged = _sanitize_sdf_for_prism(
                Path(lig),
                output_dir,
                slot_tag=f"md_{idx:02d}",
                fallback_name=fb,
                reports_out=sanitization_reports,
            )
            cmd.extend(["-lf", str(staged)])
        cmd.extend(
            [
                "-o",
                str(output_dir),
                "-lff",
                args.ligand_ff,
                "-ff",
                args.forcefield,
            ]
        )
        if getattr(args, "config", None) is not None:
            cmd.extend(["--config", str(Path(args.config).expanduser().resolve())])
    elif args.command == "fep":
        if bool(getattr(args, "fep_analyze", False)):
            cmd = [*cli_tokens, "--fep-analyze"]
        else:
            if getattr(args, "protein", None) is None:
                raise ValueError("FEP build mode requires --protein")
            ref_raw, mut_raw = _resolve_fep_ligands(args)
            if ref_raw is None or mut_raw is None:
                raise ValueError("FEP_MUTANT_LIGAND_REQUIRED")
            ref_path = _sanitize_sdf_for_prism(
                ref_raw,
                output_dir,
                slot_tag="fep_ref",
                fallback_name="REF",
                reports_out=sanitization_reports,
            )
            mut_path = _sanitize_sdf_for_prism(
                mut_raw,
                output_dir,
                slot_tag="fep_mut",
                fallback_name="MUT",
                reports_out=sanitization_reports,
            )
            cmd = [
                *cli_tokens,
                "-pf",
                str(Path(args.protein).expanduser().resolve()),
                "-lf",
                str(ref_path),
                "--fep",
                "--mutant",
                str(mut_path),
                "-o",
                str(output_dir),
                "-lff",
                args.ligand_ff,
                "-ff",
                args.forcefield,
            ]
            if getattr(args, "config", None) is not None:
                cmd.extend(["--config", str(Path(args.config).expanduser().resolve())])
            if getattr(args, "fep_config", None) is not None:
                cmd.extend(["--fep-config", str(Path(args.fep_config).expanduser().resolve())])
            if getattr(args, "lambda_windows", None) is not None:
                cmd.extend(["--lambda-windows", str(int(args.lambda_windows))])
            if getattr(args, "distance_cutoff", None) is not None:
                cmd.extend(["--distance-cutoff", str(float(args.distance_cutoff))])
            if getattr(args, "charge_strategy", None) is not None:
                cmd.extend(["--charge-strategy", str(args.charge_strategy)])
    else:
        raise ValueError(f"Unsupported launch mode: {args.command!r}")

    for extra in getattr(args, "extra_arg", []) or []:
        cmd.append(extra)
    return cmd


def _run_preflight(
    args: argparse.Namespace,
    validate_cat_to_prism: Any,
    validate_pdb_file: Any,
) -> dict[str, Any]:
    if args.command == "md":
        inputs: list[Path] = [Path(p) for p in args.ligand]
        if getattr(args, "handoff", None) is not None:
            inputs.append(Path(args.handoff))
        return validate_cat_to_prism(inputs, receptor_pdb=args.protein)

    if args.command == "fep":
        if bool(getattr(args, "fep_analyze", False)):
            return {
                "ok": True,
                "errors": [],
                "rejected": [],
                "accepted_count": 0,
                "mode": "fep_analyze",
            }
        if getattr(args, "protein", None) is None:
            return {
                "ok": False,
                "errors": [
                    {
                        "code": "INVALID_RECEPTOR",
                        "message": "PRISM FEP build mode requires --protein <receptor.pdb>.",
                    }
                ],
                "rejected": [],
                "rejected_count": 0,
            }
        ref_lig, mut_lig = _resolve_fep_ligands(args)
        if ref_lig is None or mut_lig is None:
            return {
                "ok": False,
                "errors": [
                    {
                        "code": "FEP_MUTANT_LIGAND_REQUIRED",
                        "message": (
                            "PRISM FEP requires both reference and mutant ligands "
                            "(--reference REF --mutant MUT, --ligand REF --mutant MUT, "
                            "or two --ligand paths)."
                        ),
                    }
                ],
                "rejected": [],
                "rejected_count": 0,
            }
        fep_inputs: list[Path] = [ref_lig, mut_lig]
        if getattr(args, "handoff", None) is not None:
            fep_inputs.append(Path(args.handoff))
        return validate_cat_to_prism(fep_inputs, receptor_pdb=args.protein)

    # For generation: validate receptor PDB and any supplied SDF reference ligand.
    pdb_check = validate_pdb_file(Path(args.protein))
    if not pdb_check.get("ok"):
        return {
            "ok": False,
            "errors": [
                {
                    "code": pdb_check.get("code", "INVALID_RECEPTOR"),
                    "message": pdb_check.get("error"),
                }
            ],
            "rejected": [],
            "receptor": pdb_check,
        }
    if args.reference_ligand is not None and Path(args.reference_ligand).suffix.lower() in {
        ".sdf",
        ".mol",
    }:
        return validate_cat_to_prism([args.reference_ligand], receptor_pdb=args.protein)
    return {
        "ok": True,
        "errors": [],
        "rejected": [],
        "accepted_count": 0,
        "receptor": pdb_check,
    }


def _execute_driver(
    output_dir: Path,
    env: Mapping[str, str],
    timeout_s: float,
    *,
    prefer_gmx2026: bool = False,
) -> tuple[dict[str, Any], str]:
    """Execute an emitted ``run_md_gmx2026.sh``/``localrun.sh``/``run_fep.sh`` driver."""
    gmx2026_candidates = (
        "GMX_PROLIG_MD/run_md_gmx2026.sh",
        "run_md_gmx2026.sh",
        "build/run_md_gmx2026.sh",
    )
    default_candidates = (
        "localrun.sh",
        "run_fep.sh",
        "GMX_PROLIG_MD/localrun.sh",
        "GMX_PROLIG_FEP/run_fep.sh",
        "build/localrun.sh",
        "build/run_fep.sh",
    )
    candidates = (
        (*gmx2026_candidates, *default_candidates)
        if prefer_gmx2026
        else (*default_candidates, *gmx2026_candidates)
    )
    script: Path | None = None
    for name in candidates:
        candidate = output_dir / name
        if candidate.is_file():
            script = candidate
            break
    if script is None:
        return (
            {
                "status": "error",
                "code": "DRIVER_SCRIPT_MISSING",
                "script": None,
                "exit_code": None,
                "timed_out": False,
            },
            "error",
        )

    run_cwd = (
        script.parent
        if (
            script.name == "run_md_gmx2026.sh"
            or script.parent.name in {"GMX_PROLIG_MD", "GMX_PROLIG_FEP"}
        )
        else output_dir
    )
    full_env = dict(os.environ)
    full_env.update({key: str(value) for key, value in env.items()})
    timed_out = False
    stdout = ""
    stderr = ""
    try:
        proc = subprocess.run(
            ["/bin/sh", str(script)],
            cwd=str(run_cwd),
            env=full_env,
            capture_output=True,
            text=True,
            timeout=max(0.1, float(timeout_s)),
            check=False,
        )
        exit_code = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = 124
        raw_out = exc.stdout
        raw_err = exc.stderr
        stdout = (
            raw_out.decode("utf-8", errors="replace")
            if isinstance(raw_out, bytes)
            else (raw_out or "")
        )
        stderr = (
            raw_err.decode("utf-8", errors="replace")
            if isinstance(raw_err, bytes)
            else (raw_err or "")
        )
    except OSError as exc:
        exit_code = 127
        stderr = str(exc)

    if timed_out:
        result_status = "timeout"
        code = "DRIVER_TIMEOUT"
        receipt_status = "timeout"
    elif exit_code == 0:
        result_status = "ok"
        code = "DRIVER_EXECUTED"
        receipt_status = "ok"
    else:
        result_status = "error"
        code = "DRIVER_FAILED"
        receipt_status = "error"
    return (
        {
            "status": result_status,
            "code": code,
            "script": str(script),
            "cwd": str(run_cwd),
            "exit_code": exit_code,
            "timed_out": timed_out,
            "stdout_tail": stdout[-800:],
            "stderr_tail": stderr[-800:],
        },
        receipt_status,
    )


def _validate_generated_gros(output_dir: Path) -> dict[str, Any]:
    """Validate all generated ``.gro`` files under ``output_dir`` before running any GPU driver."""
    phys = _load_physics_readout()
    gro_files = sorted(
        p for p in output_dir.rglob("*.gro") if ".sanitized_inputs" not in p.parts
    )
    reports: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    for gpath in gro_files:
        chk = phys.validate_gro_integrity(gpath)
        summary_chk = {
            "path": chk["path"],
            "declared_atoms": chk["declared_atoms"],
            "frame_count": chk["frame_count"],
            "valid": chk["valid"],
            "errors": chk["errors"],
        }
        reports.append(summary_chk)
        if not chk["valid"]:
            invalid.append(summary_chk)
    return {
        "checked_count": len(reports),
        "valid": len(invalid) == 0,
        "invalid_count": len(invalid),
        "invalid": invalid,
        "reports": reports,
    }


def _apply_gmx2026_hardening(args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    """Apply post-build GROMACS 2026 MD/FEP safeguards to ``output_dir``."""
    phys = _load_physics_readout()
    ligand_resname = str(getattr(args, "ligand_resname", None) or "LIG")
    gmx_bin = str(getattr(args, "gmx_bin", None) or "gmx")
    prod_ns = getattr(args, "prod_ns", None)
    report: dict[str, Any] = {}

    md_dir = output_dir / "GMX_PROLIG_MD"
    has_md_layout = md_dir.is_dir() or (
        args.command == "md"
        and (
            (output_dir / "topol.top").is_file()
            or any(output_dir.glob("*.mdp"))
            or any(output_dir.glob("*.gro"))
        )
    )
    if has_md_layout:
        target_md = md_dir if md_dir.is_dir() else output_dir
        report["md_patch"] = phys.patch_gromacs2026_md_dir(
            target_md,
            ligand_resname=ligand_resname,
            gmx_bin=gmx_bin,
            prod_ns=prod_ns,
        )

    fep_dir = output_dir / "GMX_PROLIG_FEP"
    has_fep_layout = (
        fep_dir.is_dir()
        or args.command == "fep"
        and (any(output_dir.rglob("hybrid.itp")) or any(output_dir.rglob("prod_*.mdp")))
    )
    if has_fep_layout:
        target_fep = fep_dir if fep_dir.is_dir() else output_dir
        mass_patches = [
            phys.enforce_invariant_dummy_masses(itp)
            for itp in sorted(target_fep.rglob("hybrid.itp"))
        ]
        mdp_patch = phys.patch_prism_fep_mdps(
            target_fep,
            prod_ns=float(prod_ns) if prod_ns is not None else 2.0,
            calc_lambda_neighbors=-1,
            zero_trr=True,
        )
        report["fep_invariant_masses"] = mass_patches
        report["fep_mdp_patch"] = mdp_patch

    return report


def _auto_extract_post_run_summary(
    args: argparse.Namespace,
    output_dir: Path,
) -> Path | None:
    """Auto-extract ``prism_summary.json`` if raw MD trajectory or FEP ``dhdl.xvg`` outputs exist."""
    phys = _load_physics_readout()
    md_root = (output_dir / "GMX_PROLIG_MD") if (output_dir / "GMX_PROLIG_MD").is_dir() else output_dir
    fep_root = (
        (output_dir / "GMX_PROLIG_FEP") if (output_dir / "GMX_PROLIG_FEP").is_dir() else output_dir
    )

    has_md_traj = any(
        (md_root / name).is_file()
        for name in (
            "md_whole_moldarwin.xtc",
            "md_whole.xtc",
            "md.xtc",
            "traj_comp.xtc",
            "md_traj.gro",
            "traj.gro",
            "md_frames.gro",
            "md_whole.gro",
            "md.gro",
        )
    )
    has_fep_xvgs = (
        (fep_root / "bound").is_dir()
        and (fep_root / "unbound").is_dir()
        and any((fep_root / "bound").rglob("*.xvg"))
        and any((fep_root / "unbound").rglob("*.xvg"))
    )
    if not has_md_traj and not has_fep_xvgs:
        return None

    md_readouts: list[dict[str, Any]] = []
    fep_edges: list[dict[str, Any]] = []

    if has_md_traj:
        pid = getattr(args, "parent_id", None)
        if not pid:
            ligs = getattr(args, "ligand", None) or []
            pid = Path(ligs[0]).stem if ligs else output_dir.name
        md_readouts.append(
            phys.extract_md_readout(
                md_root,
                parent_id=str(pid),
                ligand_resname=str(getattr(args, "ligand_resname", None) or "LIG"),
                gmx_bin=str(getattr(args, "gmx_bin", None) or "gmx"),
            )
        )

    if has_fep_xvgs:
        ref_lig, mut_lig = _resolve_fep_ligands(args)
        from_id = getattr(args, "from_id", None) or (ref_lig.stem if ref_lig else "ref")
        to_id = getattr(args, "to_id", None) or (mut_lig.stem if mut_lig else "mut")
        fep_edges.append(
            phys.extract_fep_edge_readout(
                fep_root,
                from_id=str(from_id),
                to_id=str(to_id),
            )
        )

    if not md_readouts and not fep_edges:
        return None

    summary = phys.compile_prism_bridge_summary(md_readouts=md_readouts, fep_edges=fep_edges)
    summary_path = output_dir / "prism_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary_path


def _run_prepare_md(
    args: argparse.Namespace,
    build_bounded_receipt: Any,
    sha256_file: Any,
    write_receipt: Any,
) -> dict[str, Any]:
    """Execute ``prism prepare-md`` and enforce non-empty hydrogenated 3D export."""
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or f"prism-prepare-md-{uuid.uuid4().hex[:8]}"
    trace_path = (
        Path(args.trace_path).expanduser().resolve()
        if getattr(args, "trace_path", None)
        else (output_dir / "prepare_md_trace.json")
    )
    receipt_path = (
        Path(args.receipt_path).expanduser().resolve()
        if getattr(args, "receipt_path", None)
        else (output_dir / "receipt.json")
    )

    run_dir = Path(args.run_dir).expanduser().resolve()
    warnings: list[str] = []
    artifacts: list[dict[str, Any]] = []

    if not run_dir.is_dir():
        trace_payload = {
            "schema": "md-pillar-trace/1",
            "role": ROLE,
            "mode": "prepare-md",
            "run_id": run_id,
            "status": "error",
            "error_code": "MISSING_GENERATION_RUN_DIR",
            "run_dir": str(run_dir),
            "timestamp_utc": _utc_iso(),
        }
        trace_path.write_text(
            json.dumps(trace_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        receipt = build_bounded_receipt(
            role=ROLE,
            run_id=run_id,
            status="error",
            summary=f"PRISM prepare-md failed: generation run_dir not found ({run_dir}).",
            artifacts=[],
            metrics={"mode": "prepare-md", "exported_valid_count": 0},
            trace_path=str(trace_path),
            warnings=["missing_generation_run_dir"],
        )
        write_receipt(receipt_path, receipt)
        return receipt

    cmd = _build_prism_command(args, output_dir)
    timed_out = False
    stdout = ""
    stderr = ""
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(output_dir),
            capture_output=True,
            text=True,
            timeout=max(0.5, float(getattr(args, "timeout", 120.0))),
            check=False,
        )
        exit_code = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = 124
        stdout = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        stderr = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
    except OSError as exc:
        exit_code = 127
        stderr = str(exc)

    valid_count, valid_files = count_valid_prepare_md_exports(output_dir)
    manifest_file = output_dir / "md_manifest.json"
    if manifest_file.is_file():
        artifacts.append(
            {
                "path": str(manifest_file),
                "kind": "other",
                "sha256": sha256_file(manifest_file),
            }
        )
    for sdf_file in valid_files[:8]:
        artifacts.append(
            {
                "path": str(sdf_file),
                "kind": "sdf",
                "sha256": sha256_file(sdf_file),
            }
        )

    error_code: str | None = None
    if timed_out:
        status = "timeout"
        warnings.append("prepare_md_timeout")
        error_code = "PREPARE_MD_TIMEOUT"
    elif exit_code != 0 and valid_count == 0:
        status = "error"
        error_code = "EMPTY_PREPARE_MD_OUTPUT"
        warnings.append("empty_prepare_md_output")
    elif exit_code != 0:
        status = "error"
        error_code = "PREPARE_MD_FAILED"
        warnings.append("prepare_md_failed")
    elif valid_count == 0:
        status = "error"
        error_code = "EMPTY_PREPARE_MD_OUTPUT"
        warnings.append("empty_prepare_md_output")
    else:
        status = "ok"

    trace_payload = {
        "schema": "md-pillar-trace/1",
        "role": ROLE,
        "mode": "prepare-md",
        "run_id": run_id,
        "command": cmd,
        "status": status,
        "exit_code": exit_code,
        "error_code": error_code,
        "exported_valid_count": valid_count,
        "exported_files": [str(p) for p in valid_files],
        "stdout_tail": stdout[-800:],
        "stderr_tail": stderr[-800:],
        "timestamp_utc": _utc_iso(),
    }
    trace_path.write_text(
        json.dumps(trace_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    metrics: dict[str, Any] = {
        "mode": "prepare-md",
        "exit_code": exit_code,
        "exported_valid_count": valid_count,
    }
    if error_code is not None:
        metrics["error_code"] = error_code

    summary = (
        f"PRISM prepare-md exported {valid_count} verified 3D+H ligand(s) to {output_dir}."
        if status == "ok"
        else f"PRISM prepare-md failed ({error_code or 'ERROR'}): {valid_count} valid 3D+H ligands."
    )
    receipt = build_bounded_receipt(
        role=ROLE,
        run_id=run_id,
        status=status,
        summary=summary,
        artifacts=artifacts,
        metrics=metrics,
        trace_path=str(trace_path),
        warnings=warnings,
    )
    write_receipt(receipt_path, receipt)
    return receipt


def _parse_md_dir_spec(raw: str, explicit_id: str | None) -> tuple[str | None, Path]:
    candidate_path = Path(raw).expanduser()
    if "=" in raw and not candidate_path.exists():
        lhs, rhs = raw.split("=", 1)
        rhs_path = Path(rhs).expanduser()
        if lhs.strip() and rhs.strip():
            return lhs.strip(), rhs_path
    return explicit_id, candidate_path


def _parse_fep_dir_spec(
    raw: str,
    explicit_from: str | None,
    explicit_to: str | None,
    *,
    single_edge: bool,
) -> tuple[str, str, Path]:
    candidate_path = Path(raw).expanduser()
    if "=" in raw and not candidate_path.exists():
        lhs, rhs = raw.split("=", 1)
        for sep in ("->", ":"):
            if sep in lhs:
                a, b = lhs.split(sep, 1)
                if a.strip() and b.strip() and rhs.strip():
                    return a.strip(), b.strip(), Path(rhs).expanduser()
    if explicit_from and explicit_to:
        return explicit_from, explicit_to, candidate_path
    stem = candidate_path.name
    for sep in ("->", "_to_", "__"):
        if sep in stem:
            a, b = stem.split(sep, 1)
            if a.strip() and b.strip():
                return explicit_from or a.strip(), explicit_to or b.strip(), candidate_path
    return (
        explicit_from or "ref",
        explicit_to or ("mut" if single_edge else stem),
        candidate_path,
    )


def _expand_control_dirs(raw_dirs: Sequence[Path]) -> list[Path]:
    expanded: list[Path] = []
    for d in raw_dirs:
        p = Path(d).expanduser().resolve()
        if not p.is_dir():
            expanded.append(p)
            continue
        direct_has_traj = (
            any(p.glob("*.gro"))
            or any(p.glob("*.xtc"))
            or (p / "GMX_PROLIG_MD").is_dir()
        )
        if direct_has_traj:
            expanded.append(p)
            continue
        sub_reps = sorted(
            sub
            for sub in p.iterdir()
            if sub.is_dir()
            and (
                any(sub.glob("*.gro"))
                or any(sub.glob("*.xtc"))
                or (sub / "GMX_PROLIG_MD").is_dir()
            )
        )
        if sub_reps:
            expanded.extend(sub_reps)
        else:
            expanded.append(p)
    return expanded


def _run_readout(
    args: argparse.Namespace,
    build_bounded_receipt: Any,
    sha256_file: Any,
    write_receipt: Any,
) -> dict[str, Any]:
    """Extract raw GROMACS MD/FEP readouts and write bridge-ready ``prism_summary.json``."""
    phys = _load_physics_readout()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or f"prism-readout-{uuid.uuid4().hex[:8]}"
    trace_path = (
        Path(args.trace_path).expanduser().resolve()
        if getattr(args, "trace_path", None)
        else (output_dir / "readout_trace.json")
    )
    receipt_path = (
        Path(args.receipt_path).expanduser().resolve()
        if getattr(args, "receipt_path", None)
        else (output_dir / "receipt.json")
    )
    summary_path = (
        Path(args.summary_out).expanduser().resolve()
        if getattr(args, "summary_out", None)
        else (output_dir / "prism_summary.json")
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    raw_md_dirs: list[str] = list(getattr(args, "md_dir", None) or [])
    raw_parent_ids: list[str] = list(getattr(args, "parent_id", None) or [])
    raw_fep_dirs: list[str] = list(getattr(args, "fep_dir", None) or [])
    raw_from_ids: list[str] = list(getattr(args, "from_id", None) or [])
    raw_to_ids: list[str] = list(getattr(args, "to_id", None) or [])
    raw_control_dirs: list[Path] = [Path(p) for p in (getattr(args, "control_dir", None) or [])]

    if not raw_md_dirs and not raw_fep_dirs and not raw_control_dirs:
        trace_payload = {
            "schema": "md-pillar-trace/1",
            "role": ROLE,
            "mode": "readout",
            "run_id": run_id,
            "status": "error",
            "error_code": "NO_READOUT_INPUTS",
            "timestamp_utc": _utc_iso(),
        }
        trace_path.write_text(
            json.dumps(trace_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        receipt = build_bounded_receipt(
            role=ROLE,
            run_id=run_id,
            status="error",
            summary="PRISM readout requires at least one --md-dir, --fep-dir, or --control-dir.",
            artifacts=[],
            metrics={"mode": "readout", "error_code": "NO_READOUT_INPUTS"},
            trace_path=str(trace_path),
            warnings=["no_readout_inputs"],
        )
        write_receipt(receipt_path, receipt)
        return receipt

    warnings: list[str] = []
    md_readouts: list[dict[str, Any]] = []
    fep_edges: list[dict[str, Any]] = []
    control_readouts: list[dict[str, Any]] = []

    try:
        for idx, md_spec in enumerate(raw_md_dirs):
            explicit_pid = raw_parent_ids[idx] if idx < len(raw_parent_ids) else None
            pid, md_path = _parse_md_dir_spec(str(md_spec), explicit_pid)
            ro = phys.extract_md_readout(
                md_path,
                parent_id=pid,
                ligand_resname=args.ligand_resname,
                gmx_bin=args.gmx_bin,
            )
            if not ro["converged"]:
                warnings.append(f"md_diverged:{ro['parent_id']}")
            md_readouts.append(ro)

        single_fep = len(raw_fep_dirs) == 1
        for idx, fep_spec in enumerate(raw_fep_dirs):
            ex_from = raw_from_ids[idx] if idx < len(raw_from_ids) else None
            ex_to = raw_to_ids[idx] if idx < len(raw_to_ids) else None
            from_id, to_id, fep_path = _parse_fep_dir_spec(
                str(fep_spec),
                ex_from,
                ex_to,
                single_edge=single_fep,
            )
            edge = phys.extract_fep_edge_readout(
                fep_path,
                from_id=from_id,
                to_id=to_id,
                discard_fraction=args.discard_fraction,
                temp_k=args.temp_k,
            )
            if not edge["converged"]:
                warnings.append(f"fep_nonconverged:{edge['edge_id']}")
            fep_edges.append(edge)

        for idx, ctrl_path in enumerate(_expand_control_dirs(raw_control_dirs)):
            ctrl_ro = phys.extract_md_readout(
                ctrl_path,
                parent_id=f"control_rep_{idx + 1}",
                ligand_resname=args.ligand_resname,
                gmx_bin=args.gmx_bin,
            )
            control_readouts.append(ctrl_ro)

        fep_network = (
            phys.analyze_fep_network(fep_edges, anchor_ligand=args.anchor_ligand)
            if fep_edges
            else None
        )
        control_gate = (
            phys.evaluate_md_control_gate(control_readouts) if control_readouts else None
        )
        if control_gate is not None and not control_gate["passed_gate"]:
            warnings.append("protocol_control_failed")

        summary = phys.compile_prism_bridge_summary(
            md_readouts=md_readouts,
            fep_edges=fep_edges,
            fep_network=fep_network,
            control_gate=control_gate,
        )
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if getattr(args, "ledger_dir", None) and fep_edges:
            for edge_rec in fep_edges:
                try:
                    phys.record_fep_calibration_to_ledger(args.ledger_dir, edge_rec)
                except Exception:
                    pass
    except (ArithmeticError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        trace_payload = {
            "schema": "md-pillar-trace/1",
            "role": ROLE,
            "mode": "readout",
            "run_id": run_id,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "timestamp_utc": _utc_iso(),
        }
        trace_path.write_text(
            json.dumps(trace_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        receipt = build_bounded_receipt(
            role=ROLE,
            run_id=run_id,
            status="error",
            summary=f"PRISM readout failed ({type(exc).__name__}): {exc}",
            artifacts=[],
            metrics={"mode": "readout", "error_type": type(exc).__name__},
            trace_path=str(trace_path),
            warnings=["readout_extraction_failed"],
        )
        write_receipt(receipt_path, receipt)
        return receipt

    trace_payload = {
        "schema": "md-pillar-trace/1",
        "role": ROLE,
        "mode": "readout",
        "run_id": run_id,
        "status": "ok",
        "summary_path": str(summary_path),
        "md_readouts": md_readouts,
        "fep_edges": fep_edges,
        "fep_network": fep_network,
        "control_gate": control_gate,
        "timestamp_utc": _utc_iso(),
    }
    trace_path.write_text(
        json.dumps(trace_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    metrics: dict[str, Any] = {
        "mode": "readout",
        "md_count": len(md_readouts),
        "fep_edge_count": len(fep_edges),
        "record_count": len(summary["records"]),
    }
    if fep_network is not None:
        metrics["fep_network_converged"] = fep_network["network_converged"]
        metrics["cycles_checked"] = fep_network["cycles_checked"]
        if fep_network["max_cycle_closure_abs_kcal_mol"] is not None:
            metrics["max_cycle_closure_kcal_mol"] = fep_network["max_cycle_closure_abs_kcal_mol"]
    if control_gate is not None:
        metrics["control_gate_passed"] = control_gate["passed_gate"]
        metrics["control_replicas"] = control_gate["replicas_evaluated"]

    receipt = build_bounded_receipt(
        role=ROLE,
        run_id=run_id,
        status="ok",
        summary=(
            f"PRISM readout compiled {len(summary['records'])} record(s) "
            f"(md={len(md_readouts)}, fep_edges={len(fep_edges)}) -> {summary_path.name}."
        ),
        artifacts=[
            {
                "path": str(summary_path),
                "kind": "other",
                "sha256": sha256_file(summary_path),
            }
        ],
        metrics=metrics,
        trace_path=str(trace_path),
        warnings=warnings,
    )
    write_receipt(receipt_path, receipt)
    return receipt


def _run_check_prefix(
    args: argparse.Namespace,
    build_bounded_receipt: Any,
    sha256_file: Any,
    write_receipt: Any,
) -> dict[str, Any]:
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or f"prism-prefix-{uuid.uuid4().hex[:8]}"
    trace_path = (
        Path(args.trace_path).expanduser().resolve()
        if getattr(args, "trace_path", None)
        else (output_dir / "prefix_trace.json")
    )
    receipt_path = (
        Path(args.receipt_path).expanduser().resolve()
        if getattr(args, "receipt_path", None)
        else (output_dir / "receipt.json")
    )
    certificate = evaluate_prefix_certificate(
        output_dir,
        stage=args.stage,
        max_fmax=args.max_fmax,
        max_rmsd_angstrom=args.max_rmsd_angstrom,
        min_lambda_overlap=args.min_lambda_overlap,
    )
    certificate_path = output_dir / "prefix_certificate.json"
    certificate_path.write_text(
        json.dumps(certificate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    trace_path.write_text(
        json.dumps(certificate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    failure_codes = [str(failure["code"]).lower() for failure in certificate["failures"]]
    status = "ok" if certificate["ok"] else "error"
    summary = (
        f"PRISM prefix certificate stage={certificate['stage']} passed."
        if certificate["ok"]
        else (
            f"PRISM prefix certificate stage={certificate['stage']} diverged: "
            f"{', '.join(sorted({f['code'] for f in certificate['failures']}))}."
        )
    )
    receipt = build_bounded_receipt(
        role=ROLE,
        run_id=run_id,
        status=status,
        summary=summary,
        artifacts=[
            {
                "path": str(certificate_path),
                "kind": "other",
                "sha256": sha256_file(certificate_path),
            }
        ],
        metrics={
            "stage": certificate["stage"],
            "prefix_ok": certificate["ok"],
            "failure_count": len(certificate["failures"]),
            "remediation_count": len(certificate["remediation"]),
            "em_max_force": certificate["metrics"]["em_max_force"],
            "adjacent_lambda_overlap": certificate["metrics"]["adjacent_lambda_overlap"],
        },
        trace_path=str(trace_path),
        warnings=failure_codes or [],
    )
    write_receipt(receipt_path, receipt)
    return receipt


def _run_prism_inner(args: argparse.Namespace) -> dict[str, Any]:
    """Execute PRISM preflight + GPU lease + detached job lifecycle and emit <=3072B receipt."""
    (
        summarize_rejection_codes,
        validate_cat_to_prism,
        validate_pdb_file,
        GpuLeaseError,
        GpuLeaseManager,
        JobManager,
        JobManagerError,
        build_bounded_receipt,
        sha256_file,
        write_receipt,
    ) = _load_harness()

    if args.command == "check-prefix":
        return _run_check_prefix(args, build_bounded_receipt, sha256_file, write_receipt)
    if args.command == "prepare-md":
        return _run_prepare_md(args, build_bounded_receipt, sha256_file, write_receipt)
    if args.command == "readout":
        return _run_readout(args, build_bounded_receipt, sha256_file, write_receipt)

    jobs_dir = Path(args.jobs_dir).expanduser().resolve() if args.jobs_dir else None
    job_mgr = JobManager(jobs_dir=jobs_dir)

    # Inspection subcommands: status / wait
    if args.command in {"status", "wait"}:
        run_id = args.run_id or f"prism-{args.job_id}"
        out_dir = (
            Path(args.output_dir).expanduser().resolve()
            if getattr(args, "output_dir", None)
            else job_mgr.jobs_dir / args.job_id
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        trace_path = (
            Path(args.trace_path).expanduser().resolve()
            if args.trace_path
            else (out_dir / "trace.json")
        )
        receipt_path = (
            Path(args.receipt_path).expanduser().resolve()
            if args.receipt_path
            else (out_dir / "receipt.json")
        )
        try:
            if args.command == "status":
                res = job_mgr.status(args.job_id, tail_lines=args.tail_lines)
                job = res["job"]
                jstat = job["status"]
                rstat = (
                    "ok"
                    if jstat == "succeeded"
                    else ("running" if jstat in {"starting", "running"} else "error")
                )
            else:
                res = job_mgr.wait(args.job_id, timeout_s=args.timeout, tail_lines=args.tail_lines)
                job = res["job"]
                if res.get("timed_out"):
                    rstat = "timeout"
                elif job["status"] == "succeeded":
                    rstat = "ok"
                else:
                    rstat = "error"
        except JobManagerError as exc:
            res = exc.to_dict()
            job = {}
            rstat = "error"

        guard_warnings: list[str] = []
        generation_guard: dict[str, Any] | None = None
        metadata = job.get("metadata") if isinstance(job, Mapping) else None
        if rstat == "ok" and isinstance(metadata, Mapping) and metadata.get("mode") == "generate":
            inspect_dir = Path(str(job.get("cwd") or out_dir))
            generation_guard = evaluate_silent_zero_generation(inspect_dir)
            if generation_guard["empty_generation_output"]:
                rstat = "error"
                guard_warnings.append("empty_generation_output")

        trace_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        status_metrics: dict[str, Any] = {
            "job_id": args.job_id,
            "job_status": job.get("status"),
            "exit_code": job.get("exit_code"),
            "pid": job.get("pid"),
        }
        if generation_guard is not None:
            status_metrics["generation_valid_count"] = generation_guard["valid_molecule_count"]
        receipt = build_bounded_receipt(
            role=ROLE,
            run_id=run_id,
            status=rstat,
            summary=(
                f"PRISM job {args.job_id} status={job.get('status', 'missing')} "
                f"exit_code={job.get('exit_code')}"
            ),
            artifacts=[
                {"path": job["stdout_path"], "kind": "other"}
                for _ in (0,)
                if job.get("stdout_path")
            ],
            metrics=status_metrics,
            trace_path=str(trace_path),
            warnings=(["wait_timed_out"] if res.get("timed_out") else []) + guard_warnings,
        )
        write_receipt(receipt_path, receipt)
        return receipt

    # Launch subcommands: md / fep / generate
    run_id = args.run_id or f"prism-{args.command}-{uuid.uuid4().hex[:10]}"
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = (
        Path(args.trace_path).expanduser().resolve()
        if args.trace_path
        else (output_dir / "trace.json")
    )
    receipt_path = (
        Path(args.receipt_path).expanduser().resolve()
        if args.receipt_path
        else (output_dir / "receipt.json")
    )
    preflight_path = output_dir / "preflight.json"

    warnings: list[str] = []
    artifacts: list[dict[str, Any]] = []

    # R4 Zero-Trust guard: block external force-field uploads BEFORE leasing GPUs.
    upload_guard = guard_external_forcefield_upload(args)
    if upload_guard is not None:
        trace_payload = {
            "schema": "md-pillar-trace/1",
            "role": ROLE,
            "mode": args.command,
            "run_id": run_id,
            "status": "error",
            "stage_failed": "external_forcefield_guard",
            "guard": upload_guard,
            "timestamp_utc": _utc_iso(),
        }
        trace_path.write_text(
            json.dumps(trace_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        blocked = ", ".join(upload_guard["blocked_forcefields"])
        receipt = build_bounded_receipt(
            role=ROLE,
            run_id=run_id,
            status="error",
            summary=(
                f"PRISM {args.command} blocked: {upload_guard['code']} for {blocked}; "
                "use gaff2/openff or pass --allow-external-upload (no GPU leased)."
            ),
            artifacts=artifacts,
            metrics={
                "mode": args.command,
                "guard_code": upload_guard["code"],
                "gpu_leased": False,
                "preflight_ok": False,
                "blocked_forcefield_count": len(upload_guard["blocked_forcefields"]),
            },
            trace_path=str(trace_path),
            warnings=[
                "external_forcefield_upload_blocked",
                *[ff.lower() for ff in upload_guard["blocked_forcefields"]],
            ],
        )
        write_receipt(receipt_path, receipt)
        return receipt

    # Step 1: Mandatory H/3D + receptor preflight BEFORE leasing GPUs or spawning jobs.
    preflight = _run_preflight(args, validate_cat_to_prism, validate_pdb_file)
    preflight_path.write_text(
        json.dumps(preflight, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    artifacts.append(
        {
            "path": str(preflight_path),
            "kind": "other",
            "sha256": sha256_file(preflight_path),
        }
    )

    if not preflight.get("ok"):
        codes = summarize_rejection_codes(preflight)
        trace_payload = {
            "schema": "md-pillar-trace/1",
            "role": ROLE,
            "mode": args.command,
            "run_id": run_id,
            "status": "error",
            "stage_failed": "preflight",
            "rejection_codes": codes,
            "preflight": preflight,
            "timestamp_utc": _utc_iso(),
        }
        trace_path.write_text(
            json.dumps(trace_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        preflight_metrics: dict[str, Any] = {
            "mode": args.command,
            "preflight_ok": False,
            "rejected_count": preflight.get("rejected_count", len(preflight.get("rejected", []))),
        }
        if codes:
            preflight_metrics["preflight_code"] = codes[0]
        receipt = build_bounded_receipt(
            role=ROLE,
            run_id=run_id,
            status="error",
            summary=(
                f"PRISM {args.command} blocked by H/3D preflight: "
                f"{', '.join(codes) or 'PREFLIGHT_FAILED'} (no GPU leased, no job launched)."
            ),
            artifacts=artifacts,
            metrics=preflight_metrics,
            trace_path=str(trace_path),
            warnings=[c.lower() for c in codes] or ["preflight_failed"],
        )
        write_receipt(receipt_path, receipt)
        return receipt

    # Step 2: Acquire GPU lease (supports zero-GPU dry-run mode).
    gpu_state_dir = (
        Path(args.gpu_state_dir).expanduser().resolve()
        if args.gpu_state_dir
        else (output_dir / ".gpu_leases")
    )
    gpu_mgr = GpuLeaseManager(state_dir=gpu_state_dir, pool=args.gpu_pool)
    lease_info: dict[str, Any] | None = None
    lease_id: str | None = None
    gpu_ids: list[str] = []
    dry_run_gpu = bool(args.dry_run_gpu)

    try:
        lease_res = gpu_mgr.lease(
            count=args.gpu_count,
            owner=run_id,
            dry_run=dry_run_gpu,
        )
        lease_info = lease_res["lease"]
        lease_id = lease_info["lease_id"]
        gpu_ids = list(lease_info["gpu_ids"])
        if lease_info.get("dry_run"):
            warnings.append("gpu_dry_run_mode")
    except GpuLeaseError as exc:
        trace_payload = {
            "schema": "md-pillar-trace/1",
            "role": ROLE,
            "mode": args.command,
            "run_id": run_id,
            "status": "error",
            "stage_failed": "gpu_lease",
            "gpu_error": exc.to_dict(),
            "preflight": preflight,
            "timestamp_utc": _utc_iso(),
        }
        trace_path.write_text(
            json.dumps(trace_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        receipt = build_bounded_receipt(
            role=ROLE,
            run_id=run_id,
            status="error",
            summary=f"PRISM {args.command} GPU lease failed ({exc.code}): {exc.message}",
            artifacts=artifacts,
            metrics={"mode": args.command, "preflight_ok": True, "gpu_count": args.gpu_count},
            trace_path=str(trace_path),
            warnings=[exc.code.lower()],
        )
        write_receipt(receipt_path, receipt)
        return receipt

    # Step 3: Pre-sanitize SDF titles & launch detached PRISM job via md-job.
    sanitization_reports: list[dict[str, Any]] = []
    cmd = _build_prism_command(args, output_dir, sanitization_reports=sanitization_reports)
    repaired_titles = sum(int(r.get("titles_repaired", 0)) for r in sanitization_reports)
    if repaired_titles > 0:
        warnings.append("sdf_blank_or_unsafe_title_repaired")

    job_env = {
        "CUDA_VISIBLE_DEVICES": ",".join(gpu_ids),
        "MOLDARWIN_GPU_IDS": ",".join(gpu_ids),
        "MOLDARWIN_RUN_ID": run_id,
    }
    try:
        launch_res = job_mgr.launch(
            cmd,
            cwd=output_dir,
            env=job_env,
            job_id=args.job_id or run_id,
            name=f"prism-{args.command}",
            metadata={"mode": args.command, "run_id": run_id, "gpu_ids": gpu_ids},
            gpu_lease_id=None if lease_info.get("dry_run") else lease_id,
            gpu_state_dir=None if lease_info.get("dry_run") else gpu_state_dir,
        )
        job = launch_res["job"]
    except (JobManagerError, OSError, RuntimeError, ValueError) as exc:
        if lease_id and not lease_info.get("dry_run"):
            with contextlib.suppress(GpuLeaseError, OSError):
                gpu_mgr.release(lease_id=lease_id)
        trace_payload = {
            "schema": "md-pillar-trace/1",
            "role": ROLE,
            "mode": args.command,
            "run_id": run_id,
            "status": "error",
            "stage_failed": "job_launch",
            "error": str(exc),
            "command": cmd,
            "timestamp_utc": _utc_iso(),
        }
        trace_path.write_text(
            json.dumps(trace_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        receipt = build_bounded_receipt(
            role=ROLE,
            run_id=run_id,
            status="error",
            summary=f"PRISM {args.command} job launch failed: {exc}",
            artifacts=artifacts,
            metrics={"mode": args.command, "preflight_ok": True},
            trace_path=str(trace_path),
            warnings=[*warnings, "job_launch_failed"],
        )
        write_receipt(receipt_path, receipt)
        return receipt

    # Optional wait when --wait is requested.
    wait_res: dict[str, Any] | None = None
    if args.wait:
        wait_res = job_mgr.wait(job["job_id"], timeout_s=args.wait_timeout, tail_lines=20)
        job = wait_res["job"]
        if wait_res.get("timed_out"):
            receipt_status = "timeout"
            warnings.append("wait_timed_out")
        elif job["status"] == "succeeded":
            receipt_status = "ok"
        else:
            receipt_status = "error"
    else:
        receipt_status = (
            "ok"
            if job["status"] == "succeeded"
            else ("running" if job["status"] in {"starting", "running"} else "error")
        )

    # Post-build GRO integrity guard & GROMACS 2026 hardening on synchronous md/fep completion.
    gro_validation: dict[str, Any] | None = None
    gmx2026_hardening: dict[str, Any] | None = None
    if args.command in {"md", "fep"} and args.wait and receipt_status == "ok":
        gro_validation = _validate_generated_gros(output_dir)
        if not gro_validation["valid"]:
            receipt_status = "error"
            warnings.append("corrupted_gro_coordinates")
        elif bool(getattr(args, "harden_gmx2026", False)):
            gmx2026_hardening = _apply_gmx2026_hardening(args, output_dir)

    # Two-phase build -> execute: run emitted driver ONLY if build & GRO checks succeeded.
    driver_result: dict[str, Any] | None = None
    if getattr(args, "execute_driver", False) and receipt_status == "ok":
        driver_result, receipt_status = _execute_driver(
            output_dir,
            job_env,
            getattr(args, "wait_timeout", 600.0),
            prefer_gmx2026=bool(getattr(args, "harden_gmx2026", False)),
        )
        if driver_result["status"] != "ok":
            warnings.append(str(driver_result["code"]).lower())

    # Auto-extract prism_summary.json when raw MD trajectory or FEP dhdl.xvg outputs exist.
    auto_summary_path: Path | None = None
    if args.command in {"md", "fep"} and args.wait and receipt_status == "ok":
        try:
            auto_summary_path = _auto_extract_post_run_summary(args, output_dir)
        except (ArithmeticError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            warnings.append(f"auto_readout_skipped:{type(exc).__name__.lower()}")
        if auto_summary_path is not None and auto_summary_path.is_file():
            artifacts.append(
                {
                    "path": str(auto_summary_path),
                    "kind": "other",
                    "sha256": sha256_file(auto_summary_path),
                }
            )

    # Sauron silent-zero guard: rc=0 with zero valid hydrogenated molecules is an error.
    generation_guard: dict[str, Any] | None = None
    if args.command == "generate" and receipt_status == "ok":
        generation_guard = evaluate_silent_zero_generation(output_dir)
        if generation_guard["empty_generation_output"]:
            receipt_status = "error"
            warnings.append("empty_generation_output")

    artifacts.extend(
        [
            {"path": job["stdout_path"], "kind": "other"},
            {"path": job["stderr_path"], "kind": "other"},
        ]
    )
    trace_payload = {
        "schema": "md-pillar-trace/1",
        "role": ROLE,
        "mode": args.command,
        "run_id": run_id,
        "command": cmd,
        "preflight": preflight,
        "sdf_sanitization": sanitization_reports,
        "gpu_lease": lease_info,
        "job": job,
        "wait_result": wait_res,
        "gro_validation": gro_validation,
        "gmx2026_hardening": gmx2026_hardening,
        "driver_result": driver_result,
        "prism_summary_path": str(auto_summary_path) if auto_summary_path else None,
        "generation_guard": generation_guard,
        "timestamp_utc": _utc_iso(),
    }
    trace_path.write_text(
        json.dumps(trace_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    metrics: dict[str, Any] = {
        "mode": args.command,
        "preflight_ok": True,
        "job_id": job["job_id"],
        "job_status": job["status"],
        "pid": job.get("pid"),
        "exit_code": job.get("exit_code"),
        "gpu_ids": gpu_ids,
        "detached": not args.wait,
    }
    if gro_validation is not None and gro_validation["checked_count"] > 0:
        metrics["gro_valid"] = gro_validation["valid"]
    if gmx2026_hardening is not None:
        metrics["gmx2026_hardened"] = True
    if driver_result is not None:
        metrics["driver_exit_code"] = driver_result.get("exit_code")
        metrics["driver_executed"] = driver_result.get("status") == "ok"
    if auto_summary_path is not None:
        metrics["prism_summary_extracted"] = True
    if generation_guard is not None:
        metrics["generation_valid_count"] = generation_guard["valid_molecule_count"]
    receipt = build_bounded_receipt(
        role=ROLE,
        run_id=run_id,
        status=receipt_status,
        summary=(
            f"PRISM {args.command} job '{job['job_id']}' status={job['status']} "
            f"(pid={job.get('pid')}, gpus={','.join(gpu_ids) or 'dry-run'})."
        ),
        artifacts=artifacts,
        metrics=metrics,
        trace_path=str(trace_path),
        warnings=warnings,
    )
    write_receipt(receipt_path, receipt)
    return receipt


def run_prism(args: argparse.Namespace) -> dict[str, Any]:
    """Execute PRISM runner and optionally auto-commit bounded receipt and artifacts to WorkspaceLedger."""
    receipt = _run_prism_inner(args)
    _commit_receipt_to_ledger(receipt, getattr(args, "ledger_dir", None))
    return receipt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prism-runner",
        description="Thin PRISM pillar wrapper: cat_to_prism H/3D preflight + md-gpu + md-job -> <=3072B receipt.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    default_ledger = (
        Path(os.environ[ENV_MOLDARWIN_LEDGER_DIR])
        if os.environ.get(ENV_MOLDARWIN_LEDGER_DIR, "").strip()
        else None
    )

    def _add_launch_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--output-dir", type=Path, required=True)
        p.add_argument("--run-id")
        p.add_argument("--job-id")
        p.add_argument("--jobs-dir", type=Path)
        p.add_argument("--gpu-count", type=int, default=1)
        p.add_argument("--gpu-pool")
        p.add_argument("--gpu-state-dir", type=Path)
        p.add_argument("--dry-run-gpu", action="store_true")
        p.add_argument("--wait", action="store_true", help="Wait for detached job completion")
        p.add_argument("--wait-timeout", type=float, default=600.0)
        p.add_argument(
            "--execute-driver",
            action="store_true",
            help="After build, execute the emitted run_md_gmx2026.sh/localrun.sh/run_fep.sh driver",
        )
        p.add_argument(
            "--harden-gmx2026",
            action="store_true",
            help="Patch generated PRISM MD/FEP outputs for GROMACS 2026 live-GPU compatibility",
        )
        p.add_argument(
            "--prod-ns",
            type=float,
            default=None,
            help="Optional finite production duration (ns) applied during --harden-gmx2026",
        )
        p.add_argument("--ligand-resname", default="LIG")
        p.add_argument("--gmx-bin", default="gmx")
        p.add_argument(
            "--local-only",
            action="store_true",
            help="Zero-trust local-only mode: block external force-field uploads",
        )
        p.add_argument(
            "--allow-external-upload",
            action="store_true",
            help="Explicitly allow R4 external force-field web-server uploads",
        )
        p.add_argument("--cli-bin", help="Override prism executable (default: PRISM_BIN or 'prism')")
        p.add_argument("--trace-path", type=Path)
        p.add_argument("--receipt-path", type=Path)
        p.add_argument(
            "--ledger-dir",
            type=Path,
            default=default_ledger,
            help="Optional WorkspaceLedger directory (defaults to MOLDARWIN_LEDGER_DIR if set)",
        )
        p.add_argument("--extra-arg", action="append", default=[])
        p.add_argument("--json", action="store_true", dest="json_output")

    md_p = sub.add_parser("md", help="Validate H/3D inputs and launch detached PRISM MD job")
    md_p.add_argument("--protein", type=Path, required=True)
    md_p.add_argument("--ligand", type=Path, action="append", default=[])
    md_p.add_argument("--handoff", type=Path, help="Optional md_system_input/v1 JSON handoff")
    md_p.add_argument("--config", type=Path)
    md_p.add_argument("--parent-id", help="Optional candidate parent_id for auto-extracted summary")
    md_p.add_argument("--ligand-ff", default="gaff2")
    md_p.add_argument("--forcefield", default="amber14sb")
    _add_launch_common(md_p)

    fep_p = sub.add_parser("fep", help="Validate H/3D inputs and launch detached PRISM FEP job")
    fep_p.add_argument("--protein", type=Path)
    fep_p.add_argument("--ligand", type=Path, action="append", default=[])
    fep_p.add_argument("--reference", type=Path, help="Reference ligand file for FEP")
    fep_p.add_argument("--mutant", type=Path, help="Mutant ligand file for FEP")
    fep_p.add_argument("--handoff", type=Path, help="Optional md_system_input/v1 JSON handoff")
    fep_p.add_argument("--config", type=Path)
    fep_p.add_argument("--fep-config", type=Path)
    fep_p.add_argument("--lambda-windows", type=int, default=None)
    fep_p.add_argument("--distance-cutoff", type=float, default=None)
    fep_p.add_argument("--charge-strategy", choices=["ref", "mut", "mean"], default=None)
    fep_p.add_argument("--fep-analyze", action="store_true", help="Invoke prism --fep-analyze")
    fep_p.add_argument("--from-id", help="Optional reference ligand ID for auto-extracted summary")
    fep_p.add_argument("--to-id", help="Optional mutant ligand ID for auto-extracted summary")
    fep_p.add_argument("--ligand-ff", default="gaff2")
    fep_p.add_argument("--forcefield", default="amber14sb")
    _add_launch_common(fep_p)

    gen_p = sub.add_parser(
        "generate", help="Validate receptor/reference and launch detached PRISM generation job"
    )
    gen_p.add_argument("--model", action="append", required=True)
    gen_p.add_argument("--protein", type=Path, required=True)
    gen_p.add_argument("--pocket", type=Path, required=True)
    gen_p.add_argument("--reference-ligand", type=Path)
    gen_p.add_argument("--num-samples", type=int, default=100)
    gen_p.add_argument("--seed", type=int, default=0)
    _add_launch_common(gen_p)

    prep_p = sub.add_parser(
        "prepare-md",
        help="Export verified hydrogenated 3D ligands from a finished PRISM generation run",
    )
    prep_p.add_argument("run_dir", type=Path)
    prep_p.add_argument("--output-dir", type=Path, required=True)
    prep_p.add_argument("--model", action="append", default=[])
    prep_p.add_argument("--only-pass", action="store_true")
    prep_p.add_argument("--limit", type=int, default=None)
    prep_p.add_argument("--overwrite", action="store_true")
    prep_p.add_argument("--timeout", type=float, default=120.0)
    prep_p.add_argument("--run-id")
    prep_p.add_argument("--cli-bin", help="Override prism executable (default: PRISM_BIN or 'prism')")
    prep_p.add_argument("--trace-path", type=Path)
    prep_p.add_argument("--receipt-path", type=Path)
    prep_p.add_argument(
        "--ledger-dir",
        type=Path,
        default=default_ledger,
        help="Optional WorkspaceLedger directory (defaults to MOLDARWIN_LEDGER_DIR if set)",
    )
    prep_p.add_argument("--extra-arg", action="append", default=[])
    prep_p.add_argument("--json", action="store_true", dest="json_output")

    readout_p = sub.add_parser(
        "readout",
        help="Extract raw GROMACS MD/FEP trajectory & dhdl.xvg readouts into prism_summary.json",
    )
    readout_p.add_argument("--md-dir", action="append", default=[])
    readout_p.add_argument("--parent-id", action="append", default=[])
    readout_p.add_argument("--fep-dir", action="append", default=[])
    readout_p.add_argument("--from-id", action="append", default=[])
    readout_p.add_argument("--to-id", action="append", default=[])
    readout_p.add_argument("--control-dir", type=Path, action="append", default=[])
    readout_p.add_argument("--anchor-ligand", default=None)
    readout_p.add_argument("--ligand-resname", default="LIG")
    readout_p.add_argument("--temp-k", type=float, default=310.0)
    readout_p.add_argument("--discard-fraction", type=float, default=0.2)
    readout_p.add_argument("--gmx-bin", default="gmx")
    readout_p.add_argument("--output-dir", type=Path, required=True)
    readout_p.add_argument("--summary-out", type=Path, default=None)
    readout_p.add_argument("--run-id")
    readout_p.add_argument("--trace-path", type=Path)
    readout_p.add_argument("--receipt-path", type=Path)
    readout_p.add_argument(
        "--ledger-dir",
        type=Path,
        default=default_ledger,
        help="Optional WorkspaceLedger directory (defaults to MOLDARWIN_LEDGER_DIR if set)",
    )
    readout_p.add_argument("--json", action="store_true", dest="json_output")

    prefix_p = sub.add_parser(
        "check-prefix",
        help="Evaluate a speculative prefix certificate (EM/NVT/NPT/FEP) in an output dir",
    )
    prefix_p.add_argument("--output-dir", type=Path, required=True)
    prefix_p.add_argument("--stage", default="all", choices=sorted(_PREFIX_STAGES))
    prefix_p.add_argument("--max-fmax", type=float, default=1000.0)
    prefix_p.add_argument("--max-rmsd-angstrom", type=float, default=3.0)
    prefix_p.add_argument("--min-lambda-overlap", type=float, default=0.03)
    prefix_p.add_argument("--run-id")
    prefix_p.add_argument("--trace-path", type=Path)
    prefix_p.add_argument("--receipt-path", type=Path)
    prefix_p.add_argument(
        "--ledger-dir",
        type=Path,
        default=default_ledger,
        help="Optional WorkspaceLedger directory (defaults to MOLDARWIN_LEDGER_DIR if set)",
    )
    prefix_p.add_argument("--json", action="store_true", dest="json_output")

    for cmd_name in ("status", "wait"):
        p = sub.add_parser(cmd_name, help=f"Check or wait on a detached PRISM job ({cmd_name})")
        p.add_argument("job_id")
        p.add_argument("--jobs-dir", type=Path)
        p.add_argument("--output-dir", type=Path)
        p.add_argument("--run-id")
        p.add_argument("--tail-lines", type=int, default=20)
        if cmd_name == "wait":
            p.add_argument("--timeout", type=float, default=600.0)
        p.add_argument("--trace-path", type=Path)
        p.add_argument("--receipt-path", type=Path)
        p.add_argument(
            "--ledger-dir",
            type=Path,
            default=default_ledger,
            help="Optional WorkspaceLedger directory (defaults to MOLDARWIN_LEDGER_DIR if set)",
        )
        p.add_argument("--json", action="store_true", dest="json_output")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    receipt = run_prism(args)
    print(
        json.dumps(
            receipt,
            ensure_ascii=False,
            indent=2 if getattr(args, "json_output", False) else None,
            sort_keys=True,
        )
    )
    return 0 if receipt["status"] in {"ok", "running"} else 1


if __name__ == "__main__":
    sys.exit(main())
