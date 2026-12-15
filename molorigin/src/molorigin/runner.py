"""Run MolOrigin with bounded retries, a local probe and compact MolDarwin receipts."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROLE = "molorigin"
ENV_MOLORIGIN_BIN = "MOLORIGIN_BIN"
ENV_MOLORIGIN_MAX_REQUESTS = "MOLORIGIN_MAX_REQUESTS"
ENV_MOLORIGIN_HOME = "MOLORIGIN_HOME"
ENV_MOLDARWIN_LEDGER_DIR = "MOLDARWIN_LEDGER_DIR"
DEFAULT_PROBE_MAX_AGE_DAYS = 30.0
_NON_RETRYABLE_EXIT_CODES = frozenset({2, 126, 127})

_RATE_LIMIT_RE = re.compile(
    r"(?:\b429\b|rate[_\s-]?limit|too\s+many\s+requests|retry-after|quota\s+exceeded)",
    re.IGNORECASE,
)
_RETRY_AFTER_RE = re.compile(r"retry[-_\s]?after[:=\s]+(\d+(?:\.\d+)?)", re.IGNORECASE)
_TRANSIENT_5XX_RE = re.compile(
    r"(?:\b50[0234]\b|service\s+unavailable|bad\s+gateway|gateway\s+timeout|"
    r"temporarily\s+unavailable|connection\s+reset|connection\s+refused|"
    r"temporary\s+failure|timed\s+out)",
    re.IGNORECASE,
)
_NON_RETRYABLE_CONFIG_RE = re.compile(
    r"(?:invalid_arguments|invalid_parameters|invalid_input|missing_dependency|"
    r"config(?:uration)?\s+error|validation\s+error|schema\s+error|"
    r"unauthorized|forbidden|\b40[0134]\b|no\s+such\s+file|permission\s+denied)",
    re.IGNORECASE,
)
_GAP_STATUSES = frozenset(
    {"failed", "error", "skipped", "rate_limited", "timeout", "unavailable", "disabled", "partial"}
)


def _load_harness_dispatch() -> tuple[Any, Any, Any]:
    try:
        from md_harness.dispatch.subagent_runner import (
            build_bounded_receipt,
            sha256_file,
            write_receipt,
        )
    except ImportError:
        harness_src = Path(__file__).resolve().parents[3] / "moldarwin" / "src"
        if str(harness_src) not in sys.path:
            sys.path.insert(0, str(harness_src))
        from md_harness.dispatch.subagent_runner import (
            build_bounded_receipt,
            sha256_file,
            write_receipt,
        )
    return build_bounded_receipt, sha256_file, write_receipt


def _load_harness_ledger() -> tuple[Any, Any, Any]:
    try:
        from md_harness.ledger.models import ARTIFACT_KINDS
        from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir
    except ImportError:
        harness_src = Path(__file__).resolve().parents[3] / "moldarwin" / "src"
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

    existing_paths = {str(Path(a.path).resolve()) for a in ledger.list_artifacts(producer=ROLE)}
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


def _utc_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts, tz=UTC) if ts is not None else datetime.now(UTC)
    return dt.isoformat().replace("+00:00", "Z")


def _parse_iso_ts(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _try_parse_json(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        return None
    return None


def _collect_known_artifacts(output_dir: Path, sha256_file_fn: Any) -> list[dict[str, Any]]:
    candidates = [
        ("dossier.json", "other"),
        ("run.json", "other"),
        ("manifest.json", "other"),
        ("results.json", "other"),
        ("inventory.json", "other"),
        ("probe.json", "other"),
        ("conformers/index.json", "other"),
        ("af3/index.json", "other"),
        ("tables/compounds.xlsx", "other"),
        ("tables/sourcing.xlsx", "other"),
        ("tables/structures.csv", "other"),
        ("tables/ligands.tsv", "other"),
        ("tables/ligands.csv", "other"),
        ("input/shortlist.sdf", "sdf"),
    ]
    found: list[dict[str, Any]] = []
    for rel, kind in candidates:
        path = output_dir / rel
        if path.is_file():
            found.append(
                {
                    "path": str(path.resolve()),
                    "kind": kind,
                    "sha256": sha256_file_fn(path),
                }
            )
    return found


def classify_attempt_failure(
    *,
    exit_code: int | None,
    stdout: str,
    stderr: str,
    parsed: Mapping[str, Any] | None,
    timed_out: bool,
    spawn_error: str | None,
) -> dict[str, Any]:
    """Distinguish transient failures from configuration errors."""
    if spawn_error is not None:
        return {
            "error_class": "spawn_error",
            "retryable": False,
            "rate_limited": False,
            "retry_after_s": None,
        }

    combined = f"{stderr}\n{stdout}"
    parsed_err = ""
    if isinstance(parsed, Mapping):
        for key in ("error", "error_code", "code", "message", "detail"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                parsed_err += f" {val}"
    haystack = f"{combined}\n{parsed_err}"

    if _RATE_LIMIT_RE.search(haystack):
        retry_after: float | None = None
        m = _RETRY_AFTER_RE.search(haystack)
        if m:
            try:
                retry_after = max(0.0, float(m.group(1)))
            except ValueError:
                retry_after = None
        return {
            "error_class": "rate_limit_429",
            "retryable": True,
            "rate_limited": True,
            "retry_after_s": retry_after,
        }

    if _NON_RETRYABLE_CONFIG_RE.search(haystack):
        return {
            "error_class": "config_error",
            "retryable": False,
            "rate_limited": False,
            "retry_after_s": None,
        }

    if exit_code in _NON_RETRYABLE_EXIT_CODES:
        return {
            "error_class": "config_error",
            "retryable": False,
            "rate_limited": False,
            "retry_after_s": None,
        }

    if timed_out:
        return {
            "error_class": "timeout",
            "retryable": True,
            "rate_limited": False,
            "retry_after_s": None,
        }

    if _TRANSIENT_5XX_RE.search(haystack):
        return {
            "error_class": "transient_5xx",
            "retryable": True,
            "rate_limited": False,
            "retry_after_s": None,
        }

    return {
        "error_class": "transient_error",
        "retryable": True,
        "rate_limited": False,
        "retry_after_s": None,
    }


def compute_exponential_backoff(
    base_backoff_s: float,
    attempt: int,
    *,
    rate_limited: bool = False,
) -> float:
    """Compute exponential backoff delay (doubling every attempt, extra factor on HTTP 429)."""
    if base_backoff_s <= 0:
        return 0.0
    exponent = attempt if rate_limited else max(0, attempt - 1)
    return round(base_backoff_s * (2**exponent), 6)


def _inspect_file_snapshot(
    path: Path,
    *,
    sha256_file_fn: Any,
    max_age_days: float | None,
    now_ts: float,
) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        return {
            "path": str(resolved),
            "exists": False,
            "missing": True,
            "sha256": None,
            "bytes": 0,
            "mtime_utc": None,
            "age_days": None,
            "stale": False,
        }
    st = resolved.stat()
    mtime_ts = st.st_mtime
    age_days = max(0.0, (now_ts - mtime_ts) / 86400.0)

    # For small JSON snapshots/manifests, also inspect embedded creation timestamps.
    if resolved.suffix.lower() == ".json" and st.st_size <= 2 * 1024 * 1024:
        try:
            payload = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, Mapping):
            for key in ("snapshot_utc", "collected_utc", "created_utc", "timestamp_utc"):
                embedded_ts = _parse_iso_ts(payload.get(key))
                if embedded_ts is not None:
                    age_days = max(age_days, max(0.0, (now_ts - embedded_ts) / 86400.0))

    age_rounded = round(age_days, 4)
    stale = bool(max_age_days is not None and age_days > max_age_days)
    return {
        "path": str(resolved),
        "exists": True,
        "missing": False,
        "sha256": sha256_file_fn(resolved),
        "bytes": st.st_size,
        "mtime_utc": _utc_iso(mtime_ts),
        "age_days": age_rounded,
        "stale": stale,
    }


def audit_snapshot_ages(
    paths: Sequence[Path],
    *,
    sha256_file_fn: Any,
    max_age_days: float | None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Audit file mtime/SHA-256 and MemStrata snapshot staleness across catalog/bundle artifacts."""
    ts_now = time.time() if now_ts is None else now_ts
    seen: set[Path] = set()
    entries: list[dict[str, Any]] = []
    for p in paths:
        resolved = p.expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        entries.append(
            _inspect_file_snapshot(
                resolved,
                sha256_file_fn=sha256_file_fn,
                max_age_days=max_age_days,
                now_ts=ts_now,
            )
        )

    ages = [e["age_days"] for e in entries if isinstance(e.get("age_days"), (int, float))]
    stale_files = [e["path"] for e in entries if e.get("stale")]
    missing_files = [e["path"] for e in entries if e.get("missing")]
    return {
        "checked_count": len(entries),
        "max_age_days_limit": max_age_days,
        "oldest_age_days": round(max(ages), 4) if ages else None,
        "snapshot_stale": len(stale_files) > 0,
        "stale_files": stale_files,
        "missing_files": missing_files,
        "files": entries,
    }


def _collect_gaps_from_payload(
    payload: Mapping[str, Any],
    gaps: list[dict[str, Any]],
) -> None:
    raw_gaps = payload.get("coverage_gaps")
    if isinstance(raw_gaps, list):
        for item in raw_gaps:
            if isinstance(item, Mapping):
                gaps.append(
                    {
                        "source": str(item.get("source") or item.get("provider") or "unknown"),
                        "reason": str(item.get("reason") or item.get("status") or "gap"),
                        "detail": str(item.get("detail") or item.get("message") or ""),
                        "retryable": bool(item.get("retryable", False)),
                    }
                )
            elif isinstance(item, str) and item.strip():
                gaps.append(
                    {
                        "source": item.strip(),
                        "reason": "reported_gap",
                        "detail": "",
                        "retryable": False,
                    }
                )

    for key, default_reason in (
        ("failed_sources", "source_failed"),
        ("skipped_sources", "source_skipped"),
        ("missing_sources", "source_missing"),
        ("unavailable_sources", "source_unavailable"),
    ):
        val = payload.get(key)
        if isinstance(val, list):
            for entry in val:
                if isinstance(entry, Mapping):
                    gaps.append(
                        {
                            "source": str(entry.get("source") or entry.get("name") or "unknown"),
                            "reason": str(entry.get("reason") or default_reason),
                            "detail": str(entry.get("detail") or entry.get("error") or ""),
                            "retryable": bool(
                                entry.get("retryable", default_reason == "source_failed")
                            ),
                        }
                    )
                elif isinstance(entry, str) and entry.strip():
                    gaps.append(
                        {
                            "source": entry.strip(),
                            "reason": default_reason,
                            "detail": "",
                            "retryable": default_reason == "source_failed",
                        }
                    )
        elif isinstance(val, Mapping):
            for src_name, detail in val.items():
                gaps.append(
                    {
                        "source": str(src_name),
                        "reason": default_reason,
                        "detail": str(detail or ""),
                        "retryable": default_reason == "source_failed",
                    }
                )

    sources_obj = payload.get("sources")
    if isinstance(sources_obj, Mapping):
        for src_name, info in sources_obj.items():
            if isinstance(info, Mapping):
                st = str(info.get("status") or "").strip().lower()
                if st in _GAP_STATUSES:
                    gaps.append(
                        {
                            "source": str(src_name),
                            "reason": st,
                            "detail": str(info.get("error") or info.get("reason") or ""),
                            "retryable": st in {"failed", "rate_limited", "timeout", "unavailable"},
                        }
                    )
    elif isinstance(sources_obj, list):
        for info in sources_obj:
            if isinstance(info, Mapping):
                st = str(info.get("status") or "").strip().lower()
                if st in _GAP_STATUSES:
                    gaps.append(
                        {
                            "source": str(info.get("source") or info.get("name") or "unknown"),
                            "reason": st,
                            "detail": str(info.get("error") or info.get("reason") or ""),
                            "retryable": st in {"failed", "rate_limited", "timeout", "unavailable"},
                        }
                    )


def _extract_coverage_gaps(
    *,
    args: argparse.Namespace,
    output_dir: Path,
    attempts: Sequence[Mapping[str, Any]],
    last_parsed: Mapping[str, Any] | None,
    final_status: str,
) -> list[dict[str, Any]]:
    raw_gaps: list[dict[str, Any]] = []

    if getattr(args, "no_purchasing", False):
        raw_gaps.append(
            {
                "source": "purchasing",
                "reason": "skipped_by_flag",
                "detail": "--no-purchasing requested",
                "retryable": False,
            }
        )
    if getattr(args, "no_unichem", False):
        raw_gaps.append(
            {
                "source": "unichem",
                "reason": "skipped_by_flag",
                "detail": "--no-unichem requested",
                "retryable": False,
            }
        )

    if isinstance(last_parsed, Mapping):
        _collect_gaps_from_payload(last_parsed, raw_gaps)

    for rel in ("dossier.json", "results.json", "run.json", "manifest.json"):
        candidate = output_dir / rel
        if candidate.is_file():
            try:
                loaded = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                loaded = None
            if isinstance(loaded, Mapping):
                _collect_gaps_from_payload(loaded, raw_gaps)

    if final_status != "ok" and not raw_gaps and attempts:
        last_att = attempts[-1]
        raw_gaps.append(
            {
                "source": f"molorigin:{args.command}",
                "reason": str(last_att.get("error_class") or final_status),
                "detail": str(last_att.get("stderr") or last_att.get("spawn_error") or "").strip()[
                    :160
                ],
                "retryable": bool(last_att.get("retryable", False)),
            }
        )

    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for gap in raw_gaps:
        key = (gap["source"], gap["reason"])
        if key not in dedup:
            dedup[key] = gap
    return [dedup[k] for k in sorted(dedup)]


def build_molorigin_command(
    *,
    cli_bin: str,
    action: str,
    args: argparse.Namespace,
    output_dir: Path,
    attempt: int,
) -> list[str]:
    """Construct the exact molorigin CLI argv for a given attempt."""
    cmd = shlex.split(cli_bin)
    if getattr(args, "home", None):
        cmd.extend(["--home", str(args.home)])
    if getattr(args, "no_cache", False):
        cmd.append("--no-cache")

    if action == "collect":
        cmd.append("collect")
        if args.config is not None:
            cmd.extend(["--config", str(Path(args.config).expanduser().resolve())])
        else:
            cmd.extend(args.targets)
        if args.mode:
            cmd.extend(["--mode", args.mode])
        if args.taxon is not None:
            cmd.extend(["--taxon", str(args.taxon)])
        if args.until:
            cmd.extend(["--until", args.until])
        if args.max_pages is not None:
            cmd.extend(["--max-pages", str(args.max_pages)])
        if args.max_details is not None:
            cmd.extend(["--max-details", str(args.max_details)])
        cmd.extend(["--output-dir", str(output_dir)])
    elif action == "bundle":
        cmd.extend(
            [
                "bundle",
                str(Path(args.dossier).expanduser().resolve()),
                str(Path(args.curation).expanduser().resolve()),
                "--output-dir",
                str(output_dir),
            ]
        )
        if args.no_purchasing:
            cmd.append("--no-purchasing")
        if args.max_purchase_queries is not None:
            cmd.extend(["--max-purchase-queries", str(args.max_purchase_queries)])
        if args.max_structures is not None:
            cmd.extend(["--max-structures", str(args.max_structures)])
        if args.max_total_bytes is not None:
            cmd.extend(["--max-total-bytes", str(args.max_total_bytes)])
    elif action == "source-sdf":
        cmd.extend(
            [
                "source-sdf",
                str(Path(args.input_sdf).expanduser().resolve()),
                "--output-dir",
                str(output_dir),
                "--max-mcule-queries",
                str(args.max_mcule_queries),
                "--workers",
                str(args.workers),
            ]
        )
        for cat in args.local_catalog:
            cmd.extend(["--local-catalog", cat])
        if args.no_unichem:
            cmd.append("--no-unichem")
        # Resume automatically on retry attempts (or if explicitly requested).
        if args.resume or attempt > 1:
            cmd.append("--resume")
        if args.retry_errors or attempt > 1:
            cmd.append("--retry-errors")
    elif action == "ligand-table":
        cmd.extend(
            [
                "ligand-table",
                str(Path(args.dossier).expanduser().resolve()),
                "--output-dir",
                str(output_dir),
            ]
        )
        if args.sourcing is not None:
            cmd.extend(["--sourcing", str(Path(args.sourcing).expanduser().resolve())])
        if args.highlights is not None:
            cmd.extend(["--highlights", str(Path(args.highlights).expanduser().resolve())])
        if args.conformers is not None:
            cmd.extend(["--conformers", str(Path(args.conformers).expanduser().resolve())])
    elif action == "inventory-3d":
        cmd.extend(
            [
                "inventory-3d",
                str(Path(args.inventory).expanduser().resolve()),
                "--output-dir",
                str(output_dir),
                "--workers",
                str(args.workers),
            ]
        )
    elif action == "af3-import":
        cmd.extend(
            [
                "af3-import",
                str(Path(args.archive).expanduser().resolve()),
                "--output-dir",
                str(output_dir),
            ]
        )
    else:
        raise ValueError(f"Unsupported molorigin action: {action!r}")

    for extra in getattr(args, "extra_arg", []) or []:
        cmd.append(extra)
    return cmd


def _run_probe(
    args: argparse.Namespace,
    *,
    run_id: str,
    output_dir: Path,
    trace_path: Path,
    receipt_path: Path,
    cli_bin: str,
    build_bounded_receipt: Any,
    sha256_file: Any,
    write_receipt: Any,
) -> dict[str, Any]:
    """Check CLI health, local catalog ages and digests, and cache status."""
    started = time.monotonic()
    start_utc = _utc_iso()
    now_ts = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    max_age_days = (
        float(args.max_snapshot_age_days)
        if getattr(args, "max_snapshot_age_days", None) is not None
        else DEFAULT_PROBE_MAX_AGE_DAYS
    )
    timeout_s = min(max(0.1, float(args.timeout)), 30.0)
    warnings: list[str] = []
    coverage_gaps: list[dict[str, Any]] = []

    # 1. CLI binary health check (strictly local --help, never hits remote endpoints).
    tokens = shlex.split(cli_bin)
    exe = tokens[0] if tokens else ""
    resolved_exe = (
        str(Path(exe).expanduser().resolve())
        if exe and Path(exe).expanduser().is_file()
        else (shutil.which(exe) if exe else None)
    )
    cli_exit_code: int | None = None
    cli_stderr = ""
    cli_healthy = False
    if resolved_exe is not None:
        try:
            proc = subprocess.run(
                [*tokens, "--help"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            cli_exit_code = proc.returncode
            cli_stderr = proc.stderr[:240]
            cli_healthy = proc.returncode == 0
        except (OSError, subprocess.TimeoutExpired) as exc:
            cli_exit_code = 124 if isinstance(exc, subprocess.TimeoutExpired) else 127
            cli_stderr = str(exc)
            cli_healthy = False
    else:
        cli_exit_code = 127
        cli_stderr = f"Executable not found: {exe}"
        coverage_gaps.append(
            {
                "source": "molorigin_cli",
                "reason": "cli_not_found",
                "detail": cli_stderr,
                "retryable": False,
            }
        )

    if not cli_healthy:
        warnings.append("cli_unhealthy")

    # 2. Local catalog files mtime/SHA-256 & staleness audit.
    explicit_catalogs = [Path(c) for c in (getattr(args, "local_catalog", None) or [])]
    home_raw = getattr(args, "home", None) or os.environ.get(ENV_MOLORIGIN_HOME)
    home_dir = Path(str(home_raw)).expanduser().resolve() if home_raw else None

    discovered_catalogs: list[Path] = list(explicit_catalogs)
    if home_dir is not None and home_dir.is_dir():
        for sub_name in ("local_catalogs", "catalogs"):
            cat_dir = home_dir / sub_name
            if cat_dir.is_dir():
                for item in sorted(cat_dir.iterdir()):
                    if item.is_file():
                        discovered_catalogs.append(item)

    catalog_audit = audit_snapshot_ages(
        discovered_catalogs,
        sha256_file_fn=sha256_file,
        max_age_days=max_age_days,
        now_ts=now_ts,
    )
    for entry in catalog_audit["files"]:
        if entry["missing"]:
            cat_name = Path(entry["path"]).name
            coverage_gaps.append(
                {
                    "source": f"local_catalog:{cat_name}",
                    "reason": "missing_file",
                    "detail": entry["path"],
                    "retryable": False,
                }
            )
            warnings.append(f"coverage_gap:local_catalog:{cat_name}:missing_file")

    # 3. Cache directory status (pure filesystem inspection, zero network).
    cache_root = home_dir if home_dir is not None else (Path.cwd() / ".molorigin").resolve()
    cache_dir = cache_root / "cache" if (cache_root / "cache").is_dir() else cache_root
    cache_exists = cache_dir.is_dir()
    cache_files = 0
    cache_bytes = 0
    cache_oldest_age: float | None = None
    cache_newest_age: float | None = None
    if cache_exists:
        for item in cache_dir.rglob("*"):
            if item.is_file():
                try:
                    st = item.stat()
                except OSError:
                    continue
                cache_files += 1
                cache_bytes += st.st_size
                age_d = max(0.0, (now_ts - st.st_mtime) / 86400.0)
                cache_oldest_age = (
                    age_d if cache_oldest_age is None else max(cache_oldest_age, age_d)
                )
                cache_newest_age = (
                    age_d if cache_newest_age is None else min(cache_newest_age, age_d)
                )
                if cache_files >= 5000:
                    break
    cache_stale = bool(cache_oldest_age is not None and cache_oldest_age > max_age_days)

    snapshot_stale = bool(catalog_audit["snapshot_stale"] or cache_stale)
    if snapshot_stale:
        warnings.append("snapshot_stale")

    if not cli_healthy:
        status = "error"
    elif catalog_audit["missing_files"]:
        status = "partial"
    else:
        status = "ok"

    duration_s = round(time.monotonic() - started, 4)
    probe_payload = {
        "schema": "md-molorigin-probe/1",
        "cli": {
            "cli_bin": cli_bin,
            "resolved_executable": resolved_exe,
            "healthy": cli_healthy,
            "exit_code": cli_exit_code,
            "stderr": cli_stderr,
            "remote_endpoints_contacted": False,
        },
        "local_catalogs": catalog_audit,
        "cache": {
            "path": str(cache_dir),
            "exists": cache_exists,
            "file_count": cache_files,
            "total_bytes": cache_bytes,
            "oldest_age_days": round(cache_oldest_age, 4) if cache_oldest_age is not None else None,
            "newest_age_days": round(cache_newest_age, 4) if cache_newest_age is not None else None,
            "stale": cache_stale,
        },
        "max_age_days": max_age_days,
        "snapshot_stale": snapshot_stale,
        "coverage_gaps": coverage_gaps,
        "timestamp_utc": _utc_iso(),
    }
    probe_path = output_dir / "probe.json"
    probe_path.write_text(
        json.dumps(probe_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    trace_payload = {
        "schema": "md-pillar-trace/1",
        "role": ROLE,
        "action": "probe",
        "run_id": run_id,
        "output_dir": str(output_dir),
        "start_utc": start_utc,
        "end_utc": _utc_iso(),
        "duration_s": duration_s,
        "status": status,
        "probe": probe_payload,
        "coverage_gaps": coverage_gaps,
    }
    trace_path.write_text(
        json.dumps(trace_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    artifacts = [
        {"path": str(probe_path.resolve()), "kind": "other", "sha256": sha256_file(probe_path)}
    ]
    metrics: dict[str, Any] = {
        "action": "probe",
        "cli_healthy": cli_healthy,
        "catalogs_checked": catalog_audit["checked_count"],
        "catalogs_missing": len(catalog_audit["missing_files"]),
        "cache_exists": cache_exists,
        "cache_file_count": cache_files,
        "snapshot_stale": snapshot_stale,
        "coverage_gap_count": len(coverage_gaps),
        "duration_s": duration_s,
        "exit_code": 0 if status == "ok" else 1,
    }
    if catalog_audit["oldest_age_days"] is not None:
        metrics["snapshot_age_days"] = catalog_audit["oldest_age_days"]

    summary = (
        f"molorigin probe {status}: cli_healthy={cli_healthy}, "
        f"catalogs={catalog_audit['checked_count']} "
        f"(missing={len(catalog_audit['missing_files'])}), "
        f"snapshot_stale={snapshot_stale}."
    )
    receipt = build_bounded_receipt(
        role=ROLE,
        run_id=run_id,
        status=status,
        summary=summary,
        artifacts=artifacts,
        metrics=metrics,
        trace_path=str(trace_path),
        warnings=sorted(set(warnings)),
    )
    write_receipt(receipt_path, receipt)
    return receipt


def _collect_snapshot_audit_paths(args: argparse.Namespace, output_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for attr in (
        "dossier",
        "curation",
        "inventory",
        "input_sdf",
        "sourcing",
        "conformers",
        "archive",
    ):
        val = getattr(args, attr, None)
        if val is not None:
            paths.append(Path(val))
    for cat in getattr(args, "local_catalog", None) or []:
        paths.append(Path(cat))
    for rel in ("dossier.json", "manifest.json", "run.json", "results.json"):
        p = output_dir / rel
        if p.is_file():
            paths.append(p)
    return paths


def _run_molorigin_inner(args: argparse.Namespace) -> dict[str, Any]:
    """Invoke the CLI with bounded retries and collect a receipt."""
    build_bounded_receipt, sha256_file, write_receipt = _load_harness_dispatch()
    run_id = args.run_id or f"molorigin-{uuid.uuid4().hex[:10]}"
    output_dir = Path(args.output_dir).expanduser().resolve()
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
    cli_bin = args.cli_bin or os.environ.get(ENV_MOLORIGIN_BIN) or "molorigin"

    if args.command == "probe":
        return _run_probe(
            args,
            run_id=run_id,
            output_dir=output_dir,
            trace_path=trace_path,
            receipt_path=receipt_path,
            cli_bin=cli_bin,
            build_bounded_receipt=build_bounded_receipt,
            sha256_file=sha256_file,
            write_receipt=write_receipt,
        )

    max_retries = max(0, int(args.max_retries))
    backoff_s = max(0.0, float(args.retry_backoff_s))
    timeout_s = max(0.1, float(args.timeout))

    # Resolve HTTP request budget (--max-requests overrides MOLORIGIN_MAX_REQUESTS env).
    max_requests: int | None = getattr(args, "max_requests", None)
    if max_requests is None and os.environ.get(ENV_MOLORIGIN_MAX_REQUESTS):
        try:
            max_requests = int(os.environ[ENV_MOLORIGIN_MAX_REQUESTS])
        except ValueError:
            max_requests = -1
    if max_requests is not None and max_requests <= 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_payload = {
            "schema": "md-pillar-trace/1",
            "role": ROLE,
            "action": args.command,
            "run_id": run_id,
            "status": "error",
            "error_code": "INVALID_MAX_REQUESTS",
            "max_requests": max_requests,
            "timestamp_utc": _utc_iso(),
        }
        trace_path.write_text(
            json.dumps(trace_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        receipt = build_bounded_receipt(
            role=ROLE,
            run_id=run_id,
            status="error",
            summary=(
                f"molorigin {args.command} blocked: --max-requests must be > 0 "
                f"(got {max_requests})."
            ),
            artifacts=[],
            metrics={"action": args.command, "max_requests": max_requests, "exit_code": 2},
            trace_path=str(trace_path),
            warnings=["invalid_max_requests"],
        )
        write_receipt(receipt_path, receipt)
        return receipt

    child_env = os.environ.copy()
    if max_requests is not None:
        child_env[ENV_MOLORIGIN_MAX_REQUESTS] = str(max_requests)

    attempts: list[dict[str, Any]] = []
    warnings: list[str] = []
    started = time.monotonic()
    start_utc = _utc_iso()
    final_status = "error"
    final_exit_code: int | None = None
    last_parsed: dict[str, Any] | None = None
    rate_limit_hits = 0

    for attempt in range(1, max_retries + 2):
        cmd = build_molorigin_command(
            cli_bin=cli_bin,
            action=args.command,
            args=args,
            output_dir=output_dir,
            attempt=attempt,
        )
        t0 = time.monotonic()
        stdout = ""
        stderr = ""
        exit_code: int | None = None
        timed_out = False
        spawn_error: str | None = None
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=child_env,
                check=False,
            )
            stdout = proc.stdout
            stderr = proc.stderr
            exit_code = proc.returncode
        except subprocess.TimeoutExpired as exc:
            timed_out = True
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
            exit_code = 124
        except OSError as exc:
            spawn_error = str(exc)
            stderr = str(exc)
            exit_code = 127

        parsed = _try_parse_json(stdout)
        classification = (
            {
                "error_class": None,
                "retryable": False,
                "rate_limited": False,
                "retry_after_s": None,
            }
            if (exit_code == 0 and not timed_out)
            else classify_attempt_failure(
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                parsed=parsed,
                timed_out=timed_out,
                spawn_error=spawn_error,
            )
        )
        if classification["rate_limited"]:
            rate_limit_hits += 1
            warnings.append(f"rate_limit_429_attempt_{attempt}")

        applied_backoff = 0.0
        attempt_record: dict[str, Any] = {
            "attempt": attempt,
            "command": cmd,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "spawn_error": spawn_error,
            "error_class": classification["error_class"],
            "retryable": classification["retryable"],
            "rate_limited": classification["rate_limited"],
            "retry_after_s": classification["retry_after_s"],
            "backoff_s": 0.0,
            "duration_s": round(time.monotonic() - t0, 4),
            "stdout": stdout,
            "stderr": stderr,
            "parsed": parsed,
        }
        attempts.append(attempt_record)
        final_exit_code = exit_code
        last_parsed = parsed

        if exit_code == 0 and not timed_out:
            final_status = "ok"
            break
        if timed_out:
            final_status = "timeout"
        if not classification["retryable"]:
            final_status = "error"
            if classification["error_class"] == "config_error":
                warnings.append("non_retryable_config_error")
            break
        if attempt <= max_retries:
            applied_backoff = compute_exponential_backoff(
                backoff_s,
                attempt,
                rate_limited=bool(classification["rate_limited"]),
            )
            attempt_record["backoff_s"] = applied_backoff
            warnings.append(f"retrying_after_attempt_{attempt}_exit_{exit_code}")
            if applied_backoff > 0:
                time.sleep(applied_backoff)

    duration_s = round(time.monotonic() - started, 4)
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    # Extract coverage gaps and run optional MemStrata snapshot age audit.
    coverage_gaps = _extract_coverage_gaps(
        args=args,
        output_dir=output_dir,
        attempts=attempts,
        last_parsed=last_parsed,
        final_status=final_status,
    )
    for gap in coverage_gaps:
        warnings.append(f"coverage_gap:{gap['source']}:{gap['reason']}")

    max_snapshot_age = getattr(args, "max_snapshot_age_days", None)
    snapshot_audit: dict[str, Any] | None = None
    if max_snapshot_age is not None:
        audit_paths = _collect_snapshot_audit_paths(args, output_dir)
        snapshot_audit = audit_snapshot_ages(
            audit_paths,
            sha256_file_fn=sha256_file,
            max_age_days=float(max_snapshot_age),
        )
        if snapshot_audit["snapshot_stale"]:
            warnings.append("snapshot_stale")

    requests_used: int | None = None
    if isinstance(last_parsed, Mapping):
        for rkey in ("requests_used", "http_requests", "request_count"):
            if isinstance(last_parsed.get(rkey), int):
                requests_used = last_parsed[rkey]
                break
    if max_requests is not None and requests_used is not None and requests_used > max_requests:
        warnings.append("http_budget_exceeded")

    trace_payload = {
        "schema": "md-pillar-trace/1",
        "role": ROLE,
        "action": args.command,
        "run_id": run_id,
        "output_dir": str(output_dir),
        "start_utc": start_utc,
        "end_utc": _utc_iso(),
        "duration_s": duration_s,
        "status": final_status,
        "attempt_count": len(attempts),
        "max_requests": max_requests,
        "requests_used": requests_used,
        "rate_limit_hits": rate_limit_hits,
        "coverage_gaps": coverage_gaps,
        "snapshot_audit": snapshot_audit,
        "attempts": attempts,
    }
    trace_path.write_text(
        json.dumps(trace_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    artifacts = _collect_known_artifacts(output_dir, sha256_file)
    metrics: dict[str, Any] = {
        "action": args.command,
        "attempts": len(attempts),
        "duration_s": duration_s,
        "exit_code": final_exit_code,
        "coverage_gap_count": len(coverage_gaps),
    }
    if max_requests is not None:
        metrics["max_requests"] = max_requests
    if requests_used is not None:
        metrics["requests_used"] = requests_used
    if rate_limit_hits > 0:
        metrics["rate_limit_hits"] = rate_limit_hits
    if coverage_gaps:
        metrics["coverage_gap_sources"] = [g["source"] for g in coverage_gaps][:8]
    if snapshot_audit is not None:
        metrics["snapshot_stale"] = snapshot_audit["snapshot_stale"]
        if snapshot_audit["oldest_age_days"] is not None:
            metrics["snapshot_age_days"] = snapshot_audit["oldest_age_days"]

    if last_parsed:
        for key in ("candidate_count", "pdb_files", "sdf_files", "aligned_views", "record_count"):
            if isinstance(last_parsed.get(key), (int, float)):
                metrics[key] = last_parsed[key]

    if final_status == "ok":
        summary = (
            f"molorigin {args.command} succeeded in {len(attempts)} attempt(s); "
            f"{len(artifacts)} artifact(s) in {output_dir.name}."
        )
    else:
        last_err = (attempts[-1].get("stderr") or attempts[-1].get("spawn_error") or "").strip()
        first_err = last_err.splitlines()[-1][:160] if last_err else f"exit_code={final_exit_code}"
        summary = (
            f"molorigin {args.command} {final_status} after {len(attempts)} attempt(s): {first_err}"
        )

    receipt = build_bounded_receipt(
        role=ROLE,
        run_id=run_id,
        status=final_status,
        summary=summary,
        artifacts=artifacts,
        metrics=metrics,
        trace_path=str(trace_path),
        warnings=list(dict.fromkeys(warnings)),
    )
    write_receipt(receipt_path, receipt)
    return receipt


def run_molorigin(args: argparse.Namespace) -> dict[str, Any]:
    """Run MolOrigin and optionally commit the receipt and artifacts to the workspace ledger."""
    receipt = _run_molorigin_inner(args)
    _commit_receipt_to_ledger(receipt, getattr(args, "ledger_dir", None))
    return receipt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="molorigin-runner",
        description="Run MolOrigin with bounded retries and compact MolDarwin receipts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    default_ledger = (
        Path(os.environ[ENV_MOLDARWIN_LEDGER_DIR])
        if os.environ.get(ENV_MOLDARWIN_LEDGER_DIR, "").strip()
        else None
    )

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--output-dir", type=Path, required=True)
        p.add_argument("--run-id")
        p.add_argument(
            "--cli-bin",
            help="Override molorigin executable (default: MOLORIGIN_BIN or 'molorigin')",
        )
        p.add_argument("--home", type=Path, help="Optional MOLORIGIN_HOME cache root")
        p.add_argument("--no-cache", action="store_true")
        p.add_argument("--max-retries", type=int, default=2)
        p.add_argument("--retry-backoff-s", type=float, default=0.5)
        p.add_argument(
            "--max-requests",
            type=int,
            help="HTTP request budget ceiling (exported as MOLORIGIN_MAX_REQUESTS)",
        )
        p.add_argument(
            "--max-snapshot-age-days",
            type=float,
            help="MemStrata freshness limit in days (emits snapshot_stale warning if exceeded)",
        )
        p.add_argument("--timeout", type=float, default=600.0)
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

    col = sub.add_parser("collect", help="Run molorigin collect with bounded retries")
    col.add_argument("targets", nargs="*")
    col.add_argument("--config", type=Path)
    col.add_argument("--mode", choices=["inhibitor", "agonist", "modulator", "ligand"])
    col.add_argument("--taxon", type=int)
    col.add_argument("--until")
    col.add_argument("--max-pages", type=int)
    col.add_argument("--max-details", type=int)
    _add_common(col)

    bun = sub.add_parser("bundle", help="Run molorigin bundle with bounded retries")
    bun.add_argument("dossier", type=Path)
    bun.add_argument("curation", type=Path)
    bun.add_argument("--no-purchasing", action="store_true")
    bun.add_argument("--max-purchase-queries", type=int)
    bun.add_argument("--max-structures", type=int)
    bun.add_argument("--max-total-bytes", type=int)
    _add_common(bun)

    src = sub.add_parser(
        "source-sdf", help="Run molorigin source-sdf with automatic resume on retry"
    )
    src.add_argument("input_sdf", type=Path)
    src.add_argument("--max-mcule-queries", type=int, default=20)
    src.add_argument("--workers", type=int, default=4)
    src.add_argument("--local-catalog", action="append", default=[])
    src.add_argument("--resume", action="store_true")
    src.add_argument("--retry-errors", action="store_true")
    src.add_argument("--no-unichem", action="store_true")
    _add_common(src)

    lig = sub.add_parser(
        "ligand-table",
        help="Export collected compounds and measurements via molorigin ligand-table",
    )
    lig.add_argument("dossier", type=Path)
    lig.add_argument("--sourcing", type=Path)
    lig.add_argument("--highlights", type=Path)
    lig.add_argument("--conformers", type=Path)
    _add_common(lig)

    inv = sub.add_parser(
        "inventory-3d", help="Generate labeled 3D conformers via molorigin inventory-3d"
    )
    inv.add_argument("inventory", type=Path)
    inv.add_argument("--workers", type=int, default=2)
    _add_common(inv)

    af3 = sub.add_parser(
        "af3-import", help="Import downloaded AF3 archive and export PDB via molorigin af3-import"
    )
    af3.add_argument("archive", type=Path)
    _add_common(af3)

    prb = sub.add_parser(
        "probe",
        help="Check the CLI, local catalog digests, snapshot ages and cache status.",
    )
    prb.add_argument("--local-catalog", action="append", default=[])
    prb.add_argument(
        "--max-age-days",
        dest="max_snapshot_age_days",
        type=float,
        help="Alias for --max-snapshot-age-days (default: 30.0)",
    )
    _add_common(prb)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    receipt = run_molorigin(args)
    print(
        json.dumps(
            receipt,
            ensure_ascii=False,
            indent=2 if getattr(args, "json_output", False) else None,
            sort_keys=True,
        )
    )
    return 0 if receipt["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
