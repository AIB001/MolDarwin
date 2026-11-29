"""Lightweight compute, GPU-idle, engine, and charter introspection for autonomous planning.

Designed to replace 5-8 exploratory shell turns with a single ~80-120 token snapshot
without adding any new always-on MCP tool to ``THIN_CORE_TOOLS`` or mutating state.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ENV_SCHEMA = "moldarwin-environment/1"
BUDGET_ESTIMATE_SCHEMA = "moldarwin-budget-estimate/1"
CAPABILITY_ASSETS_SCHEMA = "moldarwin-capability-assets/1"

#: Environment variables for permanent, portable capability discovery across any host/container.
ENV_EXTRA_BIN_DIRS = "MOLDARWIN_EXTRA_BIN_DIRS"
ENV_RUNTIME_ROOT = "MOLDARWIN_RUNTIME_ROOT"
ENV_ADMET_PYTHON = "MOLDARWIN_ADMET_PYTHON"
ENV_MOLCAT_PYTHON = "MOLDARWIN_MOLCAT_PYTHON"
ENV_CATALOG_DB = "MOLDARWIN_CATALOG_DB"
ENV_CATALOG_DIR = "MOLDARWIN_CATALOG_DIR"
ENV_FORBIDDEN_GPUS = "MOLDARWIN_FORBIDDEN_GPUS"

#: Default thresholds classifying a GPU as safe/idle for autonomous allocation
#: (Evidence: convention, avoiding active multi-tenant jobs while tolerating desktop/driver contexts).
DEFAULT_GPU_IDLE_MEM_MB: int = 1500
DEFAULT_GPU_IDLE_UTIL_PCT: int = 15

CLI_ENGINES: tuple[str, ...] = (
    "unidock",
    "gnina",
    "gmx",
    "gmx_mpi",
    "MMPBSA.py",
    "antechamber",
    "parmchk2",
    "tleap",
    "propka3",
    "obabel",
    "smina",
    "vina",
    "boltz",
    "chai",
    "aizynthcli",
    "openadmet",
    "mc_first_pass",
    "codex",
    "claude",
)

PY_ENGINES: tuple[str, ...] = (
    "rdkit",
    "meeko",
    "gemmi",
    "pdbfixer",
    "posebusters",
    "openmm",
    "mdtraj",
    "MDAnalysis",
    "pymbar",
    "alchemlyb",
    "torch",
    "scipy",
    "sklearn",
    "duckdb",
    "medchem",
    "admet_ai",
    "FPSim2",
    "chembl_structure_pipeline",
)

MOLCAT_OPTIONAL_BACKENDS: tuple[str, ...] = (
    "posebusters",
    "medchem",
    "admet_ai",
    "FPSim2",
    "chembl_structure_pipeline",
    "duckdb",
    "onnxruntime",
    "mordred",
)


def _candidate_bin_dirs(extra_dirs: Sequence[str | Path] = ()) -> list[Path]:
    """Build deterministic binary search directories penetrating venv symlinks."""
    dirs: list[Path] = []
    seen: set[str] = set()

    def _add(raw: str | Path | None) -> None:
        if not raw:
            return
        p = Path(raw).expanduser()
        key = str(p)
        if key not in seen and p.is_dir():
            seen.add(key)
            dirs.append(p)

    # 1. Current interpreter bin dir and its symlink-resolved base environment bin dir
    exe = Path(sys.executable)
    _add(exe.parent)
    with contextlib.suppress(OSError):
        _add(exe.resolve().parent)

    # 2. Explicit MOLDARWIN_EXTRA_BIN_DIRS
    raw_extra = os.environ.get(ENV_EXTRA_BIN_DIRS, "")
    for item in raw_extra.split(os.pathsep):
        _add(item.strip())

    # 3. Standard runtime root subdirectories (e.g. <root>/bin, <root>/gnina, <root>/unidock)
    raw_root = os.environ.get(ENV_RUNTIME_ROOT, "").strip()
    if raw_root:
        rt = Path(raw_root).expanduser()
        for sub in ("bin", "gnina", "unidock", "codex"):
            _add(rt / sub)

    for item in extra_dirs:
        _add(item)
    return dirs


def find_cadd_executable(
    name: str,
    *,
    extra_dirs: Sequence[str | Path] = (),
) -> str | None:
    """Resolve a CADD/agent executable across explicit overrides, PATH, and venv base bin dirs."""
    # 1. Explicit caller/operator overrides take precedence cleanly
    override_dirs: list[Path] = []
    for item in extra_dirs:
        p = Path(item).expanduser()
        if p.is_dir():
            override_dirs.append(p)
    for tok in os.environ.get(ENV_EXTRA_BIN_DIRS, "").split(os.pathsep):
        if tok.strip():
            p = Path(tok.strip()).expanduser()
            if p.is_dir():
                override_dirs.append(p)
    raw_root = os.environ.get(ENV_RUNTIME_ROOT, "").strip()
    if raw_root:
        rt = Path(raw_root).expanduser()
        for sub in ("bin", "gnina", "unidock", "codex"):
            p = rt / sub
            if p.is_dir():
                override_dirs.append(p)
    for folder in override_dirs:
        candidate = folder / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)

    # 2. Standard PATH
    direct = shutil.which(name)
    if direct:
        return direct

    # 3. Symlink-penetrating venv / base interpreter bin directories
    for folder in _candidate_bin_dirs():
        candidate = folder / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def resolve_admet_python(explicit: str | Path | None = None) -> str | None:
    """Locate an executable Python interpreter for isolated MolCat-ML / ADMET-AI inference."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    for var in (ENV_MOLCAT_PYTHON, ENV_ADMET_PYTHON):
        env_val = os.environ.get(var, "").strip()
        if env_val:
            candidates.append(Path(env_val).expanduser())
    rt_root = os.environ.get(ENV_RUNTIME_ROOT, "").strip()
    if rt_root:
        candidates.append(Path(rt_root).expanduser() / "molcat-ml-venv" / "bin" / "python")
        candidates.append(Path(rt_root).expanduser() / "admet-venv" / "bin" / "python")
    # Also check sibling runtime/admet-venv next to the current venv root
    with contextlib.suppress(OSError):
        venv_root = Path(sys.executable).parent.parent
        candidates.append(venv_root.parent / "runtime" / "molcat-ml-venv" / "bin" / "python")
        candidates.append(venv_root.parent / "runtime" / "admet-venv" / "bin" / "python")

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            # Preserve venv bin/python symlink (never .resolve(), which dereferences
            # into base /usr/bin/python and bypasses pyvenv.cfg site-packages!).
            return str(cand.absolute())
    return None


def discover_catalog_dbs(explicit: str | Path | None = None) -> list[Path]:
    """Locate registered SQLite building-block catalog databases without hardcoding run paths."""
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(rp)

    if explicit is not None:
        _add(Path(explicit).expanduser())
    raw_db = os.environ.get(ENV_CATALOG_DB, "").strip()
    if raw_db:
        for tok in raw_db.split(os.pathsep):
            if tok.strip():
                _add(Path(tok.strip()).expanduser())
    raw_dir = os.environ.get(ENV_CATALOG_DIR, "").strip()
    if raw_dir:
        cdir = Path(raw_dir).expanduser()
        if cdir.is_dir():
            for item in sorted(cdir.glob("*.sqlite")):
                _add(item)
    # Portable sibling convention: <venv_parent>/catalogs/*.sqlite
    with contextlib.suppress(OSError):
        sibling_cat = Path(sys.executable).parent.parent.parent / "catalogs"
        if sibling_cat.is_dir():
            for item in sorted(sibling_cat.glob("*.sqlite")):
                _add(item)
    return found


def discover_capability_assets(
    *,
    admet_python: str | Path | None = None,
    catalog_db: str | Path | None = None,
) -> dict[str, Any]:
    """Discover persistent cross-pillar capability assets (MolCat extras, isolated workers, catalogs)."""
    in_proc_admet = importlib.util.find_spec("admet_ai") is not None
    iso_admet = resolve_admet_python(admet_python)
    admet_mode = "in_process" if in_proc_admet else ("isolated_worker" if iso_admet else "unavailable")

    molcat_extras = {
        mod: (importlib.util.find_spec(mod) is not None)
        for mod in MOLCAT_OPTIONAL_BACKENDS
    }
    if admet_mode != "unavailable":
        molcat_extras["admet_ai"] = True

    catalogs: list[dict[str, Any]] = []
    for db_path in discover_catalog_dbs(catalog_db):
        entry: dict[str, Any] = {
            "name": db_path.stem,
            "path": str(db_path),
            "fpsim2_index": None,
        }
        h5_cand = db_path.with_suffix(".h5")
        if h5_cand.is_file():
            entry["fpsim2_index"] = str(h5_cand)
        try:
            from moldarwin.evolve.catalog import read_catalog_metadata

            meta = read_catalog_metadata(db_path)
            entry["compounds_indexed"] = meta.get("compounds_indexed")
            entry["bucket_counts"] = meta.get("bucket_counts")
            entry["schema"] = meta.get("schema")
        except Exception:  # noqa: BLE001
            entry["schema"] = "unreadable"
        catalogs.append(entry)

    return {
        "schema": CAPABILITY_ASSETS_SCHEMA,
        "admet_ai": {
            "mode": admet_mode,
            "available": admet_mode != "unavailable",
            "isolated_python": iso_admet,
        },
        "molcat_optional_backends": molcat_extras,
        "catalogs": catalogs,
        "default_catalog_db": catalogs[0]["path"] if catalogs else None,
        "default_fpsim2_index": catalogs[0]["fpsim2_index"] if catalogs else None,
    }


def _parse_int_list(raw: str | None) -> list[int] | None:
    if not raw or not raw.strip():
        return None
    out: list[int] = []
    for tok in raw.split(","):
        s = tok.strip()
        if s.isdigit():
            out.append(int(s))
    return out or None


def _probe_gpus(
    *,
    gpu_idle_mem_mb: int = DEFAULT_GPU_IDLE_MEM_MB,
    gpu_idle_util_pct: int = DEFAULT_GPU_IDLE_UTIL_PCT,
    allowed_gpus: list[int] | None = None,
) -> dict[str, Any]:
    """Query live GPU availability via ``nvidia-smi`` without initializing CUDA."""
    visible_filter = _parse_int_list(os.environ.get("CUDA_VISIBLE_DEVICES"))
    explicit_allowed = (
        allowed_gpus
        if allowed_gpus is not None
        else _parse_int_list(os.environ.get("MOLDARWIN_ALLOWED_GPUS"))
    )
    forbidden_set = set(_parse_int_list(os.environ.get(ENV_FORBIDDEN_GPUS)) or ())

    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return {
            "detected": False,
            "devices": [],
            "idle_gpus": [],
            "busy_gpus": [],
            "gpu_policy": "none_detected",
        }

    try:
        proc = subprocess.run(
            [
                nvsmi,
                "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {
            "detected": False,
            "devices": [],
            "idle_gpus": [],
            "busy_gpus": [],
            "gpu_policy": "probe_failed",
        }

    if proc.returncode != 0:
        return {
            "detected": False,
            "devices": [],
            "idle_gpus": [],
            "busy_gpus": [],
            "gpu_policy": "probe_failed",
        }

    devices: list[dict[str, Any]] = []
    idle_gpus: list[int] = []
    busy_gpus: list[int] = []

    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            mem_total = int(float(parts[2]))
            mem_used = int(float(parts[3]))
            util = int(float(parts[4]))
        except ValueError:
            continue

        if visible_filter is not None and idx not in visible_filter:
            continue

        is_idle = (mem_used <= gpu_idle_mem_mb) and (util <= gpu_idle_util_pct)
        is_forbidden = idx in forbidden_set
        is_allowed = (not is_forbidden) and ((explicit_allowed is None) or (idx in explicit_allowed))
        rec = {
            "index": idx,
            "name": name,
            "memory_total_mb": mem_total,
            "memory_used_mb": mem_used,
            "utilization_gpu_pct": util,
            "idle": is_idle,
            "allowed": is_allowed,
            "forbidden": is_forbidden,
        }
        devices.append(rec)
        if is_idle and is_allowed:
            idle_gpus.append(idx)
        else:
            busy_gpus.append(idx)

    policy = "explicit_allowed_and_idle" if explicit_allowed is not None else "idle_only"
    return {
        "detected": bool(devices),
        "devices": devices,
        "idle_gpus": idle_gpus,
        "busy_gpus": busy_gpus,
        "idle_thresholds": {
            "max_memory_used_mb": gpu_idle_mem_mb,
            "max_utilization_pct": gpu_idle_util_pct,
            "evidence": "convention",
        },
        "gpu_policy": policy,
    }


def _host_memory_gb() -> float | None:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 1)
        except (OSError, ValueError, IndexError):
            return None
    return None


def _load_charter(charter_path: str | Path | None = None) -> dict[str, Any] | None:
    raw_path = charter_path or os.environ.get("MOLDARWIN_CHARTER_PATH")
    charter: dict[str, Any] = {}
    if raw_path:
        p = Path(raw_path)
        if p.is_file():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    charter.update(loaded)
            except (OSError, json.JSONDecodeError):
                pass
    if os.environ.get("MOLDARWIN_WALL_CLOCK_MIN"):
        with contextlib.suppress(ValueError):
            charter["wall_clock_min"] = float(os.environ["MOLDARWIN_WALL_CLOCK_MIN"])
    if os.environ.get("MOLDARWIN_GPU_POLICY"):
        charter["gpu_policy"] = os.environ["MOLDARWIN_GPU_POLICY"]
    return charter or None


def probe_environment(
    work_dir: str | Path | None = None,
    *,
    gpu_idle_mem_mb: int = DEFAULT_GPU_IDLE_MEM_MB,
    gpu_idle_util_pct: int = DEFAULT_GPU_IDLE_UTIL_PCT,
    allowed_gpus: list[int] | None = None,
    charter_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return a compact, side-effect-free inventory of compute, engines, and charter."""
    root = Path(work_dir).resolve() if work_dir else Path.cwd()
    disk = shutil.disk_usage(root if root.exists() else Path.cwd())
    cpu_cores = os.cpu_count() or 1
    gpu_info = _probe_gpus(
        gpu_idle_mem_mb=gpu_idle_mem_mb,
        gpu_idle_util_pct=gpu_idle_util_pct,
        allowed_gpus=allowed_gpus,
    )

    cli_found: dict[str, str] = {}
    for name in CLI_ENGINES:
        resolved = find_cadd_executable(name)
        if resolved:
            cli_found[name] = resolved
    py_found = [name for name in PY_ENGINES if importlib.util.find_spec(name) is not None]
    assets = discover_capability_assets()
    if assets["admet_ai"]["available"] and "admet_ai" not in py_found:
        py_found.append("admet_ai(isolated)")

    pinned_prism = False
    try:
        from moldarwin.boundary.infra import asset_directory

        pinned_prism = (asset_directory() / "prism" / "prism" / "__init__.py").is_file()
    except Exception:
        pinned_prism = False

    n_idle = len(gpu_info["idle_gpus"])
    omp_per_gpu = max(1, min(12, cpu_cores // max(1, n_idle))) if n_idle else max(1, min(8, cpu_cores))

    packing_hint: dict[str, Any] | None = None
    if n_idle > 0:
        from moldarwin.runtime.concurrency import plan_gpu_packing

        devices = gpu_info.get("devices") or []
        vram_mb = float(devices[0]["memory_total_mb"]) if devices else 24576.0
        plan = plan_gpu_packing(gpu_info["idle_gpus"], cpu_cores, gpu_vram_mb=vram_mb)
        packing_hint = {
            "recommended_jobs_per_gpu": plan["jobs_per_gpu"],
            "max_safe_jobs_per_gpu": plan["max_safe_jobs_per_gpu"],
            "total_slots": plan["total_concurrent_slots"],
            "omp_per_slot": plan["omp_threads_per_slot"],
        }

    return {
        "schema": ENV_SCHEMA,
        "work_dir": str(root),
        "cpu_cores": cpu_cores,
        "mem_total_gb": _host_memory_gb(),
        "disk_free_gb": round(disk.free / (1024.0**3), 1),
        "gpus": gpu_info,
        "omp_threads_per_gpu_job": omp_per_gpu,
        "packing_hint": packing_hint,
        "engines_cli": sorted(cli_found.keys()),
        "engines_cli_paths": cli_found,
        "engines_py": py_found,
        "pinned_prism_available": pinned_prism,
        "capability_assets": assets,
        "charter": _load_charter(charter_path),
    }


def format_environment_card(env: dict[str, Any]) -> str:
    """Format a compact ~70-130 token environment card for SessionStart or planning."""
    gpus = env.get("gpus") or {}
    idle = gpus.get("idle_gpus", [])
    busy = gpus.get("busy_gpus", [])
    vram_hint = ""
    devices = gpus.get("devices") or []
    if devices:
        vram_gb = round(devices[0].get("memory_total_mb", 0) / 1024.0)
        if vram_gb > 0:
            vram_hint = f"({vram_gb}GB)"

    busy_str = f" busy_gpus={busy}(DO_NOT_USE)" if busy else ""
    mem_str = f" ram={env['mem_total_gb']}GB" if env.get("mem_total_gb") is not None else ""
    pack = env.get("packing_hint")
    pack_str = (
        f" pack_k={pack['recommended_jobs_per_gpu']}({pack['total_slots']}slots,omp={pack['omp_per_slot']})"
        if isinstance(pack, dict) and pack.get("recommended_jobs_per_gpu", 1) > 1
        else ""
    )
    lines = [
        (
            f"[moldarwin-env] idle_gpus={idle}{vram_hint}{busy_str} "
            f"cpu={env.get('cpu_cores')} omp_per_gpu={env.get('omp_threads_per_gpu_job')}"
            f"{pack_str}{mem_str} disk_free={env.get('disk_free_gb')}GB"
        ),
        f"engines_cli: {', '.join(env.get('engines_cli') or ['none'])}",
        (
            "engines_py: "
            + ", ".join(
                list(env.get("engines_py") or [])
                + (["prism(pinned)"] if env.get("pinned_prism_available") else [])
            )
        ),
    ]
    assets = env.get("capability_assets")
    if isinstance(assets, dict):
        asset_parts: list[str] = []
        admet = assets.get("admet_ai") or {}
        if admet.get("available"):
            asset_parts.append(f"admet_ai={admet.get('mode')}")
        cats = assets.get("catalogs") or []
        if cats:
            c0 = cats[0]
            n_cmp = c0.get("compounds_indexed")
            tag = f"{c0['name']}({n_cmp})" if n_cmp is not None else c0["name"]
            if c0.get("fpsim2_index"):
                tag += "+fpsim2"
            asset_parts.append(f"catalog={tag}")
        if asset_parts:
            lines.append("assets: " + " ".join(asset_parts))
    charter = env.get("charter")
    if isinstance(charter, dict) and charter:
        parts = [f"{k}={v}" for k, v in sorted(charter.items()) if v is not None]
        if parts:
            lines.append("charter: " + " ".join(parts[:6]))
    return "\n".join(lines)


def estimate_experiment_budget(
    pilot_items: int,
    pilot_wall_s: float,
    *,
    remaining_wall_min: float,
    available_gpus: int,
    pilot_gpus: int = 1,
    safety_fraction: float = 0.5,
    target_items: int | None = None,
) -> dict[str, Any]:
    """Scale an experiment from an empirical micro-pilot measurement without blind guessing."""
    if pilot_items <= 0 or pilot_wall_s <= 0 or remaining_wall_min <= 0 or available_gpus <= 0 or pilot_gpus <= 0:
        raise ValueError("pilot_items, pilot_wall_s, remaining_wall_min, available_gpus, and pilot_gpus must be positive")
    if not (0.0 < safety_fraction <= 1.0):
        raise ValueError("safety_fraction must lie in (0, 1]")

    pilot_gpu_min = (pilot_wall_s / 60.0) * pilot_gpus
    rate_per_gpu_min = pilot_items / pilot_gpu_min
    usable_gpu_min = remaining_wall_min * available_gpus * safety_fraction
    recommended_max_items = max(1, int(math.floor(rate_per_gpu_min * usable_gpu_min)))

    out: dict[str, Any] = {
        "schema": BUDGET_ESTIMATE_SCHEMA,
        "evidence": "measured_here",
        "pilot_items": int(pilot_items),
        "pilot_wall_s": round(float(pilot_wall_s), 2),
        "pilot_gpus": int(pilot_gpus),
        "throughput_items_per_gpu_min": round(rate_per_gpu_min, 3),
        "remaining_wall_min": round(float(remaining_wall_min), 2),
        "available_gpus": int(available_gpus),
        "safety_fraction": float(safety_fraction),
        "recommended_max_items": recommended_max_items,
    }
    if target_items is not None:
        est_wall_min = float(target_items) / (rate_per_gpu_min * available_gpus)
        out["target_items"] = int(target_items)
        out["estimated_target_wall_min"] = round(est_wall_min, 2)
        out["fits_budget"] = est_wall_min <= (remaining_wall_min * safety_fraction)
    return out
