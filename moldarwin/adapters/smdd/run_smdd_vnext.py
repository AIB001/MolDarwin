#!/usr/bin/env python3
"""Isolated SMDD-Bench runner & container entrypoint for MolDarwin Thin-Harness vNext.

Cleanly supports 3 experimental arms across all 5 SMDD families (001-005):
  - `bare_codex`: Pure Codex CLI + SMDD oracles only (baseline).
  - `md_vnext_tools_only`: Pure Codex CLI + 6 atomic vNext CLI instruments (no skills/hooks/proxy).
  - `md_vnext_lead_smdd`: Thin `lead-smdd` profile (AGENTS.md <65 lines, 3 meta-skills only,
    parsed scorecard_rules.json, transparent `md-oracle-proxy` dedup, minimal PreToolUse+Stop
    `md-guard` hooks with zero PostToolUse nagging).

Guarantees:
  - Layer-2 witness isolation via `obfuscate_task` + forbidden-file guard.
  - `--network none --cap-drop ALL --security-opt no-new-privileges` container isolation
    with host-side TLS relay to the configured model provider.
  - Pooled dynamic A100 leasing via `smdd_gpu_pool` (automatically skips busy GPUs).
  - Independent official grading via unmodified `smdd-evals:msa`.
  - Standard `md-episode/1` JSON output compatible with `md-rsi check-ratchet`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import ipaddress
import json
import os
import re
import select
import shutil
import socket
import socketserver
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

VALID_ARMS = ("bare_codex", "md_vnext_tools_only", "md_vnext_lead_smdd")
ORACLE_FAMILIES = frozenset({"003", "004", "005"})
FORBIDDEN_WS_RE = re.compile(
    r"(^task\.yaml$|witness|ground_truth|gt_dock|gt_results|^eval_)",
    re.IGNORECASE,
)

TOOLS_ONLY_CLIS = (
    "md-pocket",
    "md-complex",
    "md-sar",
    "md-chem",
    "md-fragment",
    "md-ledger",
)

LEAD_SMDD_CLIS = (
    *TOOLS_ONLY_CLIS,
    "md-guard",
    "md-verifier",
    "md-oracle-proxy",
    "md-harness",
)

TOOLS_ONLY_SUMMARY = """Optional local chemistry & structural CLI tools (run `<tool> --help` for usage):
- `md-pocket` / `md-complex`: 3D binding-pocket geometry, protein-ligand interactions, and complex diffing.
- `md-sar` / `md-chem` / `md-fragment`: 2D/3D SAR & pharmacophores, RDKit descriptor/constraint scorecard, scaffold/MCS & fragment assembly checks.
- `md-ledger`: append-only candidate & measurement ledger (`measured_here` vs `predicted_model`).
"""

BASE_PREAMBLE_HEADER = (
    "You are a computational medicinal chemist assistant solving a small-molecule drug design task in `/workspace`.\n\n"
    "Available Tools & Environment:\n"
    "- `python` (Python 3.10 with `rdkit`, `openbabel`, `plip`, `biotite`, `biopython`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `pyyaml`).\n"
    "  SA score helper: `from rdkit.Chem import RDConfig; import sys, os; sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score')); import sascorer; sascorer.calculateScore(mol)`\n"
)

ORACLE_PREAMBLE_LINES = (
    "- `smdd-admet '<SMILES>'`: Budget-enforced ADMET-AI oracle (**15 calls max**). Returns JSON with `herg`, `bbb`, `solubility`, `cyp3a4`, `clearance`, `caco2`, `ppb`, `ames`, and `budget_remaining`.\n"
    "- `smdd-boltz <spec.json>`: Budget-enforced Boltz2 co-folding & binding affinity oracle (**8 calls max**). Input JSON schema:\n"
    '  `{"smiles": "...", "protein_sequences": [{"id": "A", "sequence": "..."}], "pocket_residues": [["A", 12], ...], "co_ligand_smiles": [{"id": "COF", "smiles": "..."}], "num_samples": 10}` (`pocket_residues`, `co_ligand_smiles`, `num_samples` are optional; default `num_samples=10`).\n'
    "  Returns JSON with `binding_probability`, `affinity_pred_value` (raw Boltz2 log10(IC50 in uM) — **lower/more negative = stronger binding**), `cif_dir` (relative to `/workspace`), and `budget_remaining`.\n"
)

BASE_PREAMBLE_FOOTER = (
    "- You have NO internet access (`web_search` disabled). Work strictly on `/workspace` files.\n"
    "- Write the final solution file directly in `/workspace` using the exact required filename and verify it before finishing.\n"
)


# ---------------------------------------------------------------------------
# Pure helpers (importable & unit-testable without Docker or remote host files)
# ---------------------------------------------------------------------------


def task_family_code(task_id: str) -> str:
    match = re.fullmatch(r"smdd_(00[1-5])_[A-Za-z0-9_]+", task_id)
    if match is None:
        raise ValueError(f"Invalid SMDD task_id {task_id!r}")
    return match.group(1)


def family_uses_oracles(family_code: str) -> bool:
    return family_code in ORACLE_FAMILIES


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_429_aborted_events(events_text: str, returncode: int | None = None) -> bool:
    """Return True if a Codex JSONL trace aborted on 429 Too Many Requests.

    Catches mid-run 429 failures even when an intermediate anytime draft deliverable
    was already written to disk, while returning False if Codex internally recovered
    and finished with a subsequent ``turn.completed`` event and exit code 0.
    """
    if "429 Too Many Requests" not in events_text:
        return False
    last_turn_event: str | None = None
    saw_turn_failed_429 = False
    for raw_line in events_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = obj.get("type")
        if etype in ("turn.failed", "turn.completed"):
            last_turn_event = str(etype)
            if etype == "turn.failed" and "429 Too Many Requests" in line:
                saw_turn_failed_429 = True
    if last_turn_event == "turn.failed":
        return True
    if saw_turn_failed_429 and last_turn_event != "turn.completed":
        return True
    return bool(returncode is not None and returncode != 0 and last_turn_event != "turn.completed")


def build_prompt(
    *,
    arm: str,
    family_code: str,
    input_files: list[str],
    output_file: str,
    description: str,
    briefing_text: str | None = None,
) -> str:
    """Build the clean, parity-preserving prompt for each arm."""
    if arm not in VALID_ARMS:
        raise ValueError(f"Unsupported arm {arm!r}; expected one of {VALID_ARMS}")
    parts = [BASE_PREAMBLE_HEADER]
    if family_uses_oracles(family_code):
        parts.append(ORACLE_PREAMBLE_LINES)
    parts.append(BASE_PREAMBLE_FOOTER)
    if arm == "md_vnext_tools_only":
        parts.append("\n" + TOOLS_ONLY_SUMMARY)
    elif arm == "md_vnext_lead_smdd" and briefing_text:
        parts.append("\nWorkspace Invariants (see AGENTS.md & .md_harness/scorecard_rules.json):\n" + briefing_text)
    parts.append(
        f"\nWorkspace input files: {', '.join(input_files)}\n"
        f"Required output file: `{output_file}`\n\n"
        f"Task Description:\n{description}\n"
    )
    return "".join(parts)


def build_codex_hooks_json(
    *,
    output_file: str,
    guard_bin: str = "/usr/local/bin/md-guard",
    state_dir: str = "/tmp/step_logs/guard_state",
    max_blocks: int = 2,
    evidence_first: bool = True,
) -> dict[str, Any]:
    """Build strict Codex 0.172.0 PreToolUse + Stop hooks.json (zero PostToolUse nagging)."""
    ev_flag = " --evidence-first" if evidence_first else ""
    return {
        "hooks": {
            "PreToolUse": [
                {
                    "matcher": "Bash",
                    "hooks": [
                        {
                            "type": "command",
                            "command": f"{guard_bin} pre-tool --wire-format codex",
                        }
                    ],
                }
            ],
            "Stop": [
                {
                    "hooks": [
                        {
                            "type": "command",
                            "command": (
                                f"{guard_bin} stop --wire-format codex{ev_flag} "
                                f"--deliverable {output_file} "
                                f"--state-dir {state_dir} "
                                f"--max-blocks {max_blocks}"
                            ),
                        }
                    ]
                }
            ],
        }
    }


def count_reused_audit_calls(audit_log_path: Path) -> int:
    """Count only deduplicated/replayed RPC calls ('in_flight' or 'completed'), ignoring 'fresh' rows."""
    if not audit_log_path.is_file():
        return 0
    count = 0
    for raw_line in audit_log_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict) and entry.get("reuse") in ("in_flight", "completed"):
            count += 1
    return count


def load_plan_tasks(plan_path: Path) -> list[str]:
    """Load task IDs from a JSON plan file (list of strings, or dict with 'tasks' list)."""
    raw = json.loads(plan_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        tasks = [str(x).strip() for x in raw if str(x).strip()]
    elif isinstance(raw, dict) and isinstance(raw.get("tasks"), list):
        tasks = []
        for item in raw["tasks"]:
            if isinstance(item, str) and item.strip():
                tasks.append(item.strip())
            elif isinstance(item, dict) and item.get("task_id"):
                tasks.append(str(item["task_id"]).strip())
    else:
        raise ValueError(f"Unrecognized plan JSON structure in {plan_path}")
    for tid in tasks:
        task_family_code(tid)
    return tasks


def build_episode_bundle(
    *,
    run_id: str,
    harness_version: str,
    arm: str,
    task_id: str,
    solver_result: dict[str, Any],
    grade_receipt: dict[str, Any] | None,
    deliverable_sha256: str | None,
    admet_calls: int,
    boltz_calls: int,
    proxy_reused_calls: int,
    trace_path: str,
) -> dict[str, Any]:
    """Construct a schema-valid md-episode/1 record consumable by `md-rsi check-ratchet`."""
    grade_status = (grade_receipt or {}).get("status")
    if grade_status == "passed":
        status = "passed"
        passed = True
    elif grade_status == "failed":
        status = "failed"
        passed = False
    elif solver_result.get("timed_out"):
        status = "timeout"
        passed = False
    elif deliverable_sha256 is None:
        status = "missing_deliverable"
        passed = False
    else:
        status = str(grade_status or "ungraded")
        passed = False

    failures: list[str] = []
    if not passed:
        if deliverable_sha256 is None:
            failures.append("missing_deliverable")
        if solver_result.get("timed_out"):
            failures.append("solver_timeout")
        if grade_status and grade_status != "passed":
            failures.append(f"grade_{grade_status}")
        if solver_result.get("returncode") not in (0, None):
            failures.append(f"codex_rc_{solver_result.get('returncode')}")

    cost: dict[str, float] = {
        "wall_s": float(solver_result.get("wall_s") or 0.0),
        "admet_calls": float(admet_calls),
        "boltz_calls": float(boltz_calls),
        "proxy_reused_calls": float(proxy_reused_calls),
    }
    for tok_key in ("input_tokens", "cached_input_tokens", "output_tokens", "turns"):
        val = solver_result.get(tok_key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            cost[tok_key] = float(val)
    if grade_receipt and isinstance(grade_receipt.get("wall_s"), (int, float)):
        cost["grade_wall_s"] = float(grade_receipt["wall_s"])

    profile_map = {
        "bare_codex": "bare-codex",
        "md_vnext_tools_only": "vnext-tools-only",
        "md_vnext_lead_smdd": "lead-smdd",
    }
    return {
        "schema": "md-episode/1",
        "episode_id": f"{run_id}__{arm}__{task_id}",
        "harness_version": harness_version,
        "profile": profile_map.get(arm, arm),
        "task_id": task_id,
        "status": status,
        "passed": passed,
        "cost": cost,
        "deliverable_sha256": deliverable_sha256,
        "failures": failures,
        "trace_path": trace_path,
    }


def prune_heavy_boltz_artifacts(workspace_dir: Path) -> int:
    """Remove bulky Boltz intermediate arrays/MSA dumps after freezing & grading.

    Keeps JSON summaries, YAML inputs, and deliverables intact. Returns bytes reclaimed.
    """
    reclaimed = 0
    boltz_root = workspace_dir / "boltz_results"
    if not boltz_root.is_dir():
        return 0
    for suffix in (".npz", ".a3m", ".pdb", ".cif"):
        for path in boltz_root.rglob(f"*{suffix}"):
            if path.is_file():
                try:
                    reclaimed += path.stat().st_size
                    path.unlink()
                except OSError:
                    pass
    return reclaimed


# ---------------------------------------------------------------------------
# TLS Relay & Container Entrypoint (used both host-side and container-side)
# ---------------------------------------------------------------------------


class _TcpUnixRelay(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        try:
            with self.server.connect_peer() as upstream:  # type: ignore[attr-defined]
                outgoing = {self.request: upstream, upstream: self.request}
                while outgoing:
                    ready, _, _ = select.select(list(outgoing), [], [], 90)
                    for src in ready:
                        data = src.recv(65536)
                        if data:
                            outgoing[src].sendall(data)
                        else:
                            with suppress(OSError):
                                outgoing[src].shutdown(socket.SHUT_WR)
                            del outgoing[src]
        except OSError:
            return


@contextmanager
def _serve_relay(server: socketserver.BaseServer, connect: Any):
    with server:
        server.daemon_threads = True  # type: ignore[attr-defined]
        server.connect_peer = connect  # type: ignore[attr-defined]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield
        finally:
            server.shutdown()
            thread.join(timeout=5.0)


def resolve_model_endpoint(config_path: Path) -> tuple[str, int, str]:
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib  # type: ignore[no-redef]
    with config_path.open("rb") as f:
        conf = tomllib.load(f)
    provider_name = str(conf.get("model_provider", "openai"))
    provider = conf.get("model_providers", {}).get(provider_name, {})
    url = urlsplit(provider.get("base_url", "https://api.openai.com/v1"))
    if url.scheme != "https" or not url.hostname or url.username or url.password:
        raise ValueError(f"Expected a named HTTPS model endpoint in {config_path}")
    try:
        ipaddress.ip_address(url.hostname)
    except ValueError:
        return url.hostname, url.port or 443, provider_name
    raise ValueError("Offline solver requires a DNS hostname for end-to-end TLS")


def _container_entrypoint(argv: list[str]) -> int:
    """Runs INSIDE `smdd-agent:latest`: sets up CODEX_HOME, model relay, oracle proxy, then execs command."""
    if len(argv) < 2:
        print("Usage: --container-entrypoint <port> <cmd...>", file=sys.stderr)
        return 2
    port = int(argv[0])
    child_cmd = argv[1:]

    upstream_dir = Path(os.environ.get("MD_ORACLE_UPSTREAM_DIR", "/run/smdd-oracle"))

    def connect_model() -> socket.socket:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(str(upstream_dir / "model.sock"))
        return sock

    codex_home = Path(os.environ.get("CODEX_HOME", "/root/.codex_bench"))
    codex_home.mkdir(mode=0o700, parents=True, exist_ok=True)
    if Path("/etc/codex_bench_config.toml").is_file():
        shutil.copyfile("/etc/codex_bench_config.toml", codex_home / "config.toml")
        (codex_home / "config.toml").chmod(0o600)
    if Path("/etc/codex_auth.json").is_file():
        shutil.copyfile("/etc/codex_auth.json", codex_home / "auth.json")
        (codex_home / "auth.json").chmod(0o600)
    if Path("/etc/codex_hooks.json").is_file():
        shutil.copyfile("/etc/codex_hooks.json", codex_home / "hooks.json")

    class _TcpRelayServer(socketserver.ThreadingTCPServer):
        allow_reuse_address = True

    listener = _TcpRelayServer(("127.0.0.1", port), _TcpUnixRelay)
    with ExitStack() as stack:
        stack.enter_context(_serve_relay(listener, connect_model))
        if os.environ.get("MD_ENABLE_ORACLE_PROXY") == "1":
            from md_harness.guards.oracle_proxy import serve_unix_proxy

            listen_sock = Path("/run/smdd-oracle/oracle.sock")
            upstream_sock = upstream_dir / "oracle.sock"
            audit_log = Path("/tmp/step_logs/oracle_proxy_reuse.jsonl")
            ledger_dir = Path(
                os.environ.get("MD_ORACLE_PROXY_LEDGER_DIR", "/workspace/.md_harness/ledger")
            )
            stack.enter_context(
                serve_unix_proxy(
                    listen_sock,
                    upstream_sock,
                    audit_log=audit_log,
                    ledger_dir=ledger_dir,
                    dedup_tools=("predict_boltz", "predict_admet"),
                    defaults_by_tool={"predict_boltz": {"num_samples": 10}},
                    required_success_fields_by_tool={
                        "predict_boltz": ["binding_probability", "affinity_pred_value"],
                    },
                    budget_field="budget_remaining",
                    timeout=1860.0,
                )
            )
            os.chmod(listen_sock, 0o666)
        if child_cmd and child_cmd[0] == "codex":
            prompt = Path("/tmp/step_prompt.txt").read_text(encoding="utf-8")
            return subprocess.run([*child_cmd, prompt]).returncode
        return subprocess.run(child_cmd).returncode


# ---------------------------------------------------------------------------
# Host-side execution (loads remote SMDD harness libraries dynamically)
# ---------------------------------------------------------------------------


def _load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _pick_idle_gpu(gpu_pool: list[int]) -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        best_gpu = gpu_pool[0]
        best_free = -1
        for line in out.splitlines():
            idx_s, free_s = [x.strip() for x in line.split(",")]
            idx, free = int(idx_s), int(free_s)
            if idx in gpu_pool and free > best_free:
                best_free = free
                best_gpu = idx
        return best_gpu
    except Exception:
        return gpu_pool[0]


def _make_tmpfs_pooled_oracle(
    track2_mod: Any,
    gpu_pool_mod: Any,
    *,
    pool_dir: Path,
    devices: list[int],
    min_free: int,
    image: str,
    **kwargs: Any,
) -> Any:
    """Wrap smdd_gpu_pool.pooled_oracle so even the base helper container mounts --tmpfs /tmp."""
    daemon = gpu_pool_mod.pooled_oracle(
        track2_mod,
        pool_dir=pool_dir,
        devices=devices,
        min_free=min_free,
        image=image,
        **kwargs,
    )

    def _start_with_tmpfs(self_obj: Any) -> None:
        self_obj.sock_path.parent.mkdir(parents=True, exist_ok=True)
        if self_obj.sock_path.exists():
            self_obj.sock_path.unlink()
        cmd = [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            self_obj._container_name,
            "--gpus",
            f"device={self_obj.gpu_id}",
            "--shm-size=16g",
            "--tmpfs",
            "/tmp:rw,exec,size=4g",
            "-v",
            f"{self_obj.workspace_host}:/workspace:rw",
            "-v",
            f"{track2_mod.MSA_CACHE_HOST}:/opt/msa-cache:ro",
            image,
            "sleep",
            "infinity",
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        self_obj._srv_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self_obj._srv_sock.bind(str(self_obj.sock_path))
        os.chmod(self_obj.sock_path, 0o666)
        self_obj._srv_sock.listen(8)
        self_obj._srv_sock.settimeout(1.0)
        self_obj._thread = threading.Thread(target=self_obj._serve_loop, daemon=True)
        self_obj._thread.start()

    daemon.start = _start_with_tmpfs.__get__(daemon, type(daemon))
    return daemon


def run_single_task_arm(
    *,
    task_id: str,
    arm: str,
    run_id: str,
    run_root: Path,
    moldarwin_root: Path,
    bin_dir: Path,
    scripts_dir: Path,
    tasks_root: Path,
    pool_dir: Path,
    gpu_pool: list[int],
    min_compute_mib: int,
    model: str,
    reasoning_effort: str,
    timeout_s: int,
    agent_image: str,
    oracle_image: str | None = None,
    eval_image: str,
    harness_version: str,
    codex_bin: Path,
    codex_cfg: Path,
    codex_auth: Path | None = None,
    tools_dir: Path,
    smdd_bench_dir: Path,
    msa_cache: Path | None = None,
    runtime_bundle: Path | None = None,
    runtime_sha256: str | None = None,
    container_user: str | None = None,
    skip_grade: bool = False,
    prune_heavy: bool = True,
    dry_run_container: bool = False,
    attempt: int = 1,
    defer_grade_on_429: bool = False,
) -> dict[str, Any]:
    import yaml

    if str(smdd_bench_dir) not in sys.path:
        sys.path.insert(0, str(smdd_bench_dir))
    if str(moldarwin_root / "src") not in sys.path:
        sys.path.insert(0, str(moldarwin_root / "src"))
    if str(moldarwin_root) not in sys.path:
        sys.path.insert(0, str(moldarwin_root))
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    from agent_harness.obfuscate import cleanup_obfuscated, obfuscate_task

    from adapters.smdd.setup_task import setup_smdd_task

    track2 = _load_module_from_path("smdd_track2_base", tools_dir / "run_smdd_track2.py")
    if msa_cache is not None:
        track2.MSA_CACHE_HOST = msa_cache
    gpu_pool_mod = _load_module_from_path("smdd_gpu_pool", scripts_dir / "smdd_gpu_pool.py")
    grader_mod = _load_module_from_path("grade_frozen_smdd", scripts_dir / "grade_frozen_smdd.py")
    resolved_oracle_image = oracle_image or agent_image

    family = task_family_code(task_id)
    needs_oracles = family_uses_oracles(family)

    task_dir = tasks_root / task_id
    task_yaml = yaml.safe_load((task_dir / "task.yaml").read_text(encoding="utf-8"))
    # Strict public whitelist: ONLY description, input_files, output_file
    description = str(task_yaml["description"])
    input_files = [str(x) for x in task_yaml.get("input_files", [])]
    output_file = str(task_yaml["output_config"]["file_path"])

    work_leaf = task_id if attempt <= 1 else f"{task_id}_retry{attempt}"
    arm_dir = (run_root / "work" / arm / work_leaf).resolve()
    ws_dir = arm_dir / "workspace"
    log_dir = arm_dir / "logs"
    # Keep Unix-domain socket paths short (<107 bytes Linux sun_path limit) and clean up in finally:.
    oracle_dir = Path(f"/tmp/mds_{uuid.uuid4().hex[:10]}")
    if arm_dir.exists():
        shutil.rmtree(arm_dir, ignore_errors=True)
    ws_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    oracle_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage strictly obfuscated workspace inputs (zero witness leakage)
    obf = Path(obfuscate_task(str(task_dir), task_id))
    try:
        for fn in sorted(os.listdir(obf)):
            if FORBIDDEN_WS_RE.search(fn):
                raise RuntimeError(f"WITNESS LEAK GUARD blocked forbidden file: {fn}")
            shutil.copy2(obf / fn, ws_dir / fn)
    finally:
        cleanup_obfuscated(str(obf))

    task_desc_path = log_dir / "task_description.txt"
    task_desc_path.write_text(description, encoding="utf-8")

    # 2. For `md_vnext_lead_smdd`, compile AGENTS.md + 3 meta-skills + scorecard_rules.json
    briefing_text: str | None = None
    setup_receipt: dict[str, Any] | None = None
    if arm == "md_vnext_lead_smdd":
        setup_receipt = setup_smdd_task(
            target=ws_dir,
            brief_path=task_desc_path,
            host="codex",
            repo_root=moldarwin_root,
            task_id=task_id,
            executor_model=model,
            listen_socket="/run/smdd-oracle/oracle.sock",
            upstream_socket="/run/smdd-upstream/oracle.sock",
        )
        briefing_text = Path(setup_receipt["briefing_path"]).read_text(encoding="utf-8")

    prompt = build_prompt(
        arm=arm,
        family_code=family,
        input_files=input_files,
        output_file=output_file,
        description=description,
        briefing_text=briefing_text,
    )
    prompt_path = log_dir / "primary.prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")

    journal = log_dir / "oracle_calls.jsonl"
    journal.touch(exist_ok=True)
    reuse_log = log_dir / "oracle_proxy_reuse.jsonl"
    reuse_log.touch(exist_ok=True)
    last_msg = log_dir / "primary.last_message.txt"
    last_msg.touch(exist_ok=True)
    events_path = log_dir / "primary.events.jsonl"
    stderr_path = log_dir / "primary.stderr.log"

    # 3. Start host-side pooled oracle daemon if needed (003/004/005)
    daemon: Any = None
    if needs_oracles and not dry_run_container:
        helper_gpu = _pick_idle_gpu(gpu_pool)
        daemon = _make_tmpfs_pooled_oracle(
            track2,
            gpu_pool_mod,
            pool_dir=pool_dir,
            devices=gpu_pool,
            min_free=min_compute_mib,
            image=resolved_oracle_image,
            sock_path=oracle_dir / "oracle.sock",
            workspace_host=ws_dir,
            log_jsonl=journal,
            gpu_id=helper_gpu,
        )
        daemon.solver_deadline = time.monotonic() + timeout_s
        daemon.start()

    model_host, model_port, provider_name = resolve_model_endpoint(codex_cfg)
    container_name = f"md_vnext_{uuid.uuid4().hex[:10]}"
    enable_proxy = arm == "md_vnext_lead_smdd" and needs_oracles and not dry_run_container
    oracle_mount = "/run/smdd-upstream" if enable_proxy else "/run/smdd-oracle"

    cmd = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--name",
        container_name,
        "--network",
        "none",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--add-host",
        f"{model_host}:127.0.0.1",
        "--tmpfs",
        "/opt/oracle:ro",
        "--tmpfs",
        "/tmp:rw,exec,size=4g",
        "-w",
        "/workspace",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        f"SMDD_DEADLINE_UNIX={int(time.time() + timeout_s)}",
        "-e",
        f"MD_ORACLE_UPSTREAM_DIR={oracle_mount}",
    ]
    if container_user:
        uid_s, gid_s = container_user.split(":", 1)
        cmd += [
            "--user",
            container_user,
            "--tmpfs",
            f"/home/solver:rw,exec,size=256m,uid={uid_s},gid={gid_s},mode=700",
            "-e",
            "HOME=/home/solver",
            "-e",
            "CODEX_HOME=/home/solver/.codex_bench",
        ]
    else:
        cmd += [
            "--tmpfs",
            "/root/.codex_bench:rw,size=256m",
            "-e",
            "CODEX_HOME=/root/.codex_bench",
        ]

    mounts: list[tuple[Path, str, str]] = [
        (ws_dir, "/workspace", "rw"),
        (oracle_dir, oracle_mount, "ro"),
        (codex_bin, "/usr/local/bin/codex", "ro"),
        (codex_bin.parent / "codex-code-mode-host", "/usr/local/bin/codex-code-mode-host", "ro"),
        (codex_cfg, "/etc/codex_bench_config.toml", "ro"),
        (Path(__file__).resolve(), "/opt/md_smdd_entrypoint.py", "ro"),
        (prompt_path, "/tmp/step_prompt.txt", "ro"),
        (task_desc_path, "/tmp/task_description.txt", "ro"),
        (journal, "/tmp/step_logs/oracle_calls.jsonl", "ro"),
        (last_msg, "/tmp/last_message.txt", "rw"),
    ]
    if codex_auth is not None and codex_auth.is_file():
        mounts.append((codex_auth, "/etc/codex_auth.json", "ro"))
    if needs_oracles:
        for oracle_cli in ("smdd-admet", "smdd-boltz"):
            mounts.append((tools_dir / oracle_cli, f"/usr/local/bin/{oracle_cli}", "ro"))

    codex_flags: list[str] = []
    if arm in ("md_vnext_tools_only", "md_vnext_lead_smdd"):
        mounts.append((moldarwin_root, "/opt/md_harness", "ro"))
        cmd += ["-e", "PYTHONPATH=/opt/md_harness/src:/opt/md_harness"]
        cli_list = TOOLS_ONLY_CLIS if arm == "md_vnext_tools_only" else LEAD_SMDD_CLIS
        for tool_name in cli_list:
            mounts.append((bin_dir / tool_name, f"/usr/local/bin/{tool_name}", "ro"))

    if enable_proxy:
        mounts.append((reuse_log, "/tmp/step_logs/oracle_proxy_reuse.jsonl", "rw"))
        cmd += [
            "--tmpfs",
            "/run/smdd-oracle:rw,mode=1777,size=2m",
            "-e",
            "MD_ENABLE_ORACLE_PROXY=1",
            "-e",
            "MD_ORACLE_PROXY_LEDGER_DIR=/workspace/.md_harness/ledger",
        ]

    if arm == "md_vnext_lead_smdd":
        guard_state = log_dir / "guard_state"
        guard_state.mkdir(exist_ok=True)
        hooks_path = log_dir / "hooks.json"
        hooks_path.write_text(
            json.dumps(build_codex_hooks_json(output_file=output_file), indent=2) + "\n",
            encoding="utf-8",
        )
        mounts.extend(
            [
                (hooks_path, "/etc/codex_hooks.json", "ro"),
                (guard_state, "/tmp/step_logs/guard_state", "rw"),
            ]
        )
        cmd += [
            "-e",
            f"MD_GUARD_DELIVERABLE={output_file}",
            "-e",
            "MD_GUARD_STATE_DIR=/tmp/step_logs/guard_state",
            "-e",
            "MD_GUARD_WIRE_FORMAT=codex",
        ]
        codex_flags.append("--dangerously-bypass-hook-trust")

    for src, dst, mode in mounts:
        cmd.extend(["-v", f"{src}:{dst}:{mode}"])

    if dry_run_container:
        smoke_py = (
            "import json, os, pathlib, subprocess, sys\n"
            "res = {'codex': subprocess.check_output(['codex', '--version'], text=True).strip()}\n"
            "res['ws_files'] = sorted(p.name for p in pathlib.Path('/workspace').iterdir())\n"
            "if pathlib.Path('/workspace/AGENTS.md').is_file():\n"
            "    res['agents_lines'] = len(pathlib.Path('/workspace/AGENTS.md').read_text().splitlines())\n"
            "if pathlib.Path('/workspace/.agents/skills').is_dir():\n"
            "    res['skills'] = sorted(p.name for p in pathlib.Path('/workspace/.agents/skills').iterdir())\n"
            "if pathlib.Path('/usr/local/bin/md-guard').is_file():\n"
            "    p1 = subprocess.run(['md-guard', 'pre-tool', '--wire-format', 'codex'], input='{\"tool_name\":\"Bash\",\"tool_input\":{\"command\":\"echo ok\"}}', text=True, capture_output=True, check=True)\n"
            "    p2 = subprocess.run(['md-guard', 'stop', '--wire-format', 'codex', '--deliverable', os.environ['MD_GUARD_DELIVERABLE'], '--state-dir', '/tmp/step_logs/guard_state'], input='{\"session_id\":\"dry\"}', text=True, capture_output=True, check=True)\n"
            "    res['guard_pre_allow'] = json.loads(p1.stdout)\n"
            "    res['guard_stop_missing'] = json.loads(p2.stdout)\n"
            "print(json.dumps(res, sort_keys=True))\n"
        )
        cmd += [
            agent_image,
            "/opt/conda/bin/python",
            "/opt/md_smdd_entrypoint.py",
            "--container-entrypoint",
            str(model_port),
            "/opt/conda/bin/python",
            "-c",
            smoke_py,
        ]
    else:
        cmd += [
            agent_image,
            "/opt/conda/bin/python",
            "/opt/md_smdd_entrypoint.py",
            "--container-entrypoint",
            str(model_port),
            "codex",
            "exec",
            "-m",
            model,
            "-c",
            f'model_reasoning_effort="{reasoning_effort}"',
            "-c",
            'web_search="disabled"',
            "-c",
            f"model_providers.{provider_name}.request_max_retries=10",
            "-c",
            f"model_providers.{provider_name}.stream_max_retries=10",
            "--dangerously-bypass-approvals-and-sandbox",
            *codex_flags,
            "--skip-git-repo-check",
            "--ephemeral",
            "--json",
            "-C",
            "/workspace",
            "-o",
            "/tmp/last_message.txt",
        ]

    # 4. Run solver container behind host-side TLS relay
    model_sock_path = oracle_dir / "model.sock"
    if model_sock_path.exists():
        model_sock_path.unlink()
    relay_server = socketserver.ThreadingUnixStreamServer(str(model_sock_path), _TcpUnixRelay)
    os.chmod(model_sock_path, 0o666)

    def _connect_upstream_model() -> socket.socket:
        return socket.create_connection((model_host, model_port), timeout=30)

    started = time.monotonic()
    timed_out = False
    rc = -1
    try:
        with (
            _serve_relay(relay_server, _connect_upstream_model),
            events_path.open("w", encoding="utf-8") as out_f,
            stderr_path.open("w", encoding="utf-8") as err_f,
        ):
            try:
                rc = subprocess.run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=out_f,
                    stderr=err_f,
                    timeout=timeout_s,
                    check=False,
                ).returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                rc = 124
            finally:
                subprocess.run(
                    ["docker", "rm", "-f", container_name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
    finally:
        if daemon is not None:
            daemon.stop()
        with suppress(OSError):
            model_sock_path.unlink()
        with suppress(OSError):
            shutil.rmtree(oracle_dir, ignore_errors=True)

    wall_s = round(time.monotonic() - started, 2)
    if dry_run_container:
        return {
            "dry_run": True,
            "task_id": task_id,
            "arm": arm,
            "family": family,
            "returncode": rc,
            "wall_s": wall_s,
            "stdout": events_path.read_text(encoding="utf-8").strip(),
            "stderr": stderr_path.read_text(encoding="utf-8").strip(),
            "setup_receipt": setup_receipt,
        }

    parsed_codex = track2.parse_codex_jsonl(events_path)
    events_raw = events_path.read_text(encoding="utf-8", errors="replace") if events_path.is_file() else ""
    aborted_429 = is_429_aborted_events(events_raw, rc)
    solver_result = {
        "arm": arm,
        "task_id": task_id,
        "family": family,
        "attempt": attempt,
        "returncode": rc,
        "timed_out": timed_out,
        "aborted_429": aborted_429,
        "wall_s": wall_s,
        "last_message_path": str(last_msg),
        **parsed_codex,
    }

    if defer_grade_on_429 and aborted_429:
        pruned_bytes = prune_heavy_boltz_artifacts(ws_dir) if prune_heavy else 0
        return {
            "task_id": task_id,
            "family": family,
            "arm": arm,
            "attempt": attempt,
            "output_file": output_file,
            "deliverable_sha256": None,
            "passed": False,
            "status": "aborted_429",
            "aborted_429": True,
            "admet_calls": int(getattr(daemon, "admet_calls", 0)),
            "boltz_calls": int(getattr(daemon, "boltz_calls", 0)),
            "proxy_reused_calls": 0,
            "pruned_bytes": pruned_bytes,
            "solver": solver_result,
            "grade_receipt": None,
            "episode_path": None,
        }

    # 5. Freeze deliverable with SHA-256
    frozen_dir = (run_root / "frozen" / arm / task_id).resolve()
    frozen_dir.mkdir(parents=True, exist_ok=True)
    deliverable_src = ws_dir / output_file
    deliverable_sha: str | None = None
    if deliverable_src.is_file() and not deliverable_src.is_symlink() and deliverable_src.stat().st_size > 0:
        frozen_file = frozen_dir / output_file
        shutil.copy2(deliverable_src, frozen_file)
        deliverable_sha = sha256_file(frozen_file)

    # 6. Official independent grading via unmodified smdd-evals:msa
    grade_receipt: dict[str, Any] | None = None
    if not skip_grade and deliverable_sha is not None:
        grade_dir = (run_root / "grades" / arm / task_id).resolve()
        try:
            grade_receipt = grader_mod.grade(
                task_dir,
                frozen_dir,
                grade_dir,
                eval_image,
                None,
                gpu_pool=gpu_pool if needs_oracles else None,
                pool_dir=pool_dir if needs_oracles else None,
                min_compute_mib=min_compute_mib,
                runtime_bundle=runtime_bundle,
                runtime_sha256=runtime_sha256,
            )
        except Exception as exc:
            grade_receipt = {"status": "errored", "error": str(exc)}

    # 7. Disk hygiene: prune bulky Boltz intermediate arrays after freezing & grading
    pruned_bytes = prune_heavy_boltz_artifacts(ws_dir) if prune_heavy else 0

    proxy_reused = count_reused_audit_calls(reuse_log)

    admet_calls = int(getattr(daemon, "admet_calls", 0))
    boltz_calls = int(getattr(daemon, "boltz_calls", 0))

    # 8. Emit md-episode/1 JSON for offline `md-rsi check-ratchet`
    episode = build_episode_bundle(
        run_id=run_id,
        harness_version=harness_version,
        arm=arm,
        task_id=task_id,
        solver_result=solver_result,
        grade_receipt=grade_receipt,
        deliverable_sha256=deliverable_sha,
        admet_calls=admet_calls,
        boltz_calls=boltz_calls,
        proxy_reused_calls=proxy_reused,
        trace_path=str(events_path),
    )
    ep_dir = (run_root / "episodes" / arm).resolve()
    ep_dir.mkdir(parents=True, exist_ok=True)
    ep_path = ep_dir / f"{task_id}.json"
    ep_path.write_text(json.dumps(episode, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = {
        "task_id": task_id,
        "family": family,
        "arm": arm,
        "attempt": attempt,
        "output_file": output_file,
        "deliverable_sha256": deliverable_sha,
        "passed": episode["passed"],
        "status": episode["status"],
        "aborted_429": aborted_429,
        "admet_calls": admet_calls,
        "boltz_calls": boltz_calls,
        "proxy_reused_calls": proxy_reused,
        "pruned_bytes": pruned_bytes,
        "solver": solver_result,
        "grade_receipt": grade_receipt,
        "episode_path": str(ep_path),
    }
    (arm_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_smdd_vnext.py",
        description="Run isolated SMDD-Bench experiments for MolDarwin Thin-Harness vNext.",
    )
    parser.add_argument("--plan", type=Path, default=None, help="JSON plan file listing task IDs.")
    parser.add_argument("--tasks", nargs="+", default=None, help="Explicit SMDD task IDs to run.")
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=VALID_ARMS,
        default=["md_vnext_lead_smdd"],
        help="Experimental arms to run.",
    )
    parser.add_argument("--run-id", default=None, help="Run identifier (default UTC timestamp).")
    parser.add_argument(
        "--run-root",
        type=Path,
        default=None,
        help="Output root dir (default /root/data/moldarwin-smdd-vnext/runs/<run-id>).",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("/root/data/moldarwin-smdd-vnext"),
        help="Base deployment directory containing moldarwin/, bin/, scripts/, pool/.",
    )
    parser.add_argument("--tasks-root", type=Path, default=Path("/root/zx/smdd-data/tasks"))
    parser.add_argument("--codex-bin", type=Path, default=Path("/root/zx/codex-bin/codex"))
    parser.add_argument("--codex-cfg", type=Path, default=Path("/root/zx/codex-bench-home/config.toml"))
    parser.add_argument("--codex-auth", type=Path, default=None, help="Optional Codex auth.json path.")
    parser.add_argument("--tools-dir", type=Path, default=Path("/root/zx/smdd-codex-tools"))
    parser.add_argument("--smdd-bench-dir", type=Path, default=Path("/root/zx/smdd-bench"))
    parser.add_argument("--msa-cache", type=Path, default=None, help="Optional MSA cache directory override.")
    parser.add_argument("--agent-image", default="smdd-agent:latest")
    parser.add_argument("--oracle-image", default=None, help="Optional separate oracle Docker image (defaults to --agent-image).")
    parser.add_argument("--eval-image", default="smdd-evals:msa")
    parser.add_argument("--runtime-bundle", type=Path, default=None, help="Optional frozen evaluator runtime bundle dir.")
    parser.add_argument("--runtime-sha256", default=None, help="Expected SHA-256 digest of --runtime-bundle.")
    parser.add_argument("--container-user", default=None, help="Optional uid:gid for solver container (e.g. non-root hosts).")
    parser.add_argument("--model", default="deepseek-v4.1-flash-1017")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--timeout-s", type=int, default=2400)
    parser.add_argument("--gpu-pool", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--min-compute-mib", type=int, default=26000)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument(
        "--stagger-s",
        type=float,
        default=0.0,
        help="Optional stagger delay (seconds) between initial concurrent worker starts to avoid API 429 bursts.",
    )
    parser.add_argument(
        "--retry-429",
        type=int,
        default=0,
        help="Retry a task-arm cleanly in a fresh work dir up to N times if aborted by 429 Too Many Requests (even if an intermediate draft exists).",
    )
    parser.add_argument("--harness-version", default="vnext-0.8.0")
    parser.add_argument("--skip-grade", action="store_true")
    parser.add_argument("--keep-heavy-boltz", action="store_true")
    parser.add_argument(
        "--dry-run-container",
        action="store_true",
        help="Verify real obfuscated container setup, AGENTS.md, skills, and md-guard hooks with 0 API calls.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "--container-entrypoint":
        return _container_entrypoint(raw[1:])

    args = build_parser().parse_args(raw)
    tasks: list[str] = []
    if args.plan is not None:
        tasks.extend(load_plan_tasks(args.plan))
    if args.tasks:
        for t in args.tasks:
            task_family_code(t)
            if t not in tasks:
                tasks.append(t)
    if not tasks:
        print("Error: specify --plan <file.json> or --tasks <task_id ...>", file=sys.stderr)
        return 2

    run_id = args.run_id or time.strftime("vnext_%Y%m%d_%H%M%S", time.gmtime())
    base_dir = args.base_dir.expanduser().resolve()
    run_root = (args.run_root or (base_dir / "runs" / run_id)).expanduser().resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    pool_dir = (base_dir / "pool").resolve()
    pool_dir.mkdir(parents=True, exist_ok=True)

    moldarwin_root = (base_dir / "moldarwin").resolve()
    bin_dir = (base_dir / "bin").resolve()
    scripts_dir = (base_dir / "scripts").resolve()

    jobs = [(task_id, arm) for task_id in tasks for arm in args.arms]
    manifest = {
        "run_id": run_id,
        "harness_version": args.harness_version,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "timeout_s": args.timeout_s,
        "gpu_pool": args.gpu_pool,
        "min_compute_mib": args.min_compute_mib,
        "concurrency": args.concurrency,
        "tasks": tasks,
        "arms": list(args.arms),
        "dry_run_container": args.dry_run_container,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (run_root / "campaign_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    results: list[dict[str, Any]] = []
    lock = threading.Lock()
    ledger_jsonl = run_root / "results.jsonl"

    def _run_job(idx_pair: tuple[int, tuple[str, str]]) -> dict[str, Any]:
        slot_idx, (tid, arm_name) = idx_pair
        if args.stagger_s > 0 and slot_idx < max_workers:
            time.sleep(slot_idx * args.stagger_s)
        max_attempts = 1 + max(0, int(args.retry_429))
        res: dict[str, Any] = {}
        for attempt in range(1, max_attempts + 1):
            res = run_single_task_arm(
                task_id=tid,
                arm=arm_name,
                run_id=run_id,
                run_root=run_root,
                moldarwin_root=moldarwin_root,
                bin_dir=bin_dir,
                scripts_dir=scripts_dir,
                tasks_root=args.tasks_root,
                pool_dir=pool_dir,
                gpu_pool=args.gpu_pool,
                min_compute_mib=args.min_compute_mib,
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                timeout_s=args.timeout_s,
                agent_image=args.agent_image,
                oracle_image=args.oracle_image,
                eval_image=args.eval_image,
                harness_version=args.harness_version,
                codex_bin=args.codex_bin,
                codex_cfg=args.codex_cfg,
                codex_auth=args.codex_auth,
                tools_dir=args.tools_dir,
                smdd_bench_dir=args.smdd_bench_dir,
                msa_cache=args.msa_cache,
                runtime_bundle=args.runtime_bundle,
                runtime_sha256=args.runtime_sha256,
                container_user=args.container_user,
                skip_grade=args.skip_grade,
                prune_heavy=not args.keep_heavy_boltz,
                dry_run_container=args.dry_run_container,
                attempt=attempt,
                defer_grade_on_429=(attempt < max_attempts),
            )
            if args.dry_run_container or not res.get("aborted_429") or attempt >= max_attempts:
                break
            backoff = 45 * attempt
            print(
                f"[{arm_name}] {tid}: aborted by 429 Too Many Requests (attempt {attempt}/{max_attempts}), retrying cleanly after {backoff}s...",
                flush=True,
            )
            time.sleep(backoff)
        with lock:
            results.append(res)
            with ledger_jsonl.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(res, sort_keys=True) + "\n")
                stream.flush()
            status_str = (
                f"DRY_RUN rc={res['returncode']}"
                if res.get("dry_run")
                else f"status={res['status']} passed={res['passed']} admet={res['admet_calls']} boltz={res['boltz_calls']} reused={res['proxy_reused_calls']} wall={res['solver']['wall_s']}s"
            )
            print(f"[{arm_name}] {tid}: {status_str}", flush=True)
        return res

    max_workers = max(1, min(args.concurrency, len(jobs)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_job, (idx, job)) for idx, job in enumerate(jobs)]
        for fut in as_completed(futs):
            fut.result()

    by_arm: dict[str, dict[str, int]] = {}
    for item in results:
        a = item["arm"]
        stats = by_arm.setdefault(a, {"total": 0, "passed": 0})
        stats["total"] += 1
        if item.get("passed"):
            stats["passed"] += 1

    final_summary = {
        **manifest,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "by_arm": by_arm,
        "results": sorted(results, key=lambda r: (r["arm"], r["task_id"])),
    }
    (run_root / "campaign_summary.json").write_text(
        json.dumps(final_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"run_root": str(run_root), "by_arm": by_arm}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
