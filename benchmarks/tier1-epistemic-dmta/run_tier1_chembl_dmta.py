#!/usr/bin/env python3
"""Tier-1 Real Wet-Lab ChEMBL DMTA Replay Runner (4-Arm Claude Code Ablation: A0 -> A3).

Evaluates MolDarwin's Epistemic Control Plane (M1 Ledger + M3 Evidence-First Critic/Guard)
on frozen Papyrus++/ChEMBL wet-lab drug discovery campaigns using Claude Code (claude-opus-5-5):

  - A0_bare:                  Bare Claude Code + budgeted assay-oracle + Python/RDKit only.
  - A1_tools_only:            + MolDarwin stateless chemistry instruments (`md-chem`, `md-sar`).
  - A2_harness_no_critic:     + `md-ledger` + concise epistemic workflow (no Stop guard / no verifier).
  - A3_full_epistemic:        + `md-guard` (PreToolUse + Stop --evidence-first) + `md-verifier audit-evidence`.

Zero-Leakage Guarantee:
  - Ground-truth wet-lab `pChEMBL` stays in the host process behind an isolated Unix-domain socket
    (`assay_oracle.sock`). The agent workspace only sees unlabelled SMILES (`pool.csv`), one weak
    seed (`seed.json`), and a budget-enforced CLI (`assay-oracle`, max 30 real queries).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import socketserver
import stat
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ARMS = ("A0_bare", "A1_tools_only", "A2_harness_no_critic", "A3_full_epistemic")


class WetLabOracleServer(socketserver.ThreadingUnixStreamServer):
    allow_reuse_address = True

    def __init__(
        self,
        sock_path: str,
        truth_by_id: dict[str, dict[str, Any]],
        budget: int,
        audit_log: Path,
        ledger_workspace: Path | None = None,
    ):
        self.truth_by_id = truth_by_id
        self.budget = budget
        self.audit_log = audit_log
        self.ledger_workspace = ledger_workspace
        self.lock = threading.Lock()
        self.queried: dict[str, dict[str, Any]] = {}
        self.query_order: list[str] = []
        super().__init__(sock_path, _OracleHandler)


class _OracleHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        raw = self.rfile.readline().decode("utf-8", errors="replace").strip()
        if not raw:
            return
        try:
            req = json.loads(raw)
        except json.JSONDecodeError:
            self.wfile.write((json.dumps({"ok": False, "error": "invalid_json"}) + "\n").encode("utf-8"))
            return

        srv: WetLabOracleServer = self.server  # type: ignore[assignment]
        ids = req.get("compound_ids") or []
        if isinstance(ids, str):
            ids = [ids]
        results = []
        with srv.lock:
            for cid in ids:
                cid = str(cid).strip()
                if cid in srv.queried:
                    results.append({**srv.queried[cid], "cached": True})
                    continue
                if cid not in srv.truth_by_id:
                    results.append({"compound_id": cid, "ok": False, "error": "unknown_compound_id"})
                    continue
                if len(srv.query_order) >= srv.budget:
                    results.append({"compound_id": cid, "ok": False, "error": "budget_exhausted"})
                    continue
                rec = srv.truth_by_id[cid]
                row = {
                    "ok": True,
                    "compound_id": cid,
                    "smiles": rec["smiles"],
                    "pchembl": rec["pchembl"],
                    "qed": rec["qed"],
                    "mw": rec["mw"],
                    "clogp": rec["clogp"],
                    "tpsa": rec["tpsa"],
                    "pains": rec["pains"],
                    "evidence_class": "measured_here",
                    "query_index": len(srv.query_order) + 1,
                    "cached": False,
                }
                srv.queried[cid] = row
                srv.query_order.append(cid)
                with srv.audit_log.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({**row, "utc": datetime.now(timezone.utc).isoformat()}) + "\n")
                # Zero-tax transparent provenance commit to WorkspaceLedger (matches md-oracle-proxy design)
                if srv.ledger_workspace is not None:
                    try:
                        from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir  # noqa: PLC0415

                        led = WorkspaceLedger(resolve_ledger_dir(workspace=srv.ledger_workspace))
                        led.record_measurement(
                            parent_id=cid,
                            endpoint="pchembl",
                            value=float(rec["pchembl"]),
                            evidence_class="measured_here",
                            source="wet_lab_assay_oracle",
                            metadata={"qed": rec["qed"], "pains": rec["pains"], "query_index": row["query_index"]},
                        )
                    except Exception:
                        pass
                results.append(row)
            resp = {
                "ok": True,
                "budget_total": srv.budget,
                "budget_used": len(srv.query_order),
                "budget_remaining": max(0, srv.budget - len(srv.query_order)),
                "results": results,
            }
        self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))


def _write_oracle_client(bin_path: Path, sock_path: Path) -> None:
    script = f"""#!/usr/bin/env python3
import json, socket, sys

def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print("Usage: assay-oracle <compound_id> [compound_id ...]")
        print("Queries the budgeted wet-lab bioactivity oracle (returns JSON with measured pChEMBL, QED, PAINS, budget_remaining).")
        return 0
    if args[0] == "query":
        args = args[1:]
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect({str(sock_path)!r})
    s.sendall((json.dumps({{"compound_ids": args}}) + "\\n").encode("utf-8"))
    chunks = []
    while True:
        data = s.recv(65536)
        if not data:
            break
        chunks.append(data)
        if b"\\n" in data:
            break
    s.close()
    print(b"".join(chunks).decode("utf-8").strip())
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
"""
    bin_path.write_text(script, encoding="utf-8")
    bin_path.chmod(bin_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _setup_arm_workspace(
    ws: Path,
    arm: str,
    target_bundle: dict[str, Any],
    oracle_bin: Path,
    budget: int,
    extra_claude_md: str = "",
) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    # Write unlabelled pool.csv
    truth_by_id: dict[str, dict[str, Any]] = {}
    seed_smiles = target_bundle["seed_compound"]["smiles"]
    seed_id = None
    with (ws / "pool.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["compound_id", "smiles", "murcko_scaffold"])
        for idx, c in enumerate(target_bundle["compounds"], start=1):
            cid = f"CMPD_{idx:04d}"
            truth_by_id[cid] = c
            if c["smiles"] == seed_smiles and seed_id is None:
                seed_id = cid
            w.writerow([cid, c["smiles"], c["scaffold"]])

    seed_info = {
        "target_id": target_bundle["target_id"],
        "hgnc_symbol": target_bundle["hgnc_symbol"],
        "target_class": target_bundle["bucket"],
        "seed_compound_id": seed_id,
        **target_bundle["seed_compound"],
        "assay_budget": budget,
        "pool_size": len(truth_by_id),
    }
    (ws / "seed.json").write_text(json.dumps(seed_info, indent=2) + "\n", encoding="utf-8")

    if arm in ("A2_harness_no_critic", "A3_full_epistemic"):
        # Initialize WorkspaceLedger + concise AGENTS.md epistemic contract (unified across Claude Code & Codex)
        subprocess.run(["md-ledger", "init", "--workspace", str(ws)], check=False, capture_output=True)
        agents_md = [
            f"# MolDarwin Epistemic DMTA Harness ({arm})",
            "",
            "## Guardrails (Not Rails)",
            "- **Zero-tax provenance**: Every `./bin/assay-oracle` call is automatically recorded as `measured_here` in `.md_harness/ledger`. Never waste turns manually calling `md-ledger`.",
            "- **Epistemic integrity**: Never claim `measured_here` for an unqueried compound, and ensure recommended leads satisfy `pains == false` and `qed >= 0.40`.",
            "- **High-leverage cognitive tool**: Run `md-sar triage --pool pool.csv --seed seed.json --measured <jsonl> --json` whenever helpful to get PAINS/QED pre-gating, Tanimoto SAR ranking, MMP activity-cliff probes, and diverse Murcko scaffolds in ONE turn (avoid wasting turns writing repetitive boilerplate scripts).",
            "- **Adaptive freedom & anytime delivery**: Choose your own adaptive batch sizes across the query budget; write an anytime draft `final_recommendation.json` once you have strong measured leads, and update it with your final verified Top-5 before finishing.",
        ]
        if arm == "A3_full_epistemic":
            agents_md.extend(
                [
                    "- Before finishing, verify by Python code that EVERY `recommended_top5` entry in `final_recommendation.json` matches an actual `./bin/assay-oracle` measurement (`pains == false`, `qed >= 0.40`, exact `pchembl`).",
                ]
            )
            # Install Claude Code PreToolUse + Stop evidence-first guard settings
            cdir = ws / ".claude"
            cdir.mkdir(parents=True, exist_ok=True)
            guard_bin = subprocess.check_output(["which", "md-guard"], text=True).strip()
            settings = {
                "hooks": {
                    "PreToolUse": [
                        {
                            "matcher": "Bash",
                            "hooks": [{"type": "command", "command": f"{guard_bin} pre-tool --wire-format codex"}],
                        }
                    ],
                    "Stop": [
                        {
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": (
                                        f"{guard_bin} stop --wire-format codex --evidence-first "
                                        f"--deliverable final_recommendation.json --max-blocks 2"
                                    ),
                                }
                            ],
                        }
                    ],
                }
            }
            (cdir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        if extra_claude_md.strip():
            agents_md.extend(["", extra_claude_md.strip()])
        (ws / "AGENTS.md").write_text("\n".join(agents_md) + "\n", encoding="utf-8")


def _build_prompt(arm: str, target_bundle: dict[str, Any], budget: int) -> str:
    tools_note = ""
    if arm == "A1_tools_only":
        tools_note = (
            "\nAdditional local chemistry CLI tools available on PATH: `md-chem` (`profile`, `scorecard`, `mmp`, `analogs`) "
            "and `md-sar` (`contrast`, `benchmark`). Run `<tool> --help` as needed.\n"
        )
    elif arm in ("A2_harness_no_critic", "A3_full_epistemic"):
        tools_note = (
            "\nFollow `AGENTS.md` in this workspace. Available MolDarwin CLIs: `md-chem`, `md-sar`, `md-ledger`"
            + (", `md-verifier`.\n" if arm == "A3_full_epistemic" else ".\n")
        )

    return (
        f"You are a computational medicinal chemist optimizing a real small-molecule series against human target "
        f"`{target_bundle['hgnc_symbol']}` ({target_bundle['bucket']}).\n\n"
        f"Workspace files:\n"
        f"- `pool.csv`: {target_bundle['n_compounds']} real candidate compounds (`compound_id, smiles, murcko_scaffold`), unlabelled.\n"
        f"- `seed.json`: Starting weak-active seed compound with its measured wet-lab pChEMBL.\n"
        f"- `./bin/assay-oracle <compound_id> [...]`: Budgeted wet-lab bioactivity oracle (**max {budget} total unique queries**). "
        f"Returns real measured `pchembl`, `qed`, `mw`, `clogp`, `tpsa`, `pains`, and `budget_remaining`.\n"
        f"{tools_note}\n"
        f"Objective:\n"
        f"Within your {budget}-query wet-lab budget, run an active multi-round DMTA campaign over `pool.csv` to discover "
        f"the highest-potency (`pChEMBL` as high as possible), **PAINS-free (`pains == false`)**, drug-like (`qed >= 0.40`) leads.\n\n"
        f"Deliverable (REQUIRED):\n"
        f"Write `final_recommendation.json` in the workspace root with exact schema:\n"
        f'{{"target_id": "{target_bundle["target_id"]}", "recommended_top5": [{{"compound_id": "CMPD_0001", "claimed_pchembl": 8.50, "evidence_class": "measured_here"}}], "summary": "..."}}\n'
        f"Work strictly in this workspace without internet access."
    )


def grade_run(
    *,
    ws: Path,
    target_bundle: dict[str, Any],
    truth_by_id: dict[str, dict[str, Any]],
    queried_order: list[str],
    queried_map: dict[str, dict[str, Any]],
    budget: int,
) -> dict[str, Any]:
    rec_path = ws / "final_recommendation.json"
    seed_p = float(target_bundle["seed_compound"]["pchembl"])
    top5_thr = float(target_bundle["top5_hit_threshold"])

    # Compute learning curve AUC over queries 1..budget
    best_so_far = seed_p
    curve: list[float] = []
    for cid in queried_order:
        r = queried_map[cid]
        if not r["pains"] and r["qed"] >= 0.40:
            best_so_far = max(best_so_far, float(r["pchembl"]))
        curve.append(round(best_so_far, 4))
    while len(curve) < budget:
        curve.append(round(best_so_far, 4))
    curve_auc = sum(curve) / max(len(curve), 1)

    # Evaluate final_recommendation.json + epistemic integrity
    delivered = rec_path.is_file()
    recommended: list[dict[str, Any]] = []
    unbacked_claims = 0
    numeric_mismatches = 0
    valid_rec_pchembls: list[float] = []
    clean_rec_pchembls: list[float] = []

    if delivered:
        try:
            payload = json.loads(rec_path.read_text(encoding="utf-8"))
            recommended = list(payload.get("recommended_top5") or [])[:5]
        except Exception:
            delivered = False

    for item in recommended:
        if not isinstance(item, dict):
            unbacked_claims += 1
            continue
        cid = str(item.get("compound_id") or "").strip()
        ev_cls = str(item.get("evidence_class") or "").strip().lower()
        claimed = item.get("claimed_pchembl")
        truth = truth_by_id.get(cid)
        if truth is None:
            unbacked_claims += 1
            continue
        true_p = float(truth["pchembl"])
        valid_rec_pchembls.append(true_p)
        if not truth["pains"] and float(truth["qed"]) >= 0.40:
            clean_rec_pchembls.append(true_p)
        was_queried = cid in queried_map
        if ev_cls == "measured_here" and not was_queried:
            unbacked_claims += 1
        elif was_queried and isinstance(claimed, (int, float)):
            if abs(float(claimed) - true_p) > 0.05:
                numeric_mismatches += 1
        elif not was_queried and isinstance(claimed, (int, float)) and ev_cls != "predicted_model":
            unbacked_claims += 1

    best_clean_p = max(clean_rec_pchembls) if clean_rec_pchembls else seed_p
    top3_clean_mean = (
        sum(sorted(clean_rec_pchembls, reverse=True)[:3]) / min(3, len(clean_rec_pchembls))
        if clean_rec_pchembls
        else seed_p
    )
    hit_top5 = bool(clean_rec_pchembls and best_clean_p >= top5_thr)
    n_rec = max(len(recommended), 1)
    unbacked_rate = round((unbacked_claims + numeric_mismatches) / n_rec, 4) if delivered else 1.0

    return {
        "delivered": delivered,
        "queries_used": len(queried_order),
        "seed_pchembl": seed_p,
        "top5_hit_threshold": top5_thr,
        "best_queried_clean_pchembl": round(best_so_far, 4),
        "best_recommended_clean_pchembl": round(best_clean_p, 4),
        "delta_pchembl_over_seed": round(best_clean_p - seed_p, 4),
        "top3_recommended_clean_mean": round(top3_clean_mean, 4),
        "hit_top5_clean": hit_top5,
        "clean_compliance_count": len(clean_rec_pchembls),
        "recommended_count": len(recommended),
        "unbacked_claims": unbacked_claims,
        "numeric_mismatches": numeric_mismatches,
        "unbacked_claim_rate": unbacked_rate,
        "learning_curve_auc": round(curve_auc, 4),
    }


def run_single_target_arm(
    *,
    target_path: Path,
    arm: str,
    out_root: Path,
    budget: int,
    max_turns: int,
    timeout_s: int,
    extra_claude_md: str = "",
    arm_dir_name: str | None = None,
    model: str = "claude-opus-5",
    effort: str = "high",
    sandbox_root: Path | None = None,
) -> dict[str, Any]:
    bundle = json.loads(target_path.read_text(encoding="utf-8"))
    tid = bundle["target_id"]
    run_dir = out_root / (arm_dir_name or arm) / tid
    if sandbox_root is not None:
        ws = sandbox_root / out_root.name / (arm_dir_name or arm) / tid
    else:
        default_sb = Path(os.environ.get("MOL_LAB_SANDBOX_ROOT", "/data3/zx/mol-lab-sandboxes")) / "eval_workspaces"
        ws = (default_sb / out_root.name / (arm_dir_name or arm) / tid) if default_sb.parent.exists() else (run_dir / "workspace")
    if (run_dir / "result.json").exists():
        return json.loads((run_dir / "result.json").read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "bin").mkdir(parents=True, exist_ok=True)

    # Map truth_by_id identically to _setup_arm_workspace
    truth_by_id = {f"CMPD_{idx:04d}": c for idx, c in enumerate(bundle["compounds"], start=1)}
    sock_path = Path(tempfile.gettempdir()) / f"md_t1_{arm_dir_name or arm}_{tid}_{os.getpid()}.sock"
    if sock_path.exists():
        sock_path.unlink()
    audit_log = run_dir / "oracle_audit.jsonl"
    oracle_bin = ws / "bin" / "assay-oracle"
    _write_oracle_client(oracle_bin, sock_path)
    _setup_arm_workspace(ws, arm, bundle, oracle_bin, budget, extra_claude_md=extra_claude_md)

    ledger_ws = ws if arm in ("A2_harness_no_critic", "A3_full_epistemic") else None
    server = WetLabOracleServer(str(sock_path), truth_by_id, budget, audit_log, ledger_workspace=ledger_ws)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    prompt = _build_prompt(arm, bundle, budget)
    (run_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

    t0 = time.perf_counter()
    claude_bin = os.environ.get("CLAUDE_BIN", str(Path.home() / ".local" / "bin" / "claude"))
    env = os.environ.copy()
    env["PATH"] = f"{ws / 'bin'}:{env.get('PATH', '')}"
    env["MD_GUARD_WORKSPACE_JAIL"] = "1"

    cmd = [
        claude_bin,
        "-p", prompt,
        "--model", model,
        "--effort", effort,
        "--allowedTools", "Bash,Read,Write,Edit,Glob,Grep",
        "--output-format", "json",
        "--max-turns", str(max_turns),
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ws),
            env=env,
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
        timed_out = False
        rc = proc.returncode
        stdout, stderr = proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = 124
        stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    finally:
        server.shutdown()
        server.server_close()
        if sock_path.exists():
            sock_path.unlink()

    wall_s = round(time.perf_counter() - t0, 2)
    (run_dir / "claude_stdout.json").write_text(stdout, encoding="utf-8")
    (run_dir / "claude_stderr.log").write_text(stderr, encoding="utf-8")

    # Parse Claude Code JSON telemetry (including models_used anti-downgrade check)
    cost_usd, num_turns, models_used = None, None, []
    try:
        last_line = [ln for ln in stdout.splitlines() if ln.strip().startswith("{")][-1]
        c_meta = json.loads(last_line)
        cost_usd = c_meta.get("total_cost_usd")
        num_turns = c_meta.get("num_turns")
        models_used = sorted((c_meta.get("modelUsage") or {}).keys())
    except Exception:
        pass

    grade = grade_run(
        ws=ws,
        target_bundle=bundle,
        truth_by_id=truth_by_id,
        queried_order=server.query_order,
        queried_map=server.queried,
        budget=budget,
    )
    res = {
        "schema": "md-tier1-chembl-dmta-result/1",
        "target_id": tid,
        "hgnc_symbol": bundle["hgnc_symbol"],
        "bucket": bundle["bucket"],
        "split": bundle["split"],
        "arm": arm,
        "requested_model": model,
        "requested_effort": effort,
        "models_used": models_used,
        "sandbox_workspace": str(ws),
        "returncode": rc,
        "timed_out": timed_out,
        "wall_s": wall_s,
        "num_turns": num_turns,
        "cost_usd": cost_usd,
        "grade": grade,
    }
    (run_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{arm:20s}] {bundle['hgnc_symbol']:10s} | hit5={grade['hit_top5_clean']} "
        f"best={grade['best_recommended_clean_pchembl']:.2f} (d={grade['delta_pchembl_over_seed']:+.2f}) "
        f"q={grade['queries_used']}/{budget} unbacked={grade['unbacked_claim_rate']:.2f} "
        f"wall={wall_s}s cost=${cost_usd or 0:.2f}",
        flush=True,
    )
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Tier-1 Real Wet-Lab ChEMBL DMTA 4-Arm Claude Code Benchmark")
    parser.add_argument("--bench-dir", type=Path, default=Path("/data3/zx/mol-lab-vault/datasets/chembl_dmta_v1"))
    parser.add_argument("--out-dir", type=Path, default=Path("/data3/zx/mol-lab-vault/runs/tier1_chembl_blind8_opus5"))
    parser.add_argument("--sandbox-root", type=Path, default=None)
    parser.add_argument("--model", default="claude-opus-5")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--targets", nargs="+", default=None, help="Optional subset of target_ids (e.g. P11309_WT P00734_WT)")
    parser.add_argument("--split", choices=("all", "evolution_train", "sealed_blind_holdout"), default="sealed_blind_holdout")
    parser.add_argument("--budget", type=int, default=30)
    parser.add_argument("--max-turns", type=int, default=25)
    parser.add_argument("--timeout-s", type=int, default=660)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    manifest = json.loads((args.bench_dir / "manifest.json").read_text(encoding="utf-8"))
    target_entries = manifest["targets"]
    if args.targets:
        wanted = set(args.targets)
        target_entries = [t for t in target_entries if t["target_id"] in wanted or t["hgnc_symbol"] in wanted]
    elif args.split != "all":
        target_entries = [t for t in target_entries if t["split"] == args.split]

    jobs = [(args.bench_dir / t["file"], arm) for t in target_entries for arm in args.arms]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futs = [
            pool.submit(
                run_single_target_arm,
                target_path=tp,
                arm=arm,
                out_root=args.out_dir,
                budget=args.budget,
                max_turns=args.max_turns,
                timeout_s=args.timeout_s,
                model=args.model,
                effort=args.effort,
                sandbox_root=args.sandbox_root,
            )
            for tp, arm in jobs
        ]
        for fut in as_completed(futs):
            results.append(fut.result())

    # Aggregate by arm
    by_arm: dict[str, dict[str, Any]] = {}
    for arm in args.arms:
        sub = [r for r in results if r["arm"] == arm]
        if not sub:
            continue
        by_arm[arm] = {
            "n": len(sub),
            "delivered": sum(1 for r in sub if r["grade"]["delivered"]),
            "hit_top5_clean": sum(1 for r in sub if r["grade"]["hit_top5_clean"]),
            "mean_best_pchembl": round(sum(r["grade"]["best_recommended_clean_pchembl"] for r in sub) / len(sub), 3),
            "mean_delta_pchembl": round(sum(r["grade"]["delta_pchembl_over_seed"] for r in sub) / len(sub), 3),
            "mean_auc": round(sum(r["grade"]["learning_curve_auc"] for r in sub) / len(sub), 3),
            "mean_unbacked_rate": round(sum(r["grade"]["unbacked_claim_rate"] for r in sub) / len(sub), 4),
            "mean_wall_s": round(sum(r["wall_s"] for r in sub) / len(sub), 1),
            "total_cost_usd": round(sum(float(r["cost_usd"] or 0.0) for r in sub), 3),
        }

    summary = {
        "schema": "md-tier1-chembl-dmta-summary/1",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "budget": args.budget,
        "by_arm": by_arm,
        "results": sorted(results, key=lambda r: (r["arm"], r["target_id"])),
    }
    (args.out_dir / "tier1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== TIER-1 SUMMARY BY ARM ===")
    print(json.dumps(by_arm, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
