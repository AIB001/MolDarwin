"""Wire SMDD sandbox workspaces to md-harness lead-smdd, scorecard rules, and oracle_proxy."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from adapters.smdd.parse_brief import parse_smdd_brief_file
from md_harness.host.installer import install_profile
from md_harness.host.packs import load_pack, route_domain_pack
from md_harness.host.profiles import find_repo_root
from md_harness.ledger.store import WorkspaceLedger
from md_harness.verifier.gsr import compile_gsr_graph

DEFAULT_SMDD_BRIEF_PATH = "/tmp/task_description.txt"
DEFAULT_PROXY_SOCKET = "/tmp/md-oracle-proxy.sock"
DEFAULT_UPSTREAM_SOCKET = "/tmp/smdd-oracle.sock"
DEFAULT_PROXY_LEDGER_DIR = "/workspace/.md_harness/ledger"
DEFAULT_DEDUP_TOOLS = ("predict_boltz", "predict_admet")
GSO_TASK_CONTRACT_SCHEMA = "md-gso-task-contract/1"

_FAMILY_TO_DEFAULT_PACK: dict[str, str] = {
    "001_2d_pharmacophore": "pack-ligand-sar",
    "002_3d_pharmacophore": "pack-pocket-mapping",
    "003_scaffold_hopping": "pack-scaffold-hopping",
    "004_lead_optimization": "pack-lead-optimization",
    "005_fragment_assembly": "pack-fbdd",
}


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _unique_node_id(base: str, used: set[str]) -> str:
    clean = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in base).strip("_") or "node"
    cand = clean
    idx = 2
    while cand in used:
        cand = f"{clean}_{idx}"
        idx += 1
    used.add(cand)
    return cand


def compile_rules_to_gsr(
    scorecard_rules: Mapping[str, Any] | None,
    *,
    rubric_id: str = "smdd_task_rubric",
    description: str = "",
) -> dict[str, Any]:
    """Compile parsed scorecard_rules ({hard, hold, optimize}) into a pre-sealed GSR DAG."""
    rules_obj = scorecard_rules if isinstance(scorecard_rules, Mapping) else {}
    nodes: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    # 1. Hard numeric/boolean constraints -> VETO_GATE nodes
    for raw in rules_obj.get("hard") or ():
        if not isinstance(raw, Mapping):
            continue
        metric = str(raw.get("property") or raw.get("endpoint") or raw.get("metric") or "").strip()
        if not metric:
            continue
        op = str(raw.get("op") or raw.get("operator") or "==").strip().lower()
        nid = _unique_node_id(f"hard_{metric}", used_ids)
        if op == "between":
            low = raw.get("min", raw.get("low"))
            high = raw.get("max", raw.get("high"))
            if _is_finite_num(low) and _is_finite_num(high):
                nodes.append(
                    {
                        "id": nid,
                        "kind": "VETO_GATE",
                        "metric": metric,
                        "op": "between",
                        "min": float(low),
                        "max": float(high),
                    }
                )
        elif op in {"<=", "le", "lte", "<", "lt", ">=", "ge", "gte", ">", "gt"}:
            thr = raw.get("threshold", raw.get("value"))
            if _is_finite_num(thr):
                nodes.append(
                    {
                        "id": nid,
                        "kind": "VETO_GATE",
                        "metric": metric,
                        "op": op,
                        "threshold": float(thr),
                    }
                )
        elif op in {"==", "eq", "!=", "ne"}:
            thr = raw.get("threshold", raw.get("value"))
            if thr is not None and (isinstance(thr, bool) or _is_finite_num(thr) or isinstance(thr, str)):
                nodes.append(
                    {
                        "id": nid,
                        "kind": "VETO_GATE",
                        "metric": metric,
                        "op": "==" if op in {"==", "eq"} else "!=",
                        "threshold": thr,
                    }
                )
        elif op in {"in", "not_in"}:
            vals = raw.get("values", raw.get("threshold", raw.get("value")))
            if isinstance(vals, (list, tuple, set)):
                nodes.append(
                    {
                        "id": nid,
                        "kind": "VETO_GATE",
                        "metric": metric,
                        "op": op,
                        "values": list(vals),
                    }
                )

    # 2. Hold constraints -> VETO_GATE nodes
    for raw in rules_obj.get("hold") or ():
        if not isinstance(raw, Mapping):
            continue
        metric = str(raw.get("property") or raw.get("endpoint") or raw.get("metric") or "").strip()
        if not metric:
            continue
        mode = str(raw.get("tolerance_mode") or raw.get("mode") or "").strip().lower()
        op_raw = str(raw.get("op") or raw.get("operator") or "").strip().lower()
        baseline = raw.get("baseline")
        tol = raw.get("tolerance")
        low_raw = raw.get("min", raw.get("low"))
        high_raw = raw.get("max", raw.get("high"))
        nid = _unique_node_id(f"hold_{metric}", used_ids)

        if _is_finite_num(baseline) and _is_finite_num(tol):
            b_f = float(baseline)
            t_f = abs(float(tol))
            if mode in {"decrease", "decrease_only", "min", "lower"} or op_raw in {
                ">=",
                "ge",
                "gte",
                ">",
                "gt",
            }:
                bound = float(low_raw) if _is_finite_num(low_raw) else round(b_f - t_f, 6)
                nodes.append(
                    {
                        "id": nid,
                        "kind": "VETO_GATE",
                        "metric": metric,
                        "op": ">" if op_raw in {">", "gt"} else ">=",
                        "threshold": bound,
                    }
                )
            elif mode in {"increase", "increase_only", "max", "upper"} or op_raw in {
                "<=",
                "le",
                "lte",
                "<",
                "lt",
            }:
                bound = float(high_raw) if _is_finite_num(high_raw) else round(b_f + t_f, 6)
                nodes.append(
                    {
                        "id": nid,
                        "kind": "VETO_GATE",
                        "metric": metric,
                        "op": "<" if op_raw in {"<", "lt"} else "<=",
                        "threshold": bound,
                    }
                )
            else:
                low_f = float(low_raw) if _is_finite_num(low_raw) else round(b_f - t_f, 6)
                high_f = float(high_raw) if _is_finite_num(high_raw) else round(b_f + t_f, 6)
                nodes.append(
                    {
                        "id": nid,
                        "kind": "VETO_GATE",
                        "metric": metric,
                        "op": "between",
                        "min": low_f,
                        "max": high_f,
                    }
                )
        elif _is_finite_num(low_raw) and _is_finite_num(high_raw):
            nodes.append(
                {
                    "id": nid,
                    "kind": "VETO_GATE",
                    "metric": metric,
                    "op": "between",
                    "min": float(low_raw),
                    "max": float(high_raw),
                }
            )

    # 3. Optimize constraints -> VETO_GATE + PARETO_REDUCE (reducer="lcb_worst_margin")
    opt_veto_ids: list[str] = []
    pareto_inputs: list[dict[str, Any]] = []
    for raw in rules_obj.get("optimize") or ():
        if not isinstance(raw, Mapping):
            continue
        metric = str(raw.get("property") or raw.get("endpoint") or raw.get("metric") or "").strip()
        if not metric:
            continue
        direction = str(raw.get("direction") or raw.get("goal") or "").strip().lower()
        op_raw = str(raw.get("op") or raw.get("operator") or "").strip().lower()
        is_decrease = direction in {
            "decrease",
            "minimize",
            "min",
            "lower",
            "down",
            "lower_is_better",
        } or op_raw in {"<=", "<", "le", "lt"}

        baseline = raw.get("baseline")
        delta = raw.get("min_delta", raw.get("delta"))
        explicit_target = raw.get("target", raw.get("threshold"))
        target: float | None = None
        if _is_finite_num(explicit_target):
            target = round(float(explicit_target), 6)
        elif _is_finite_num(baseline) and _is_finite_num(delta):
            b_f = float(baseline)
            d_f = abs(float(delta))
            target = round(b_f - d_f if is_decrease else b_f + d_f, 6)

        if target is None:
            continue

        nid = _unique_node_id(f"opt_{metric}", used_ids)
        veto_op = (
            "<"
            if op_raw in {"<", "lt"}
            else ("<=" if is_decrease else (">" if op_raw in {">", "gt"} else ">="))
        )
        nodes.append(
            {
                "id": nid,
                "kind": "VETO_GATE",
                "metric": metric,
                "op": veto_op,
                "threshold": target,
            }
        )
        opt_veto_ids.append(nid)
        scale = abs(float(delta)) if (_is_finite_num(delta) and abs(float(delta)) > 1e-9) else 1.0
        pareto_inputs.append(
            {
                "metric": metric,
                "direction": "lower_is_better" if is_decrease else "higher_is_better",
                "target": target,
                "scale": scale,
                "weight": float(raw["weight"]) if _is_finite_num(raw.get("weight")) and float(raw["weight"]) > 0 else 1.0,
            }
        )

    output_node: str | None = None
    if pareto_inputs:
        pareto_id = _unique_node_id("pareto_objectives", used_ids)
        nodes.append(
            {
                "id": pareto_id,
                "kind": "PARETO_REDUCE",
                "reducer": "lcb_worst_margin",
                "depends_on": opt_veto_ids,
                "inputs": pareto_inputs,
            }
        )
        output_node = pareto_id

    # 4. Minimal fallback GSR graph when task has no numeric/boolean rules (e.g., 001 / 002)
    if not nodes:
        nodes.append(
            {
                "id": "veto_deliverable_valid",
                "kind": "VETO_GATE",
                "metric": "deliverable_valid",
                "op": "==",
                "threshold": True,
            }
        )

    return compile_gsr_graph(
        {
            "rubric_id": rubric_id,
            "description": description,
            "nodes": nodes,
            "output_node": output_node,
        }
    )


def _build_gso_task_contract(
    *,
    spec: Mapping[str, Any],
    task_id: str | None,
    route_status: str,
    ood_reasons: list[str],
    active_pack: str | None,
    active_pack_generation: str | None,
    executor_model: str | None,
    eval_graph: Mapping[str, Any],
) -> dict[str, Any]:
    family = str(spec.get("task_family") or "unknown")
    deliverable = dict(spec.get("deliverable") or {})
    out_file = str(deliverable.get("file_path") or "solution.smi")
    inputs = list(spec.get("inputs") or ())
    geometry = dict(spec.get("geometry") or {})

    preconditions: list[dict[str, Any]] = [
        {"id": f"input_exists:{inp}", "kind": "input_file_non_empty", "target": str(inp)}
        for inp in inputs
    ]
    preconditions.append(
        {
            "id": "deliverable_contract_declared",
            "kind": "deliverable_schema",
            "target": out_file,
            "format": deliverable.get("format", "unknown"),
        }
    )
    if geometry.get("pocket_residues"):
        preconditions.append(
            {
                "id": "pocket_frame_declared",
                "kind": "receptor_pocket_residues",
                "residue_count": len(geometry["pocket_residues"]),
            }
        )
    if geometry.get("fragments"):
        preconditions.append(
            {
                "id": "fragments_declared",
                "kind": "fragment_3d_poses",
                "fragment_count": len(geometry["fragments"]),
            }
        )

    postcondition_gates: list[dict[str, Any]] = []
    for node in eval_graph.get("nodes") or ():
        if not isinstance(node, Mapping) or node.get("kind") != "VETO_GATE":
            continue
        gate: dict[str, Any] = {
            "node_id": node["id"],
            "metric": node["metric"],
            "op": node["op"],
        }
        for key in ("threshold", "min", "max", "values"):
            if key in node:
                gate[key] = node[key]
        postcondition_gates.append(gate)

    uses_oracles = family.startswith(("003_", "004_", "005_"))
    if uses_oracles:
        budget_funnel: dict[str, Any] = {
            "uses_oracles": True,
            "stages": [
                {"stage": "tier0_local_chemistry_and_geometry", "cost": "free_cpu", "max_wall_s": 25},
                {"stage": "tier1_admet_oracle", "tool": "predict_admet", "max_calls": 15},
                {"stage": "tier2_boltz_cofolding_oracle", "tool": "predict_boltz", "max_calls": 8},
            ],
            "reserve_for_orthogonal_pivot": {"admet_calls": 3, "boltz_calls": 2},
        }
    else:
        budget_funnel = {
            "uses_oracles": False,
            "stages": [
                {"stage": "tier0_local_chemistry_and_geometry", "cost": "free_cpu"},
                {"stage": "tier1_local_cross_validation_and_stress_test", "cost": "free_cpu"},
            ],
            "reserve_for_orthogonal_pivot": {},
        }

    return {
        "schema": GSO_TASK_CONTRACT_SCHEMA,
        "task_id": spec.get("task_id") or task_id,
        "task_family": family,
        "route_status": route_status,
        "ood_reasons": list(ood_reasons),
        "active_pack": active_pack,
        "active_pack_generation": active_pack_generation,
        "executor_model": executor_model,
        "deliverable": deliverable,
        "gsr_graph_sha256": eval_graph["graph_sha256"],
        "falsifiable_preconditions": preconditions,
        "postcondition_gates": postcondition_gates,
        "budget_funnel": budget_funnel,
    }


def render_smdd_invariant_briefing(
    spec: dict[str, Any],
    *,
    pack_id: str | None = None,
    pack_generation: str | None = None,
    verifier_cli: str | None = None,
) -> str:
    """Generate a concise 6-line invariant briefing for an SMDD sandbox run (zero SOP bloat)."""
    family = spec.get("task_family", "unknown")
    deliverable = spec.get("deliverable", {})
    out_file = deliverable.get("file_path", "solution.smi")
    rules = spec.get("scorecard_rules", {})
    n_opt = len(rules.get("optimize", []))
    n_hold = len(rules.get("hold", []))
    n_hard = len(rules.get("hard", []))
    inputs = ", ".join(spec.get("inputs", [])) or "workspace inputs"
    pack_tag = f" | active_pack: {pack_id}@{pack_generation or 'gen1'}" if pack_id else ""
    verify_hint = f" Verify via `{verifier_cli}` before finishing." if verifier_cli else ""

    uses_oracles = family.startswith(("003_", "004_", "005_"))
    step4 = (
        "4. Screen cheap local chemistry/3D geometry (<=25s cap) before calling smdd-admet or smdd-boltz."
        if uses_oracles
        else "4. Ground rules/coordinates in target chemistry & geometry and stress-test locally before delivery."
    )
    step5 = (
        f"5. Reserve enough oracle budget and wall time to test an orthogonal replacement on failure.{verify_hint}"
        if uses_oracles
        else f"5. Avoid overfitting to small panels or blind argmax heuristics.{verify_hint}"
    )

    lines = [
        f"1. Task: {family}{pack_tag} | inputs: {inputs} | deliverable: {out_file}.",
        f"2. Parsed gates (.md_harness/scorecard_rules.json): optimize={n_opt}, hold={n_hold}, hard={n_hard}.",
        "3. Follow the Active Domain Pack protocol in AGENTS.md & .agents/skills/ on Turn 1; separate measured_here from predicted_model.",
        step4,
        step5,
        f"6. Maintain the best verified, schema-valid {out_file} on disk and update only on strictly better measurements.",
    ]
    return "\n".join(lines) + "\n"


def build_oracle_proxy_config(
    *,
    listen_socket: str = DEFAULT_PROXY_SOCKET,
    upstream_socket: str = DEFAULT_UPSTREAM_SOCKET,
    audit_log: str | Path = "/tmp/md-oracle-proxy-reuse.jsonl",
    ledger_dir: str | Path | None = DEFAULT_PROXY_LEDGER_DIR,
    dedup_tools: tuple[str, ...] = DEFAULT_DEDUP_TOOLS,
    ready_file: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a generic md-oracle-proxy launch specification for SMDD sandboxes."""
    audit_path = str(audit_log)
    ledger_path = str(ledger_dir) if ledger_dir is not None else None
    defaults_by_tool = {"predict_boltz": {"num_samples": 10}}
    required_fields_by_tool = {
        "predict_boltz": ["binding_probability", "affinity_pred_value"],
    }
    command = [
        "md-oracle-proxy",
        "serve",
        "--listen",
        listen_socket,
        "--upstream",
        upstream_socket,
        "--audit-log",
        audit_path,
    ]
    if ledger_path is not None:
        command.extend(["--ledger-dir", ledger_path])
    command.extend(
        [
            "--dedup-tools",
            ",".join(dedup_tools),
            "--defaults-json",
            json.dumps(defaults_by_tool, separators=(",", ":"), sort_keys=True),
            "--required-fields-json",
            json.dumps(required_fields_by_tool, separators=(",", ":"), sort_keys=True),
            "--budget-field",
            "budget_remaining",
        ]
    )
    if ready_file is not None:
        command.extend(["--ready-file", str(ready_file)])

    env: dict[str, str] = {
        "SMDD_ORACLE_SOCKET": listen_socket,
        "MD_ORACLE_PROXY_SOCKET": listen_socket,
        "MD_ORACLE_PROXY_AUDIT_LOG": audit_path,
    }
    if ledger_path is not None:
        env["MD_ORACLE_PROXY_LEDGER_DIR"] = ledger_path

    return {
        "schema": "md-smdd-oracle-proxy/1",
        "listen_socket": listen_socket,
        "upstream_socket": upstream_socket,
        "audit_log": audit_path,
        "ledger_dir": ledger_path,
        "dedup_tools": list(dedup_tools),
        "defaults_by_tool": defaults_by_tool,
        "required_fields_by_tool": required_fields_by_tool,
        "command": command,
        "env": env,
    }


def setup_smdd_task(
    *,
    target: Path | str,
    brief_path: Path | str = DEFAULT_SMDD_BRIEF_PATH,
    host: str = "codex",
    codex_home: Path | str | None = None,
    repo_root: Path | str | None = None,
    task_id: str | None = None,
    pack_name: str | None = None,
    auto_pack: bool = True,
    executor_model: str | None = None,
    listen_socket: str = DEFAULT_PROXY_SOCKET,
    upstream_socket: str = DEFAULT_UPSTREAM_SOCKET,
) -> dict[str, Any]:
    """Initialize an SMDD sandbox workspace with lead-smdd + routed Domain Pack, GSO/GSR contract, and proxy config."""
    target_path = Path(target).expanduser().resolve()
    root = find_repo_root(repo_root)
    spec = parse_smdd_brief_file(brief_path, task_id=task_id)

    resolved_pack = pack_name
    route_info: dict[str, Any] | None = None
    if resolved_pack is None and auto_pack:
        brief_txt = Path(brief_path).read_text(encoding="utf-8") if Path(brief_path).is_file() else ""
        route_info = route_domain_pack(
            input_files=spec.get("inputs") or (),
            brief_text=brief_txt,
            deliverable=str((spec.get("deliverable") or {}).get("file_path") or ""),
            repo_root=root,
        )
        if route_info.get("route_status") == "OOD_UNSPANNED":
            resolved_pack = None
        elif route_info.get("pack_id"):
            resolved_pack = str(route_info["pack_id"])
        elif route_info.get("error") == "NO_PACKS_FOUND":
            resolved_pack = _FAMILY_TO_DEFAULT_PACK.get(spec.get("task_family", ""))

    installed_exec_model: str | None = None
    cleaned_exec = (
        executor_model.strip()
        if isinstance(executor_model, str) and executor_model.strip()
        else None
    )
    if cleaned_exec is not None and (root / "profiles" / "executors" / f"{cleaned_exec}.json").is_file():
        installed_exec_model = cleaned_exec

    install_manifest = install_profile(
        host=host,
        profile_name="lead-smdd",
        target=target_path,
        pack_name=resolved_pack,
        executor_model=installed_exec_model,
        codex_home=codex_home,
        repo_root=root,
    )

    pack_gen: str | None = None
    verifier_cli: str | None = None
    if resolved_pack:
        pk = load_pack(resolved_pack, repo_root=root)
        pack_gen = pk.generation
        verifier_cli = pk.verifier_cli

    md_dir = target_path / ".md_harness"
    md_dir.mkdir(parents=True, exist_ok=True)

    spec_path = md_dir / "smdd_task_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    rules_path = md_dir / "scorecard_rules.json"
    rules_path.write_text(
        json.dumps(spec["scorecard_rules"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    rubric_id = str(spec.get("task_id") or task_id or spec.get("task_family") or "smdd_task")
    eval_graph = compile_rules_to_gsr(
        spec["scorecard_rules"],
        rubric_id=rubric_id,
        description=f"Pre-sealed GSR rubric for {rubric_id} ({spec['task_family']})",
    )
    eval_graph_path = md_dir / "eval_graph.json"
    eval_graph_path.write_text(
        json.dumps(eval_graph, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if route_info is not None:
        route_status = str(
            route_info.get("route_status")
            or ("SPANNED_MATCH" if resolved_pack else "OOD_UNSPANNED")
        )
        ood_reasons = list(route_info.get("ood_reasons") or [])
    elif resolved_pack is not None:
        route_status = "EXPLICIT_PACK"
        ood_reasons = []
    else:
        route_status = "BASELINE_UNPACKED"
        ood_reasons = []

    task_contract = _build_gso_task_contract(
        spec=spec,
        task_id=task_id,
        route_status=route_status,
        ood_reasons=ood_reasons,
        active_pack=resolved_pack,
        active_pack_generation=pack_gen,
        executor_model=installed_exec_model or cleaned_exec,
        eval_graph=eval_graph,
    )
    task_contract_path = md_dir / "task_contract.json"
    task_contract_path.write_text(
        json.dumps(task_contract, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    ledger = WorkspaceLedger.for_workspace(target_path)
    ledger.init()
    sealed_contract = ledger.set_evaluation_contract(task_contract, overwrite=True)

    briefing_text = render_smdd_invariant_briefing(
        spec,
        pack_id=resolved_pack,
        pack_generation=pack_gen,
        verifier_cli=verifier_cli,
    )
    briefing_path = md_dir / "smdd_briefing.txt"
    briefing_path.write_text(briefing_text, encoding="utf-8")

    proxy_cfg = build_oracle_proxy_config(
        listen_socket=listen_socket,
        upstream_socket=upstream_socket,
        audit_log=str(md_dir / "oracle_proxy_reuse.jsonl"),
    )
    proxy_path = md_dir / "oracle_proxy.json"
    proxy_path.write_text(json.dumps(proxy_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "ok": True,
        "host": host,
        "profile": "lead-smdd",
        "pack_id": resolved_pack,
        "pack_generation": pack_gen,
        "executor_model": installed_exec_model or cleaned_exec,
        "installed_executor_profile": installed_exec_model,
        "route_status": route_status,
        "ood_reasons": ood_reasons,
        "route_info": route_info,
        "target": str(target_path),
        "task_family": spec["task_family"],
        "install_manifest": install_manifest["manifest_path"],
        "task_spec_path": str(spec_path),
        "scorecard_rules_path": str(rules_path),
        "eval_graph_path": str(eval_graph_path),
        "gsr_graph_sha256": eval_graph["graph_sha256"],
        "task_contract_path": str(task_contract_path),
        "contract_sha256": sealed_contract["contract_sha256"],
        "ledger_dir": str(ledger.root),
        "briefing_path": str(briefing_path),
        "briefing_lines": len(briefing_text.splitlines()),
        "oracle_proxy_config_path": str(proxy_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smdd-setup-task",
        description="Initialize an SMDD sandbox workspace with lead-smdd profile and parsed rules.",
    )
    parser.add_argument("--target", type=Path, required=True, help="Sandbox workspace directory")
    parser.add_argument(
        "--brief",
        type=Path,
        default=Path(DEFAULT_SMDD_BRIEF_PATH),
        help="Path to public SMDD task_description.txt",
    )
    parser.add_argument("--host", choices=("codex", "claude"), default="codex", help="Target host")
    parser.add_argument("--codex-home", type=Path, default=None, help="Optional CODEX_HOME dir")
    parser.add_argument("--repo-root", type=Path, default=None, help="Optional moldarwin root")
    parser.add_argument("--task-id", default=None, help="Optional SMDD task identifier")
    parser.add_argument("--executor-model", default=None, help="Optional EASE executor model name")
    parser.add_argument("--listen-socket", default=DEFAULT_PROXY_SOCKET, help="Proxy socket path")
    parser.add_argument(
        "--upstream-socket", default=DEFAULT_UPSTREAM_SOCKET, help="Upstream oracle socket path"
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = setup_smdd_task(
        target=args.target,
        brief_path=args.brief,
        host=args.host,
        codex_home=args.codex_home,
        repo_root=args.repo_root,
        task_id=args.task_id,
        executor_model=args.executor_model,
        listen_socket=args.listen_socket,
        upstream_socket=args.upstream_socket,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            f"SMDD workspace ready ({result['task_family']}) at {result['target']} "
            f"[profile={result['profile']}, host={result['host']}]"
        )
        print(f"  rules:    {result['scorecard_rules_path']}")
        print(f"  gsr:      {result['eval_graph_path']}")
        print(f"  contract: {result['task_contract_path']}")
        print(f"  briefing: {result['briefing_path']} ({result['briefing_lines']} lines)")
        print(f"  proxy:    {result['oracle_proxy_config_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
