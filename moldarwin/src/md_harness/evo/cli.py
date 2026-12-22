"""CLI entrypoint for `md-evo` (MolDarwin-Evo: ACE Playbook + GEPA Pareto + SkillAdam + Meta-Harness)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from md_harness.evo.ease_calibrator import calibrate_executor_profile_from_traces
from md_harness.evo.pareto import (
    load_archive,
    save_archive,
    upsert_archive_variant,
)
from md_harness.evo.physics_rsi import run_multilevel_physics_rsi
from md_harness.evo.playbook import (
    DomainPlaybook,
    apply_delta_ops,
    compile_playbook_to_pack,
    crossover_playbooks,
    load_playbook,
    playbook_proposal_id,
    verify_playbook_delta,
)
from md_harness.evo.reflector import reflect_on_runs, select_micro_batch
from md_harness.evo.sesa import (
    evaluate_evolink_stream,
    generate_weak_boundary_challenges,
)
from md_harness.evo.sleep_gc import run_sleep_gc
from md_harness.evo.sop_compiler import (
    extract_recurring_sop_candidates,
    recommend_scientific_tools,
    validate_tool_ontology_dag,
)
from md_harness.evo.wiki import (
    load_physics_wiki,
    save_physics_wiki,
    upsert_wiki_from_reflection,
    validate_playbook_against_wiki,
)
from md_harness.host.packs import list_packs, load_executor_profile
from md_harness.host.profiles import find_repo_root
from md_harness.rsi.casebook import query_casebook

_DEFAULT_GUARD_TERM_PAIRS: tuple[tuple[str, str], ...] = (
    ("/tmp/", "task_description.txt"),
    ("smdd-", "admet"),
    ("smdd-", "boltz"),
    ("lead-", "rounds"),
    ("next_", "assay"),
)


def _effective_forbidden_terms(
    extra_terms: list[str] | tuple[str, ...] = (),
    playbook: DomainPlaybook | None = None,
) -> list[str]:
    terms: list[str] = ["".join(pair) for pair in _DEFAULT_GUARD_TERM_PAIRS]
    if playbook is not None and isinstance(playbook.reflector_rules, dict):
        rule_terms = playbook.reflector_rules.get("forbidden_terms") or ()
        if isinstance(rule_terms, (list, tuple)):
            terms.extend(str(t).strip() for t in rule_terms if str(t).strip())
    terms.extend(str(t).strip() for t in extra_terms if str(t).strip())
    return list(dict.fromkeys(terms))


def _load_json_or_jsonl_episodes(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    parsed = json.loads(text)
    if isinstance(parsed, list):
        return [dict(x) for x in parsed if isinstance(x, dict)]
    if isinstance(parsed, dict):
        for key in ("episodes", "stream_episodes", "stream", "items"):
            if isinstance(parsed.get(key), list):
                return [dict(x) for x in parsed[key] if isinstance(x, dict)]
        return [parsed]
    raise ValueError(f"Expected JSON list/object or JSONL in {path}")


def _load_baseline_stateless_map(path: Path) -> dict[str, bool]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
        return {
            str(r.get("task_id") or r.get("episode_id") or r.get("id")): bool(r.get("passed"))
            for r in rows
            if isinstance(r, dict) and (r.get("task_id") or r.get("episode_id") or r.get("id"))
        }
    parsed = json.loads(text)
    if isinstance(parsed, dict):
        if "baseline_stateless" in parsed and isinstance(parsed["baseline_stateless"], dict):
            return {str(k): bool(v) for k, v in parsed["baseline_stateless"].items()}
        if all(isinstance(v, (bool, int)) for v in parsed.values()):
            return {str(k): bool(v) for k, v in parsed.items()}
    if isinstance(parsed, list):
        return {
            str(r.get("task_id") or r.get("episode_id") or r.get("id")): bool(r.get("passed"))
            for r in parsed
            if isinstance(r, dict) and (r.get("task_id") or r.get("episode_id") or r.get("id"))
        }
    raise ValueError(f"Unsupported baseline-stateless JSON format in {path}")


def _emit(payload: dict[str, Any], as_json: bool, lines: list[str]) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for ln in lines:
            print(ln)


def _emit_proposal(candidate: DomainPlaybook, pack_dir: Path, as_json: bool) -> int:
    proposal_id = playbook_proposal_id(candidate, pack_dir)
    _emit(
        {"ok": True, "proposal_id": proposal_id, "candidate": candidate.to_dict()},
        as_json, [f"--proposal-id {proposal_id}"],
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-evo",
        description="Lightweight Domain-Scoped Darwinian Evolution Engine (GEPA + ACE + Meta-Harness + SkillAdam).",
    )
    parser.add_argument("--json", action="store_true", dest="json_global", help="Emit JSON output")
    sub = parser.add_subparsers(dest="command", required=True)

    p_comp = sub.add_parser("compile", help="Compile packs/<id>/playbook.json -> SKILL.md & pack.json")
    p_comp.add_argument("--pack", default=None, help="Domain Pack ID (default: all packs with playbook.json)")
    p_comp.add_argument("--repo-root", type=Path, default=None)
    p_comp.add_argument("--json", action="store_true")

    p_ing = sub.add_parser("ingest", help="Reflect on real run dir(s) and upsert variant into Pareto archive")
    p_ing.add_argument("--pack", required=True, help="Domain Pack ID")
    p_ing.add_argument("--variant", required=True, help="Variant ID (e.g. gen0, gen1, v3_xover)")
    p_ing.add_argument("--parent", action="append", default=[], help="Parent variant ID(s)")
    p_ing.add_argument("--run-dir", nargs="+", type=Path, required=True, help="Run directory path(s)")
    p_ing.add_argument("--arm", default="md_vnext_lead_smdd", help="Arm name to ingest")
    p_ing.add_argument("--notes", default="", help="Optional summary notes")
    p_ing.add_argument("--code-mutation", action="append", default=[], help="Optional code/instrument mutation note")
    p_ing.add_argument("--snapshot-playbook", action="store_true", help="Attach current playbook.json snapshot")
    p_ing.add_argument("--no-update-wiki", action="store_true", help="Do not distill findings into physics_wiki.json")
    p_ing.add_argument("--repo-root", type=Path, default=None)
    p_ing.add_argument("--json", action="store_true")

    p_stat = sub.add_parser("status", help="Inspect Pareto frontier, volatility damping, and crossover candidates")
    p_stat.add_argument("--pack", default=None, help="Domain Pack ID (default: all packs)")
    p_stat.add_argument("--repo-root", type=Path, default=None)
    p_stat.add_argument("--json", action="store_true")

    p_mp = sub.add_parser("micro-plan", help="Emit highest-gradient 2-fail + 1-sentinel micro-batch plan JSON")
    p_mp.add_argument("--pack", required=True, help="Domain Pack ID")
    p_mp.add_argument("--n-fail", type=int, default=2, help="Number of borderline failing tasks (default: 2)")
    p_mp.add_argument("--n-sentinel", type=int, default=1, help="Number of passing sentinel tasks (default: 1)")
    p_mp.add_argument("--out", type=Path, default=None, help="Optional output plan JSON file path")
    p_mp.add_argument("--repo-root", type=Path, default=None)
    p_mp.add_argument("--json", action="store_true")

    p_ev = sub.add_parser("evolve", help="Apply bounded ACE delta ops or GEPA Pareto crossover and recompile pack")
    p_ev.add_argument("--pack", required=True, help="Domain Pack ID")
    p_ev.add_argument("--new-variant", required=True, help="New child variant ID")
    p_ev.add_argument("--delta-file", type=Path, default=None, help="JSON file containing list of delta ops")
    p_ev.add_argument("--crossover", nargs=2, metavar=("PARENT_A", "PARENT_B"), default=None, help="Two archive variant IDs to crossover")
    p_ev.add_argument("--override-json", default=None, help="Optional JSON object {bullet_id: merged_text} for crossover conflicts")
    p_ev.add_argument("--max-edits", type=int, default=None, help="Override SkillAdam volatility max_edits cap")
    p_ev.add_argument("--casebook", type=Path, default=None, help="Optional SIM casebook.jsonl path (default: <repo-root>/packs/casebook.jsonl)")
    p_ev.add_argument("--problem-class", default=None, help="Optional SIM problem class for prior REJECT check")
    p_ev.add_argument("--model", default=None, help="Optional executor model name for SIM casebook check")
    p_ev.add_argument("--strict-casebook", action="store_true", help="Block repeat mutation when prior REJECT exists for (pack, problem-class, model)")
    p_ev.add_argument("--forbidden-term", action="append", default=[], help="Extra forbidden term for VerMem gate (repeatable)")
    p_ev.add_argument("--max-skill-lines", type=int, default=60, help="Max compiled SKILL.md line budget (default: 60)")
    p_ev.add_argument("--repo-root", type=Path, default=None)
    p_ev.add_argument("--json", action="store_true")

    p_prom = sub.add_parser(
        "promote-pool",
        help="Promote a validated exploration bullet (SkillNEO/DecentMem) to exploitation and recompile pack",
    )
    p_prom.add_argument("--pack", required=True, help="Domain Pack ID")
    p_prom.add_argument("--bullet-id", required=True, help="Exploration bullet ID to promote")
    p_prom.add_argument("--new-variant", default=None, help="Optional new variant ID after promotion")
    p_prom.add_argument("--forbidden-term", action="append", default=[], help="Extra forbidden term for VerMem gate (repeatable)")
    p_prom.add_argument("--max-skill-lines", type=int, default=60, help="Max compiled SKILL.md line budget (default: 60)")
    p_prom.add_argument("--repo-root", type=Path, default=None)
    p_prom.add_argument("--json", action="store_true")
    for command in (p_comp, p_ev, p_prom):
        command.add_argument(
            "--admission-receipt", type=Path,
            help="Signed md-rsi record-decision log for the exact proposal (MD_RSI_SIGNING_KEY)",
        )
    for command in (p_ev, p_prom):
        command.add_argument(
            "--proposal-only", action="store_true",
            help="Print the exact candidate and --proposal-id for independent evaluation without writing",
        )

    p_cov = sub.add_parser(
        "coverage",
        help="Classify playbook bullets against run traces (SkillPlumber coverage + SkillCoach)",
    )
    p_cov.add_argument("--pack", required=True, help="Domain Pack ID")
    p_cov.add_argument("--run-dir", nargs="+", type=Path, required=True, help="Run directory path(s)")
    p_cov.add_argument("--arm", default="md_vnext_lead_smdd", help="Arm name to inspect")
    p_cov.add_argument("--repo-root", type=Path, default=None)
    p_cov.add_argument("--json", action="store_true")

    p_vd = sub.add_parser(
        "verify-delta",
        help="VerMem pre-write gate for bounded ACE delta ops before mutating a playbook",
    )
    p_vd.add_argument("--pack", required=True, help="Domain Pack ID")
    p_vd.add_argument("--delta-file", type=Path, required=True, help="JSON file with delta ops")
    p_vd.add_argument(
        "--forbidden-term",
        action="append",
        default=[],
        help="Benchmark/forbidden term that must not appear (repeatable)",
    )
    p_vd.add_argument("--max-skill-lines", type=int, default=60)
    p_vd.add_argument("--repo-root", type=Path, default=None)
    p_vd.add_argument("--json", action="store_true")

    p_sgc = sub.add_parser(
        "sleep-gc",
        help="Offline SkillOps sleep-phase GC: SkillProx LOO, LOTS, counterfactual ablation, and FitText hints",
    )
    p_sgc.add_argument("--pack", required=True, help="Domain Pack ID")
    p_sgc.add_argument("--reflection-report", type=Path, default=None)
    p_sgc.add_argument("--tool-usage-log", nargs="+", type=Path, default=None)
    p_sgc.add_argument(
        "--ablation-log",
        nargs="+",
        type=Path,
        default=None,
        help="Optional controlled counterfactual sandbox ablation pair JSON/JSONL file(s)",
    )
    p_sgc.add_argument("--repo-root", type=Path, default=None)
    p_sgc.add_argument("--json", action="store_true")

    p_sesa = sub.add_parser(
        "sesa-challenge",
        help="Generate SESA weak-boundary adversarial task perturbations for targeted skill/tool evolution",
    )
    p_sesa.add_argument("--pack", required=True, help="Domain Pack ID")
    p_sesa.add_argument("--coverage-report", type=Path, default=None, help="Optional coverage/reflection JSON path")
    p_sesa.add_argument("--failure-summary", type=Path, default=None, help="Optional failure summary/diagnosis JSON path")
    p_sesa.add_argument("--casebook", type=Path, default=None, help="Optional SIM casebook.jsonl path")
    p_sesa.add_argument("--max-challenges", type=int, default=4, help="Max adversarial challenges to emit (default: 4)")
    p_sesa.add_argument("--out", type=Path, default=None, help="Optional output challenge plan JSON path")
    p_sesa.add_argument("--repo-root", type=Path, default=None)
    p_sesa.add_argument("--json", action="store_true")

    p_stream = sub.add_parser(
        "eval-stream",
        help="Audit an ordered stateful EvoLink-Bench task stream for negative transfer & clean recovery",
    )
    p_stream.add_argument(
        "--stream",
        "--episodes",
        dest="stream",
        type=Path,
        required=True,
        help="JSON or JSONL file of ordered stream episodes",
    )
    p_stream.add_argument(
        "--baseline-stateless",
        type=Path,
        default=None,
        help="Optional JSON/JSONL stateless baseline outcomes ({task_id: bool} or episode list)",
    )
    p_stream.add_argument(
        "--fail-on-contamination",
        action="store_true",
        help="Exit with rc=1 when NEGATIVE_TRANSFER_DETECTED",
    )
    p_stream.add_argument("--out", type=Path, default=None, help="Optional output JSON file")
    p_stream.add_argument("--json", action="store_true")

    p_wiki = sub.add_parser(
        "wiki",
        help="Inspect, validate, or distill trajectory findings into packs/<id>/physics_wiki.json",
    )
    p_wiki.add_argument("--pack", required=True, help="Domain Pack ID")
    p_wiki.add_argument("--reflection-report", type=Path, default=None, help="Optional reflection JSON to distill")
    p_wiki.add_argument("--validate", action="store_true", help="Validate playbook knowledge_refs against physics_wiki.json")
    p_wiki.add_argument("--repo-root", type=Path, default=None)
    p_wiki.add_argument("--json", action="store_true")

    p_sop = sub.add_parser(
        "extract-sop",
        help="Extract recurring AST-cloned scratch scripts & pipelines as SOP tool candidates",
    )
    p_sop.add_argument("sources", nargs="+", type=Path, help="Run directories, trace JSONLs, or Python script files")
    p_sop.add_argument("--min-task-support", type=int, default=2, help="Min distinct tasks supporting SOP (default: 2)")
    p_sop.add_argument("--min-lines", type=int, default=10, help="Min script non-empty lines (default: 10)")
    p_sop.add_argument("--max-interface-params", type=int, default=6, help="MCP-GRANITE max parameter cap (default: 6)")
    p_sop.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    p_sop.add_argument("--json", action="store_true")

    p_rec_tools = sub.add_parser(
        "recommend-tools",
        help="Recommend ontology-gated scientific tools ranked by UCB exploration-exploitation",
    )
    p_rec_tools.add_argument(
        "--artifact",
        action="append",
        required=True,
        help="Available workspace artifact filename or canonical tag (repeatable)",
    )
    p_rec_tools.add_argument("--history", type=Path, default=None, help="Optional JSON/JSONL tool reward history")
    p_rec_tools.add_argument("--exploration-c", type=float, default=0.7, help="UCB exploration coefficient (default: 0.7)")
    p_rec_tools.add_argument("--json", action="store_true")

    p_phys = sub.add_parser(
        "physics-rsi",
        help="Run orthogonal L0->L1->L2->L3 physics-grounded RSI over PRISM/DMTA ledgers & campaigns",
    )
    p_phys.add_argument(
        "--ledger-dir",
        action="append",
        default=[],
        type=Path,
        help="WorkspaceLedger directory (repeatable)",
    )
    p_phys.add_argument(
        "--campaign",
        action="append",
        default=[],
        type=Path,
        help="DMTA campaign directory or report JSON path (repeatable)",
    )
    p_phys.add_argument(
        "--handoff",
        action="append",
        default=[],
        type=Path,
        help="prism-to-cat / cat-to-prism / PRISM summary JSON path (repeatable)",
    )
    p_phys.add_argument("--pack", default="pack-lead-optimization", help="Target Domain Pack ID")
    p_phys.add_argument("--output-dir", type=Path, default=None, help="Optional output directory for L0..L3 artifacts")
    p_phys.add_argument(
        "--levels",
        nargs="+",
        default=["L1", "L2", "L3"],
        help="Active RSI levels to run (e.g. L1 L2 L3 or L1,L2)",
    )
    p_phys.add_argument("--apply-l1", action="store_true", help="Persist L1 wiki & VerMem-verified playbook delta to pack")
    p_phys.add_argument("--new-variant", default=None, help="Optional new variant ID when --apply-l1 is set")
    p_phys.add_argument("--min-l1-support", type=int, default=2, help="Min cross-instance support for L1 wiki distillation")
    p_phys.add_argument("--min-l2-pairs", type=int, default=3, help="Min converged pairs for L2 conformal router calibration")
    p_phys.add_argument("--score-key", default="score", help="Upstream score key for L2 calibration")
    p_phys.add_argument(
        "--lower-is-better",
        action="store_true",
        default=True,
        help="Treat lower upstream scores as more favorable (default: True for kcal/mol)",
    )
    p_phys.add_argument(
        "--higher-is-better",
        action="store_true",
        help="Treat higher upstream scores as more favorable",
    )
    p_phys.add_argument("--gsr-graph", type=Path, default=None, help="Optional base GSR graph JSON for L3 RuHarness")
    p_phys.add_argument("--repo-root", type=Path, default=None)
    p_phys.add_argument("--json", action="store_true")

    p_cal_exec = sub.add_parser(
        "calibrate-executor",
        help="Online EASE executor behavioral profiler tuning max_turns & concise steering directives",
    )
    p_cal_exec.add_argument(
        "--executor-model",
        required=True,
        help="Executor model name in profiles/executors/ or path to executor profile JSON",
    )
    p_cal_exec.add_argument(
        "--trace",
        action="append",
        nargs="+",
        required=True,
        type=Path,
        help="Run directory, trace events JSONL, or episode JSON/JSONL path(s)",
    )
    p_cal_exec.add_argument("--max-directives", type=int, default=3, help="Max steering directives to synthesize (default: 3)")
    p_cal_exec.add_argument("--out", type=Path, default=None, help="Optional output path for calibrated executor profile JSON")
    p_cal_exec.add_argument("--repo-root", type=Path, default=None)
    p_cal_exec.add_argument("--json", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(getattr(args, "json", False) or args.json_global)

    try:
        if args.command == "eval-stream":
            stream_eps = _load_json_or_jsonl_episodes(args.stream)
            stateless_map = (
                _load_baseline_stateless_map(args.baseline_stateless)
                if args.baseline_stateless is not None
                else None
            )
            report = evaluate_evolink_stream(stream_eps, baseline_stateless=stateless_map)
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(
                    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            lines = [
                f"EvoLink-Bench stream: verdict={report['contamination_verdict']} "
                f"pass_rate={report['stream_pass_rate']:.3f} "
                f"neg_transfer={report['negative_transfer_count']}/{report['total_episodes']} "
                f"clean_recovery={report['clean_recovery_rate']:.3f}"
            ]
            _emit(report, as_json, lines)
            if args.fail_on_contamination and report["contamination_verdict"] != "CLEAN_ISOLATION":
                return 1
            return 0

        if args.command == "extract-sop":
            report = extract_recurring_sop_candidates(
                args.sources,
                min_task_support=args.min_task_support,
                min_lines=args.min_lines,
                max_interface_params=args.max_interface_params,
            )
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(
                    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            lines = [
                f"SOP extraction: candidates={len(report.get('candidates') or [])} "
                f"deduplicated={len(report.get('deduplicated_existing') or [])} "
                f"rejected_granularity={len(report.get('rejected_granularity') or [])}"
            ]
            for cand in report.get("candidates") or []:
                pcount = (cand.get("interface") or {}).get("param_count")
                lines.append(
                    f"  - {cand.get('candidate_id')} [{cand.get('kind')}] "
                    f"support={cand.get('task_support')} params={pcount}"
                )
            _emit(report, as_json, lines)
            return 0

        if args.command == "recommend-tools":
            dag_errors = validate_tool_ontology_dag()
            if dag_errors:
                raise ValueError("Invalid tool ontology DAG: " + "; ".join(dag_errors))
            history_rows = (
                _load_json_or_jsonl_episodes(args.history)
                if args.history is not None
                else []
            )
            recs = recommend_scientific_tools(
                args.artifact,
                history=history_rows,
                exploration_c=args.exploration_c,
            )
            payload = {
                "ok": True,
                "available_artifacts": list(args.artifact),
                "exploration_c": args.exploration_c,
                "count": len(recs),
                "recommendations": recs,
            }
            lines = [f"Recommended scientific tools ({len(recs)} eligible):"]
            for rec in recs:
                lines.append(
                    f"  - {rec['tool_id']:24s} [{rec['pillar']}:{rec['fidelity_tier']}:{rec['reversibility_class']}] "
                    f"ucb={rec['ucb_score']:.4f} (mean={rec['mean_reward']:.3f}, n={rec['trials']})"
                )
            _emit(payload, as_json, lines)
            return 0

        root = find_repo_root(getattr(args, "repo_root", None))

        if args.command == "compile":
            pack_ids = [args.pack] if args.pack else [p.pack_id for p in list_packs(repo_root=root)]
            compiled: list[dict[str, Any]] = []
            for pid in pack_ids:
                pdir = root / "packs" / pid
                if (pdir / "playbook.json").is_file():
                    pb = load_playbook(pdir)
                    compiled.append(compile_playbook_to_pack(pb, pdir, admission_receipt=args.admission_receipt))
            lines = [
                f"Compiled {c['pack_id']}@{c['variant_id']} -> SKILL.md ({c['skill_lines']} lines, {c['bullet_count']} bullets)"
                for c in compiled
            ]
            _emit({"ok": True, "compiled": compiled}, as_json, lines)
            return 0

        if args.command == "ingest":
            pdir = root / "packs" / args.pack
            active_pb = load_playbook(pdir) if (pdir / "playbook.json").is_file() else None
            ref = reflect_on_runs(args.pack, args.run_dir, arm=args.arm, playbook=active_pb)
            if not ref["ok"] or not ref["task_fitness"]:
                raise ValueError("No matching development tasks; archive and wiki unchanged")
            archive = load_archive(pdir, args.pack)
            snap = active_pb.to_dict() if args.snapshot_playbook and active_pb is not None else None
            entry = upsert_archive_variant(
                archive,
                variant_id=args.variant,
                parent_ids=args.parent,
                task_fitness=ref["task_fitness"],
                notes=args.notes,
                code_mutations=args.code_mutation,
                playbook_snapshot=snap,
                screen_reviews=ref.get("screen_reviews"),
            )
            wiki_summary: dict[str, Any] | None = None
            if not args.no_update_wiki and pdir.is_dir():
                wiki = load_physics_wiki(pdir)
                before_count = len(wiki.get("entries") or [])
                upsert_wiki_from_reflection(wiki, ref)
                save_physics_wiki(wiki, pdir)
                after_count = len(wiki.get("entries") or [])
                wiki_summary = {
                    "entries_before": before_count,
                    "entries_after": after_count,
                    "added_count": max(0, after_count - before_count),
                }
            save_archive(archive, pdir)
            payload = {
                "ok": True,
                "pack_id": args.pack,
                "variant": entry,
                "reflection": {k: v for k, v in ref.items() if k != "task_fitness"},
                "wiki_update": wiki_summary,
                "pareto_summary": archive["pareto_summary"],
                "volatility": archive["volatility"],
            }
            lines = [
                f"Ingested {args.pack}@{args.variant}: passed={entry['passed_count']}/{entry['evaluated_tasks']} "
                f"mean_primary={entry['mean_primary_fitness']} pareto={entry['pareto_status']}",
                f"  recommended_track={ref['recommended_track']} findings={ref['finding_summary']}",
                f"  volatility={archive['volatility']['volatility_index']} max_edits={archive['volatility']['recommended_max_edits']} "
                f"({archive['volatility']['recommendation']})",
            ]
            _emit(payload, as_json, lines)
            return 0

        if args.command == "status":
            pack_ids = [args.pack] if args.pack else [p.pack_id for p in list_packs(repo_root=root)]
            reports: list[dict[str, Any]] = []
            lines: list[str] = ["MolDarwin-Evo Continuous Pareto Archive Status:"]
            for pid in pack_ids:
                pdir = root / "packs" / pid
                arch = load_archive(pdir, pid)
                par = arch.get("pareto_summary") or {}
                vol = arch.get("volatility") or {}
                reports.append(
                    {
                        "pack_id": pid,
                        "variant_count": len(arch.get("variants") or []),
                        "frontier_ids": par.get("frontier_ids", []),
                        "crossover_pair": par.get("crossover_pair"),
                        "volatility": vol,
                        "variants": [
                            {
                                "variant_id": v["variant_id"],
                                "passed": f"{v['passed_count']}/{v['evaluated_tasks']}",
                                "mean_primary": v["mean_primary_fitness"],
                                "mean_wall_s": v["mean_wall_s"],
                                "pareto_status": v.get("pareto_status"),
                            }
                            for v in arch.get("variants") or []
                        ],
                    }
                )
                lines.append(
                    f"\n[{pid}] frontier={par.get('frontier_ids', [])} "
                    f"max_edits={vol.get('recommended_max_edits', 2)} ({vol.get('recommendation', 'init')})"
                )
                for v in arch.get("variants") or []:
                    lines.append(
                        f"  - {v['variant_id']:14s} [{v.get('pareto_status', '?'):9s}] "
                        f"pass={v['passed_count']}/{v['evaluated_tasks']} "
                        f"primary={v['mean_primary_fitness']:.4f} wall={v['mean_wall_s']:.0f}s"
                    )
                if par.get("crossover_pair"):
                    cp = par["crossover_pair"]
                    lines.append(
                        f"  * GEPA crossover candidate: {cp['parent_a']} x {cp['parent_b']} "
                        f"(A>{len(cp['a_stronger_tasks'])}, B>{len(cp['b_stronger_tasks'])})"
                    )
            _emit({"ok": True, "packs": reports}, as_json, lines)
            return 0

        if args.command == "micro-plan":
            pdir = root / "packs" / args.pack
            arch = load_archive(pdir, args.pack)
            plan = select_micro_batch(arch, n_fail=args.n_fail, n_sentinel=args.n_sentinel)
            if args.out and plan.get("ok"):
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
            lines = [
                f"Micro-batch for {args.pack}: {plan.get('tasks', [])}",
                f"  borderline_fails={plan.get('borderline_fail_tasks', [])} sentinels={plan.get('sentinel_tasks', [])}",
            ]
            _emit(plan, as_json, lines)
            return 0 if plan.get("ok") else 1

        if args.command == "evolve":
            pdir = root / "packs" / args.pack
            arch = load_archive(pdir, args.pack)
            vol = arch.get("volatility") or {}
            cap = args.max_edits if args.max_edits is not None else vol.get("recommended_max_edits", 2)

            casebook_path = (
                args.casebook.expanduser()
                if args.casebook is not None
                else (root / "packs" / "casebook.jsonl")
            )
            prior_rejected_cases: list[dict[str, str]] = []
            if casebook_path.is_file():
                rejected_matches = query_casebook(
                    casebook_path,
                    problem_class=args.problem_class,
                    pack_id=args.pack,
                    model=args.model,
                    verdict="REJECT",
                )
                prior_rejected_cases = [
                    {
                        "case_id": str(c.get("case_id", "")),
                        "problem_class": str(c.get("problem_class", "")),
                        "falsification_lesson": str(c.get("falsification_lesson", "")),
                    }
                    for c in rejected_matches
                ]
                if args.strict_casebook and args.problem_class and prior_rejected_cases:
                    mode_name = "gepa_crossover" if args.crossover else "ace_delta"
                    payload = {
                        "ok": False,
                        "mode": mode_name,
                        "casebook_blocked": True,
                        "vermem_blocked": False,
                        "pack_id": args.pack,
                        "problem_class": args.problem_class,
                        "model": args.model,
                        "prior_rejected_cases": prior_rejected_cases,
                    }
                    lines = [
                        f"Casebook blocked {args.pack}@{args.new_variant}: "
                        f"prior REJECT exists for problem_class={args.problem_class!r}"
                    ]
                    _emit(payload, as_json, lines)
                    return 1

            if args.crossover:
                va_id, vb_id = args.crossover
                by_v = {v["variant_id"]: v for v in arch.get("variants") or []}
                if va_id not in by_v or vb_id not in by_v:
                    raise ValueError(f"Crossover parents {va_id!r}, {vb_id!r} not found in archive.")
                snap_a = by_v[va_id].get("playbook_snapshot")
                snap_b = by_v[vb_id].get("playbook_snapshot")
                if not snap_a or not snap_b:
                    raise ValueError("Both crossover parents require stored playbook_snapshot in archive.json.")
                ov = json.loads(args.override_json) if args.override_json else None
                child, report = crossover_playbooks(
                    DomainPlaybook.from_dict(snap_a),
                    DomainPlaybook.from_dict(snap_b),
                    new_variant_id=args.new_variant,
                    overrides=ov,
                )
                verify_res = verify_playbook_delta(
                    child,
                    [],
                    forbidden_terms=_effective_forbidden_terms(args.forbidden_term, child),
                    max_skill_lines=args.max_skill_lines,
                    pack_dir=pdir,
                )
                if not verify_res["ok"]:
                    payload = {
                        "ok": False,
                        "mode": "gepa_crossover",
                        "vermem_blocked": True,
                        "verification": verify_res,
                        "report": report,
                        "prior_rejected_cases": prior_rejected_cases,
                    }
                    lines = [
                        f"VerMem blocked GEPA Crossover -> {args.pack}@{args.new_variant}: "
                        + "; ".join(verify_res["errors"])
                    ]
                    _emit(payload, as_json, lines)
                    return 1

                if args.proposal_only:
                    return _emit_proposal(child, pdir, as_json)
                comp = compile_playbook_to_pack(child, pdir, admission_receipt=args.admission_receipt)
                payload = {
                    "ok": True,
                    "mode": "gepa_crossover",
                    "vermem_blocked": False,
                    "verification": verify_res,
                    "report": report,
                    "compiled": comp,
                    "prior_rejected_cases": prior_rejected_cases,
                }
                lines = [
                    f"GEPA Crossover {va_id} x {vb_id} -> {args.pack}@{args.new_variant} "
                    f"(SKILL.md={comp['skill_lines']} lines, conflicts={len(report['conflicts_resolved'])})"
                ]
                _emit(payload, as_json, lines)
                return 0

            if args.delta_file is None:
                raise ValueError("Provide either --delta-file PATH or --crossover PARENT_A PARENT_B.")
            raw_ops = json.loads(args.delta_file.read_text(encoding="utf-8"))
            if not isinstance(raw_ops, list):
                raise ValueError("Delta file must contain a JSON list of delta operations.")
            ops = [
                {**op, "op": "PRUNE"}
                if isinstance(op, dict) and str(op.get("op", "")).upper() == "REMOVE"
                else op
                for op in raw_ops
            ]
            pb = load_playbook(pdir)
            verify_res = verify_playbook_delta(
                pb,
                ops,
                forbidden_terms=_effective_forbidden_terms(args.forbidden_term, pb),
                max_skill_lines=args.max_skill_lines,
                pack_dir=pdir,
            )
            if not verify_res["ok"]:
                payload = {
                    "ok": False,
                    "mode": "ace_delta",
                    "vermem_blocked": True,
                    "verification": verify_res,
                    "prior_rejected_cases": prior_rejected_cases,
                }
                lines = [
                    f"VerMem blocked ACE Delta -> {args.pack}@{args.new_variant}: "
                    + "; ".join(verify_res["errors"])
                ]
                _emit(payload, as_json, lines)
                return 1

            child, applied = apply_delta_ops(pb, ops, new_variant_id=args.new_variant, max_edits=cap)
            if args.proposal_only:
                return _emit_proposal(child, pdir, as_json)
            comp = compile_playbook_to_pack(child, pdir, admission_receipt=args.admission_receipt)
            payload = {
                "ok": True,
                "mode": "ace_delta",
                "vermem_blocked": False,
                "verification": verify_res,
                "edit_budget_cap": cap,
                "applied_ops": applied,
                "compiled": comp,
                "prior_rejected_cases": prior_rejected_cases,
            }
            lines = [
                f"ACE Delta -> {args.pack}@{args.new_variant} (ops={len(applied)}, cap={cap}, SKILL.md={comp['skill_lines']} lines)"
            ]
            _emit(payload, as_json, lines)
            return 0

        if args.command == "promote-pool":
            pdir = root / "packs" / args.pack
            pb = load_playbook(pdir)
            ops = [{"op": "PATCH", "id": args.bullet_id, "pool": "exploitation"}]
            verify_res = verify_playbook_delta(
                pb,
                ops,
                forbidden_terms=_effective_forbidden_terms(args.forbidden_term, pb),
                max_skill_lines=args.max_skill_lines,
                pack_dir=pdir,
            )
            if not verify_res["ok"]:
                payload = {
                    "ok": False,
                    "mode": "promote_pool",
                    "pack_id": args.pack,
                    "bullet_id": args.bullet_id,
                    "vermem_blocked": True,
                    "verification": verify_res,
                }
                lines = [
                    f"VerMem blocked promote-pool {args.pack}:{args.bullet_id}: "
                    + "; ".join(verify_res["errors"])
                ]
                _emit(payload, as_json, lines)
                return 1

            prev_pool = pb.by_id()[args.bullet_id].pool
            if prev_pool != "exploration":
                raise ValueError("Only exploration bullets can be promoted")
            child, applied = apply_delta_ops(
                pb,
                ops,
                new_variant_id=args.new_variant,
                max_edits=1,
            )
            if args.proposal_only:
                return _emit_proposal(child, pdir, as_json)
            comp = compile_playbook_to_pack(child, pdir, admission_receipt=args.admission_receipt)
            payload = {
                "ok": True,
                "mode": "promote_pool",
                "pack_id": args.pack,
                "bullet_id": args.bullet_id,
                "previous_pool": prev_pool,
                "new_pool": "exploitation",
                "variant_id": child.variant_id,
                "vermem_blocked": False,
                "verification": verify_res,
                "applied_ops": applied,
                "compiled": comp,
            }
            lines = [
                f"Promoted {args.pack}:{args.bullet_id} ({prev_pool} -> exploitation) "
                f"in {child.variant_id} (SKILL.md={comp['skill_lines']} lines)"
            ]
            _emit(payload, as_json, lines)
            return 0

        if args.command == "coverage":
            pdir = root / "packs" / args.pack
            pb = load_playbook(pdir)
            ref = reflect_on_runs(args.pack, args.run_dir, arm=args.arm, playbook=pb)
            if not ref["ok"]:
                raise ValueError("No matching development tasks for coverage")
            coverage = ref["bullet_coverage"]
            rubric = ref["process_rubric"]
            payload = {
                "ok": True,
                "pack_id": args.pack,
                "variant_id": pb.variant_id,
                "bullet_coverage": coverage,
                "process_rubric": rubric,
            }
            counts = coverage["summary"]["status_counts"]
            lines = [
                f"Bullet coverage {args.pack}@{pb.variant_id}: tasks={coverage['task_count']} "
                f"status={counts}"
            ]
            lines.append(
                "SkillCoach rubric: "
                f"tool_selection={rubric['tool_selection_score']} "
                f"cli_reliability={rubric['cli_reliability_score']} "
                f"workflow_coverage={rubric['workflow_coverage_score']} "
                f"budget_utilization={rubric['budget_utilization_score']}"
            )
            for bullet in coverage["bullets"]:
                lines.append(
                    f"  - {bullet['bullet_id']:26s} {bullet['status']:18s} "
                    f"-> {bullet['remediation']}"
                )
            _emit(payload, as_json, lines)
            return 0

        if args.command == "verify-delta":
            pdir = root / "packs" / args.pack
            pb = load_playbook(pdir)
            raw_ops = json.loads(args.delta_file.read_text(encoding="utf-8"))
            ops = (
                [
                    {**op, "op": "PRUNE"}
                    if isinstance(op, dict) and str(op.get("op", "")).upper() == "REMOVE"
                    else op
                    for op in raw_ops
                ]
                if isinstance(raw_ops, list)
                else raw_ops
            )
            result = verify_playbook_delta(
                pb,
                ops,
                forbidden_terms=_effective_forbidden_terms(args.forbidden_term, pb),
                max_skill_lines=args.max_skill_lines,
                pack_dir=pdir,
            )
            lines = [
                f"Delta verify {args.pack}: ok={result['ok']} ops={result['ops_count']} "
                f"skill_lines={result['skill_lines']} violations={len(result['violations'])}"
            ]
            for violation in result["violations"]:
                lines.append(f"  error: {violation.get('code')}: {violation.get('detail')}")
            for warning in result["warnings"]:
                lines.append(f"  warning: {warning}")
            _emit(result, as_json, lines)
            return 0 if result["ok"] else 1

        if args.command == "sleep-gc":
            pdir = root / "packs" / args.pack
            reflection_report = None
            if args.reflection_report is not None:
                reflection_report = json.loads(
                    args.reflection_report.read_text(encoding="utf-8")
                )
            report = run_sleep_gc(
                pdir,
                reflection_report=reflection_report,
                tool_usage_logs=args.tool_usage_log,
                ablation_pairs=args.ablation_log,
            )
            summary = report["summary"]
            lines = [
                f"Sleep-GC {args.pack}@{report['variant_id']}: "
                f"prune={summary['prune_candidate_count']} "
                f"duplicates={summary['duplicate_or_conflict_count']} "
                f"flagged_tools={summary['flagged_tool_count']} "
                f"cli_hints={summary['cli_remediation_count']}"
            ]
            for candidate in report["prune_candidates"]:
                lines.append(
                    f"  prune: {candidate['bullet_id']} ({', '.join(candidate['reasons'])})"
                )
            for tool in report["tool_attribution"]:
                if tool["flag"]:
                    lines.append(f"  tool: {tool['tool']} -> {tool['flag']}")
            _emit(report, as_json, lines)
            return 0

        if args.command == "sesa-challenge":
            cov_report = (
                json.loads(args.coverage_report.read_text(encoding="utf-8"))
                if args.coverage_report is not None
                else None
            )
            fail_summary = (
                json.loads(args.failure_summary.read_text(encoding="utf-8"))
                if args.failure_summary is not None
                else None
            )
            cb_path = (
                args.casebook.expanduser()
                if args.casebook is not None
                else (root / "packs" / "casebook.jsonl")
            )
            cb_cases = (
                query_casebook(cb_path, pack_id=args.pack, verdict="REJECT")
                if cb_path.is_file()
                else []
            )
            plan = generate_weak_boundary_challenges(
                args.pack,
                coverage_report=cov_report,
                failure_summary=fail_summary,
                casebook_cases=cb_cases,
                max_challenges=args.max_challenges,
            )
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(
                    json.dumps(plan, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            lines = [
                f"SESA weak-boundary plan for {args.pack}: {plan['challenge_count']} challenge(s)"
            ]
            for ch in plan["challenges"]:
                lines.append(
                    f"  - {ch['challenge_id']} [{ch['perturbation_axis']}] -> {ch['expected_diagnostic_probe']}"
                )
            _emit(plan, as_json, lines)
            return 0

        if args.command == "wiki":
            pdir = root / "packs" / args.pack
            wiki = load_physics_wiki(pdir)
            updated = False
            if args.reflection_report is not None:
                ref_data = json.loads(args.reflection_report.read_text(encoding="utf-8"))
                upsert_wiki_from_reflection(wiki, ref_data)
                save_physics_wiki(wiki, pdir)
                updated = True
            link_errors: list[str] = []
            if args.validate and (pdir / "playbook.json").is_file():
                pb = load_playbook(pdir)
                link_errors = validate_playbook_against_wiki(pb, wiki)
            ok = len(link_errors) == 0
            payload = {
                "ok": ok,
                "pack_id": args.pack,
                "updated": updated,
                "entry_count": len(wiki.get("entries") or []),
                "wiki": wiki,
                "validation_errors": link_errors,
            }
            lines = [
                f"Physics Wiki {args.pack}: entries={len(wiki.get('entries') or [])} "
                f"updated={updated} valid={ok}"
            ]
            for err in link_errors:
                lines.append(f"  error: {err}")
            _emit(payload, as_json, lines)
            return 0 if ok else 1

        if args.command == "physics-rsi":
            higher_is_better = bool(args.higher_is_better)
            report = run_multilevel_physics_rsi(
                ledger_dirs=args.ledger_dir,
                campaign_paths=args.campaign,
                handoff_paths=args.handoff,
                pack_id=args.pack,
                repo_root=root,
                output_dir=args.output_dir,
                levels=args.levels,
                apply_l1_playbook=args.apply_l1,
                new_variant_id=args.new_variant,
                min_l1_support=args.min_l1_support,
                min_l2_pairs=args.min_l2_pairs,
                score_key=args.score_key,
                higher_is_better=higher_is_better,
                base_gsr_graph=args.gsr_graph,
            )
            l0_sum = report["l0_bundle"]["summary"]
            lines = [
                f"Multi-Level Physics-RSI ({args.pack}, levels={report['levels']}): "
                f"admitted_l0={l0_sum['admitted_l0_count']} rejected_l0={l0_sum['rejected_l0_count']}"
            ]
            if report["l1"] is not None:
                dist = report["l1"]["distillation"]
                lines.append(
                    f"  L1 Wiki: distilled={dist['distilled_entry_ids']} "
                    f"deferred_singletons={len(dist['deferred_singletons'])}"
                )
            if report["l2"] is not None:
                rcal = report["l2"]["router_calibration"]
                lines.append(
                    f"  L2 Router: calibrated={rcal.get('calibrated')} "
                    f"rho={rcal.get('spearman_rho')} sigma_floor={rcal.get('empirical_sigma_floor')} "
                    f"ucb_rewards={report['l2']['ucb_reward_count']}"
                )
            if report["l3"] is not None:
                lines.append(
                    f"  L3 Critic: admitted={report['l3']['admitted']} "
                    f"new_anchors={len(report['l3']['new_anchors'])}"
                )
            _emit(report, as_json, lines)
            return 0

        if args.command == "calibrate-executor":
            model_arg = str(args.executor_model).strip()
            maybe_file = Path(model_arg).expanduser()
            if maybe_file.is_file():
                exec_prof = json.loads(maybe_file.read_text(encoding="utf-8"))
            else:
                exec_prof = load_executor_profile(model_arg, repo_root=root)
            trace_paths = [p for group in args.trace for p in group]
            report = calibrate_executor_profile_from_traces(
                exec_prof,
                trace_paths,
                max_directives=args.max_directives,
            )
            if args.out is not None:
                out_path = args.out.expanduser().resolve()
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(
                    json.dumps(report["calibrated_profile"], indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                report["output_path"] = str(out_path)
            lines = [
                f"EASE Executor Calibration ({report['model']}): traces={report['trace_count']} "
                f"max_turns={report['previous_max_turns']}->{report['calibrated_max_turns']}",
                f"  signatures: flag_guess={report['cli_flag_guessing_rate']:.3f} "
                f"source_inspect={report['source_inspection_attempts']} "
                f"starvation={report['late_deliverable_starvation_rate']:.3f} "
                f"stop_block={report['unverified_stop_block_rate']:.3f}",
            ]
            for d in report["steering_directives"]:
                lines.append(f"  directive: {d}")
            _emit(report, as_json, lines)
            return 0
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        if as_json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
