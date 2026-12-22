"""CLI entrypoint for `md-rsi` (summarize-episodes, check-ratchet, record-decision)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from md_harness.bridges.review import OWNERS
from md_harness.bridges.screen import DEFAULT_TOP_PERCENT
from md_harness.rsi.casebook import (
    CASEBOOK_SCHEMA,
    query_casebook,
    record_case,
    verify_casebook_chain,
)
from md_harness.rsi.episode import load_episodes, summarize_episodes
from md_harness.rsi.lineage import (
    diagnose_pack_episodes,
    infer_episode_pack_id,
    record_pack_generation,
    render_pack_lineage,
)
from md_harness.rsi.ratchet import (
    VALID_TRACKS,
    append_decision_record,
    append_ratchet_casebook_record,
    compare_paired_episodes,
    comparison_to_observed_delta,
    evaluate_ratchet,
)
from md_harness.rsi.screen import DEFAULT_MIN_LAB_RECALL_PERCENT


def _emit(payload: dict[str, Any], as_json: bool, lines: list[str]) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for line in lines:
            print(line)


def _json_arg(raw: str | None, default: Any) -> Any:
    if raw is None or raw == "":
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _manifest_identity(manifest: Path) -> tuple[int, int] | Path:
    path = manifest.expanduser()
    if path.is_dir():
        path = path / "manifest.json"
    try:
        info = path.stat()
    except FileNotFoundError:
        # Check repeated arguments even when the input itself is missing.
        return path.resolve()
    return info.st_dev, info.st_ino


def _add_ratchet_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--baseline",
        nargs="+",
        type=Path,
        required=True,
        help="Baseline held-out md-episode/1 JSON file(s) or directory(s)",
    )
    subparser.add_argument(
        "--candidate",
        nargs="+",
        type=Path,
        required=True,
        help="Candidate held-out md-episode/1 JSON file(s) or directory(s)",
    )
    subparser.add_argument(
        "--dev-baseline",
        nargs="+",
        type=Path,
        default=None,
        help="Optional baseline dev-split episode path(s)",
    )
    subparser.add_argument(
        "--dev-candidate",
        nargs="+",
        type=Path,
        default=None,
        help="Optional candidate dev-split episode path(s)",
    )
    subparser.add_argument(
        "--proposal-id",
        required=True,
        help="Unique proposal identifier",
    )
    subparser.add_argument(
        "--track",
        choices=sorted(VALID_TRACKS),
        required=True,
        help="RSI evolution track",
    )
    subparser.add_argument(
        "--claims-verified",
        action="store_true",
        help="Assert independent verification completed (requires --evidence)",
    )
    subparser.add_argument(
        "--evidence",
        action="append",
        default=[],
        help="Independent evidence (repeatable); for each held-out screen supply both "
             "baseline:<grade_receipt_sha256> and candidate:<grade_receipt_sha256>",
    )
    subparser.add_argument("--alpha", type=float, default=0.05, help="McNemar alpha threshold")
    subparser.add_argument(
        "--require-significance",
        action="store_true",
        help="Require McNemar p <= alpha for admission",
    )
    subparser.add_argument(
        "--min-common",
        type=int,
        default=1,
        help="Minimum common held-out tasks required for admission",
    )
    subparser.add_argument(
        "--max-losses",
        type=int,
        default=None,
        help="Optional cap on held-out regressions (loss count)",
    )
    subparser.add_argument(
        "--max-cost-ratio",
        type=float,
        default=None,
        help="Optional max candidate/baseline ratio across cost dimensions",
    )
    subparser.add_argument(
        "--no-cost-win",
        action="store_true",
        help="Disallow admission on neutral pass rate with lossless cost reduction",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-rsi",
        description="Offline 3-track RSI episode analytics and held-out paired ratchet.",
    )
    parser.add_argument("--json", action="store_true", dest="json_global", help="Emit JSON output")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for stream, help_text in (
        ("transfer", "Manage offline review memory for native pillar reports"),
        ("execution", "Distill verified task traces into executable recipes"),
        ("decision", "Learn and validate relative quality gains from scored sequence decisions"),
        ("tool", "Synthesize and validate reusable table transformations"),
    ):
        group = subparsers.add_parser(stream, help=help_text)
        actions = group.add_subparsers(dest="action", required=True)
        verbs = ("propose", "validate", "feedback", "history", "rollback")
        if stream == "tool":
            verbs = ("observe", *verbs)
        if stream == "decision":
            verbs = ("transfer", *verbs)
        for action in verbs:
            cmd = actions.add_parser(action)
            cmd.add_argument("--owner", choices=OWNERS, required=True)
            cmd.add_argument("--bank", type=Path, required=True)
            if action in ("propose", "validate", "feedback", "observe"):
                if stream == "decision":
                    cmd.add_argument("--panels", type=Path, required=True,
                                     help="Verified panels of measured actions and quality scores")
                elif stream == "tool":
                    cmd.add_argument("--examples", "--episodes", type=Path, required=True,
                                     help="Verified table pairs or a local episode export")
                elif stream == "execution":
                    cmd.add_argument("--pairs", "--episodes", type=Path, required=True,
                                     help="Labeled pairs or an episode export")
                else:
                    cmd.add_argument("--reviews", type=Path, required=True, help="Verified reviews")
            if stream == "execution" and action == "propose":
                cmd.add_argument("--max-cost-ratio", type=float, help="Freeze a wall-time ratio ceiling")
            if action == "transfer":
                cmd.add_argument("--objective", required=True, help="Destination objective for shadow evaluation")
            if action in ("validate", "rollback", "transfer"):
                cmd.add_argument("--id", required=True, help="Proposal or active admission ID")
            if stream == "tool" and action == "feedback":
                cmd.add_argument("--id", required=True, help="Installed tool name")
            cmd.add_argument("--json", action="store_true")

    prereg = subparsers.add_parser("preregister-screen", help="Pin the private design before generation")
    prepare = subparsers.add_parser("prepare-screen", help="Curate a blinded pool offline")
    for cmd in (prereg, prepare):
        cmd.add_argument("--lab", type=Path, required=True, help="Private lab CSV with smiles column")
        cmd.add_argument("--library", type=Path, help="Background CSV with smiles column")
        cmd.add_argument("--seed", type=int, default=0)
        cmd.add_argument("--top-percent", type=int, default=DEFAULT_TOP_PERCENT,
                         help="Predeclare the global pool percentage (1-20, default: %(default)s)")
        cmd.add_argument("--min-lab-recall-percent", type=int, default=DEFAULT_MIN_LAB_RECALL_PERCENT,
                         help="Required recall of all registered lab parents (50-100, default: %(default)s)")
        cmd.add_argument("--split", choices=("dev", "held_out"), required=cmd is prereg,
                         help="Register a paired screen with both split and budget digests")
        cmd.add_argument("--budget-sha256", required=cmd is prereg, help="Digest of the budget manifest")
        cmd.add_argument("--output-dir", type=Path, required=True, help="New private curator directory")
        cmd.add_argument("--json", action="store_true")
    prereg.add_argument("--series-split", type=Path, required=True,
                        help="Private CSV: parent_id,series_id,split (dev and held_out lab parents)")
    prereg.add_argument("--generation-plan", type=Path, action="append", required=True,
                        help="PRISM dry-run manifest or directory (repeat for each planned run)")
    prepare.add_argument("--generation-manifest", type=Path, action="append", required=True,
                         help="PRISM generation run or manifest.json (repeat for distinct runs)")
    prepare.add_argument("--split-sha256", help="Digest of the predeclared split manifest")
    prepare.add_argument("--preregistration", type=Path,
                         help="Private preregistration.json (required for non-exploratory screens)")
    prepare.add_argument("--preregistration-sha256", help="Digest pinned before PRISM generation")

    grade = subparsers.add_parser("grade-screen", help="Grade a frozen blind screen offline")
    grade.add_argument("--panel", type=Path, required=True, help="Private panel.json")
    grade.add_argument(
        "--panel-sha256", required=True, help="Digest pinned before screening (64 lowercase hex digits)"
    )
    grade.add_argument("--screen-dir", type=Path, required=True, help="Frozen screen directory")
    grade.add_argument(
        "--trace-sha256", required=True, help="Trace digest pinned before grading (64 lowercase hex digits)"
    )
    grade.add_argument("--task-id", required=True, help="Nonblank task identifier")
    grade.add_argument("--output-dir", type=Path, required=True, help="New private grading directory")
    grade.add_argument("--json", action="store_true")

    p_sum = subparsers.add_parser("summarize-episodes", help="Summarize frozen md-episode/1 bundles")
    p_sum.add_argument("paths", nargs="+", type=Path, help="Episode JSON/JSONL files or directories")
    p_sum.add_argument("--json", action="store_true", help="Emit JSON output")

    p_check = subparsers.add_parser("check-ratchet", help="Run paired held-out McNemar ratchet")
    _add_ratchet_args(p_check)
    p_check.add_argument("--json", action="store_true", help="Emit JSON output")

    p_rec = subparsers.add_parser(
        "record-decision",
        help="Evaluate ratchet and append a signed review record to an append-only JSONL log",
    )
    _add_ratchet_args(p_rec)
    p_rec.add_argument("--log", type=Path, required=True, help="Append-only RSI decision JSONL log")
    p_rec.add_argument("--reviewer", required=True, help="Reviewer identifier")
    p_rec.add_argument("--notes", default="", help="Optional short review notes")
    p_rec.add_argument("--signing-key", default=None, help="Optional HMAC-SHA256 signing key")
    p_rec.add_argument("--casebook", type=Path, default=None, help="Optional SIM casebook.jsonl path for auto-writeback")
    p_rec.add_argument("--problem-class", default="general_evolution", help="SIM problem class key (default: general_evolution)")
    p_rec.add_argument("--model", default="unspecified", help="Executor model name (default: unspecified)")
    p_rec.add_argument("--hypothesis", default=None, help="Falsifiable evolution hypothesis (defaults to --notes)")
    p_rec.add_argument("--pack", default=None, help="Optional Domain Pack ID for SIM casebook attribution")
    p_rec.add_argument("--harness-version", default=None, help="Optional harness version override")
    p_rec.add_argument("--json", action="store_true", help="Emit JSON output")

    p_diag = subparsers.add_parser(
        "diagnose",
        help="Group episodes by Domain Pack and report paired wins/losses and failure clusters",
    )
    p_diag.add_argument("--candidate", nargs="+", type=Path, required=True, help="Candidate episode path(s)")
    p_diag.add_argument("--baseline", nargs="+", type=Path, default=None, help="Optional baseline episode path(s)")
    p_diag.add_argument("--pack", default=None, help="Optional Domain Pack ID filter")
    p_diag.add_argument("--json", action="store_true", help="Emit JSON output")

    p_lin = subparsers.add_parser(
        "lineage",
        help="Inspect and hash-verify the RSI evolution lineage across Domain Packs",
    )
    p_lin.add_argument("--pack", default=None, help="Optional single Domain Pack ID (default: all packs)")
    p_lin.add_argument("--repo-root", type=Path, default=None, help="Path to moldarwin root")
    p_lin.add_argument("--json", action="store_true", help="Emit JSON output")

    p_rgen = subparsers.add_parser(
        "record-generation",
        help="Evaluate pack-scoped ratchet and append a hash-chained generation to packs/<id>/lineage.jsonl",
    )
    p_rgen.add_argument("--pack", required=True, help="Domain Pack ID")
    p_rgen.add_argument("--generation", required=True, help="Generation label (e.g. gen0, gen1, gen2)")
    p_rgen.add_argument("--diagnosis", required=True, help="Concise failure/evolution diagnosis")
    p_rgen.add_argument("--mutation-a", action="append", default=[], help="Track A code/instrument mutation (repeatable)")
    p_rgen.add_argument("--mutation-b", action="append", default=[], help="Track B domain skill mutation (repeatable)")
    p_rgen.add_argument("--mutation-c", action="append", default=[], help="Track C guard/routing mutation (repeatable)")
    p_rgen.add_argument("--pruned", action="append", default=[], help="Falsified rule/anti-pattern pruned (repeatable)")
    p_rgen.add_argument("--baseline", nargs="+", type=Path, default=None, help="Optional baseline episode path(s)")
    p_rgen.add_argument("--candidate", nargs="+", type=Path, default=None, help="Optional candidate episode path(s)")
    p_rgen.add_argument("--track", choices=sorted(VALID_TRACKS), default="conditional_skill")
    p_rgen.add_argument("--verdict", default=None, help="Optional explicit verdict (BASELINE, CANDIDATE_READY, ADMIT, REJECT)")
    p_rgen.add_argument("--reviewer", default="md-rsi", help="Reviewer identifier")
    p_rgen.add_argument("--claims-verified", action="store_true")
    p_rgen.add_argument("--evidence", action="append", default=[])
    p_rgen.add_argument("--no-update-pack", action="store_true", help="Do not update pack.json generation")
    p_rgen.add_argument("--casebook", type=Path, default=None, help="Optional SIM casebook.jsonl path for auto-writeback")
    p_rgen.add_argument("--problem-class", default="general_evolution", help="SIM problem class key (default: general_evolution)")
    p_rgen.add_argument("--model", default="unspecified", help="Executor model name (default: unspecified)")
    p_rgen.add_argument("--hypothesis", default=None, help="Falsifiable evolution hypothesis (defaults to --diagnosis)")
    p_rgen.add_argument("--harness-version", default=None, help="Optional harness version override")
    p_rgen.add_argument("--repo-root", type=Path, default=None, help="Path to moldarwin root")
    p_rgen.add_argument("--json", action="store_true", help="Emit JSON output")

    p_cb_rec = subparsers.add_parser(
        "casebook-record",
        help="Append a hash-chained SIM second-order evolution case to casebook.jsonl",
    )
    p_cb_rec.add_argument("--casebook", type=Path, required=True, help="casebook.jsonl path")
    p_cb_rec.add_argument("--problem-class", required=True, help="SIM problem class key")
    p_cb_rec.add_argument("--pack", required=True, help="Domain Pack ID")
    p_cb_rec.add_argument("--model", required=True, help="Executor model name")
    p_cb_rec.add_argument("--harness-version", required=True, help="Harness/release version")
    p_cb_rec.add_argument("--hypothesis", required=True, help="Falsifiable evolution hypothesis")
    p_cb_rec.add_argument("--track", choices=sorted(VALID_TRACKS), required=True)
    p_cb_rec.add_argument("--mutation-summary", default="{}", help="JSON object or text summary")
    p_cb_rec.add_argument("--expected-delta", default="{}", help="JSON object or numeric expectation")
    p_cb_rec.add_argument("--observed-delta", default="{}", help="JSON object or numeric observation")
    p_cb_rec.add_argument("--verdict", choices=("ADMIT", "REJECT", "DEFER"), required=True)
    p_cb_rec.add_argument("--falsification-lesson", default="")
    p_cb_rec.add_argument("--eval-context", default="{}", help="JSON object with eval context")
    p_cb_rec.add_argument("--case-id", default=None)
    p_cb_rec.add_argument("--json", action="store_true", help="Emit JSON output")

    p_cb_q = subparsers.add_parser(
        "casebook-query",
        help="Query casebook cases by problem class, pack, model, or verdict",
    )
    p_cb_q.add_argument("--casebook", type=Path, required=True, help="casebook.jsonl path")
    p_cb_q.add_argument("--problem-class", default=None)
    p_cb_q.add_argument("--pack", default=None)
    p_cb_q.add_argument("--model", default=None)
    p_cb_q.add_argument("--verdict", choices=("ADMIT", "REJECT", "DEFER"), default=None)
    p_cb_q.add_argument("--json", action="store_true", help="Emit JSON output")

    p_cb_v = subparsers.add_parser(
        "casebook-verify",
        help="Verify casebook hash-chain integrity",
    )
    p_cb_v.add_argument("--casebook", type=Path, required=True, help="casebook.jsonl path")
    p_cb_v.add_argument("--json", action="store_true", help="Emit JSON output")

    return parser


def _run_ratchet_from_args(args: argparse.Namespace) -> Any:
    base_eps = load_episodes(args.baseline)
    cand_eps = load_episodes(args.candidate)
    dev_base = load_episodes(args.dev_baseline) if args.dev_baseline else None
    dev_cand = load_episodes(args.dev_candidate) if args.dev_candidate else None
    return evaluate_ratchet(
        base_eps,
        cand_eps,
        proposal_id=args.proposal_id,
        track=args.track,
        claims_verified=args.claims_verified,
        verification_evidence=args.evidence,
        alpha=args.alpha,
        require_significance=args.require_significance,
        min_common_tasks=args.min_common,
        max_held_out_losses=args.max_losses,
        max_cost_ratio=args.max_cost_ratio,
        allow_cost_win=not args.no_cost_win,
        dev_baseline=dev_base,
        dev_candidate=dev_cand,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(getattr(args, "json", False) or args.json_global)

    try:
        if args.command in ("execution", "transfer", "tool", "decision"):
            from md_harness.rsi import transfer

            if args.command == "decision":
                from md_harness.rsi import decisions

                rows = json.loads(args.panels.read_text(encoding="utf-8")) if hasattr(args, "panels") else None
                result = decisions.manage(args.bank, args.owner, args.action, rows, getattr(args, "id", None),
                                          objective=getattr(args, "objective", None))
            elif args.command == "tool":
                from md_harness.rsi import table_tools

                rows = table_tools.load_examples(args.examples) if hasattr(args, "examples") else None
                result = table_tools.manage(args.bank, args.owner, args.action, rows, getattr(args, "id", None))
            elif args.command == "execution":
                from md_harness.rsi.execution import load_pairs, manage

                pairs = load_pairs(args.pairs) if hasattr(args, "pairs") else None
                result = manage(
                    args.bank, args.owner, args.action, pairs,
                    getattr(args, "id", None), getattr(args, "max_cost_ratio", None),
                )
            elif args.action in ("propose", "validate", "feedback"):
                rows = json.loads(args.reviews.read_text(encoding="utf-8"))
                if args.action == "propose":
                    result = transfer.propose(args.bank, args.owner, rows)
                elif args.action == "feedback":
                    result = transfer.feedback(args.bank, args.owner, rows)
                else:
                    result = transfer.validate(args.bank, args.owner, args.id, rows)
            elif args.action == "rollback":
                result = transfer.rollback(args.bank, args.owner, args.id)
            else:
                result = {"events": transfer.history(args.bank, args.owner)}
            accepted = result.get("action") not in ("reject", "defer")
            print(json.dumps({"ok": accepted, **result}, indent=2 if as_json else None, sort_keys=True))
            return 0 if accepted else 1

        if args.command == "preregister-screen":
            from md_harness.rsi.screen import preregister_screen

            result = preregister_screen(
                lab=args.lab, library=args.library, plans=args.generation_plan,
                seed=args.seed, output_dir=args.output_dir, series_split=args.series_split,
                top_percent=args.top_percent, min_lab_recall_percent=args.min_lab_recall_percent,
                split=args.split, budget_sha256=args.budget_sha256,
            )
            _emit(result, as_json, [f"preregistration_sha256={result['preregistration_sha256']}"])
            return 0

        if args.command == "prepare-screen":
            seen = set()
            for manifest in args.generation_manifest:
                try:
                    identity = _manifest_identity(manifest)
                except (OSError, RuntimeError) as exc:
                    raise ValueError(f"Cannot resolve --generation-manifest {manifest}: {exc}") from exc
                if identity in seen:
                    raise ValueError(
                        f"Duplicate --generation-manifest {manifest}; supply each run only once"
                    )
                seen.add(identity)

            from md_harness.rsi.screen import prepare_screen

            result = prepare_screen(
                lab=args.lab, library=args.library, manifests=args.generation_manifest,
                seed=args.seed, output_dir=args.output_dir,
                top_percent=args.top_percent, min_lab_recall_percent=args.min_lab_recall_percent,
                split=args.split, split_sha256=args.split_sha256, budget_sha256=args.budget_sha256,
                preregistration=args.preregistration, preregistration_sha256=args.preregistration_sha256,
            )
            _emit(result, as_json, [f"parents={result['parent_count']} panel_sha256={result['panel_sha256']} "
                                    f"exploratory={result.get('exploratory', True)}"])
            return 0

        if args.command == "grade-screen":
            for flag, digest in (
                ("--panel-sha256", args.panel_sha256),
                ("--trace-sha256", args.trace_sha256),
            ):
                if not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError(f"{flag} must contain exactly 64 lowercase hexadecimal digits")
            if not args.task_id.strip():
                raise ValueError("--task-id must not be blank")

            from md_harness.rsi.screen import grade_screen

            result = grade_screen(
                panel=args.panel, panel_sha256=args.panel_sha256, screen_dir=args.screen_dir,
                trace_sha256=args.trace_sha256, task_id=args.task_id, output_dir=args.output_dir,
            )
            _emit(result, as_json, [
                f"Recall@{result['top_percent']}%={result['lab_recall']:.2%} "
                f"lab_hits={result['lab_hits']}/{result['lab_count']} "
                f"required={result['min_lab_recall_percent']}% passed={result['passed']} "
                f"exploratory={result['exploratory']}"
            ])
            return 0

        if args.command == "summarize-episodes":
            episodes = load_episodes(args.paths)
            summary = summarize_episodes(episodes)
            payload = {"ok": True, **summary}
            lines = [
                f"episodes={summary['total_episodes']} unique_tasks={summary['unique_tasks']} "
                f"passed={summary['passed']}/{summary['total_episodes']} "
                f"({summary['pass_rate']:.1%})"
            ]
            if summary["duplicate_task_ids"]:
                lines.append("  duplicate_task_ids: " + ", ".join(summary["duplicate_task_ids"]))
            for item in summary["top_failures"][:5]:
                lines.append(f"  failure: {item['failure']} ({item['count']})")
            _emit(payload, as_json, lines)
            return 0

        if args.command == "check-ratchet":
            decision = _run_ratchet_from_args(args)
            payload = {"ok": True, **decision.to_dict()}
            comp = decision.comparison
            p_value = "not_run" if comp.mcnemar_p_value is None else f"{comp.mcnemar_p_value:.6g}"
            lines = [
                f"proposal={decision.proposal_id} track={decision.track} decision={decision.decision.upper()}",
                f"  common={len(comp.common_task_ids)} both_pass={comp.both_pass} "
                f"gain={comp.gain} loss={comp.loss} both_fail={comp.both_fail} "
                f"mcnemar_p={p_value}",
            ]
            if comp.mean_lab_recall_delta is not None:
                lines.append(f"  mean_lab_recall_delta={comp.mean_lab_recall_delta:+.2%}")
            for reason in decision.reasons:
                lines.append(f"  reason: {reason}")
            _emit(payload, as_json, lines)
            return 0

        if args.command == "record-decision":
            cand_eps = load_episodes(args.candidate)
            base_eps = load_episodes(args.baseline)
            dev_base = load_episodes(args.dev_baseline) if args.dev_baseline else None
            dev_cand = load_episodes(args.dev_candidate) if args.dev_candidate else None
            decision = evaluate_ratchet(
                base_eps,
                cand_eps,
                proposal_id=args.proposal_id,
                track=args.track,
                claims_verified=args.claims_verified,
                verification_evidence=args.evidence,
                alpha=args.alpha,
                require_significance=args.require_significance,
                min_common_tasks=args.min_common,
                max_held_out_losses=args.max_losses,
                max_cost_ratio=args.max_cost_ratio,
                allow_cost_win=not args.no_cost_win,
                dev_baseline=dev_base,
                dev_candidate=dev_cand,
            )
            record = append_decision_record(
                args.log,
                decision,
                reviewer=args.reviewer,
                notes=args.notes,
                signing_key=args.signing_key,
            )
            casebook_record: dict[str, Any] | None = None
            if args.casebook is not None:
                inferred_packs = sorted(
                    {
                        infer_episode_pack_id(ep)
                        for ep in (*cand_eps, *base_eps)
                        if infer_episode_pack_id(ep) != "unclassified"
                    }
                )
                pack_id = (
                    args.pack
                    or (inferred_packs[0] if len(inferred_packs) == 1 else "unclassified")
                )
                harness_ver = (
                    args.harness_version
                    or (cand_eps[0].harness_version if cand_eps else "0.1.0")
                )
                hypothesis = (
                    args.hypothesis
                    or args.notes
                    or f"Proposal {decision.proposal_id} ({decision.track})"
                )
                verdict_up = decision.decision.upper()
                lesson = (
                    "; ".join(decision.reasons)
                    if verdict_up in ("REJECT", "DEFER")
                    else ""
                )
                casebook_record = append_ratchet_casebook_record(
                    args.casebook.expanduser().resolve(),
                    verdict=verdict_up,
                    problem_class=args.problem_class,
                    pack_id=pack_id,
                    model=args.model,
                    harness_version=harness_ver,
                    hypothesis=hypothesis,
                    track=decision.track,
                    observed_delta=comparison_to_observed_delta(decision.comparison),
                    falsification_lesson=lesson,
                    mutation_summary={
                        "proposal_id": decision.proposal_id,
                        "track": decision.track,
                        "notes": args.notes,
                    },
                    eval_context={
                        "decision_id": record["decision_id"],
                        "proposal_id": decision.proposal_id,
                        "common_task_ids": list(decision.comparison.common_task_ids),
                        "claims_verified": decision.claims_verified,
                    },
                )
            payload = {
                "ok": True,
                "log_path": str(args.log.expanduser().resolve()),
                "record": record,
                "casebook_record": casebook_record,
            }
            lines = [
                f"Recorded {record['decision_id']}: {record['proposal_id']} -> {record['decision'].upper()} "
                f"(sha256={record['record_sha256'][:12]}...)"
            ]
            if casebook_record is not None:
                lines.append(
                    f"  casebook: {casebook_record['case_id']} [{casebook_record['verdict']}] "
                    f"problem_class={casebook_record['problem_class']}"
                )
            _emit(payload, as_json, lines)
            return 0

        if args.command == "diagnose":
            cand_eps = load_episodes(args.candidate)
            base_eps = load_episodes(args.baseline) if args.baseline else None
            report = diagnose_pack_episodes(cand_eps, baseline_episodes=base_eps, pack_id=args.pack)
            lines = [f"Pack Diagnosis ({report['pack_count']} domain packs):"]
            for pk in report["packs"]:
                cs = pk["candidate_summary"] or {}
                paired = pk["paired"]
                if paired:
                    lines.append(
                        f"  {pk['pack_id']:24s} | base={paired['baseline_passed']}/{paired['common_tasks']} "
                        f"vs cand={paired['candidate_passed']}/{paired['common_tasks']} "
                        f"(net={paired['net_gain']:+d}, wall_ratio={paired['wall_ratio']})"
                    )
                else:
                    lines.append(
                        f"  {pk['pack_id']:24s} | cand={cs.get('passed', 0)}/{cs.get('total', 0)} "
                        f"({cs.get('pass_rate', 0.0):.1%})"
                    )
                for fl in pk["top_failures"][:3]:
                    lines.append(f"    fail: {fl['failure']} ({fl['count']})")
            _emit(report, as_json, lines)
            return 0

        if args.command == "lineage":
            report = render_pack_lineage(pack_id=args.pack, repo_root=args.repo_root)
            lines = [
                f"MolDarwin Domain Pack Evolution Lineage (packs={report['pack_count']}, chains_valid={report['all_chains_valid']})"
            ]
            for pk in report["packs"]:
                chain_tag = "CHAIN_OK" if pk["chain_valid"] else "CHAIN_ERR"
                lines.append(
                    f"\n[{pk['pack_id']}] ({pk['domain']}) head={pk['current_generation']} [{chain_tag}]"
                )
                for rec in pk["generations"]:
                    m = rec.get("metrics") or {}
                    m_txt = ""
                    if "candidate_passed" in m and "common_tasks" in m:
                        m_txt = (
                            f" | base={m.get('baseline_passed')}/{m['common_tasks']} "
                            f"vs md={m['candidate_passed']}/{m['common_tasks']} (net={m.get('net_gain', 0):+d})"
                        )
                    lines.append(
                        f"  - {rec['generation']:5s} [{rec['verdict']:15s}]{m_txt} "
                        f"hash={str(rec.get('record_hash', ''))[:10]}"
                    )
                    lines.append(f"      diagnosis: {rec.get('diagnosis', '')}")
                    if rec.get("pruned"):
                        lines.append(f"      pruned:    {'; '.join(rec['pruned'])}")
            _emit(report, as_json, lines)
            return 0 if report["ok"] else 1

        if args.command == "record-generation":
            base_eps = load_episodes(args.baseline) if args.baseline else None
            cand_eps = load_episodes(args.candidate) if args.candidate else None
            muts = {
                "track_a_instruments": list(args.mutation_a),
                "track_b_skill": list(args.mutation_b),
                "track_c_guard_routing": list(args.mutation_c),
            }
            res = record_pack_generation(
                args.pack,
                generation=args.generation,
                diagnosis=args.diagnosis,
                mutations=muts,
                pruned=args.pruned,
                baseline_episodes=base_eps,
                candidate_episodes=cand_eps,
                track=args.track,
                reviewer=args.reviewer,
                claims_verified=args.claims_verified,
                verification_evidence=args.evidence,
                explicit_verdict=args.verdict,
                update_pack_manifest=not args.no_update_pack,
                repo_root=args.repo_root,
            )
            rec = res["record"]
            gen_cb_record: dict[str, Any] | None = None
            target_cb: Path | None = None
            if args.casebook is not None:
                target_cb = args.casebook.expanduser().resolve()
            elif args.repo_root is not None:
                candidate_cb = (
                    Path(args.repo_root).expanduser().resolve() / "packs" / "casebook.jsonl"
                )
                if candidate_cb.is_file():
                    target_cb = candidate_cb

            verdict_up = str(rec.get("verdict") or "").strip().upper()
            if target_cb is not None and verdict_up in ("ADMIT", "REJECT", "DEFER"):
                obs_delta: dict[str, Any] = dict(rec.get("metrics") or {})
                # Screen metrics already include the exact pack-scoped, evidence-checked comparison.
                if base_eps is not None and cand_eps is not None and "mcnemar_p_value" not in obs_delta:
                    base_scoped = [
                        e for e in base_eps if infer_episode_pack_id(e) == args.pack
                    ]
                    cand_scoped = [
                        e for e in cand_eps if infer_episode_pack_id(e) == args.pack
                    ]
                    pair_base = base_scoped if (base_scoped and cand_scoped) else base_eps
                    pair_cand = cand_scoped if (base_scoped and cand_scoped) else cand_eps
                    if pair_base and pair_cand:
                        comp = compare_paired_episodes(pair_base, pair_cand)
                        obs_delta = {**obs_delta, **comparison_to_observed_delta(comp)}

                ratchet_reasons = obs_delta.get("ratchet_reasons") or []
                lesson = (
                    ("; ".join(str(r) for r in ratchet_reasons) or args.diagnosis)
                    if verdict_up in ("REJECT", "DEFER")
                    else ""
                )
                harness_ver = (
                    args.harness_version
                    or (cand_eps[0].harness_version if cand_eps else args.generation)
                )
                gen_cb_record = append_ratchet_casebook_record(
                    target_cb,
                    verdict=verdict_up,
                    problem_class=args.problem_class,
                    pack_id=args.pack,
                    model=args.model,
                    harness_version=harness_ver,
                    hypothesis=args.hypothesis or args.diagnosis,
                    track=args.track,
                    observed_delta=obs_delta,
                    falsification_lesson=lesson,
                    mutation_summary={
                        "generation": args.generation,
                        "mutations": muts,
                        "pruned": list(args.pruned),
                    },
                    eval_context={
                        "generation": args.generation,
                        "lineage_record_hash": rec.get("record_hash"),
                        "reviewer": args.reviewer,
                    },
                )

            res["casebook_record"] = gen_cb_record
            lines = [
                f"Recorded {rec['pack_id']}@{rec['generation']} [{rec['verdict']}] "
                f"hash={rec['record_hash'][:12]}..."
            ]
            if gen_cb_record is not None:
                lines.append(
                    f"  casebook: {gen_cb_record['case_id']} [{gen_cb_record['verdict']}] "
                    f"problem_class={gen_cb_record['problem_class']}"
                )
            _emit(res, as_json, lines)
            return 0

        if args.command == "casebook-record":
            record = record_case(
                args.casebook,
                problem_class=args.problem_class,
                pack_id=args.pack,
                model=args.model,
                harness_version=args.harness_version,
                hypothesis=args.hypothesis,
                track=args.track,
                mutation_summary=_json_arg(args.mutation_summary, {}),
                expected_delta=_json_arg(args.expected_delta, {}),
                observed_delta=_json_arg(args.observed_delta, {}),
                verdict=args.verdict,
                falsification_lesson=args.falsification_lesson,
                eval_context=_json_arg(args.eval_context, {}),
                case_id=args.case_id,
            )
            payload = {"ok": True, "schema": CASEBOOK_SCHEMA, "record": record}
            lines = [
                f"Recorded {record['case_id']} [{record['verdict']}] "
                f"problem_class={record['problem_class']} hash={record['record_hash'][:12]}..."
            ]
            _emit(payload, as_json, lines)
            return 0

        if args.command == "casebook-query":
            cases = query_casebook(
                args.casebook,
                problem_class=args.problem_class,
                pack_id=args.pack,
                model=args.model,
                verdict=args.verdict,
            )
            payload = {
                "ok": True,
                "schema": CASEBOOK_SCHEMA,
                "casebook": str(args.casebook.expanduser()),
                "count": len(cases),
                "cases": cases,
            }
            lines = [f"casebook matches: {len(cases)}"]
            for case in cases:
                lines.append(
                    f"  {case['case_id']} [{case['verdict']}] {case['problem_class']} "
                    f"({case['pack_id']}, {case['model']})"
                )
            _emit(payload, as_json, lines)
            return 0

        if args.command == "casebook-verify":
            chain = verify_casebook_chain(args.casebook)
            payload = {
                "ok": chain["valid"],
                "schema": CASEBOOK_SCHEMA,
                "casebook": str(args.casebook.expanduser()),
                **chain,
            }
            lines = [
                f"casebook chain valid={chain['valid']} count={chain['count']} "
                f"head={str(chain['head_hash'])[:12]}"
            ]
            for error in chain["errors"]:
                lines.append(f"  error: {error}")
            _emit(payload, as_json, lines)
            return 0 if chain["valid"] else 1
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        err_payload = {"ok": False, "error": str(exc)}
        if as_json:
            print(json.dumps(err_payload, indent=2, sort_keys=True))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
