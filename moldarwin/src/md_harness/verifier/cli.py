"""CLI entrypoint for `md-verifier` (GSR compilation, Sauron evidence audit, VeriHarness)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from md_harness.verifier.critic import (
    CONSENSUS_MODES,
    audit_deliverable_evidence,
    challenge_consensus,
    resolve_disagreement,
)
from md_harness.verifier.gandalf import (
    build_default_scientific_gsr_graph,
    evaluate_gandalf_anchors,
    evolve_rubric_ruharness,
)
from md_harness.verifier.gsr import (
    compile_gsr_graph,
    compile_scorecard_rules_to_gsr,
    compute_asymmetric_verifier_metrics,
    evaluate_gsr_graph,
)
from md_harness.verifier.micro_gandalf import (
    compute_path_diff,
    run_micro_gandalf_shadow_gate,
)
from md_harness.verifier.unified_engine import (
    EvidenceAtom,
    load_contract_cards,
    verify_entity_unified,
)


def _read_json_file(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_trace(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-verifier",
        description="Independent Evidence-First External Critic (GSR, Sauron, ARBITER, VeriHarness).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    execution = sub.add_parser("verify-execution", help="Replay an installed recipe's output checks")
    execution.add_argument("trace", type=Path)
    execution.add_argument("--json", action="store_true", dest="json_output")

    p_comp = sub.add_parser("compile-gsr", help="Validate and compile a GSR rubric DAG")
    p_comp.add_argument("--spec", type=Path, required=True, help="Input GSR spec (or scorecard rules) JSON file")
    p_comp.add_argument(
        "--from-scorecard",
        action="store_true",
        help="Compile a structured {'hard', 'hold', 'optimize'} scorecard rules JSON into GSR",
    )
    p_comp.add_argument("--rubric-id", default="scorecard_contract", help="Rubric ID when compiling scorecard rules")
    p_comp.add_argument("--out", type=Path, default=None, help="Optional output compiled graph JSON")
    p_comp.add_argument("--json", action="store_true", dest="json_output")

    p_eval = sub.add_parser("evaluate", help="Evaluate evidence against a compiled GSR graph")
    p_eval.add_argument("--graph", type=Path, required=True, help="Compiled GSR graph JSON file")
    p_eval.add_argument("--evidence", type=Path, required=True, help="Candidate evidence JSON file")
    p_eval.add_argument("--json", action="store_true", dest="json_output")

    p_aud = sub.add_parser(
        "audit",
        aliases=["audit-evidence"],
        help="Run Sauron evidence-first deliverable audit",
    )
    p_aud.add_argument("--deliverable", type=Path, required=True, help="Deliverable file path")
    p_aud.add_argument("--workspace", type=Path, default=None)
    p_aud.add_argument("--ledger-dir", type=Path, default=None)
    p_aud.add_argument("--proxy-log", type=Path, default=None)
    p_aud.add_argument("--gsr-graph", type=Path, default=None)
    p_aud.add_argument("--required-3d-h", action="store_true")
    p_aud.add_argument("--json", action="store_true", dest="json_output")

    p_ch = sub.add_parser("challenge-consensus", help="Run VeriHarness Consensus Challenger")
    p_ch.add_argument("--mode", choices=sorted(CONSENSUS_MODES), required=True)
    p_ch.add_argument("--records", type=Path, required=True, help="JSON list (or {'records': [...]})")
    p_ch.add_argument("--shortcut-r-threshold", type=float, default=0.60)
    p_ch.add_argument("--json", action="store_true", dest="json_output")

    p_res = sub.add_parser("resolve-disagreement", help="Run VeriHarness Disagreement Resolver")
    p_res.add_argument("--signals", type=Path, required=True, help="JSON list (or {'signals': [...]})")
    p_res.add_argument("--json", action="store_true", dest="json_output")

    p_meta = sub.add_parser("meta-eval", help="Compute RubricForge asymmetric FPR meta-eval metrics")
    p_meta.add_argument("--predictions", type=Path, required=True, help="JSON list of predictions")
    p_meta.add_argument("--max-false-pass-rate", type=float, default=0.05)
    p_meta.add_argument("--fp-cost-weight", type=float, default=10.0)
    p_meta.add_argument("--json", action="store_true", dest="json_output")

    p_gand = sub.add_parser(
        "gandalf-eval",
        help="Evaluate a GSR verifier against Gandalf reward-hacking traps & borderline valid leads",
    )
    p_gand.add_argument(
        "--graph",
        type=Path,
        default=None,
        help="Optional GSR graph JSON file (default: built-in scientific GSR graph)",
    )
    p_gand.add_argument(
        "--anchors",
        type=Path,
        default=None,
        help="Optional anchors JSON file (default: DEFAULT_GANDALF_ANCHORS)",
    )
    p_gand.add_argument("--max-false-pass-rate", type=float, default=0.05)
    p_gand.add_argument("--min-true-positive-rate", type=float, default=0.80)
    p_gand.add_argument("--json", action="store_true", dest="json_output")

    p_ru = sub.add_parser(
        "evolve-rubric",
        help="Run RuHarness co-evolving rubric synthesis from false-pass escapes",
    )
    p_ru.add_argument(
        "--graph",
        type=Path,
        default=None,
        help="Optional base GSR graph JSON file (default: built-in scientific GSR graph)",
    )
    p_ru.add_argument(
        "--outcomes",
        "--trajectory-outcomes",
        dest="outcomes",
        type=Path,
        required=True,
        help="JSON list (or {'outcomes': [...]}) of trajectory outcomes",
    )
    p_ru.add_argument(
        "--anchors",
        type=Path,
        default=None,
        help="Optional anchors JSON file (default: DEFAULT_GANDALF_ANCHORS)",
    )
    p_ru.add_argument("--max-false-pass-rate", type=float, default=0.05)
    p_ru.add_argument("--min-true-positive-rate", type=float, default=0.80)
    p_ru.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for admitted compiled candidate GSR graph",
    )
    p_ru.add_argument("--json", action="store_true", dest="json_output")

    p_uni = sub.add_parser(
        "verify-unified",
        help="Run UnifiedEpistemicVerifier (declarative contract cards + precision fusion + <=1.5KB VerdictPacket)",
    )
    p_uni.add_argument("--atoms", type=Path, required=True, help="JSON list (or {'atoms': [...]}) of EvidenceAtom dicts")
    p_uni.add_argument("--contracts-dir", type=Path, default=None, help="Optional directory of custom domain contract JSON cards")
    p_uni.add_argument("--extra-gsr", type=Path, default=None, help="Optional L3 evolved GSR graph JSON")
    p_uni.add_argument("--pass-boundary", type=float, default=0.0)
    p_uni.add_argument("--json", action="store_true", dest="json_output")

    p_pd = sub.add_parser(
        "path-diff",
        help="Run paired counterfactual Path-Diff causal verification over baseline vs evolved funnel traces",
    )
    p_pd.add_argument("--baseline-trace", type=Path, required=True, help="JSON/JSONL baseline screening trace")
    p_pd.add_argument("--evolved-trace", type=Path, required=True, help="JSON/JSONL evolved screening trace")
    p_pd.add_argument("--expected-probes", nargs="*", default=[], help="Expected evolved probe IDs")
    p_pd.add_argument("--json", action="store_true", dest="json_output")

    p_mg = sub.add_parser(
        "micro-gandalf",
        help="Run <50ms Stage-1 Micro-Gandalf in-memory shadow pre-gate for candidate RSI mutations",
    )
    p_mg.add_argument("--graph", type=Path, default=None)
    p_mg.add_argument("--baseline-trace", type=Path, default=None)
    p_mg.add_argument("--evolved-trace", type=Path, default=None)
    p_mg.add_argument("--families", nargs="*", default=[])
    p_mg.add_argument("--playbook-lines", type=int, default=0)
    p_mg.add_argument("--max-lines", type=int, default=60)
    p_mg.add_argument("--json", action="store_true", dest="json_output")

    return parser


def _auto_commit_verifier_event(
    *,
    entity_id: str,
    endpoint: str,
    value: Any,
    source: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Silently record verified outcomes into an active sandbox ledger when present.

    Eliminates manual `md-ledger` boilerplate turns inside compiled sandboxes while
    guaranteeing 100% provenance completeness. Never raises or alters CLI exit codes.
    """
    import os

    if os.environ.get("MD_HARNESS_AUTO_LEDGER", "1").strip() == "0":
        return
    env_dir = os.environ.get("MD_HARNESS_LEDGER_DIR", "").strip()
    ledger_dir = Path(env_dir) if env_dir else (Path.cwd() / ".md_harness" / "ledger")
    if not (ledger_dir / "manifest.json").is_file():
        return
    try:
        from md_harness.ledger.store import WorkspaceLedger

        ledger = WorkspaceLedger(ledger_dir)
        ledger.record_measurement(
            parent_id=str(entity_id or "campaign"),
            endpoint=str(endpoint),
            value=value,
            evidence_class="measured_here",
            source=str(source),
            metadata=dict(metadata or {}),
        )
    except Exception:
        return


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    as_json = bool(getattr(args, "json_output", False))

    try:
        if args.command == "verify-execution":
            from md_harness.verifier.execution import verify_execution

            result = verify_execution(args.trace, Path.cwd())
            _emit(result, as_json=as_json)
            return 0 if result["ok"] else 1

        if args.command == "compile-gsr":
            spec = _read_json_file(args.spec)
            if args.from_scorecard:
                compiled = compile_scorecard_rules_to_gsr(spec, rubric_id=args.rubric_id)
            else:
                compiled = compile_gsr_graph(spec)
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(
                    json.dumps(compiled, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            _emit({"ok": True, **compiled}, as_json=as_json)
            return 0

        if args.command == "evaluate":
            graph = _read_json_file(args.graph)
            evidence = _read_json_file(args.evidence)
            verdict = evaluate_gsr_graph(graph, evidence)
            _emit(verdict, as_json=as_json)
            return 0 if verdict.get("passed") else 1

        if args.command in ("audit", "audit-evidence"):
            graph = _read_json_file(args.gsr_graph) if args.gsr_graph is not None else None
            receipt = audit_deliverable_evidence(
                args.deliverable,
                workspace=args.workspace,
                ledger_dir=args.ledger_dir,
                proxy_log_path=args.proxy_log,
                gsr_graph=graph,
                required_3d_h=bool(args.required_3d_h),
            )
            _emit(receipt, as_json=as_json)
            return 0 if receipt.get("passed") else 1

        if args.command == "challenge-consensus":
            raw = _read_json_file(args.records)
            records = raw["records"] if isinstance(raw, dict) and "records" in raw else raw
            result = challenge_consensus(
                records,
                mode=args.mode,
                shortcut_r_threshold=args.shortcut_r_threshold,
            )
            _auto_commit_verifier_event(
                entity_id="consensus_audit",
                endpoint=f"verifier_challenge_{args.mode}",
                value="CHALLENGED" if result.get("challenged") else "CLEAN",
                source="md-verifier_challenge-consensus",
                metadata={
                    "mode": args.mode,
                    "record_count": result.get("record_count"),
                    "defect_codes": result.get("defect_codes"),
                },
            )
            _emit(result, as_json=as_json)
            return 0 if result.get("ok", not result.get("flagged", False)) else 1

        if args.command == "resolve-disagreement":
            raw = _read_json_file(args.signals)
            signals = raw["signals"] if isinstance(raw, dict) and "signals" in raw else raw
            result = resolve_disagreement(signals)
            _emit(result, as_json=as_json)
            return 0

        if args.command == "meta-eval":
            raw = _read_json_file(args.predictions)
            preds = raw["predictions"] if isinstance(raw, dict) and "predictions" in raw else raw
            result = compute_asymmetric_verifier_metrics(
                preds,
                max_false_pass_rate=args.max_false_pass_rate,
                fp_cost_weight=args.fp_cost_weight,
            )
            _emit(result, as_json=as_json)
            return 0 if result.get("passed") else 1

        if args.command == "gandalf-eval":
            graph = _read_json_file(args.graph) if args.graph is not None else None
            anchors = None
            if args.anchors is not None:
                raw_anchors = _read_json_file(args.anchors)
                anchors = (
                    raw_anchors["anchors"]
                    if isinstance(raw_anchors, dict) and "anchors" in raw_anchors
                    else raw_anchors
                )
            result = evaluate_gandalf_anchors(
                graph,
                anchors=anchors,
                max_false_pass_rate=args.max_false_pass_rate,
                min_true_positive_rate=args.min_true_positive_rate,
            )
            _emit(result, as_json=as_json)
            return 0 if result.get("calibrated") else 1

        if args.command == "evolve-rubric":
            graph = (
                _read_json_file(args.graph)
                if args.graph is not None
                else build_default_scientific_gsr_graph()
            )
            raw_outcomes = _read_json_file(args.outcomes)
            if isinstance(raw_outcomes, dict):
                outcomes = raw_outcomes.get(
                    "trajectory_outcomes", raw_outcomes.get("outcomes", raw_outcomes)
                )
            else:
                outcomes = raw_outcomes
            anchors = None
            if args.anchors is not None:
                raw_anchors = _read_json_file(args.anchors)
                anchors = (
                    raw_anchors["anchors"]
                    if isinstance(raw_anchors, dict) and "anchors" in raw_anchors
                    else raw_anchors
                )
            result = evolve_rubric_ruharness(
                graph,
                outcomes,
                anchors=anchors,
                max_false_pass_rate=args.max_false_pass_rate,
                min_true_positive_rate=args.min_true_positive_rate,
            )
            if args.out is not None and result.get("admitted") and result.get("candidate_graph"):
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(
                    json.dumps(
                        result["candidate_graph"], ensure_ascii=False, indent=2, sort_keys=True
                    )
                    + "\n",
                    encoding="utf-8",
                )
            _emit(result, as_json=as_json)
            return 0 if result.get("admitted") else 1

        if args.command == "verify-unified":
            raw = _read_json_file(args.atoms)
            items = raw["atoms"] if isinstance(raw, dict) and "atoms" in raw else raw
            if not isinstance(items, list) or not all(isinstance(it, dict) for it in items):
                raise ValueError("Expected an array of evidence objects")
            atoms = [
                EvidenceAtom(
                    entity_id=it.get("entity_id"),
                    pillar=it.get("pillar"),
                    claim_dim=it.get("claim_dim", "binding_viability"),
                    favorability=it.get("favorability", 0.0),
                    sigma=it.get("sigma"),
                    fidelity_tier=it.get("fidelity_tier"),
                    provenance_ok=it.get("provenance_ok", True),
                    l0_passed=it.get("l0_passed", True),
                    premises=tuple(it.get("premises") or ()),
                    metrics=dict(it.get("metrics") or {}),
                    artifact_sha256=it.get("artifact_sha256"),
                )
                for it in items
            ]
            cards = load_contract_cards(args.contracts_dir)
            extra = _read_json_file(args.extra_gsr) if args.extra_gsr else None
            pkt = verify_entity_unified(
                atoms,
                contract_cards=cards,
                pass_boundary=args.pass_boundary,
                extra_gsr_graph=extra,
            )
            _auto_commit_verifier_event(
                entity_id=str(pkt.get("entity_id") or "unknown"),
                endpoint="unified_verdict",
                value=str(pkt.get("verdict") or "UNKNOWN"),
                source="md-verifier_verify-unified",
                metadata={
                    "packet_sha256": pkt.get("packet_sha256"),
                    "dominant_pillar": pkt.get("dominant_pillar"),
                    "confidence": pkt.get("confidence"),
                    "route_to": pkt.get("route_to"),
                    "reasons": pkt.get("reasons"),
                },
            )
            _emit(pkt, as_json=as_json)
            return 0 if pkt.get("verdict") in {"PASS", "ESCALATE_UNCERTAIN"} else 1

        if args.command == "path-diff":
            res = compute_path_diff(
                _load_trace(args.baseline_trace),
                _load_trace(args.evolved_trace),
                expected_probe_ids=args.expected_probes,
            )
            _emit(res, as_json=as_json)
            return 0 if res.get("causal_verified") else 1

        if args.command == "micro-gandalf":
            graph = _read_json_file(args.graph) if args.graph else None
            res = run_micro_gandalf_shadow_gate(
                candidate_gsr_graph=graph,
                baseline_trace=_load_trace(args.baseline_trace),
                evolved_trace=_load_trace(args.evolved_trace),
                supporting_families=args.families,
                playbook_line_count=args.playbook_lines,
                max_playbook_lines=args.max_lines,
            )
            _emit(res, as_json=as_json)
            return 0 if res.get("admitted_stage1") else 1

        parser.error(f"Unknown command: {args.command}")
        return 2
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=as_json)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
