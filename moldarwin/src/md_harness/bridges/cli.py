"""Unified CLI ``md-bridge`` for cross-pillar handoff contracts and active DMTA campaigns."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .campaign import run_dmta_campaign
from .cat_to_origin import build_cat_to_origin_manifest
from .cat_to_prism import DEFAULT_MIN_Z_SPREAD, validate_cat_to_prism
from .origin_to_cat import build_origin_to_cat_manifest
from .prism_to_cat import build_prism_to_cat_handoff


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-bridge",
        description="Fail-closed cross-pillar artifact bridges (MolOrigin <-> MolCat <-> PRISM).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    o2c = sub.add_parser(
        "origin-to-cat",
        help="Validate a MolOrigin target bundle and emit a deterministic MolCat input manifest",
    )
    o2c.add_argument("bundle_dir", type=Path, help="Path to MolOrigin bundle directory")
    o2c.add_argument("--output", type=Path, help="Write manifest JSON to path")
    o2c.add_argument("--library-tsv", type=Path, help="Write deterministic MolCat library TSV")
    o2c.add_argument(
        "--ledger-dir",
        type=Path,
        default=None,
        help="Optional WorkspaceLedger directory to commit candidates, literature measurements, and retired structures",
    )
    o2c.add_argument(
        "--strict",
        action="store_true",
        help="Fail closed if any unresolved structures or compounds are present",
    )
    o2c.add_argument("--json", action="store_true", dest="json_output")

    c2p = sub.add_parser(
        "cat-to-prism",
        help="Validate SDF / md_system_input handoffs before PRISM force-field build",
    )
    c2p.add_argument("inputs", nargs="+", type=Path, help="SDF/MOL or md_system_input JSON files")
    c2p.add_argument("--receptor", type=Path, help="Optional receptor PDB to validate and hash")
    c2p.add_argument(
        "--min-z-spread",
        type=float,
        default=DEFAULT_MIN_Z_SPREAD,
        help="Minimum z-coordinate spread to accept as 3D (default 1e-4)",
    )
    c2p.add_argument(
        "--allow-partial",
        action="store_true",
        help="Return ok=true when at least one record passes even if others fail",
    )
    c2p.add_argument(
        "--ledger-dir",
        type=Path,
        default=None,
        help="Optional WorkspaceLedger directory to commit artifacts, predicted_model metrics, and pose hypotheses",
    )
    c2p.add_argument(
        "--route-uncertainty",
        action="store_true",
        help="Route accepted candidates across 3 uncertainty zones (accept_high_conf, escalate_high_fidelity, reject_cheap)",
    )
    c2p.add_argument("--score-key", default="score", help="Property key for candidate score (default: score)")
    c2p.add_argument(
        "--uncertainty-key",
        default="uncertainty",
        help="Property key for score uncertainty/error (default: uncertainty)",
    )
    c2p.add_argument(
        "--samples-key",
        default="score_samples",
        help="Property key for bootstrap score samples (default: score_samples)",
    )
    c2p.add_argument("--pass-threshold", type=float, default=None, help="High-confidence pass threshold")
    c2p.add_argument("--fail-threshold", type=float, default=None, help="Cheap-reject fail threshold")
    c2p.add_argument("--alpha", type=float, default=0.10, help="Two-sided CI alpha level (default: 0.10)")
    c2p.add_argument(
        "--lower-is-better",
        action="store_true",
        help="Treat lower scores as more favorable (e.g. docking kcal/mol)",
    )
    c2p.add_argument(
        "--router-calibration",
        type=Path,
        default=None,
        help="Optional L2 conformal router_calibration.json path",
    )
    c2p.add_argument("--output", type=Path, help="Write validation manifest JSON to path")
    c2p.add_argument("--json", action="store_true", dest="json_output")

    p2c = sub.add_parser(
        "prism-to-cat",
        help="Validate PRISM molecules_h/ generation outputs and/or normalize MD/FEP summaries",
    )
    p2c.add_argument(
        "--run-dir",
        "--generation-manifest",
        dest="generation_manifest",
        type=Path,
        help="PRISM generation run directory or manifest.json",
    )
    p2c.add_argument(
        "--summary",
        action="append",
        default=[],
        type=Path,
        help="PRISM MD/FEP summary JSON path (repeatable)",
    )
    p2c.add_argument("--model", action="append", default=[], help="Filter generation models")
    p2c.add_argument("--only-pass", action="store_true", help="Accept only audit_status=PASS")
    p2c.add_argument("--strict", action="store_true", help="Fail if any candidate is rejected")
    p2c.add_argument(
        "--ledger-dir",
        type=Path,
        default=None,
        help="Optional WorkspaceLedger directory for VerMem provenance commit and cascade falsification",
    )
    p2c.add_argument(
        "--no-auto-retire-falsified",
        dest="auto_retire_falsified",
        action="store_false",
        default=True,
        help="Disable automatic premise retirement and pose hypothesis falsification",
    )
    p2c.add_argument("--output", type=Path, help="Write handoff JSON to path")
    p2c.add_argument("--json", action="store_true", dest="json_output")

    c2o = sub.add_parser(
        "cat-to-origin",
        help="Package MolCat shortlisted SMILES/SDF into a source-sdf manifest with SHA-256",
    )
    c2o.add_argument("shortlist", type=Path, help="Shortlist file (.sdf, .smi, .tsv, .csv, .json)")
    c2o.add_argument("--package-dir", type=Path, help="Directory to package verified inputs")
    c2o.add_argument("--sourcing-out-dir", type=Path, help="Output directory hint for source-sdf")
    c2o.add_argument("--max-mcule-queries", type=int, default=20)
    c2o.add_argument(
        "--ledger-dir",
        type=Path,
        default=None,
        help="Optional WorkspaceLedger directory to attach sourcing shortlist and record packaging event",
    )
    c2o.add_argument("--output", type=Path, help="Write manifest JSON to path")
    c2o.add_argument("--json", action="store_true", dest="json_output")

    camp = sub.add_parser(
        "run-campaign",
        help="Run a closed-loop multi-pillar active DMTA campaign over a shared WorkspaceLedger",
    )
    camp.add_argument("--output-dir", type=Path, required=True, help="Campaign output directory")
    camp.add_argument(
        "--ledger-dir",
        type=Path,
        default=None,
        help="Shared WorkspaceLedger directory (defaults to <output-dir>/.md_harness/ledger)",
    )
    camp.add_argument("--origin-bundle", type=Path, default=None, help="MolOrigin bundle directory")
    camp.add_argument(
        "--round1-input",
        dest="round1_inputs",
        action="append",
        default=[],
        type=Path,
        help="Round-1 MolCat 3D+H SDF or handoff JSON (repeatable)",
    )
    camp.add_argument("--receptor", type=Path, default=None, help="Optional receptor PDB path")
    camp.add_argument(
        "--prism-summary",
        dest="prism_summaries",
        action="append",
        default=[],
        type=Path,
        help="PRISM MD/FEP summary JSON path (repeatable)",
    )
    camp.add_argument(
        "--prism-run-dir",
        "--prism-generation-manifest",
        dest="prism_generation_manifest",
        type=Path,
        default=None,
        help="Optional PRISM generation run directory or manifest.json",
    )
    camp.add_argument(
        "--round2-input",
        dest="round2_inputs",
        action="append",
        default=[],
        type=Path,
        help="Optional Round-2 MolCat 3D+H SDF/JSON inputs for re-triage (repeatable)",
    )
    camp.add_argument("--min-z-spread", type=float, default=DEFAULT_MIN_Z_SPREAD)
    camp.add_argument(
        "--disallow-partial",
        dest="allow_partial",
        action="store_false",
        default=True,
    )
    camp.add_argument(
        "--route-uncertainty",
        dest="route_uncertainty",
        action="store_true",
        default=True,
        help="Enable 3-Zone statistical uncertainty routing (enabled by default)",
    )
    camp.add_argument(
        "--no-route-uncertainty",
        dest="route_uncertainty",
        action="store_false",
    )
    camp.add_argument("--score-key", default="score")
    camp.add_argument("--uncertainty-key", default="uncertainty")
    camp.add_argument("--samples-key", default="score_samples")
    camp.add_argument("--pass-threshold", type=float, default=None)
    camp.add_argument("--fail-threshold", type=float, default=None)
    camp.add_argument("--alpha", type=float, default=0.10)
    camp.add_argument("--lower-is-better", action="store_true")
    camp.add_argument(
        "--router-calibration",
        type=Path,
        default=None,
        help="Optional L2 conformal router_calibration.json path",
    )
    camp.add_argument(
        "--no-auto-retire-falsified",
        dest="auto_retire_falsified",
        action="store_false",
        default=True,
    )
    camp.add_argument(
        "--no-package-sourcing",
        dest="package_sourcing",
        action="store_false",
        default=True,
    )
    camp.add_argument("--strict", action="store_true")
    camp.add_argument("--campaign-id", default=None)
    camp.add_argument("--output", type=Path, help="Write campaign report JSON to path")
    camp.add_argument("--json", action="store_true", dest="json_output")

    return parser


def _write_output(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "origin-to-cat":
        result = build_origin_to_cat_manifest(
            args.bundle_dir,
            strict=args.strict,
            library_tsv_out=args.library_tsv,
            ledger_dir=args.ledger_dir,
        )
    elif args.command == "cat-to-prism":
        result = validate_cat_to_prism(
            args.inputs,
            receptor_pdb=args.receptor,
            min_z_spread=args.min_z_spread,
            allow_partial=args.allow_partial,
            ledger_dir=args.ledger_dir,
            route_uncertainty=args.route_uncertainty,
            score_key=args.score_key,
            uncertainty_key=args.uncertainty_key,
            samples_key=args.samples_key,
            pass_threshold=args.pass_threshold,
            fail_threshold=args.fail_threshold,
            alpha=args.alpha,
            higher_is_better=not args.lower_is_better,
            router_calibration=args.router_calibration,
        )
    elif args.command == "prism-to-cat":
        result = build_prism_to_cat_handoff(
            generation_manifest=args.generation_manifest,
            summary_paths=args.summary,
            models=args.model or None,
            only_pass=args.only_pass,
            strict=args.strict,
            ledger_dir=args.ledger_dir,
            auto_retire_falsified=args.auto_retire_falsified,
        )
    elif args.command == "cat-to-origin":
        result = build_cat_to_origin_manifest(
            args.shortlist,
            package_dir=args.package_dir,
            output_dir_hint=args.sourcing_out_dir,
            max_mcule_queries=args.max_mcule_queries,
            ledger_dir=args.ledger_dir,
        )
    elif args.command == "run-campaign":
        result = run_dmta_campaign(
            output_dir=args.output_dir,
            ledger_dir=args.ledger_dir,
            origin_bundle_dir=args.origin_bundle,
            round1_candidates=args.round1_inputs,
            receptor_pdb=args.receptor,
            prism_summary_paths=args.prism_summaries,
            prism_generation_manifest=args.prism_generation_manifest,
            round2_candidates=args.round2_inputs,
            min_z_spread=args.min_z_spread,
            allow_partial=args.allow_partial,
            route_uncertainty=args.route_uncertainty,
            score_key=args.score_key,
            uncertainty_key=args.uncertainty_key,
            samples_key=args.samples_key,
            pass_threshold=args.pass_threshold,
            fail_threshold=args.fail_threshold,
            alpha=args.alpha,
            higher_is_better=not args.lower_is_better,
            router_calibration=args.router_calibration,
            auto_retire_falsified=args.auto_retire_falsified,
            package_sourcing=args.package_sourcing,
            strict=args.strict,
            campaign_id=args.campaign_id,
        )
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2

    _write_output(getattr(args, "output", None), result)
    print(json.dumps(result, indent=2 if args.json_output else None, sort_keys=True))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
