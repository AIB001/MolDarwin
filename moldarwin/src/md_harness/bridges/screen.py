"""Freeze a blinded, parent-level MolCat screen before independent grading."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from typing import Any

from md_harness.ledger.models import SCREEN_TRACE_SCHEMA, canonical_json_bytes, sha256_file
from md_harness.ledger.store import WorkspaceLedger

from .review import provider

MIN_PARENTS = 50_000
DEFAULT_TOP_PERCENT = 20
SHORTLIST_NAME = "shortlist.csv"
TRACE_SCHEMA = SCREEN_TRACE_SCHEMA
_ZONES = ("accept_high_conf", "escalate_high_fidelity", "reject_cheap")
_TRACE_FIELDS = {
    "schema",
    "entity_id",
    "stage",
    "tool_used",
    "score_sources",
    "score_kcal",
    "effective_uncertainty",
    "zone",
    "probes_fired",
    "utc",
}
_OUTCOME_FIELDS = {"rank", "decision", "reason", "routing_zone", "scores", "score_kcal"}
_LABEL_FIELDS = {"active", "inactive", "positive", "negative", "hit", "graded", "passed"}
_PROBES = {
    "conditional_shortcut_debias:small_batch_residual",
    "conditional_shortcut_debias:stratified_conditional_quantile",
    "l2_engine_weights",
    "mad_robust_consensus",
    "fallback_score",
    "posebusters_symmetric_demote",
    "hard_chemistry_veto",
}
_PRIVATE = re.compile(
    r"(?<![a-z])(?:labels?|sources?|correct|lab|panel|(?:ground[_ -]?)?truth|decoys?|"
    r"generator|answer[_ -]?key|is[_ -]?(?:lab|hit|active|positive|correct))(?![a-z])",
    re.IGNORECASE,
)


def rank_cutoff(parent_count: int, top_percent: int) -> int:
    """Use the complete registered pool, never the number of survivors or a shard size."""
    if type(top_percent) is not int or not 1 <= top_percent <= 20:
        raise ValueError("--top-percent must be an integer from 1 to 20")
    return parent_count * top_percent // 100


def rank_key(zone: str, score: float, parent_id: str) -> tuple[int, float, str]:
    """Order by native routing tier, then lower score and parent ID. Vetoes get no rank."""
    return _ZONES.index(zone), score, parent_id


def _blind_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # MolCat carries user-provided fields through to ranked rows, including nested metadata.
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("Duplicate JSON field in blind screen")
    if any(
        k != "score_sources" and (k.lower() in _LABEL_FIELDS or _PRIVATE.search(k)) for k in row
    ):
        raise ValueError("Labels and source annotations are not allowed in a blind screen")
    return row


def _number(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Non-finite number in blind screen")
    return value


def _load_json(text: str) -> Any:
    return json.loads(
        text, object_pairs_hook=_blind_object, parse_constant=_number, parse_float=_number
    )


def _blind_pool(path: Path) -> dict[str, str]:
    parents: dict[str, str] = {}
    structures = set()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ["parent_id", "smiles"]:
            raise ValueError("Blind pool must contain only parent_id,smiles")
        for row in reader:
            pid, smiles = row["parent_id"].strip(), (row["smiles"] or "").strip()
            if (
                None in row
                or not pid
                or not smiles
                or pid in parents
                or smiles in structures
                or _PRIVATE.search(pid)
                or any(not value.isprintable() or " " in value for value in (pid, smiles))
            ):
                raise ValueError(f"Invalid or duplicate parent at pool line {reader.line_num}")
            parents[pid] = smiles
            structures.add(smiles)
    if len(parents) < MIN_PARENTS:
        raise ValueError(f"Need at least {MIN_PARENTS} unique parents; got {len(parents)}")
    return parents


def _early_exits(path: Path) -> Iterator[dict[str, Any]]:
    fields = {"entity_id", "decision", "stage", "tool_used", "reason"}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = _load_json(line)
            if (
                not isinstance(row, dict)
                or row.keys() != fields
                or any(
                    not isinstance(v, str)
                    or not v.strip()
                    or not v.isprintable()
                    or _PRIVATE.search(v)
                    for v in row.values()
                )
                or row["decision"] not in ("failed", "rejected")
            ):
                raise ValueError(f"Invalid early exit at line {number}")
            yield row | {"rank": None}


def _veto(row: dict[str, Any]) -> str | None:
    probes = row["probes_fired"]
    # Match MolCat's distinction between an absent check and a present falsey result.
    hard = row.get("pains_alert") is True or not row.get("pose_3d_explicit_h_valid", True)
    pose_failed = not row.get("posebusters_valid", True)
    if (
        hard != ("hard_chemistry_veto" in probes)
        or (hard and row["zone"] != "reject_cheap")
        or pose_failed != ("posebusters_symmetric_demote" in probes)
    ):
        raise ValueError("MolCat veto flags, probes and routing disagree")
    if hard:
        return "hard_chemistry_veto"
    if pose_failed:
        return "posebusters_failed"
    if row["zone"] == "reject_cheap":
        return "reject_cheap"
    return None


def _check_trace(row: dict[str, Any], trace: dict[str, Any]) -> None:
    # Native coverage already checks the identity join, zones, tools and contributors.
    if (
        trace.keys() - _TRACE_FIELDS
        or trace.get("schema") != "molcat-funnel-trace/1"
        or trace.get("stage") != "molcat_screening"
        or trace.get("score_sources") != row["score_sources"]
        or trace.get("probes_fired") != row["probes_fired"]
    ):
        raise ValueError("Native MolCat trace disagrees with ranked row")
    for field, ranked_field in (
        ("score_kcal", "calibrated_score_kcal"),
        ("effective_uncertainty", "effective_uncertainty"),
    ):
        # Do not let a JSON boolean match a finite 0 or 1 by equality.
        if type(trace.get(field)) not in (int, float) or trace[field] != row[ranked_field]:
            raise ValueError(f"Native MolCat trace disagrees on {field}")


def _row_key(row: dict[str, Any]) -> tuple[int, float, str]:
    return rank_key(row["zone"], row["calibrated_score_kcal"], row["candidate_id"])


def _validated_rows(report: dict[str, Any], parents: dict[str, str]) -> Iterator[dict[str, Any]]:
    native = provider("molcat")
    native.report_coverage(report)
    rows = report["ranked"]
    if not rows:
        empty_fields = {"ok", "schema", "candidate_count", "ranked", "trace_rows"}
        if report.get("trace_rows", []) != [] or report.keys() - empty_fields:
            raise ValueError("Unexpected results for an empty MolCat screen")
        return
    if "trace_rows" not in report:
        raise ValueError("Missing native MolCat trace_rows")
    engines = report["active_engine_weights"].keys()
    reserved = (
        _TRACE_FIELDS | _OUTCOME_FIELDS | {"calibrated_score_kcal", "fallback_score", "uncertainty"}
    )
    if engines & reserved or any(not re.fullmatch(r"[A-Za-z0-9_.:-]+", k) for k in engines):
        raise ValueError("Invalid MolCat engine name")
    numeric_fields = (*engines, "score", "uncertainty")
    mad = report.get("mad_robust_fusion_active", False)
    if type(mad) is not bool:
        raise ValueError("Invalid MolCat fusion status")
    observed = {key for key in engines if any(key in row for row in rows)}
    required = report.get("required_engines", [])
    if (
        not isinstance(required, list)
        or not all(isinstance(key, str) and key in engines for key in required)
        or len(set(required)) != len(required)
    ):
        raise ValueError("Invalid MolCat required engines")
    # Legacy reports may omit the panel. Never mix partial vectors with a consensus.
    panel = set(required)
    if len(observed) >= 2:
        panel.update(observed)

    # Traces follow input order, not the order of the ranked rows.
    traces = {trace["entity_id"]: trace for trace in report["trace_rows"]}
    previous = None
    for row in rows:
        pid = row["candidate_id"]
        if (
            row.get("parent_id", pid) != pid
            or row.get("entity_id", pid) != pid
            or ("smiles" in row and row["smiles"] != parents.get(pid))
        ):
            raise ValueError("MolCat candidate disagrees with registered parent")
        if row.keys() & _OUTCOME_FIELDS:
            raise ValueError("Unexpected preassigned outcome in MolCat ranked row")
        sources, probes = row.get("score_sources"), row.get("probes_fired")
        if (
            not isinstance(sources, list)
            or not isinstance(probes, list)
            or not all(isinstance(p, str) and p in _PROBES for p in probes)
            or len(probes) != len(set(probes))
            or ("fallback_score" in probes) != (not sources)
            or ("l2_engine_weights" in probes and (not sources or not report["l2_calibrated"]))
            or ("mad_robust_consensus" in probes) != (mad and len(sources) >= 2)
        ):
            raise ValueError("Invalid MolCat score sources or probes")
        missing = sorted(panel.difference(sources))
        if (
            row.get("score_comparable", not missing) is not (not missing)
            or row.get("missing_engines", missing) != missing
            or (missing and row["zone"] != "reject_cheap")
        ):
            raise ValueError("MolCat engine coverage disagrees with ranking eligibility")
        if any(
            row.get(k) is not None and native.finite_score(row[k]) is None for k in numeric_fields
        ):
            raise ValueError("Invalid raw MolCat score or uncertainty")
        score, uncertainty = row.get("calibrated_score_kcal"), row.get("effective_uncertainty")
        if (
            native.finite_score(score) is None
            or native.finite_score(uncertainty) is None
            or uncertainty < 0
            or (row.get("uncertainty") is not None and row["uncertainty"] < 0)
        ):
            raise ValueError("Missing or invalid calibrated score or uncertainty")
        _check_trace(row, traces[pid])
        key = _row_key(row)[:2]
        if previous is not None and key < previous:
            raise ValueError("MolCat ranked rows are out of routing or score order")
        previous = key
        yield {**row, "missing_engines": missing} if missing else row


def _score_rows(
    report: dict[str, Any], parents: dict[str, str], top_k: int
) -> Iterator[dict[str, Any]]:
    # Native ties preserve submission order; the blind cutoff must not favor the first shard.
    rank = 0
    for row in sorted(_validated_rows(report, parents), key=_row_key):
        sources = row["score_sources"]
        item = {
            "entity_id": row["candidate_id"],
            "stage": "molcat_screening",
            "tool_used": "+".join(sources) or "fallback_score",
            "scores": {key: row[key] for key in sources or ["score"]},
            "score_kcal": row["calibrated_score_kcal"],
            "effective_uncertainty": row["effective_uncertainty"],
            "probes_fired": row["probes_fired"],
            "routing_zone": row["zone"],
        }
        veto = _veto(row)
        if row.get("missing_engines"):
            yield dict(
                item, rank=None, decision="failed", reason="incomplete_engine_coverage",
                missing_engines=row["missing_engines"],
            )
        elif veto:
            yield dict(item, rank=None, decision="rejected", reason=veto)
        else:
            rank += 1
            decision = "selected" if rank <= top_k else "outside_top_k"
            yield dict(item, rank=rank, decision=decision, reason=f"{decision}:{top_k}")


def freeze_screen(
    *,
    pool: Path,
    scores: Path,
    exits: Path | None,
    output_dir: Path,
    ledger_dir: Path | None,
    top_percent: int = DEFAULT_TOP_PERCENT,
) -> dict[str, Any]:
    """Account for every registered parent exactly once; never accept an answer key."""
    artifacts = {"pool": pool, "scores": scores}
    if exits is not None:
        artifacts["exits"] = exits
    hashes = {name: sha256_file(path) for name, path in artifacts.items()}
    outcomes = {}
    try:
        parents = _blind_pool(pool)
        top_k = rank_cutoff(len(parents), top_percent)
        report = _load_json(scores.read_text(encoding="utf-8"))
        early = _early_exits(exits) if exits is not None else ()
        for row in chain(_score_rows(report, parents, top_k), early):
            pid = row["entity_id"]
            if pid in outcomes:
                raise ValueError(f"Duplicate terminal outcome: {pid}")
            outcomes[pid] = row
    except (csv.Error, OverflowError) as exc:
        raise ValueError("Invalid blind pool or MolCat numeric value") from exc
    if parents.keys() != outcomes.keys():
        raise ValueError("Screen must cover the exact blind pool, including early exits")
    if any(sha256_file(path) != hashes[name] for name, path in artifacts.items()):
        raise ValueError("Screen input changed during validation")

    output_dir.mkdir(parents=True, exist_ok=False)
    trace = output_dir / "funnel_trace.jsonl"
    shortlist = output_dir / SHORTLIST_NAME
    counts = Counter()
    with trace.open("xb") as stream, shortlist.open("x", encoding="utf-8", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(["rank", "parent_id", "smiles"])
        for pid, row in outcomes.items():
            counts[row["decision"]] += 1
            if row["decision"] == "selected":
                row["smiles"] = parents[pid]
                writer.writerow([row["rank"], pid, parents[pid]])
            stream.write(
                canonical_json_bytes({**row, "schema": TRACE_SCHEMA, "top_percent": top_percent})
                + b"\n"
            )

    artifacts.update(trace=trace, shortlist=shortlist)
    hashes.update(trace=sha256_file(trace), shortlist=sha256_file(shortlist))
    receipt = {
        "ok": True,
        "schema": "md-frozen-screen/1",
        "parent_count": len(parents),
        "top_percent": top_percent,
        "top_k": top_k,
        "counts": dict(counts),
        "grading": "pending",
        "trace_path": str(trace),
        "shortlist_path": str(shortlist),
        "sha256": hashes,
    }
    ledger = WorkspaceLedger(ledger_dir) if ledger_dir is not None else None
    if ledger is not None:
        for name, path in artifacts.items():
            record = ledger.attach_artifact(path, kind="other", producer="md-bridge freeze-screen")
            if record.sha256 != hashes[name]:
                raise ValueError(f"Screen artifact changed before ledger attachment: {name}")
    (output_dir / "receipt.json").write_bytes(canonical_json_bytes(receipt) + b"\n")
    if ledger is not None:
        ledger.append_event("screen_frozen", receipt)
    return receipt
