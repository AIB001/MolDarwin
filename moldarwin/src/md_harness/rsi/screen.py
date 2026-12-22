"""Offline curation and adjudication of blinded small-molecule screens."""

from __future__ import annotations

import csv
import json
import math
import random
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from md_harness import __version__
from md_harness.bridges import screen
from md_harness.bridges.prism_to_cat import validate_prism_generation
from md_harness.ledger.models import (
    EpisodeRecord,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
    valid_screen_sources,
)

PANEL_SCHEMA = "md-screen-panel/1"
DEFAULT_MIN_LAB_RECALL_PERCENT = 50


def _check_recall(percent: int) -> None:
    if type(percent) is not int or not 1 <= percent <= 100:
        raise ValueError("--min-lab-recall-percent must be an integer from 1 to 100")


def _check_panel(sources: dict[str, list[str]]) -> None:
    if not isinstance(sources, dict):
        raise ValueError("Invalid private panel sources")
    lab_count = competitor_count = 0
    models = set()
    for pid, tags in sources.items():
        if not isinstance(pid, str) or not pid.strip() or not valid_screen_sources(tags):
            raise ValueError("Invalid private panel source entry")
        if "lab" in tags:
            lab_count += 1
        else:
            generated = [tag for tag in tags if tag.startswith("prism:")]
            models.update(generated)
            competitor_count += bool(generated)
    if not lab_count:
        raise ValueError("No registered lab parents")
    if len(models) < 2 or competitor_count < 2:
        raise ValueError("Need non-lab semi-decoys from at least two PRISM models")
    if len(sources) < screen.MIN_PARENTS:
        raise ValueError(f"Need at least {screen.MIN_PARENTS} unique parents; got {len(sources)}")


def prepare_screen(
    *,
    lab: Path,
    library: Path | None,
    manifests: list[Path],
    seed: int,
    output_dir: Path,
    top_percent: int = screen.DEFAULT_TOP_PERCENT,
    min_lab_recall_percent: int = DEFAULT_MIN_LAB_RECALL_PERCENT,
) -> dict[str, Any]:
    """Only pool.csv may leave the curator's private directory."""
    _check_recall(min_lab_recall_percent)
    try:
        from molcat.chemistry.identity import StandardizationFailure, standardize_parent
        from prism.generation.registry import model_ids
    except ImportError as exc:
        raise ValueError(
            "Panel preparation requires MolCat and PRISM with chemistry dependencies"
        ) from exc

    parents: dict[str, str] = {}
    sources: dict[str, list[str]] = defaultdict(list)
    rejected = Counter()
    registrations = 0
    inputs = {}

    def register(source: str, **structure: str) -> None:
        nonlocal registrations
        try:
            parent = standardize_parent(**structure)
        except StandardizationFailure as exc:
            if source == "lab":
                raise ValueError(f"Cannot drop a lab parent: {exc.reason_code}") from exc
            rejected[f"{source}:{exc.reason_code}"] += 1
            return
        registrations += 1
        parents.setdefault(parent.parent_id, parent.parent_smiles)
        if source not in sources[parent.parent_id]:
            sources[parent.parent_id].append(source)

    for source, path in (("lab", lab), ("library", library)):
        if path is None:
            continue
        inputs[source] = sha256_file(path)
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if (reader.fieldnames or []).count("smiles") != 1:
                raise ValueError(f"Expected one smiles column in {source} CSV")
            for row in reader:
                if None in row:
                    raise ValueError(f"Unexpected fields in {source} CSV line {reader.line_num}")
                register(source, raw_smiles=row["smiles"] or "")
        if source == "lab" and not parents:
            raise ValueError("No registered lab parents")

    supported = set(model_ids())
    for index, manifest in enumerate(manifests):
        result = validate_prism_generation(manifest, only_pass=True)
        if result["errors"]:
            raise ValueError(f"Invalid generation input: {result['errors']}")
        inputs[f"generation:{index}"] = result["manifest_sha256"]
        for row in result["rejected"]:
            rejected[f"prism:{row['model']}:{row['code']}"] += 1
        for row in result["accepted"]:
            if row["model"] not in supported:
                raise ValueError(f"Unknown PRISM model: {row['model']}")
            sdf = Path(row["path"]).read_bytes()
            if sha256_bytes(sdf) != row["sha256"]:
                raise ValueError("PRISM structure changed after QC")
            register(f"prism:{row['model']}", raw_molblock=sdf.decode("utf-8"))

    _check_panel(sources)
    top_k = screen.rank_cutoff(len(sources), top_percent)
    output_dir.mkdir(parents=True, mode=0o700, exist_ok=False)
    pool = output_dir / "pool.csv"
    panel = output_dir / "panel.json"
    # Sort before shuffling so the permutation cannot reveal source insertion order.
    ids = sorted(parents)
    random.Random(seed).shuffle(ids)
    with pool.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["parent_id", "smiles"])
        writer.writerows((pid, parents[pid]) for pid in ids)
    summary = {
        "parent_count": len(ids),
        "top_percent": top_percent,
        "top_k": top_k,
        "min_lab_recall_percent": min_lab_recall_percent,
        "pool_sha256": sha256_file(pool),
        "seed": seed,
        "duplicates_merged": registrations - len(ids),
        "source_counts": dict(Counter(tag for tags in sources.values() for tag in tags)),
        "rejected": dict(rejected),
    }
    private = {"schema": PANEL_SCHEMA, **summary, "inputs": inputs, "sources": sources}
    panel.write_bytes(canonical_json_bytes(private) + b"\n")
    return {"ok": True, **summary, "panel_sha256": sha256_file(panel)}


def _grade_trace(
    trace: Path,
    sources: dict[str, list[str]],
    receipt: dict[str, Any],
    graded: Path,
    min_lab_recall_percent: int,
) -> tuple[Counter, list[int]]:
    """Validate the one-to-one join while streaming the full private trace to disk."""
    selected = []
    counts = Counter()
    lab_counts = Counter()
    rank = 0
    lab_ranks = []
    previous_key = None
    with trace.open(encoding="utf-8") as stream, graded.open("xb") as dest:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or row.get("schema") != screen.TRACE_SCHEMA
                or type(row.get("top_percent")) is not int
                or row["top_percent"] != receipt["top_percent"]
                or "min_lab_recall_percent" in row
                or "sources" in row
                or "correct" in row
                or "rank" not in row
                or any(
                    not isinstance(row.get(k), str) or not row[k].strip()
                    for k in ("entity_id", "stage", "tool_used", "reason", "decision")
                )
            ):
                raise ValueError(f"Invalid blind trace at line {number}")
            pid = row["entity_id"]
            tags = sources.pop(pid, None)
            if not tags:
                raise ValueError("Unknown or repeated trace parent")
            decision = row["decision"]
            if decision in ("selected", "outside_top_k"):
                rank += 1
                if (
                    type(row.get("rank")) is not int
                    or row["rank"] != rank
                    or ((decision == "selected") != (rank <= receipt["top_k"]))
                ):
                    raise ValueError("Invalid global rank or cutoff")
                zone, score = row.get("routing_zone"), row.get("score_kcal")
                if zone not in ("accept_high_conf", "escalate_high_fidelity") or (
                    type(score) not in (int, float) or not math.isfinite(score)
                ):
                    raise ValueError("Invalid ranked MolCat evidence")
                key = screen.rank_key(zone, score, pid)
                if previous_key is not None and key <= previous_key:
                    raise ValueError("Trace does not follow the frozen ranking policy")
                previous_key = key
                if decision == "selected":
                    selected.append((pid, row.get("smiles")))
            elif decision not in ("failed", "rejected") or row["rank"] is not None:
                raise ValueError("Invalid exit decision")
            counts[decision] += 1
            row["sources"] = tags
            row["min_lab_recall_percent"] = min_lab_recall_percent
            if "lab" in tags:
                lab_counts[decision] += 1
                row["correct"] = decision == "selected"
                if row["rank"] is not None:
                    lab_ranks.append(row["rank"])
            dest.write(canonical_json_bytes(row) + b"\n")
    if sources or dict(counts) != receipt.get("counts"):
        raise ValueError("Incomplete screen trace or inconsistent decision counts")
    with (trace.parent / screen.SHORTLIST_NAME).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["rank", "parent_id", "smiles"]:
            raise ValueError("Invalid shortlist columns")
        for i, row in enumerate(reader):
            if (
                i >= len(selected)
                or row["rank"] != str(i + 1)
                or (row["parent_id"], row["smiles"]) != selected[i]
                or not row["smiles"]
                or None in row
            ):
                raise ValueError("Shortlist differs from the frozen trace")
        if reader.line_num != len(selected) + 1:
            raise ValueError("Incomplete shortlist")
    return lab_counts, lab_ranks


def grade_screen(
    *,
    panel: Path,
    panel_sha256: str,
    screen_dir: Path,
    trace_sha256: str,
    task_id: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Join frozen decisions to the private panel without treating untested molecules as negatives."""
    trace = screen_dir / "funnel_trace.jsonl"
    panel_bytes = panel.read_bytes()
    if sha256_bytes(panel_bytes) != panel_sha256 or sha256_file(trace) != trace_sha256:
        raise ValueError("Panel or trace changed after freeze")
    private = json.loads(panel_bytes)
    receipt = json.loads((screen_dir / "receipt.json").read_text(encoding="utf-8"))
    if not isinstance(private, dict) or private.get("schema") != PANEL_SCHEMA:
        raise ValueError("Invalid private screen panel")
    sources = private.get("sources")
    _check_panel(sources)
    parent_count = len(sources)
    top_percent = private.get("top_percent")
    top_k = screen.rank_cutoff(parent_count, top_percent)
    min_recall = private.get("min_lab_recall_percent")
    _check_recall(min_recall)
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema") != "md-frozen-screen/1"
        or receipt.get("ok") is not True
        or receipt.get("grading") != "pending"
        or type(receipt.get("top_percent")) is not int
        or receipt["top_percent"] != top_percent
        or receipt.get("top_k") != top_k
        or private.get("top_k") != top_k
        or receipt.get("parent_count") != parent_count
        or private.get("parent_count") != parent_count
        or not isinstance(receipt.get("sha256"), dict)
        or not private.get("pool_sha256")
        or receipt["sha256"].get("pool") != private["pool_sha256"]
        or receipt["sha256"].get("trace") != trace_sha256
        or receipt["sha256"].get("shortlist") != sha256_file(screen_dir / screen.SHORTLIST_NAME)
    ):
        raise ValueError("Frozen screen does not match the panel or deliverables")

    if not task_id.strip():
        raise ValueError("Empty task ID")
    graded = output_dir / "graded_trace.jsonl"
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        staged = Path(tmp) / graded.name
        lab_counts, lab_ranks = _grade_trace(trace, sources, receipt, staged, min_recall)
        output_dir.mkdir(mode=0o700, exist_ok=False)
        staged.rename(graded)

    hits = lab_counts["selected"]
    total = sum(lab_counts.values())
    required_hits = (total * min_recall + 99) // 100
    passed = hits >= required_hits
    # Ranks are validated in increasing order. Unranked lab exits stay in the denominator.
    recalls = {
        str(p): bisect_right(lab_ranks, screen.rank_cutoff(parent_count, p)) / total
        for p in sorted({1, 5, 10, 20, top_percent})
    }
    failures = []
    if not passed:
        failures.append("LAB_RECALL_BELOW_THRESHOLD")
        failures.extend(f"LAB_{key.upper()}" for key in sorted(lab_counts) if key != "selected")
    identity = sha256_bytes(canonical_json_bytes([task_id, panel_sha256, trace_sha256]))
    episode = EpisodeRecord(
        episode_id=f"screen_{identity[:16]}",
        harness_version=__version__,
        profile="lead-e2e",
        task_id=task_id,
        status="completed",
        passed=passed,
        failures=failures,
        deliverable_sha256=trace_sha256,
        trace_path=str(graded.resolve()),
    )
    result = {
        "ok": True,
        "schema": "md-screen-grade/1",
        "task_id": task_id,
        "passed": passed,
        "top_percent": top_percent,
        "top_k": top_k,
        "min_lab_recall_percent": min_recall,
        "required_lab_hits": required_hits,
        "lab_recall": hits / total,
        "recall_by_top_percent": recalls,
        "lab_count": total,
        "lab_hits": hits,
        "best_lab_rank": lab_ranks[0] if lab_ranks else None,
        "lab_decisions": dict(lab_counts),
        "parent_count": parent_count,
        "panel_sha256": panel_sha256,
        "trace_sha256": trace_sha256,
        "graded_trace_sha256": sha256_file(graded),
    }
    (output_dir / "grade_receipt.json").write_bytes(canonical_json_bytes(result) + b"\n")
    (output_dir / "episode.json").write_bytes(canonical_json_bytes(episode.to_dict()) + b"\n")
    return result
