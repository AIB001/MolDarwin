"""Offline curation and adjudication of blinded small-molecule screens."""

from __future__ import annotations

import csv
import json
import math
import random
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
from io import StringIO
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
from md_harness.rsi.screen_protocol import (
    DESCRIPTOR_RANKING,
    GRADE_SCHEMA,
    MIN_EXCLUSIVE_PERCENT,
    MIN_RECALL_PERCENT,
    PREREGISTRATION_POLICY,
    PREREGISTRATION_SCHEMA,
    check_descriptor_baseline,
    check_preregistration,
    exclusive_quota,
    exploratory_reasons,
    lab_membership_sha256,
    protocol_sha256,
    screen_episode_id,
    screen_registration,
    screen_timestamp,
)

PANEL_SCHEMA = "md-screen-panel/1"
DEFAULT_MIN_LAB_RECALL_PERCENT = MIN_RECALL_PERCENT


def _check_recall(percent: int) -> None:
    if type(percent) is not int or not DEFAULT_MIN_LAB_RECALL_PERCENT <= percent <= 100:
        raise ValueError("--min-lab-recall-percent must be an integer from 50 to 100")


def _check_panel(sources: dict[str, list[str]]) -> dict[str, Any]:
    if not isinstance(sources, dict):
        raise ValueError("Invalid private panel sources")
    counts = Counter()
    contributions = {}
    for pid, tags in sources.items():
        if not isinstance(pid, str) or not pid.strip() or not valid_screen_sources(tags):
            raise ValueError("Invalid private panel source entry")
        counts.update(tags)
        generated = [tag for tag in tags if tag.startswith("prism:")]
        for tag in generated:
            if not re.fullmatch(r"prism:[a-z0-9_-]+", tag):
                raise ValueError("Invalid private panel source entry")
            stats = contributions.setdefault(tag, {
                "exclusive": 0, "overlap": 0, "lab_overlap": 0,
                "library_overlap": 0, "model_overlap": 0,
            })
            # The three overlap categories can intersect. Count their union only once.
            stats["exclusive" if len(tags) == 1 else "overlap"] += 1
            stats["lab_overlap"] += "lab" in tags
            stats["library_overlap"] += "library" in tags
            stats["model_overlap"] += len(generated) > 1
    if not counts["lab"]:
        raise ValueError("No registered lab parents")
    minimum = exclusive_quota(len(sources))
    exclusive = {tag: row["exclusive"] for tag, row in contributions.items()}
    qualified = sorted(tag for tag, n in exclusive.items() if n >= minimum)
    if len(qualified) < 2:
        raise ValueError(
            f"Need at least two PRISM models with {minimum} exclusive parents each "
            f"({MIN_EXCLUSIVE_PERCENT}% of the pool, rounded up); got {exclusive}"
        )
    if len(sources) < screen.MIN_PARENTS:
        raise ValueError(f"Need at least {screen.MIN_PARENTS} unique parents; got {len(sources)}")
    return {
        "source_counts": dict(counts), "prism_contributions": contributions,
        "min_exclusive_per_model": minimum, "qualifying_prism_models": qualified,
    }


def _random_pass_probability(n: int, k: int, lab: int, required: int) -> float:
    """Hypergeometric upper tail for a uniform K-subset of the starting pool."""
    if required > min(k, lab):
        return 0.0
    ways = math.comb(k, required) * math.comb(n - k, lab - required)
    passing = ways
    for hits in range(required, min(k, lab)):
        ways = ways * (k - hits) * (lab - hits) // ((hits + 1) * (n - k - lab + hits + 1))
        passing += ways
    return passing / math.comb(n, lab)


def _wilson95(hits: int, total: int) -> list[float]:
    """Descriptive parent-level interval, not a series-independent activity estimate."""
    z = 1.959963984540054
    center = hits + z * z / 2
    radius = z * math.sqrt(hits * (total - hits) / total + z * z / 4)
    return [max(0.0, (center - radius) / (total + z * z)),
            min(1.0, (center + radius) / (total + z * z))]


def _retrieval_curve(ranks: list[int], total: int, n: int, top_percent: int) -> dict[str, float]:
    return {
        str(p): bisect_right(ranks, screen.rank_cutoff(n, p)) / total
        for p in sorted({1, 5, 10, 20, top_percent})
    }


def _series_membership(data: bytes, split: str) -> tuple[str, int]:
    reader = csv.DictReader(StringIO(data.decode("utf-8"), newline=""))
    if reader.fieldnames != ["parent_id", "series_id", "split"]:
        raise ValueError("Expected parent_id,series_id,split in the private series split CSV")
    parents = {}
    series = {}
    for row in reader:
        if None in row or not all(v and v.strip() == v for v in row.values()):
            raise ValueError(f"Invalid series split row {reader.line_num}")
        pid, group, side = row["parent_id"], row["series_id"], row["split"]
        if pid in parents or side not in ("dev", "held_out"):
            raise ValueError(f"Duplicate parent or invalid split at row {reader.line_num}")
        if series.setdefault(group, side) != side:
            raise ValueError("Chemical series cannot span dev and held_out")
        parents[pid] = side
    if set(series.values()) != {"dev", "held_out"}:
        raise ValueError("Series split must contain both dev and held_out")
    eligible = {pid: ["lab"] for pid, side in parents.items() if side == split}
    return lab_membership_sha256(eligible), sum(side == split for side in series.values())


def _request_identity(manifest: dict[str, Any], *, planned: bool) -> str:
    """Bind PRISM's input/config hash and the declared conditioning and model mix."""
    if not isinstance(manifest, dict):
        raise ValueError("Expected a PRISM generation manifest")
    request = manifest.get("request")
    models = manifest.get("models")
    digest = manifest.get("request_hash")
    if (
        not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
        or not isinstance(request, dict) or request.get("dry_run") is not planned
        or not request.get("protein") or not request.get("pocket") or request.get("resume")
        or not isinstance(models, dict) or not models
        or (planned and manifest.get("status") != "PLANNED")
    ):
        raise ValueError("Expected a fresh PRISM request with pinned conditioning inputs")
    return sha256_bytes(canonical_json_bytes({
        "request_hash": digest, "models": sorted(models), "pocket": manifest.get("pocket"),
        "request": {k: v for k, v in request.items() if k not in ("dry_run", "overwrite")},
    }))


def _policy(seed: int, top_percent: int, min_recall: int) -> dict[str, Any]:
    _check_recall(min_recall)
    screen.rank_cutoff(0, top_percent)
    return {
        "seed": seed, "top_percent": top_percent, "min_lab_recall_percent": min_recall,
        **PREREGISTRATION_POLICY,
    }


def preregister_screen(
    *, lab: Path, library: Path | None, plans: list[Path], series_split: Path, split: str,
    budget_sha256: str, seed: int, output_dir: Path, top_percent: int = screen.DEFAULT_TOP_PERCENT,
    min_lab_recall_percent: int = DEFAULT_MIN_LAB_RECALL_PERCENT,
) -> dict[str, Any]:
    """Seal the private design from dry runs before any generated parents are available."""
    policy = _policy(seed, top_percent, min_lab_recall_percent)
    data = series_split.read_bytes()
    registration = screen_registration(split, sha256_bytes(data), budget_sha256)
    membership, series_count = _series_membership(data, split)
    requests = []
    models = set()
    for path in plans:
        plan = json.loads((path / "manifest.json" if path.is_dir() else path).read_bytes())
        requests.append(_request_identity(plan, planned=True))
        models.update(plan["models"])
    if len(models) < 2 or len(requests) != len(set(requests)):
        raise ValueError("Require distinct dry runs covering at least two PRISM models")
    design = {
        "schema": PREREGISTRATION_SCHEMA, **policy, **registration,
        "lab_sha256": sha256_file(lab), "library_sha256": sha256_file(library) if library else None,
        "lab_membership_sha256": membership, "lab_series_count": series_count,
        "approved_requests": sorted(requests), "registered_at": datetime.now(timezone.utc).isoformat(),
    }
    payload = canonical_json_bytes(design) + b"\n"
    output_dir.mkdir(parents=True, mode=0o700, exist_ok=False)
    (output_dir / "preregistration.json").write_bytes(payload)
    return {"ok": True, **design, "preregistration_sha256": sha256_bytes(payload)}


def _check_design(
    design: dict[str, Any], digest: str, policy: dict[str, Any], registration: dict[str, str],
    inputs: dict[str, str], membership: str,
) -> None:
    if not registration or not isinstance(inputs, dict) or not inputs.get("lab"):
        raise ValueError("Preregistration requires the registered split, budget and lab input")
    check_preregistration(design, digest, {
        **policy, **registration,
        "lab_sha256": inputs.get("lab"), "library_sha256": inputs.get("library"),
        "lab_membership_sha256": membership,
    })


def _descriptor_baseline(
    parents: dict[str, str], sources: dict[str, list[str]], top_percent: int,
) -> dict[str, Any]:
    """A fixed size-only control; rank before consulting private membership."""
    from rdkit import Chem

    def key(pid: str) -> tuple[int, str]:
        mol = Chem.MolFromSmiles(parents[pid])
        if mol is None:
            raise ValueError("Invalid standardized parent for descriptor baseline")
        return -mol.GetNumHeavyAtoms(), pid

    order = sorted(parents, key=key)
    ranks = [i for i, pid in enumerate(order, 1) if "lab" in sources[pid]]
    return {
        "ranking": DESCRIPTOR_RANKING,
        "recall_by_top_percent": _retrieval_curve(ranks, len(ranks), len(order), top_percent),
    }


def _support(
    parent_count: int, lab_count: int, top_k: int, min_recall: int,
    design: dict[str, Any] | None, digest: str | None,
) -> dict[str, Any]:
    series = design["lab_series_count"] if design else None
    reasons = exploratory_reasons(lab_count, series, digest, top_k, min_recall)
    required = (lab_count * min_recall + 99) // 100
    return {
        "endpoint": "lab_membership", "preregistration_sha256": digest,
        "lab_series_count": series, "exploratory": bool(reasons), "exploratory_reasons": reasons,
        "random_pass_probability": _random_pass_probability(parent_count, top_k, lab_count, required),
    }


def prepare_screen(
    *,
    lab: Path,
    library: Path | None,
    manifests: list[Path],
    seed: int,
    output_dir: Path,
    top_percent: int = screen.DEFAULT_TOP_PERCENT,
    min_lab_recall_percent: int = DEFAULT_MIN_LAB_RECALL_PERCENT,
    split: str | None = None,
    split_sha256: str | None = None,
    budget_sha256: str | None = None,
    preregistration: Path | None = None,
    preregistration_sha256: str | None = None,
) -> dict[str, Any]:
    """Only pool.csv may leave the curator's private directory."""
    policy = _policy(seed, top_percent, min_lab_recall_percent)
    registration = screen_registration(split, split_sha256, budget_sha256)
    design = None
    if (preregistration is None) != (preregistration_sha256 is None):
        raise ValueError("Supply both --preregistration and --preregistration-sha256")
    if preregistration is not None:
        raw = preregistration.read_bytes()
        if sha256_bytes(raw) != preregistration_sha256:
            raise ValueError("Invalid preregistration digest")
        design = json.loads(raw)
        if not isinstance(design, dict):
            raise ValueError("Invalid screen preregistration")
        if not registration:
            registration = screen_registration(
                design.get("split"), design.get("split_sha256"), design.get("budget_sha256")
            )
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
        if sha256_file(path) != inputs[source]:
            raise ValueError(f"{source} CSV changed during registration")

    membership = lab_membership_sha256(sources)
    if design is not None:
        _check_design(design, preregistration_sha256, policy, registration, inputs, membership)
        pending = set(design["approved_requests"])
    supported = set(model_ids())
    for index, manifest in enumerate(manifests):
        result = validate_prism_generation(manifest, only_pass=True)
        if result["errors"]:
            raise ValueError(f"Invalid generation input: {result['errors']}")
        inputs[f"generation:{index}"] = result["manifest_sha256"]
        if design is not None:
            raw = Path(result["manifest_path"]).read_bytes()
            if sha256_bytes(raw) != result["manifest_sha256"]:
                raise ValueError("PRISM manifest changed after QC")
            run = json.loads(raw)
            identity = _request_identity(run, planned=False)
            if identity not in pending:
                raise ValueError("Unapproved or repeated PRISM generation request")
            started = screen_timestamp(run.get("started_at"))
            if not screen_timestamp(design["registered_at"]) < started <= datetime.now(timezone.utc):
                raise ValueError("Generation must start after screen preregistration")
            pending.remove(identity)
        for row in result["rejected"]:
            rejected[f"prism:{row['model']}:{row['code']}"] += 1
        for row in result["accepted"]:
            if row["model"] not in supported:
                raise ValueError(f"Unknown PRISM model: {row['model']}")
            sdf = Path(row["path"]).read_bytes()
            if sha256_bytes(sdf) != row["sha256"]:
                raise ValueError("PRISM structure changed after QC")
            register(f"prism:{row['model']}", raw_molblock=sdf.decode("utf-8"))

    if design is not None and pending:
        raise ValueError("Missing preregistered PRISM generation request")
    audit = _check_panel(sources)
    lab_count = audit["source_counts"]["lab"]
    top_k = screen.rank_cutoff(len(sources), top_percent)
    support = _support(len(sources), lab_count, top_k, min_lab_recall_percent,
                       design, preregistration_sha256)
    baseline = _descriptor_baseline(parents, sources, top_percent) if design else None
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
        "lab_membership_sha256": membership,
        "lab_count": lab_count,
        **registration,
        **audit,
        **support,
        "descriptor_baseline": baseline,
        "seed": seed,
        "duplicates_merged": registrations - len(ids),
        "rejected": dict(rejected),
    }
    private = {"schema": PANEL_SCHEMA, **summary, "inputs": inputs, "sources": sources,
               "preregistration": design}
    panel.write_bytes(canonical_json_bytes(private) + b"\n")
    prepared = {"ok": True, **summary, "panel_sha256": sha256_file(panel)}
    prepared["protocol_sha256"] = protocol_sha256(prepared) if registration else None
    return prepared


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
    audit = _check_panel(sources)
    registration = screen_registration(
        private.get("split"), private.get("split_sha256"), private.get("budget_sha256")
    )
    membership = lab_membership_sha256(sources)
    if private.get("lab_membership_sha256", membership) != membership:
        raise ValueError("Lab membership does not match the private screen panel")
    parent_count = len(sources)
    top_percent = private.get("top_percent")
    top_k = screen.rank_cutoff(parent_count, top_percent)
    min_recall = private.get("min_lab_recall_percent")
    _check_recall(min_recall)
    design = private.get("preregistration")
    digest = private.get("preregistration_sha256")
    if design is not None or digest is not None:
        _check_design(design, digest, _policy(private.get("seed"), top_percent, min_recall),
                      registration, private.get("inputs", {}), membership)
        check_descriptor_baseline(private.get("descriptor_baseline"), top_percent)
    support = _support(parent_count, audit["source_counts"]["lab"], top_k, min_recall, design, digest)
    for key, value in {**audit, **support}.items():
        if key in private and private[key] != value:
            raise ValueError(f"Private screen panel has inconsistent {key}")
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
        or any(key in receipt and receipt[key] != value for key, value in registration.items())
        or receipt["sha256"].get("trace") != trace_sha256
        or receipt["sha256"].get("shortlist") != sha256_file(screen_dir / screen.SHORTLIST_NAME)
    ):
        raise ValueError("Frozen screen does not match the panel or deliverables")

    task_id = task_id.strip()
    if not task_id:
        raise ValueError("Empty task ID")
    graded = output_dir / "graded_trace.jsonl"
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        staged = Path(tmp) / graded.name
        lab_counts, lab_ranks = _grade_trace(trace, sources, receipt, staged, min_recall)
        total = sum(lab_counts.values())
        if private.get("lab_count", total) != total:
            raise ValueError("Lab count does not match the private screen panel")
        if sha256_file(trace) != trace_sha256:
            raise ValueError("Screen trace changed during grading")
        output_dir.mkdir(mode=0o700, exist_ok=False)
        staged.rename(graded)

    hits = lab_counts["selected"]
    required_hits = (total * min_recall + 99) // 100
    passed = hits >= required_hits
    # Ranks are validated in increasing order. Unranked lab exits stay in the denominator.
    recalls = _retrieval_curve(lab_ranks, total, parent_count, top_percent)
    enrichment = {
        p: recall * parent_count / k if (k := screen.rank_cutoff(parent_count, int(p))) else None
        for p, recall in recalls.items()
    }
    failures = []
    if not passed:
        failures.append("LAB_RECALL_BELOW_THRESHOLD")
        failures.extend(f"LAB_{key.upper()}" for key in sorted(lab_counts) if key != "selected")
    episode = EpisodeRecord(
        episode_id=screen_episode_id(task_id, panel_sha256, trace_sha256),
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
        "schema": GRADE_SCHEMA,
        "task_id": task_id,
        "passed": passed,
        "top_percent": top_percent,
        "top_k": top_k,
        "min_lab_recall_percent": min_recall,
        "required_lab_hits": required_hits,
        "lab_recall": hits / total,
        "lab_recall_wilson95": _wilson95(hits, total),
        "recall_by_top_percent": recalls,
        "enrichment_by_top_percent": enrichment,
        "preregistration": design,
        "descriptor_baseline": private.get("descriptor_baseline"),
        **support,
        **audit,
        "lab_count": total,
        "lab_hits": hits,
        "best_lab_rank": lab_ranks[0] if lab_ranks else None,
        "lab_decisions": dict(lab_counts),
        "parent_count": parent_count,
        "panel_sha256": panel_sha256,
        "pool_sha256": private["pool_sha256"],
        "lab_membership_sha256": membership,
        **registration,
        "trace_sha256": trace_sha256,
        "graded_trace_sha256": sha256_file(graded),
    }
    result["protocol_sha256"] = protocol_sha256(result) if registration else None
    grade_bytes = canonical_json_bytes(result) + b"\n"
    bundle = {
        **episode.to_dict(),
        "screen_grade": result,
        "grade_receipt_sha256": sha256_bytes(grade_bytes),
    }
    (output_dir / "grade_receipt.json").write_bytes(grade_bytes)
    (output_dir / "episode.json").write_bytes(canonical_json_bytes(bundle) + b"\n")
    return result
