"""Revisit curated MolOrigin evidence in response to a single campaign's physics signals."""

import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from ..evidence_engine import audit_assay_evidence, rank_crystal_templates

FEEDBACK_SCHEMA = "md-dmta-feedback/1"
ENVELOPES = {"md-bridge-prism-to-cat/1", "md-dmta-campaign/1", "md-multilevel-physics-rsi/1"}
FOCUS = {
    "positive": "check_counterevidence",
    "negative": "recheck_reported_support",
    "review": "resolve_uncertainty",
}


def _rows(data, key):
    rows = data.get(key, [])
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{key} must be an array of objects")
    return rows


def _ids(data, key):
    values = data.get(key, [])
    if not isinstance(values, list) or not all(isinstance(v, str) and v.strip() for v in values):
        raise ValueError(f"{key} must be an array of nonempty strings")
    return values


def _signals(report):
    eligible = None
    if report.get("schema") == "md-dmta-campaign/1":
        if "survivor_ids" in report:
            eligible = set(_ids(report, "survivor_ids"))
        review = report.get("round2_retriage")
        if isinstance(review, dict) and "priority_review_ids" in review:
            priority = set(_ids(review, "priority_review_ids"))
            eligible = priority if eligible is None else eligible & priority
    if report.get("schema") in ENVELOPES:
        if report.get("ok", True) is not True:
            raise ValueError("Cannot review feedback from an unsuccessful report")
        report = report.get("dmta_feedback")
        if report is None:
            raise ValueError("Use the dedicated feedback output for a single campaign")
    if not isinstance(report, dict) or report.get("schema") != FEEDBACK_SCHEMA:
        raise ValueError("Expected md-dmta-feedback/1 or a PRISM, campaign or Physics RSI report")
    if report.get("ok", True) is not True:
        raise ValueError("Cannot review unsuccessful feedback")
    if (
        "candidate_feedback" not in report
        and "positive_parent_ids" not in report
        and (
            not isinstance(report.get("molcat_veto_gates"), dict)
            or "excluded_parent_ids" not in report["molcat_veto_gates"]
        )
    ):
        raise ValueError("Expected candidate feedback or explicit parent ID lists")
    veto = report.get("molcat_veto_gates", {})
    if not isinstance(veto, dict):
        raise ValueError("Expected a molcat_veto_gates object")
    signals = defaultdict(lambda: {"directions": set(), "codes": [], "evidence": []})
    for row in _rows(report, "candidate_feedback"):
        pid = row.get("parent_id")
        if not isinstance(pid, str) or not pid.strip() or row.get("direction") not in FOCUS:
            raise ValueError("Expected a parent_id and positive, negative or review direction")
        item = signals[pid]
        item["directions"].add(row["direction"])
        item["codes"].extend(_ids(row, "codes"))
        for observation in _rows(row, "evidence"):
            if not {"endpoint", "value", "source"} <= observation.keys():
                raise ValueError("Physics evidence needs endpoint, value and source")
            item["evidence"].append(observation)
    for pid in _ids(report, "positive_parent_ids"):
        signals[pid]["directions"].add("positive")
    for pid in _ids(veto, "excluded_parent_ids"):
        signals[pid]["directions"].add("negative")
    for pid, item in sorted(signals.items()):
        directions = item["directions"]
        if len(directions) > 1:
            item["codes"].append("CONFLICTING_EVIDENCE")
        direction = next(iter(directions)) if len(directions) == 1 else "review"
        if direction == "positive" and eligible is not None and pid not in eligible:
            direction = "review"
            item["codes"].append("CAMPAIGN_REVIEW_REQUIRED")
        yield {
            "parent_id": pid,
            "direction": direction,
            "codes": list(dict.fromkeys(item["codes"])),
            "physics_evidence": item["evidence"],
        }


def _audit_rows(measurements):
    """Keep inequalities in the review, never convert a limit to an exact potency."""
    for row in measurements:
        if row.get("relation", "=") != "=":
            continue
        endpoint = str(row.get("endpoint", "")).upper()
        if endpoint not in {"KI", "KD", "IC50", "EC50"}:
            continue
        molar = row.get("value_molar")
        if type(molar) not in (int, float) or not math.isfinite(molar) or molar <= 0:
            continue
        ref = row.get("reference") or {}
        if not isinstance(ref, dict):
            raise ValueError("Expected an assay reference object")
        entry = {**row, "pchembl": -math.log10(molar)}
        if ref.get("source") and ref.get("record_id"):
            entry["source_id"] = f"{ref['source']}:{ref['record_id']}"
        yield entry


def _paper_rechecks(candidate, papers, direction):
    """Prioritize linked curation decisions without guessing the meaning of exclusions."""
    refs = [
        *_rows(candidate, "references"),
        *(m.get("reference") for m in _rows(candidate, "measurements")),
    ]
    ids = {
        ref.get("record_id")
        for ref in refs
        if isinstance(ref, dict) and ref.get("source") == "europepmc"
    }
    priority = {
        "positive": {"needs_review", "excluded", "duplicate_evidence"},
        "negative": {"included"},
        "review": {"needs_review"},
    }[direction]
    return sorted(
        (paper for paper in papers if paper.get("pmid") in ids),
        key=lambda paper: paper.get("decision") not in priority,
    )


def _templates(index, accessions):
    """Scope templates by native target alignments, never by protein display name."""
    linked = defaultdict(list)
    for row in _rows(index, "alignments"):
        if (
            row.get("accession") in accessions
            and row.get("status") in {"reference", "aligned"}
            and row.get("pdb_id")
        ):
            linked[str(row["pdb_id"]).upper()].append(row)
    structures = []
    for record in _rows(index, "structures"):
        if (
            str(record.get("pdb_id", "")).upper() not in linked
            or record.get("status") != "pdb_written"
        ):
            continue
        resolution = record.get("resolution_angstrom")
        if isinstance(resolution, list):
            resolution = next(iter(resolution), None)
        structures.append({**record, "resolution_angstrom": resolution})
    ranked = rank_crystal_templates(structures)["ranked_templates"]
    return [{**row, "alignments": linked[row["pdb_id"]]} for row in ranked]


def review_feedback(bundle: Path, feedback_path: Path, *, shortlist: Path | None = None) -> dict:
    """Read immutable local artifacts and return a queue for evidence review."""
    digests = {}

    def read(path):
        content = path.read_bytes()
        digests[str(path)] = hashlib.sha256(content).hexdigest()
        return content.decode("utf-8-sig")

    def load(path):
        data = json.loads(read(path))
        if not isinstance(data, dict):
            raise ValueError(f"Expected a JSON object in {path}")
        return data

    signals = list(_signals(load(feedback_path)))
    reviewed = load(bundle / "evidence/reviewed.json" if bundle.is_dir() else bundle)
    if "candidates" not in reviewed:
        raise ValueError("Expected reviewed MolOrigin candidates")
    papers = _rows(reviewed, "papers_reviewed")
    compounds_path = bundle / "compounds/index.json"
    structures_path = bundle / "structures/experimental/index.json"
    compounds = load(compounds_path) if compounds_path.is_file() else {}
    structures = load(structures_path) if structures_path.is_file() else {}
    by_id = defaultdict(list)
    identities = defaultdict(list)
    conflicts = defaultdict(list)
    for candidate in _rows(reviewed, "candidates"):
        by_id[candidate.get("candidate_id")].append(candidate)
    for identity in _rows(compounds, "compounds"):
        identities[identity.get("candidate_id")].append(identity)
    for conflict in _rows(reviewed, "conflicts"):
        conflicts[conflict.get("candidate_id")].append(conflict)

    links = defaultdict(set)
    if shortlist is not None:
        rows = csv.DictReader(io.StringIO(read(shortlist)), delimiter="\t")
        if not {"parent_id", "source_id"} <= set(rows.fieldnames or []):
            raise ValueError("MolCat shortlist requires parent_id and source_id columns")
        for row in rows:
            if row["parent_id"] and row["source_id"]:
                links[row["parent_id"]].add(row["source_id"])

    queue = []
    for signal in signals:
        pid = signal["parent_id"]
        ids = sorted(links[pid]) if shortlist is not None else [pid]
        cid = ids[0] if len(ids) == 1 else None
        matches = by_id.get(cid, []) if cid else []
        job = {**signal, "source_ids": ids, "focus": FOCUS[signal["direction"]]}
        queue.append(job)
        if len(matches) != 1:
            ambiguous = len(ids) > 1 or len(matches) > 1
            job.update(
                link_status="ambiguous" if ambiguous else "unmatched",
                actions=["resolve_source_mapping"],
            )
            continue
        candidate = matches[0]
        targets = _ids(candidate, "target_accessions")
        measurements = _rows(candidate, "measurements")
        audit = audit_assay_evidence(cid, list(_audit_rows(measurements)))
        templates = _templates(structures, targets)
        checks = identities[cid]
        keys = {
            entry["inchikey"]
            for entry in [*checks, *_rows(candidate, "identities")]
            if entry.get("inchikey")
        }
        verified = (
            len(checks) == 1
            and checks[0].get("chemical_status") == "source_identity_checked"
            and len(keys) <= 1
        )
        actions = [] if verified else ["verify_chemical_identity"]
        actions.append(job["focus"])
        if conflicts[cid] or audit.get("assay_context_conflict"):
            actions.append("reconcile_assay_conflicts")
        if not audit["ok"] or audit.get("uncited_record_count"):
            actions.append("locate_primary_assay_records")
        if not any(t["eligible_for_prism"] for t in templates):
            actions.append("verify_experimental_template_and_control")
        job.update(
            candidate_id=cid,
            link_status="matched",
            identity_checks=checks,
            reviewed_candidate=candidate,
            reviewed_conflicts=conflicts[cid],
            paper_rechecks=_paper_rechecks(candidate, papers, signal["direction"]),
            literature_audit=audit,
            template_review=templates,
            actions=actions,
        )
    return {
        "ok": True,
        "schema": "molorigin-feedback-review/1",
        "scope": "Simulation signals set review priorities only. No candidate status is changed.",
        "input_sha256": digests,
        "candidate_count": len(queue),
        "direction_counts": dict(Counter(item["direction"] for item in queue)),
        "queue": queue,
    }
