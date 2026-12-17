"""MM/PBSA endpoint scores for triage, separate from binding verdicts."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import PureWindowsPath
from statistics import median
from typing import Any


def score_input(
    row: Mapping[str, Any],
    inherited: Mapping[str, Any],
    warnings: Sequence[str],
    summary_sha256: str,
) -> dict[str, Any] | None:
    """Accept a traceable native PB total only when the method quality checks passed."""
    if row.get("result_type") != "prism_mmpbsa" or row.get("method") != "mmpbsa":
        return None
    if row.get("quality_passed") is not True or row.get("status") != "ok":
        return None
    if set(warnings) - {"method_diagnostic_only", "convergence_unreported"}:
        return None
    meta, metrics = row.get("metadata"), row.get("metrics")
    if not isinstance(meta, Mapping) or not isinstance(metrics, Mapping):
        return None
    value = metrics.get("mmpbsa_kcal_mol")
    sd = metrics.get("mmpbsa_std", 0)
    if type(value) not in (int, float) or not math.isfinite(value):
        return None
    if type(sd) not in (int, float) or not math.isfinite(sd) or sd < 0:
        return None
    if meta.get("diagnostic_only") is not True:
        return None
    for layer in (inherited, row, meta, metrics):
        if layer.get("quality_passed", True) is not True or layer.get("status", "ok") != "ok":
            return None
        if layer.get("unit", layer.get("units", "kcal/mol")) != "kcal/mol":
            return None
    artifacts = meta.get("artifacts")
    if not isinstance(artifacts, list):
        return None
    files = {}
    for entry in artifacts:
        if not isinstance(entry, Mapping):
            return None
        name, digest = entry.get("path"), entry.get("sha256")
        if not isinstance(name, str) or not name or not isinstance(digest, str):
            return None
        key = PureWindowsPath(name).name
        if key in files or not re.fullmatch("[a-f0-9]{64}", digest):
            return None
        files[key] = digest
    sha = files.get("FINAL_RESULTS_MMPBSA.dat")
    if not sha:
        return None

    # A joint readout is the default comparison cohort. Combining separate reports
    # requires a shared protocol and matching recorded sampling settings.
    label = meta.get("mmpbsa_protocol")
    if label is not None and (not isinstance(label, str) or not label.strip()):
        return None
    scope = row.get("premise_scope")
    scope = scope if isinstance(scope, Mapping) else {}
    sampling = meta.get("sampling", "unknown")
    duration = meta.get("trajectory_ns")
    if sampling not in ("single_frame", "trajectory", "unknown"):
        return None
    if duration is not None and (
        type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0
    ):
        return None
    if sampling == "single_frame" and duration is not None:
        return None
    settings = {
        k: meta.get(k, row.get(k, inherited.get(k)))
        for k in ("backend", "forcefield", "ligand_forcefield", "receptor_id")
    }
    settings.update(
        cohort=["protocol", label.strip()] if label else ["summary", summary_sha256],
        receptor_scope=scope.get("receptor_id"),
        pb_input=files.get("mmpbsa.in"),
        managed_inputs=meta.get("mmpbsa_input_hashes"),
        managed_protocol=meta.get("mmpbsa_protocol_sha256"),
        sampling=sampling,
        trajectory_ns=float(duration) if duration is not None else None,
    )
    identifier = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return {"protocol_id": identifier, "source_sha256": sha, "score_kcal_mol": value}


def verified_score(metadata: Mapping[str, Any], value: float) -> Mapping[str, Any] | None:
    """Recheck stored score metadata during bridge and ledger replay."""
    score = metadata.get("mmpbsa_score_input")
    if not isinstance(score, Mapping) or score.get("score_kcal_mol") != value:
        return None
    if metadata.get("quality_passed") is not True or metadata.get("control_gate_passed") is False:
        return None
    if metadata.get("result_type") != "prism_mmpbsa" or metadata.get("status", "ok") != "ok":
        return None
    if set(metadata.get("convergence_warnings") or ()) - {
        "method_diagnostic_only",
        "convergence_unreported",
    }:
        return None
    for key in ("source_sha256", "protocol_id"):
        if not isinstance(score.get(key), str) or not re.fullmatch("[a-f0-9]{64}", score[key]):
            return None
    for entry in metadata.get("artifacts") or ():
        if isinstance(entry, Mapping) and entry.get("sha256") == score["source_sha256"]:
            return score
    return None


def score_feedback(
    decisions: Sequence[dict[str, Any]],
    *,
    survivors: set[str] | None = None,
) -> dict[str, Any]:
    """Reduce unique report artifacts to one median per parent in a single cohort."""
    scores: dict[str, dict[str, float]] = defaultdict(dict)
    protocols: set[str] = set()
    for row in decisions:
        pid = row["parent_id"]
        if survivors is not None and pid not in survivors:
            continue
        for obs in row.get("mmpbsa_observations", []):
            protocols.add(obs["protocol_id"])
            digest, value = obs["source_sha256"], obs["score_kcal_mol"]
            if scores[pid].setdefault(digest, value) != value:
                return {"mmpbsa_scores": [], "mmpbsa_status": "conflicting_artifact"}
    if not protocols:
        return {}
    if len(protocols) != 1:
        return {"mmpbsa_scores": [], "mmpbsa_status": "incompatible_protocols"}
    protocol_id = protocols.pop()
    return {
        "mmpbsa_status": "comparable" if len(scores) >= 2 else "single_candidate",
        "mmpbsa_scores": [
            {
                "parent_id": pid,
                "score_kcal_mol": median(values.values()),
                "protocol_id": protocol_id,
                "source_sha256": sorted(values),
                "n_observations": len(values),
            }
            for pid, values in sorted(scores.items())
        ],
    }


def order_survivors(
    survivors: list[dict[str, Any]], priority_ids: set[str], scores: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Replace only scored positions inside each existing review tier."""
    by_pid = {s["parent_id"]: s["score_kcal_mol"] for s in scores}
    for priority in (True, False):
        indexes = [
            i
            for i, row in enumerate(survivors)
            if row["parent_id"] in by_pid and (row["parent_id"] in priority_ids) == priority
        ]
        ordered = sorted((survivors[i] for i in indexes), key=lambda s: by_pid[s["parent_id"]])
        for i, row in zip(indexes, ordered, strict=True):
            survivors[i] = {**row, "mmpbsa_kcal_mol": by_pid[row["parent_id"]]}
    return [s["parent_id"] for s in survivors if s["parent_id"] in by_pid]
