"""Frozen parent population and replayable Tier 2 whole-pool screening objective."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

ARMS = ("B0_unidock_only", "B1_gnina_cnn", "B2_naive_consensus", "B3_molorigin_molcat_full")
POOL_FILE = "tier2_pool.json"
POLICY = {"top_percent": 20, "rounding": "floor", "tie_policy": "parent_id_ascending", "min_recall_percent": 50}


def _digest(pool: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(pool, sort_keys=True, allow_nan=False).encode()).hexdigest()


def register(directory: Path, target: str, actives: list[tuple[str, str]], inactives: list[tuple[str, str]],
             gnina_top_k: int) -> dict[str, Any]:
    """Register before parsing/embedding. The filename and tie break never encode the class."""
    entries = sorted((cid, label) for label, rows in ((1, actives), (0, inactives)) for cid, _ in rows)
    if len({cid for cid, _ in entries}) != len(entries) or any(not cid.strip() for cid, _ in entries):
        raise ValueError("Tier 2 requires unique, nonempty parent IDs across both classes")
    if not entries or not actives or gnina_top_k < 0:
        raise ValueError("Tier 2 requires lab parents and a nonnegative GNINA budget")
    if any((directory / sub).is_dir() and any((directory / sub).iterdir())
           for sub in ("unidock_in", "unidock_out", "gnina_out")):
        raise ValueError("Cannot preregister over existing screening artifacts")
    parents = {f"p_{i:06d}": {"parent_id": cid, "label": label} for i, (cid, label) in enumerate(entries)}
    pool = {"schema": "md-tier2-pool/1", "target": target, "policy": POLICY, "gnina_top_k": gnina_top_k,
            "n_registered": len(entries), "n_lab": len(actives), "parents": parents}
    with (directory / POOL_FILE).open("x", encoding="utf-8") as handle:
        json.dump(pool, handle, indent=2)
    return pool


def receipt(pool: dict[str, Any]) -> dict[str, Any]:
    return {"pool_sha256": _digest(pool), "n_registered": pool["n_registered"], "n_lab": pool["n_lab"]}


def load(directory: Path, report: dict[str, Any]) -> dict[str, Any] | None:
    try:
        pool = json.loads((directory / POOL_FILE).read_text(encoding="utf-8"))
        if not isinstance(pool, dict) or pool.get("schema") != "md-tier2-pool/1":
            return None
        if pool["target"] != report["target"] or pool["policy"] != POLICY:
            return None
        if any(report.get(k) != v for k, v in receipt(pool).items()):
            return None
        parents = pool["parents"]
        if not isinstance(parents, dict) or not parents or len(parents) != pool["n_registered"]:
            return None
        if type(pool["gnina_top_k"]) is not int or pool["gnina_top_k"] < 0:
            return None
        ids = set()
        for uid, row in parents.items():
            if not re.fullmatch(r"p_\d+", uid) or not isinstance(row, dict):
                return None
            if not isinstance(row["parent_id"], str) or not row["parent_id"].strip() or row["parent_id"] in ids:
                return None
            ids.add(row["parent_id"])
            if type(row["label"]) is not int or row["label"] not in (0, 1):
                return None
        if not pool["n_lab"] or sum(r["label"] for r in parents.values()) != pool["n_lab"]:
            return None
        return pool
    except (KeyError, TypeError, OSError, ValueError, RecursionError):
        return None


def vina_score(path: Path) -> float | None:
    try:
        text = path.read_text(encoding="utf-8")
        match = re.search(r"^\s*REMARK\s+VINA\s+RESULT:\s*(\S+)", text, re.MULTILINE)
        score = float(match[1]) if match else None
        return score if score is not None and math.isfinite(score) else None
    except (OSError, ValueError):
        return None


def read_cnn(row: dict[str, Any], mol: Any) -> None:
    if row.get("cnn_seen"):
        row.pop("gnina_cnn_aff", None)
        return
    row["cnn_seen"] = True
    if mol.HasProp("CNNaffinity"):
        try:
            value = float(mol.GetProp("CNNaffinity"))
        except ValueError:
            return
        if math.isfinite(value):
            row["gnina_cnn_aff"] = value


def read_pose_checks(by_uid: dict[str, dict[str, Any]], text: str) -> None:
    for cols in csv.reader(text.splitlines()[1:]):
        if len(cols) < 3 or cols[1].strip() not in by_uid:
            continue
        row = by_uid[cols[1].strip()]
        if row.get("pb_seen"):
            row.pop("pb_valid", None)
            continue
        row["pb_seen"] = True
        vals = [v.strip().lower() for v in cols[2:] if v.strip().lower() in {"true", "false"}]
        if vals:
            row["pb_valid"] = all(v == "true" for v in vals)


def grade(pool: dict[str, Any] | None, scores: Any, *, execution_ok: bool = True) -> dict[str, Any]:
    if pool is None:
        return {"status": "incomplete", "reason": "missing_or_invalid_registration", "lab_recall": None,
                "recall_gate_passed": None, "eligible_policy_win": False}
    parents = pool["parents"]
    n_lab = pool["n_lab"]
    k = len(parents) * POLICY["top_percent"] // 100
    if not isinstance(scores, dict):
        scores = {}
    ranked = sorted(
        (uid for uid in parents if type(scores.get(uid)) in (float, int) and math.isfinite(scores[uid])),
        key=lambda uid: (-scores[uid], parents[uid]["parent_id"]),
    )
    selected = ranked[:k]
    hits = sum(parents[uid]["label"] for uid in selected)
    failed = parents.keys() - set(ranked)
    unknown = scores.keys() - parents.keys()
    complete = execution_ok is True and not failed and not unknown and k > 0
    threshold_met = hits * 100 >= n_lab * POLICY["min_recall_percent"]
    return {
        "status": "complete" if complete else "incomplete", "policy": POLICY, "top_k": k,
        "n_registered": len(parents), "n_lab": n_lab, "n_scored": len(ranked), "n_selected": len(selected),
        "n_failed": len(failed), "n_failed_lab": sum(parents[uid]["label"] for uid in failed),
        "n_unregistered": len(unknown), "n_lab_hits": hits, "n_lab_misses": n_lab - hits,
        "lab_recall": hits / n_lab, "recall_gate_passed": threshold_met,
        "eligible_policy_win": complete and threshold_met,
    }


def arm_evidence(pool: dict[str, Any], records: list[dict[str, Any]], scores: list[float], arm: str,
                 *, execution_ok: bool = True) -> dict[str, Any]:
    # Missing results inside the preregistered rescore budget are failures. Only
    # the unrequested tail is allowed to use the protocol's UniDock fallback.
    top = sorted(records, key=lambda r: (r["unidock_kcal_mol"], r["orig_id"]))[:pool["gnina_top_k"]]
    required = {r["uid"] for r in top} if arm != ARMS[0] else set()
    by_uid = {}
    for row, score in zip(records, scores, strict=True):
        uid = row["uid"]
        if uid in required and ("gnina_cnn_aff" not in row or (arm == ARMS[3] and "pb_valid" not in row)):
            continue
        if arm == ARMS[3] and row.get("properties_missing"):
            continue
        if math.isfinite(score):
            by_uid[uid] = score
    return {"scores_by_uid": by_uid, "execution_ok": execution_ok,
            "whole_pool": grade(pool, by_uid, execution_ok=execution_ok)}


def aggregate(grades: list[dict[str, Any]]) -> dict[str, Any]:
    registered = [g for g in grades if g["lab_recall"] is not None]
    complete = sum(g["status"] == "complete" for g in grades)
    totals = {k: sum(g[k] for g in registered) for k in ("n_registered", "n_lab", "n_lab_hits", "n_lab_misses",
                                                          "n_failed", "n_failed_lab")}
    return {
        **totals, "n_complete_targets": complete, "n_incomplete_targets": len(grades) - complete,
        "n_unregistered_targets": len(grades) - len(registered),
        "n_eligible_policy_wins": sum(g["eligible_policy_win"] for g in grades),
        "lab_recall": totals["n_lab_hits"] / totals["n_lab"] if totals["n_lab"] else None,
    }
