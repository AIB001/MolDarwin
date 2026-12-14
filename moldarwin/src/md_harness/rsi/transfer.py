"""Offline, versioned promotion of conditional review skills from verified report history.

Only the pillar can introduce new predicates or instructions. A development batch
selects a single addition. A separate, one-use validation batch decides promotion.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from md_harness.bridges.review import (
    OWNERS,
    SNAPSHOT_SCHEMA,
    check_release,
    conditions,
    digest,
    inspect_report,
    provider,
    revision,
)
from md_harness.rsi.ratchet import exact_mcnemar_pvalue

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY, owner TEXT NOT NULL, payload TEXT NOT NULL,
    hash TEXT UNIQUE NOT NULL
);
CREATE TABLE IF NOT EXISTS samples (
    owner TEXT NOT NULL, fingerprint TEXT NOT NULL, split TEXT NOT NULL,
    PRIMARY KEY (owner, fingerprint)
);
"""


@contextmanager
def _connect(
    path: Path, *, create: bool = False, write: bool = False
) -> Iterator[sqlite3.Connection]:
    if any(
        (parent / ".md_harness/md-harness-install.json").is_file()
        for parent in path.resolve().parents
    ):
        raise ValueError("Review banks must be outside installed workspaces")
    if not create and not path.is_file():
        raise ValueError("Review bank does not exist")
    mode = "rwc" if create else ("rw" if write else "ro")
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=" + mode, uri=True)
        try:
            conn.execute("PRAGMA trusted_schema=OFF")
            if create:
                conn.executescript(_SCHEMA)
            with conn:
                conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield conn
        finally:
            conn.close()
    except sqlite3.Error as exc:
        raise ValueError(f"Invalid or unavailable review bank: {exc}") from exc


def _history(conn: sqlite3.Connection, owner: str) -> list[dict]:
    if owner not in OWNERS and owner not in {
        f"{channel}:{name}" for channel in ("execution", "tool", "decision") for name in OWNERS
    }:
        raise ValueError("Unknown review owner")
    events: list[dict] = []
    for raw, checksum in conn.execute(
        "SELECT payload, hash FROM events WHERE owner=? ORDER BY seq", (owner,)
    ):
        event = json.loads(raw)
        prev = events[-1]["id"] if events else None
        if digest(event) != checksum or event["parent"] != prev or event["owner"] != owner:
            raise ValueError("Review journal integrity failure")
        events.append({**event, "id": checksum})
    return events


def _append(conn: sqlite3.Connection, owner: str, events: list[dict], **data) -> dict:
    event = {
        "schema": "md-review-event/1",
        "utc": datetime.now(timezone.utc).isoformat(),
        "owner": owner,
        "parent": events[-1]["id"] if events else None,
        **data,
    }
    checksum = digest(event)
    conn.execute(
        "INSERT INTO events(owner, payload, hash) VALUES (?,?,?)",
        (owner, json.dumps(event), checksum),
    )
    return {**event, "id": checksum}


def _active(events: list[dict]) -> dict | None:
    return events[-1]["active"] if events else None


def _observations(
    conn: sqlite3.Connection, owner: str, rows: list, split: str, active: dict | None
) -> tuple[list, list]:
    """Reject ambiguous labels, repeated tasks and reused validation evidence."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON array of independently reviewed reports")
    seen = set()
    observations = []
    new_cases = Counter()
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.get("split") != split
            or row.get("verified") is not True
        ):
            raise ValueError(f"Only verified {split} reviews are allowed")
        if type(row.get("needs_review")) is not bool:
            raise ValueError("Expected boolean needs_review label")
        keys = []
        for field in ("task_id", "review_id"):
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Missing {field}")
            keys.append(digest([field, value.strip()]))
        receipt = inspect_report(
            owner, row.get("report"), active, development=split != "validation"
        )
        keys.append(receipt["report_sha256"])
        # Pin the full development tuple so replays cannot relabel or double-count it.
        if split == "dev":
            keys.append(digest([receipt["revision"], keys, row["needs_review"]]))
        reused = 0
        for key in keys:
            prior = conn.execute(
                "SELECT split FROM samples WHERE owner=? AND fingerprint=?", (owner, key)
            ).fetchone()
            if key in seen or (prior and (split != "dev" or prior[0] != "dev")):
                raise ValueError("Duplicate or overlapping task, review or report")
            seen.add(key)
            if prior:
                reused += 1
            else:
                conn.execute("INSERT INTO samples VALUES (?,?,?)", (owner, key, split))
        if reused and reused != len(keys):
            raise ValueError("Overlapping development evidence with changed identity or label")
        signals = receipt.pop("signals", [])
        if split != "validation" and not reused and not receipt["required"]:
            new_cases[tuple(signals), row["needs_review"]] += 1
        observations.append((receipt, row["needs_review"]))
    return observations, [[list(keys), label, n] for (keys, label), n in sorted(new_cases.items())]


def propose(bank: Path, owner: str, rows: list) -> dict:
    """Learn one additional condition from non-overlapping development and feedback batches."""
    with _connect(bank, create=True, write=True) as conn:
        events = _history(conn, owner)
        active = _active(events)
        observations, cases = _observations(conn, owner, rows, "dev", active)
        version = observations[0][0]["revision"]
        enabled = active["enabled"] if active else []
        support: Counter[str] = Counter()
        false_alarms = set()
        controls = 0
        for event in [*events, {"revision": version, "cases": cases}]:
            if event.get("revision") != version:
                continue
            for signals, label, count in event.get("cases", []):
                rules = conditions(set(signals))
                if not label:
                    controls += count
                    false_alarms.update(rules)
                elif rules.isdisjoint(enabled):
                    support.update(dict.fromkeys(rules, count))
        choices = [key for key in support if support[key] >= 3 and key not in false_alarms]
        # Prefer a single signal whenever a pair provides no additional specificity.
        skill = (
            min(choices, key=lambda key: (-support[key], "&" in key, key))
            if choices and controls
            else None
        )
        return _append(
            conn,
            owner,
            events,
            action="propose" if skill else "accumulate",
            active=active,
            skill=skill,
            revision=version,
            cases=cases,
            support=support[skill] if skill else 0,
            evidence_sha256=digest(rows),
            n=len(rows),
        )


def validate(bank: Path, owner: str, proposal: str, rows: list) -> dict:
    """Score the frozen change against its incumbent on the same unseen reviewed reports."""
    with _connect(bank, write=True) as conn:
        events = _history(conn, owner)
        if not events or events[-1]["action"] != "propose" or events[-1]["id"] != proposal:
            raise ValueError("Stale, unknown or already decided proposal")
        pending = events[-1]
        active = pending["active"]
        if pending["revision"] != revision(provider(owner)):
            raise ValueError("Native review implementation changed after proposal")
        enabled = active["enabled"] if active else []
        candidate = {
            "owner": owner,
            "revision": pending["revision"],
            "proposal": proposal,
            "enabled": sorted([*enabled, pending["skill"]]),
        }
        observations, _ = _observations(conn, owner, rows, "validation", active)
        gains = losses = 0
        for (before, label), row in zip(observations, rows, strict=True):
            after = inspect_report(owner, row["report"], candidate)
            diff = int(after["needs_review"] == label) - int(before["needs_review"] == label)
            gains += diff > 0
            losses += diff < 0
        p_value = exact_mcnemar_pvalue(losses, gains)
        controls = sum(not label for _, label in observations)
        decision = "reject" if losses else "defer"
        if losses == 0 and controls and p_value <= 0.05:
            decision = "admit"
        return _append(
            conn,
            owner,
            events,
            action=decision,
            skill=pending["skill"],
            active=candidate if decision == "admit" else active,
            previous=active,
            n=len(rows),
            controls=controls,
            gains=gains,
            losses=losses,
            p_value=p_value,
            evidence_sha256=digest(rows),
        )


def feedback(bank: Path, owner: str, rows: list) -> dict:
    """Reconcile a deployed decision with later adjudication and unwind attributable regressions."""
    with _connect(bank, write=True) as conn:
        events = _history(conn, owner)
        active = _active(events)
        if not active:
            raise ValueError("No active review release")
        observations, cases = _observations(conn, owner, rows, "feedback", active)
        regressions = set()
        for (receipt, label), row in zip(observations, rows, strict=True):
            if digest(row.get("receipt")) != digest(receipt):
                raise ValueError("Feedback requires the original matching review receipt")
            if not label and not receipt["required"]:
                regressions.update(receipt["matched"])
        # Each admission was validated on its parent. Never silently recombine skills.
        reverted = []
        while active and regressions.intersection(active["enabled"]):
            admission = next(
                (e for e in reversed(events) if e["action"] == "admit" and e["active"] == active),
                None,
            )
            if admission is None:
                raise ValueError("Missing review admission")
            reverted.append(admission["id"])
            active = admission["previous"]
        return _append(
            conn,
            owner,
            events,
            action="auto_rollback" if reverted else "retain",
            revision=observations[0][0]["revision"],
            cases=cases,
            active=active,
            reverted=reverted,
            regressions=sorted(regressions),
            n=len(rows),
            evidence_sha256=digest(rows),
        )


def rollback(bank: Path, owner: str, release: str) -> dict:
    """Pop exactly the active admission, preserving consumed tasks and all prior decisions."""
    with _connect(bank, write=True) as conn:
        events = _history(conn, owner)
        active = _active(events)
        latest = next(
            (e for e in reversed(events) if e["action"] == "admit" and e["active"] == active), None
        )
        if latest is None or latest["id"] != release:
            raise ValueError("Rollback requires the active admission ID")
        return _append(
            conn, owner, events, action="rollback", reverted=release, active=latest["previous"]
        )


def history(bank: Path, owner: str) -> list[dict]:
    with _connect(bank) as conn:
        return _history(conn, owner)


def retired_tools(conn: sqlite3.Connection, owner: str) -> set[str]:
    """Retired content IDs cannot be rebound to other implementations."""
    return {
        e["tool"]
        for e in _history(conn, f"tool:{owner}")
        if e["action"] in ("rollback", "auto_rollback")
    }


def snapshot(bank: Path, profile: str) -> dict:
    """Project only authorized skill identifiers and implementation digests into an install."""
    if profile == "lead-e2e":
        owners = OWNERS
    elif profile in {f"sub-{owner}" for owner in OWNERS}:
        owners = (profile[4:],)
    else:
        raise ValueError("Review memory requires lead-e2e or a pillar profile")
    from md_harness.dispatch.recipes import check_policy, without_tools
    from md_harness.dispatch.table_tools import tool_id
    from md_harness.rsi.decisions import projection

    releases, execution, tools, decisions = {}, {}, {}, {}
    with _connect(bank) as conn:
        for owner in owners:
            choices = projection(_history(conn, f"decision:{owner}"))
            if choices:
                decisions[owner] = choices
            active = _active(_history(conn, owner))
            if active is not None:
                module = provider(owner)
                check_release(owner, active, module, revision(module))
            releases[owner] = active
            events = _history(conn, f"tool:{owner}")
            scoped = _active(events) or {}
            if scoped:
                if any(name != tool_id(program) for name, program in scoped.items()):
                    raise ValueError("Incompatible table tool release")
                tools[owner] = scoped
            policy = _active(_history(conn, f"execution:{owner}"))
            if policy:
                check_policy(policy)
                retired = {
                    e["tool"] for e in events if e["action"] in ("rollback", "auto_rollback")
                }
                policy = without_tools(policy, retired)
                if policy:
                    execution[owner] = policy
    return {
        "schema": SNAPSHOT_SCHEMA,
        "owners": releases,
        **({"execution": execution} if execution else {}),
        **({"tools": tools} if tools else {}),
        **({"decisions": decisions} if decisions else {}),
    }
