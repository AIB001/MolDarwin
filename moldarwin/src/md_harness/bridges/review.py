"""Read-only dispatch to installed pillar diagnostics and frozen review skills."""

from __future__ import annotations

import hashlib
import json
import re
from importlib import import_module
from itertools import combinations
from pathlib import Path
from types import ModuleType
from typing import Any

from md_harness.verifier._pillar_cards import DEFAULT_CONTRACT_CARDS, REPORT_SCHEMAS

OWNERS = tuple(REPORT_SCHEMAS)
SNAPSHOT = ".md_harness/review-skills.json"
SNAPSHOT_SCHEMA = "md-review-skills/1"


def digest(data: Any) -> str:
    raw = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def provider(owner: str) -> ModuleType:
    """Only explicit installation names can be loaded, never paths supplied by memory."""
    if owner not in OWNERS:
        raise ValueError("Unknown review owner")
    try:
        module = import_module(f"{owner}.evidence_contracts")
    except ImportError as exc:
        raise ValueError(f"Install {owner} with its evidence contracts to inspect reports") from exc
    expected = {k: v for k, v in DEFAULT_CONTRACT_CARDS.items() if k.split("_")[0] == owner}
    if (
        module.CONTRACT_CARDS != expected
        or getattr(module, "REPORT_SCHEMA", None) != REPORT_SCHEMAS[owner]
    ):
        raise ValueError(f"{owner} contracts differ from the frozen verifier")
    if not callable(getattr(module, "review_details", None)) or any(
        not re.fullmatch(r"[a-z][a-z0-9_]*", key) for key in module.REVIEW_SKILLS
    ):
        raise ValueError(f"Incompatible {owner} review provider")
    return module


def revision(module: ModuleType) -> str:
    """A change to the native predicates, cards or wording invalidates prior approvals."""
    if not module.__file__:
        raise ValueError("Cannot fingerprint native review module")
    return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()


def conditions(signals: set[str]) -> set[str]:
    """A review can match one native signal or an unordered pair from the same owner."""
    return signals | {"&".join(pair) for pair in combinations(sorted(signals), 2)}


def check_release(owner: str, release: dict, module: ModuleType, version: str) -> None:
    """Constrain the complete snapshot vocabulary, including all metadata."""
    if (
        not isinstance(release, dict)
        or set(release) != {"owner", "revision", "proposal", "enabled"}
        or release.get("revision") != version
        or release.get("owner") != owner
        or not isinstance(release["proposal"], str)
        or not re.fullmatch(r"[0-9a-f]{64}", release["proposal"])
    ):
        raise ValueError("Incompatible review release")
    enabled = release["enabled"]
    allowed = conditions(set(module.REVIEW_SKILLS))
    if (
        not isinstance(enabled, list)
        or not enabled
        or not all(isinstance(s, str) and s in allowed for s in enabled)
    ):
        raise ValueError("Unknown review skill")
    if enabled != sorted(set(enabled)):
        raise ValueError("Noncanonical review release")


def inspect_report(
    owner: str, report: dict, release: dict | None = None, *, development: bool = False
) -> dict:
    """Replay the same owner checks offline and at the point of handoff."""
    module = provider(owner)
    version = revision(module)
    if release is not None:
        check_release(owner, release, module, version)
    enabled = release["enabled"] if release else []
    required, signals = module.inspect_report(report)
    if not signals <= module.REVIEW_SKILLS.keys():
        raise ValueError("Unregistered signal from review provider")
    matched = sorted(conditions(signals).intersection(enabled))
    skills = sorted({key for rule in matched for key in rule.split("&")})
    details = module.review_details(report, skills) if skills else {}
    if not isinstance(details, dict) or set(details) != set(skills):
        raise ValueError("Native diagnostic does not match the selected skills")
    for facts in details.values():
        if (
            not isinstance(facts, dict)
            or not facts
            or any(v is not None and type(v) not in (int, bool) for v in facts.values())
        ):
            raise ValueError("Review details must be aggregate counts or flags")
    receipt = {
        "schema": "md-report-review/1",
        "ok": not (required or matched),
        "owner": owner,
        "revision": version,
        "report_sha256": digest(report),
        "release_sha256": digest(release) if release else None,
        "required": sorted(required),
        **({"signals": sorted(signals)} if development else {}),
        "matched": matched,
        "guidance": [module.REVIEW_SKILLS[k] for k in skills],
        **({"details": details} if details else {}),
        "needs_review": bool(required or matched),
        "advisory_only": not required,
    }
    if len(json.dumps(receipt, allow_nan=False).encode()) > 3072:
        raise ValueError("Native review exceeds the 3 KiB handoff budget")
    return receipt


def installed_snapshot(owner: str, workspace: Path) -> dict:
    """Load the profile-scoped, checksummed snapshot without importing a pillar."""
    workspace = workspace.resolve()
    for base in (workspace, *workspace.parents):
        if (base / ".md_harness/md-harness-install.json").is_file() or (base / SNAPSHOT).exists():
            workspace = base
            break
    path = workspace / SNAPSHOT
    manifest = workspace / ".md_harness/md-harness-install.json"
    checksum = None
    if manifest.is_file():
        install = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(install, dict) or install.get("schema") != "md-harness-install/1":
            raise ValueError("Invalid install manifest")
        checksum = next((f["sha256"] for f in install["files"] if f["path"] == SNAPSHOT), None)
    if checksum or path.exists():
        if (
            not checksum
            or not path.is_file()
            or not path.resolve().is_relative_to(workspace.resolve())
        ):
            raise ValueError("Missing or untracked review snapshot")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError("Review snapshot checksum mismatch")
        snapshot = json.loads(data)
        if (
            not isinstance(snapshot, dict)
            or snapshot.get("schema") != SNAPSHOT_SCHEMA
            or not isinstance(snapshot.get("owners"), dict)
            or owner not in snapshot["owners"]
        ):
            raise ValueError("Owner outside installed review scope")
        return snapshot
    return {}


def installed_review(owner: str, report: dict, workspace: Path) -> dict:
    """An absent release leaves native checks active."""
    snapshot = installed_snapshot(owner, workspace)
    return inspect_report(owner, report, snapshot.get("owners", {}).get(owner))


def review_inputs(
    reports: list[Path], summaries: list[Path], workspace: Path
) -> tuple[list[dict], dict[Path, str], dict[str, list[str]]]:
    """Review explicit reports and native PRISM summaries once, before campaign writes."""
    receipts = {}
    fingerprints = {}
    rejected = {}
    explicit = set(reports)
    sources = set(summaries)
    for path in dict.fromkeys([*reports, *summaries]):
        data = path.read_bytes()
        report = json.loads(data)
        schema = report.get("schema") if isinstance(report, dict) else None
        owner = next((k for k, v in REPORT_SCHEMAS.items() if v == schema), None)
        if path in sources:
            fingerprints[path] = hashlib.sha256(data).hexdigest()
            if owner is None and path not in explicit and schema is None:
                # Legacy untyped summaries have no native review contract.
                continue
            if owner != "prism":
                raise ValueError("Expected a PRISM summary with a supported schema")
        if not owner:
            raise ValueError("Unknown native report schema")
        # Invoking the Python API from outside an install must still honor its pinned scope.
        installed = installed_snapshot(owner, workspace)
        current = installed_snapshot(owner, Path.cwd())
        if installed and current and installed != current:
            raise ValueError("Conflicting campaign and caller review snapshots")
        release = (installed or current).get("owners", {}).get(owner)
        receipt = inspect_report(owner, report, release)
        receipts[receipt["report_sha256"]] = receipt
        if path in sources and receipt["required"]:
            rejected[receipt["report_sha256"]] = sorted(
                {
                    pid.strip()
                    for row in report["records"]
                    if isinstance(pid := row.get("parent_id"), str) and pid.strip()
                }
            )
    return list(receipts.values()), fingerprints, rejected
