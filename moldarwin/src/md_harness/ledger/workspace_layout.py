"""4-Zone Cold/Hot Campaign Storage Layout & Collaborator/Agent Dashboard (`00_INDEX.md`).

Standardizes every MolDarwin campaign directory so that:
  - Long-horizon LLM Agents read ONLY compact hot state (`state/` <= 10 KB, `receipts/` <= 3 KB)
    and never choke their context window on multi-gigabyte trajectory logs.
  - Human collaborators open `00_INDEX.md` and immediately understand stage, budget, top leads,
    verdicts, and artifact links in 10 seconds.
  - Offline RSI reads ONLY L0-verified, append-only `ledger/` records into global `knowledge_bank/`.

Layout:
  <campaign_dir>/
    00_INDEX.md                      # Auto-refreshed 1-page human/agent dashboard (<= 2 KB)
    state/
      campaign_state.json            # Stage, budget, active hypotheses, blockers, next pointer
      active_shortlist.jsonl         # Compact live molecule shortlist (1 JSON line / entity)
      receipts/                      # <= 3 KB signed pillar receipts
    ledger/
      events.jsonl                   # Append-only provenance events
      artifacts.jsonl                # Content-addressed SHA-256 pointers into artifacts/
      verdicts/                      # <= 1.5 KB VerdictPacket JSON files
    artifacts/
      molorigin/
      molcat/
      prism/
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LAYOUT_SCHEMA = "md-campaign-layout/1"


def _utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def init_campaign_layout(
    campaign_dir: str | Path,
    *,
    campaign_id: str,
    target: str,
    objective: str = "",
    budget: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Initialize a clean 4-Zone campaign workspace + initial `00_INDEX.md`."""
    root = Path(campaign_dir).expanduser().resolve()
    for sub in (
        "state/receipts",
        "ledger/verdicts",
        "artifacts/molorigin",
        "artifacts/molcat",
        "artifacts/prism",
    ):
        (root / sub).mkdir(parents=True, exist_ok=True)

    state_path = root / "state" / "campaign_state.json"
    if not state_path.exists():
        state = {
            "schema": LAYOUT_SCHEMA,
            "campaign_id": campaign_id,
            "target": target,
            "objective": objective,
            "stage": "initialized",
            "budget": dict(budget or {}),
            "active_hypotheses": [],
            "blockers": [],
            "next_action": "Run MolOrigin dossier & template selection",
            "created_utc": _utc_iso(),
            "updated_utc": _utc_iso(),
        }
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    shortlist_path = root / "state" / "active_shortlist.jsonl"
    if not shortlist_path.exists():
        shortlist_path.write_text("", encoding="utf-8")

    refresh_index_md(root)
    return {"ok": True, "campaign_dir": str(root), "index_md": str(root / "00_INDEX.md")}


def record_verdict_packet(
    campaign_dir: str | Path,
    packet: Mapping[str, Any],
    *,
    knowledge_bank_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Persist a compact <=1.5 KB VerdictPacket and route it automatically to its target zone."""
    root = Path(campaign_dir).expanduser().resolve()
    verdicts_dir = root / "ledger" / "verdicts"
    verdicts_dir.mkdir(parents=True, exist_ok=True)

    eid = str(packet.get("entity_id") or "entity").replace("/", "_")
    vpath = verdicts_dir / f"{eid}_{packet.get('packet_sha256', 'v')}.json"
    raw_bytes = (json.dumps(packet, indent=2, sort_keys=True) + "\n").encode("utf-8")
    vpath.write_bytes(raw_bytes)

    routed_actions: list[str] = [f"saved:{vpath.relative_to(root)}"]
    verdict = str(packet.get("verdict") or "")

    # Auto-route to active_shortlist.jsonl when PASS or ESCALATE_UNCERTAIN
    if verdict in {"PASS", "ESCALATE_UNCERTAIN"}:
        sl_path = root / "state" / "active_shortlist.jsonl"
        sl_path.parent.mkdir(parents=True, exist_ok=True)
        compact_row = {
            "entity_id": eid,
            "verdict": verdict,
            "confidence": packet.get("confidence"),
            "dominant_pillar": packet.get("dominant_pillar"),
            "route_to": packet.get("route_to"),
            "utc": packet.get("utc") or _utc_iso(),
        }
        with sl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(compact_row, sort_keys=True) + "\n")
        routed_actions.append("appended:state/active_shortlist.jsonl")

    # Auto-route QUARANTINE_PROTOCOL into global knowledge_bank/l0_quarantine.jsonl
    if verdict == "QUARANTINE_PROTOCOL" and knowledge_bank_dir is not None:
        from md_harness.verifier.micro_gandalf import IncrementalKnowledgeBank

        kb = IncrementalKnowledgeBank(knowledge_bank_dir)
        kb.record_l0_quarantine(
            campaign_id=root.name,
            reason=",".join(packet.get("reasons") or ["PROTOCOL_QUARANTINE"]),
            details={"entity_id": eid, "dominant_pillar": packet.get("dominant_pillar")},
        )
        routed_actions.append("recorded:knowledge_bank/l0_quarantine.jsonl")

    # Append lightweight event to ledger/events.jsonl
    ev_path = root / "ledger" / "events.jsonl"
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    with ev_path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "utc": _utc_iso(),
                    "event": "verdict_recorded",
                    "entity_id": eid,
                    "verdict": verdict,
                    "route_to": packet.get("route_to"),
                    "packet_sha256": hashlib.sha256(raw_bytes).hexdigest()[:16],
                },
                sort_keys=True,
            )
            + "\n"
        )

    refresh_index_md(root)
    return {
        "ok": True,
        "verdict_path": str(vpath),
        "packet_bytes": len(raw_bytes),
        "routed_actions": routed_actions,
    }


def refresh_index_md(campaign_dir: str | Path) -> Path:
    """Render a concise <=2 KB `00_INDEX.md` navigable by both collaborators and long-horizon agents."""
    root = Path(campaign_dir).expanduser().resolve()
    state_path = root / "state" / "campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}

    verdicts_dir = root / "ledger" / "verdicts"
    counts: dict[str, int] = {"PASS": 0, "VETO": 0, "ESCALATE_UNCERTAIN": 0, "QUARANTINE_PROTOCOL": 0}
    subagent_alerts: list[str] = []
    if verdicts_dir.is_dir():
        for vp in sorted(verdicts_dir.glob("*.json")):
            try:
                p = json.loads(vp.read_text(encoding="utf-8"))
                v = str(p.get("verdict") or "")
                if v in counts:
                    counts[v] += 1
                if p.get("invoke_subagent"):
                    subagent_alerts.append(f"`{p.get('entity_id')}` ({v}: {', '.join(p.get('reasons') or [])})")
            except Exception:
                pass

    receipts = sorted((root / "state" / "receipts").glob("*.json")) if (root / "state" / "receipts").is_dir() else []
    lines = [
        f"# Campaign Dashboard: `{state.get('campaign_id', root.name)}`",
        "",
        f"- **Target**: `{state.get('target', 'unspecified')}` | **Stage**: `{state.get('stage', 'active')}` | **Updated**: `{_utc_iso()}`",
        f"- **Objective**: {state.get('objective') or 'End-to-end physics-grounded discovery'}",
        f"- **Next Action**: {state.get('next_action', 'Inspect active_shortlist.jsonl')}",
        "",
        "## Verifier Tally (`ledger/verdicts/`)",
        f"- `PASS`: **{counts['PASS']}** | `ESCALATE_UNCERTAIN`: **{counts['ESCALATE_UNCERTAIN']}** | `VETO`: **{counts['VETO']}** | `QUARANTINE_PROTOCOL`: **{counts['QUARANTINE_PROTOCOL']}**",
        f"- **Pillar Receipts**: {len(receipts)} files in `state/receipts/`",
    ]
    if subagent_alerts:
        lines.extend(["", "## Diagnostic Subagent Escalations", *[f"- {a}" for a in subagent_alerts[:5]]])
    lines.extend(
        [
            "",
            "## 4-Zone Directory Map",
            "- `state/` — Hot agent working memory (`campaign_state.json`, `active_shortlist.jsonl`, `receipts/` <= 3 KB)",
            "- `ledger/` — Immutable append-only provenance (`events.jsonl`, `artifacts.jsonl`, `verdicts/` <= 1.5 KB)",
            "- `artifacts/` — Cold large files (`molorigin/`, `molcat/`, `prism/`) — never loaded raw into LLM context",
        ]
    )
    out = root / "00_INDEX.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
