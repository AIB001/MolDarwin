"""Verify the adaptive path reads only the declared, reviewed owner report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from md_harness.dispatch.sequence import run_sequence
from md_harness.dispatch.subagent_runner import SubagentRunner

REPORT = """
import hashlib, json, os
from pathlib import Path
claims = {os.environ['FEATURE']: 1.0}
files = []
for name, content in [('other.json', '{}'), ('native.json', os.environ['REPORT'])]:
    path = Path(name)
    path.write_text(content)
    files.append(dict(path=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
print(json.dumps(dict(ok=True, artifacts=files, state=claims, signals=claims, features=claims)))
"""


@pytest.fixture(params=["workflow", "stage"])
def handoff(request, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for rel in ("molorigin/src", "molcat/src", "prism"):
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / rel))

    def run(owner, feature, report, *, force=False):
        def task(name, script="print('{\"ok\": true}')"):
            return {
                "role": owner,
                "workflow": {"task_id": name, "interface": name + "-v1"},
                "command": [sys.executable, "-I", "-S", "-c", script],
            }

        source = task("summarize", REPORT)
        source["env"] = {"REPORT": json.dumps(report), "FEATURE": feature}
        source["workflow"].update(outputs=["native.json"], require=["artifact", "checksum"])
        decision = {
            "interface": "route-quality-v1",
            "choices": ["inspect"],
            "adaptive": {"objective": "quality-v1", "features": [feature]},
        }
        if force:
            decision["select"] = "inspect"
        first = {"task": source, "fallback": "accept", "decision": decision}
        if request.param == "workflow":
            source["workflow"]["native_report"] = "native.json"
        else:
            first["native_report"] = 1
        spec = {
            "start": "summarize",
            "require": ["structured"],
            "stages": {
                "summarize": first,
                "inspect": {"task": task("inspect"), "terminal": True},
                "accept": {"task": task("accept"), "terminal": True},
            },
        }
        return run_sequence(spec, SubagentRunner(tmp_path / "runs"))

    return run


@pytest.mark.parametrize(
    ("owner", "feature", "report", "veto"),
    [
        (
            "molorigin",
            "context_coverage",
            {
                "ok": True,
                "schema": "molorigin-evidence-engine/1",
                "n_records": 2,
                "independent_source_count": 1,
                "missing_context_count": 1,
                "assay_context_conflict": False,
                "contexts": ["biochemical"],
            },
            {"uncited_record_count": 1},
        ),
        (
            "molorigin",
            "source_fraction",
            {
                "ok": True,
                "schema": "molorigin-evidence-engine/1",
                "n_records": 2,
                "independent_source_count": 1,
                "assay_context_conflict": False,
                "contexts": ["private"],
            },
            {"assay_context_conflict": True},
        ),
        (
            "molcat",
            "full_coverage",
            {
                "ok": True,
                "schema": "molcat-screening-engine/1",
                "candidate_count": 2,
                "active_engine_weights": {"a": 1, "b": 1},
                "l2_calibrated": False,
                "ranked": [
                    {"candidate_id": "private-1", "a": 1, "b": 2, "zone": "accept_high_conf"},
                    {"candidate_id": "private-2", "score": 1, "zone": "reject_cheap"},
                ],
                "zone_counts": {
                    "accept_high_conf": 1,
                    "reject_cheap": 1,
                    "escalate_high_fidelity": 0,
                },
            },
            {"candidate_count": 0, "ranked": []},
        ),
        (
            "prism",
            "estimator_coverage",
            {
                "schema": "md-prism-summary/1",
                "records": [{"estimator": "private", "converged": True}, {"converged": True}],
            },
            {"control_gate": {"passed_gate": False}},
        ),
    ],
)
def test_verified_native_signals_precede_selection(handoff, owner, feature, report, veto):
    accepted = handoff(owner, feature, report)
    assert accepted["ok"] and accepted["execution"]["adaptive"]["state"] == {feature: 0.5}
    assert "private" not in json.dumps(accepted["execution"]["adaptive"])
    blocked = handoff(owner, feature, report | veto, force=True)
    assert not blocked["ok"] and blocked["reason"] == "review_required"
    assert len(blocked["transitions"]) == 1 and not blocked["decisions"]
