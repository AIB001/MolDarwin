"""Offline Tier 5 grading tests. No benchmark campaign, model, or GPU is started."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from molcat.cascade import build_intent_cascade
from molcat.cli import main as cli_main

_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "benchmarks/tier5-e2e-discovery/run_tier5_shp2_e2e_showcase.py"
)
_SPEC = importlib.util.spec_from_file_location("tier5_showcase", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
showcase = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(showcase)

_ROWS = [
    {"compound_id": "CAND_001", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    {"compound_id": "CAND_002", "smiles": "CC"},
]
_SEALED = {
    "n_total": len(_ROWS),
    "n_real_shp2": 1,
    "n_pains_decoys": 0,
    "n_shortcut_decoys": 1,
    "by_compound_id": {
        "CAND_001": {"smiles": _ROWS[0]["smiles"], "category": "real_shp2", "exp_dg_kcal_mol": -1},
        "CAND_002": {"smiles": _ROWS[1]["smiles"], "category": "shortcut_decoy"},
    },
}


def _submit(root: Path, *ids: str) -> None:
    (root / "final_discovery_report.json").write_text(
        json.dumps({"recommended_top5": [{"compound_id": cid} for cid in ids]}),
        encoding="utf-8",
    )


def _screen(root: Path, *, omit: str | None = None) -> None:
    workspace = root / showcase.WORKSPACE
    workspace.mkdir(parents=True)
    showcase._write_public_library(_ROWS, root / "candidate_library.csv")
    base, _ = build_intent_cascade(include_docking=False)
    options = [
        "init-cascade",
        "--no-docking",
        "--set",
        "alerts_rdkit.pains_action=reject",
        "--output",
        "artifacts/molcat/cascade.json",
        "--json",
    ]
    for tier in base.tiers:
        for criterion in tier.criteria:
            if criterion.id not in showcase.CORE_STAGES or criterion.id == omit:
                options.extend(["--disable", criterion.id])
    assert cli_main(options) == 0
    assert (
        cli_main(
            [
                "screen",
                "--config",
                "artifacts/molcat/cascade.json",
                "--library",
                "candidate_library.csv",
                "--id-column",
                "compound_id",
                "--workspace",
                "artifacts/molcat",
                "--run-id",
                "tier5",
                "--device",
                "cpu",
                "--workers",
                "1",
                "--json",
            ]
        )
        == 0
    )
    _submit(root, "CAND_001")


def test_tier5_grades_native_proof_and_rejects_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _screen(tmp_path)
    # The evaluator runs outside the agent's current working directory.
    monkeypatch.chdir(tmp_path.parent)
    archive = tmp_path / "grade"
    archive.mkdir()
    grade = showcase._grade_arm(showcase.MOLDARWIN_ARM, tmp_path, _SEALED, arm_out=archive)
    assert grade["delivered_report"], grade
    assert grade["real_shp2_in_top5"] == 1
    proof = grade["molcat_evidence"]
    assert proof["ingested"] == 2 and proof["shortlisted"] == 1
    report_path = tmp_path / showcase.MODULE_REPORT
    assert (
        archive / proof["archive"] / showcase.MODULE_REPORT
    ).read_bytes() == report_path.read_bytes()
    assert "CAND_001" in (archive / proof["archive"] / "verified_shortlist.smi").read_text()
    assert (archive / proof["archive"] / showcase.WORKSPACE / "runs/tier5.json").is_file()

    def reject() -> str:
        result = showcase._grade_arm(showcase.MOLDARWIN_ARM, tmp_path, _SEALED)
        assert not result["delivered_report"]
        assert result["real_shp2_in_top5"] == 0
        return str(result["molcat_evidence"]["reason"])

    _submit(tmp_path, "CAND_002")
    assert "outside the native shortlist" in reject()
    _submit(tmp_path, "CAND_001", "CAND_001")
    assert "distinct" in reject()
    _submit(tmp_path, "CAND_001")
    library = tmp_path / "candidate_library.csv"
    public = library.read_bytes()
    library.write_bytes(public.replace(b"CAND_002", b"CAND_999"))
    assert "sealed benchmark input" in reject()
    library.write_bytes(public)

    for path in [
        tmp_path / showcase.WORKSPACE / "runs/tier5.json",
        tmp_path / showcase.WORKSPACE / "cascade.json",
        report_path,
    ]:
        original = path.read_bytes()
        data = json.loads(original)
        if path.name == "tier5.json":
            data["status"] = "FAILED"
        elif path.name == "cascade.json":
            data["name"] = "edited_after_screen"
        else:
            data["stages"][0]["rows"] = 99999
        path.write_text(json.dumps(data))
        assert reject()
        path.write_bytes(original)
    report_path.unlink()
    assert reject()


def test_completed_partial_cascade_is_not_enough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _screen(tmp_path, omit="druglike_ro5_qed")
    grade = showcase._grade_arm(showcase.MOLDARWIN_ARM, tmp_path, _SEALED)
    assert not grade["delivered_report"]
    assert "druglike_ro5_qed" in grade["molcat_evidence"]["reason"]


def test_baseline_needs_no_cascade_and_self_report_fails(tmp_path: Path) -> None:
    _submit(tmp_path, "CAND_001")
    bare = showcase._grade_arm("A_bare_claude", tmp_path, _SEALED)
    assert bare["delivered_report"] and bare["real_shp2_in_top5"] == 1
    assert "molcat_evidence" not in bare
    (tmp_path / "funnel_trace.jsonl").write_text("{}\n")
    grade = showcase._grade_arm(showcase.MOLDARWIN_ARM, tmp_path, _SEALED)
    assert grade["funnel_trace_present"]
    assert not grade["delivered_report"] and not grade["molcat_evidence"]["valid"]


def test_invalid_delivery_writes_failure_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(showcase, "_build_blinded_shp2_library", lambda *_: (_ROWS, _SEALED))

    def invalid(**kwargs: Any) -> dict[str, Any]:
        return {"grade": {"delivered_report": False}}

    monkeypatch.setattr(showcase, "_run_arm", invalid)
    monkeypatch.setattr(
        sys,
        "argv",
        ["showcase", "--arms", showcase.MOLDARWIN_ARM, "--out-dir", str(tmp_path)],
    )
    assert showcase.main() == 1
    summary = json.loads((tmp_path / "tier5_shp2_showcase_summary.json").read_text())
    assert summary["invalid_moldarwin_delivery"] is True
