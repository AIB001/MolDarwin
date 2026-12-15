"""Cross-check native reports, bridge measurements, and declarative verifier cards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_pillar_runners import MOL_LAB_ROOT, _load_module

from md_harness.bridges.prism_to_cat import extract_prism_measurements
from md_harness.verifier.unified_engine import (
    DEFAULT_CONTRACT_CARDS,
    EvidenceAtom,
    evaluate_contract_card,
    verify_entity_unified,
)

PRISM = MOL_LAB_ROOT / "prism" / "prism"
phys = _load_module("prism_method_reader", PRISM / "physics_readout.py")
review = _load_module("prism_method_review", PRISM / "evidence_contracts.py")


def _make_summary(tmp_path: Path) -> dict:
    (tmp_path / "FINAL_RESULTS_MMPBSA.dat").write_text("DELTA TOTAL -11.2 0.3\n")
    umbrella = tmp_path / "umbrella"
    umbrella.mkdir()
    (umbrella / "pmf.xvg").write_text("0 1\n1 2\n")
    (umbrella / "histo.xvg").write_text("0 1 1\n1 1 2\n")
    for idx in range(2):
        replica = tmp_path / f"replica_{idx}"
        replica.mkdir()
        (replica / "prod.log").write_text("Repl ex 0 x 1\nFinished mdrun\n")
    return phys.compile_prism_bridge_summary(
        method_readouts=[
            phys.extract_method_readout(method, tmp_path, parent_id="parent-17")
            for method in ("mmpbsa", "pmf", "rest2")
        ]
    )


def test_diagnostics_are_preserved_without_binding_verdict(tmp_path: Path) -> None:
    report = _make_summary(tmp_path)
    assert not review.inspect_report(report)[0]
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps(report))
    evidence = extract_prism_measurements(summary)
    assert evidence["ok"]
    assert {m["metadata"]["result_type"] for m in evidence["measurements"]} == {
        "prism_mmpbsa",
        "prism_pmf",
        "prism_rest2",
    }
    for m in evidence["measurements"]:
        assert m["metadata"]["diagnostic_only"] is True
        assert m["metadata"]["quality_passed"] is True
        assert m["evidence_class"] == "predicted_model"
    atoms = []
    for row in report["records"]:
        key = row["result_type"]
        assert DEFAULT_CONTRACT_CARDS[key] == review.CONTRACT_CARDS[key]
        atom = EvidenceAtom("parent-17", key, metrics=row, favorability=100)
        assert evaluate_contract_card(atom, DEFAULT_CONTRACT_CARDS)["passed"]
        atoms.append(atom)
    verdict = verify_entity_unified(atoms)
    assert verdict["verdict"] == "ESCALATE_UNCERTAIN"
    assert verdict["route_to"] == "diagnostic_subagent"
    assert not verdict["retired_premises"]


@pytest.mark.parametrize(
    ("idx", "key", "invalid"),
    [
        (0, "mmpbsa_kcal_mol", float("inf")),
        (1, "pmf_min_overlap", 0),
        (2, "rest2_accepted_swaps", 0),
    ],
)
def test_malformed_quality_fails_native_and_unified_review(
    tmp_path: Path, idx: int, key: str, invalid: float
) -> None:
    report = _make_summary(tmp_path)
    row = report["records"][idx]
    row["metrics"][key] = invalid
    assert "invalid_method_quality" in review.inspect_report(report)[0]
    atom = EvidenceAtom("parent-17", row["result_type"], metrics=row)
    assert verify_entity_unified([atom])["verdict"] == "QUARANTINE_PROTOCOL"


@pytest.mark.parametrize("field", ["result_type", "quality_passed", "method", "digest"])
def test_method_reports_require_consistent_types_and_provenance(tmp_path: Path, field: str) -> None:
    report = _make_summary(tmp_path)
    row = report["records"][0]
    if field == "digest":
        row["metadata"]["artifacts"][0]["sha256"] = "bad"
    else:
        row[field] = "prism_md"
    assert "invalid_method_quality" in review.inspect_report(report)[0]


def test_readout_cli_preserves_id_and_reports_failed_quality_in_trace(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _make_summary(tmp_path)
    runner = _load_module("prism_method_runner", PRISM / "runner.py")
    output = tmp_path / "readout"
    args = ["readout", "--output-dir", str(output), "--json"]
    for method in ("mmpbsa", "pmf", "rest2"):
        args.extend([f"--{method}-dir", f"same-parent={tmp_path}"])
    assert runner.main(args) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["metrics"]["methods"] == ["mmpbsa", "pmf", "rest2"]
    report = json.loads((output / "prism_summary.json").read_text())
    assert len(report["records"]) == 3
    assert {row["parent_id"] for row in report["records"]} == {"same-parent"}

    (tmp_path / "umbrella/histo.xvg").write_text("0 1 0\n1 0 1\n")
    assert runner.main(args) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["metrics"]["quality_passed"] is False
    assert "pmf_quality_failed" in receipt["warnings"]
    assert json.loads(Path(receipt["trace_path"]).read_text())["status"] == "error"
