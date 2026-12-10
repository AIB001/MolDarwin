"""Comprehensive tests for the Shared Scientific Object Ledger (`md_harness.ledger`)."""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from md_harness import __version__
from md_harness.ledger import (
    EPISODE_SCHEMA,
    LEDGER_FILES,
    MAX_RECEIPT_BYTES,
    RECEIPT_SCHEMA,
    SubagentReceipt,
    WorkspaceLedger,
    derive_parent_id,
    resolve_ledger_dir,
    sha256_file,
)
from md_harness.ledger.models import (
    EVALUATION_CONTRACT_SCHEMA,
    MeasurementRecord,
    derive_measurement_id,
)


def _run_ledger_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "md_harness.ledger.cli", *args],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )


def test_ledger_init_is_idempotent_and_creates_all_jsonl_files(tmp_path: Path) -> None:
    ledger = WorkspaceLedger.for_workspace(tmp_path)
    first = ledger.init()
    assert first["created"] is True
    for name in LEDGER_FILES:
        assert (ledger.root / name).is_file()
    assert ledger.manifest_path.is_file()

    cand = ledger.add_candidate("CCO", source="molorigin")
    second = ledger.init()
    assert second["created"] is False
    # Existing data must never be truncated on re-init.
    assert [c.parent_id for c in ledger.list_candidates()] == [cand.parent_id]
    assert len(ledger.list_events(kind="ledger_init")) == 1


def test_candidate_schema_content_addressing_and_conflict_rejection(tmp_path: Path) -> None:
    ledger = WorkspaceLedger(tmp_path / "ledger")
    c1 = ledger.add_candidate("c1ccccc1", source="molorigin")
    d = c1.to_dict()
    assert set(d.keys()) == {"parent_id", "smiles", "source", "created_utc"}
    assert c1.parent_id == derive_parent_id("c1ccccc1")
    assert c1.created_utc.endswith("Z")

    # Adding same SMILES with same parent_id from another source is allowed (append-only history).
    c2 = ledger.add_candidate("c1ccccc1", source="molcat", parent_id=c1.parent_id)
    assert c2.parent_id == c1.parent_id
    assert len(ledger.list_candidates(unique=False)) == 2
    assert len(ledger.list_candidates(unique=True)) == 1

    # Conflicting SMILES for the same parent_id must fail closed.
    with pytest.raises(ValueError, match="Conflicting SMILES"):
        ledger.add_candidate("CCO", source="molcat", parent_id=c1.parent_id)


def test_measurements_append_only_history_and_views(tmp_path: Path) -> None:
    ledger = WorkspaceLedger(tmp_path / "ledger")
    cand = ledger.add_candidate("CC(=O)Oc1ccccc1C(=O)O", source="seed")

    m1 = ledger.record_measurement(
        cand.parent_id,
        "affinity_kcal",
        -7.2,
        "predicted_model",
        "boltz2",
        metadata={"seed": 1},
    )
    m2 = ledger.record_measurement(
        cand.parent_id,
        "affinity_kcal",
        -8.6,
        "measured_here",
        "prism_fep",
        metadata={"ns": 10},
    )
    m3 = ledger.record_measurement(
        cand.parent_id,
        "herg_prob",
        0.12,
        "literature",
        "chembl",
    )

    assert set(m1.to_dict().keys()) == {
        "parent_id",
        "endpoint",
        "value",
        "evidence_class",
        "source",
        "recorded_utc",
        "metadata",
    }

    # All view preserves full history (never overwrites m1).
    all_rows = ledger.list_measurements(parent_id=cand.parent_id, view="all")
    assert [r.value for r in all_rows] == [-7.2, -8.6, 0.12]
    assert [r.evidence_class for r in all_rows] == [
        "predicted_model",
        "measured_here",
        "literature",
    ]

    # Latest view keeps latest per (parent_id, endpoint) while table exposes history_count.
    latest_rows = ledger.list_measurements(parent_id=cand.parent_id, view="latest")
    assert [(r.endpoint, r.value) for r in latest_rows] == [
        ("affinity_kcal", -8.6),
        ("herg_prob", 0.12),
    ]
    assert m2.value == -8.6
    assert m3.value == 0.12

    tbl_latest = ledger.table(view="latest")
    row = tbl_latest["rows"][0]
    assert row["measurements"]["affinity_kcal"]["value"] == -8.6
    assert row["measurements"]["affinity_kcal"]["evidence_class"] == "measured_here"
    assert row["measurements"]["affinity_kcal"]["history_count"] == 2

    tbl_all = ledger.table(view="all")
    assert len(tbl_all["rows"][0]["measurements"]["affinity_kcal"]) == 2

    # Invalid evidence_class and NaN rejected.
    with pytest.raises(ValueError, match="evidence_class"):
        ledger.record_measurement(cand.parent_id, "logp", 2.1, "guessed", "agent")
    with pytest.raises(ValueError, match="NaN"):
        ledger.record_measurement(cand.parent_id, "logp", float("nan"), "measured_here", "calc")


def test_attach_artifact_sha256_copy_and_tamper_detection(tmp_path: Path) -> None:
    ledger = WorkspaceLedger(tmp_path / "ledger")
    cand = ledger.add_candidate("CCO", source="molcat")
    pdb_file = tmp_path / "receptor.pdb"
    pdb_file.write_text("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C\nEND\n", encoding="utf-8")

    art = ledger.attach_artifact(pdb_file, kind="pdb", producer="molorigin", parent_id=cand.parent_id)
    assert set(art.to_dict().keys()) == {
        "artifact_id",
        "kind",
        "path",
        "sha256",
        "parent_id",
        "producer",
    }
    assert art.sha256 == sha256_file(pdb_file)
    assert all(item["ok"] for item in ledger.verify_artifacts())

    # Tamper with file and verify SHA-256 mismatch is caught.
    pdb_file.write_text("TAMPERED\n", encoding="utf-8")
    checks = ledger.verify_artifacts()
    assert len(checks) == 1
    assert checks[0]["ok"] is False
    assert checks[0]["reason"] == "sha256_mismatch"

    # copy_to_store persists content-addressed blob copy.
    sdf_file = tmp_path / "lig.sdf"
    sdf_file.write_text("dummy sdf payload\n", encoding="utf-8")
    copied = ledger.attach_artifact(sdf_file, kind="sdf", producer="prism", copy_to_store=True)
    assert Path(copied.path).parent == ledger.blobs_dir
    assert Path(copied.path).name == copied.sha256


def test_receipt_schema_and_3072_byte_utf8_enforcement(tmp_path: Path) -> None:
    ledger = WorkspaceLedger(tmp_path / "ledger")
    valid = {
        "schema": RECEIPT_SCHEMA,
        "role": "molcat",
        "run_id": "run_001",
        "status": "ok",
        "summary": "Screened 120 compounds; 5 passed.",
        "artifacts": ["art_sdf_1234567890abcdef"],
        "metrics": {"oracle_calls": 4, "wall_s": 12.5},
        "trace_path": "/tmp/run_001.trace.jsonl",
        "warnings": [],
    }
    rec = ledger.record_receipt(valid)
    assert set(rec.to_dict().keys()) == {
        "schema",
        "role",
        "run_id",
        "status",
        "summary",
        "artifacts",
        "metrics",
        "trace_path",
        "warnings",
    }
    assert rec.byte_size() <= MAX_RECEIPT_BYTES
    assert len(ledger.list_receipts(role="molcat")) == 1

    # Oversized ASCII receipt rejected.
    oversized = dict(valid, summary="x" * 3100)
    with pytest.raises(ValueError, match="3072"):
        ledger.record_receipt(oversized)

    # Multi-byte UTF-8 receipt (1100 Chinese chars = 3300 UTF-8 bytes) rejected even though len(str) < 3072.
    utf8_oversized = dict(valid, summary="药" * 1100)
    with pytest.raises(ValueError, match="3072"):
        SubagentReceipt.from_dict(utf8_oversized)

    # Wrong schema rejected.
    with pytest.raises(ValueError, match="schema"):
        ledger.record_receipt(dict(valid, schema="wrong/1"))


def test_export_episode_schema_and_metric_aggregation(tmp_path: Path) -> None:
    ledger = WorkspaceLedger(tmp_path / "ledger")
    ledger.record_receipt(
        {
            "schema": RECEIPT_SCHEMA,
            "role": "molorigin",
            "run_id": "r1",
            "status": "ok",
            "summary": "Collected template",
            "artifacts": [],
            "metrics": {"wall_s": 4.0, "tokens": 1200},
            "trace_path": "/tmp/r1.trace",
            "warnings": [],
        }
    )
    ledger.record_receipt(
        {
            "schema": RECEIPT_SCHEMA,
            "role": "molcat",
            "run_id": "r2",
            "status": "ok",
            "summary": "Ranked analogs",
            "artifacts": [],
            "metrics": {"wall_s": 6.5, "oracle_calls": 3},
            "trace_path": "/tmp/r2.trace",
            "warnings": [],
        }
    )

    deliverable = tmp_path / "deliverable.sdf"
    deliverable.write_text("deliverable-bytes\n", encoding="utf-8")

    ep, out_path = ledger.export_episode(
        tmp_path / "episode.json",
        episode_id="ep_test_1",
        profile="lead-e2e",
        task_id="TASK-001",
        status="passed",
        passed=True,
        cost={"gpu_hours": 0.25},
        deliverable_path=deliverable,
    )
    assert out_path.is_file()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert set(loaded.keys()) == {
        "schema",
        "episode_id",
        "harness_version",
        "profile",
        "task_id",
        "status",
        "passed",
        "cost",
        "deliverable_sha256",
        "failures",
        "trace_path",
    }
    assert loaded["schema"] == EPISODE_SCHEMA
    assert loaded["harness_version"] == __version__
    assert loaded["passed"] is True
    assert loaded["deliverable_sha256"] == sha256_file(deliverable)
    assert loaded["cost"] == {"wall_s": 10.5, "tokens": 1200, "oracle_calls": 3, "gpu_hours": 0.25}
    assert loaded["trace_path"] == "/tmp/r2.trace"
    assert ep.episode_id == "ep_test_1"


def test_concurrent_appends_are_thread_safe(tmp_path: Path) -> None:
    ledger = WorkspaceLedger(tmp_path / "ledger")
    ledger.init()
    cand = ledger.add_candidate("CCN", source="parallel")

    def _worker(idx: int) -> None:
        ledger.record_measurement(cand.parent_id, f"ep_{idx % 5}", float(idx), "measured_here", f"w{idx}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(40)))

    all_m = ledger.list_measurements(parent_id=cand.parent_id, view="all")
    assert len(all_m) == 40
    assert len(ledger.list_measurements(parent_id=cand.parent_id, view="latest")) == 5


def test_md_ledger_cli_end_to_end(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()

    # 1. init (--json after subcommand)
    p = _run_ledger_cli("init", "--workspace", str(ws), "--json")
    assert p.returncode == 0, p.stderr
    init_out = json.loads(p.stdout)
    assert Path(init_out["ledger_dir"]) == resolve_ledger_dir(workspace=ws)

    # 2. add-candidate (--json before subcommand)
    p = _run_ledger_cli("--json", "--workspace", str(ws), "add-candidate", "--smiles", "c1ccncc1", "--source", "design")
    assert p.returncode == 0, p.stderr
    cand = json.loads(p.stdout)
    pid = cand["parent_id"]

    # 3. record-measurement twice (append-only)
    p = _run_ledger_cli(
        "record-measurement",
        "--workspace",
        str(ws),
        "--parent-id",
        pid,
        "--endpoint",
        "solubility",
        "--value",
        "-3.1",
        "--evidence-class",
        "predicted_model",
        "--source",
        "admet",
        "--json",
    )
    assert p.returncode == 0, p.stderr
    p = _run_ledger_cli(
        "record-measurement",
        "--workspace",
        str(ws),
        "--parent-id",
        pid,
        "--endpoint",
        "solubility",
        "--value",
        "-2.4",
        "--evidence-class",
        "measured_here",
        "--source",
        "assay",
        "--metadata",
        '{"pH": 7.4}',
        "--json",
    )
    assert p.returncode == 0, p.stderr

    # 4. attach-artifact
    art_file = ws / "pose.sdf"
    art_file.write_text("pose-content\n", encoding="utf-8")
    p = _run_ledger_cli(
        "attach-artifact",
        "--workspace",
        str(ws),
        "--path",
        str(art_file),
        "--kind",
        "sdf",
        "--producer",
        "molcat",
        "--parent-id",
        pid,
        "--json",
    )
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout)["sha256"] == sha256_file(art_file)

    # 5. record-receipt
    receipt_json = json.dumps(
        {
            "schema": RECEIPT_SCHEMA,
            "role": "molcat",
            "run_id": "cli_r1",
            "status": "ok",
            "summary": "Done",
            "artifacts": [],
            "metrics": {"oracle_calls": 2},
            "trace_path": str(ws / "trace.log"),
            "warnings": [],
        }
    )
    p = _run_ledger_cli(
        "record-receipt",
        "--workspace",
        str(ws),
        "--receipt-json",
        receipt_json,
        "--json",
    )
    assert p.returncode == 0, p.stderr

    # 6. table (latest & all)
    p = _run_ledger_cli("table", "--workspace", str(ws), "--view", "latest", "--json")
    assert p.returncode == 0, p.stderr
    tbl = json.loads(p.stdout)
    assert tbl["rows"][0]["measurements"]["solubility"]["value"] == -2.4
    assert tbl["rows"][0]["measurements"]["solubility"]["history_count"] == 2

    p_all = _run_ledger_cli("table", "--workspace", str(ws), "--view", "all", "--json")
    assert p_all.returncode == 0
    assert len(json.loads(p_all.stdout)["rows"][0]["measurements"]["solubility"]) == 2

    # 7. export-episode
    ep_out = ws / "episode.json"
    p = _run_ledger_cli(
        "export-episode",
        "--workspace",
        str(ws),
        "--out",
        str(ep_out),
        "--profile",
        "lead-smdd",
        "--task-id",
        "T42",
        "--status",
        "passed",
        "--passed",
        "true",
        "--deliverable",
        str(art_file),
        "--json",
    )
    assert p.returncode == 0, p.stderr
    ep_data = json.loads(ep_out.read_text(encoding="utf-8"))
    assert ep_data["schema"] == EPISODE_SCHEMA
    assert ep_data["passed"] is True
    assert ep_data["task_id"] == "T42"
    assert ep_data["cost"]["oracle_calls"] == 2


def test_measurement_biotemporal_optional_keys_and_roundtrip(tmp_path: Path) -> None:
    ledger = WorkspaceLedger(tmp_path / "ledger")
    cand = ledger.add_candidate("CCO", source="seed")
    legacy_keys = {
        "parent_id",
        "endpoint",
        "value",
        "evidence_class",
        "source",
        "recorded_utc",
        "metadata",
    }

    legacy = ledger.record_measurement(
        cand.parent_id, "mw", 100.0, "predicted_model", "model", metadata={"seed": 7}
    )
    assert set(legacy.to_dict().keys()) == legacy_keys

    premised = ledger.record_measurement(
        cand.parent_id,
        "mw",
        101.0,
        "measured_here",
        "calc",
        premise_scope={"forcefield": "ff1"},
        valid_from_utc="2020-01-01T00:00:00Z",
    )
    premised_dict = premised.to_dict()
    assert premised_dict["premise_scope"] == {"forcefield": "ff1"}
    assert premised_dict["valid_from_utc"] == "2020-01-01T00:00:00Z"
    assert premised_dict["record_id"] == premised.record_id
    assert "retired_utc" not in premised_dict
    assert "retired_reason" not in premised_dict
    assert "superseded_by" not in premised_dict
    assert set(premised_dict.keys()) == legacy_keys | {
        "premise_scope",
        "valid_from_utc",
        "record_id",
    }

    roundtrip = MeasurementRecord.from_dict(premised_dict)
    assert roundtrip.to_dict() == premised_dict
    assert roundtrip.record_id == premised.record_id

    explicit_id = derive_measurement_id(
        cand.parent_id, "hm", 2.0, "measured_here", "calc", "2021-01-01T00:00:00Z"
    )
    explicit = MeasurementRecord(
        parent_id=cand.parent_id,
        endpoint="hm",
        value=2.0,
        evidence_class="measured_here",
        source="calc",
        recorded_utc="2021-01-01T00:00:00Z",
        record_id=explicit_id,
    )
    explicit_dict = explicit.to_dict()
    assert explicit_dict["record_id"] == explicit_id
    assert "premise_scope" not in explicit_dict
    assert "valid_from_utc" not in explicit_dict

    retired = premised.with_retirement(
        retired_utc="2020-02-01T00:00:00Z", reason="bad forcefield", superseded_by="ff2"
    )
    retired_dict = retired.to_dict()
    assert retired_dict["retired_utc"] == "2020-02-01T00:00:00Z"
    assert retired_dict["retired_reason"] == "bad forcefield"
    assert retired_dict["superseded_by"] == "ff2"
    assert retired_dict["record_id"] == premised.record_id

    # Legacy rows without record_id are re-derived deterministically without leaking the key.
    recomputed = MeasurementRecord.from_dict(
        {
            "parent_id": cand.parent_id,
            "endpoint": "logp",
            "value": 1.5,
            "evidence_class": "predicted_model",
            "source": "model",
            "recorded_utc": "2022-01-01T00:00:00Z",
        }
    )
    assert recomputed.record_id.startswith("meas_")
    assert "record_id" not in recomputed.to_dict()


def test_retire_premise_soft_retirement_and_relied_cascade(tmp_path: Path) -> None:
    ledger = WorkspaceLedger(tmp_path / "ledger")
    cand = ledger.add_candidate("CCO", source="seed")
    m_ff1 = ledger.record_measurement(
        cand.parent_id,
        "mw",
        100.0,
        "measured_here",
        "calc",
        premise_scope={"forcefield": "ff1"},
    )
    m_ff2 = ledger.record_measurement(
        cand.parent_id,
        "mw",
        105.0,
        "measured_here",
        "calc",
        premise_scope={"forcefield": "ff2"},
    )

    h_relied = ledger.add_hypothesis("relied on ff1 mw", relied_on_ids=[m_ff1.record_id])
    h_used = ledger.add_hypothesis("cites ff1 mw but does not rely", used_ids=[m_ff1.record_id])
    h_chain = ledger.add_hypothesis("depends on relied hypothesis", relied_on_ids=[h_relied.hypothesis_id])
    h_unrelated = ledger.add_hypothesis("depends on ff2", relied_on_ids=[m_ff2.record_id])

    result = ledger.retire_premise(
        "forcefield", "ff1", reason="ff1 parameters invalid", superseded_by="ff2"
    )
    assert result["retired_count"] == 1
    assert result["retired_measurement_ids"] == [m_ff1.record_id]
    assert set(result["cascaded_hypothesis_ids"]) == {
        h_relied.hypothesis_id,
        h_chain.hypothesis_id,
    }

    active = ledger.list_measurements(parent_id=cand.parent_id, view="active")
    assert [r.value for r in active] == [105.0]
    filtered = ledger.list_measurements(
        view="active", premise_filter={"forcefield": "ff2"}
    )
    assert [r.value for r in filtered] == [105.0]
    assert ledger.list_measurements(view="active", premise_filter={"forcefield": "ff1"}) == []

    history = ledger.list_measurements(parent_id=cand.parent_id, view="all")
    retired_rows = [r for r in history if r.record_id == m_ff1.record_id]
    assert len(retired_rows) == 1
    assert retired_rows[0].retired_utc is not None
    assert retired_rows[0].retired_reason == "ff1 parameters invalid"
    assert retired_rows[0].superseded_by == "ff2"
    live_rows = [r for r in history if r.record_id == m_ff2.record_id]
    assert live_rows[0].retired_utc is None

    statuses = {h.hypothesis_id: h.status for h in ledger.list_hypotheses()}
    assert statuses[h_relied.hypothesis_id] == "superseded"
    assert statuses[h_chain.hypothesis_id] == "superseded"
    assert statuses[h_used.hypothesis_id] == "active"
    assert statuses[h_unrelated.hypothesis_id] == "active"

    retirements = ledger.list_retirements()
    assert len(retirements) == 1
    assert retirements[0].premise_key == "forcefield"
    assert retirements[0].premise_value == "ff1"
    assert retirements[0].retired_measurement_ids == [m_ff1.record_id]

    # Materialization is deterministic and does not create extra retirement events.
    first = ledger.list_measurements(parent_id=cand.parent_id, view="active")
    second = ledger.list_measurements(parent_id=cand.parent_id, view="active")
    assert [r.record_id for r in first] == [r.record_id for r in second]
    assert len(ledger.list_retirements()) == 1


def test_record_measurement_requires_vermem_provenance(tmp_path: Path) -> None:
    ledger = WorkspaceLedger(tmp_path / "ledger")
    cand = ledger.add_candidate("CCO", source="seed")

    with pytest.raises(ValueError, match="VERMEM_PROVENANCE_REQUIRED"):
        ledger.record_measurement(
            cand.parent_id, "logp", 1.2, "measured_here", "calc", require_provenance=True
        )
    assert ledger.list_measurements(parent_id=cand.parent_id, view="all") == []

    # Non-measured_here evidence does not need VerMem provenance.
    predicted = ledger.record_measurement(
        cand.parent_id, "logp", 1.2, "predicted_model", "model", require_provenance=True
    )
    assert predicted.value == 1.2

    artifact_file = tmp_path / "pose.sdf"
    artifact_file.write_text("pose\n", encoding="utf-8")
    artifact = ledger.attach_artifact(artifact_file, "sdf", "docking")

    with pytest.raises(ValueError, match="VERMEM_PROVENANCE_REQUIRED"):
        ledger.record_measurement(
            cand.parent_id,
            "logp",
            1.3,
            "measured_here",
            "calc",
            metadata={"artifact_sha256": "0" * 64},
            require_provenance=True,
        )

    via_artifact = ledger.record_measurement(
        cand.parent_id,
        "logp",
        1.3,
        "measured_here",
        "calc",
        metadata={"artifact_sha256": artifact.sha256},
        require_provenance=True,
    )
    assert via_artifact.value == 1.3

    via_evidence_alias = ledger.record_measurement(
        cand.parent_id,
        "logp",
        1.4,
        "measured_here",
        "calc",
        metadata={"evidence_sha256": artifact.sha256.upper()},
        require_provenance=True,
    )
    assert via_evidence_alias.value == 1.4


def test_hypothesis_lifecycle_falsify_cascade_and_used_only_survive(tmp_path: Path) -> None:
    ledger = WorkspaceLedger(tmp_path / "ledger")
    root = ledger.add_hypothesis("root claim", relied_on_ids=["meas_root"])
    child = ledger.add_hypothesis("child claim", relied_on_ids=[root.hypothesis_id])
    cited = ledger.add_hypothesis("cited claim", used_ids=[root.hypothesis_id])

    with pytest.raises(ValueError, match="already exists"):
        ledger.add_hypothesis("root claim", hypothesis_id=root.hypothesis_id)
    with pytest.raises(ValueError, match="Invalid hypothesis status"):
        ledger.list_hypotheses(status="bogus")
    with pytest.raises(ValueError, match="Unknown hypothesis_id"):
        ledger.falsify_hypothesis("hyp_missing", falsifying_evidence_ids=["meas_x"])

    result = ledger.falsify_hypothesis(
        root.hypothesis_id,
        falsifying_evidence_ids=["meas_bad"],
        reason="root disproved",
    )
    assert result["status"] == "falsified"
    assert result["cascaded_hypothesis_ids"] == [child.hypothesis_id]
    assert result["falsifying_evidence_ids"] == ["meas_bad"]

    assert ledger.get_hypothesis(root.hypothesis_id).status == "falsified"
    assert ledger.get_hypothesis(child.hypothesis_id).status == "gated"
    assert ledger.get_hypothesis(cited.hypothesis_id).status == "active"
    assert [h.hypothesis_id for h in ledger.list_hypotheses(status="falsified")] == [
        root.hypothesis_id
    ]
    assert len(ledger.list_hypotheses(include_history=True)) >= 4

    # Falsification can request supersession instead of gating downstream hypotheses.
    other_root = ledger.add_hypothesis("other root", relied_on_ids=["meas_other"])
    other_child = ledger.add_hypothesis(
        "other child", relied_on_ids=[other_root.hypothesis_id]
    )
    ledger.falsify_hypothesis(
        other_root.hypothesis_id,
        falsifying_evidence_ids=["meas_other_bad"],
        cascade_status="superseded",
    )
    assert ledger.get_hypothesis(other_child.hypothesis_id).status == "superseded"


def test_evaluation_contract_seal_integrity_and_overwrite(tmp_path: Path) -> None:
    ledger = WorkspaceLedger(tmp_path / "ledger")
    assert ledger.get_evaluation_contract() is None

    contract = {
        "primary_metric": "delta_g",
        "direction": "minimize",
        "threshold": -8.0,
        "frozen_features": ["mw", "logp"],
    }
    sealed = ledger.set_evaluation_contract(contract)
    assert sealed["schema"] == EVALUATION_CONTRACT_SCHEMA
    assert sealed["contract"] == contract
    assert sealed["contract_sha256"]

    loaded = ledger.get_evaluation_contract()
    assert loaded is not None
    assert loaded["contract"] == contract
    assert loaded["contract_sha256"] == sealed["contract_sha256"]

    with pytest.raises(ValueError, match="already sealed"):
        ledger.set_evaluation_contract({"primary_metric": "other"})

    overwritten = ledger.set_evaluation_contract(
        {"primary_metric": "delta_g", "threshold": -9.0}, overwrite=True
    )
    assert overwritten["overwritten"] is True
    assert overwritten["contract"]["threshold"] == -9.0

    tampered = json.loads(ledger.evaluation_contract_path.read_text(encoding="utf-8"))
    tampered["contract"]["threshold"] = -1.0
    ledger.evaluation_contract_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ledger.get_evaluation_contract()
