"""Test owner separation, one-use offline review and bounded runtime projection."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from md_harness.bridges import cli as bridge
from md_harness.bridges.review import SNAPSHOT, inspect_report, installed_review, provider
from md_harness.host import cli as host
from md_harness.host.installer import install_profile, verify_target_install
from md_harness.rsi import cli as rsi
from md_harness.rsi import select_acquisition_batch, transfer
from md_harness.verifier.unified_engine import load_contract_cards

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _packages(monkeypatch):
    for rel in ("prism", "molcat/src", "molorigin/src"):
        monkeypatch.syspath_prepend(str(ROOT / rel))


def audit(name, count=1):
    from molorigin.evidence_engine import audit_assay_evidence

    return audit_assay_evidence(
        name,
        [
            {"document_id": f"ref{i}", "assay_type": "binding", "standard_type": "Ki", "pchembl": 5}
            for i in range(count)
        ],
    )


def reviews(split, prefix, n=6):
    return [
        {
            "task_id": f"private-task-{prefix}-{i}",
            "review_id": f"private-case-{prefix}-{i}",
            "verified": True,
            "split": split,
            "needs_review": i < n,
            "report": audit(f"private-subject-{prefix}-{i}", 1 if i < n else 2),
        }
        for i in range(n + 1)
    ]


def test_generated_contracts_and_standalone_imports():
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/sync_pillar_contracts.py"), "--check"], check=True
    )
    for rel in ("molorigin/src/molorigin", "molcat/src/molcat", "prism/prism"):
        source = ROOT / rel / "evidence_contracts.py"
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                "import runpy,sys; m=runpy.run_path(sys.argv[1]); assert m['REVIEW_SKILLS']; "
                "assert 'md_harness' not in sys.modules",
                str(source),
            ],
            check=True,
        )
    cards = load_contract_cards()
    cards["prism_md"]["nodes"].clear()
    assert load_contract_cards()["prism_md"]["nodes"]


def test_real_reports_and_hard_checks():
    from molcat.screening_engine import score_and_route_library
    from prism.physics_readout import compile_prism_bridge_summary

    report = score_and_route_library([{"candidate_id": "x", "unidock_score": -1.0}])
    assert "uncalibrated" in inspect_report("molcat", report, development=True)["signals"]
    assert "signals" not in inspect_report("molcat", report)
    report["zone_counts"]["reject_cheap"] += 1
    with pytest.raises(ValueError, match="totals"):
        inspect_report("molcat", report)
    native = compile_prism_bridge_summary(
        md_readouts=[{"parent_id": "x", "converged": False}], control_gate={"passed_gate": False}
    )
    result = inspect_report("prism", native)
    assert result["needs_review"] and "control_failed" in result["required"]
    assert result["matched"] == []
    with pytest.raises(ValueError):
        inspect_report("molorigin", native)
    with pytest.raises(ValueError):
        provider("other.module")
    assert inspect_report(
        "molorigin",
        audit("x", 0)
        | {
            "ok": True,
            "schema": "molorigin-evidence-engine/1",
            "contexts": [],
            "independent_source_count": 0,
            "assay_context_conflict": False,
        },
    )["needs_review"]


@pytest.mark.parametrize("host_name", ["codex", "claude", "antigravity"])
def test_admit_pin_rollback_and_cleanup(tmp_path, host_name):
    bank, target = tmp_path / "offline.db", tmp_path / "workspace"
    proposal = transfer.propose(bank, "molorigin", reviews("dev", "dev", 3))
    assert transfer.snapshot(bank, "lead-e2e")["owners"]["molorigin"] is None
    assert proposal["skill"] == "single_source"
    admission = transfer.validate(bank, "molorigin", proposal["id"], reviews("validation", "first"))
    assert admission["action"] == "admit" and admission["gains"] == 6
    assert admission["p_value"] == 0.03125
    manifest = install_profile(host_name, "lead-e2e", target, transfer_bank=bank)
    assert "review-memory" in manifest["skills"]
    assert verify_target_install(target)["ok"]
    assert "md-bridge review" in (target / "AGENTS.md").read_text()
    raw = (target / SNAPSHOT).read_text()
    assert "private-" not in raw and "offline.db" not in raw and "verified" not in raw
    assert b"private-" not in bank.read_bytes()
    review = installed_review("molorigin", audit("current"), target)
    assert review["needs_review"] and review["matched"] == ["single_source"]
    assert len(json.dumps(review).encode()) <= 3072
    assert not installed_review("molorigin", audit("current", 2), target)["needs_review"]
    assert installed_review("molorigin", audit("x") | {"assay_context_conflict": True}, target)[
        "required"
    ]
    with pytest.raises(ValueError, match="already decided"):
        transfer.validate(bank, "molorigin", proposal["id"], reviews("validation", "other"))
    with pytest.raises(ValueError, match="admission ID"):
        transfer.rollback(bank, "molorigin", proposal["id"])
    transfer.rollback(bank, "molorigin", admission["id"])
    assert installed_review("molorigin", audit("current"), target) == review
    assert transfer.snapshot(bank, "lead-e2e")["owners"]["molorigin"] is None
    (target / SNAPSHOT).write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        installed_review("molorigin", audit("current"), target)
    install_profile(host_name, "lead-e2e", target)
    assert not (target / SNAPSHOT).exists()
    assert not installed_review("molorigin", audit("current"), target)["matched"]


def test_review_integrity_split_isolation_and_versioning(tmp_path, monkeypatch):
    bank = tmp_path / "review.db"
    dev = reviews("dev", "seed", 3)
    pending = transfer.propose(bank, "molorigin", dev)
    examples = reviews("validation", "valid")
    for field in ("report", "review_id", "task_id"):
        overlap = [*examples[:-1], examples[-1] | {field: dev[0][field]}]
        with pytest.raises(ValueError, match="overlapping"):
            transfer.validate(bank, "molorigin", pending["id"], overlap)
    with pytest.raises(ValueError, match="verified"):
        transfer.validate(bank, "molorigin", pending["id"], [examples[0] | {"verified": False}])
    with pytest.raises(ValueError, match="overlapping"):
        transfer.validate(bank, "molorigin", pending["id"], examples + [examples[0]])
    with monkeypatch.context() as mp:
        mp.setattr(transfer, "revision", lambda _: "changed")
        with pytest.raises(ValueError, match="changed"):
            transfer.validate(bank, "molorigin", pending["id"], examples)
    examples[0]["needs_review"] = False
    outcome = transfer.validate(bank, "molorigin", pending["id"], examples)
    assert outcome["action"] == "reject" and outcome["losses"] == 1
    pending = transfer.propose(bank, "molorigin", dev)
    with pytest.raises(ValueError, match="overlapping"):
        transfer.validate(bank, "molorigin", pending["id"], examples)
    outcome = transfer.validate(bank, "molorigin", pending["id"], reviews("validation", "tiny", 1))
    assert outcome["action"] == "defer" and outcome["active"] is None
    with sqlite3.connect(bank) as conn:
        conn.execute("UPDATE events SET payload='{}' WHERE seq=1")
    with pytest.raises(ValueError, match="integrity"):
        transfer.history(bank, "molorigin")


def test_cli_owner_scope_and_bad_install_preserves_workspace(tmp_path, monkeypatch, capsys):
    bank, target = tmp_path / "bank.db", tmp_path / "ws"
    path = tmp_path / "records.json"
    args = ["--owner", "molorigin", "--bank", str(bank), "--json"]
    path.write_text(json.dumps(reviews("dev", "dev")))
    assert rsi.main(["transfer", "propose", *args, "--reviews", str(path)]) == 0
    proposal = json.loads(capsys.readouterr().out)
    path.write_text(json.dumps(reviews("validation", "valid")))
    assert (
        rsi.main(["transfer", "validate", *args, "--reviews", str(path), "--id", proposal["id"]])
        == 0
    )
    decision = json.loads(capsys.readouterr().out)
    assert (
        host.main(
            [
                "init",
                "--host",
                "codex",
                "--target",
                str(target),
                "--profile",
                "sub-molorigin",
                "--transfer-bank",
                str(bank),
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert list(json.loads((target / SNAPSHOT).read_text())["owners"]) == ["molorigin"]
    with pytest.raises(ValueError, match="outside"):
        install_profile("codex", "lead-e2e", target, transfer_bank=target / "internal.db")
    assert verify_target_install(target)["ok"]
    monkeypatch.chdir(target)
    Path("native.json").write_text(json.dumps(audit("new")))
    with pytest.raises(ValueError, match="outside installed"):
        transfer.propose(target / "offline.db", "molorigin", reviews("dev", "local"))
    assert not (target / "offline.db").exists()
    child = target / "subfolder"
    child.mkdir()
    assert installed_review("molorigin", audit("new"), child)["matched"] == ["single_source"]
    assert bridge.main(["review", "molorigin", "native.json", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["matched"] == ["single_source"]
    assert bridge.main(["review", "prism", "native.json", "--json"]) == 1
    assert "scope" in json.loads(capsys.readouterr().out)["error"]
    monkeypatch.chdir(tmp_path)
    assert rsi.main(["transfer", "rollback", *args, "--id", decision["id"]]) == 0
    assert json.loads(capsys.readouterr().out)["action"] == "rollback"


@pytest.mark.parametrize(("budget", "batch_size"), [(0, 1), (1, 1), (5, 0)])
def test_exhaustion_is_terminal(budget, batch_size):
    result = select_acquisition_batch(
        [{"compound_id": "new"}],
        [{"compound_id": "used", "value": 1.0}],
        total_budget=budget,
        batch_size=batch_size,
    )
    assert result["phase"] == "exhausted" and not result["selected_batch"]


def test_feedback_is_bound_to_release_and_unwinds_dependencies(tmp_path):
    bank = tmp_path / "feedback.db"
    owner = "molorigin"
    first = transfer.propose(bank, owner, reviews("dev", "d1"))
    result = transfer.validate(bank, owner, first["id"], reviews("validation", "v1"))
    row = reviews("feedback", "actual")[0]
    old_receipt = inspect_report(owner, row["report"], result["active"])
    row.update(receipt={"ok": False, **old_receipt}, needs_review=False)

    def second_set(split):
        entries = reviews(split, "second" + split)
        for index, item in enumerate(entries):
            item["report"] = audit(f"second-{split}-{index}", 2)
            if item["needs_review"]:
                item["report"]["contexts"] = []
        return entries

    proposal = transfer.propose(bank, owner, second_set("dev"))
    second = transfer.validate(bank, owner, proposal["id"], second_set("validation"))
    assert second["active"]["enabled"] == ["context_missing", "single_source"]
    with pytest.raises(ValueError, match="original matching"):
        transfer.feedback(bank, owner, [row])
    row["receipt"] = {"ok": False, **inspect_report(owner, row["report"], second["active"])}
    event = transfer.feedback(bank, owner, [row])
    assert event["action"] == "auto_rollback"
    assert event["reverted"] == [second["id"], result["id"]]
    assert event["regressions"] == ["single_source"]
    assert transfer.snapshot(bank, "lead-e2e")["owners"][owner] is None


def test_negative_control_cannot_remove_required_findings(tmp_path):
    bank = tmp_path / "feedback.db"
    owner = "molorigin"
    first = transfer.propose(bank, owner, reviews("dev", "a"))
    result = transfer.validate(bank, owner, first["id"], reviews("validation", "b"))
    row = reviews("feedback", "independent")[0]
    row["report"]["assay_context_conflict"] = True
    row["needs_review"] = False
    row["receipt"] = {"ok": False, **inspect_report(owner, row["report"], result["active"])}
    outcome = transfer.feedback(bank, owner, [row])
    assert outcome["action"] == "retain" and outcome["active"] == result["active"]


def test_malformed_projection_does_not_clear_protocol_checks():
    from md_harness.verifier.unified_engine import EvidenceAtom, evaluate_contract_card

    for bad in ("unparseable", -1, 0.4, True):
        atom = EvidenceAtom(
            "x", "prism_fep", metrics={"topology_l0_audit": {"dummy_bridge_count": bad}}
        )
        result = evaluate_contract_card(atom, load_contract_cards())
        assert result["is_protocol_quarantine"]
        assert result["failed_nodes"] == ["INVALID_PROJECTED_METRIC"]


def test_accumulate_distinct_tasks_and_only_request_review_on_pair(tmp_path):
    owner, bank = "molorigin", tmp_path / "bank.db"

    def examples(split, n):
        batch = reviews(split, split, n)
        for row in batch[:-1]:
            row["report"]["contexts"] = []
        # Each signal separately also occurs in a clean report.
        batch[-1]["report"]["contexts"] = []
        batch.append(reviews(split, "control-" + split)[0] | {"needs_review": False})
        return batch

    dev = examples("dev", 3)
    first = transfer.propose(bank, owner, dev[:2])
    assert first["action"] == "accumulate" and first["skill"] is None
    repeat = transfer.propose(bank, owner, dev[:2])
    assert repeat["cases"] == []
    with pytest.raises(ValueError, match="changed identity"):
        transfer.propose(bank, owner, [dev[0] | {"needs_review": False}])
    pending = transfer.propose(bank, owner, dev[2:])
    pair = "context_missing&single_source"
    assert pending["skill"] == pair and pending["support"] == 3
    blind = examples("validation", 6)
    result = transfer.validate(bank, owner, pending["id"], blind)
    assert result["action"] == "admit" and "cases" not in result
    assert result["active"]["enabled"] == [pair]
    for row in blind:
        receipt = inspect_report(owner, row["report"], result["active"])
        assert receipt["needs_review"] == row["needs_review"]
        if row["needs_review"]:
            assert receipt["matched"] == [pair]
            assert sorted(receipt["details"]) == pair.split("&")
            assert "private-" not in json.dumps(receipt)
        else:
            assert "details" not in receipt


def test_verified_false_alarm_prevents_relearning_same_rule(tmp_path):
    owner, bank = "molorigin", tmp_path / "bank.db"
    pending = transfer.propose(bank, owner, reviews("dev", "initial"))
    first = transfer.validate(bank, owner, pending["id"], reviews("validation", "v1"))
    row = reviews("feedback", "fresh")[0]
    row.update(needs_review=False, receipt=inspect_report(owner, row["report"], first["active"]))
    event = transfer.feedback(bank, owner, [row])
    assert event["regressions"] == ["single_source"] and event["active"] is None
    assert transfer.propose(bank, owner, reviews("dev", "more"))["action"] == "accumulate"


def test_one_install_three_native_receipts_and_owner_scoped_feedback(tmp_path, monkeypatch, capsys):
    from molcat.screening_engine import score_and_route_library
    from molorigin.evidence_engine import audit_assay_evidence
    from prism.physics_readout import compile_prism_bridge_summary

    from md_harness.ledger.store import WorkspaceLedger

    def native(owner, name, flagged):
        if owner == "molorigin":
            record = {"document_id": "ref", "assay_type": "binding", "pchembl": 5}
            return audit_assay_evidence(name, [record] * (2 if flagged else 1))
        if owner == "molcat":
            candidate = {"candidate_id": name, "unidock_score": 0.0}
            if not flagged:
                candidate["gnina_cnn_affinity"] = 0.0
            return score_and_route_library([candidate])
        return compile_prism_bridge_summary(
            [{"parent_id": name, "converged": True}],
            control_gate={"passed_gate": True} if flagged else None,
        )

    def batch(owner, split):
        rows = reviews(split, split)
        for row in rows:
            row["report"] = native(owner, row["task_id"], row["needs_review"])
        return rows

    expected = {
        "molorigin": "repeated_readout",
        "molcat": "partial_coverage",
        "prism": "control_evidence_incomplete",
    }
    bank, target = tmp_path / "offline.db", tmp_path / "workspace"
    for owner, skill in expected.items():
        pending = transfer.propose(bank, owner, batch(owner, "dev"))
        assert pending["skill"] == skill
        event = transfer.validate(bank, owner, pending["id"], batch(owner, "validation"))
        assert event["action"] == "admit"

    install_profile("codex", "lead-e2e", target, transfer_bank=bank)
    monkeypatch.chdir(target)
    receipts = {}
    for owner, skill in expected.items():
        path = Path(f"{owner}.json")
        path.write_text(json.dumps(native(owner, "private-current", True)))
        assert bridge.main(["review", owner, str(path), "--ledger-dir", "ledger"]) == 1
        receipt = json.loads(capsys.readouterr().out)
        assert receipt["matched"] == [skill] and list(receipt["details"]) == [skill]
        assert "private-" not in json.dumps(receipt)
        receipts[owner] = receipt
    ledger = WorkspaceLedger("ledger")
    assert [e.payload for e in ledger.list_events(kind="pillar_review")] == list(receipts.values())
    Path("shortlist.tsv").write_text("parent_id\tsmiles\nprivate-current\tCCO\n")
    assert (
        bridge.main(
            [
                "cat-to-origin",
                "shortlist.tsv",
                "--review-report",
                "molcat.json",
                "--ledger-dir",
                "ledger",
                "--output",
                "out.json",
            ]
        )
        == 0
    )
    handoff = json.loads(capsys.readouterr().out)
    assert handoff == json.loads(Path("out.json").read_text())
    assert handoff["ok"] and handoff["review"] == receipts["molcat"]
    assert handoff["review"]["needs_review"]
    # The regular campaign path uses these same snapshots and feedback receipts.
    args = ["run-campaign", "--output-dir", "campaign"]
    for owner in expected:
        args.extend(["--review-report", f"{owner}.json"])
    assert bridge.main([*args, "--review-report", "molcat.json"]) == 0
    campaign = json.loads(capsys.readouterr().out)
    assert campaign["ok"] and campaign["needs_review"]
    assert campaign["reviews"] == list(receipts.values())
    delivered = json.loads(Path(campaign["deliverable_path"]).read_text())
    assert delivered["reviews"] == campaign["reviews"]
    recorded = WorkspaceLedger(campaign["ledger_dir"]).list_events(kind="pillar_review")
    assert [e.payload for e in recorded] == campaign["reviews"]
    assert "private-" not in json.dumps(delivered["reviews"])
    correction = reviews("feedback", "correction")[0] | {
        "receipt": recorded[1].payload,
        "report": json.loads(Path("molcat.json").read_text()),
        "needs_review": False,
    }
    monkeypatch.chdir(tmp_path)
    assert transfer.feedback(bank, "molcat", [correction])["action"] == "auto_rollback"
    active = transfer.snapshot(bank, "lead-e2e")["owners"]
    assert active["molcat"] is None and active["molorigin"] and active["prism"]


def test_campaign_honors_automatic_summary_review_before_handoff(tmp_path, monkeypatch):
    from md_harness.bridges.campaign import run_dmta_campaign
    from md_harness.evo.physics_rsi import collect_physics_feedback_bundle
    from md_harness.ledger.store import WorkspaceLedger

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "summary.json"
    bad = {
        "schema": "md-prism-summary/1",
        "records": [{"parent_id": "a", "metadata": {"converged": False}}],
    }
    path.write_text(json.dumps(bad))
    result = run_dmta_campaign(
        output_dir="out", origin_bundle_dir="missing", prism_summary_paths=[path]
    )
    assert not result["ok"] and result["errors"][0]["code"] == "REVIEW_REQUIRED"
    assert result["reviews"][0]["required"] == ["failed_converged"]
    assert not Path("out/stage1_origin_to_cat.json").exists()
    assert not Path("out/campaign_deliverable.json").exists()
    assert not WorkspaceLedger(result["ledger_dir"]).list_measurements(view="all")
    bundle = collect_physics_feedback_bundle(campaign_paths=["out"])
    assert bundle["campaign_ids"] == [result["campaign_id"]]
    assert not bundle["admitted_candidates"]
    (item,) = bundle["rejected_l0_candidates"]
    assert item["candidate_id"] == "a" and not item["prism_measured"]
    assert "REVIEW_REQUIRED:failed_converged" in item["l0_rejection_reasons"]
    path.write_text('{"schema":"unregistered"}')
    result = run_dmta_campaign(output_dir="empty", review_reports=[path])
    assert result["errors"][0]["code"] == "INVALID_REVIEW_INPUT"
    assert not Path("empty").exists()


def test_campaign_honors_output_workspace_and_protects_inputs(tmp_path):
    from md_harness.bridges.campaign import run_dmta_campaign
    from md_harness.verifier.critic import audit_deliverable_evidence

    bank = tmp_path / "bank.db"
    target = tmp_path / "ws"
    proposal = transfer.propose(bank, "molorigin", reviews("dev", "seed"))
    transfer.validate(bank, "molorigin", proposal["id"], reviews("validation", "check"))
    install_profile("codex", "lead-e2e", target, transfer_bank=bank)
    report = target / "report.json"
    report.write_text(json.dumps(audit("current")))
    output = target / "report-out"
    result = run_dmta_campaign(output_dir=output, review_reports=[report])
    assert result["reviews"][0]["matched"] == ["single_source"]
    existing = output / "campaign_deliverable.json"
    old = existing.read_bytes()
    result = run_dmta_campaign(output_dir=output, review_reports=[existing])
    assert not result["ok"] and "overwrite" in result["errors"][0]["message"]
    assert old == existing.read_bytes()
    payload = json.loads(old)
    copy = output / "copy.json"
    copy.write_bytes(old)
    assert audit_deliverable_evidence(copy, workspace=output)["passed"]
    copy.write_text(json.dumps(payload | {"needs_review": False}))
    assert not audit_deliverable_evidence(copy, workspace=output)["passed"]
    payload["reviews"][0]["matched"] = []
    copy.write_text(json.dumps(payload))
    assert not audit_deliverable_evidence(copy, workspace=output)["passed"]


def test_summary_substitution_is_detected_before_ledger_commit(tmp_path):
    from md_harness.bridges.prism_to_cat import build_prism_to_cat_handoff
    from md_harness.bridges.review import review_inputs

    path = (tmp_path / "summary.json").resolve()
    path.write_text(json.dumps({"schema": "md-prism-summary/1", "records": [{"converged": True}]}))
    receipts, fingerprints, rejected = review_inputs([path], [path], tmp_path)
    assert len(receipts) == 1 and not rejected
    path.write_text("[]")
    result = build_prism_to_cat_handoff(
        summary_paths=[path], expected_summary_hashes=fingerprints, ledger_dir=tmp_path / "ledger"
    )
    assert not result["ok"] and result["errors"][0]["code"] == "SUMMARY_CHANGED"
    assert result["ledger_commit"] is None


def test_summary_change_stops_followup_stages(tmp_path, monkeypatch):
    from md_harness.bridges import campaign

    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"schema": "md-prism-summary/1", "records": [{"converged": True}]}))
    original = campaign.review_inputs

    def replace_after_review(*args):
        result = original(*args)
        path.write_text("[]")
        return result

    monkeypatch.setattr(campaign, "review_inputs", replace_after_review)
    out = tmp_path / "out"
    result = campaign.run_dmta_campaign(
        output_dir=out, prism_summary_paths=[path], round2_candidates=["unused"]
    )
    assert not result["ok"] and result["errors"][0]["code"] == "STAGE3_FAILED"
    assert not (out / "stage4_cat_to_prism_round2.json").exists()
    assert not (out / "campaign_deliverable.json").exists()


def test_native_failures_stop_handoff_before_side_effects(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path = Path("audit.json")
    path.write_text(json.dumps(audit("x") | {"assay_context_conflict": True}))
    args = ["origin-to-cat", "absent", "--review-report", str(path), "--library-tsv", "out.tsv"]
    assert bridge.main(args) == 1
    assert json.loads(capsys.readouterr().out)["review"]["required"] == ["context_conflict"]
    assert not Path("out.tsv").exists()
    path.write_text("{}")
    assert bridge.main(args) == 1
    assert "MolOrigin" in json.loads(capsys.readouterr().out)["error"]
    assert not Path("out.tsv").exists()


def test_adjudicated_miss_can_contribute_to_next_release(tmp_path):
    owner, bank = "molorigin", tmp_path / "bank.db"
    first = transfer.propose(bank, owner, reviews("dev", "seed"))
    decision = transfer.validate(bank, owner, first["id"], reviews("validation", "blind"))
    row = reviews("feedback", "miss")[0]
    row["report"] = audit("miss", 2) | {"contexts": []}
    row["receipt"] = inspect_report(owner, row["report"], decision["active"])
    assert row["receipt"]["ok"] and row["needs_review"]
    event = transfer.feedback(bank, owner, [row])
    assert event["action"] == "retain" and event["cases"] == [[["context_missing"], True, 1]]
    additional = reviews("dev", "followup", 2)
    for i, entry in enumerate(additional[:2]):
        entry["report"] = audit(f"more-{i}", 2) | {"contexts": []}
    candidate = transfer.propose(bank, owner, additional)
    assert candidate["skill"] == "context_missing" and candidate["support"] == 3
    assert candidate["active"] == decision["active"]


def test_review_input_is_preserved_if_output_path_collides(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path = Path("report.json")
    original = json.dumps(audit("example"))
    path.write_text(original)
    assert (
        bridge.main(["origin-to-cat", ".", "--review-report", str(path), "--output", str(path)])
        == 1
    )
    assert "overwrite" in json.loads(capsys.readouterr().out)["error"]
    assert path.read_text() == original


def test_native_context_vocabulary_is_frozen_and_shared():
    from molorigin.evidence_engine import audit_assay_evidence

    from md_harness.verifier.critic import assay_context, publication_id

    for name, labels in load_contract_cards()["molorigin"]["assay_contexts"].items():
        for label in labels:
            row = {"assay_context": label, "assay_type": "other", "document_id": "x", "pchembl": 5}
            assert assay_context(row) == name
            assert audit_assay_evidence("x", [row])["contexts"] == [name]
    assert publication_id({"pubmed_id": 45}) == publication_id({"pmid": "PMID: 45"})
    assert publication_id({"doi": "https://doi.org/10.1/X"}) == publication_id(
        {"doi": "doi:10.1/x"}
    )
    assert assay_context({"assay_type": "uncharacterized ratio"}) != "in_vivo"
    unknown = audit_assay_evidence("x", [{"pchembl": 5, "standard_type": "IC50", "pmid": 45}])
    assert unknown["missing_context_count"] == 1


def test_missing_units_and_statistical_p_values_do_not_become_concentrations():
    from md_harness.bridges.origin_to_cat import challenge_literature_consensus

    rows = [{"compound_id": "x", "ic50_nm": 1}]
    for other in ({"value": 100}, {"p_value": 0.05}, {"value": 100, "unit": "unknown"}):
        assert challenge_literature_consensus([*rows, {"compound_id": "x", **other}])["ok"]
    rows.append({"compound_id": "x", "value": 100, "unit": "nM"})
    assert challenge_literature_consensus(rows)["conflict_codes"] == ["POTENCY_SPREAD_CONFLICT"]
