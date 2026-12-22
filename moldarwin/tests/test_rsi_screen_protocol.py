"""Paired admission over small synthetic frozen screens, without a live ranker."""

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from md_harness.bridges import screen
from md_harness.ledger.models import canonical_json_bytes, sha256_bytes, sha256_file
from md_harness.rsi import cli, lineage, ratchet
from md_harness.rsi import screen as grading
from md_harness.rsi.episode import load_episode, load_episodes, parse_episode_dict
from md_harness.rsi.screen import PANEL_SCHEMA, grade_screen

REGISTRATION = {"split": "held_out", "split_sha256": "a" * 64, "budget_sha256": "b" * 64}
REVIEW = {"proposal_id": "proposal", "track": "conditional_skill", "claims_verified": True}


@pytest.fixture(autouse=True)
def small_pool(monkeypatch):
    monkeypatch.setattr(screen, "MIN_PARENTS", 20)


@pytest.fixture
def no_mcnemar(monkeypatch):
    def unexpected(**kwargs):
        pytest.fail(f"Invalid screen comparison reached McNemar: {kwargs}")

    monkeypatch.setattr(ratchet, "exact_mcnemar_pvalue", unexpected)


def _grade(root, hits, task="task", *, registered=True, swap_lab=False, lab_count=20,
           pool_id=None, parent_count=100, preregistered=True, series_count=5, **changes):
    root.mkdir(parents=True)
    ids = [f"{pool_id or task}-{i}" for i in range(parent_count)]
    sources = {pid: ["lab" if i < lab_count else "library"] for i, pid in enumerate(ids)}
    sources[ids[-1]], sources[ids[-2]] = ["prism:one"], ["prism:two"]
    if swap_lab:
        sources[ids[3]], sources[ids[25]] = ["library"], ["lab"]
    panel = root / "panel.json"
    private = {
        "schema": PANEL_SCHEMA, "sources": sources, "parent_count": len(ids),
        "pool_sha256": sha256_bytes(canonical_json_bytes(ids)),
        "top_percent": 20, "min_lab_recall_percent": 50, "seed": 0,
        **(REGISTRATION if registered else {}), **changes,
    }
    pct = private["top_percent"]
    k = private["top_k"] = screen.rank_cutoff(len(ids), pct)
    if registered and preregistered:
        private["inputs"] = {"lab": "1" * 64, "generation:0": "2" * 64}
        design = private["preregistration"] = {
            "schema": grading.PREREGISTRATION_SCHEMA,
            **grading._policy(private["seed"], pct, private["min_lab_recall_percent"]),
            **{key: private[key] for key in REGISTRATION},
            "lab_sha256": private["inputs"]["lab"], "library_sha256": None,
            "lab_membership_sha256": grading.lab_membership_sha256(sources),
            "lab_series_count": series_count, "approved_requests": ["3" * 64],
            "registered_at": "2020-01-01T00:00:00+00:00",
        }
        private["preregistration_sha256"] = sha256_bytes(canonical_json_bytes(design) + b"\n")
        private["descriptor_baseline"] = {
            "ranking": "heavy_atom_count_desc_then_parent_id",
            "recall_by_top_percent": {str(p): 0.0 for p in {1, 5, 10, 20, pct}},
        }
    panel.write_bytes(canonical_json_bytes(private))

    order = ids[:hits] + ids[lab_count:] + ids[hits:lab_count]
    trace = root / "funnel_trace.jsonl"
    shortlist = root / screen.SHORTLIST_NAME
    with trace.open("wb") as stream, shortlist.open("w") as table:
        table.write("rank,parent_id,smiles\n")
        for rank, pid in enumerate(order, 1):
            row = {
                "schema": screen.TRACE_SCHEMA, "entity_id": pid, "stage": "final",
                "tool_used": "fixture", "reason": "rank", "top_percent": pct,
                "routing_zone": "accept_high_conf", "score_kcal": rank, "rank": rank,
                "decision": "selected" if rank <= k else "outside_top_k",
            }
            if rank <= k:
                row["smiles"] = f"s{pid}"
                table.write(f"{rank},{pid},s{pid}\n")
            stream.write(canonical_json_bytes(row) + b"\n")
    receipt = {
        "ok": True, "schema": "md-frozen-screen/1", "grading": "pending",
        "parent_count": len(ids), "top_percent": pct, "top_k": k,
        "counts": {"selected": k, "outside_top_k": len(ids) - k},
        "sha256": {"pool": private["pool_sha256"], "trace": sha256_file(trace),
                   "shortlist": sha256_file(shortlist)},
    }
    (root / "receipt.json").write_bytes(canonical_json_bytes(receipt))
    review = root / "review"
    result = grade_screen(
        panel=panel, panel_sha256=sha256_file(panel), screen_dir=root,
        trace_sha256=sha256_file(trace), task_id=task, output_dir=review,
    )
    episode = load_episode(review / "episode.json")
    assert episode.screen_grade == result
    assert episode.grade_receipt_sha256 == sha256_file(review / "grade_receipt.json")
    assert episode.screen_grade["graded_trace_sha256"] == sha256_file(episode.trace_path)
    return episode


def _evidence(base, cand):
    return [f"baseline:{base.grade_receipt_sha256}", f"candidate:{cand.grade_receipt_sha256}"]


def _cli_pairs(tmp_path, pairs):
    args = ["--proposal-id", "proposal", "--track", "conditional_skill", "--claims-verified",
            "--require-significance"]
    for role, episodes in zip(("baseline", "candidate"), zip(*pairs, strict=True), strict=True):
        path = tmp_path / f"{role}.jsonl"
        path.write_text("".join(json.dumps(ep.to_dict()) + "\n" for ep in episodes))
        assert [ep.to_dict() for ep in load_episodes([path])] == [ep.to_dict() for ep in episodes]
        args.extend([f"--{role}", str(path)])
        for ep in episodes:
            args.extend(["--evidence", f"{role}:{ep.grade_receipt_sha256}"])
    return args


def test_threshold_replay_rejected_before_statistics(tmp_path, capsys, no_mcnemar):
    pairs = []
    for i in range(6):
        base = _grade(tmp_path / f"b{i}", 10, str(i), min_lab_recall_percent=75)
        cand = _grade(tmp_path / f"c{i}", 10, str(i), min_lab_recall_percent=50)
        assert base.deliverable_sha256 == cand.deliverable_sha256
        assert not base.passed and cand.passed
        pairs.append((base, cand))
    args = _cli_pairs(tmp_path, pairs)
    assert cli.main(["check-ratchet", *args, "--json"]) == 0
    decision = json.loads(capsys.readouterr().out)
    assert decision["decision"] == "reject" and not decision["claims_verified"]
    comp = decision["comparison"]
    assert len(comp["pairing_errors"]) == 6
    assert all("min_lab_recall_percent" in error for error in comp["pairing_errors"])
    assert comp["gain"] == comp["n_common"] == 0 and comp["mcnemar_p_value"] is None
    assert cli.main(["check-ratchet", *args]) == 0
    assert "mcnemar_p=not_run" in capsys.readouterr().out
    assert cli.main(["record-decision", *args, "--reviewer", "reviewer", "--json",
                     "--log", str(tmp_path / "log"), "--casebook", str(tmp_path / "cases")]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["record"]["comparison"] == comp
    assert output["casebook_record"]["observed_delta"]["mcnemar_p_value"] is None


def test_real_gain_records_role_bound_receipts_and_continuous_recall(tmp_path, capsys):
    pairs = [(_grade(tmp_path / f"b{i}", 5, str(i)), _grade(tmp_path / f"c{i}", 10, str(i)))
             for i in range(6)]
    args = _cli_pairs(tmp_path, pairs)
    log = tmp_path / "decisions.jsonl"
    assert cli.main(["record-decision", *args, "--reviewer", "test", "--signing-key", "key",
                     "--log", str(log), "--json"]) == 0
    record = json.loads(capsys.readouterr().out)["record"]
    assert ratchet.verify_decision_log(log, signing_key="key")["ok"]
    assert record["decision"] == "admit"
    comp = record["comparison"]
    assert comp["gain"] == 6 and comp["mcnemar_p_value"] == 0.03125
    assert comp["mean_lab_recall_delta"] == 0.25
    pair = comp["screen_pairs"]["0"]
    base, cand = pairs[0]
    assert pair["protocol_sha256"] == base.screen_grade["protocol_sha256"]
    assert pair["protocol"]["lab_membership_sha256"] == sha256_bytes(
        canonical_json_bytes(sorted(f"0-{i}" for i in range(20)))
    )
    assert pair["baseline"]["grade_receipt_sha256"] == base.grade_receipt_sha256
    assert pair["candidate"]["grade_receipt_sha256"] == cand.grade_receipt_sha256
    assert pair["baseline"]["lab_recall"] == 0.25 and pair["candidate"]["lab_recall"] == 0.5
    assert pair["recall_delta_by_top_percent"] == {"1": 0, "5": 0, "10": 0.25, "20": 0.25}


@pytest.mark.parametrize(("changes", "field"), [
    ({"seed": 42}, "panel_sha256"), ({"pool_sha256": "d" * 64}, "pool_sha256"),
    ({"swap_lab": True}, "lab_membership_sha256"), ({"top_percent": 15}, "top_k"),
    ({"split_sha256": "e" * 64}, "split_sha256"), ({"budget_sha256": "c" * 64}, "budget_sha256"),
    ({"split": "dev"}, "SCREEN_SPLIT_MISMATCH"), ({"registered": False}, "SCREEN_PROTOCOL_MISSING"),
])
def test_one_bad_pair_invalidates_entire_comparison(tmp_path, no_mcnemar, changes, field):
    base = _grade(tmp_path / "b", 5)
    cand = _grade(tmp_path / "c", 10, **changes)
    valid = _grade(tmp_path / "valid", 5, "other")
    comp = ratchet.compare_paired_episodes([base, valid], [valid, cand])
    assert field in comp.pairing_errors[0]
    assert not comp.common_task_ids and comp.mcnemar_p_value is None


def test_missing_mixed_duplicate_and_tampered_episodes_fail_closed(tmp_path, no_mcnemar):
    base = _grade(tmp_path / "b", 5)
    cand = _grade(tmp_path / "c", 10)
    old = replace(cand, screen_grade=None, grade_receipt_sha256=None)
    generic = replace(old, episode_id="another", trace_path="trace.jsonl")
    assert old.is_screen and not generic.is_screen
    for left, right in [
        ([old], [old]), ([base], [generic]), ([generic], [cand]), ([base], []),
        ([base, generic], [generic]), ([base], [replace(cand, passed=False)]),
        ([base], [replace(cand, deliverable_sha256=base.deliverable_sha256)]),
        ([base], [replace(cand, grade_receipt_sha256=base.grade_receipt_sha256)]),
        ([replace(base, task_id="other")], [replace(cand, task_id="other")]),
    ]:
        decision = ratchet.evaluate_ratchet(left, right, **REVIEW, verification_evidence=["checked"])
        assert decision.decision == "reject" and decision.comparison.pairing_errors
    for field, value in [("lab_recall", 0.75), ("lab_hits", True), ("protocol_sha256", "f" * 64)]:
        grade = {**cand.screen_grade, field: value}
        updated = replace(cand, screen_grade=grade,
                          grade_receipt_sha256=sha256_bytes(canonical_json_bytes(grade) + b"\n"))
        assert ratchet.compare_paired_episodes([base], [updated]).pairing_errors


def test_review_must_identify_both_sides(tmp_path, no_mcnemar):
    base = _grade(tmp_path / "b", 5)
    cand = _grade(tmp_path / "c", 10)
    for refs in [["checked"], _evidence(cand, base), _evidence(base, cand)[:1]]:
        decision = ratchet.evaluate_ratchet([base], [cand], **REVIEW, verification_evidence=refs)
        assert decision.decision == "reject" and not decision.claims_verified
        assert "SCREEN_EVIDENCE_MISMATCH" in decision.reasons[0]


def test_regrading_same_trace_pair_under_new_names_is_not_replication(tmp_path, no_mcnemar):
    base = [_grade(tmp_path / f"b{i}", 5, str(i), pool_id="same") for i in range(2)]
    cand = [_grade(tmp_path / f"c{i}", 10, str(i), pool_id="same") for i in range(2)]
    comp = ratchet.compare_paired_episodes(base, cand)
    assert "REPLAYED_SCREEN_PAIR" in comp.pairing_errors[0]


def test_exact_cancellation_of_recall_deltas_with_different_lab_sizes(tmp_path):
    base, cand, refs = [], [], []
    for i, (n, before, after) in enumerate([(40, 4, 0), (20, 4, 0), (40, 0, 12)]):
        base.append(_grade(tmp_path / f"b{i}", before, str(i), lab_count=n))
        cand.append(_grade(tmp_path / f"c{i}", after, str(i), lab_count=n))
        refs.extend(_evidence(base[-1], cand[-1]))
    decision = ratchet.evaluate_ratchet(base, cand, **REVIEW, verification_evidence=refs)
    assert decision.comparison.mean_lab_recall_delta == 0
    assert decision.decision == "defer"


def test_lower_recall_cannot_hide_in_two_passes(tmp_path):
    base = _grade(tmp_path / "b", 20)
    cand = _grade(tmp_path / "c", 10)
    decision = ratchet.evaluate_ratchet([base], [cand], **REVIEW,
                                        verification_evidence=_evidence(base, cand))
    assert decision.comparison.both_pass == 1
    assert decision.comparison.mean_lab_recall_delta == -0.5
    assert decision.decision == "reject" and "HELD_OUT_RECALL_REGRESSION" in decision.reasons[0]


def test_dev_grades_only_valid_as_dev_and_generic_e2e_unchanged(tmp_path):
    dev = _grade(tmp_path / "dev", 10, split="dev")
    assert ratchet.compare_paired_episodes([dev], [dev]).pairing_errors
    raw = {
        "schema": "md-episode/1", "episode_id": "e2e", "task_id": "generic", "status": "completed",
        "harness_version": "1", "profile": "lead-e2e", "passed": False, "cost": {},
        "deliverable_sha256": None, "failures": [], "trace_path": "trace.jsonl",
    }
    base = parse_episode_dict(raw)
    assert base.to_dict() == raw
    decision = ratchet.evaluate_ratchet([base], [replace(base, passed=True)], **REVIEW,
                                        dev_baseline=[dev], dev_candidate=[dev],
                                        verification_evidence=["checked"])
    assert decision.decision == "admit" and decision.dev_comparison.both_pass == 1
    assert "screen_pairs" not in decision.comparison.to_dict()


def test_lineage_and_diagnosis_do_not_bypass_pair_validation(tmp_path, monkeypatch, no_mcnemar):
    base = _grade(tmp_path / "b", 5)
    cand = _grade(tmp_path / "c", 10, registered=False)
    report = lineage.diagnose_pack_episodes([cand], baseline_episodes=[base])
    paired = report["packs"][0]["paired"]
    assert not paired["wins"] and paired["pairing_errors"]
    monkeypatch.setattr(lineage, "append_lineage_generation", lambda pack, **kw: kw)
    record = lineage.record_pack_generation(
        "pack-ligand-sar", generation="one", diagnosis="test", mutations={},
        baseline_episodes=[base], candidate_episodes=[cand], explicit_verdict="ADMIT",
        claims_verified=True, verification_evidence=["checked"],
    )["record"]
    assert record["verdict"] == "REJECT" and record["metrics"]["mcnemar_p"] is None


def test_generation_casebook_keeps_evidence_rejection(tmp_path, monkeypatch, capsys, no_mcnemar):
    base = _grade(tmp_path / "b", 5)
    cand = _grade(tmp_path / "c", 10)
    monkeypatch.setattr(
        lineage, "append_lineage_generation",
        lambda pack, **kw: {**kw, "pack_id": pack, "record_hash": "d" * 64},
    )
    assert cli.main([
        "record-generation", "--pack", "pack-ligand-sar", "--generation", "one",
        "--diagnosis", "test", "--claims-verified", "--evidence", "unbound",
        "--baseline", base.source_path, "--candidate", cand.source_path,
        "--casebook", str(tmp_path / "casebook.jsonl"), "--json",
    ]) == 0
    case = json.loads(capsys.readouterr().out)["casebook_record"]
    assert case["verdict"] == "REJECT"
    assert case["observed_delta"]["mcnemar_p_value"] is None
    assert case["observed_delta"]["gain"] == 0


def test_incomplete_registration_rejected_before_reading_inputs(tmp_path, capsys):
    assert cli.main(["prepare-screen", "--lab", "absent", "--generation-manifest", "absent",
                     "--output-dir", str(tmp_path / "panel"), "--split", "held_out",
                     "--split-sha256", "a" * 64, "--json"]) == 1
    assert "--budget-sha256" in json.loads(capsys.readouterr().out)["error"]
    assert not (tmp_path / "panel").exists()


def test_curator_and_grader_agree_on_registered_protocol(tmp_path, capsys, monkeypatch):
    def parent(raw_smiles=None, raw_molblock=None):
        pid = raw_smiles or raw_molblock
        return SimpleNamespace(parent_id=pid, parent_smiles=f"s{pid}")

    monkeypatch.setitem(sys.modules, "molcat.chemistry.identity", SimpleNamespace(
        StandardizationFailure=ValueError, standardize_parent=parent,
    ))
    monkeypatch.setitem(sys.modules, "prism.generation.registry", SimpleNamespace(
        model_ids=lambda: ["one", "two"],
    ))
    accepted = []
    for i, model in enumerate(("one", "two"), 18):
        path = tmp_path / model
        path.write_text(f"task-{i}")
        accepted.append({"model": model, "path": str(path), "sha256": sha256_file(path)})
    monkeypatch.setattr(grading, "validate_prism_generation", lambda *args, **kwargs: {
        "errors": [], "manifest_sha256": "c" * 64, "accepted": accepted, "rejected": [],
    })
    lab, library, out = tmp_path / "lab", tmp_path / "library", tmp_path / "private"
    lab.write_text("smiles\n" + "".join(f"task-{i}\n" for i in range(4)))
    library.write_text("smiles\n" + "".join(f"task-{i}\n" for i in range(4, 18)))
    assert cli.main(["prepare-screen", "--lab", str(lab), "--library", str(library),
                     "--generation-manifest", str(tmp_path / "manifest"), "--output-dir", str(out),
                     "--split", "held_out", "--split-sha256", "a" * 64,
                     "--budget-sha256", "b" * 64, "--json"]) == 0
    prepared = json.loads(capsys.readouterr().out)
    assert prepared["pool_sha256"] == sha256_file(out / "pool.csv")
    assert prepared["lab_count"] == 4 and prepared["protocol_sha256"]
    episode = _grade(tmp_path / "frozen", 2, parent_count=20, lab_count=4, preregistered=False,
                     pool_sha256=prepared["pool_sha256"])
    result = grade_screen(
        panel=out / "panel.json", panel_sha256=prepared["panel_sha256"],
        screen_dir=tmp_path / "frozen", trace_sha256=episode.deliverable_sha256,
        task_id="task", output_dir=tmp_path / "registered",
    )
    assert result["protocol_sha256"] == prepared["protocol_sha256"]
    assert all(result[k] == v for k, v in REGISTRATION.items())
