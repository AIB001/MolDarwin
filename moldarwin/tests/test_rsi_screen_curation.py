"""Synthetic, private-only challenge design and admission checks."""

import json
from dataclasses import replace
from datetime import datetime, timezone
from math import comb

import pytest
from test_blind_screen_integration import _generation_manifest
from test_rsi_screen_protocol import _grade

from md_harness.bridges import screen
from md_harness.evo import reflector
from md_harness.ledger.models import canonical_json_bytes, sha256_bytes, sha256_file
from md_harness.rsi import cli, ratchet, screen_protocol
from md_harness.rsi import screen as grading
from md_harness.rsi.episode import load_episode


def test_exclusive_quota_after_all_parent_collisions():
    a, b = "prism:one", "prism:two"
    sources = {str(i): ["lab" if i < 100 else "library"] for i in range(50_000)}
    sources["100"], sources["101"] = ["library", a], [b, "library"]
    with pytest.raises(ValueError, match="500 exclusive"):
        grading._check_panel(sources)
    sources["0"] = ["lab", "library", a, b]
    sources["102"] = [a, b]
    sources.update({str(i): [a] for i in range(1000, 1500)})
    sources.update({str(i): [b] for i in range(1500, 1999)})
    with pytest.raises(ValueError, match="500 exclusive"):
        grading._check_panel(sources)
    sources["1999"] = [b]
    audit = grading._check_panel(sources)
    assert audit["source_counts"]["lab"] == 100
    assert audit["qualifying_prism_models"] == [a, b]
    for tag in (a, b):
        assert audit["source_counts"][tag] == 503
        assert audit["prism_contributions"][tag] == {
            "exclusive": 500, "overlap": 3, "model_overlap": 2,
            "lab_overlap": 1, "library_overlap": 2,
        }
    sources["extra"] = ["library"]
    with pytest.raises(ValueError, match="501 exclusive"):
        grading._check_panel(sources)


def test_uniform_null_without_replacement_and_wilson_bounds():
    for lab, required in [(2, 1), (4, 2), (5, 4), (20, 10)]:
        expected = sum(comb(10_000, h) * comb(40_000, lab - h)
                       for h in range(required, lab + 1)) / comb(50_000, lab)
        assert grading._random_pass_probability(50_000, 10_000, lab, required) == expected
    assert grading._random_pass_probability(10, 1, 4, 2) == 0.0
    assert grading._wilson95(0, 4)[0] == 0
    assert grading._wilson95(4, 4)[1] == 1
    assert grading._wilson95(1, 2) == pytest.approx([0.0945312, 0.9054688])


def _rehash(episode, **changes):
    grade = {**episode.screen_grade, **changes}
    grade["protocol_sha256"] = screen_protocol.protocol_sha256(grade)
    return replace(episode, screen_grade=grade,
                   grade_receipt_sha256=sha256_bytes(canonical_json_bytes(grade) + b"\n"))


@pytest.mark.parametrize(("settings", "reason"), [
    ({"preregistered": False}, "MISSING_PREREGISTRATION"),
    ({"lab_count": 4, "series_count": 4}, "INSUFFICIENT_LAB_PARENTS"),
    ({"series_count": 1}, "INSUFFICIENT_LAB_SERIES"),
])
def test_exploratory_retrieval_cannot_enter_ratchet(tmp_path, monkeypatch, settings, reason):
    monkeypatch.setattr(screen, "MIN_PARENTS", 100)
    monkeypatch.setattr(ratchet, "exact_mcnemar_pvalue", lambda **kw: pytest.fail("Reached McNemar"))
    ep = _grade(tmp_path / "small", min(10, settings.get("lab_count", 20) // 2), **settings)
    grade = ep.screen_grade
    assert ep.passed and grade["lab_recall"] == 0.5 and grade["exploratory"]
    assert reason in grade["exploratory_reasons"]
    assert grade["enrichment_by_top_percent"]["20"] == 2.5
    for candidate in (ep, _rehash(ep, exploratory=False, exploratory_reasons=[])):
        comp = ratchet.compare_paired_episodes([candidate], [candidate])
        assert "EXPLORATORY_SCREEN" in comp.pairing_errors[0]
        assert not comp.common_task_ids and comp.mcnemar_p_value is None


def test_rehashed_threshold_and_quota_cannot_be_relaxed(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "MIN_PARENTS", 100)
    with pytest.raises(ValueError, match="50 to 100"):
        _grade(tmp_path / "relaxed", 10, min_lab_recall_percent=49)
    ep = _grade(tmp_path / "valid", 10)
    relaxed = _rehash(ep, min_lab_recall_percent=49)
    with pytest.raises(ValueError, match="cutoff, recall"):
        screen_protocol.compare_screen_pair(relaxed, relaxed, split="held_out")
    incomplete = _rehash(ep, descriptor_baseline={"ranking": screen_protocol.DESCRIPTOR_RANKING})
    with pytest.raises(ValueError, match="missing retrieval cutoffs"):
        screen_protocol.compare_screen_pair(incomplete, incomplete, split="held_out")
    contributions = dict(ep.screen_grade["prism_contributions"])
    contributions["prism:two"] = {**contributions["prism:two"], "exclusive": 0, "overlap": 1,
                                  "library_overlap": 1}
    forged = _rehash(ep, prism_contributions=contributions)
    with pytest.raises(ValueError, match="insufficient exclusive"):
        screen_protocol.compare_screen_pair(forged, forged, split="held_out")
    monkeypatch.setattr(screen, "MIN_PARENTS", 50_000)
    with pytest.raises(ValueError, match="EXPLORATORY_SCREEN"):
        screen_protocol.compare_screen_pair(ep, ep, split="held_out")


def test_only_dev_labels_reach_reflection(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "MIN_PARENTS", 100)
    _grade(tmp_path / "dev", 10, split="dev")
    held = _grade(tmp_path / "held", 10)
    _, summary = reflector._read_development_screen(tmp_path / "dev/review")
    assert summary["split"] == "dev" and summary["lab_recall"] == 0.5
    monkeypatch.setattr(reflector, "_screen_trace_summary", lambda *a: pytest.fail("Read held-out labels"))
    review = tmp_path / "held/review"
    with pytest.raises(ValueError, match="split=dev"):
        reflector._read_development_screen(review)
    relabeled = _rehash(held, split="dev")
    (review / "episode.json").write_bytes(canonical_json_bytes(relabeled.to_dict()))
    (review / "grade_receipt.json").write_bytes(canonical_json_bytes(relabeled.screen_grade) + b"\n")
    with pytest.raises(ValueError, match="preregistration mismatch: split"):
        reflector._read_development_screen(review)


def _cli(capsys, *args, code=0):
    status = cli.main([*map(str, args), "--json"])
    result = json.loads(capsys.readouterr().out)
    assert status == code, result
    return result


def test_private_preregistration_round_trip(tmp_path, monkeypatch, capsys):
    pytest.importorskip("rdkit")
    from molcat.chemistry.identity import standardize_parent
    from molcat.screening_engine import score_and_route_library

    monkeypatch.setattr(screen, "MIN_PARENTS", 10)
    lab, library, split = (tmp_path / name for name in ("lab.csv", "library.csv", "split.csv"))
    lab.write_text("smiles\nCCO\nCCN\n")
    library.write_text("smiles\nOCCC\nCCCC\nCCCl\nCCF\nCCBr\nCCS\n")
    ids = [standardize_parent(raw_smiles=smi).parent_id for smi in ("CCO", "CCN")]
    split.write_text(f"parent_id,series_id,split\n{ids[0]},a,held_out\n{ids[1]},b,held_out\nother,a,dev\n")
    plan = tmp_path / "plan.json"
    request = {"protein": "approved.pdb", "pocket": "approved.sdf", "add_hydrogens": True}
    plan.write_text(json.dumps({
        "status": "PLANNED", "request_hash": "c" * 64, "request": {**request, "dry_run": True},
        "models": {name: {} for name in ("targetdiff", "pocket2mol", "molcraft")},
    }))
    common = ["--lab", lab, "--library", library]
    prereg = ["preregister-screen", *common, "--series-split", split, "--split", "held_out",
              "--generation-plan", plan, "--budget-sha256", "b" * 64, "--output-dir", tmp_path / "lock"]
    assert "cannot span" in _cli(capsys, *prereg, code=1)["error"]
    split.write_text(split.read_text().replace("other,a,dev", "other,c,dev"))
    lock = _cli(capsys, *prereg)
    path = tmp_path / "lock/preregistration.json"
    assert sha256_file(path) == lock["preregistration_sha256"] and lock["split_sha256"] == sha256_file(split)
    manifest = _generation_manifest(tmp_path / "run")
    run = json.loads(manifest.read_bytes())
    run.update(request_hash="c" * 64, request={**request, "dry_run": False},
               started_at="2020-01-01T00:00:00Z")
    manifest.write_text(json.dumps(run))
    out = tmp_path / "private"
    prepare = ["prepare-screen", *common, "--generation-manifest", manifest,
               "--output-dir", out, "--preregistration", path]
    assert "both" in _cli(capsys, *prepare, code=1)["error"]
    assert "digest" in _cli(capsys, *prepare, "--preregistration-sha256", "d" * 64, code=1)["error"]
    prepare.extend(["--preregistration-sha256", lock["preregistration_sha256"]])
    assert "top_percent" in _cli(capsys, *prepare, "--top-percent", 10, code=1)["error"]
    assert "start after" in _cli(capsys, *prepare, code=1)["error"]
    run["started_at"] = datetime.now(timezone.utc).isoformat()
    manifest.write_text(json.dumps({**run, "request": {**run["request"], "pocket": "changed.sdf"}}))
    assert "Unapproved" in _cli(capsys, *prepare, code=1)["error"]
    manifest.write_text(json.dumps(run))
    assert not out.exists()
    prepared = _cli(capsys, *prepare)
    assert prepared["descriptor_baseline"]["recall_by_top_percent"]["20"] == 0
    assert prepared["qualifying_prism_models"] == ["prism:molcraft", "prism:pocket2mol"]
    assert prepared["prism_contributions"]["prism:targetdiff"]["library_overlap"] == 1
    pool = out / "pool.csv"
    assert pool.read_text().splitlines()[0] == "parent_id,smiles"
    scores, frozen, review = tmp_path / "scores.json", tmp_path / "frozen", tmp_path / "grade"
    sources = json.loads((out / "panel.json").read_bytes())["sources"]
    scores.write_text(json.dumps(score_and_route_library([
        {"candidate_id": pid, "unidock_score": -10.0} for pid in sources
    ])))
    result = screen.freeze_screen(pool=pool, scores=scores, exits=None, output_dir=frozen, ledger_dir=None)
    grade = grading.grade_screen(panel=out / "panel.json", panel_sha256=prepared["panel_sha256"],
                                 screen_dir=frozen, trace_sha256=result["sha256"]["trace"],
                                 task_id="fixture", output_dir=review)
    for key in ("protocol_sha256", "preregistration_sha256", "prism_contributions", "descriptor_baseline"):
        assert grade[key] == prepared[key]
    assert grade["exploratory"] and grade["lab_series_count"] == 2 and grade["lab_count"] == 2
    assert grade["enrichment_by_top_percent"]["1"] is None
    assert load_episode(review / "episode.json").grade_receipt_sha256 == sha256_file(review / "grade_receipt.json")
