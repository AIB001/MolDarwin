"""Round-one blinded curator handoff and offline retrieval grading."""

import csv
import json
from pathlib import Path

import pytest

from md_harness.bridges import cli as bridge
from md_harness.bridges import screen
from md_harness.ledger.models import sha256_file
from md_harness.ledger.store import WorkspaceLedger
from md_harness.rsi import cli as rsi
from md_harness.rsi.episode import load_episode, load_episodes
from md_harness.rsi.screen import PANEL_SCHEMA, grade_screen
from md_harness.verifier.micro_gandalf import compute_path_diff


@pytest.fixture(autouse=True)
def pillar_paths(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    for rel in ("molcat/src", "prism"):
        monkeypatch.syspath_prepend(str(root / rel))


def _cli(main, capsys, *args, code=0):
    assert main([*map(str, args), "--json"]) == code
    return json.loads(capsys.readouterr().out)


def test_curator_uses_qc_passed_prism_and_deduplicates_before_counting(
    tmp_path, capsys, monkeypatch
):
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    lab = tmp_path / "lab.csv"
    lab.write_text("smiles,name\nCCO,hidden\n")
    library = tmp_path / "library.csv"
    library.write_text("smiles\nOCC\nC#N\n")
    hydro = tmp_path / "molecules_h"
    hydro.mkdir()
    models = {}
    for model, smiles in (("targetdiff", "CC"), ("pocket2mol", "CCN"), ("targetdiff", "CCO")):
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        assert AllChem.EmbedMolecule(molecule, randomSeed=7) == 0
        sdf = hydro / f"{smiles}.sdf"
        sdf.write_text(Chem.MolToMolBlock(molecule) + "$$$$\n")
        models.setdefault(model, {"candidates": []})["candidates"].append(
            {
                "candidate_id": smiles,
                "audit_status": "PASS",
                "hydrogenated_path": str(sdf),
            }
        )
    models["pocket2mol"]["candidates"].append({"candidate_id": "bad", "audit_status": "FAIL"})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": models}))
    out = tmp_path / "curator"
    args = [
        "prepare-screen",
        "--lab",
        lab,
        "--library",
        library,
        "--generation-manifest",
        manifest,
        "--output-dir",
        out,
    ]
    assert "50000" in _cli(rsi.main, capsys, *args, code=1)["error"]
    assert not out.exists()
    monkeypatch.setattr(screen, "MIN_PARENTS", 4)
    result = _cli(rsi.main, capsys, *args, "--top-percent", 10, "--min-lab-recall-percent", 75)
    assert result["parent_count"] == 4
    assert result["duplicates_merged"] == 2
    assert result["rejected"] == {"prism:pocket2mol:FAILED_QC": 1}
    assert result["panel_sha256"] == sha256_file(out / "panel.json")
    with (out / "pool.csv").open() as stream:
        pool = list(csv.DictReader(stream))
    assert len(pool) == 4 and set(pool[0]) == {"parent_id", "smiles"}
    label = next(row["parent_id"] for row in pool if row["smiles"] == "CCO")
    private = json.loads((out / "panel.json").read_text())
    assert private["top_percent"] == 10 and private["min_lab_recall_percent"] == 75
    assert set(private["sources"][label]) == {"lab", "library", "prism:targetdiff"}
    del models["pocket2mol"]
    manifest.write_text(json.dumps({"models": models}))
    assert "two PRISM" in _cli(rsi.main, capsys, *args, code=1)["error"]
    lab.write_text("smiles\nnot-a-structure\n")
    assert "lab parent" in _cli(rsi.main, capsys, *args, code=1)["error"]


def _fixtures(root, n, *, lab_indices=(20, 22, 23, 24), n_ranked=21, top_percent=20, min_recall=50):
    from molcat.screening_engine import score_and_route_library

    # Opaque stand-ins exercise the table join; real chemical identity is tested above.
    ids = [f"p{i:05d}" for i in range(1, n + 1)]
    pool, scores, exits, panel = (
        root / name for name in ("pool.csv", "scores.json", "exits.jsonl", "panel.json")
    )
    pool.write_text("parent_id,smiles\n" + "".join(f"{pid},s{pid}\n" for pid in ids))
    sources = dict.fromkeys(ids, ["library"])
    for i in lab_indices:
        sources[ids[i - 1]] = ["lab"]
    non_lab = (pid for pid in ids if "lab" not in sources[pid])
    for model in ("targetdiff", "pocket2mol"):
        for _ in range((n + 99) // 100):
            sources[next(non_lab)] = [f"prism:{model}"]
    panel.write_text(
        json.dumps(
            {
                "schema": PANEL_SCHEMA,
                "pool_sha256": sha256_file(pool),
                "parent_count": n,
                "top_percent": top_percent,
                "top_k": n * top_percent // 100,
                "min_lab_recall_percent": min_recall,
                "sources": sources,
            }
        )
    )
    rows = [{"candidate_id": pid, "unidock_score": -10.0} for pid in reversed(ids[:n_ranked])]
    rows.append({"candidate_id": ids[n_ranked], "unidock_score": -20.0, "pains_alert": True})
    scores.write_text(json.dumps(score_and_route_library(rows)))
    with exits.open("w") as stream:
        for pid in ids[n_ranked + 1 :]:
            failed = pid == ids[n_ranked + 1]
            event = {
                "entity_id": pid,
                "stage": "preflight",
                "tool_used": "preparation",
                "decision": "failed" if failed else "rejected",
                "reason": "backend_error" if failed else "chemistry_gate",
            }
            stream.write(json.dumps(event) + "\n")
    return pool, scores, exits, panel


def test_50000_parent_screen_and_offline_episode(tmp_path, capsys):
    pool, scores, exits, panel = _fixtures(
        tmp_path, 50_000, lab_indices=(10_000, 10_001, 10_002, 10_003), n_ranked=10_001
    )
    out, ledger, review = (tmp_path / name for name in ("screen", "ledger", "review"))
    freeze = [
        "freeze-screen",
        "--pool",
        pool,
        "--scores",
        scores,
        "--exits",
        exits,
        "--output-dir",
        out,
        "--ledger-dir",
        ledger,
    ]
    receipt = _cli(bridge.main, capsys, *freeze)
    assert receipt["grading"] == "pending" and "passed" not in receipt
    assert receipt["top_percent"] == 20 and receipt["top_k"] == 10_000
    assert receipt["counts"] == {
        "selected": 10_000,
        "outside_top_k": 1,
        "rejected": 39_998,
        "failed": 1,
    }
    assert WorkspaceLedger(ledger).list_events(kind="screen_frozen")[0].payload == receipt
    assert len(json.dumps(receipt).encode()) < 3072
    trace = Path(receipt["trace_path"])
    with trace.open() as stream:
        first = {r["entity_id"]: r for r in (json.loads(next(stream)) for _ in range(10_003))}
    assert all(
        not {"correct", "sources", "min_lab_recall_percent"}.intersection(row)
        for row in first.values()
    )
    assert first["p10000"]["rank"] == 10_000 and first["p10000"]["decision"] == "selected"
    assert first["p10001"]["rank"] == 10_001 and first["p10001"]["decision"] == "outside_top_k"
    assert first["p10002"]["reason"] == "hard_chemistry_veto"
    grade = [
        "grade-screen",
        "--panel",
        panel,
        "--panel-sha256",
        sha256_file(panel),
        "--trace-sha256",
        receipt["sha256"]["trace"],
        "--screen-dir",
        out,
        "--task-id",
        "blind",
        "--output-dir",
        review,
    ]
    result = _cli(rsi.main, capsys, *grade)
    assert not result["passed"] and result["best_lab_rank"] == 10_000
    assert result["required_lab_hits"] == 2 and result["lab_recall"] == 0.25
    assert result["lab_decisions"] == {
        "selected": 1,
        "outside_top_k": 1,
        "failed": 1,
        "rejected": 1,
    }
    ep = load_episode(review / "episode.json")
    assert not ep.passed and ep.deliverable_sha256 == sha256_file(trace)
    assert "LAB_RECALL_BELOW_THRESHOLD" in ep.failures and "LAB_SELECTED" not in ep.failures
    assert load_episodes([review]) == [ep]
    with Path(ep.trace_path).open() as stream:
        rows = {r["entity_id"]: r for r in (json.loads(next(stream)) for _ in range(10_003))}
        assert sum(1 for _ in stream) == 50_000 - 10_003
    assert rows["p10000"]["correct"] and not rows["p10001"]["correct"]
    assert not rows["p10002"]["correct"] and not rows["p10003"]["correct"]
    assert "correct" not in rows["p00001"]
    assert rows["p10003"]["reason"] == "backend_error"
    retry = _cli(bridge.main, capsys, *freeze, code=1)
    assert not retry["ok"] and retry["grading"] == "incomplete" and "passed" not in retry
    events = WorkspaceLedger(ledger).list_events(kind="screen_freeze_failed")
    assert len(events) == 1 and events[0].payload["error"] == retry["error"]
    assert sha256_file(trace) == receipt["sha256"]["trace"]
    trace.write_text("{}\n")
    assert "changed" in _cli(rsi.main, capsys, *grade, code=1)["error"]


def test_partial_recall_and_later_pass_remain_separate(tmp_path, capsys, monkeypatch):
    from molcat.screening_engine import score_and_route_library

    monkeypatch.setattr(screen, "MIN_PARENTS", 100)
    pool, scores, exits, panel = _fixtures(tmp_path, 100, lab_indices=(3, 20, 22, 23))
    traces = []
    for run, score in (("baseline", -9.5), ("candidate", -10.5)):
        ranked = json.loads(scores.read_text())["ranked"]
        for row in ranked:
            if row["candidate_id"] == "p00020":
                row["unidock_score"] = score
        scores.write_text(json.dumps(score_and_route_library(ranked)))
        out = tmp_path / run
        frozen = screen.freeze_screen(
            pool=pool, scores=scores, exits=exits, output_dir=out, ledger_dir=None
        )
        review = tmp_path / f"{run}-review"
        result = _cli(
            rsi.main,
            capsys,
            "grade-screen",
            "--panel",
            panel,
            "--panel-sha256",
            sha256_file(panel),
            "--screen-dir",
            out,
            "--trace-sha256",
            frozen["sha256"]["trace"],
            "--task-id",
            "paired",
            "--output-dir",
            review,
        )
        ep = load_episode(review / "episode.json")
        if run == "baseline":
            assert result["lab_hits"] == 1 and not ep.passed
            assert "LAB_OUTSIDE_TOP_K" in ep.failures
        else:
            assert result["lab_recall"] == 0.5 and ep.passed
            assert result["lab_hits"] == result["required_lab_hits"] == 2
        traces.append([json.loads(line) for line in Path(ep.trace_path).read_text().splitlines()])
    diff = compute_path_diff(*traces)
    assert diff["discordant_help"] == 1 and diff["discordant_harm"] == 0


@pytest.mark.parametrize(
    "percent,minimum,hits,required,passed",
    [
        (20, 80, 4, 4, True),
        (20, 81, 4, 5, False),
        (10, 50, 2, 3, False),
        (5, 50, 1, 3, False),
        (1, 100, 0, 5, False),
        (11, 60, 3, 3, True),
    ],
)
def test_locked_percentile_and_recall(
    tmp_path, monkeypatch, capsys, percent, minimum, hits, required, passed
):
    monkeypatch.setattr(screen, "MIN_PARENTS", 101)
    pool, scores, exits, panel = _fixtures(
        tmp_path, 101, lab_indices=(3, 10, 11, 20, 21), top_percent=percent, min_recall=minimum
    )
    out = tmp_path / "screen"
    freeze = _cli(
        bridge.main,
        capsys,
        "freeze-screen",
        "--pool",
        pool,
        "--scores",
        scores,
        "--exits",
        exits,
        "--output-dir",
        out,
        "--top-percent",
        percent,
    )
    assert freeze["top_k"] == percent  # floor(101 * percent / 100)
    result = grade_screen(
        panel=panel,
        panel_sha256=sha256_file(panel),
        screen_dir=out,
        trace_sha256=freeze["sha256"]["trace"],
        task_id="test",
        output_dir=tmp_path / "review",
    )
    assert result["lab_hits"] == hits and result["required_lab_hits"] == required
    assert result["lab_recall"] == hits / 5 and result["passed"] is passed
    assert result["recall_by_top_percent"] == {
        "1": 0,
        "5": 0.2,
        "10": 0.4,
        "20": 0.8,
        str(percent): hits / 5,
    }


def test_freeze_cannot_relax_a_locked_cutoff(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "MIN_PARENTS", 100)
    pool, scores, exits, panel = _fixtures(tmp_path, 100, top_percent=10)
    frozen = tmp_path / "round1"
    receipt = screen.freeze_screen(
        pool=pool, scores=scores, exits=exits, output_dir=frozen, ledger_dir=None, top_percent=20
    )
    with pytest.raises(ValueError, match="does not match"):
        grade_screen(
            panel=panel,
            panel_sha256=sha256_file(panel),
            screen_dir=frozen,
            trace_sha256=receipt["sha256"]["trace"],
            task_id="mismatch",
            output_dir=tmp_path / "review",
        )
    assert not (tmp_path / "review").exists()


def test_coverage_and_blinding_fail_closed(tmp_path, monkeypatch):
    pool, scores, exits, _ = _fixtures(tmp_path, 24)
    args = dict(pool=pool, scores=scores, exits=exits, output_dir=tmp_path / "out", ledger_dir=None)
    with pytest.raises(ValueError, match="50000"):
        screen.freeze_screen(**args)
    monkeypatch.setattr(screen, "MIN_PARENTS", 24)
    lines = exits.read_text().splitlines()
    exits.write_text(lines[0])
    with pytest.raises(ValueError, match="exact blind pool"):
        screen.freeze_screen(**args)
    exits.write_text("\n".join([*lines, lines[0]]))
    with pytest.raises(ValueError, match="Duplicate terminal outcome"):
        screen.freeze_screen(**args)
    pool.write_text("parent_id,smiles,source\na,CC,lab\n")
    with pytest.raises(ValueError, match="only parent_id,smiles"):
        screen.freeze_screen(**args)
    assert not args["output_dir"].exists()


@pytest.mark.parametrize(
    "damage,match",
    [
        ("malformed_tags", "source entry"),
        ("stale_panel", "changed"),
        ("missing_hashes", "does not match"),
        ("injected_grade", "Invalid blind trace"),
        ("wrong_percent", "does not match"),
        ("wrong_cutoff", "does not match"),
        ("wrong_trace_percent", "Invalid blind trace"),
        ("out_of_order", "ranking policy"),
        ("duplicate", "repeated trace parent"),
        ("missing_exit", "Incomplete screen trace"),
        ("wrong_counts", "decision counts"),
        ("wrong_shortlist_rank", "Shortlist differs"),
        ("wrong_shortlist_structure", "Shortlist differs"),
    ],
)
def test_invalid_grade_cannot_publish_an_episode(tmp_path, monkeypatch, damage, match):
    monkeypatch.setattr(screen, "MIN_PARENTS", 24)
    pool, scores, exits, panel = _fixtures(tmp_path, 24)
    out = tmp_path / "round1"
    review = tmp_path / "review"
    frozen = screen.freeze_screen(
        pool=pool, scores=scores, exits=exits, output_dir=out, ledger_dir=None
    )
    trace = out / "funnel_trace.jsonl"
    shortlist = out / "shortlist.csv"
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    if damage == "malformed_tags":
        private = json.loads(panel.read_text())
        private["sources"]["p00001"] = "lab"
        panel.write_text(json.dumps(private))
    elif damage == "injected_grade":
        rows[0]["correct"] = True
    elif damage == "wrong_percent":
        frozen["top_percent"] = 10
    elif damage == "wrong_cutoff":
        frozen["top_k"] = 20
    elif damage == "wrong_trace_percent":
        rows[-1]["top_percent"] = 10
    elif damage == "out_of_order":
        rows[1]["score_kcal"] = rows[0]["score_kcal"] - 1
    elif damage == "duplicate":
        rows[-1]["entity_id"] = rows[0]["entity_id"]
    elif damage == "missing_exit":
        rows.pop()
    elif damage == "wrong_counts":
        frozen["counts"]["selected"] += 1
    elif damage == "wrong_shortlist_rank":
        shortlist.write_text(shortlist.read_text().replace("1,p00001,", "5,p00001,"))
    elif damage == "wrong_shortlist_structure":
        shortlist.write_text(shortlist.read_text().replace("sp00001", "sp00002"))

    # Recompute artifact digests to exercise validation beyond simple hash mismatches.
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    frozen["sha256"].update(trace=sha256_file(trace), shortlist=sha256_file(shortlist))
    if damage == "missing_hashes":
        frozen["sha256"] = None
    (out / "receipt.json").write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match=match):
        grade_screen(
            panel=panel,
            panel_sha256="0" * 64 if damage == "stale_panel" else sha256_file(panel),
            screen_dir=out,
            trace_sha256=sha256_file(trace),
            task_id="blind",
            output_dir=review,
        )
    assert not review.exists()
