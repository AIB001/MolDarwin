"""Offline handoff from PRISM-format fixtures through the native MolCat CLI to RSI."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from md_harness.bridges import cli as bridge
from md_harness.bridges import screen
from md_harness.ledger.models import sha256_file
from md_harness.rsi import cli as rsi
from md_harness.rsi.episode import load_episode


def _generation_manifest(root):
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    models = {}
    for model, smiles in (("targetdiff", "CCCO"), ("pocket2mol", "CCOC"), ("molcraft", "CCC")):
        candidate_id = f"{model}_000001"
        sdf = root / "models" / model / "molecules_h" / "candidate_000001_h.sdf"
        sdf.parent.mkdir(parents=True)
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
        mol.SetProp("PRISM_CANDIDATE_ID", candidate_id)
        mol.SetProp("PRISM_MODEL", model)
        with Chem.SDWriter(str(sdf)) as writer:
            writer.write(mol)
        candidate = {
            "candidate_id": candidate_id,
            "model": model,
            "valid_3d": True,
            "audit_status": "PASS",
            "quality_flags": [],
            "hydrogenated_path": str(sdf.relative_to(root)),
        }
        models[model] = {
            "model": model,
            "status": "SUCCEEDED",
            "requested": 1,
            "generated": 1,
            "candidates": [candidate],
        }
    run = {
        "schema_version": 2,
        "status": "SUCCEEDED",
        "candidate_count": len(models),
        "request": {"dry_run": False, "add_hydrogens": True},
        "models": models,
    }
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(run))
    return manifest


def _cli(main, capsys, *args):
    code = main([*map(str, args), "--json"])
    output = capsys.readouterr()
    assert code == 0, output
    return json.loads(output.out)


def test_prepare_audit_freeze_grade_screen(tmp_path, monkeypatch, capsys):
    root = Path(__file__).resolve().parents[2]
    molcat_src = root / "molcat/src"
    monkeypatch.syspath_prepend(str(molcat_src))
    monkeypatch.syspath_prepend(str(root / "prism"))
    monkeypatch.setattr(screen, "MIN_PARENTS", 10)

    lab, library = tmp_path / "lab.csv", tmp_path / "library.csv"
    lab.write_text("smiles\nOCC\nCCN\nCCO\n")
    library.write_text("smiles\nOCCC\nCCCC\nCCCl\nCCF\nCCBr\nCCS\n")
    curator, frozen, review = (tmp_path / name for name in ("curator", "frozen", "review"))
    prepared = _cli(
        rsi.main,
        capsys,
        "prepare-screen",
        "--lab",
        lab,
        "--library",
        library,
        "--generation-manifest",
        _generation_manifest(tmp_path / "generation"),
        "--output-dir",
        curator,
    )
    assert prepared["parent_count"] == 10 and prepared["duplicates_merged"] == 2
    assert prepared["top_percent"] == 20 and prepared["min_lab_recall_percent"] == 50
    pool = curator / "pool.csv"
    with pool.open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["parent_id", "smiles"]
        ids = {row["smiles"]: row["parent_id"] for row in reader}

    # Submit fixed scores worst first, using only identities from the blinded pool.
    values = dict.fromkeys(("CCN", "CCC", "CCCC", "CCCl", "CCF", "CCBr", "CCS"), -4.0)
    values.update({"CCOC": -7.5, "CCO": -9.5, "CCCO": -10.5})
    assert ids.keys() == values.keys()
    rows, scores = tmp_path / "rows.json", tmp_path / "scores.json"
    candidates = [
        {"candidate_id": ids[smi], "smiles": smi, "unidock_score": value}
        for smi, value in values.items()
    ]
    rows.write_text(json.dumps(candidates))
    with scores.open("wb") as stdout:
        subprocess.run(
            [sys.executable, "-m", "molcat", "audit-scores", rows, "--json"],
            env={**os.environ, "PYTHONPATH": str(molcat_src)},
            cwd=tmp_path,
            stdout=stdout,
            check=True,
            timeout=30,
        )

    receipt = _cli(
        bridge.main,
        capsys,
        "freeze-screen",
        "--pool",
        pool,
        "--scores",
        scores,
        "--output-dir",
        frozen,
    )
    assert receipt["sha256"]["scores"] == sha256_file(scores)
    assert receipt["sha256"]["pool"] == prepared["pool_sha256"]
    assert receipt["counts"] == {"selected": 2, "outside_top_k": 1, "rejected": 7}
    with (frozen / "shortlist.csv").open(newline="") as stream:
        shortlist = [row["parent_id"] for row in csv.DictReader(stream)]
    assert shortlist == [ids["CCCO"], ids["CCO"]]

    grade = _cli(
        rsi.main,
        capsys,
        "grade-screen",
        "--panel",
        curator / "panel.json",
        "--panel-sha256",
        prepared["panel_sha256"],
        "--screen-dir",
        frozen,
        "--trace-sha256",
        receipt["sha256"]["trace"],
        "--task-id",
        "blind-integration",
        "--output-dir",
        review,
    )
    assert grade["passed"] and grade["best_lab_rank"] == 2 and grade["lab_count"] == 2
    assert grade["lab_recall"] == 0.5 and grade["top_k"] == 2
    episode = load_episode(review / "episode.json")
    assert episode.passed and episode.deliverable_sha256 == receipt["sha256"]["trace"]
    with Path(episode.trace_path).open() as stream:
        graded = {row["entity_id"]: row for row in map(json.loads, stream)}
    assert graded[ids["CCO"]]["correct"] is True
    assert graded[ids["CCN"]]["correct"] is False
    assert set(graded[ids["CCCO"]]["sources"]) == {"library", "prism:targetdiff"}
    assert graded[ids["CCOC"]]["sources"] == ["prism:pocket2mol"]
