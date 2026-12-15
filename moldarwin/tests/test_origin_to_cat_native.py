"""Offline contract between MolOrigin's native compound index, review and MolCat."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from md_harness.bridges.cli import main
from md_harness.bridges.origin_to_cat import build_origin_to_cat_manifest
from md_harness.ledger.store import WorkspaceLedger


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _receptor(root: Path) -> None:
    path = root / "structures/experimental/aligned/test.pdb"
    path.parent.mkdir(parents=True)
    path.write_text("ATOM".ljust(30) + "   0.000   0.000   0.000\n", encoding="utf-8")


def test_native_index_and_review_reach_library_and_ledger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exercise the actual property names, serialization and review logic. Only
    # the network and scientific operations are replaced with inert test doubles.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "molorigin/src"))
    from molorigin.workflows.compounds import export_compounds
    from molorigin.workflows.review import Curation, integrate_review

    def zero(_):
        return 0

    chem = SimpleNamespace(
        MolFromSmiles=lambda _: object(),
        MolToSmiles=lambda *_args, **_kwargs: "CANONICAL",
        MolToInchiKey=lambda _: "TEST_KEY",
        FindMolChiralCenters=lambda *_args, **_kwargs: [],
        GetFormalCharge=zero,
        Crippen=SimpleNamespace(MolLogP=zero),
        Descriptors=SimpleNamespace(MolWt=zero, ExactMolWt=zero),
        Lipinski=SimpleNamespace(NumHDonors=zero, NumHAcceptors=zero, NumRotatableBonds=zero),
        rdMolDescriptors=SimpleNamespace(CalcMolFormula=lambda _: "TEST", CalcTPSA=zero),
    )
    rdkit = SimpleNamespace(Chem=chem, rdBase=SimpleNamespace(rdkitVersion="mock"))
    monkeypatch.setitem(sys.modules, "rdkit", rdkit)
    monkeypatch.setitem(sys.modules, "rdkit.Chem", chem)
    query = SimpleNamespace(records=[], model_dump=lambda: {})
    client = SimpleNamespace(query=lambda *_args, **_kwargs: query)
    dossier = {
        "papers": [{"source": "MED", "id": pmid} for pmid in ("11", "22")],
        "fulltexts": {},
        "chembl_details": {"assay": [], "document": [], "molecule": []},
        "activities": [],
        "structures": [],
        "ccd_ligands": [],
        "bindingdb": [],
        "targets": [{"accession": "OTHER"}, {"accession": "T"}],
        "coverage": [],
        "review_queue": [],
    }
    refs = [
        {"source": "europepmc", "record_id": pmid, "url": "https://example.invalid", "locator": "1"}
        for pmid in ("11", "22")
    ]
    candidate = {
        "candidate_id": "TEST",
        "label": "label",
        "target_accessions": ["T"],
        "modality": "other",
        "mechanism": "computational",
        "status": "computational_only",
        "evidence_level": "database_only",
        "references": refs,
        "identities": [{"source": "fixture", "status": "verified", "smiles": "ORIGINAL"}],
        "measurements": [
            {
                "assay": "test",
                "context": "biochemical",
                "endpoint": "test",
                "value": val,
                "unit": "nM",
                "reference": ref,
                "comparison_group": "set",
            }
            for val, ref in zip((1.0, 200.0), refs, strict=True)
        ],
    }
    reviewed = integrate_review(
        dossier,
        Curation(reviewed_at="test", candidates=[candidate], papers_reviewed=[], limitations=[]),
    )
    bundle = tmp_path / "bundle"
    _write(bundle / "run.json", {"targets": ["OTHER", "T"]})
    _write(bundle / "evidence/collection/dossier.json", dossier)
    _write(bundle / "evidence/reviewed.json", reviewed)
    export_compounds(client, dossier, reviewed, bundle / "compounds", bundle, purchasing=False)
    out = tmp_path / "library.tsv"
    ledger = WorkspaceLedger(tmp_path / "ledger")

    def run():
        return build_origin_to_cat_manifest(bundle, library_tsv_out=out, ledger_dir=ledger.root)

    report = run()
    assert report["ok"] and report["compound_count"] == 1
    with out.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    assert [(row["parent_id"], row["smiles"]) for row in rows] == [("TEST", "CANONICAL")]
    assert report["literature_consensus"]["record_count"] == 2
    assert report["literature_consensus"]["conflict_codes"] == ["POTENCY_SPREAD_CONFLICT"]
    assert report["ledger_commit"]["literature_measurements_recorded"] == 2
    assert report["ledger_commit"]["literature_conflicts_recorded"] == 1
    measurements = ledger.list_measurements(evidence_class="literature")
    assert [m.value for m in measurements] == [1, 200]
    assert [m.source for m in measurements] == ["molorigin:pmid:11", "molorigin:pmid:22"]
    assert all(m.premise_scope["target_id"] == "T" for m in measurements)
    assert measurements[0].metadata["reference"] == refs[0]
    (event,) = ledger.list_events(kind="literature_conflict")
    assert event.payload["reviewed_conflicts"] == reviewed["conflicts"]
    again = run()["ledger_commit"]
    assert again["literature_measurements_recorded"] == again["literature_conflicts_recorded"] == 0
    assert len(ledger.list_events(kind="literature_conflict")) == 1


@pytest.mark.parametrize(
    "column",
    [
        "smiles_source",
        "smiles_rdkit",
        "source_smiles",
        "rdkit_smiles",
        "smiles",
        "canonical_smiles",
    ],
)
def test_native_and_legacy_smiles(tmp_path: Path, column: str) -> None:
    _write(tmp_path / "compounds/index.json", {"compounds": [{"candidate_id": "A", column: "X"}]})
    report = build_origin_to_cat_manifest(tmp_path)
    assert report["ok"] and report["compounds"][0]["smiles"] == "X"


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"smiles_source": "X", "chemical_status": "error"},
        {"smiles_source": "X", "chemical_status": "identity_conflict"},
        {"smiles_source": "X", "chemical_status": "structure_unavailable"},
        {"smiles_rdkit": "X", "identity_status": "unresolved"},
    ],
)
def test_receptor_does_not_mask_rejected_library(
    tmp_path: Path,
    bad: dict,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _receptor(tmp_path)
    _write(tmp_path / "compounds/index.json", {"compounds": [{"candidate_id": "X", **bad}]})
    out = tmp_path / "library.tsv"
    ledger = tmp_path / "ledger"
    rc = main(
        [
            "origin-to-cat",
            str(tmp_path),
            "--library-tsv",
            str(out),
            "--ledger-dir",
            str(ledger),
            "--json",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert rc == 1 and not report["ok"] and report["receptor_count"] == 1
    assert report["errors"][0]["code"] == "NO_RESOLVED_COMPOUNDS"
    assert not out.exists() and not ledger.exists()


def test_receptor_only_metadata_is_distinct_from_requested_library(tmp_path: Path) -> None:
    _receptor(tmp_path)
    assert build_origin_to_cat_manifest(tmp_path)["ok"]
    report = build_origin_to_cat_manifest(tmp_path, library_tsv_out=tmp_path / "library.tsv")
    assert not report["ok"]


def test_malformed_review_blocks_even_with_valid_index(tmp_path: Path) -> None:
    _write(tmp_path / "compounds/index.json", {"compounds": [{"candidate_id": "A", "smiles": "X"}]})
    _write(tmp_path / "evidence/reviewed.json", {"candidates": "invalid"})
    out = tmp_path / "library.tsv"
    report = build_origin_to_cat_manifest(tmp_path, library_tsv_out=out)
    assert not report["ok"] and not out.exists()
    assert report["errors"][0]["code"] == "INVALID_REVIEWED_JSON"


def test_separate_native_conflict_and_censored_measurements(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    _write(bundle / "compounds/index.json", {"compounds": [{"candidate_id": "A", "smiles": "X"}]})
    conflict = {"candidate_id": "A", "status": "unresolved", "comparison_group": "group"}
    _write(
        bundle / "evidence/reviewed.json",
        {
            "candidates": [
                {
                    "candidate_id": "A",
                    "measurements": [
                        {"endpoint": "test", "value": value, "unit": "nM", "relation": relation}
                        for value, relation in [(1, "="), (1, "<"), (100, ">")]
                    ],
                }
            ],
            "conflicts": [conflict],
        },
    )
    ledger = WorkspaceLedger(tmp_path / "ledger")
    report = build_origin_to_cat_manifest(bundle, ledger_dir=ledger.root)
    assert report["literature_consensus"]["conflict_codes"] == ["MOLORIGIN_REVIEW_CONFLICT"]
    assert [m.metadata["relation"] for m in ledger.list_measurements()] == ["=", "<", ">"]
    assert ledger.list_events(kind="literature_conflict")[0].payload["reviewed_conflicts"] == [
        conflict
    ]


def test_native_ligand_table_preserves_compound_id(tmp_path: Path) -> None:
    _write(
        tmp_path / "compounds/index.json", {"compounds": [{"compound_id": "id-17", "smiles": "O"}]}
    )
    report = build_origin_to_cat_manifest(tmp_path)
    assert report["compounds"][0]["parent_id"] == "id-17"
