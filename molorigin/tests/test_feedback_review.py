"""Offline tests for public CLI discovery and physics-driven literature review."""

import json
import tomllib
from pathlib import Path

import pytest

from molorigin import cli
from molorigin.providers import PROVIDERS
from molorigin.runner import build_parser as runner_parser
from molorigin.workflows.feedback import FEEDBACK_SCHEMA


@pytest.fixture(autouse=True)
def forbid_provider_client(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("An offline review opened a provider client")

    monkeypatch.setattr(cli, "MolOrigin", deny)


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "bundle"
    refs = [{"source": "europepmc", "record_id": str(i)} for i in [1, 2]]
    candidates = [
        {
            "candidate_id": cid,
            "label": "shared label",
            "status": "needs_review",
            "target_accessions": ["T"],
            "references": refs,
            "measurements": [
                {
                    "endpoint": "Ki",
                    "value_molar": 1e-8,
                    "context": "binding",
                    "relation": "=",
                    "reference": refs[0],
                },
                {
                    "endpoint": "IC50",
                    "value_molar": 2e-6,
                    "context": "cellular",
                    "relation": "=",
                    "reference": refs[1],
                },
                {
                    "endpoint": "Ki",
                    "value_molar": 1e-11,
                    "context": "binding",
                    "relation": ">",
                    "reference": refs[1],
                },
            ],
        }
        for cid in ("A", "B")
    ]
    _write(
        root / "evidence/reviewed.json",
        {
            "candidates": candidates,
            "conflicts": [{"candidate_id": "A", "status": "unresolved"}],
            "papers_reviewed": [
                {"pmid": "1", "decision": "included"},
                {"pmid": "2", "decision": "needs_review"},
                {"pmid": "3", "decision": "excluded"},
            ],
        },
    )
    _write(
        root / "compounds/index.json",
        {
            "compounds": [
                {
                    "candidate_id": "A",
                    "chemical_status": "source_identity_checked",
                    "inchikey": "KEY",
                },
                {"candidate_id": "B", "chemical_status": "error"},
            ]
        },
    )
    _write(
        root / "structures/experimental/index.json",
        {
            "structures": [
                {"pdb_id": pdb, "resolution_angstrom": [1.8], "status": "pdb_written"}
                for pdb in ("1ABC", "2XYZ")
            ],
            "alignments": [
                {"accession": "T", "pdb_id": "1ABC", "status": "reference"},
                {"accession": "U", "pdb_id": "2XYZ", "status": "aligned"},
            ],
        },
    )
    return root


def test_capabilities_cover_registered_interfaces(capsys):
    assert cli.main(["capabilities", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data["providers"]) == set(PROVIDERS)
    assert "md-dmta-campaign/1" in data["feedback_schemas"]
    assert "review-feedback" in data["commands"] and "review-inhibitors" in data["commands"]
    assert "probe" in data["runner"]["commands"]
    assert "molorigin-assay-literature" in data["skills"]
    config = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    scripts = tomllib.loads(config)["project"]["scripts"]
    assert scripts[data["runner"]["entry"]] == "molorigin.runner:main"
    assert data["runner"]["entry"] == runner_parser().prog


@pytest.mark.parametrize(
    "envelope",
    [None, "md-bridge-prism-to-cat/1", "md-dmta-campaign/1", "md-multilevel-physics-rsi/1"],
)
def test_feedback_prioritizes_review_without_changing_literature(
    bundle, tmp_path, capsys, envelope
):
    source = bundle / "evidence/reviewed.json"
    original = source.read_bytes()
    signals = {
        "schema": FEEDBACK_SCHEMA,
        "candidate_feedback": [
            {
                "parent_id": "P",
                "direction": "positive",
                "codes": ["FAVORABLE_FEP_DDG"],
                "evidence": [{"endpoint": "fep_ddg_kcal_mol", "source": "prism", "value": -3}],
            },
            {"parent_id": "N", "direction": "negative", "codes": ["POSE_UNBINDING_RMSD"]},
        ],
    }
    report = {"schema": envelope, "ok": True, "dmta_feedback": signals} if envelope else signals
    path = _write(tmp_path / "feedback.json", report)
    shortlist = tmp_path / "shortlist.tsv"
    shortlist.write_text("SMILES\tparent_id\tsource_id\nCC\tP\tA\nOO\tN\tB\n")
    output = tmp_path / "queue.json"
    args = [
        "review-feedback",
        str(bundle),
        "--prism-feedback",
        str(path),
        "--shortlist",
        str(shortlist),
        "--output",
        str(output),
    ]
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == json.loads(output.read_text())
    assert result["direction_counts"] == {"positive": 1, "negative": 1}
    jobs = {job["parent_id"]: job for job in result["queue"]}
    pos, neg = jobs["P"], jobs["N"]
    assert pos["candidate_id"] == "A" and neg["candidate_id"] == "B"
    assert pos["focus"] == "check_counterevidence" and neg["focus"] == "recheck_reported_support"
    assert [row["pmid"] for row in pos["paper_rechecks"]] == ["2", "1"]
    assert [row["pmid"] for row in neg["paper_rechecks"]] == ["1", "2"]
    assert "verify_chemical_identity" in neg["actions"]
    assert pos["reviewed_conflicts"] and not neg["reviewed_conflicts"]
    assert len(pos["reviewed_candidate"]["measurements"]) == 3
    assert pos["physics_evidence"][0]["value"] == -3
    assert pos["literature_audit"]["n_records"] == 2
    assert pos["literature_audit"]["assay_context_conflict"]
    assert [t["pdb_id"] for t in pos["template_review"]] == ["1ABC"]
    assert pos["template_review"][0]["alignments"][0]["accession"] == "T"
    assert pos["reviewed_candidate"]["status"] == "needs_review"
    assert cli.main(args) == 2
    assert output.read_text() and original == source.read_bytes()


def test_unmapped_conflicting_and_ambiguous_feedback(bundle, tmp_path, capsys):
    path = _write(
        tmp_path / "feedback.json",
        {
            "schema": FEEDBACK_SCHEMA,
            "positive_parent_ids": ["P", "N", "B"],
            "molcat_veto_gates": {"excluded_parent_ids": ["P"]},
        },
    )
    shortlist = tmp_path / "map.tsv"
    shortlist.write_text("parent_id\tsource_id\nP\tA\nN\tA\nN\tB\n")
    assert (
        cli.main(
            [
                "review-feedback",
                str(bundle),
                "--prism-feedback",
                str(path),
                "--shortlist",
                str(shortlist),
            ]
        )
        == 0
    )
    jobs = {job["parent_id"]: job for job in json.loads(capsys.readouterr().out)["queue"]}
    assert jobs["P"]["direction"] == "review" and "CONFLICTING_EVIDENCE" in jobs["P"]["codes"]
    assert jobs["N"]["link_status"] == "ambiguous"
    assert jobs["B"]["link_status"] == "unmatched"
    assert "reviewed_candidate" not in jobs["N"] and "reviewed_candidate" not in jobs["B"]


def test_direct_review_uses_exact_ids_without_guessing_by_label(bundle, tmp_path, capsys):
    path = _write(
        tmp_path / "feedback.json",
        {
            "schema": FEEDBACK_SCHEMA,
            "candidate_feedback": [
                {"parent_id": "A", "direction": "review", "codes": ["DIAGNOSTIC_ONLY"]},
                {"parent_id": "shared label", "direction": "positive"},
            ],
        },
    )
    reviewed = bundle / "evidence/reviewed.json"
    assert cli.main(["review-feedback", str(reviewed), "--prism-feedback", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    first, second = result["queue"]
    assert first["link_status"] == "matched" and first["focus"] == "resolve_uncertainty"
    assert first["template_review"] == []
    assert second["link_status"] == "unmatched"


def test_reject_multi_campaign_without_specific_output(bundle, tmp_path, capsys):
    path = _write(
        tmp_path / "multi.json",
        {
            "schema": "md-multilevel-physics-rsi/1",
            "dmta_feedback": None,
        },
    )
    assert cli.main(["review-feedback", str(bundle), "--prism-feedback", str(path)]) == 2
    assert "single campaign" in capsys.readouterr().err
