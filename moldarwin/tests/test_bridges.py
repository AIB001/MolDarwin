"""Tests for md_harness.bridges (origin_to_cat, cat_to_prism, prism_to_cat, cat_to_origin, CLI)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from md_harness.bridges.campaign import CAMPAIGN_SCHEMA, run_dmta_campaign
from md_harness.bridges.cat_to_origin import build_cat_to_origin_manifest
from md_harness.bridges.cat_to_prism import (
    UNCERTAINTY_ROUTER_SCHEMA,
    parse_molblock,
    route_candidates_by_uncertainty,
    summarize_rejection_codes,
    validate_cat_to_prism,
)
from md_harness.bridges.cli import main as bridge_main
from md_harness.bridges.origin_to_cat import build_origin_to_cat_manifest
from md_harness.bridges.prism_to_cat import (
    DMTA_FEEDBACK_SCHEMA,
    EVIDENCE_CLASS_MEASURED,
    EVIDENCE_CLASS_PREDICTED,
    build_prism_to_cat_handoff,
    extract_prism_measurements,
    validate_prism_generation,
)
from md_harness.ledger.models import MeasurementRecord
from md_harness.ledger.store import WorkspaceLedger
from md_harness.verifier.critic import audit_deliverable_evidence, verify_evidence_receipt

VALID_3D_H_V2000 = """\
methane_3d
  MolDarwin3D
Valid 3D tetrahedral methane with explicit H
  5  4  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.6291    0.6291    0.6291 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.6291   -0.6291    0.6291 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.6291    0.6291   -0.6291 H   0  0  0  0  0  0  0  0  0  0  0  0
    0.6291   -0.6291   -0.6291 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  1  3  1  0  0  0  0
  1  4  1  0  0  0  0
  1  5  1  0  0  0  0
M  END
> <parent_id>
cand_methane_3d

> <SMILES>
C

$$$$
"""

VALID_3D_H_V3000 = """\
ethane_v3000
  MolDarwin3D

  0  0  0     0  0            999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 3 2 0 0 0
M  V30 BEGIN ATOM
M  V30 1 C 0.0000 0.0000 0.0000 0
M  V30 2 C 1.5400 0.0000 0.2500 0
M  V30 3 H -0.5000 0.8000 -0.6000 0
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 1 1 2
M  V30 2 1 1 3
M  V30 END BOND
M  V30 END CTAB
M  END
$$$$
"""

FLAT_2D_WITH_H_V2000 = """\
flat_2d_mol
  RDKit          2D

  4  3  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
   -0.5000    0.8660    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
    2.0000    0.8660    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  1  3  1  0  0  0  0
  2  4  1  0  0  0  0
M  END
$$$$
"""

NO_H_3D_V2000 = """\
heavy_only_3d
  PRISM_RAW      3D

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.1000    0.8500 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.3000   -0.9000   -0.7500 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
M  END
$$$$
"""

FLAT_2D_AND_NO_H_V2000 = """\
smiles_depiction
  RDKit          2D

  2  1  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
M  END
$$$$
"""

VALID_PDB = """\
ATOM      1  N   ALA A   1      11.104  13.207   2.100  1.00 20.00           N
ATOM      2  CA  ALA A   1      12.560  13.000   2.500  1.00 20.00           C
ATOM      3  C   ALA A   1      13.100  11.600   2.200  1.00 20.00           C
END
"""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cat_to_prism_accepts_3d_h_and_rejects_flat_2d_and_zero_h(tmp_path: Path) -> None:
    rec_pdb = tmp_path / "receptor.pdb"
    rec_pdb.write_text(VALID_PDB, encoding="utf-8")

    ok_v2000 = tmp_path / "ok_v2000.sdf"
    ok_v2000.write_text(VALID_3D_H_V2000, encoding="utf-8")
    ok_v3000 = tmp_path / "ok_v3000.sdf"
    ok_v3000.write_text(VALID_3D_H_V3000, encoding="utf-8")

    res_ok = validate_cat_to_prism([ok_v2000, ok_v3000], receptor_pdb=rec_pdb)
    assert res_ok["ok"] is True
    assert res_ok["accepted_count"] == 2
    assert res_ok["rejected_count"] == 0
    assert res_ok["receptor"]["sha256"] == _sha256_file(rec_pdb)
    assert res_ok["accepted"][0]["file_sha256"] == _sha256_file(ok_v2000)
    assert res_ok["accepted"][0]["hydrogen_count"] == 4
    assert res_ok["accepted"][1]["format_version"] == "V3000"
    assert res_ok["accepted"][1]["hydrogen_count"] == 1

    # Flat 2D SDF (with hydrogens) must be rejected with FLAT_2D_SDF.
    flat_sdf = tmp_path / "flat_2d.sdf"
    flat_sdf.write_text(FLAT_2D_WITH_H_V2000, encoding="utf-8")
    res_flat = validate_cat_to_prism([flat_sdf])
    assert res_flat["ok"] is False
    assert res_flat["accepted_count"] == 0
    assert summarize_rejection_codes(res_flat) == ["FLAT_2D_SDF"]

    # Zero-explicit-H 3D SDF must be rejected with NO_EXPLICIT_HYDROGENS.
    no_h_sdf = tmp_path / "no_h_3d.sdf"
    no_h_sdf.write_text(NO_H_3D_V2000, encoding="utf-8")
    res_noh = validate_cat_to_prism([no_h_sdf])
    assert res_noh["ok"] is False
    assert summarize_rejection_codes(res_noh) == ["NO_EXPLICIT_HYDROGENS"]

    # Flat 2D + zero-H depiction must report BOTH errors!
    both_sdf = tmp_path / "depiction.sdf"
    both_sdf.write_text(FLAT_2D_AND_NO_H_V2000, encoding="utf-8")
    res_both = validate_cat_to_prism([both_sdf])
    assert res_both["ok"] is False
    assert summarize_rejection_codes(res_both) == ["FLAT_2D_SDF", "NO_EXPLICIT_HYDROGENS"]


def test_cat_to_prism_catches_lying_handoff_json_metadata(tmp_path: Path) -> None:
    handoff = tmp_path / "md_system_input.json"
    handoff.write_text(
        json.dumps(
            [
                {
                    "parent_id": "mol_lying",
                    "molblock": FLAT_2D_AND_NO_H_V2000.replace("$$$$\n", ""),
                    "coordinate_source": "DOCKED_POSE",
                    "hydrogens": "EXPLICIT_ALL",
                    "status": "OK",
                },
                {
                    "parent_id": "mol_no_geom",
                    "molblock": None,
                    "coordinate_source": "NONE",
                    "hydrogens": "UNKNOWN",
                    "status": "NO_GEOMETRY",
                },
            ]
        ),
        encoding="utf-8",
    )
    res = validate_cat_to_prism([handoff])
    assert res["ok"] is False
    assert res["rejected_count"] == 2
    assert set(summarize_rejection_codes(res)) == {
        "FLAT_2D_SDF",
        "NO_EXPLICIT_HYDROGENS",
        "NO_GEOMETRY",
    }
    parsed = parse_molblock(VALID_3D_H_V2000)
    assert parsed.z_spread > 1.0
    assert parsed.hydrogen_count == 4


def test_origin_to_cat_validates_bundle_and_flags_unresolved_without_guessing(tmp_path: Path) -> None:
    bundle = tmp_path / "MolOrigin_CDK2_inhibitor"
    aligned_pdb = bundle / "structures" / "experimental" / "aligned" / "P24941" / "group_01" / "1HCK_model1.pdb"
    aligned_pdb.parent.mkdir(parents=True)
    aligned_pdb.write_text(VALID_PDB, encoding="utf-8")

    sdf_file = bundle / "compounds" / "sdf" / "cmpd_01.sdf"
    sdf_file.parent.mkdir(parents=True)
    sdf_file.write_text(VALID_3D_H_V2000, encoding="utf-8")

    (bundle / "run.json").write_text(
        json.dumps({"targets": ["P24941"], "mode": "inhibitor"}), encoding="utf-8"
    )
    (bundle / "structures" / "experimental" / "index.json").write_text(
        json.dumps(
            {
                "structures": [
                    {"pdb_id": "1HCK", "status": "pdb_written", "resolution_angstrom": [1.9]},
                    {"pdb_id": "9BAD", "status": "mmcif_only", "reason": "too many chains"},
                ],
                "alignments": [
                    {
                        "accession": "P24941",
                        "pdb_id": "1HCK",
                        "status": "reference",
                        "rmsd_angstrom": 0.0,
                        "high_rmsd": False,
                        "file": "aligned/P24941/group_01/1HCK_model1.pdb",
                    },
                    {
                        "accession": "P24941",
                        "pdb_id": "9BAD",
                        "status": "unalignable",
                        "reason": "no residue overlap",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (bundle / "compounds" / "index.json").write_text(
        json.dumps(
            {
                "compounds": [
                    {
                        "candidate_id": "cand_known",
                        "label": "Staurosporine-analog",
                        "rdkit_smiles": "C",
                        "inchikey": "VNWKTOKETHGBQD-UHFFFAOYSA-N",
                        "identity_status": "resolved",
                        "sdf_files": "sdf/cmpd_01.sdf",
                    },
                    {
                        "candidate_id": "cand_c19",
                        "label": "C19",
                        "smiles": "",
                        "identity_status": "local_label_only",
                    },
                ],
                "sdf": [
                    {
                        "candidate_id": "cand_known",
                        "file": "sdf/cmpd_01.sdf",
                        "status": "written",
                        "origin": {"origin": "experimental_complex"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Write valid SHA-256 manifest.json covering files.
    files = []
    for p in sorted(bundle.rglob("*")):
        if p.is_file():
            files.append({"path": str(p.relative_to(bundle)), "sha256": _sha256_file(p)})
    (bundle / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")

    tsv_out = tmp_path / "molcat_library.tsv"
    res = build_origin_to_cat_manifest(bundle, library_tsv_out=tsv_out)
    assert res["ok"] is True
    assert res["receptor_count"] == 1
    assert res["compound_count"] == 1
    assert res["compounds"][0]["parent_id"] == "cand_known"
    assert res["compounds"][0]["has_3d"] is True
    assert res["compounds"][0]["hydrogen_count"] == 4
    # Unknown compound "C19" is flagged, never guessed into ready compounds.
    assert res["unresolved_compound_count"] == 1
    assert res["unresolved_compounds"][0]["label"] == "C19"
    assert res["unresolved_structure_count"] == 2
    assert tsv_out.is_file()

    # Strict mode rejects unresolved structures/compounds.
    strict_res = build_origin_to_cat_manifest(bundle, strict=True)
    assert strict_res["ok"] is False

    # Tampered file triggers SHA-256 mismatch error.
    aligned_pdb.write_text(VALID_PDB + "REMARK tampered\n", encoding="utf-8")
    tampered = build_origin_to_cat_manifest(bundle)
    assert tampered["ok"] is False
    assert any(e["code"] == "MANIFEST_CHECKSUM_MISMATCH" for e in tampered["errors"])


@pytest.fixture
def prism_pass_candidate(tmp_path: Path) -> dict:
    sdf = tmp_path / "models" / "targetdiff" / "molecules_h" / "candidate_000001_h.sdf"
    sdf.parent.mkdir(parents=True)
    sdf.write_text(VALID_3D_H_V2000, encoding="utf-8")
    return {
        "candidate_id": "targetdiff_000001",
        "model": "targetdiff",
        "audit_status": "PASS",
        "hydrogenated_path": str(sdf.relative_to(tmp_path)),
    }


@pytest.mark.parametrize("payload", [None, b"\xff", b"{", b"[]", b"{}", b'{"models": {}}'])
def test_prism_generation_manifest_errors_have_counts_and_digest(tmp_path: Path, payload) -> None:
    path = tmp_path / "manifest.json"
    if payload is not None:
        path.write_bytes(payload)
    result = validate_prism_generation(tmp_path, only_pass=True)
    assert not result["ok"]
    assert result["errors"][0]["code"] == (
        "NO_GENERATION_MANIFEST" if payload is None else "INVALID_GENERATION_MANIFEST"
    )
    assert result["manifest_sha256"] == (None if payload is None else _sha256_file(path))
    assert result["accepted_count"] == result["rejected_count"] == 0


@pytest.mark.parametrize(
    "bad_model",
    [None, [], {}, {"candidates": 1}, {"candidates": {}}, {"candidates": []}, {"candidates": [None]}],
)
def test_prism_generation_cannot_silently_skip_bad_models_or_rows(
    tmp_path: Path, prism_pass_candidate: dict, bad_model
) -> None:
    models = {"targetdiff": {"candidates": [prism_pass_candidate]}, "z_other": bad_model}
    (tmp_path / "manifest.json").write_text(json.dumps({"models": models}), encoding="utf-8")
    result = validate_prism_generation(tmp_path, only_pass=True)
    assert not result["ok"]
    assert result["errors"][0]["code"] == "INVALID_GENERATION_MANIFEST"
    assert "z_other" in result["errors"][0]["message"]
    assert result["accepted"] == []


@pytest.mark.parametrize(
    ("level", "fields"),
    [
        ("run", {"status": "FAILED"}),
        ("run", {"status": "PLANNED"}),
        ("run", {"status": None}),
        ("run", {"request": {"dry_run": True}}),
        ("run", {"request": []}),
        ("run", {"candidate_count": 2}),
        ("model", {"status": "FAILED"}),
        ("model", {"status": "RUNNING"}),
        ("model", {"status": []}),
        ("model", {"generated": 0}),
        ("candidate", {"candidate_id": " "}),
        ("candidate", {"model": "pocket2mol"}),
        ("candidate", {"audit_status": ["PASS"]}),
        ("candidate", {"quality_flags": 1}),
        ("candidate", {"quality_flags": "invalid"}),
        ("candidate", {"hydrogenated_path": {}}),
        ("candidate", {"hydrogenated_path": "molecules_h/\x00.sdf"}),
    ],
)
def test_prism_generation_only_pass_rejects_stale_or_malformed_results(
    tmp_path: Path, prism_pass_candidate: dict, level: str, fields: dict
) -> None:
    model = {"status": "SUCCEEDED", "candidates": [prism_pass_candidate]}
    manifest = {"status": "PARTIAL", "models": {"targetdiff": model}}
    {"run": manifest, "model": model, "candidate": prism_pass_candidate}[level].update(fields)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = build_prism_to_cat_handoff(generation_manifest=tmp_path, only_pass=True)
    assert not result["ok"] and result["errors"]
    assert result["generation"]["accepted"] == []
    assert result["dmta_feedback"] is None


@pytest.mark.parametrize("status", ["SUCCEEDED", "PARTIAL", "COMPLETED", None])
def test_prism_generation_only_pass_finished_and_legacy_runs(
    tmp_path: Path, prism_pass_candidate: dict, status, capsys: pytest.CaptureFixture[str]
) -> None:
    warning = dict(prism_pass_candidate, candidate_id="warning", audit_status="WARN_POSE")
    unchecked = {"candidate_id": "unchecked"}
    model = {"candidates": [prism_pass_candidate, warning, unchecked]}
    manifest = {"models": {"targetdiff": model}}
    if status is not None:
        manifest["status"] = status
    if status in ("SUCCEEDED", "PARTIAL"):
        manifest.update(schema_version=2, candidate_count=3)
        model.update(model="targetdiff", status=status, generated=3)
    if status == "PARTIAL":
        manifest["models"]["pocket2mol"] = {"status": "FAILED", "generated": 0, "candidates": []}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert bridge_main(["prism-to-cat", "--generation-manifest", str(path), "--only-pass", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)["generation"]
    assert [row["candidate_id"] for row in result["accepted"]] == ["targetdiff_000001"]
    assert [row["code"] for row in result["rejected"]] == ["NOT_PASS", "NOT_PASS"]


def test_prism_to_cat_generation_enforces_molecules_h_and_measurements(tmp_path: Path) -> None:
    run_dir = tmp_path / "prism_gen_run"
    raw_dir = run_dir / "models" / "targetdiff" / "molecules"
    h_dir = run_dir / "models" / "targetdiff" / "molecules_h"
    raw_dir.mkdir(parents=True)
    h_dir.mkdir(parents=True)

    raw_sdf = raw_dir / "cand_raw.sdf"
    raw_sdf.write_text(NO_H_3D_V2000, encoding="utf-8")
    h_sdf = h_dir / "cand_good.sdf"
    h_sdf.write_text(VALID_3D_H_V2000, encoding="utf-8")
    # Spoofed raw path placed under molecules/ even when declared as hydrogenated_path!
    spoof_raw = raw_dir / "cand_spoof.sdf"
    spoof_raw.write_text(VALID_3D_H_V2000, encoding="utf-8")

    manifest = {
        "status": "COMPLETED",
        "request": {"protein": "/abs/protein.pdb"},
        "models": {
            "targetdiff": {
                "candidates": [
                    {
                        "candidate_id": "cand_good",
                        "audit_status": "PASS",
                        "hydrogenated_path": str(h_sdf),
                        "canonical_smiles": "C",
                    },
                    {
                        "candidate_id": "cand_raw_only",
                        "audit_status": "PASS",
                        "raw_path": str(raw_sdf),
                    },
                    {
                        "candidate_id": "cand_spoof",
                        "audit_status": "PASS",
                        "hydrogenated_path": str(spoof_raw),
                    },
                    {
                        "candidate_id": "cand_failed_qc",
                        "audit_status": "FAIL_CLASH",
                        "hydrogenated_path": str(h_sdf),
                    },
                ]
            }
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    gen_res = validate_prism_generation(run_dir)
    assert gen_res["ok"] is True
    assert gen_res["accepted_count"] == 1
    assert gen_res["accepted"][0]["candidate_id"] == "cand_good"
    rej_by_id = {r["candidate_id"]: r["code"] for r in gen_res["rejected"]}
    assert rej_by_id["cand_raw_only"] == "RAW_HEAVY_ATOM_OUTPUT"
    assert rej_by_id["cand_spoof"] == "RAW_HEAVY_ATOM_OUTPUT"
    assert rej_by_id["cand_failed_qc"] == "FAILED_QC"

    # PRISM MD/FEP summary JSON -> standard measurement records.
    summary_path = tmp_path / "fep_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "method": "RBFE",
                "estimator": "MBAR",
                "results": [
                    {
                        "parent_id": "cand_good",
                        "ddg_kcal_mol": -2.35,
                        "ddg_err": 0.42,
                        "ligand_rmsd_angstrom": 1.15,
                        "contact_occupancy": 0.88,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    meas_res = extract_prism_measurements(summary_path)
    assert meas_res["ok"] is True
    assert meas_res["measurement_count"] == 3
    by_ep = {m["endpoint"]: m for m in meas_res["measurements"]}
    assert by_ep["fep_ddg_kcal_mol"]["value"] == pytest.approx(-2.35)
    assert by_ep["fep_ddg_kcal_mol"]["evidence_class"] == EVIDENCE_CLASS_MEASURED
    assert by_ep["fep_ddg_kcal_mol"]["metadata"]["uncertainty"] == pytest.approx(0.42)
    assert by_ep["md_ligand_rmsd_angstrom"]["value"] == pytest.approx(1.15)
    assert by_ep["md_contact_occupancy"]["value"] == pytest.approx(0.88)

    # Every measurement record must be accepted by WorkspaceLedger's MeasurementRecord!
    for rec in meas_res["measurements"]:
        MeasurementRecord.from_dict(rec)

    combined = build_prism_to_cat_handoff(
        generation_manifest=run_dir,
        summary_paths=[summary_path],
    )
    assert combined["ok"] is True
    assert combined["generation"]["accepted_count"] == 1
    assert combined["measurement_count"] == 3


def test_cat_to_origin_packaging_and_bridge_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sdf = tmp_path / "shortlist.sdf"
    sdf.write_text(VALID_3D_H_V2000, encoding="utf-8")
    pkg_dir = tmp_path / "pkg_sdf"
    res = build_cat_to_origin_manifest(sdf, package_dir=pkg_dir, max_mcule_queries=15)
    assert res["ok"] is True
    assert res["record_count"] == 1
    assert res["needs_sdf_conversion"] is False
    assert res["packaged_sdf_sha256"] == _sha256_file(sdf)
    assert (pkg_dir / "shortlist.sdf").is_file()
    assert (pkg_dir / "source_sdf_manifest.json").is_file()
    assert res["molorigin_command"][:2] == ["molorigin", "source-sdf"]

    # SMILES TSV shortlist packages honestly without fabricating 2D SDF.
    tsv = tmp_path / "shortlist.tsv"
    tsv.write_text("parent_id\tsmiles\nC1\tCCO\nC2\tc1ccccc1\n", encoding="utf-8")
    pkg_tsv = tmp_path / "pkg_tsv"
    res_tsv = build_cat_to_origin_manifest(tsv, package_dir=pkg_tsv)
    assert res_tsv["ok"] is True
    assert res_tsv["record_count"] == 2
    assert res_tsv["needs_sdf_conversion"] is True
    assert res_tsv["molorigin_command"] is None
    assert (pkg_tsv / "shortlist_smiles.tsv").is_file()

    # Unified md-bridge CLI check: cat-to-prism rejects flat 2D (exit 1), accepts 3D+H (exit 0).
    flat = tmp_path / "flat.sdf"
    flat.write_text(FLAT_2D_WITH_H_V2000, encoding="utf-8")
    assert bridge_main(["cat-to-prism", str(flat), "--json"]) == 1
    bad_payload = json.loads(capsys.readouterr().out)
    assert bad_payload["ok"] is False

    out_json = tmp_path / "cat_to_prism_out.json"
    assert bridge_main(["cat-to-prism", str(sdf), "--output", str(out_json), "--json"]) == 0
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["ok"] is True
    assert out_json.is_file()


def test_uncertainty_router_three_zones_and_bootstrap() -> None:
    candidates = [
        {"candidate_id": "accept", "score": -5.0, "err": 0.3},
        {"candidate_id": "reject", "score": -1.0, "err": 0.3},
        {"candidate_id": "escalate", "score": -3.0, "err": 0.6},
        {"candidate_id": "boot", "samples": [-6.0, -5.6, -5.2, -5.8, -5.4]},
    ]
    routed = route_candidates_by_uncertainty(
        candidates, score_key="score", err_key="err", threshold=-3.0
    )
    assert routed["schema"] == UNCERTAINTY_ROUTER_SCHEMA
    assert routed["z"] == pytest.approx(1.959964, abs=1e-3)
    assert {c["candidate_id"] for c in routed["accept_high_conf"]} == {"accept", "boot"}
    assert {c["candidate_id"] for c in routed["reject_cheap"]} == {"reject"}
    assert {c["candidate_id"] for c in routed["escalate_high_fidelity"]} == {"escalate"}
    assert routed["high_fidelity_fraction"] == pytest.approx(0.25)
    boot_entry = next(c for c in routed["accept_high_conf"] if c["candidate_id"] == "boot")
    assert boot_entry["ci_source"] == "bootstrap"

    higher = route_candidates_by_uncertainty(
        [
            {"candidate_id": "hi", "score": 0.9, "err": 0.02},
            {"candidate_id": "edge", "score": 0.8, "err": 0.1},
        ],
        score_key="score",
        err_key="err",
        threshold=0.8,
        higher_is_better=True,
    )
    assert {c["candidate_id"] for c in higher["accept_high_conf"]} == {"hi"}
    assert {c["candidate_id"] for c in higher["escalate_high_fidelity"]} == {"edge"}

    missing = route_candidates_by_uncertainty(
        [{"candidate_id": "m"}], score_key="score", err_key="err", threshold=0.0
    )
    assert missing["escalate_high_fidelity"][0]["reason"] == "MISSING_SCORE"


def test_prism_to_cat_veriharness_convergence_and_kinetic_trap_gate(tmp_path: Path) -> None:
    summary = tmp_path / "veriharness_summary.json"
    summary.write_text(
        json.dumps(
            {
                "method": "RBFE",
                "results": [
                    {
                        "parent_id": "diverged",
                        "ddg_kcal_mol": -8.0,
                        "fep_hysteresis_kcal_mol": 2.2,
                        "phase_space_overlap": 0.01,
                        "converged": False,
                    },
                    {
                        "parent_id": "healthy",
                        "ddg_kcal_mol": -7.0,
                        "fep_hysteresis_kcal_mol": 0.2,
                        "phase_space_overlap": 0.4,
                        "converged": True,
                    },
                    {
                        "parent_id": "trap",
                        "ddg_kcal_mol": -6.0,
                        "md_ligand_rmsd_angstrom": 0.5,
                        "md_contact_occupancy": 0.1,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    result = extract_prism_measurements(summary)
    assert result["ok"] is True
    by_parent: dict[str, list[dict]] = {}
    for measurement in result["measurements"]:
        by_parent.setdefault(measurement["parent_id"], []).append(measurement)

    for measurement in by_parent["diverged"]:
        assert measurement["evidence_class"] == EVIDENCE_CLASS_PREDICTED
        warnings = measurement["convergence_warnings"]
        assert any("fep_hysteresis_kcal_mol" in warning for warning in warnings)
        assert "converged=false" in warnings

    for measurement in by_parent["healthy"]:
        assert measurement["evidence_class"] == EVIDENCE_CLASS_MEASURED
        assert "convergence_warnings" not in measurement

    for measurement in by_parent["trap"]:
        assert measurement["evidence_class"] == EVIDENCE_CLASS_MEASURED
        assert any(
            warning.startswith("KINETIC_TRAP_RISK")
            for warning in measurement["convergence_warnings"]
        )
        assert measurement["metadata"]["kinetic_trap_risk"] is True

    for measurement in result["measurements"]:
        MeasurementRecord.from_dict(measurement)


@pytest.mark.parametrize(
    "fields",
    [
        {"method": "MM/PBSA", "ddg": 8.0},
        {"method": "REST2", "ddg": 8.0},
        {"method": "pmf", "ddg": 8.0},
        {"result_type": "prism_pmf", "ddg": 8.0},
        {"metrics": {"mmpbsa_kcal_mol": -4.0}},
        {"metrics": {"mmpbsa": -4.0}},
        {"metrics": {"rest2_exchange_events": 3}},
        {"metrics": {"pmf_span_kcal_mol": 4.0}},
        {"delta_g_bind_kcal_mol": -2.0},
        {"endpoint": "delta_g_bind_kcal_mol", "value": -2.0},
        {"metrics": {"method": "pmf", "quality_passed": False, "ddg": 8.0}},
        {"metadata": {"control_gate_passed": False}, "ddg": 8.0},
        {"status": "protocol_control_failed", "ddg": 8.0},
        {"topology_l0_passed": False, "ddg": 8.0},
        {"evidence_class": "predicted_model", "ddg": 8.0},
        {"converged": False, "ddg": 8.0},
        {"metrics": {"phase_space_overlap": 0.001, "ddg": 8.0}},
        {"metrics": {"hysteresis_kcal_mol": 3.0, "ddg": 8.0}},
        {"ligand_rmsd_angstrom": 5.0, "protein_rmsd_angstrom": 4.0, "contact_occupancy": 0.9},
        {"rmsd_nm": 0.5, "protein_rmsd_angstrom": 4.0, "contact_occupancy": 0.9},
    ],
)
def test_prism_diagnostics_alone_cannot_change_cascade(tmp_path: Path, fields: dict) -> None:
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"records": [{"parent_id": "P", **fields}]}))
    result = build_prism_to_cat_handoff(summary_paths=[summary])
    assert result["ok"] and result["measurements"]
    for measurement in result["measurements"]:
        assert measurement["evidence_class"] == EVIDENCE_CLASS_PREDICTED
        assert measurement["metadata"]["diagnostic_only"]
        if "quality_passed" in fields.get("metrics", {}):
            assert measurement["metadata"]["quality_passed"] is False
    feedback = result["dmta_feedback"]
    assert feedback["falsified_count"] == 0
    assert feedback["validated_survivor_ids"] == feedback["validated_fep_winners"] == []
    gates = feedback["molcat_veto_gates"]
    assert gates["excluded_parent_ids"] == gates["cascade_overrides"] == []
    assert gates["max_strain_kcal_mol"] is None
    assert not gates["require_explicit_3d_h"]


def test_prism_failed_control_cannot_retire_a_pose_or_taint_a_repeat(tmp_path: Path) -> None:
    ledger = WorkspaceLedger(tmp_path / "ledger")
    ledger.init()
    ledger.add_hypothesis(hypothesis_id="hyp_pose_P", claim="Retain pending validation")
    failed = tmp_path / "failed.json"
    failed.write_text(json.dumps({
        "control_gate": {"passed_gate": False},
        "records": [
            {"parent_id": "P", "ddg": 6.0, "protonation_state_id": "bad_control"},
            {"parent_id": "Q", "ddg": 9.0, "pose_cluster": "bad_pose"},
        ],
    }))
    repeat = tmp_path / "repeat.json"
    repeat.write_text(json.dumps({"records": [
        {"parent_id": "P", "ddg": -2.0, "ddg_err": 0.1, "converged": True},
        {"parent_id": "Q", "ddg": 5.0, "ddg_err": 0.1, "converged": True, "pose_cluster": "confirmed_pose"},
    ]}))
    report = build_prism_to_cat_handoff(summary_paths=[failed, repeat], ledger_dir=ledger.root)
    assert report["ok"]
    feedback = report["dmta_feedback"]
    assert set(feedback["raw_falsifications"]) == {"P", "Q"}
    assert feedback["validated_fep_winners"] == ["P"]
    assert feedback["molcat_veto_gates"]["excluded_parent_ids"] == ["Q"]
    assert feedback["molcat_veto_gates"]["retired_protonation_state_ids"] == []
    assert feedback["molcat_veto_gates"]["retired_pose_clusters"] == ["confirmed_pose"]
    assert ledger.get_hypothesis("hyp_pose_P").status == "active"
    assert report["ledger_commit"]["diagnostic_recorded"] == 2
    (event,) = feedback["falsification_events"]
    assert len(event["evidence_record_ids"]) == 1
    assert set(event["evidence_record_ids"]).isdisjoint(report["ledger_commit"]["diagnostic_ids"])


def _make_3d_h_sdf_record(
    parent_id: str,
    smiles: str = "CCO",
    **props: str | float | int,
) -> str:
    tag_lines = [
        f"> <parent_id>\n{parent_id}\n",
        f"> <SMILES>\n{smiles}\n",
    ]
    for k, v in props.items():
        tag_lines.append(f"> <{k}>\n{v}\n")
    tags = "\n".join(tag_lines)
    return (
        f"{parent_id}\n"
        "  MolDarwin3D\n"
        "3D explicit-H test record\n"
        "  5  4  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    0.6291    0.6291    0.6291 H   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "   -0.6291   -0.6291    0.6291 H   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "   -0.6291    0.6291   -0.6291 H   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    0.6291   -0.6291   -0.6291 H   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0  0  0  0\n"
        "  1  3  1  0  0  0  0\n"
        "  1  4  1  0  0  0  0\n"
        "  1  5  1  0  0  0  0\n"
        "M  END\n"
        f"{tags}\n"
        "$$$$\n"
    )


def test_origin_to_cat_ledger_commit_idempotency_and_retired_structure_premise(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle = tmp_path / "MolOrigin_CDK2_bundle"
    aligned_pdb = bundle / "structures" / "experimental" / "aligned" / "P24941" / "1HCK_ref.pdb"
    aligned_pdb.parent.mkdir(parents=True)
    aligned_pdb.write_text(VALID_PDB, encoding="utf-8")

    (bundle / "run.json").write_text(
        json.dumps({"targets": ["P24941"], "mode": "inhibitor"}), encoding="utf-8"
    )
    (bundle / "dossier.json").write_text(
        json.dumps(
            {
                "target": "P24941",
                "activities": [
                    {
                        "candidate_id": "cand_active",
                        "ic50_nm": 18.0,
                        "assay_type": "biochemical",
                        "structure_id": "1HCK",
                        "pmid": "12345678",
                    },
                    {
                        "candidate_id": "cand_obsolete_ref",
                        "ki_nm": 45.0,
                        "assay_type": "biochemical",
                        "structure_id": "1OLD",
                        "pmid": "23456789",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (bundle / "structures" / "experimental" / "index.json").write_text(
        json.dumps(
            {
                "structures": [
                    {"pdb_id": "1HCK", "status": "pdb_written", "resolution_angstrom": [1.8]},
                    {
                        "pdb_id": "1OLD",
                        "status": "obsolete",
                        "superseded_by": "1HCK",
                        "reason": "Obsolete low-resolution structure superseded by 1HCK",
                    },
                ],
                "alignments": [
                    {
                        "accession": "P24941",
                        "pdb_id": "1HCK",
                        "status": "reference",
                        "rmsd_angstrom": 0.0,
                        "file": "aligned/P24941/1HCK_ref.pdb",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (bundle / "compounds").mkdir(parents=True)
    (bundle / "compounds" / "index.json").write_text(
        json.dumps(
            {
                "compounds": [
                    {
                        "candidate_id": "cand_active",
                        "rdkit_smiles": "CCO",
                        "identity_status": "resolved",
                    },
                    {
                        "candidate_id": "cand_obsolete_ref",
                        "rdkit_smiles": "CCC",
                        "identity_status": "resolved",
                    },
                    {
                        "candidate_id": "cand_unknown",
                        "label": "C99",
                        "smiles": "",
                        "identity_status": "local_label_only",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    files = [
        {"path": str(p.relative_to(bundle)), "sha256": _sha256_file(p)}
        for p in sorted(bundle.rglob("*"))
        if p.is_file()
    ]
    (bundle / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")

    ledger_dir = tmp_path / "ledger_o2c"
    rc = bridge_main(
        ["origin-to-cat", str(bundle), "--ledger-dir", str(ledger_dir), "--json"]
    )
    assert rc == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["ok"] is True
    assert manifest["retired_structure_count"] == 1
    assert manifest["ledger_commit"]["candidates_added"] == 2
    assert manifest["ledger_commit"]["literature_measurements_recorded"] == 2
    assert manifest["ledger_commit"]["retired_premise_count"] == 1

    ledger = WorkspaceLedger(ledger_dir)
    cands = {c.parent_id: c.smiles for c in ledger.list_candidates()}
    assert cands == {"cand_active": "CCO", "cand_obsolete_ref": "CCC"}

    molorigin_arts = ledger.list_artifacts(producer="molorigin")
    art_names = {Path(a.path).name for a in molorigin_arts}
    assert {"dossier.json", "manifest.json", "1HCK_ref.pdb"} <= art_names

    active_meas = ledger.list_measurements(evidence_class="literature", view="active")
    assert len(active_meas) == 1
    assert active_meas[0].parent_id == "cand_active"
    assert active_meas[0].premise_scope == {
        "target_id": "P24941",
        "assay_type": "biochemical",
        "structure_id": "1HCK",
    }

    all_meas = ledger.list_measurements(evidence_class="literature", view="all")
    assert len(all_meas) == 2
    retired_meas = next(m for m in all_meas if m.parent_id == "cand_obsolete_ref")
    assert retired_meas.is_retired is True
    assert retired_meas.superseded_by == "1HCK"

    # Idempotency check on second run against same ledger_dir.
    second = build_origin_to_cat_manifest(bundle, ledger_dir=ledger_dir)
    assert second["ledger_commit"]["candidates_added"] == 0
    assert second["ledger_commit"]["candidates_existing"] == 2
    assert second["ledger_commit"]["literature_measurements_recorded"] == 0
    assert len(ledger.list_measurements(view="all")) == 2


def test_cat_to_prism_3zone_uncertainty_cli_and_ledger_pose_hypotheses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rec_pdb = tmp_path / "receptor.pdb"
    rec_pdb.write_text(VALID_PDB, encoding="utf-8")

    sdf_path = tmp_path / "round1_candidates.sdf"
    sdf_path.write_text(
        "".join(
            [
                _make_3d_h_sdf_record(
                    "cand_high",
                    smiles="CCO",
                    score=-9.4,
                    uncertainty=0.25,
                    strain_kcal_mol=2.1,
                    protonation_state_id="prot_good",
                    receptor_id="1HCK",
                ),
                _make_3d_h_sdf_record(
                    "cand_grey",
                    smiles="CCC",
                    score=-6.8,
                    uncertainty=0.60,
                    strain_kcal_mol=3.4,
                    protonation_state_id="prot_grey",
                    receptor_id="1HCK",
                ),
                _make_3d_h_sdf_record(
                    "cand_boot",
                    smiles="CCN",
                    score_samples="[-7.9, -7.2, -6.8, -7.4, -7.1]",
                    protonation_state_id="prot_boot",
                    receptor_id="1HCK",
                ),
                _make_3d_h_sdf_record(
                    "cand_low",
                    smiles="CCCl",
                    score=-2.2,
                    uncertainty=0.30,
                    protonation_state_id="prot_low",
                    receptor_id="1HCK",
                ),
            ]
        ),
        encoding="utf-8",
    )

    ledger_dir = tmp_path / "ledger_c2p"
    rc = bridge_main(
        [
            "cat-to-prism",
            str(sdf_path),
            "--receptor",
            str(rec_pdb),
            "--ledger-dir",
            str(ledger_dir),
            "--route-uncertainty",
            "--score-key",
            "score",
            "--uncertainty-key",
            "uncertainty",
            "--pass-threshold",
            "-7.5",
            "--fail-threshold",
            "-5.0",
            "--alpha",
            "0.10",
            "--lower-is-better",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    routing = payload["uncertainty_routing"]
    assert routing["schema"] == UNCERTAINTY_ROUTER_SCHEMA
    assert routing["accept_high_conf_ids"] == ["cand_high"]
    assert set(routing["prism_escalation_ids"]) == {"cand_grey", "cand_boot"}
    assert payload["prism_escalation_ids"] == routing["prism_escalation_ids"]
    assert routing["reject_cheap_ids"] == ["cand_low"]

    ledger = WorkspaceLedger(ledger_dir)
    assert len(ledger.list_candidates()) == 4
    pred_meas = ledger.list_measurements(evidence_class="predicted_model", view="active")
    assert len(pred_meas) == 5  # 3 scores + 2 strain_kcal_mol
    high_meas = ledger.list_measurements(parent_id="cand_high", view="active")
    assert {m.endpoint for m in high_meas} == {"score", "strain_kcal_mol"}
    assert high_meas[0].premise_scope == {
        "protonation_state_id": "prot_good",
        "receptor_id": "1HCK",
    }

    hyp_high = ledger.get_hypothesis("hyp_pose_cand_high")
    assert hyp_high is not None and hyp_high.status == "active"
    assert set(hyp_high.relied_on_ids) == {m.record_id for m in high_meas}


def test_prism_to_cat_vermem_provenance_cascade_falsification_and_disagreement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger_dir = tmp_path / "ledger_p2c"
    ledger = WorkspaceLedger(ledger_dir)
    ledger.init()

    # Seed literature measurement claiming cand_trap is potent (12 nM).
    ledger.add_candidate("CCO", source="molorigin", parent_id="cand_trap")
    ledger.record_measurement(
        parent_id="cand_trap",
        endpoint="ic50_nm",
        value=12.0,
        evidence_class="literature",
        source="molorigin:pmid:998877",
        metadata={"publication_id": "pmid:998877", "unit": "nM"},
        premise_scope={"target_id": "P24941", "assay_type": "biochemical", "structure_id": "1HCK"},
    )

    # Seed cat-to-prism predicted_model docking poses + active pose hypotheses.
    sdf_path = tmp_path / "docked_poses.sdf"
    sdf_path.write_text(
        "".join(
            [
                _make_3d_h_sdf_record(
                    "cand_good",
                    smiles="CCC",
                    score=-8.8,
                    strain_kcal_mol=2.0,
                    protonation_state_id="prot_good",
                    receptor_id="1HCK",
                ),
                _make_3d_h_sdf_record(
                    "cand_trap",
                    smiles="CCO",
                    score=-9.2,
                    strain_kcal_mol=5.4,
                    protonation_state_id="prot_bad_enol",
                    receptor_id="1HCK",
                ),
                _make_3d_h_sdf_record(
                    "cand_sibling",
                    smiles="CCN",
                    score=-8.5,
                    strain_kcal_mol=3.0,
                    protonation_state_id="prot_bad_enol",
                    receptor_id="1HCK",
                ),
                _make_3d_h_sdf_record(
                    "cand_unbind",
                    smiles="CCCl",
                    score=-8.1,
                    strain_kcal_mol=6.2,
                    protonation_state_id="prot_unbind_only",
                    pose_cluster="cluster_flip",
                    receptor_id="1HCK",
                ),
            ]
        ),
        encoding="utf-8",
    )
    c2p = validate_cat_to_prism([sdf_path], ledger_dir=ledger_dir)
    assert c2p["ok"] is True

    # Add a downstream lead hypothesis depending on hyp_pose_cand_unbind.
    ledger.add_hypothesis(
        claim="cand_unbind is ready for synthesis",
        hypothesis_id="hyp_lead_cand_unbind",
        relied_on_ids=["hyp_pose_cand_unbind"],
    )

    summary_path = tmp_path / "prism_fep_md_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "method": "RBFE",
                "estimator": "MBAR",
                "results": [
                    {
                        "parent_id": "cand_good",
                        "ddg_kcal_mol": -2.45,
                        "ddg_err": 0.30,
                        "ligand_rmsd_angstrom": 1.10,
                        "contact_occupancy": 0.86,
                        "converged": True,
                    },
                    {
                        "parent_id": "cand_trap",
                        "ddg_kcal_mol": 2.60,
                        "ddg_err": 0.35,
                        "ligand_rmsd_angstrom": 0.45,
                        "contact_occupancy": 0.12,
                        "converged": True,
                    },
                    {
                        "parent_id": "cand_unbind",
                        "ddg_kcal_mol": 1.90,
                        "ligand_rmsd_angstrom": 4.95,
                        "contact_occupancy": 0.20,
                        "converged": True,
                    },
                    {
                        "parent_id": "cand_diverged",
                        "ddg_kcal_mol": -7.20,
                        "hysteresis_kcal_mol": 2.35,
                        "converged": False,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    rc = bridge_main(
        [
            "prism-to-cat",
            "--summary",
            str(summary_path),
            "--ledger-dir",
            str(ledger_dir),
            "--json",
        ]
    )
    assert rc == 0
    handoff = json.loads(capsys.readouterr().out)
    assert handoff["ok"] is True

    fb = handoff["dmta_feedback"]
    assert fb["schema"] == DMTA_FEEDBACK_SCHEMA
    assert set(fb["raw_falsifications"]) == {"cand_diverged", "cand_trap", "cand_unbind"}
    assert "HYSTERESIS_EXCEEDED" in fb["raw_falsifications"]["cand_diverged"]["codes"]
    assert "HYSTERESIS_EXCEEDED" not in fb["falsification_codes"]
    assert set(fb["molcat_veto_gates"]["excluded_parent_ids"]) == {
        "cand_trap",
        "cand_unbind",
    }
    assert "prot_bad_enol" in fb["molcat_veto_gates"]["retired_protonation_state_ids"]
    assert "cluster_flip" in fb["molcat_veto_gates"]["retired_pose_clusters"]
    assert fb["molcat_veto_gates"]["max_strain_kcal_mol"] < 8.0
    assert fb["molcat_veto_gates"]["max_pose_rmsd_angstrom"] == pytest.approx(2.0)

    # Verify VerMem provenance on measured_here records and non-promotion of non-converged records.
    measured_good = ledger.list_measurements(
        parent_id="cand_good", evidence_class="measured_here", view="active"
    )
    assert len(measured_good) == 3
    summary_sha = _sha256_file(summary_path)
    assert all(m.metadata["artifact_sha256"] == summary_sha for m in measured_good)
    assert ledger.list_measurements(parent_id="cand_diverged", evidence_class="measured_here") == []
    diverged_recs = ledger.list_measurements(parent_id="cand_diverged", view="all")
    assert all(m.evidence_class == "predicted_model" and m.metadata.get("diagnostic_only") for m in diverged_recs)

    # Verify cascade falsification and premise retirement!
    assert ledger.get_hypothesis("hyp_pose_cand_good").status == "active"
    assert ledger.get_hypothesis("hyp_pose_cand_trap").status == "falsified"
    assert ledger.get_hypothesis("hyp_pose_cand_unbind").status == "falsified"
    # Downstream hypothesis relying on hyp_pose_cand_unbind cascaded to gated!
    assert ledger.get_hypothesis("hyp_lead_cand_unbind").status == "gated"
    # Sibling hypothesis sharing prot_bad_enol cascaded to gated when prot_bad_enol was retired!
    assert ledger.get_hypothesis("hyp_pose_cand_sibling").status == "gated"
    assert ledger.list_measurements(
        parent_id="cand_sibling", evidence_class="predicted_model", view="active"
    ) == []

    # Verify disagreement resolution between literature/docking and measured_here PRISM physics!
    resolutions = {r["parent_id"]: r for r in fb["disagreement_resolutions"]}
    assert "cand_trap" in resolutions
    trap_res = resolutions["cand_trap"]
    assert trap_res["conflict_preserved"] is True
    assert trap_res["incompatible_value_averaged"] is False
    assert trap_res["selected"]["evidence_class"] == "measured_here"


def test_cat_to_origin_ledger_commit_attaches_shortlist_and_records_event(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tsv = tmp_path / "shortlist.tsv"
    tsv.write_text("parent_id\tsmiles\ncand_1\tCCO\ncand_2\tc1ccccc1\n", encoding="utf-8")
    pkg_dir = tmp_path / "pkg"
    ledger_dir = tmp_path / "ledger_c2o"

    rc = bridge_main(
        [
            "cat-to-origin",
            str(tsv),
            "--package-dir",
            str(pkg_dir),
            "--ledger-dir",
            str(ledger_dir),
            "--json",
        ]
    )
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert res["ok"] is True
    assert res["ledger_commit"]["kind"] == "sourcing_shortlist"
    assert res["ledger_commit"]["event_kind"] == "sourcing_handoff_packaged"

    ledger = WorkspaceLedger(ledger_dir)
    arts = ledger.list_artifacts(producer="molcat")
    assert len(arts) == 1
    assert arts[0].artifact_id.startswith("art_sourcing_shortlist_")
    events = ledger.list_events(kind="sourcing_handoff_packaged")
    assert len(events) == 1
    assert events[0].payload["record_count"] == 2


def test_run_dmta_campaign_end_to_end_and_cli_with_sauron_verification(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Build MolOrigin target bundle with 1 active receptor + 1 obsolete structure.
    bundle = tmp_path / "origin_bundle"
    aligned_pdb = bundle / "structures" / "experimental" / "aligned" / "P24941" / "1HCK_ref.pdb"
    aligned_pdb.parent.mkdir(parents=True)
    aligned_pdb.write_text(VALID_PDB, encoding="utf-8")
    (bundle / "run.json").write_text(
        json.dumps({"targets": ["P24941"], "mode": "inhibitor"}), encoding="utf-8"
    )
    (bundle / "dossier.json").write_text(
        json.dumps(
            {
                "activities": [
                    {
                        "candidate_id": "cand_hc_good",
                        "ic50_nm": 20.0,
                        "assay_type": "biochemical",
                        "structure_id": "1HCK",
                        "pmid": "11111111",
                    },
                    {
                        "candidate_id": "cand_esc_falsified",
                        "ic50_nm": 35.0,
                        "assay_type": "biochemical",
                        "structure_id": "1HCK",
                        "pmid": "22222222",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (bundle / "structures" / "experimental" / "index.json").write_text(
        json.dumps(
            {
                "structures": [
                    {"pdb_id": "1HCK", "status": "pdb_written"},
                    {"pdb_id": "1OLD", "status": "superseded", "superseded_by": "1HCK"},
                ],
                "alignments": [
                    {
                        "accession": "P24941",
                        "pdb_id": "1HCK",
                        "status": "reference",
                        "file": "aligned/P24941/1HCK_ref.pdb",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (bundle / "compounds").mkdir(parents=True)
    (bundle / "compounds" / "index.json").write_text(
        json.dumps(
            {
                "compounds": [
                    {"candidate_id": "cand_hc_good", "rdkit_smiles": "CCO", "identity_status": "resolved"},
                    {"candidate_id": "cand_esc_falsified", "rdkit_smiles": "CCC", "identity_status": "resolved"},
                ]
            }
        ),
        encoding="utf-8",
    )

    # 2. Round-1 MolCat 3D+H SDF spanning all 3 uncertainty zones + shared premise + high-strain trap.
    round1_sdf = tmp_path / "round1_molcat.sdf"
    round1_sdf.write_text(
        "".join(
            [
                _make_3d_h_sdf_record(
                    "cand_hc_good",
                    smiles="CCO",
                    score=-9.2,
                    uncertainty=0.2,
                    strain_kcal_mol=2.0,
                    protonation_state_id="prot_good",
                    receptor_id="1HCK",
                ),
                _make_3d_h_sdf_record(
                    "cand_hc_strained",
                    smiles="CCCO",
                    score=-9.0,
                    uncertainty=0.2,
                    strain_kcal_mol=6.8,
                    protonation_state_id="prot_good",
                    receptor_id="1HCK",
                ),
                _make_3d_h_sdf_record(
                    "cand_hc_bad_prot_sibling",
                    smiles="CCCN",
                    score=-8.9,
                    uncertainty=0.2,
                    strain_kcal_mol=2.2,
                    protonation_state_id="prot_bad_tautomer",
                    receptor_id="1HCK",
                ),
                _make_3d_h_sdf_record(
                    "cand_esc_rescued",
                    smiles="CCN",
                    score=-6.8,
                    uncertainty=0.6,
                    strain_kcal_mol=2.4,
                    protonation_state_id="prot_good",
                    receptor_id="1HCK",
                ),
                _make_3d_h_sdf_record(
                    "cand_esc_falsified",
                    smiles="CCC",
                    score=-6.9,
                    uncertainty=0.6,
                    strain_kcal_mol=5.8,
                    protonation_state_id="prot_bad_tautomer",
                    receptor_id="1HCK",
                ),
                _make_3d_h_sdf_record(
                    "cand_cheap_rej",
                    smiles="CCCl",
                    score=-2.0,
                    uncertainty=0.2,
                    strain_kcal_mol=1.5,
                    protonation_state_id="prot_good",
                    receptor_id="1HCK",
                ),
            ]
        ),
        encoding="utf-8",
    )

    # 3. PRISM MD/FEP summary evaluating the 2 grey-zone escalated candidates.
    prism_summary = tmp_path / "prism_round1_summary.json"
    prism_summary.write_text(
        json.dumps(
            {
                "method": "RBFE",
                "results": [
                    {
                        "parent_id": "cand_esc_rescued",
                        "ddg_kcal_mol": -2.75,
                        "ddg_err": 0.28,
                        "ligand_rmsd_angstrom": 1.05,
                        "contact_occupancy": 0.89,
                        "converged": True,
                    },
                    {
                        "parent_id": "cand_esc_falsified",
                        "ddg_kcal_mol": 2.95,
                        "ddg_err": 0.40,
                        "ligand_rmsd_angstrom": 5.10,
                        "contact_occupancy": 0.15,
                        "converged": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # 4. Round-2 re-design candidate respecting tightened strain & active protonation premise.
    round2_sdf = tmp_path / "round2_molcat.sdf"
    round2_sdf.write_text(
        _make_3d_h_sdf_record(
            "cand_r2_fresh",
            smiles="CC(C)O",
            score=-8.7,
            uncertainty=0.2,
            strain_kcal_mol=1.9,
            protonation_state_id="prot_good",
            receptor_id="1HCK",
        ),
        encoding="utf-8",
    )

    camp_out = tmp_path / "dmta_campaign_out"
    rc = bridge_main(
        [
            "run-campaign",
            "--output-dir",
            str(camp_out),
            "--origin-bundle",
            str(bundle),
            "--round1-input",
            str(round1_sdf),
            "--prism-summary",
            str(prism_summary),
            "--round2-input",
            str(round2_sdf),
            "--pass-threshold",
            "-7.5",
            "--fail-threshold",
            "-5.0",
            "--lower-is-better",
            "--campaign-id",
            "camp_cdk2_e2e",
            "--json",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema"] == CAMPAIGN_SCHEMA
    assert report["ok"] is True
    assert report["campaign_id"] == "camp_cdk2_e2e"
    assert report["survivor_ids"] == ["cand_esc_rescued", "cand_hc_good", "cand_r2_fresh"]

    vetoed_by_id = {v["parent_id"]: v["veto_reasons"] for v in report["vetoed_candidates"]}
    assert set(vetoed_by_id) == {
        "cand_cheap_rej",
        "cand_esc_falsified",
        "cand_hc_bad_prot_sibling",
        "cand_hc_strained",
    }
    assert "UNCERTAINTY_ROUTER_REJECT_CHEAP" in vetoed_by_id["cand_cheap_rej"]
    assert "EXCLUDED_BY_PRISM_FALSIFICATION" in vetoed_by_id["cand_esc_falsified"]
    assert any(
        r.startswith("RETIRED_PROTONATION_STATE:prot_bad_tautomer")
        for r in vetoed_by_id["cand_hc_bad_prot_sibling"]
    )
    assert "SHORTLIST_HYPOTHESIS_GATED" in vetoed_by_id["cand_hc_bad_prot_sibling"]
    assert any(
        r.startswith("EXCEEDS_TIGHTENED_MAX_STRAIN:")
        for r in vetoed_by_id["cand_hc_strained"]
    )

    # Verify Sauron independent deliverable audit receipt and self-hash integrity.
    sauron = report["sauron_receipt"]
    assert sauron["passed"] is True
    assert sauron["defects"] == []
    assert verify_evidence_receipt(sauron)["ok"] is True

    # Re-running Sauron independently on disk after campaign completion must also pass 100%.
    re_audit = audit_deliverable_evidence(
        report["deliverable_path"],
        ledger_dir=report["ledger_dir"],
    )
    assert re_audit["passed"] is True
    assert re_audit["defects"] == []
    assert report["stages"]["cat_to_origin"]["ok"] is True

    # Programmatic run_dmta_campaign invocation also succeeds and catches tampering if altered.
    direct_report = run_dmta_campaign(
        output_dir=tmp_path / "dmta_direct_out",
        round1_candidates=[round2_sdf],
        receptor_pdb=aligned_pdb,
        pass_threshold=-7.5,
        fail_threshold=-5.0,
        higher_is_better=False,
    )
    assert direct_report["ok"] is True
    assert direct_report["survivor_ids"] == ["cand_r2_fresh"]
