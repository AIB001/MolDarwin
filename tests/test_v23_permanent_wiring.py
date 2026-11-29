"""Tests for MolDarwin v2.3 permanent three-pillar capability wiring.

Verifies portable, self-discovering infrastructure (zero hardcoded single-run paths):
  1. Symlink-penetrating CADD executable discovery, isolated ADMET-AI worker discovery,
     shared SQLite building-block catalog discovery, and forbidden-GPU exclusion.
  2. One-call MolCat -> Design Brain bridge (isolated ADMET-AI subprocess with CPU-only
     CUDA_VISIBLE_DEVICES='', real ADMET-backed MPO upgrading herg/solubility sources,
     auto-discovered catalog_db='auto', and purchasable nearest-neighbor rescue).
  3. PoseBusters 3D pose-qualification wiring in preflight + prism_gen.
  4. MolOrigin source-integrity disguised HTML/CAPTCHA payload rejection.
"""

from __future__ import annotations

import gzip
import stat
import sys

import pytest

from moldarwin.data.source_archive import (
    inspect_scientific_payload,
    verify_downloaded_data_file,
)
from moldarwin.design import (
    MOLCAT_BRIDGE_SCHEMA,
    find_purchasable_analogs,
    profile_candidates_with_molcat,
    run_admet_ai_predictions,
    score_drug_design_mpo,
)
from moldarwin.doctor import diagnose
from moldarwin.evolve import (
    build_building_block_index,
    enumerate_reaction_analogs,
)
from moldarwin.physics import (
    qualify_generated_poses,
    run_posebusters_check,
    validate_complex_handoff,
)
from moldarwin.runtime.environment import (
    ENV_ADMET_PYTHON,
    ENV_CATALOG_DB,
    ENV_EXTRA_BIN_DIRS,
    ENV_RUNTIME_ROOT,
    discover_capability_assets,
    find_cadd_executable,
    format_environment_card,
    probe_environment,
)


def _make_executable(path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def test_permanent_environment_discovery_and_doctor_assets(tmp_path, monkeypatch):
    # 1. Fake runtime root with gnina binary + isolated admet-venv python + catalog SQLite
    rt = tmp_path / "runtime"
    gnina_bin = rt / "gnina" / "gnina"
    _make_executable(gnina_bin, "#!/bin/sh\necho gnina-mock\n")

    extra_bin = tmp_path / "extra_bins"
    propka_bin = extra_bin / "propka3"
    _make_executable(propka_bin, "#!/bin/sh\necho propka-mock\n")

    fake_admet_py = rt / "admet-venv" / "bin" / "python"
    _make_executable(fake_admet_py, "#!/bin/sh\nexit 0\n")

    # Build real miniature SQLite catalog
    smi_gz = tmp_path / "supplier.smi.gz"
    with gzip.open(smi_gz, "wt", encoding="utf-8") as fh:
        fh.write("Nc1cccn2ncnc12 SUP-CORE-1\nCOc1ccc(Cl)cc1S(=O)(=O)Cl SUP-SC-1\n")
    db_path = tmp_path / "catalogs" / "mcule_bb.sqlite"
    build_building_block_index(smi_gz, db_path)

    monkeypatch.setenv(ENV_RUNTIME_ROOT, str(rt))
    monkeypatch.setenv(ENV_EXTRA_BIN_DIRS, str(extra_bin))
    monkeypatch.setenv(ENV_CATALOG_DB, str(db_path))
    monkeypatch.delenv(ENV_ADMET_PYTHON, raising=False)

    assert find_cadd_executable("gnina") == str(gnina_bin)
    assert find_cadd_executable("propka3") == str(propka_bin)

    assets = discover_capability_assets()
    assert assets["admet_ai"]["available"] is True
    assert assets["admet_ai"]["mode"] == "isolated_worker"
    assert assets["admet_ai"]["isolated_python"] == str(fake_admet_py.resolve())
    assert assets["default_catalog_db"] == str(db_path.resolve())
    assert assets["catalogs"][0]["compounds_indexed"] == 2

    env = probe_environment(work_dir=tmp_path)
    assert "gnina" in env["engines_cli"]
    assert "propka3" in env["engines_cli"]
    assert "admet_ai(isolated)" in env["engines_py"]
    card = format_environment_card(env)
    assert "assets:" in card
    assert "admet_ai=isolated_worker" in card
    assert "catalog=mcule_bb(2)" in card

    doc = diagnose()
    assert doc["readiness"]["admet_ai"] is True
    assert doc["readiness"]["building_block_catalog"] is True
    assert "gnina" in doc["cadd_executables"]


def test_molcat_bridge_isolated_admet_worker_catalog_auto_and_analog_rescue(tmp_path, monkeypatch):
    # Create a miniature supplier catalog containing a close analog of C26-A2 / A0200
    smi_gz = tmp_path / "mcule_test.smi.gz"
    rows = [
        "Nc1cccn2ncnc12 MCULE-AMINE-1",
        "COc1ccc(Cl)cc1S(=O)(=O)Cl MCULE-SC-A2",
        "CCOc1ccc(F)cc1S(=O)(=O)Cl MCULE-SC-F",
        "COc1ccc(Cl)cc1S(=O)(=O)Nc1cccn2ncnc12 MCULE-EXACT-A2",
        "CCOc1ccc(F)cc1S(=O)(=O)Nc1cccn2ncnc12 MCULE-ANALOG-A0200",
    ]
    with gzip.open(smi_gz, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(rows) + "\n")
    db_path = tmp_path / "mcule_bb.sqlite"
    build_building_block_index(smi_gz, db_path, max_mw=450.0, max_clogp=5.0)

    # Create a real executable isolated-worker stub that verifies CUDA_VISIBLE_DEVICES=""
    # and outputs valid ADMET-AI JSON schema
    worker_py = tmp_path / "fake_admet_python"
    worker_script = f"""#!{sys.executable}
import json, os, sys
# Consume -c <code> and read JSON SMILES from stdin
payload = json.loads(sys.stdin.read())
assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", f"expected CPU-only, got {{os.environ.get('CUDA_VISIBLE_DEVICES')!r}}"
rows = []
for idx, smi in enumerate(payload.get("smiles", [])):
    if idx == 0:
        rows.append({{"hERG": 0.72, "Solubility_AqSolDB": -5.8, "DILI": 0.81, "AMES": 0.12, "Caco2_Wang": -5.1}})
    else:
        rows.append({{"hERG": 0.14, "Solubility_AqSolDB": -3.1, "DILI": 0.18, "AMES": 0.09, "Caco2_Wang": -4.6}})
print("startup banner line ignored by parser")
print(json.dumps({{"version": "2.0.0-stub", "rows": rows}}))
"""
    _make_executable(worker_py, worker_script)

    monkeypatch.setenv(ENV_CATALOG_DB, str(db_path))
    monkeypatch.setenv(ENV_ADMET_PYTHON, str(worker_py))

    # 1. catalog_db="auto" in enumerate_reaction_analogs pulls verified sulfonyl chlorides automatically
    enum = enumerate_reaction_analogs(
        core_smiles="Nc1cccn2ncnc12",
        reaction_name="sulfonamidation",
        catalog_db="auto",
        max_products=10,
    )
    assert enum["core_catalog_verified"] is True
    assert enum["product_count"] == 2
    assert all(p["catalog_verified_partners"] == 2 for p in enum["products"])

    # 2. Isolated ADMET-AI worker executes cleanly on CPU and upgrades MPO provenance
    a0200_smiles = "CCOc1cc(F)c(C)cc1S(=O)(=O)Nc1cccn2nc(F)nc12"
    c26_a2_smiles = "COc1ccc(Cl)cc1S(=O)(=O)Nc1cccn2ncnc12"
    admet = run_admet_ai_predictions([c26_a2_smiles, a0200_smiles])
    assert admet["status"] == "ran"
    assert admet["mode"] == "isolated_worker"
    assert admet["version"] == "2.0.0-stub"
    assert admet["predictions"][0]["endpoints"]["herg_prob"] == pytest.approx(0.72)

    # 3. Purchasable nearest-neighbor rescue finds MCULE-ANALOG-A0200 for virtual A0200!
    purch = find_purchasable_analogs([c26_a2_smiles, a0200_smiles], catalog_db="auto", min_tanimoto=0.45)
    assert purch["status"] == "ran"
    assert purch["results"][0]["exact_match"] is True
    assert purch["results"][0]["exact_supplier_ids"] == ["MCULE-EXACT-A2"]
    assert purch["results"][1]["exact_match"] is False
    assert any(n["supplier_id"] == "MCULE-ANALOG-A0200" for n in purch["results"][1]["nearest_purchasable"])

    # 4. One-call profile_candidates_with_molcat feeds real ADMET + catalog rescue into MPO
    prof = profile_candidates_with_molcat(
        [
            {"id": "C26_A2", "smiles": c26_a2_smiles, "target_dg_kcal": -6.9},
            {"id": "A0200", "smiles": a0200_smiles, "target_dg_kcal": -7.8, "catalog_verified_partners": 0},
        ],
        mpo_profile="oral",
        catalog_db="auto",
        min_tanimoto=0.45,
    )
    assert prof["schema"] == MOLCAT_BRIDGE_SCHEMA
    assert prof["backend_status"]["admet_ai"] == "ran"
    assert prof["backend_status"]["purchasable_catalog"] == "ran"
    # C26_A2 got high hERG (0.72) + high DILI (0.81) + low solubility (-5.8) from stub -> penalized!
    c0, c1 = prof["candidates"]
    assert c0["herg_risk"] == "high"
    assert c0["herg_source"] == "admet_ai"
    assert c0["solubility_source"] == "admet_ai"
    assert c1["herg_risk"] == "low"
    assert c1["mpo_score"] > c0["mpo_score"]
    assert any(n["supplier_id"] == "MCULE-ANALOG-A0200" for n in c1["nearest_purchasable"])

    # 5. Without ADMET annotations, score_drug_design_mpo falls back honestly to rdkit_heuristic
    plain = score_drug_design_mpo(c26_a2_smiles)
    assert plain["herg_source"] == "rdkit_heuristic"
    assert plain["solubility_source"] == "rdkit_esol"


def test_posebusters_3d_preflight_and_molorigin_disguised_html_guard(tmp_path, monkeypatch):
    # Minimal 3D receptor PDB & ligand SDF
    rec_pdb = tmp_path / "rec.pdb"
    rec_pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
        "ATOM      2  N   ALA A   1       3.500   0.000   0.000  1.00 20.00           N\n"
        "END\n",
        encoding="utf-8",
    )
    lig_sdf = tmp_path / "lig.sdf"
    lig_sdf.write_text(
        "LIG1\n"
        "  RDKit          3D\n\n"
        "  2  1  0  0  0  0  0  0  0  0999 V2000\n"
        "    2.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    2.0000    1.5000    1.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0\n"
        "M  END\n"
        "$$$$\n",
        encoding="utf-8",
    )

    # Mock PoseBusters failing bond_lengths -> validate_complex_handoff & qualify_generated_poses MUST reject!
    monkeypatch.setattr(
        "moldarwin.physics.preflight.run_posebusters_check",
        lambda rec, lig, config="dock": {
            "schema": "moldarwin-posebusters-check/1",
            "status": "ran",
            "config": config,
            "posebusters_version": "0.6.0-mock",
            "passed_all": False,
            "checks_evaluated": 18,
            "failed_checks": ["bond_lengths", "aromatic_ring_flatness"],
            "checks": {"bond_lengths": False, "aromatic_ring_flatness": False},
        },
    )
    vh = validate_complex_handoff(rec_pdb, lig_sdf, origin="prism_gen", run_posebusters=True)
    assert vh["ready"] is False
    assert any(b["code"] == "F_POSEBUSTERS_GEOMETRY_FAILED" for b in vh["blocking_issues"])

    q = qualify_generated_poses(rec_pdb, [lig_sdf], run_posebusters="auto")
    assert q["ready_count"] == 0
    assert q["rejected_count"] == 1
    assert "F_POSEBUSTERS_GEOMETRY_FAILED" in q["rejected"][0]["reasons"]

    # Direct check when unmocked reports either ran or honest unavailable
    monkeypatch.undo()
    direct_pb = run_posebusters_check(rec_pdb, lig_sdf)
    assert direct_pb["status"] in {"ran", "unavailable", "failed"}

    # MolOrigin disguised HTML/CAPTCHA detection
    poison = tmp_path / "NIHMS1743014-supplement.xls"
    poison.write_text(
        "<!DOCTYPE html><html><body><div class='g-recaptcha'>Verify you are human</div></body></html>",
        encoding="utf-8",
    )
    bad = verify_downloaded_data_file(poison)
    assert bad["valid_scientific_payload"] is False
    assert bad["disguised_html_detected"] is True

    # Real CSV passes cleanly; 404 HTML error page is not falsely treated as disguised 200 data
    real_csv = tmp_path / "assays.csv"
    real_csv.write_text("compound,kd_uM\nC26-A2,9.0\n", encoding="utf-8")
    assert verify_downloaded_data_file(real_csv)["valid_scientific_payload"] is True
    assert inspect_scientific_payload(
        "https://example.org/file.xls", b"<!DOCTYPE html><html>404</html>", status_code=404
    )["disguised_html"] is False
