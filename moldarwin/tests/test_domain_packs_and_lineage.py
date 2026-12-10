"""Tests for scientific Domain Packs, conscious pack routing/isolation, and hash-chained RSI lineage."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from md_harness.host import (
    append_lineage_generation,
    find_repo_root,
    install_profile,
    list_packs,
    list_profiles,
    load_pack_lineage,
    route_domain_pack,
    run_doctor,
    verify_lineage_chain,
)
from md_harness.host.cli import main as host_cli_main
from md_harness.host.installer import MAX_ENTRY_DOC_LINES
from md_harness.host.packs import load_executor_profile
from md_harness.instruments.sar import _GENERIC_DRUG_DECOYS
from md_harness.rsi.cli import main as rsi_cli_main
from md_harness.rsi.episode import EpisodeBundle
from md_harness.rsi.lineage import diagnose_pack_episodes, render_pack_lineage

FORBIDDEN_CORE_STRINGS = (
    "/tmp/task_description.txt",
    "smdd-admet",
    "smdd-boltz",
    "lead-rounds",
    "next_assay",
)


def test_all_five_domain_packs_valid_smdd_free_and_chain_verified() -> None:
    root = find_repo_root()
    packs = list_packs(repo_root=root)
    assert [p.pack_id for p in packs] == [
        "pack-fbdd",
        "pack-lead-optimization",
        "pack-ligand-sar",
        "pack-pocket-mapping",
        "pack-scaffold-hopping",
    ]
    for pk in packs:
        pack_text = pk.pack_path.read_text(encoding="utf-8")
        skill_text = pk.skill_path.read_text(encoding="utf-8")
        for forbidden in FORBIDDEN_CORE_STRINGS:
            assert forbidden not in pack_text, f"{forbidden!r} leaked into {pk.pack_path}"
            assert forbidden not in skill_text, f"{forbidden!r} leaked into {pk.skill_path}"
        lineage = load_pack_lineage(pk.pack_id, repo_root=root)
        assert len(lineage) >= 2
        chain = verify_lineage_chain(lineage)
        assert chain["valid"] is True, chain["errors"]

    doc = run_doctor(repo_root=root)
    assert doc["ok"] is True, doc["errors"]
    assert len(doc["packs"]) == 5
    for pk_rep in doc["packs"]:
        assert pk_rep["ok"] is True
        assert pk_rep["entry_lines"]["codex"] < MAX_ENTRY_DOC_LINES
        assert pk_rep["entry_lines"]["claude"] < MAX_ENTRY_DOC_LINES


def test_domain_pack_routing_selects_exact_pack_for_all_five_modalities() -> None:
    cases = [
        (
            ["actives.smi", "inactives.smi", "protein.fasta"],
            "solution.py",
            "Write check_pharmacophore(smiles) for active molecules and inactive molecules.",
            "pack-ligand-sar",
        ),
        (
            ["receptor.pdb"],
            "solution.csv",
            "Binding pocket center at (1,2,3) with pocket radius 12 A. Identify 3 conserved pharmacophoric points.",
            "pack-pocket-mapping",
        ),
        (
            ["complex.pdb", "reference.sdf"],
            "solution.smi",
            "Design a different scaffold (Bemis-Murcko MCS < 0.65, Tanimoto similarity must be < 0.5) that maintains the same binding interactions.",
            "pack-scaffold-hopping",
        ),
        (
            ["complex.pdb", "reference.sdf"],
            "solution.smi",
            "Optimize the following properties: decrease by at least 0.1 while holding these properties approximately constant. Tanimoto similarity to reference: >= 0.7.",
            "pack-lead-optimization",
        ),
        (
            ["pocket.pdb", "fragment_0.sdf", "fragment_1.sdf"],
            "solution.smi",
            "Design a molecule that covalently links all fragments with fragment 3D pose RMSD < 2.0 A.",
            "pack-fbdd",
        ),
    ]
    for inputs, deliv, brief, expected in cases:
        res = route_domain_pack(input_files=inputs, deliverable=deliv, brief_text=brief)
        assert res["ok"] is True
        assert res["pack_id"] == expected, f"Expected {expected}, got {res}"
        assert res["margin_over_runner_up"] > 0.0


def test_pack_scoped_install_eliminates_cross_domain_noise(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ws = tmp_path / "sar_ws"
    manifest = install_profile("codex", "lead-smdd", ws, pack_name="pack-ligand-sar")
    assert manifest["pack_id"] == "pack-ligand-sar"
    assert manifest["pack_generation"] == "v3_xover"
    assert manifest["skills"] == [
        "problem-framing",
        "budgeted-experiment-design",
        "falsification-and-delivery",
        "pack-ligand-sar",
    ]
    agents = (ws / "AGENTS.md").read_text(encoding="utf-8")
    assert "Active Domain Pack" in agents
    assert "pack-ligand-sar" in agents
    assert "md-sar validate" in agents
    assert "md-pocket" not in agents
    assert "md-fragment" not in agents
    assert (ws / ".md_harness" / "active_pack.json").is_file()

    # CLI list-packs & route smoke test
    assert host_cli_main(["list-packs", "--json"]) == 0
    out_lp = json.loads(capsys.readouterr().out)
    assert out_lp["ok"] is True
    assert len(out_lp["packs"]) == 5

    assert host_cli_main(["route", "--input", "actives.smi", "--deliverable", "solution.py", "--json"]) == 0
    out_rt = json.loads(capsys.readouterr().out)
    assert out_rt["pack_id"] == "pack-ligand-sar"


def test_rsi_pack_diagnosis_lineage_and_tamper_detection(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def _ep(tid: str, passed: bool, wall: float, fail: tuple[str, ...] = ()) -> EpisodeBundle:
        return EpisodeBundle(
            schema="md-episode/1",
            episode_id=f"ep-{tid}-{passed}",
            task_id=tid,
            profile="lead-smdd",
            harness_version="0.9",
            status="passed" if passed else "failed",
            passed=passed,
            deliverable_sha256="abc",
            cost={"wall_s": wall},
            failures=fail,
            trace_path="/tmp/trace.jsonl",
        )

    base = [
        _ep("smdd_001_A_0", True, 100.0),
        _ep("smdd_001_B_0", False, 120.0, ("low_recall",)),
        _ep("smdd_002_C_0", False, 150.0, ("missed_point",)),
    ]
    cand = [
        _ep("smdd_001_A_0", False, 140.0, ("low_specificity",)),
        _ep("smdd_001_B_0", False, 130.0, ("low_specificity",)),
        _ep("smdd_002_C_0", True, 130.0),
    ]
    diag = diagnose_pack_episodes(cand, baseline_episodes=base)
    by_p = {p["pack_id"]: p for p in diag["packs"]}
    assert by_p["pack-ligand-sar"]["paired"]["net_gain"] == -1
    assert by_p["pack-ligand-sar"]["top_failures"][0]["failure"] == "low_specificity"
    assert by_p["pack-pocket-mapping"]["paired"]["net_gain"] == 1

    # CLI lineage verification on live repo
    assert rsi_cli_main(["lineage", "--json"]) == 0
    lin_out = json.loads(capsys.readouterr().out)
    assert lin_out["all_chains_valid"] is True
    assert lin_out["pack_count"] == 5

    # Copy repo packs into tmp_path to test append_lineage_generation + tamper detection
    fake_root = tmp_path / "repo"
    src_root = find_repo_root()
    shutil.copytree(src_root / "profiles", fake_root / "profiles")
    shutil.copytree(src_root / "skills", fake_root / "skills")
    shutil.copytree(src_root / "packs", fake_root / "packs")

    rec = append_lineage_generation(
        "pack-ligand-sar",
        generation="gen2",
        verdict="ADMIT",
        diagnosis="Synthetic gen2 test",
        mutations={"track_b_skill": ["test"]},
        update_pack_manifest=True,
        repo_root=fake_root,
    )
    assert rec["generation"] == "gen2"
    rep_ok = render_pack_lineage(pack_id="pack-ligand-sar", repo_root=fake_root)
    assert rep_ok["all_chains_valid"] is True
    assert rep_ok["packs"][0]["current_generation"] == "gen2"

    # Tamper with lineage.jsonl and confirm hash chain catches it
    lin_file = fake_root / "packs" / "pack-ligand-sar" / "lineage.jsonl"
    tampered = lin_file.read_text(encoding="utf-8").replace("Synthetic gen2 test", "Tampered diagnosis")
    lin_file.write_text(tampered, encoding="utf-8")
    rep_bad = render_pack_lineage(pack_id="pack-ligand-sar", repo_root=fake_root)
    assert rep_bad["all_chains_valid"] is False


def test_expanded_decoy_panel_has_at_least_60_diverse_drugs() -> None:
    assert len(_GENERIC_DRUG_DECOYS) >= 60
    names = [n for n, _ in _GENERIC_DRUG_DECOYS]
    assert len(names) == len(set(names))


def test_route_ood_exclusion_score_and_margin_gates() -> None:
    normal = route_domain_pack(
        input_files=["actives.smi"], deliverable="solution.py", brief_text=""
    )
    assert normal["route_status"] == "SPANNED_MATCH"
    assert normal["pack_id"] == "pack-ligand-sar"
    assert normal["fallback_profile"] is None
    assert normal["ood_reasons"] == []

    tied = route_domain_pack(
        input_files=["complex.pdb", "reference.sdf"],
        deliverable="solution.smi",
        brief_text="Design a different scaffold and optimize the following properties.",
    )
    assert tied["route_status"] == "OOD_UNSPANNED"
    assert tied["pack_id"] is None
    assert tied["fallback_profile"] == "lead-e2e"
    assert any(reason.startswith("MARGIN_BELOW_MIN:") for reason in tied["ood_reasons"])

    excluded = route_domain_pack(
        input_files=["actives.smi", "inactives.smi"],
        deliverable="solution.py",
        brief_text=(
            "Write check_pharmacophore for active molecules and inactive molecules "
            "that does not depend on a PROTAC degrader."
        ),
    )
    assert excluded["route_status"] == "OOD_UNSPANNED"
    assert excluded["pack_id"] is None
    assert "EXCLUSION_PREDICATE:protac" in excluded["ood_reasons"]

    no_signal = route_domain_pack(
        input_files=["notes.txt"], deliverable="report.pdf", brief_text=""
    )
    assert no_signal["route_status"] == "OOD_UNSPANNED"
    assert "NO_MODALITY_OR_BRIEF_SIGNAL" in no_signal["ood_reasons"]


def test_route_required_basis_gate_from_manifest(tmp_path: Path) -> None:
    src_root = find_repo_root()
    fake_root = tmp_path / "repo"
    for sub in ("profiles", "skills", "packs"):
        shutil.copytree(src_root / sub, fake_root / sub)

    pack_path = fake_root / "packs" / "pack-fbdd" / "pack.json"
    manifest = json.loads(pack_path.read_text(encoding="utf-8"))
    manifest["routing"]["required_basis"] = ["crystal engineering"]
    pack_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    inputs = ["pocket.pdb", "fragment_0.sdf", "fragment_1.sdf"]
    brief = (
        "Design a molecule that covalently links all fragments with "
        "fragment 3D pose RMSD < 2.0 A."
    )
    blocked = route_domain_pack(
        input_files=inputs, deliverable="solution.smi", brief_text=brief, repo_root=fake_root
    )
    assert blocked["route_status"] == "OOD_UNSPANNED"
    assert any(reason.startswith("MISSING_REQUIRED_BASIS:") for reason in blocked["ood_reasons"])

    manifest["routing"]["required_basis"] = ["fragment"]
    pack_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    allowed = route_domain_pack(
        input_files=inputs, deliverable="solution.smi", brief_text=brief, repo_root=fake_root
    )
    assert allowed["route_status"] == "SPANNED_MATCH"
    assert allowed["pack_id"] == "pack-fbdd"


def test_all_pack_manifests_declare_conservative_ood_routing() -> None:
    required_predicates = {"covalent warhead", "protac", "molecular glue", "macrocycle"}
    for pack in list_packs(repo_root=find_repo_root()):
        assert pack.routing_min_score > 0.0
        assert pack.routing_min_margin > 0.0
        assert required_predicates <= set(pack.routing_exclusion_predicates)
        routing = pack.to_dict()["routing"]
        assert routing["exclusion_predicates"] == list(pack.routing_exclusion_predicates)
        assert routing["min_score"] == pack.routing_min_score
        assert routing["min_margin"] == pack.routing_min_margin
        assert "required_basis" in routing


def test_ease_executor_profiles_load_and_stay_out_of_profile_listing() -> None:
    root = find_repo_root()
    deepseek = load_executor_profile("deepseek-v4.1-flash-1017", repo_root=root)
    gpt = load_executor_profile("gpt-6.2-sol", repo_root=root)
    assert deepseek["schema"] == "md-executor-profile/1"
    assert deepseek["model"] == "deepseek-v4.1-flash-1017"
    assert deepseek["default_reasoning_effort"] == "high"
    assert "high" in deepseek["reasoning_efforts"]
    assert gpt["model"] == "gpt-6.2-sol"
    assert gpt["supports_tools"] is True
    assert gpt["ease"]["max_turns"] >= deepseek["ease"]["max_turns"]

    with pytest.raises(FileNotFoundError):
        load_executor_profile("does-not-exist", repo_root=root)

    # Executor profiles live under profiles/executors/ and must not become harness profiles.
    assert len(list_profiles(repo_root=root)) == 6
