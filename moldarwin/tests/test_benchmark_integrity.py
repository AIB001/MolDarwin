"""Synthetic benchmark replay only. No external programs or real campaign inputs."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "benchmarks"


def load_script(name):
    spec = importlib.util.spec_from_file_location(Path(name).stem, ROOT / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def no_jobs(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail(f"unexpected command: {a}"))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setenv("MOL_LAB_ROOT", str(tmp_path))
    monkeypatch.setenv("MOL_LAB_VAULT_ROOT", str(tmp_path))


@pytest.fixture
def fep():
    return load_script("tier3-physics-fep/run_tier3_rbfe_fep.py")


def record(start="A", end="B", value=-1.0, **updates):
    return {
        "from_id": start, "to_id": end, "converged": True, "ddg_kcal_mol": value,
        "ddg_err_kcal_mol": 0.2, "phase_space_overlap": 0.03, "bound_min_overlap": 0.03,
        "unbound_min_overlap": 0.12, "hysteresis_kcal_mol": 0.0,
        "bound_hysteresis_kcal_mol": 0.1, "unbound_hysteresis_kcal_mol": 0.1,
        "topology_l0_audit": {"passed": True}, "physics_l0_plus_audit": {"passed": True},
        **updates,
    }


def run_edge(fep, tmp_path):
    return fep.run_fep_edge(
        receptor_pdb=tmp_path / "rec", lig_a_id="A", lig_a_mol2=tmp_path / "a", lig_b_id="B",
        lig_b_mol2=tmp_path / "b", edge_dir=tmp_path, gpu_id=0, window_ns=0.5, n_windows=2,
        omp_threads=1, mol_lab=tmp_path, ledger_dir=tmp_path / "ledger", exp_ddg=-1.25,
        verify_protonation_ph=None,
    )


@pytest.mark.parametrize("raw", [
    None, "{", "null", "[]", '{"records":[]}', '{"records":[null]}',
    '{"converged":false,"converged":true}',
    json.dumps({"records": [record(), record(quality_passed=False)]}),
    json.dumps({"records": [record()], "results": [record(quality_passed=False)]}),
    json.dumps({"records": [{"converged": True, "ddg_kcal_mol": -1, "quality_passed": False}]}),
])
def test_bad_cache_is_terminal(fep, tmp_path, raw):
    if raw is None:
        (tmp_path / "GMX_PROLIG_FEP").mkdir()
    else:
        (tmp_path / "prism_fep_summary.json").write_text(raw)
    result = run_edge(fep, tmp_path)
    assert result["resumed_from_summary"] and result["validation_status"] == "incomplete"
    assert not result["topology_l0_passed"] and not result["l0_passed"]


@pytest.mark.parametrize("changes", [
    {}, {"converged": "true"}, {"quality_passed": False}, {"control_gate_passed": False},
    {"metadata": {"diagnostic_only": True}}, {"metadata": {"quality_passed": False}},
    {"validated": False}, {"control_gate": {"passed_gate": False}},
    {"protonation_audit": {"any_charge_mismatch": True}}, {"patch_info": {"topology_l0_passed": False}},
    {"physics_l0_plus_audit": {"passed": True, "charge_audit": {"passed": False}}},
    {"forward_reverse_consistency": {"passed": True, "max_disagreement_kcal_mol": 2}},
    {"topology_l0_audit": {}}, {"physics_l0_plus_audit": {"passed": False}},
    {"topology_l0_passed": False}, {"ddg_err_kcal_mol": 0}, {"ddg_kcal_mol": True},
    {"ddg_kcal_mol": float("nan")}, {"bound_min_overlap": 0.02}, {"unbound_min_overlap": None},
    {"hysteresis_kcal_mol": -2}, {"from_id": "C"}, {"to_id": None},
    {"bound_hysteresis_kcal_mol": 3, "unbound_hysteresis_kcal_mol": 3},
])
def test_fresh_and_cached_share_quality_gate(fep, tmp_path, changes, monkeypatch):
    from prism import physics_readout as phys

    monkeypatch.setattr(phys, "preflight_fep_edge_and_suggest_bridge", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(fep, "_patch_fep_for_blackwell", lambda *a, **k: {})

    def fake_run(cmd, **kwargs):
        if "readout" in cmd:
            (tmp_path / "prism_fep_summary.json").write_text(json.dumps({"records": [record(**changes)]}))

    monkeypatch.setattr(fep, "_run", fake_run)
    fresh = run_edge(fep, tmp_path)
    monkeypatch.setattr(fep, "_run", lambda *a, **k: pytest.fail("cache launched work"))
    cached = run_edge(fep, tmp_path)
    for key in ("quality_passed", "l0_passed", "validation_status", "rejection_reasons", "missing_diagnostics"):
        assert fresh[key] == cached[key]
    assert cached["l0_passed"] is (not changes)
    if "bound_hysteresis_kcal_mol" in changes:
        assert cached["bound_hysteresis_kcal_mol"] == cached["unbound_hysteresis_kcal_mol"] == 3
        assert cached["time_split_drift_kcal_mol"] == 0 and cached["time_split_passed"] is False


def test_readout_failed_after_writing_summary_does_not_pass_on_resume(fep, tmp_path, monkeypatch):
    from prism import physics_readout as phys

    monkeypatch.setattr(phys, "preflight_fep_edge_and_suggest_bridge", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(fep, "_patch_fep_for_blackwell", lambda *a, **k: {})

    def failed_readout(cmd, **kwargs):
        if "readout" in cmd:
            (tmp_path / "prism_fep_summary.json").write_text(json.dumps({"records": [record()]}))
            raise RuntimeError("interrupted readout")

    monkeypatch.setattr(fep, "_run", failed_readout)
    with pytest.raises(RuntimeError, match="interrupted readout"):
        run_edge(fep, tmp_path)
    monkeypatch.setattr(fep, "_run", lambda *a, **k: pytest.fail("cache launched work"))
    result = run_edge(fep, tmp_path)
    assert not result["l0_passed"] and result["validation_status"] == "incomplete"


def test_prism_summary_preserves_source_veto(fep, tmp_path):
    from prism import physics_readout as phys

    rows = [record()]
    net = phys.analyze_fep_network(rows, anchor_ligand="A")
    summary = phys.compile_prism_bridge_summary(fep_edges=rows, fep_network=net)
    path = tmp_path / "prism_fep_summary.json"
    path.write_text(json.dumps(summary))
    assert run_edge(fep, tmp_path)["l0_passed"]
    summary["records"][0]["metadata"]["edge_sources"][0]["quality_passed"] = False
    path.write_text(json.dumps(summary))
    assert not run_edge(fep, tmp_path)["l0_passed"]


def test_triangle_selection_and_batch_stop_before_preparation(fep, tmp_path, monkeypatch):
    graph = [(a, b, 0.8) for a, b in ("CA", "AB", "BC", "AD", "DB")]
    assert fep._select_best_triangle(graph[::-1]) == [("A", "B"), ("B", "C"), ("C", "A")]
    path = tmp_path / "edge_B_to_C"
    path.mkdir()
    (path / "prism_fep_summary.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", ["fep", "--target", "fixture", "--out-dir", str(tmp_path)])
    for labels in ({"A": 1, "B": 1, "C": 1, "D": 999}, {"D": 1}):
        monkeypatch.setattr(fep, "_load_target_data", lambda *args, data=labels: (tmp_path, data, graph))
        fep.main()
        report = json.loads((tmp_path / "tier3_rbfe_cycle_report.json").read_text())
        assert report["skipped_due_to_invalid_cache"] == ["A->B", "C->A"]
        assert report["n_attempted"] == report["n_rejected"] == report["n_incomplete"] == 1
        assert report["n_completed"] == report["n_validated"] == 0
        assert report["mue_kcal_mol"] is report["mle_rmse_kcal_mol"] is None


def test_network_tests_are_independent(fep):
    def evaluate(*edges):
        return fep.rbfe_quality.evaluate_edges([{**e, "exp_ddg_kcal_mol": 0} for e in edges])

    single = evaluate(record())
    for name in ("cycle_closure", "replicate_consistency", "forward_reverse_consistency"):
        assert single[name]["passed"] is None
    repeat = evaluate(record(run_id="r1"), record(value=2, run_id="r2"))
    reverse = evaluate(record(), record("B", "A"))
    for result, test in [(repeat, "replicate_consistency"), (reverse, "forward_reverse_consistency")]:
        assert result[test]["passed"] is False and result["cycle_closure"]["passed"] is None
        assert result["n_validated"] == 0 and result["mue_kcal_mol"] is None
    cycle = evaluate(record("C", "A"), record(), record("B", "C"))
    assert cycle["cycle_closure_error_kcal_mol"] == 3 and cycle["cycle_closure"]["passed"] is False
    assert cycle["n_rejected"] == 3 and cycle["cycle_closure_mle"]["edges"] == []
    replay = fep.rbfe_quality.evaluate_edges(cycle["edges"])
    assert replay["cycle_closure"] == cycle["cycle_closure"] and replay["n_l0_passed"] == 0
    closed = evaluate(record("C", "A", 2), record(), record("B", "C"))
    assert closed["cycle_closure"]["passed"] and closed["n_validated"] == 3


def test_both_aggregate_cohorts_recompute_gates_and_errors(tmp_path):
    aggregate = load_script("aggregate_nmi_results.py")
    edges = [record(), record("B", "C", value=90, quality_passed=False), record("C", "D", bound_min_overlap=None), {}]
    for cohort in ("tier3_rbfe_minpert_v3", "tier3_rbfe_prod05ns_v4"):
        target = tmp_path / cohort / "fixture"
        target.mkdir(parents=True)
        payload = {"edges": [dict(e, exp_ddg_kcal_mol=1, abs_error_kcal_mol=0, l0_passed=True) for e in edges]}
        (target / "tier3_rbfe_cycle_report.json").write_text(json.dumps(payload))
    out = aggregate.collect_tier3(tmp_path)
    for name in ("rbfe_cycles", "rbfe_cycles_prod05ns_v4"):
        result = out[name]
        assert result["n_attempted"] == 4 and result["n_completed"] == result["n_rejected"] == 3
        assert result["n_validated"] == result["n_l0_passed"] == 1 and result["n_incomplete"] == 2
        assert result["l0_passed_mue_kcal_mol"] == result["l0_passed_rmse_kcal_mol"] == 2


@pytest.fixture
def rescore():
    return load_script("tier2-virtual-screening/rescore_tier2_litpcba_v2.py")


def screen_fixture(tmp_path, rescore, *, budget=0):
    directory = tmp_path / "tier2_litpcba_v1" / "fixture"
    directory.mkdir(parents=True)
    active = [(x, "C") for x in "BCDE"]
    inactive = [(x, "C") for x in "AFGHIJ"]
    pool = rescore.tier2_pool.register(directory, "fixture", active, inactive, budget)
    original = {"target": "fixture", **rescore.tier2_pool.receipt(pool), "execution_ok": True,
                "shortcut_audit": {"challenged": False}}
    (directory / "tier2_summary.json").write_text(json.dumps(original))
    return directory, pool


def test_live_to_rescore_to_master_one_of_four(tmp_path, rescore, monkeypatch):
    driver = load_script("tier2-virtual-screening/run_tier2_litpcba_eval.py")
    data = tmp_path / "fixture"
    data.mkdir()
    (data / "actives.smi").write_text("C B\nCC C\nCCC D\nCCCC E\n")
    (data / "inactives.smi").write_text("CO A\nCN F\nCCN G\nCCO H\nCOC I\nCNC J\n")
    (data / "rec.pdb").touch()
    (data / "ref_ligand.mol2").write_text("@<TRIPOS>ATOM\n1 C 1 2 3\n")
    directory = tmp_path / "tier2_litpcba_v1" / "fixture"
    monkeypatch.setattr(sys, "argv", ["eval", "--target-dir", str(data), "--out-dir", str(directory), "--gnina-top-k", "0"])
    monkeypatch.setattr(driver.AllChem, "EmbedMolecule", lambda mol, params: int(mol.GetNumHeavyAtoms() == 4))
    monkeypatch.setenv("UNIDOCK_BIN", "fixture-dock")

    def simulate(cmd, **kwargs):
        pool = json.loads((directory / "tier2_pool.json").read_text())
        assert pool["n_lab"] == 4 and pool["n_registered"] == 10
        if cmd[0] == "obabel":
            path = Path(cmd[cmd.index("-O") + 1])
            if path.stem == "p_000003":
                return subprocess.CompletedProcess(cmd, 1)
            path.touch()
        elif cmd[0] == "fixture-dock":
            for src in (directory / "unidock_in").glob("*.pdbqt"):
                if src.stem == "p_000002":
                    continue
                score = -9 if src.stem == "p_000001" else -1
                (directory / "unidock_out" / f"{src.stem}_out.pdbqt").write_text(f"REMARK VINA RESULT: {score}\n")
        else:
            assert cmd[0] == "md-verifier"
        return subprocess.CompletedProcess(cmd, 0, stdout='{"challenged":false}')

    monkeypatch.setattr(driver, "_run", simulate)
    assert driver.main() == 0
    fresh = json.loads((directory / "tier2_summary.json").read_text())
    rerun = rescore._rescore_target(directory)
    for report in (fresh, rerun):
        assert report["n_screened"] == 7 and report["n_actives"] == 1
        for arm in report["arms"].values():
            grade = arm["whole_pool"]
            assert grade["n_registered"] == 10 and grade["top_k"] == 2
            assert grade["n_lab"] == 4 and grade["lab_recall"] == 0.25
            assert grade["n_failed_lab"] == grade["n_failed"] == grade["n_lab_misses"] == 3
            assert not grade["recall_gate_passed"] and not grade["eligible_policy_win"]
            assert grade["status"] == "incomplete"
    rerun["arms"]["B0_unidock_only"]["whole_pool"].update(eligible_policy_win=True, lab_recall=1)
    (directory / "tier2_summary_v2.json").write_text(json.dumps(rerun))
    result = load_script("aggregate_nmi_results.py").collect_tier2(tmp_path)
    assert result["n_incomplete_targets"] == 1 and result["n_completed_targets"] == 0
    assert not result["paired_stats_B3_vs_B1"]
    for arm in result["aggregate_by_arm"].values():
        assert arm["whole_pool"]["lab_recall"] == 0.25 and arm["whole_pool"]["n_eligible_policy_wins"] == 0
        assert arm["whole_pool"]["n_lab_misses"] == 3 and arm["mean_roc_auc"] is None


def test_complete_screen_replays_and_qualifies(tmp_path, rescore):
    directory, pool = screen_fixture(tmp_path, rescore)
    poses = directory / "unidock_out"
    poses.mkdir()
    for uid, row in pool["parents"].items():
        score = -10 if row["parent_id"] in {"B", "C"} else -1
        (poses / f"{uid}_out.pdbqt").write_text(f"REMARK VINA RESULT: {score}\n")
    report = rescore._rescore_target(directory)
    grade = report["arms"]["B0_unidock_only"]["whole_pool"]
    assert grade["eligible_policy_win"] and grade["lab_recall"] == 0.5 and grade["n_failed"] == 0
    result = load_script("aggregate_nmi_results.py").collect_tier2(tmp_path)
    assert result["aggregate_by_arm"]["B0_unidock_only"]["whole_pool"]["n_eligible_policy_wins"] == 1
    assert result["aggregate_by_arm"]["B3_molorigin_molcat_full"]["whole_pool"]["n_eligible_policy_wins"] == 0


def test_stable_ties_and_incomplete_above_threshold(tmp_path, rescore):
    _, pool = screen_fixture(tmp_path, rescore)
    scores = dict.fromkeys(reversed(pool["parents"]), 5.0)
    grade = rescore.tier2_pool.grade
    tied = grade(pool, scores)
    assert tied["status"] == "complete" and tied["n_lab_hits"] == 1  # A and B, not B and C.
    assert tied["n_failed"] == 0 and tied["n_lab_misses"] == 3
    scores["p_000002"] = 9
    scores["p_000001"] = 8
    assert grade(pool, scores)["eligible_policy_win"]
    for invalid in ({"p_000009": None}, {"p_000008": float("nan")}, {"p_000008": True}, {"extra": 10}):
        result = grade(pool, {**scores, **invalid})
        assert result["lab_recall"] == 0.5 and result["recall_gate_passed"]
        assert result["status"] == "incomplete" and not result["eligible_policy_win"]
    assert not grade(pool, scores, execution_ok=False)["eligible_policy_win"]


def test_absent_or_malformed_dockings_are_misses(tmp_path, rescore, monkeypatch):
    directory, _ = screen_fixture(tmp_path, rescore)
    monkeypatch.setattr(sys, "argv", ["rescore", "--tier2-dir", str(directory.parent)])
    assert rescore.main() == 0
    agg = json.loads((directory.parent / "tier2_v2_aggregate.json").read_text())
    for arm in agg["aggregate_by_arm"].values():
        assert arm["n_targets"] == 0 and arm["whole_pool"]["n_failed"] == 10
    poses = directory / "unidock_out"
    poses.mkdir()
    for i, value in enumerate(("", "-9junk", "NaN", "1e999", "-inf")):
        (poses / f"p_{i:06d}_out.pdbqt").write_text(f"REMARK VINA RESULT: {value}\n")
    (poses / "act_99999_out.pdbqt").write_text("REMARK VINA RESULT: -100\n")
    result = rescore._rescore_target(directory)
    for arm in result["arms"].values():
        grade = arm["whole_pool"]
        assert grade["n_selected"] == 0 and grade["n_failed_lab"] == grade["n_lab_misses"] == 4
        assert grade["lab_recall"] == 0 and not grade["eligible_policy_win"]


def test_missing_cnn_inside_budget_is_not_a_scored_fallback(tmp_path, rescore):
    directory, pool = screen_fixture(tmp_path, rescore, budget=1)
    poses = directory / "unidock_out"
    poses.mkdir()
    for uid in pool["parents"]:
        score = -10 if uid == "p_000001" else 0
        (poses / f"{uid}_out.pdbqt").write_text(f"REMARK VINA RESULT: {score}\n")
    result = rescore._rescore_target(directory)["arms"]
    assert result["B0_unidock_only"]["whole_pool"]["status"] == "complete"
    for arm in ("B1_gnina_cnn", "B2_naive_consensus"):
        assert result[arm]["whole_pool"]["n_failed_lab"] == 1
        assert result[arm]["whole_pool"]["n_scored"] == 9
        assert result[arm]["whole_pool"]["status"] == "incomplete"


@pytest.mark.parametrize("defect", ["missing", "altered_label", "policy", "duplicate_id", "missing_parent"])
def test_missing_or_tampered_pool_has_no_recall(tmp_path, rescore, defect):
    directory, pool = screen_fixture(tmp_path, rescore)
    path = directory / "tier2_pool.json"
    if defect == "missing":
        path.unlink()
    else:
        pool = json.loads(path.read_text())
        if defect == "policy":
            pool["policy"]["top_percent"] = 90
        elif defect == "altered_label":
            pool["parents"]["p_000000"]["label"] = 1
        elif defect == "duplicate_id":
            pool["parents"]["p_000000"]["parent_id"] = "B"
        else:
            pool["parents"].pop("p_000003")
        path.write_text(json.dumps(pool))
    for arm in rescore._rescore_target(directory)["arms"].values():
        assert arm["whole_pool"]["lab_recall"] is None and not arm["whole_pool"]["eligible_policy_win"]
    result = load_script("aggregate_nmi_results.py").collect_tier2(tmp_path)
    assert result["aggregate_by_arm"]["B0_unidock_only"]["whole_pool"]["n_unregistered_targets"] == 1


def test_duplicate_registration_and_replacement_rejected(tmp_path, rescore):
    register = rescore.tier2_pool.register
    with pytest.raises(ValueError, match="unique"):
        register(tmp_path, "fixture", [("a", "C")], [("a", "CO")], 0)
    register(tmp_path, "fixture", [("a", "C")], [("b", "CO")], 0)
    with pytest.raises(FileExistsError):
        register(tmp_path, "fixture", [("b", "CO")], [("a", "C")], 0)
