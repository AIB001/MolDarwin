"""Unit tests for MolDarwin-Evo (ACE Delta Playbook, GEPA Pareto Archive, SkillAdam Volatility, Meta-Harness Reflector)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from md_harness.evo.cli import main as evo_cli_main
from md_harness.evo.pareto import (
    compute_pareto_frontier,
    compute_volatility_budget,
    extract_task_fitness,
    load_archive,
    save_archive,
    upsert_archive_variant,
)
from md_harness.evo.playbook import (
    DomainPlaybook,
    PlaybookBullet,
    apply_delta_ops,
    compile_playbook_to_pack,
    crossover_playbooks,
    load_playbook,
    save_playbook,
    verify_playbook_delta,
)
from md_harness.evo.reflector import (
    COVERAGE_REMEDIATION,
    compute_bullet_coverage,
    reflect_on_runs,
    select_micro_batch,
)
from md_harness.evo.sesa import (
    EVOLINK_STREAM_SCHEMA,
    PERTURBATION_AXES,
    SESA_CHALLENGE_SCHEMA,
    evaluate_evolink_stream,
    generate_weak_boundary_challenges,
)
from md_harness.evo.sleep_gc import run_sleep_gc
from md_harness.host import find_repo_root, list_packs
from md_harness.host.installer import install_profile
from md_harness.instruments.complex import diff_complex_ifps
from md_harness.ledger.models import canonical_json_bytes, sha256_bytes, sha256_file
from md_harness.rsi.casebook import record_case
from md_harness.rsi.ratchet import append_decision_record, evaluate_ratchet
from md_harness.rsi.screen import PANEL_SCHEMA, grade_screen


def test_ace_atomic_delta_enforces_skilladam_edit_budget_and_gepa_crossover(tmp_path: Path) -> None:
    pb_a = DomainPlaybook(
        pack_id="pack-ligand-sar",
        domain="2D SAR",
        variant_id="gen1",
        description="gen1 tight",
        bullets=[
            PlaybookBullet("wf_1", "workflow", "Run contrast", helpful=4),
            PlaybookBullet("pr_thr", "principle", "Decoy >= 0.92", helpful=5, harmful=1),
            PlaybookBullet("ap_1", "antipattern", "Avoid k-NN", helpful=3),
        ],
    )
    # Exceeding max_edits=1 must raise ValueError
    with pytest.raises(ValueError, match="max_edits=1"):
        apply_delta_ops(
            pb_a,
            [
                {"op": "PATCH", "id": "pr_thr", "text": "Decoy 0.88-0.93"},
                {"op": "ADD", "id": "pr_extra", "section": "principle", "text": "Extra rule"},
            ],
            new_variant_id="gen1b",
            max_edits=1,
        )

    # Bounded 1-edit delta + CREDIT succeeds
    pb_b, applied = apply_delta_ops(
        pb_a,
        [
            {"op": "PATCH", "id": "pr_thr", "text": "Decoy 0.85-0.90"},
            {"op": "CREDIT", "id": "wf_1", "helpful_delta": 2, "evidence": ["t1"]},
        ],
        new_variant_id="gen2",
        max_edits=1,
    )
    assert pb_b.variant_id == "gen2"
    assert pb_b.parent_ids == ["gen1"]
    assert len(applied) == 2

    # GEPA crossover resolves conflict cleanly
    child, rep = crossover_playbooks(
        pb_a,
        pb_b,
        new_variant_id="v3_xover",
        overrides={"pr_thr": "Decoy 0.89-0.93 (damped midpoint)"},
    )
    assert child.parent_ids == ["gen1", "gen2"]
    assert len(rep["conflicts_resolved"]) == 1
    assert child.by_id()["pr_thr"].text == "Decoy 0.89-0.93 (damped midpoint)"

    # A new rule cannot inherit observations for different text.
    assert child.by_id()["pr_thr"].pool == "exploration"
    assert not child.by_id()["pr_thr"].evidence
    pdir = tmp_path / "pack-ligand-sar"
    pdir.mkdir()
    with pytest.raises(ValueError, match="positive net credit and evidence"):
        compile_playbook_to_pack(child, pdir)
    assert not (pdir / "SKILL.md").exists()


def test_gepa_pareto_frontier_skilladam_oscillation_and_micro_batch_selection(tmp_path: Path) -> None:
    arch = load_archive(tmp_path, "pack-ligand-sar")

    # Simulate exact gen0 -> gen1 -> gen2 oscillation on specificity (0.74 -> 0.96 -> 0.76)
    upsert_archive_variant(
        arch,
        variant_id="gen0",
        parent_ids=[],
        task_fitness={
            "t_pass": {"primary": 0.74, "recall": 1.0, "specificity": 0.74, "passed": 0.0, "wall_s": 250.0},
            "t_hard1": {"primary": 0.72, "recall": 0.86, "specificity": 0.72, "passed": 0.0, "wall_s": 300.0},
            "t_hard2": {"primary": 0.64, "recall": 0.64, "specificity": 0.88, "passed": 0.0, "wall_s": 310.0},
        },
    )
    upsert_archive_variant(
        arch,
        variant_id="gen1",
        parent_ids=["gen0"],
        task_fitness={
            "t_pass": {"primary": 0.93, "recall": 0.93, "specificity": 0.98, "passed": 1.0, "wall_s": 200.0},
            "t_hard1": {"primary": 0.77, "recall": 0.77, "specificity": 0.82, "passed": 0.0, "wall_s": 310.0},
            "t_hard2": {"primary": 0.60, "recall": 0.60, "specificity": 0.96, "passed": 0.0, "wall_s": 330.0},
        },
    )
    upsert_archive_variant(
        arch,
        variant_id="gen2",
        parent_ids=["gen1"],
        task_fitness={
            "t_pass": {"primary": 0.80, "recall": 1.00, "specificity": 0.80, "passed": 1.0, "wall_s": 270.0},
            "t_hard1": {"primary": 0.76, "recall": 0.79, "specificity": 0.76, "passed": 0.0, "wall_s": 350.0},
            "t_hard2": {"primary": 0.78, "recall": 0.79, "specificity": 0.78, "passed": 0.0, "wall_s": 350.0},
        },
    )

    # Both gen1 (best on t_pass & t_hard1) and gen2 (best on t_hard2) remain on Pareto frontier!
    par = compute_pareto_frontier(arch["variants"])
    assert "gen1" in par["frontier_ids"]
    assert "gen2" in par["frontier_ids"]
    assert "gen0" in par["dominated_ids"]
    assert par["crossover_pair"] is not None
    assert {par["crossover_pair"]["parent_a"], par["crossover_pair"]["parent_b"]} == {"gen1", "gen2"}

    # SkillAdam detects specificity oscillation and damps max_edits to 1
    vol = compute_volatility_budget(arch["variants"])
    assert any(m["metric"] == "specificity" for m in vol["oscillating_metrics"])
    assert vol["recommended_max_edits"] == 1
    assert vol["recommendation"] == "damped_half_step_or_pareto_crossover"

    # Two-stage micro-batch picks 2 highest-gradient borderline fails + 1 passing sentinel
    mp = select_micro_batch(arch, n_fail=2, n_sentinel=1)
    assert mp["ok"] is True
    assert mp["borderline_fail_tasks"] == ["t_hard2", "t_hard1"]
    assert mp["sentinel_tasks"] == ["t_pass"]
    assert mp["tasks"] == ["t_hard2", "t_hard1", "t_pass"]


def test_meta_harness_reflector_catches_strict_gt_075_boundary_and_complex_diff_warns(tmp_path: Path) -> None:
    # 1. Reflector catches exact res=0.75 under cond={'gt': 0.75}
    rdir = tmp_path / "run_003"
    arm = "md_vnext_lead_smdd"
    (rdir / "grades" / arm / "smdd_003_8OKQ_0" / "attempt-1").mkdir(parents=True)
    (rdir / "grades" / arm / "smdd_003_5UEN_1" / "attempt-1").mkdir(parents=True)
    (rdir / "results.jsonl").write_text(
        json.dumps({"arm": arm, "task_id": "smdd_003_8OKQ_0", "passed": False, "status": "failed", "wall_s": 500, "boltz_calls": 4}) + "\n"
        + json.dumps({"arm": arm, "task_id": "smdd_003_5UEN_1", "passed": False, "status": "failed", "wall_s": 600, "boltz_calls": 8}) + "\n",
        encoding="utf-8",
    )
    grade_075 = {
        "status": "failed",
        "steps": [
            {"name": "Validity", "status": "passed", "result": True, "condition": {"eq": True}},
            {"name": "Boltz Interaction Similarity", "status": "failed", "result": 0.75, "condition": {"gt": 0.75}},
        ],
    }
    (rdir / "grades" / arm / "smdd_003_8OKQ_0" / "attempt-1" / "result.json").write_text(json.dumps(grade_075), encoding="utf-8")
    (rdir / "grades" / arm / "smdd_003_5UEN_1" / "attempt-1" / "result.json").write_text(json.dumps(grade_075), encoding="utf-8")

    ref = reflect_on_runs("pack-scaffold-hopping", [rdir], arm=arm)
    assert ref["finding_summary"].get("NEAR_MISS_BOUNDARY") == 2
    assert ref["recommended_track"] == "code_instrument_plus_delta"
    tf = extract_task_fitness("pack-scaffold-hopping", grade_075)
    assert tf["interaction_jaccard"] == 0.75

    # 2. md-complex diff now explicitly fires STRICT_GT_075_BOUNDARY on exact 0.750 (3/4 Jaccard)
    ref_j = tmp_path / "ref.json"
    cand_j = tmp_path / "cand.json"
    ref_j.write_text(json.dumps({"engine": "pure_python_3d", "fingerprint": ["A:1:hbond", "A:2:hbond", "A:3:hbond"]}), encoding="utf-8")
    cand_j.write_text(json.dumps({"engine": "pure_python_3d", "fingerprint": ["A:1:hbond", "A:2:hbond", "A:3:hbond", "A:4:hydrophobic"]}), encoding="utf-8")
    diff = diff_complex_ifps(ref_j, cand_j)
    assert diff["tanimoto_similarity"] == 0.75
    assert diff["strict_gt_075_boundary"] is True
    assert diff["extra_contacts_penalty"] is True
    assert "STRICT_GT_075_BOUNDARY" in diff["warnings"]


def test_all_five_packs_have_valid_playbooks_and_evo_cli_status(capsys: pytest.CaptureFixture[str]) -> None:
    root = find_repo_root()
    for pk in list_packs(repo_root=root):
        pb = load_playbook(pk.pack_path.parent)
        assert pb.pack_id == pk.pack_id
        assert len(pb.bullets) >= 5
    assert evo_cli_main(["status", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert len(out["packs"]) == 5


def _coverage_playbook() -> DomainPlaybook:
    return DomainPlaybook(
        pack_id="pack-ligand-sar",
        domain="2D SAR",
        variant_id="gen_cov",
        description="coverage fixture",
        bullets=[
            PlaybookBullet(
                "wf_contrast",
                "workflow",
                "Run md-sar contrast",
                helpful=3,
                coverage_probe={
                    "kind": "event_cmd",
                    "patterns": ["md-sar contrast"],
                    "min_calls": 1,
                },
            ),
            PlaybookBullet(
                "wf_benchmark",
                "workflow",
                "Run md-sar benchmark",
                coverage_probe={
                    "kind": "event_cmd",
                    "patterns": ["md-sar benchmark"],
                    "min_calls": 1,
                },
            ),
            PlaybookBullet(
                "wf_never",
                "workflow",
                "Run md-pocket cavity",
                coverage_probe={
                    "kind": "event_cmd",
                    "patterns": ["md-pocket cavity"],
                    "min_calls": 1,
                },
            ),
            PlaybookBullet(
                "pr_validate",
                "principle",
                "Validate before delivery",
                coverage_probe={
                    "kind": "event_cmd",
                    "patterns": ["md-sar validate"],
                    "min_calls": 1,
                },
            ),
            PlaybookBullet(
                "ap_knn",
                "antipattern",
                "Never rely on k-NN memorization",
                coverage_probe={
                    "kind": "event_anti_cmd",
                    "patterns": ["KNeighborsClassifier"],
                    "max_calls": 0,
                    "trigger_patterns": ["md-sar"],
                },
            ),
            PlaybookBullet("pr_unprobed", "principle", "No probe on this bullet"),
        ],
    )


def test_skillplumber_bullet_coverage_status_and_remediation_mapping() -> None:
    pb = _coverage_playbook()
    traces = [
        {
            "task_id": "t_pass",
            "passed": True,
            "commands": ["md-sar contrast --actives a.smi"],
        },
        {
            "task_id": "t_fail",
            "passed": False,
            "commands": [
                "md-sar contrast --actives a.smi",
                "md-sar benchmark --actives a.smi",
                "md-sar validate --solution solution.py",
                "KNeighborsClassifier",
            ],
        },
        {
            "task_id": "t_offpack",
            "passed": True,
            "commands": ["md-chem profile --smiles CCO"],
        },
    ]
    cov = compute_bullet_coverage(pb, traces)
    by_id = {b["bullet_id"]: b for b in cov["bullets"]}

    assert by_id["wf_contrast"]["status"] == "FOLLOWED_FAIL"
    assert by_id["wf_contrast"]["remediation"] == "PATCH_OR_PRUNE"
    assert by_id["wf_contrast"]["failed_tasks"] == ["t_fail"]
    assert by_id["wf_contrast"]["ignored_tasks"] == ["t_offpack"]
    assert by_id["wf_benchmark"]["status"] == "FOLLOWED_FAIL"
    assert by_id["wf_never"]["status"] == "TRIGGERED_IGNORED"
    assert by_id["wf_never"]["remediation"] == "PHRASING_OR_GUARD_PROMOTION"
    assert by_id["pr_validate"]["status"] == "FOLLOWED_FAIL"
    assert by_id["ap_knn"]["status"] == "FOLLOWED_PASS"
    assert by_id["ap_knn"]["partial_ignored"] is True
    assert by_id["ap_knn"]["ignored_tasks"] == ["t_fail"]
    assert cov["unprobed_bullets"] == ["pr_unprobed"]
    assert cov["summary"]["status_counts"] == {
        "NOT_TRIGGERED": 0,
        "TRIGGERED_IGNORED": 1,
        "FOLLOWED_PASS": 1,
        "FOLLOWED_FAIL": 3,
    }
    for bullet in cov["bullets"]:
        assert COVERAGE_REMEDIATION[bullet["status"]] == bullet["remediation"]

    unused = compute_bullet_coverage(pb, [])
    assert unused["summary"]["status_counts"]["NOT_TRIGGERED"] == 5
    assert unused["pack_used"] is False


def test_reflector_reads_dynamic_probes_and_emits_skillcoach_rubric(tmp_path: Path) -> None:
    pb = _coverage_playbook()
    arm = "md_vnext_lead_smdd"
    rdir = tmp_path / "run_cov"
    task_ok = "smdd_001_PASS_0"
    task_bad = "smdd_001_BAD_0"
    for tid in (task_ok, task_bad):
        (rdir / "work" / arm / tid / "logs").mkdir(parents=True)
        (rdir / "grades" / arm / tid).mkdir(parents=True)
    (rdir / "results.jsonl").write_text(
        json.dumps(
            {
                "arm": arm,
                "task_id": task_ok,
                "passed": True,
                "status": "passed",
                "wall_s": 60,
                "admet_calls": 1,
                "boltz_calls": 0,
            }
        )
        + "\n"
        + json.dumps(
            {
                "arm": arm,
                "task_id": task_bad,
                "passed": False,
                "status": "failed",
                "wall_s": 200,
                "admet_calls": 5,
                "boltz_calls": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (rdir / "work" / arm / task_ok / "logs" / "primary.events.jsonl").write_text(
        json.dumps({"item": {"command": "md-sar contrast --actives a", "exit_code": 0}})
        + "\n"
        + json.dumps({"item": {"command": "md-sar benchmark --actives a", "exit_code": 0}})
        + "\n",
        encoding="utf-8",
    )
    (rdir / "work" / arm / task_bad / "logs" / "primary.events.jsonl").write_text(
        json.dumps({"item": {"command": "md-sar contrast --actives a", "exit_code": 0}})
        + "\n"
        + json.dumps(
            {
                "item": {
                    "command": "md-sar validate --solution s.py",
                    "exit_code": 2,
                    "aggregated_output": "error: unrecognized arguments: --solution",
                }
            }
        )
        + "\n"
        + json.dumps({"item": {"command": "bash sanity_check.sh", "exit_code": 0}})
        + "\n",
        encoding="utf-8",
    )

    ref = reflect_on_runs(
        "pack-ligand-sar",
        [rdir],
        arm=arm,
        playbook=pb,
        budget_wall_s=100.0,
        reflector_rules={"known_commands": ["md-chem profile"], "budget_oracle_calls": 2.0},
    )
    rubric = ref["process_rubric"]
    assert ref["playbook_variant"] == "gen_cov"
    assert rubric["tool_selection_score"] == pytest.approx(4 / 5)
    assert rubric["cli_reliability_score"] == pytest.approx(0.8)
    assert rubric["workflow_coverage_score"] == pytest.approx(2 / 3, abs=1e-3)
    assert 0.0 < rubric["budget_utilization_score"] < 1.0
    assert rubric["budget_wall_s"] == 100.0
    assert rubric["budget_oracle_calls"] == 2.0
    assert ref["bullet_coverage"]["pack_id"] == "pack-ligand-sar"
    assert ref["finding_summary"]["CLI_TOOL_FRICTION"] == 1

    # Backwards-compatible caller: no playbook/kwargs beyond arm must still work.
    legacy = reflect_on_runs("pack-ligand-sar", [rdir], arm=arm)
    assert legacy["ok"] is True
    assert set(legacy["process_rubric"]) >= {
        "tool_selection_score",
        "cli_reliability_score",
        "workflow_coverage_score",
        "budget_utilization_score",
    }
    assert legacy["bullet_coverage"] is not None


def test_sleep_gc_skillprox_lots_fittext_and_duplicate_conflict(tmp_path: Path) -> None:
    pb = DomainPlaybook(
        pack_id="pack-fbdd",
        domain="FBDD",
        variant_id="sleep1",
        description="sleep fixture",
        bullets=[
            PlaybookBullet(
                "wf_screen",
                "workflow",
                "Run md-fragment screen until hard gates pass",
                helpful=2,
                harmful=3,
                evidence=["t1"],
                coverage_probe={"kind": "event_cmd", "patterns": ["md-fragment screen"]},
            ),
            PlaybookBullet(
                "pr_dup_a",
                "principle",
                "Keep linkers rigid",
                evidence=["t1", "t2"],
                coverage_probe={"kind": "event_cmd", "patterns": ["md-fragment geometry"]},
            ),
            PlaybookBullet("pr_dup_b", "principle", "Keep linkers rigid"),
            PlaybookBullet(
                "ap_conflict",
                "antipattern",
                "Keep linkers rigid",
            ),
            PlaybookBullet(
                "pr_good",
                "principle",
                "Prefer compact linkers with low strain",
                helpful=5,
                evidence=["t1"],
                coverage_probe={"kind": "event_cmd", "patterns": ["md-fragment check-incorporation"]},
            ),
        ],
    )
    pdir = tmp_path / "pack-fbdd"
    pdir.mkdir()
    save_playbook(pb, pdir)

    reflection = {
        "bullet_coverage": {
            "bullets": [
                {"bullet_id": "pr_good", "status": "FOLLOWED_FAIL", "failed_tasks": ["t9"]}
            ]
        },
        "tool_adoption": {"md-fragment screen": 1},
        "cli_errors": [
            {
                "command": "md-fragment geometry --fragments f0.sdf",
                "tail": "error: unrecognized arguments: --fragments",
            },
            {
                "command": "md-fragment check-incorporation --smiles a",
                "tail": "error: invalid choice: 'check-incorp'",
            },
        ],
    }
    usage = [
        {"tool": "md-fragment screen", "adopted": True, "friction": 2, "lift": 0.0},
        {"tool": "md-fragment geometry", "adopted": True, "friction": 0, "lift": 0.2},
        {"tool": "md-fragment check-incorporation", "adopted": False},
    ]
    report = run_sleep_gc(pdir, reflection_report=reflection, tool_usage_logs=usage)

    prune_ids = {c["bullet_id"] for c in report["prune_candidates"]}
    assert "wf_screen" in prune_ids
    assert "pr_good" in prune_ids
    assert "pr_dup_a" in prune_ids
    by_id = {c["bullet_id"]: c for c in report["prune_candidates"]}
    assert "NET_NEGATIVE_CREDIT" in by_id["wf_screen"]["reasons"]
    assert "FOLLOWED_FAIL_ON_TASKS" in by_id["pr_good"]["reasons"]
    assert "DUPLICATE_OR_CONFLICT" in by_id["pr_dup_a"]["reasons"]

    loo = {row["bullet_id"]: row for row in report["loo_ablation_plan"]}
    assert loo["wf_screen"]["action"] == "PRUNE_FIRST"
    assert loo["wf_screen"]["expected_primary_delta_if_removed"] > 0
    assert loo["pr_good"]["action"] == "PRUNE_FIRST"

    tools = {row["tool"]: row for row in report["tool_attribution"]}
    assert tools["md-fragment screen"]["flag"] == "HIGH_FRICTION_LOW_LIFT"
    assert tools["md-fragment check-incorporation"]["flag"] == "ZERO_ADOPTION"
    assert tools["md-fragment geometry"]["flag"] is None

    hints = report["cli_remediation_hints"]
    signatures = {hint["error_signature"] for hint in hints}
    assert {"UNKNOWN_FLAG", "INVALID_CHOICE"} <= signatures
    unknown = next(h for h in hints if h["error_signature"] == "UNKNOWN_FLAG")
    assert unknown["suggested_patch"]["kind"] == "alias_patch"
    assert unknown["suggested_patch"]["help_command"].endswith("--help")
    assert "--fragments" in unknown["suggested_patch"]["add_aliases"]

    kinds = {item["kind"] for item in report["duplicate_or_conflicting_bullets"]}
    assert "DUPLICATE" in kinds
    assert "CONFLICT" in kinds
    assert report["summary"]["prune_candidate_count"] >= 3


def test_evo_cli_coverage_verify_delta_and_sleep_gc(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arm = "md_vnext_lead_smdd"
    rdir = tmp_path / "run_cli"
    tid = "smdd_001_CLI_0"
    (rdir / "work" / arm / tid / "logs").mkdir(parents=True)
    (rdir / "results.jsonl").write_text(
        json.dumps(
            {
                "arm": arm,
                "task_id": tid,
                "passed": True,
                "status": "passed",
                "wall_s": 30,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (rdir / "work" / arm / tid / "logs" / "primary.events.jsonl").write_text(
        json.dumps({"item": {"command": "md-sar contrast --actives a", "exit_code": 0}})
        + "\n",
        encoding="utf-8",
    )

    assert (
        evo_cli_main(
            ["coverage", "--pack", "pack-ligand-sar", "--run-dir", str(rdir), "--json"]
        )
        == 0
    )
    cov_out = json.loads(capsys.readouterr().out)
    assert cov_out["ok"] is True
    assert cov_out["bullet_coverage"]["task_count"] == 1
    assert set(cov_out["process_rubric"]) >= {
        "tool_selection_score",
        "cli_reliability_score",
        "workflow_coverage_score",
        "budget_utilization_score",
    }

    good_delta = tmp_path / "good_delta.json"
    good_delta.write_text(
        json.dumps([{"op": "CREDIT", "id": "wf_contrast", "helpful_delta": 1}]),
        encoding="utf-8",
    )
    assert (
        evo_cli_main(
            [
                "verify-delta",
                "--pack",
                "pack-ligand-sar",
                "--delta-file",
                str(good_delta),
                "--json",
            ]
        )
        == 0
    )
    vd_out = json.loads(capsys.readouterr().out)
    assert vd_out["ok"] is True
    assert vd_out["violations"] == []

    bad_delta = tmp_path / "bad_delta.json"
    bad_delta.write_text(
        json.dumps(
            [
                {
                    "op": "ADD",
                    "id": "wf_contrast",
                    "section": "workflow",
                    "text": "duplicate id",
                }
            ]
        ),
        encoding="utf-8",
    )
    assert (
        evo_cli_main(
            [
                "verify-delta",
                "--pack",
                "pack-ligand-sar",
                "--delta-file",
                str(bad_delta),
                "--json",
            ]
        )
        == 1
    )
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["ok"] is False
    assert any(v["code"] == "DUPLICATE_BULLET_ID" for v in bad_out["violations"])

    assert evo_cli_main(["sleep-gc", "--pack", "pack-ligand-sar", "--json"]) == 0
    sgc_out = json.loads(capsys.readouterr().out)
    assert sgc_out["ok"] is True
    assert {"prune_candidates", "loo_ablation_plan", "tool_attribution"} <= set(sgc_out)


def test_verify_playbook_delta_gate_rejects_forbidden_terms_and_line_budget() -> None:
    pb = _coverage_playbook()
    ops = [
        {
            "op": "ADD",
            "id": "pr_new",
            "section": "principle",
            "text": "Use forbidden benchmark term next_assay here",
        }
    ]
    result = verify_playbook_delta(
        pb,
        ops,
        forbidden_terms=("next_assay",),
        max_skill_lines=10,
    )
    assert result["ok"] is False
    codes = {v["code"] for v in result["violations"]}
    assert "FORBIDDEN_TERM" in codes
    assert "SKILL_LINE_BUDGET_EXCEEDED" in codes


def _make_isolated_repo(tmp_path: Path) -> Path:
    src_root = find_repo_root()
    fake_root = tmp_path / "isolated_repo"
    for sub in ("profiles", "skills", "packs"):
        shutil.copytree(src_root / sub, fake_root / sub)
    return fake_root


def _blind_review(root: Path, task: str, passed: bool, split: str = "dev") -> Path:
    root.mkdir(parents=True)
    ids = [f"opaque-{task}-{i}" for i in range(10)]
    sources = {pid: ["lab" if i in (0, 2, 8, 9) else "library"] for i, pid in enumerate(ids)}
    sources[ids[6]], sources[ids[7]] = ["prism:one"], ["prism:two"]
    pool = sha256_bytes(canonical_json_bytes(ids))
    panel = root / "panel.json"
    panel.write_bytes(canonical_json_bytes({
        "schema": PANEL_SCHEMA, "sources": sources, "parent_count": 10, "pool_sha256": pool,
        "top_percent": 20, "top_k": 2, "min_lab_recall_percent": 50, "split": split,
        "split_sha256": sha256_bytes(split.encode()), "budget_sha256": "b" * 64,
    }))
    if passed:
        ids[1], ids[2] = ids[2], ids[1]
    trace, shortlist = root / "funnel_trace.jsonl", root / "shortlist.csv"
    decisions = ["selected"] * 2 + ["outside_top_k"] * 6 + ["failed", "rejected"]
    with trace.open("wb") as stream, shortlist.open("w") as table:
        table.write("rank,parent_id,smiles\n")
        for rank, (pid, decision) in enumerate(zip(ids, decisions, strict=True), 1):
            row = {
                "schema": "md-screen-trace/1", "entity_id": pid, "stage": "final",
                "tool_used": "fixture", "decision": decision, "reason": decision,
                "rank": rank if rank <= 8 else None, "top_percent": 20,
                "routing_zone": "accept_high_conf", "score_kcal": rank,
                "scores": {"engine": rank} if rank <= 8 else {},
            }
            if rank <= 2:
                row["smiles"] = "S"
                table.write(f"{rank},{pid},S\n")
            stream.write(canonical_json_bytes(row) + b"\n")
    (root / "receipt.json").write_bytes(canonical_json_bytes({
        "ok": True, "schema": "md-frozen-screen/1", "grading": "pending",
        "parent_count": 10, "top_percent": 20, "top_k": 2,
        "counts": {key: decisions.count(key) for key in set(decisions)},
        "sha256": {"pool": pool, "trace": sha256_file(trace), "shortlist": sha256_file(shortlist)},
    }))
    review = root / "review"
    grade_screen(panel=panel, panel_sha256=sha256_file(panel), screen_dir=root,
                 trace_sha256=sha256_file(trace), task_id=task, output_dir=review)
    return review


def test_development_reviews_and_empty_or_private_ingest(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("md_harness.bridges.screen.MIN_PARENTS", 10)
    repo = _make_isolated_repo(tmp_path)
    pack = "pack-ligand-sar"
    pdir = repo / "packs" / pack
    dev = tmp_path / "dev"
    _blind_review(dev / "a", "win", True)
    loss = _blind_review(dev / "b", "loss", False)
    cmd = ["ingest", "--pack", pack, "--variant", "trial", "--repo-root", str(repo), "--json", "--run-dir"]
    assert evo_cli_main([*cmd, str(dev)]) == 0
    output = capsys.readouterr().out
    assert "opaque-" not in output
    result = json.loads(output)
    variant = result["variant"]
    assert (variant["passed_count"], variant["evaluated_tasks"]) == (1, 2)
    assert variant["task_fitness"]["win"]["primary"] == 0.5
    assert variant["task_fitness"]["loss"]["primary"] == 0.25
    review = variant["screen_reviews"]["loss"]
    assert review["lab_ranks"] == [1, 3] and review["engine_coverage"] == {"engine": 0.8}
    assert review["exit_reasons"] == {"failed": 1, "rejected": 1}
    assert set(review["failures"]) == {"LAB_RECALL_BELOW_THRESHOLD", "LAB_FAILED", "LAB_REJECTED", "LAB_OUTSIDE_TOP_K"}
    assert set(review["failures"]) <= set(result["reflection"]["finding_summary"])

    archive = load_archive(pdir, pack)
    before = json.dumps(archive)
    with pytest.raises(ValueError, match="without evaluated tasks"):
        upsert_archive_variant(archive, variant_id="trial", parent_ids=[], task_fitness={})
    assert json.dumps(archive) == before
    snapshot = {p: p.read_bytes() for p in pdir.iterdir() if p.is_file()}
    private = _blind_review(tmp_path / "private", "secret_task", True, "held_out")
    empty = tmp_path / "empty"
    empty.mkdir()
    (loss / "graded_trace.jsonl").write_text("")
    for directory in (empty, private, loss):
        assert evo_cli_main([*cmd, str(directory)]) == 1
        assert "secret_task" not in capsys.readouterr().out
        assert snapshot == {p: p.read_bytes() for p in pdir.iterdir() if p.is_file()}


def test_promotion_requires_exact_signed_admission_and_development_evidence(tmp_path, monkeypatch, capsys):
    from test_rsi_screen_protocol import _grade

    monkeypatch.setattr("md_harness.bridges.screen.MIN_PARENTS", 10)
    monkeypatch.setenv("MD_RSI_SIGNING_KEY", "synthetic")
    repo = _make_isolated_repo(tmp_path)
    pack = "pack-ligand-sar"
    pdir = repo / "packs" / pack
    common = ["--pack", pack, "--repo-root", str(repo), "--json"]
    draft, _ = apply_delta_ops(load_playbook(pdir), [
        {"op": "ADD", "id": "pr_check", "text": "Check ranking consistency.", "pool": "exploration", "section": "principle"},
        {"op": "CREDIT", "id": "pr_check", "helpful_delta": 1, "evidence": ["devpass"]},
    ], new_variant_id="draft")
    assert not compile_playbook_to_pack(draft, pdir)["production_changed"]
    promote = ["promote-pool", *common, "--bullet-id", "pr_check", "--new-variant", "promoted"]
    assert evo_cli_main([*promote, "--proposal-only"]) == 0
    proposal = json.loads(capsys.readouterr().out)["proposal_id"]
    base, cand = [_grade(tmp_path / name, hits, "secret_task")
                  for name, hits in (("base", 5), ("cand", 10))]
    decision = evaluate_ratchet([base], [cand], proposal_id=proposal, track="conditional_skill",
                                claims_verified=True, verification_evidence=[
                                    f"baseline:{base.grade_receipt_sha256}", f"candidate:{cand.grade_receipt_sha256}"])
    log = tmp_path / "admission.jsonl"
    append_decision_record(log, decision, reviewer="test", signing_key="synthetic")
    receipt = ["--admission-receipt", str(log)]
    assert evo_cli_main([*promote, *receipt]) == 1
    assert "passing development evidence" in capsys.readouterr().out
    dev = _blind_review(tmp_path / "dev", "devpass", True)
    assert evo_cli_main(["ingest", *common, "--variant", "draft", "--run-dir", str(dev)]) == 0
    capsys.readouterr()
    assert evo_cli_main([*promote[:-1], "different", *receipt]) == 1
    assert "exact mutation" in capsys.readouterr().out
    assert evo_cli_main([*promote, *receipt]) == 0
    assert "secret_task" not in capsys.readouterr().out + (pdir / "pack.json").read_text()
    runtime = tmp_path / "runtime"
    install_profile("codex", "lead-smdd", runtime, pack_name=pack, repo_root=repo)
    installed = runtime / ".agents/skills" / pack
    assert {p.name for p in installed.iterdir()} == {"SKILL.md"}
    assert "[id:pr_check]" in (installed / "SKILL.md").read_text()


def test_evolve_mandatory_vermem_gate_blocks_ace_delta_and_gepa_crossover(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_root = _make_isolated_repo(tmp_path)
    pdir = fake_root / "packs" / "pack-ligand-sar"
    orig_pb_bytes = (pdir / "playbook.json").read_bytes()
    orig_skill_bytes = (pdir / "SKILL.md").read_bytes()

    # 1. ACE delta with forbidden benchmark string is blocked by mandatory VerMem gate (rc=1, zero disk writes)
    bad_delta = tmp_path / "bad_vermem_delta.json"
    bad_delta.write_text(
        json.dumps(
            [
                {
                    "op": "ADD",
                    "id": "pr_leak",
                    "section": "principle",
                    "text": "Never leak next_assay into evolved playbooks",
                }
            ]
        ),
        encoding="utf-8",
    )
    rc_bad = evo_cli_main(
        [
            "evolve",
            "--pack",
            "pack-ligand-sar",
            "--new-variant",
            "v_blocked",
            "--delta-file",
            str(bad_delta),
            "--repo-root",
            str(fake_root),
            "--json",
        ]
    )
    assert rc_bad == 1
    out_bad = json.loads(capsys.readouterr().out)
    assert out_bad["ok"] is False
    assert out_bad["mode"] == "ace_delta"
    assert out_bad["vermem_blocked"] is True
    assert any(v["code"] == "FORBIDDEN_TERM" for v in out_bad["verification"]["violations"])
    assert (pdir / "playbook.json").read_bytes() == orig_pb_bytes
    assert (pdir / "SKILL.md").read_bytes() == orig_skill_bytes

    # 2. GEPA crossover with forbidden term in parent snapshot is blocked before writing
    base_pb = load_playbook(pdir)
    dirty_parent = DomainPlaybook.from_dict(base_pb.to_dict())
    dirty_parent.variant_id = "p_dirty"
    dirty_parent.bullets.append(
        PlaybookBullet("pr_xover_leak", "principle", "Forbidden smdd-boltz string", helpful=3)
    )
    clean_parent = DomainPlaybook.from_dict(base_pb.to_dict())
    clean_parent.variant_id = "p_clean"

    arch = load_archive(pdir, "pack-ligand-sar")
    upsert_archive_variant(
        arch,
        variant_id="p_dirty",
        parent_ids=[],
        task_fitness={"t1": {"primary": 0.8, "passed": 1.0, "wall_s": 50.0}},
        playbook_snapshot=dirty_parent.to_dict(),
    )
    upsert_archive_variant(
        arch,
        variant_id="p_clean",
        parent_ids=[],
        task_fitness={"t1": {"primary": 0.85, "passed": 1.0, "wall_s": 55.0}},
        playbook_snapshot=clean_parent.to_dict(),
    )
    save_archive(arch, pdir)

    rc_xover_bad = evo_cli_main(
        [
            "evolve",
            "--pack",
            "pack-ligand-sar",
            "--new-variant",
            "v_xover_blocked",
            "--crossover",
            "p_dirty",
            "p_clean",
            "--repo-root",
            str(fake_root),
            "--json",
        ]
    )
    assert rc_xover_bad == 1
    out_xover_bad = json.loads(capsys.readouterr().out)
    assert out_xover_bad["ok"] is False
    assert out_xover_bad["mode"] == "gepa_crossover"
    assert out_xover_bad["vermem_blocked"] is True
    assert (pdir / "playbook.json").read_bytes() == orig_pb_bytes
    assert (pdir / "SKILL.md").read_bytes() == orig_skill_bytes


def test_evolve_sim_casebook_precheck_and_strict_casebook_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_root = _make_isolated_repo(tmp_path)
    pdir = fake_root / "packs" / "pack-ligand-sar"
    cb_path = fake_root / "packs" / "casebook.jsonl"
    rej = record_case(
        cb_path,
        problem_class="specificity_overshoot",
        pack_id="pack-ligand-sar",
        model="gpt-6.2-sol",
        harness_version="0.1.0",
        hypothesis="Locking primary amine H-count will raise specificity",
        track="conditional_skill",
        mutation_summary={"patch": ["pr_chemotype_breadth"]},
        expected_delta={"specificity": 0.05},
        observed_delta={"recall": -0.22},
        verdict="REJECT",
        falsification_lesson="Locking [N;H2] crushed recall on held-out series",
    )

    valid_delta = tmp_path / "valid_delta.json"
    valid_delta.write_text(
        json.dumps([{"op": "CREDIT", "id": "wf_contrast", "helpful_delta": 1}]),
        encoding="utf-8",
    )
    orig_pb_bytes = (pdir / "playbook.json").read_bytes()

    # 1. Strict casebook blocks repeat mutation for matching (pack_id, problem_class, model)
    rc_blocked = evo_cli_main(
        [
            "evolve",
            "--pack",
            "pack-ligand-sar",
            "--new-variant",
            "v_repeat_fail",
            "--delta-file",
            str(valid_delta),
            "--problem-class",
            "specificity_overshoot",
            "--model",
            "gpt-6.2-sol",
            "--strict-casebook",
            "--repo-root",
            str(fake_root),
            "--json",
        ]
    )
    assert rc_blocked == 1
    out_blocked = json.loads(capsys.readouterr().out)
    assert out_blocked["ok"] is False
    assert out_blocked["casebook_blocked"] is True
    assert {
        "case_id": rej["case_id"],
        "problem_class": "specificity_overshoot",
        "falsification_lesson": "Locking [N;H2] crushed recall on held-out series",
    } in out_blocked["prior_rejected_cases"]
    assert (pdir / "playbook.json").read_bytes() == orig_pb_bytes

    # 2. Different model is NOT blocked under --strict-casebook
    rc_diff_model = evo_cli_main(
        [
            "evolve",
            "--pack",
            "pack-ligand-sar",
            "--new-variant",
            "v_other_model",
            "--delta-file",
            str(valid_delta),
            "--problem-class",
            "specificity_overshoot",
            "--model",
            "novel-executor-v9",
            "--strict-casebook",
            "--repo-root",
            str(fake_root),
            "--json",
        ]
    )
    assert rc_diff_model == 0
    out_diff_model = json.loads(capsys.readouterr().out)
    assert out_diff_model["ok"] is True
    assert out_diff_model["prior_rejected_cases"] == []

    # 3. Non-strict evolve attaches prior_rejected_cases without blocking
    rc_ok = evo_cli_main(
        [
            "evolve",
            "--pack",
            "pack-ligand-sar",
            "--new-variant",
            "v_informed",
            "--delta-file",
            str(valid_delta),
            "--repo-root",
            str(fake_root),
            "--json",
        ]
    )
    assert rc_ok == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["ok"] is True
    assert any(c["case_id"] == rej["case_id"] for c in out_ok["prior_rejected_cases"])


def test_promote_pool_blocks_unsupported_exploration_stepping_stone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_root = _make_isolated_repo(tmp_path)
    pdir = fake_root / "packs" / "pack-ligand-sar"

    # First add an exploration-pool stepping-stone bullet via evolve
    add_exp = tmp_path / "add_exploration.json"
    add_exp.write_text(
        json.dumps(
            [
                {
                    "op": "ADD",
                    "id": "pr_stepping_stone",
                    "section": "principle",
                    "pool": "exploration",
                    "text": "Check macro-conformer protonation equivalence before rejecting scaffold.",
                }
            ]
        ),
        encoding="utf-8",
    )
    assert (
        evo_cli_main(
            [
                "evolve",
                "--pack",
                "pack-ligand-sar",
                "--new-variant",
                "v_exp",
                "--delta-file",
                str(add_exp),
                "--repo-root",
                str(fake_root),
                "--json",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    assert "pr_stepping_stone" not in (pdir / "SKILL.md").read_text(encoding="utf-8")
    assert load_playbook(pdir).by_id()["pr_stepping_stone"].pool == "exploration"

    # Unknown bullet ID fails closed via VerMem gate
    assert (
        evo_cli_main(
            [
                "promote-pool",
                "--pack",
                "pack-ligand-sar",
                "--bullet-id",
                "does_not_exist",
                "--repo-root",
                str(fake_root),
                "--json",
            ]
        )
        == 1
    )
    bad_prom = json.loads(capsys.readouterr().out)
    assert bad_prom["vermem_blocked"] is True

    # A structurally valid stepping stone has no supporting observations yet.
    assert (
        evo_cli_main(
            [
                "promote-pool",
                "--pack",
                "pack-ligand-sar",
                "--bullet-id",
                "pr_stepping_stone",
                "--new-variant",
                "v_promoted",
                "--repo-root",
                str(fake_root),
                "--json",
            ]
        )
        == 1
    )
    prom_out = json.loads(capsys.readouterr().out)
    assert "positive net credit and evidence" in prom_out["error"]
    assert load_playbook(pdir).by_id()["pr_stepping_stone"].pool == "exploration"
    assert "[id:pr_stepping_stone]" not in (pdir / "SKILL.md").read_text(encoding="utf-8")


def test_sesa_weak_boundary_challenger_and_evolink_stream_audit_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_root = _make_isolated_repo(tmp_path)
    cov_report = {
        "bullets": [
            {
                "bullet_id": "wf_validate",
                "status": "FOLLOWED_FAILED",
                "remediation": "PATCH_OR_PRUNE",
                "patterns": ["md-sar validate"],
            },
            {
                "bullet_id": "pr_defensive_io",
                "status": "IGNORED",
                "remediation": "PHRASING_OR_GUARD_PROMOTION",
                "patterns": ["md-sar validate"],
            },
            {
                "bullet_id": "wf_benchmark",
                "status": "UNTRIGGERED",
                "remediation": "ROUTING_OR_TRIGGER_FIX",
                "patterns": ["md-sar benchmark"],
            },
        ]
    }
    fail_sum = {"NEAR_MISS_BOUNDARY": 2, "ORACLE_OR_DELIVERABLE_STARVATION": 1}
    cb_cases = [
        {
            "case_id": "case-rej-1",
            "pack_id": "pack-ligand-sar",
            "verdict": "REJECT",
            "problem_class": "decoy_collision",
            "falsification_lesson": "k-NN collapsed on matched-MW decoys",
            "mutation_summary": {"patch": ["ap_knn_collapse"]},
        }
    ]
    plan = generate_weak_boundary_challenges(
        "pack-ligand-sar",
        coverage_report=cov_report,
        failure_summary=fail_sum,
        casebook_cases=cb_cases,
        max_challenges=4,
    )
    assert plan["schema"] == SESA_CHALLENGE_SCHEMA
    assert plan["challenge_count"] == 4
    for ch in plan["challenges"]:
        assert ch["perturbation_axis"] in PERTURBATION_AXES
        assert isinstance(ch["parameter_delta"], dict) and ch["parameter_delta"]
        assert ch["expected_diagnostic_probe"].startswith("md-")
        assert isinstance(ch["target_bullet_ids"], list)

    # EvoLink-Bench stream audit: clean stream vs stateful negative transfer + clean recovery
    clean_stream = [
        {"task_id": "t1", "passed": True, "premises_added": ["p1"], "premises_retired": ["p1"]},
        {"task_id": "t2", "passed": True},
    ]
    clean_eval = evaluate_evolink_stream(
        clean_stream, baseline_stateless={"t1": True, "t2": True}
    )
    assert clean_eval["schema"] == EVOLINK_STREAM_SCHEMA
    assert clean_eval["contamination_verdict"] == "CLEAN_ISOLATION"
    assert clean_eval["negative_transfer_rate"] == 0.0
    assert clean_eval["stream_pass_rate"] == 1.0

    polluted_stream = [
        {"task_id": "t1", "passed": True, "unretired_premises": ["stale_pocket_hypothesis"]},
        {"task_id": "t2", "passed": False},
        {"task_id": "t3", "passed": True, "workspace_cleaned": True},
    ]
    pol_eval = evaluate_evolink_stream(
        polluted_stream, baseline_stateless={"t1": True, "t2": True, "t3": True}
    )
    assert pol_eval["contamination_verdict"] == "NEGATIVE_TRANSFER_DETECTED"
    assert pol_eval["negative_transfer_count"] == 1
    assert pol_eval["negative_transfer_events"][0]["task_id"] == "t2"
    assert "stateless_regression" in pol_eval["negative_transfer_events"][0]["causes"]
    assert (
        "preceding_unretired_premise_or_dirty_state"
        in pol_eval["negative_transfer_events"][0]["causes"]
    )
    assert pol_eval["negative_transfer_rate"] == pytest.approx(1 / 3, abs=1e-5)
    assert pol_eval["clean_recovery_rate"] == pytest.approx(0.5)

    # CLI sesa-challenge & eval-stream
    cov_path = tmp_path / "cov.json"
    stream_path = tmp_path / "stream.json"
    stateless_path = tmp_path / "stateless.json"
    cov_path.write_text(json.dumps(cov_report), encoding="utf-8")
    stream_path.write_text(json.dumps(polluted_stream), encoding="utf-8")
    stateless_path.write_text(json.dumps({"t1": True, "t2": True, "t3": True}), encoding="utf-8")

    assert (
        evo_cli_main(
            [
                "sesa-challenge",
                "--pack",
                "pack-ligand-sar",
                "--coverage-report",
                str(cov_path),
                "--max-challenges",
                "3",
                "--repo-root",
                str(fake_root),
                "--json",
            ]
        )
        == 0
    )
    sesa_cli = json.loads(capsys.readouterr().out)
    assert sesa_cli["schema"] == SESA_CHALLENGE_SCHEMA
    assert sesa_cli["challenge_count"] == 3

    assert (
        evo_cli_main(
            [
                "eval-stream",
                "--stream",
                str(stream_path),
                "--baseline-stateless",
                str(stateless_path),
                "--json",
            ]
        )
        == 0
    )
    stream_cli = json.loads(capsys.readouterr().out)
    assert stream_cli["contamination_verdict"] == "NEGATIVE_TRANSFER_DETECTED"
