"""Tests for offline 3-track RSI episode analytics, McNemar ratchet, and signed decision log."""

from __future__ import annotations

import json
import math
import shutil
from contextlib import nullcontext
from io import StringIO
from pathlib import Path

import pytest

from md_harness.host import find_repo_root
from md_harness.rsi import (
    EpisodeBundle,
    append_decision_record,
    compare_paired_episodes,
    evaluate_ratchet,
    exact_mcnemar_pvalue,
    load_episodes,
    summarize_episodes,
    verify_decision_log,
)
from md_harness.rsi.casebook import (
    CASEBOOK_SCHEMA,
    build_casebook_index,
    query_casebook,
    record_case,
    verify_casebook_chain,
)
from md_harness.rsi.cli import main as rsi_cli_main


def _ep(
    task_id: str,
    passed: bool,
    *,
    profile: str = "lead-smdd",
    version: str = "0.1.0",
    wall_seconds: float = 10.0,
    oracle_calls: float = 4.0,
    failures: tuple[str, ...] = (),
) -> EpisodeBundle:
    return EpisodeBundle(
        schema="md-episode/1",
        episode_id=f"ep-{version}-{task_id}",
        harness_version=version,
        profile=profile,
        task_id=task_id,
        status="completed" if passed else "failed",
        passed=passed,
        cost={"wall_seconds": wall_seconds, "oracle_calls": oracle_calls},
        deliverable_sha256="a" * 64 if passed else None,
        failures=failures,
        trace_path=f"/traces/{task_id}.jsonl",
    )


def _write_episode_json(path: Path, ep: EpisodeBundle) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ep.to_dict(), indent=2), encoding="utf-8")
    return path


def test_exact_mcnemar_pvalue_math() -> None:
    assert exact_mcnemar_pvalue(0, 0) == 1.0
    assert exact_mcnemar_pvalue(0, 1) == 1.0
    assert exact_mcnemar_pvalue(1, 0) == 1.0
    assert math.isclose(exact_mcnemar_pvalue(0, 5), 2 / 32, rel_tol=1e-12)
    assert math.isclose(exact_mcnemar_pvalue(0, 6), 2 / 64, rel_tol=1e-12)
    assert math.isclose(exact_mcnemar_pvalue(1, 8), 2 * (1 + 9) / 512, rel_tol=1e-12)
    assert exact_mcnemar_pvalue(2, 2) == 1.0
    assert exact_mcnemar_pvalue(3, 9) == exact_mcnemar_pvalue(9, 3)

    # Very large discordant counts must not overflow float
    p_large = exact_mcnemar_pvalue(700, 800)
    assert 0.0 < p_large < 0.02

    with pytest.raises(ValueError):
        exact_mcnemar_pvalue(-1, 3)


def test_load_and_summarize_episodes(tmp_path: Path) -> None:
    base_dir = tmp_path / "episodes"
    _write_episode_json(base_dir / "t1.json", _ep("t1", True, wall_seconds=12.0, oracle_calls=3))
    _write_episode_json(
        base_dir / "t2.json",
        _ep("t2", False, wall_seconds=20.0, oracle_calls=6, failures=("HARD_CONSTRAINT",)),
    )
    # Non-episode JSON file in directory should be ignored
    (base_dir / "notes.json").write_text(json.dumps({"hello": "world"}), encoding="utf-8")

    loaded = load_episodes([base_dir])
    assert len(loaded) == 2
    summary = summarize_episodes(loaded)
    assert summary["total_episodes"] == 2
    assert summary["passed"] == 1
    assert summary["failed"] == 1
    assert summary["pass_rate"] == 0.5
    assert summary["cost"]["wall_seconds"]["mean"] == 16.0
    assert summary["top_failures"] == [{"failure": "HARD_CONSTRAINT", "count": 1}]


def test_summarize_review_skips_screen_trace_only_in_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    review = tmp_path / "REVIEW"
    _write_episode_json(review / "episode.json", _ep("screen", True))
    (review / "grade_receipt.json").write_text('{"schema":"md-screen-grade/1"}', encoding="utf-8")
    trace = review / "graded_trace.jsonl"
    trace.write_text(
        '\n{"schema":"md-screen-trace/1","entity_id":"p1"}\n'
        '{"schema":"md-screen-trace/1","entity_id":"p2"}\n',
        encoding="utf-8",
    )

    assert rsi_cli_main(["summarize-episodes", str(review), "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["total_episodes"] == summary["passed"] == 1
    with pytest.raises(ValueError, match="Unsupported episode schema 'md-screen-trace/1'"):
        load_episodes([trace])


def test_directory_stops_reading_after_first_screen_trace_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "renamed.jsonl").touch()
    row = '{"schema":"md-screen-trace/1"}\n'
    with StringIO(row * 2) as stream:
        monkeypatch.setattr(Path, "open", lambda *args, **kwargs: nullcontext(stream))
        assert load_episodes([tmp_path]) == []
        assert stream.tell() == len(row)


@pytest.mark.parametrize(
    ("record", "error"),
    [
        ('{"schema":"md-screen-trace/2"}', "Unsupported episode schema"),
        ('{"schema":"md-episode/1"}', "episode_id"),
        ('{"schema":"md-episode/1"', "Expecting"),
    ],
)
def test_directory_does_not_skip_invalid_jsonl_by_name(
    tmp_path: Path, record: str, error: str
) -> None:
    (tmp_path / "graded_trace.jsonl").write_text(record, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_episodes([tmp_path])


def test_directory_validates_every_row_of_episode_jsonl(tmp_path: Path) -> None:
    episodes = tmp_path / "episodes.jsonl"
    first = json.dumps(_ep("first", True).to_dict()) + "\n"
    episodes.write_text(first, encoding="utf-8")
    assert [ep.task_id for ep in load_episodes([tmp_path])] == ["first"]

    episodes.write_text(first + '{"schema":"md-screen-trace/1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"episodes\.jsonl:2"):
        load_episodes([tmp_path])


def test_paired_comparison_and_cost_deltas() -> None:
    base = [
        _ep("t1", True, wall_seconds=10.0, oracle_calls=4),
        _ep("t2", False, wall_seconds=20.0, oracle_calls=6),
        _ep("t3", False, wall_seconds=30.0, oracle_calls=8),
        _ep("t4", True, wall_seconds=40.0, oracle_calls=10),
        _ep("base_only", True, wall_seconds=100.0),
    ]
    cand = [
        _ep("t1", True, version="0.2.0", wall_seconds=8.0, oracle_calls=3),
        _ep("t2", True, version="0.2.0", wall_seconds=15.0, oracle_calls=4),
        _ep("t3", False, version="0.2.0", wall_seconds=25.0, oracle_calls=5),
        _ep("t4", False, version="0.2.0", wall_seconds=32.0, oracle_calls=8),
        _ep("cand_only", False, version="0.2.0", wall_seconds=5.0),
    ]
    comp = compare_paired_episodes(base, cand)
    assert comp.common_task_ids == ("t1", "t2", "t3", "t4")
    assert comp.baseline_only_task_ids == ("base_only",)
    assert comp.candidate_only_task_ids == ("cand_only",)
    assert (comp.both_pass, comp.gain, comp.loss, comp.both_fail) == (1, 1, 1, 1)
    assert comp.net_gain == 0
    assert comp.mcnemar_p_value == 1.0
    assert comp.cost_deltas["wall_seconds"]["baseline_total"] == 100.0
    assert comp.cost_deltas["wall_seconds"]["candidate_total"] == 80.0
    assert comp.cost_deltas["wall_seconds"]["delta_total"] == -20.0
    assert comp.cost_deltas["wall_seconds"]["ratio"] == 0.8


def test_ratchet_fail_closed_rejections() -> None:
    # 1. Zero common held-out tasks -> reject
    d_zero = evaluate_ratchet(
        [_ep("t1", True)],
        [_ep("t2", True, version="0.2.0")],
        proposal_id="p-zero",
        track="code_instrument",
        claims_verified=True,
        verification_evidence=("pytest green",),
    )
    assert d_zero.decision == "reject"
    assert any("NO_COMMON_HELD_OUT_TASKS" in r for r in d_zero.reasons)

    # 2. Unvalidated claims (even with strong gain!) -> reject
    base_gain = [_ep(f"t{i}", False) for i in range(6)]
    cand_gain = [_ep(f"t{i}", True, version="0.2.0") for i in range(6)]
    d_unverified = evaluate_ratchet(
        base_gain,
        cand_gain,
        proposal_id="p-unverified",
        track="conditional_skill",
        claims_verified=False,
        verification_evidence=("pytest green",),
    )
    assert d_unverified.decision == "reject"
    assert any("UNVALIDATED_CLAIMS" in r for r in d_unverified.reasons)

    # Also missing evidence with claims_verified=True -> reject
    d_no_ev = evaluate_ratchet(
        base_gain,
        cand_gain,
        proposal_id="p-no-ev",
        track="conditional_skill",
        claims_verified=True,
        verification_evidence=(),
    )
    assert d_no_ev.decision == "reject"
    assert any("UNVALIDATED_CLAIMS" in r for r in d_no_ev.reasons)

    # 3. Held-out net loss -> reject
    d_loss = evaluate_ratchet(
        [_ep("t1", True), _ep("t2", True), _ep("t3", False)],
        [_ep("t1", False, version="0.2.0"), _ep("t2", False, version="0.2.0"), _ep("t3", True, version="0.2.0")],
        proposal_id="p-loss",
        track="boundary_hardening",
        claims_verified=True,
        verification_evidence=("ruff + pytest passed",),
    )
    assert d_loss.decision == "reject"
    assert any("HELD_OUT_NET_REGRESSION" in r for r in d_loss.reasons)

    # 4. Duplicate task_id in bundle -> reject
    d_dup = evaluate_ratchet(
        [_ep("t1", False), _ep("t1", True)],
        [_ep("t1", True, version="0.2.0")],
        proposal_id="p-dup",
        track="code_instrument",
        claims_verified=True,
        verification_evidence=("checked",),
    )
    assert d_dup.decision == "reject"
    assert any("AMBIGUOUS_DUPLICATE_TASKS" in r for r in d_dup.reasons)


def test_ratchet_admit_and_defer_paths() -> None:
    base = [_ep(f"t{i}", False, wall_seconds=20.0) for i in range(6)]
    cand = [_ep(f"t{i}", True, version="0.2.0", wall_seconds=18.0) for i in range(6)]

    # 6 gains, 0 losses -> p = 0.03125 <= 0.05 -> admit even with require_significance=True
    d_admit = evaluate_ratchet(
        base,
        cand,
        proposal_id="p-sig",
        track="code_instrument",
        claims_verified=True,
        verification_evidence=("unit tests + trace review",),
        require_significance=True,
        alpha=0.05,
        min_common_tasks=6,
    )
    assert d_admit.decision == "admit"
    assert d_admit.comparison.mcnemar_p_value == pytest.approx(0.03125)

    # 3 gains, 0 losses -> p = 0.25 > 0.05 -> defer when require_significance=True
    d_defer_sig = evaluate_ratchet(
        base[:3],
        cand[:3],
        proposal_id="p-small",
        track="conditional_skill",
        claims_verified=True,
        verification_evidence=("unit tests",),
        require_significance=True,
        alpha=0.05,
    )
    assert d_defer_sig.decision == "defer"
    assert any("NOT_STATISTICALLY_SIGNIFICANT" in r for r in d_defer_sig.reasons)

    # Neutral pass rate without cost win -> defer
    d_neutral = evaluate_ratchet(
        [_ep("t1", True, wall_seconds=10.0, oracle_calls=4)],
        [_ep("t1", True, version="0.2.0", wall_seconds=10.0, oracle_calls=4)],
        proposal_id="p-neutral",
        track="boundary_hardening",
        claims_verified=True,
        verification_evidence=("unit tests",),
    )
    assert d_neutral.decision == "defer"

    # Lossless 25% cost win -> admit
    d_cost = evaluate_ratchet(
        [_ep("t1", True, wall_seconds=20.0, oracle_calls=4)],
        [_ep("t1", True, version="0.2.0", wall_seconds=14.0, oracle_calls=3)],
        proposal_id="p-cost",
        track="code_instrument",
        claims_verified=True,
        verification_evidence=("proxy dedup verified",),
    )
    assert d_cost.decision == "admit"
    assert any("LOSSLESS_COST_WIN" in r for r in d_cost.reasons)


def test_signed_decision_log_and_cli_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    for idx in range(6):
        _write_episode_json(base_dir / f"t{idx}.json", _ep(f"t{idx}", False))
        _write_episode_json(cand_dir / f"t{idx}.json", _ep(f"t{idx}", True, version="0.2.0"))

    # CLI summarize-episodes
    assert rsi_cli_main(["summarize-episodes", str(base_dir), "--json"]) == 0
    sum_out = json.loads(capsys.readouterr().out)
    assert sum_out["total_episodes"] == 6
    assert sum_out["passed"] == 0

    # CLI check-ratchet
    assert (
        rsi_cli_main(
            [
                "check-ratchet",
                "--baseline",
                str(base_dir),
                "--candidate",
                str(cand_dir),
                "--proposal-id",
                "prop-001",
                "--track",
                "code_instrument",
                "--claims-verified",
                "--evidence",
                "pytest-100-pass",
                "--require-significance",
                "--json",
            ]
        )
        == 0
    )
    check_out = json.loads(capsys.readouterr().out)
    assert check_out["decision"] == "admit"
    assert check_out["comparison"]["gain"] == 6

    # CLI record-decision (append 2 HMAC-signed hash-chained entries)
    log_path = tmp_path / "decisions.jsonl"
    assert (
        rsi_cli_main(
            [
                "record-decision",
                "--log",
                str(log_path),
                "--reviewer",
                "rsi-reviewer-1",
                "--signing-key",
                "secret-key",
                "--baseline",
                str(base_dir),
                "--candidate",
                str(cand_dir),
                "--proposal-id",
                "prop-001",
                "--track",
                "code_instrument",
                "--claims-verified",
                "--evidence",
                "pytest-100-pass",
                "--json",
            ]
        )
        == 0
    )
    rec1 = json.loads(capsys.readouterr().out)["record"]
    assert rec1["prev_record_sha256"] is None
    assert rec1["signature_alg"] == "hmac-sha256"

    # Append a second record chained to rec1
    d2 = evaluate_ratchet(
        load_episodes([base_dir]),
        load_episodes([base_dir]),
        proposal_id="prop-002",
        track="conditional_skill",
        claims_verified=True,
        verification_evidence=("checked",),
    )
    rec2 = append_decision_record(log_path, d2, reviewer="rsi-reviewer-1", signing_key="secret-key")
    assert rec2["prev_record_sha256"] == rec1["record_sha256"]

    verify_ok = verify_decision_log(log_path, signing_key="secret-key")
    assert verify_ok["ok"] is True
    assert verify_ok["count"] == 2

    # Wrong HMAC key fails verification
    verify_bad_key = verify_decision_log(log_path, signing_key="wrong-key")
    assert verify_bad_key["ok"] is False

    # Tampering log line breaks hash chain verification
    tampered = log_path.read_text(encoding="utf-8").replace("prop-001", "prop-999")
    log_path.write_text(tampered, encoding="utf-8")
    verify_tampered = verify_decision_log(log_path, signing_key="secret-key")
    assert verify_tampered["ok"] is False


def test_second_order_casebook_hash_chain_query_and_tamper(tmp_path: Path) -> None:
    path = tmp_path / "casebook.jsonl"
    first = record_case(
        path,
        problem_class="specificity_overshoot",
        pack_id="pack-ligand-sar",
        model="gpt-6.2-sol",
        harness_version="vnext-1.0",
        hypothesis="Damping decoy specificity to 0.90 recovers unseen recall",
        track="code_instrument",
        mutation_summary={"prune": ["ap_knn_collapse"], "patch": ["pr_damped_sweetspot"]},
        expected_delta={"specificity": -0.04, "recall": 0.05},
        observed_delta={"specificity": -0.03, "recall": 0.07},
        verdict="ADMIT",
        falsification_lesson="Recall gain did not transfer to bioisostere probes",
        eval_context={"tasks": ["smdd_001_A_0"], "alpha": 0.05},
    )
    second = record_case(
        path,
        problem_class="specificity_overshoot",
        pack_id="pack-ligand-sar",
        model="deepseek-v4.1-flash-1017",
        harness_version="vnext-1.0",
        hypothesis="Over-tight SMARTS will raise specificity",
        track="conditional_skill",
        mutation_summary={"patch": ["pr_chemotype_breadth"]},
        expected_delta={"specificity": 0.05},
        observed_delta={"specificity": -0.12},
        verdict="REJECT",
        falsification_lesson="Locking [N;H2] crushed recall",
        eval_context={"tasks": ["smdd_001_B_0"]},
    )
    third = record_case(
        path,
        problem_class="interaction_jaccard_boundary",
        pack_id="pack-scaffold-hopping",
        model="gpt-6.2-sol",
        harness_version="vnext-1.0",
        hypothesis="Strict-gt boundary guard prevents 0.750 park",
        track="boundary_hardening",
        mutation_summary={"add": ["ap_stop_at_075"]},
        expected_delta=0.04,
        observed_delta=0.01,
        verdict="DEFER",
        falsification_lesson="One paired task was not enough to admit",
        eval_context={"tasks": ["smdd_003_8OKQ_0"], "require_significance": True},
    )

    assert first["schema"] == CASEBOOK_SCHEMA
    assert first["prev_hash"] is None
    assert second["prev_hash"] == first["record_hash"]
    assert third["prev_hash"] == second["record_hash"]
    chain = verify_casebook_chain(path)
    assert chain["valid"] is True
    assert chain["count"] == 3
    assert chain["head_hash"] == third["record_hash"]

    assert len(query_casebook(path)) == 3
    assert len(query_casebook(path, problem_class="specificity_overshoot")) == 2
    assert len(query_casebook(path, pack_id="pack-scaffold-hopping")) == 1
    assert len(query_casebook(path, model="deepseek-v4.1-flash-1017")) == 1
    assert len(query_casebook(path, verdict="ADMIT")) == 1
    assert query_casebook(path, problem_class="specificity_overshoot", verdict="DEFER") == []

    index = build_casebook_index(query_casebook(path))
    assert set(index) == {"specificity_overshoot", "interaction_jaccard_boundary"}
    assert len(index["specificity_overshoot"]) == 2

    with pytest.raises(ValueError, match="verdict must be one of"):
        record_case(
            path,
            problem_class="bad",
            pack_id="pack-ligand-sar",
            model="gpt-6.2-sol",
            harness_version="v1",
            hypothesis="bad verdict",
            track="code_instrument",
            mutation_summary={},
            expected_delta={},
            observed_delta={},
            verdict="MAYBE",
        )

    tampered = path.read_text(encoding="utf-8").replace(
        "Damping decoy specificity to 0.90 recovers unseen recall",
        "Tampered hypothesis text",
    )
    path.write_text(tampered, encoding="utf-8")
    broken = verify_casebook_chain(path)
    assert broken["valid"] is False
    assert any("record_hash mismatch" in err for err in broken["errors"])
    with pytest.raises(ValueError, match="corrupted casebook chain"):
        record_case(
            path,
            problem_class="specificity_overshoot",
            pack_id="pack-ligand-sar",
            model="gpt-6.2-sol",
            harness_version="v1",
            hypothesis="cannot append after tamper",
            track="code_instrument",
            mutation_summary={},
            expected_delta={},
            observed_delta={},
            verdict="DEFER",
        )


def test_casebook_cli_record_query_verify_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "rsi_casebook.jsonl"
    assert (
        rsi_cli_main(
            [
                "casebook-record",
                "--casebook",
                str(path),
                "--problem-class",
                "deliverable_starvation",
                "--pack",
                "pack-fbdd",
                "--model",
                "deepseek-v4.1-flash-1017",
                "--harness-version",
                "vnext-1.0",
                "--hypothesis",
                "Pre-screen with md-fragment screen avoids Boltz timeout",
                "--track",
                "code_instrument",
                "--mutation-summary",
                '{"add": ["wf_screen_3d"]}',
                "--expected-delta",
                '{"passed": 1}',
                "--observed-delta",
                '{"passed": 1}',
                "--verdict",
                "ADMIT",
                "--falsification-lesson",
                "Large proteins still need adaptive num_samples",
                "--eval-context",
                '{"tasks": ["smdd_005_P48736_0"]}',
                "--json",
            ]
        )
        == 0
    )
    rec_out = json.loads(capsys.readouterr().out)
    assert rec_out["ok"] is True
    assert rec_out["record"]["verdict"] == "ADMIT"
    assert rec_out["record"]["mutation_summary"] == {"add": ["wf_screen_3d"]}

    assert (
        rsi_cli_main(
            [
                "casebook-query",
                "--casebook",
                str(path),
                "--problem-class",
                "deliverable_starvation",
                "--json",
            ]
        )
        == 0
    )
    query_out = json.loads(capsys.readouterr().out)
    assert query_out["count"] == 1
    assert query_out["cases"][0]["pack_id"] == "pack-fbdd"

    assert rsi_cli_main(["casebook-verify", "--casebook", str(path), "--json"]) == 0
    verify_out = json.loads(capsys.readouterr().out)
    assert verify_out["ok"] is True
    assert verify_out["count"] == 1

    path.write_text(
        path.read_text(encoding="utf-8").replace("avoids Boltz timeout", "broken"),
        encoding="utf-8",
    )
    assert rsi_cli_main(["casebook-verify", "--casebook", str(path), "--json"]) == 1
    broken_out = json.loads(capsys.readouterr().out)
    assert broken_out["ok"] is False


def test_record_decision_and_record_generation_auto_writeback_to_sim_casebook(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_dir = tmp_path / "base_cb"
    cand_win_dir = tmp_path / "cand_win_cb"
    cand_lose_dir = tmp_path / "cand_lose_cb"
    for idx in range(4):
        tid = f"task_001_T{idx}_0"
        _write_episode_json(
            base_dir / f"{tid}.json",
            _ep(tid, idx < 2, wall_seconds=20.0, oracle_calls=4.0),
        )
        _write_episode_json(
            cand_win_dir / f"{tid}.json",
            _ep(tid, True, version="0.2.0", wall_seconds=16.0, oracle_calls=3.0),
        )
        _write_episode_json(
            cand_lose_dir / f"{tid}.json",
            _ep(tid, False, version="0.2.0", wall_seconds=25.0, oracle_calls=5.0),
        )

    log_path = tmp_path / "decisions_cb.jsonl"
    cb_path = tmp_path / "auto_casebook.jsonl"

    # 1. record-decision ADMIT -> auto-appends ADMIT casebook entry
    assert (
        rsi_cli_main(
            [
                "record-decision",
                "--log",
                str(log_path),
                "--reviewer",
                "auto-rsi",
                "--notes",
                "Damped threshold improved recall",
                "--casebook",
                str(cb_path),
                "--problem-class",
                "specificity_overshoot",
                "--model",
                "gpt-6.2-sol",
                "--baseline",
                str(base_dir),
                "--candidate",
                str(cand_win_dir),
                "--proposal-id",
                "prop-admit-cb",
                "--track",
                "conditional_skill",
                "--claims-verified",
                "--evidence",
                "pytest-pass",
                "--json",
            ]
        )
        == 0
    )
    admit_payload = json.loads(capsys.readouterr().out)
    cb_admit = admit_payload["casebook_record"]
    assert cb_admit is not None
    assert cb_admit["verdict"] == "ADMIT"
    assert cb_admit["pack_id"] == "pack-ligand-sar"
    assert cb_admit["problem_class"] == "specificity_overshoot"
    assert cb_admit["model"] == "gpt-6.2-sol"
    assert cb_admit["observed_delta"]["net_gain"] == 2
    assert cb_admit["observed_delta"]["wall_ratio"] == pytest.approx(0.8)
    assert cb_admit["falsification_lesson"] == ""

    # 2. record-decision REJECT -> auto-appends REJECT casebook entry with falsification_lesson
    assert (
        rsi_cli_main(
            [
                "record-decision",
                "--log",
                str(log_path),
                "--reviewer",
                "auto-rsi",
                "--casebook",
                str(cb_path),
                "--problem-class",
                "over_tight_smarts",
                "--model",
                "gpt-6.2-sol",
                "--baseline",
                str(base_dir),
                "--candidate",
                str(cand_lose_dir),
                "--proposal-id",
                "prop-reject-cb",
                "--track",
                "conditional_skill",
                "--claims-verified",
                "--evidence",
                "pytest-pass",
                "--json",
            ]
        )
        == 0
    )
    reject_payload = json.loads(capsys.readouterr().out)
    cb_reject = reject_payload["casebook_record"]
    assert cb_reject is not None
    assert cb_reject["verdict"] == "REJECT"
    assert cb_reject["observed_delta"]["net_gain"] == -2
    assert "HELD_OUT_NET_REGRESSION" in cb_reject["falsification_lesson"]

    # 3. record-generation with tmp_path --repo-root containing packs/casebook.jsonl
    src_root = find_repo_root()
    fake_root = tmp_path / "fake_repo"
    for sub in ("profiles", "skills", "packs"):
        shutil.copytree(src_root / sub, fake_root / sub)
    repo_cb = fake_root / "packs" / "casebook.jsonl"
    shutil.copyfile(cb_path, repo_cb)

    # CANDIDATE_READY verdict skips writing to casebook
    assert (
        rsi_cli_main(
            [
                "record-generation",
                "--pack",
                "pack-ligand-sar",
                "--generation",
                "gen_ready",
                "--diagnosis",
                "Staged candidate awaiting held-out run",
                "--verdict",
                "CANDIDATE_READY",
                "--no-update-pack",
                "--repo-root",
                str(fake_root),
                "--json",
            ]
        )
        == 0
    )
    ready_out = json.loads(capsys.readouterr().out)
    assert ready_out["casebook_record"] is None

    # Paired episodes on record-generation auto-appends REJECT to <repo_root>/packs/casebook.jsonl
    assert (
        rsi_cli_main(
            [
                "record-generation",
                "--pack",
                "pack-ligand-sar",
                "--generation",
                "gen_rej",
                "--diagnosis",
                "Over-tight linker span regressed recall",
                "--baseline",
                str(base_dir),
                "--candidate",
                str(cand_lose_dir),
                "--track",
                "conditional_skill",
                "--problem-class",
                "linker_span_overtight",
                "--model",
                "deepseek-v4.1-flash-1017",
                "--claims-verified",
                "--evidence",
                "paired-eval",
                "--no-update-pack",
                "--repo-root",
                str(fake_root),
                "--json",
            ]
        )
        == 0
    )
    gen_rej_out = json.loads(capsys.readouterr().out)
    assert gen_rej_out["casebook_record"] is not None
    assert gen_rej_out["casebook_record"]["verdict"] == "REJECT"
    assert gen_rej_out["casebook_record"]["problem_class"] == "linker_span_overtight"
    assert "HELD_OUT_NET_REGRESSION" in gen_rej_out["casebook_record"]["falsification_lesson"]

    chain = verify_casebook_chain(repo_cb)
    assert chain["valid"] is True
    assert chain["count"] == 3
