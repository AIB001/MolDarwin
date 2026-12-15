"""Synthetic readout integrity tests. No molecular simulation or filesystem inputs."""

import json

import pytest

from prism.evidence_contracts import REPORT_SCHEMA, inspect_report, review_details
from prism.evidence_signals import report_signals
from prism.physics_readout import compile_prism_bridge_summary, evaluate_md_control_gate


def replica(**kwargs):
    return {"converged": True, "ligand_rmsd_angstrom": 1.0, "contact_occupancy": 0.9, **kwargs}


def test_complete_independent_controls():
    gate = evaluate_md_control_gate([replica(trajectory_sha256="a"), replica(trajectory_sha256="b")])
    assert gate["passed_gate"] and gate["replicas_evaluated"] == 2
    report = compile_prism_bridge_summary([replica(parent_id="x")], control_gate=gate)
    assert inspect_report(report) == (set(), set())


@pytest.mark.parametrize(
    "bad",
    [
        {"contact_occupancy": None},
        {"ligand_rmsd_angstrom": float("nan")},
        {"contact_occupancy": True},
        {"converged": False},
        {"converged": "False"},
        {"metadata": {"control_gate_passed": False}},
        {"status": "diverged"},
    ],
)
def test_incomplete_or_failed_control_is_never_a_pass(bad):
    gate = evaluate_md_control_gate([replica(), replica(**bad)])
    assert not gate["passed_gate"]
    assert len(gate["replica_tail_rmsds_A"]) == len(gate["replica_occupancies"]) == gate["replicas_evaluated"]
    report = compile_prism_bridge_summary([replica(parent_id="x")], control_gate=gate)
    assert report["records"][0]["converged"] is False
    assert "control_failed" in inspect_report(report)[0]


def test_incomplete_pair_and_duplicate_provenance_cannot_make_a_quorum():
    partial = evaluate_md_control_gate([replica(), replica(contact_occupancy=None), replica(ligand_rmsd_angstrom=None)])
    assert partial["replicas_evaluated"] == 1
    assert not partial["checks"]["complete_pairs"] and not partial["passed_gate"]
    duplicate = evaluate_md_control_gate([replica(trajectory_sha256="same")] * 2)
    assert duplicate["replicas_evaluated"] == 1 and not duplicate["passed_gate"]
    report = compile_prism_bridge_summary([replica()], control_gate=partial)
    assert "control_evidence_incomplete" in inspect_report(report)[1]


def test_missing_and_contradictory_flags_fail_closed():
    report = compile_prism_bridge_summary([{"parent_id": "x"}, replica(parent_id="x")])
    assert report["records"][0]["converged"] is False
    assert "convergence_unreported" in inspect_report(report)[1]
    with pytest.raises(ValueError):
        compile_prism_bridge_summary([replica()], control_gate={"passed_gate": "False"})
    gate = {"passed_gate": True, "checks": {"sufficient_replicas": False}}
    report = compile_prism_bridge_summary([replica()], control_gate=gate)
    assert gate["passed_gate"] and report["control_gate"]["passed_gate"] is False
    assert report["records"][0]["status"] == "protocol_control_failed"
    assert "failed_control_gate_passed" in inspect_report(report)[0]


def test_late_failed_edge_vetoes_network_estimate_but_not_independent_edges():
    edges = [
        {"from_id": "a", "to_id": "b", "converged": True, "topology_l0_passed": True},
        {"from_id": "c", "to_id": "b", "converged": True, "topology_l0_passed": False},
    ]
    for network in ({}, {"relative_dg_kcal_mol": {"b": 0.0}, "network_converged": True}):
        report = compile_prism_bridge_summary(fep_edges=edges, fep_network=network)
        expected = [False] if network else [True, False]
        assert [row["converged"] for row in report["records"]] == expected
        assert [row["topology_l0_passed"] for row in report["records"]] == expected
        assert "failed_topology_l0_passed" in inspect_report(report)[0]


def test_bounded_native_details_never_echo_record_fields():
    report = {
        "schema": REPORT_SCHEMA,
        "records": [
            {"parent_id": "secret-id", "estimator": "secret-a"},
            {"estimator": "secret-b", "converged": True, "metadata": {"control_gate_passed": False}},
        ],
    }
    required, signals = inspect_report(report)
    assert "failed_control_gate_passed" in required
    assert signals == {"mixed_estimators", "control_unreported", "convergence_unreported"}
    assert review_details(report, []) == {}
    assert review_details(report, ["mixed_estimators"]) == {"mixed_estimators": {"distinct": 2, "records": 2}}
    details = review_details(report, sorted(signals))
    assert set(details) == signals
    assert "secret" not in json.dumps(details) and len(json.dumps(details).encode()) <= 600


def test_inconsistent_imported_receipt_cannot_override_evidence():
    gate = evaluate_md_control_gate([replica(), replica()])
    gate["replica_occupancies"].pop()
    report = compile_prism_bridge_summary([replica()], control_gate=gate)
    assert report["control_gate"]["passed_gate"] is False
    assert report["records"][0]["converged"] is False
    required, signals = inspect_report(report)
    assert "control_pair_mismatch" in required
    assert review_details(report, sorted(signals)) == {
        "control_evidence_incomplete": {"evaluated": 2, "rmsds": 2, "occupancies": 1}
    }


def test_original_failure_and_network_veto_survive_aggregation():
    report = compile_prism_bridge_summary(
        [replica(parent_id="x", status="failed_quality_check"), replica(parent_id="x")],
        fep_edges=[{"to_id": "y", "converged": True}],
        fep_network={"network_converged": False},
    )
    assert report["records"][0]["status"] == "failed_quality_check"
    assert [row["converged"] for row in report["records"]] == [False, True, False]
    assert "failed_network_convergence" in inspect_report(report)[0]


@pytest.mark.parametrize("bad", [None, True, 2.0, -0.1])
def test_imported_pairs_must_contain_valid_numbers(bad):
    gate = evaluate_md_control_gate([replica(), replica()])
    gate["replica_occupancies"][0] = bad
    report = compile_prism_bridge_summary([replica()], control_gate=gate)
    assert not report["control_gate"]["passed_gate"]
    assert "invalid_control_readout" in inspect_report(report | {"control_gate": gate})[0]


def test_review_and_coverage_share_the_same_missing_evidence():
    report = {
        "schema": REPORT_SCHEMA,
        "records": [
            {"estimator": " private ", "converged": True},
            {"estimator": "private", "converged": True, "metadata": {"convergence_unreported": True}},
            {"estimator": " "},
            {"estimator": 7},
        ],
    }
    assert inspect_report(report) == (set(), {"control_unreported", "convergence_unreported"})
    assert review_details(report, ["convergence_unreported"])["convergence_unreported"]["missing"] == 3
    assert report_signals(report) == {"estimator_coverage": 0.5, "convergence_coverage": 0.25}
    report["records"][1]["metadata"]["convergence_unreported"] = "false"
    for check in (report_signals, inspect_report):
        with pytest.raises(ValueError, match="convergence_unreported"):
            check(report)


def test_unreported_convergence_survives_merging_with_another_record():
    partial = {"parent_id": "a", "converged": True, "metadata": {"convergence_unreported": True}}
    report = compile_prism_bridge_summary([partial, {"parent_id": "a", "converged": True}])
    assert report["records"][0]["converged"] is False
    assert "convergence_unreported" in inspect_report(report)[1]
    with pytest.raises(ValueError, match="requires review"):
        report_signals(report)


def test_imported_summary_cannot_clear_a_nested_failure():
    row = {"converged": True, "topology_l0_passed": True, "topology_l0_audit": {"passed": False}}
    report = {"schema": REPORT_SCHEMA, "records": [row]}
    assert "failed_topology_l0_passed" in inspect_report(report)[0]
    with pytest.raises(ValueError, match="requires review"):
        report_signals(report)


@pytest.mark.parametrize("network", [{}, {"relative_dg_kcal_mol": {"b": 0}, "network_converged": True}])
@pytest.mark.parametrize("other", ["private-b", " ", "private-a "])
def test_aggregated_estimator_provenance_is_order_independent(network, other):
    edges = [
        {"from_id": src, "to_id": "b", "converged": True, "estimator": name}
        for src, name in [("a", "private-a"), ("c", other)]
    ]
    for ordered in (edges, edges[::-1]):
        report = compile_prism_bridge_summary(fep_edges=ordered, fep_network=network)
        if network:
            specific = other.strip() == "private-a"
            assert report["records"][0].get("estimator") == ("private-a" if specific else None)
            assert report_signals(report)["estimator_coverage"] == float(specific)
        else:
            assert [r.get("estimator") for r in report["records"]] == [e["estimator"].strip() or None for e in ordered]
            assert report_signals(report)["estimator_coverage"] == (1.0 if other.strip() else 0.5)
        assert ("mixed_estimators" in inspect_report(report)[1]) == (other == "private-b")
        details = review_details(report, ["mixed_estimators"])
        assert "private" not in json.dumps(details)
