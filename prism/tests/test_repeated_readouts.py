"""Offline tests for repeated observations in a native PRISM summary."""

import json

import pytest

from prism.evidence_contracts import inspect_report
from prism.physics_readout import compile_prism_bridge_summary


def _md(run, rmsd, occupancy, **updates):
    return {
        "parent_id": "candidate",
        "md_dir": f"run{run}",
        "trajectory_path": f"run{run}/sample.xtc",
        "trajectory_sha256": str(run) * 64,
        "topology_sha256": "a" * 64,
        "metadata": {"replica_id": run},
        "premise_scope": {"pose_cluster": str(run)},
        "ligand_rmsd_angstrom": rmsd,
        "protein_rmsd_angstrom": 1.5,
        "contact_occupancy": occupancy,
        "converged": True,
        **updates,
    }


def _edge(run, ddg, **updates):
    return {
        "from_id": "reference",
        "to_id": "candidate",
        "edge_id": "reference->candidate",
        "fep_dir": "fep",
        "repeat": run,
        "estimator": "BAR",
        "converged": True,
        "ddg_kcal_mol": ddg,
        "dg_complex_kcal_mol": ddg + 1,
        "dg_solvent_kcal_mol": 1.0,
        "phase_space_overlap": 0.1,
        "hysteresis_kcal_mol": 0.3,
        **updates,
    }


def _network(passed=True):
    return {
        "anchor_ligand": "reference",
        "relative_dg_kcal_mol": {"reference": 0, "candidate": -1.5},
        "network_converged": passed,
    }


def test_repeated_md_preserves_opposite_observations_and_their_sources_in_either_order():
    inputs = [_md(1, 1.5, 0.9), _md(2, 5.0, 0.5)]
    for ordered in (inputs, inputs[::-1]):
        report = json.loads(json.dumps(compile_prism_bridge_summary(ordered)))
        assert report["records"] == report["results"]
        assert len(report["records"]) == 2
        for src, row in zip(ordered, report["records"]):
            assert row["parent_id"] == "candidate" and row["result_type"] == "prism_md"
            assert row["converged"] is True
            for key in ("ligand_rmsd_angstrom", "contact_occupancy", "premise_scope"):
                assert row[key] == src[key]
            for key in ("trajectory_path", "trajectory_sha256", "md_dir", "topology_sha256"):
                assert row["metadata"][key] == src[key]
            assert row["metadata"]["replica_id"] == src["metadata"]["replica_id"]


def test_partial_md_observations_never_form_a_synthetic_pair():
    first, second = compile_prism_bridge_summary([_md(1, 1.5, None), _md(2, None, 0.9)])["records"]
    assert first["ligand_rmsd_angstrom"] == 1.5 and "contact_occupancy" not in first
    assert second["contact_occupancy"] == 0.9 and "ligand_rmsd_angstrom" not in second


@pytest.mark.parametrize(
    "veto", [{"convergence_unreported": True}, {"metadata": {"quality_passed": False}}, {"diagnostic_only": True}]
)
def test_md_repeat_keeps_its_own_quality_flags(veto):
    first, second = compile_prism_bridge_summary([_md(1, 1.5, 0.9, **veto), _md(2, 1.5, 0.9)])["records"]
    assert first["converged"] is False
    assert second["converged"] is True
    assert "convergence_unreported" not in second["metadata"]


@pytest.mark.parametrize("md_passed,network_passed", [(True, False), (False, True), (True, True)])
def test_independent_md_and_fep_convergence_for_same_parent(md_passed, network_passed):
    report = compile_prism_bridge_summary(
        [_md(1, 1.5, 0.9, converged=md_passed), _md(2, 1.0, 0.9, parent_id="reference")],
        [_edge(1, -1.5)],
        fep_network=_network(network_passed),
    )
    md, anchor, fep = report["records"]
    assert md["parent_id"] == fep["parent_id"] == "candidate"
    assert md["converged"] is md_passed and fep["converged"] is network_passed
    assert md["result_type"] == anchor["result_type"] == "prism_md"
    assert anchor["converged"] and anchor["parent_id"] == "reference"
    for row in (md, anchor):
        assert "ddg_kcal_mol" not in row and "estimator" not in row
    assert fep["result_type"] == "prism_fep" and fep["estimator"] == "BAR"
    assert fep["ddg_kcal_mol"] == -1.5 and "contact_occupancy" not in fep
    assert fep["metadata"]["anchor_ligand"] == "reference"
    assert ("failed_network_convergence" in inspect_report(report)[0]) is not network_passed


def test_fep_repeats_are_distinct_without_a_fit_and_support_one_estimate_with_a_fit():
    inputs = [_edge(1, -2.0), _edge(2, -1.0, converged=False)]
    for ordered in (inputs, inputs[::-1]):
        rows = compile_prism_bridge_summary(fep_edges=ordered, fep_network={})["records"]
        assert len(rows) == 2
        for edge, row in zip(ordered, rows):
            assert row["ddg_kcal_mol"] == edge["ddg_kcal_mol"]
            assert row["converged"] is edge["converged"]
            assert row["metadata"]["edge_sources"] == [edge]
        (node,) = compile_prism_bridge_summary(fep_edges=ordered, fep_network=_network())["records"]
        assert node["converged"] is False
        assert node["ddg_kcal_mol"] == -1.5
        assert node["metadata"]["edge_sources"] == ordered
        assert "dg_complex_kcal_mol" not in node


@pytest.mark.parametrize("same_scope", [False, True])
def test_network_only_shares_scope_when_all_repeats_agree(same_scope):
    scope = {"pose_cluster": "a"}
    edges = [
        _edge(1, -2.0, premise_scope=scope),
        _edge(2, -1.0, premise_scope=scope if same_scope else {"pose_cluster": "b"}),
    ]
    for ordered in (edges, edges[::-1]):
        (node,) = compile_prism_bridge_summary(fep_edges=ordered, fep_network=_network())["records"]
        assert node.get("premise_scope") == (scope if same_scope else None)
        assert [e["premise_scope"] for e in node["metadata"]["edge_sources"]] == [e["premise_scope"] for e in ordered]


@pytest.mark.parametrize("network", [{}, _network()])
def test_nested_fep_audit_can_only_veto_its_own_result(network):
    edge = _edge(1, -1.5, physics_l0_plus_audit={"passed": False, "flags": ["synthetic"]})
    md, fep = compile_prism_bridge_summary([_md(1, 1.5, 0.9)], [edge], fep_network=network)["records"]
    assert md["converged"] and "l0_plus_passed" not in md
    assert not fep["converged"] and not fep["l0_plus_passed"]
    assert fep["physics_l0_plus_audit"] == edge["physics_l0_plus_audit"]


def test_shared_failed_control_still_vetoes_every_run():
    report = compile_prism_bridge_summary(
        [_md(1, 1.5, 0.9), _md(2, 5.0, 0.5)],
        [_edge(1, -1.5)],
        fep_network=_network(),
        control_gate={"passed_gate": False},
    )
    assert len(report["records"]) == 3
    assert all(not row["converged"] and row["status"] == "protocol_control_failed" for row in report["records"])
