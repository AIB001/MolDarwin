"""Decision invariants for independent FEP observations and raw leg readout."""

import math

import pytest

from prism import physics_readout as phys


def edge(start, end, value, sigma=0.1, **updates):
    return {
        "from_id": start, "to_id": end, "ddg_kcal_mol": value, "ddg_err_kcal_mol": sigma,
        "converged": True, "phase_space_overlap": 0.3, "hysteresis_kcal_mol": 0.1, **updates,
    }


def test_reference_declaration_controls_actionability_not_input_order():
    edges = [edge("A", "B", -3), edge("B", "C", 2)]
    for ordered in [edges, edges[::-1]]:
        unqualified = phys.compile_prism_bridge_summary(fep_edges=ordered)
        assert not unqualified["fep_network"]["reference_declared"]
        assert all(r["metadata"]["diagnostic_only"] and not r["converged"] for r in unqualified["records"])
        net = phys.analyze_fep_network(ordered, anchor_ligand="A")
        assert net["relative_dg_kcal_mol"] == {"A": 0, "B": -3, "C": -1}
        assert net["cycle_closure_tested"] is False
        records = phys.compile_prism_bridge_summary(fep_edges=ordered, fep_network=net)["records"]
        assert all(r["converged"] for r in records)
    with pytest.raises(ValueError, match="anchor"):
        phys.analyze_fep_network(edges, anchor_ligand="X")


@pytest.mark.parametrize("updates", [
    {"converged": False}, {"hysteresis_kcal_mol": 7}, {"quality_passed": False},
    {"ddg_err_kcal_mol": None}, {"bound_hysteresis_kcal_mol": 3, "unbound_hysteresis_kcal_mol": 3},
])
def test_failed_path_cannot_validate_downstream_node(updates):
    edges = [edge("A", "B", -5, **updates), edge("B", "C", 2)]
    net = phys.analyze_fep_network(edges, anchor_ligand="A")
    assert not net["network_converged"] and net["relative_dg_kcal_mol"] is None
    assert net["n_edges_valid"] == 1 and net["connected_components"] == 2
    assert not any(r["converged"] for r in phys.compile_prism_bridge_summary(fep_edges=edges, fep_network=net)["records"])


def test_cached_fit_is_order_independent_but_bound_to_all_sources():
    edges = [edge("A", "B", -1), edge("B", "C", -1)]
    fit = phys.analyze_fep_network(edges, anchor_ligand="A")
    summary = phys.compile_prism_bridge_summary(fep_edges=edges[::-1], fep_network=fit)
    assert all(row["converged"] for row in summary["records"])
    for change in ({"quality_passed": False}, {"ddg_kcal_mol": 2}, {"ddg_err_kcal_mol": 0.8}):
        with pytest.raises(ValueError, match="refit"):
            phys.compile_prism_bridge_summary(fep_edges=[dict(edges[0], **change), edges[1]], fep_network=fit)
    del fit["edge_set_sha256"]
    legacy = phys.compile_prism_bridge_summary(fep_edges=edges, fep_network=fit)
    assert all(row["metadata"]["diagnostic_only"] for row in legacy["records"])


def test_covariance_of_anchored_contrasts():
    edges = [edge("A", "B", -0.55, 0.45), edge("B", "C", -0.1, 0.05)]
    net = phys.analyze_fep_network(edges, anchor_ligand="A")
    rows = phys.compile_prism_bridge_summary(fep_edges=edges, fep_network=net)["records"]
    assert {r["parent_id"]: r["ddg_err_kcal_mol"] for r in rows} == pytest.approx(
        {"B": 0.45, "C": math.hypot(0.45, 0.05)}, abs=1e-6
    )
    parallel = phys.analyze_fep_network([edge("A", "B", 1), edge("B", "A", -1)], anchor_ligand="A")
    assert parallel["relative_dg_err_kcal_mol"]["B"] == pytest.approx(0.1 / math.sqrt(2), abs=1e-6)


@pytest.mark.parametrize("vertices", ["ABCDE", "AB"])
def test_cycle_basis_includes_long_and_reverse_loops(vertices):
    edges = [edge(u, v, -2) for u, v in zip(vertices, vertices[1:] + vertices[0])]
    net = phys.analyze_fep_network(edges, anchor_ligand="A")
    assert net["cycles_checked"] == net["cycles_exceeding_limit"] == 1
    assert net["max_cycle_closure_abs_kcal_mol"] == 2 * len(edges)
    assert not net["network_converged"]


def test_distinct_physical_checks_and_duplicate_observations(tmp_path):
    forward = edge("A", "B", 1, fep_dir=str(tmp_path), repeat=1)
    duplicate = dict(forward, ddg_kcal_mol=3)
    for ordered in ([forward, duplicate], [duplicate, forward]):
        net = phys.analyze_fep_network(ordered, anchor_ligand="A")
        assert net["n_edges_valid"] == 0 and not net["network_converged"]
        assert net["replicate_consistency"]["passed"] is None
    repeat = dict(duplicate, repeat=2)
    net = phys.analyze_fep_network([forward, repeat], anchor_ligand="A")
    assert net["replicate_consistency"]["passed"] is False
    assert net["forward_reverse_consistency"]["passed"] is None
    assert abs(net["cycles"][0]["standardized_residual"]) == pytest.approx(14.1421)
    net = phys.analyze_fep_network([forward, edge("B", "A", -1)], anchor_ligand="A")
    assert net["forward_reverse_consistency"]["passed"] is True
    assert net["replicate_consistency"]["passed"] is None


@pytest.mark.parametrize("rows,reason", [
    ("1 C 1 LIG C1 1 0 12 DUM_C 0 12\n2 H 1 LIG H1 1 0 1.0", "NO_MAPPED_REAL_HEAVY_ATOM"),
    ("1 C 1 LIG C1 1 0 12\n2 N 1 LIG N1 1 0", "MISSING_OR_INVALID_HYBRID_ATOMS"),
    ("1 C 1 LIG C1 1 0.5 12", "NONINTEGER_ENDPOINT_CHARGE"),
])
def test_old_hybrid_must_satisfy_the_same_core_checks(tmp_path, rows, reason):
    itp = tmp_path / "hybrid.itp"
    itp.write_text("[ atoms ]\n" + rows + "\n")
    audit = phys.audit_hybrid_topology_l0(itp)
    assert not audit["passed"] and reason in audit["reasons"]


def test_repeat_and_window_identity(tmp_path):
    for leg, repeat in [("bound", 1), ("unbound", 2)]:
        for index in range(2):
            path = tmp_path / leg / f"repeat{repeat}" / f"window_{index:02}" / "dhdl.xvg"
            path.parent.mkdir(parents=True)
            path.write_text("0 0\n")
    for repeat in [1, 2, 3]:
        with pytest.raises(FileNotFoundError):
            phys.extract_fep_edge_readout(tmp_path, repeat=repeat)
    path.unlink()
    with pytest.raises(FileNotFoundError, match="production XVG"):
        phys._resolve_fep_leg_dir(tmp_path, "unbound", 2)


def test_leg_drift_does_not_cancel_and_absent_topology_is_unverified(tmp_path, monkeypatch):
    def estimate(*args, **kwargs):
        return dict(dg_kcal_mol=1, uncertainty_kcal_mol=0.1, overlap_min=0.3,
                    adjacent_lambda_overlap=[0.3], dg_first_half_kcal_mol=0,
                    dg_second_half_kcal_mol=3, estimator="BAR_stdlib")

    monkeypatch.setattr(phys, "_try_estimate_leg_alchemlyb", estimate)
    for leg in ("bound", "unbound"):
        for index in range(2):
            path = tmp_path / leg / f"window_{index:02}" / "dhdl.xvg"
            path.parent.mkdir(parents=True)
            path.write_text("0 0\n")
    assert not phys.extract_fep_edge_readout(tmp_path)["topology_l0_passed"]
    (tmp_path / "hybrid.itp").write_text("[ atoms ]\n1 C 1 HYB C1 1 0 12 C 0 12\n")
    result = phys.extract_fep_edge_readout(tmp_path)
    assert result["topology_l0_passed"] and result["hysteresis_kcal_mol"] == 0
    assert not result["converged"]
