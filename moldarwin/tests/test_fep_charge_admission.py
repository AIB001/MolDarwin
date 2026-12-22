"""Charge evidence must veto inconsistent PRISM summaries before feedback."""

import pytest

from md_harness.physics_feedback import topology_rejections


@pytest.mark.parametrize("metadata", [
    {"coion_applied": True},
    {"physics_l0_plus_audit": {"passed": True, "coion_applied": False, "complexity": {"delta_q": 1}}},
    {"physics_l0_plus_audit": {"passed": True, "coion_metadata": {"net_system_delta_q": 0}}},
    {"topology_l0_audit": {"passed": True, "net_charge_change": 0, "q_state_a": 0, "q_state_b": -1}},
    {"topology_l0_audit": {"passed": True, "net_charge_change": None}},
    {"physics_l0_plus_audit": {"charge_audit": {"passed": False}}},
])
def test_unsupported_or_inconsistent_charge_evidence_is_rejected(metadata):
    assert topology_rejections({"topology_l0_passed": True, **metadata})


def test_charge_preserving_receipt_needs_both_legs(tmp_path):
    from prism.physics_readout import audit_fep_physics_l0_plus

    (tmp_path / "hybrid.itp").write_text("[ atoms ]\n1 C 1 HYB C1 1 0 12 C 0 12\n")
    for leg in ("bound", "unbound"):
        (tmp_path / leg).mkdir()
    physics = audit_fep_physics_l0_plus(tmp_path)
    evidence = {"physics_l0_plus_audit": physics}
    assert not topology_rejections(evidence)
    del physics["charge_audit"]["legs"]["unbound"]
    assert "TOPOLOGY_CHARGE_AUDIT_FAILED" in topology_rejections(evidence)
