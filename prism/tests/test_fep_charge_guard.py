"""Synthetic charge guards, without GROMACS or trajectory analysis."""

import json

import pytest

from prism import physics_readout as phys
from prism.fep.modeling.leg_writer import LegWriter


def _hybrid(root, charge_b=0):
    path = root / "common/hybrid/hybrid.itp"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"[ atoms ]\n1 C 1 HYB C1 1 0 12 C {charge_b} 12\n")
    return path


def test_leg_copy_rejects_fractional_drift_before_writes(tmp_path):
    _hybrid(tmp_path, 0.002)
    source = tmp_path / "source"
    source.mkdir()
    (source / "topol.top").write_text("[ molecules ]\nHYB 1\n")
    (source / "solv_ions.gro").write_text("synthetic")
    leg = tmp_path / "bound"
    (leg / "input").mkdir(parents=True)
    with pytest.raises(ValueError, match="UNSUPPORTED_FEP_COION"):
        LegWriter(tmp_path).copy_prism_system_to_leg(source, leg, "bound")
    assert not any(p.is_file() for p in leg.rglob("*"))
    assert not phys.audit_fep_physics_l0_plus(tmp_path)["passed"]


@pytest.mark.parametrize("row", ["2 C", "2 C 1 HYB C2 1 nan 12", "1 C 1 HYB C2 1 0 12", "#include \"charges.itp\""])
def test_hybrid_charge_is_not_a_partial_sum(tmp_path, row):
    path = _hybrid(tmp_path)
    path.write_text(path.read_text() + row + "\n")
    with pytest.raises(ValueError):
        LegWriter(tmp_path).apply_alchemical_coion(tmp_path / "bound", "bound")
    audit = phys.audit_fep_physics_l0_plus(tmp_path)
    assert not audit["passed"] and audit["charge_audit"]["ligand_delta_q"] is None
    assert any(f.startswith("INVALID_HYBRID_CHARGES") for f in audit["flags"])
    json.dumps(audit, allow_nan=False)


def test_missing_repeat_is_not_a_charge_preserving_leg(tmp_path):
    _hybrid(tmp_path)
    (tmp_path / "bound/repeat2").mkdir(parents=True)
    (tmp_path / "unbound/repeat1").mkdir(parents=True)
    audit = phys.audit_fep_physics_l0_plus(tmp_path, repeat=2)
    assert not audit["passed"]
    assert audit["charge_audit"]["legs"]["unbound"]["status"] == "missing_leg"


def test_zero_delta_receipts_do_not_verify_either_box(tmp_path):
    _hybrid(tmp_path, -1)
    for name, source in (("bound", "existing_CL"), ("unbound", "replaced_SOL")):
        leg = tmp_path / name / "repeat1"
        leg.mkdir(parents=True)
        receipt = dict(leg=name, coion_name="ALCH_CL", sources=[source], net_system_delta_q=0)
        (leg / "coion_metadata.json").write_text(json.dumps(receipt))
    audit = phys.audit_fep_physics_l0_plus(tmp_path)
    assert not audit["passed"] and audit["coion_applied"] is None
    assert "UNSUPPORTED_FEP_COION" in audit["flags"]
    legs = audit["charge_audit"]["legs"]
    assert legs["bound"]["metadata"]["sources"] == ["existing_CL"]
    assert legs["unbound"]["metadata"]["sources"] == ["replaced_SOL"]


@pytest.mark.parametrize("bad", ["{", "null", '{"leg":"bound"}', '{"leg":"unbound","net_system_delta_q":NaN}'])
def test_missing_and_invalid_records_are_repeat_local(tmp_path, bad):
    _hybrid(tmp_path, 1)
    for name in ("bound", "unbound"):
        leg = tmp_path / name
        (leg / "repeat2").mkdir(parents=True)
        (leg / "coion_metadata.json").write_text(json.dumps({"leg": name}))
    (tmp_path / "unbound/repeat2/coion_metadata.json").write_text(bad)
    audit = phys.audit_fep_physics_l0_plus(tmp_path, repeat=2)
    assert not audit["passed"]
    legs = audit["charge_audit"]["legs"]
    assert legs["bound"]["status"] == "missing"
    assert legs["unbound"]["status"] == "invalid" and legs["unbound"]["error"]
    json.dumps(audit, allow_nan=False)


def test_unbound_artifacts_veto_otherwise_valid_edge(tmp_path, monkeypatch):
    def estimate(*args, **kwargs):
        return dict(dg_kcal_mol=1, uncertainty_kcal_mol=0.1, overlap_min=0.3,
                    dg_first_half_kcal_mol=1, dg_second_half_kcal_mol=1, estimator="synthetic")

    monkeypatch.setattr(phys, "_try_estimate_leg_alchemlyb", estimate)
    _hybrid(tmp_path)
    for name in ("bound", "unbound"):
        for index in range(2):
            window = tmp_path / name / f"window_{index:02}"
            window.mkdir(parents=True)
            (window / "dhdl.xvg").write_text("0 0\n")
    leg = tmp_path / "unbound"
    assert LegWriter(tmp_path).apply_alchemical_coion(leg, "unbound") is None
    clean = phys.extract_fep_edge_readout(tmp_path)
    assert clean["converged"] and clean["physics_l0_plus_audit"]["coion_applied"] is False

    (leg / "topol.top").write_text("[ molecules ]\nHYB 1\nALCH_CL 1\n")
    edge = phys.extract_fep_edge_readout(tmp_path)
    assert edge["topology_l0_audit"]["passed"]
    assert not edge["topology_l0_passed"] and not edge["converged"]
    (leg / "coion_metadata.json").mkdir()
    audit = phys.audit_fep_physics_l0_plus(tmp_path)
    assert not audit["passed"] and "COION_METADATA_UNREADABLE(unbound)" in audit["flags"]

    path = _hybrid(tmp_path, "NaN")
    for extra in ("", "2 C 1 HYB C2 1 1 12\n"):
        path.write_text(path.read_text() + extra)
        bad = phys.extract_fep_edge_readout(tmp_path)
        topology = bad["topology_l0_audit"]
        assert not bad["topology_l0_passed"] and not topology["passed"]
        assert "MISSING_OR_INVALID_HYBRID_ATOMS" in topology["reasons"]
        assert all(topology[key] is None for key in ("q_state_a", "q_state_b", "net_charge_change"))
        assert bad["physics_l0_plus_audit"]["charge_audit"]["ligand_delta_q"] is None
        json.dumps(bad, allow_nan=False)
