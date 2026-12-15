"""Regression tests verifying correctness and semantics of Wave 1-3 performance speedups."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest


def test_hmr_conservation_idempotency_and_fep_mass_invariance(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from prism.physics_readout import apply_hmr_to_itp

    itp = tmp_path / "hybrid.itp"
    itp.write_text(
        "[ atoms ]\n"
        "; nr type resnr res atom cgnr charge mass typeB chargeB massB\n"
        "  1  c3  1  HYB  C1  1  0.000  12.0110  c3  0.000  12.0110\n"
        "  2  hc  1  HYB  H1  1  0.000   1.0080  hc  0.000   1.0080\n"
        "  3  hc  1  HYB  H2  1  0.000   1.0080  DUM 0.000   0.0000\n"
        "  4  o   1  HYB  O1  1  0.000  15.9990  o   0.000  15.9990\n"
        "  5  ho  1  HYB  H3  1  0.000   1.0080  ho  0.000   1.0080\n"
        "[ bonds ]\n"
        "  1  2  1  0.109  280000\n"
        "  1  3  1  0.109  280000\n"
        "  4  5  1  0.096  300000\n",
        encoding="utf-8",
    )

    res1 = apply_hmr_to_itp(itp, h_mass_amu=3.024)
    # Atom 2 (H1->C1) and Atom 5 (H3->O1) repartitioned; Atom 3 (perturbed mass 1.008->0.0) untouched
    assert res1["repartitioned_h_atoms"] == 2
    txt = itp.read_text(encoding="utf-8")
    masses_a = []
    for line in txt.splitlines():
        s = line.strip()
        if s and s[0].isdigit() and len(s.split()) >= 8:
            cols = s.split()
            if cols[0] == "2":
                assert abs(float(cols[7]) - 3.024) < 1e-4
                assert abs(float(cols[10]) - 3.024) < 1e-4
            elif cols[0] == "3":
                # Perturbed-mass atom must remain untouched
                assert abs(float(cols[7]) - 1.008) < 1e-4
                assert abs(float(cols[10]) - 0.0) < 1e-4
            elif cols[0] == "1":
                assert abs(float(cols[7]) - (12.011 - (3.024 - 1.008))) < 1e-3
            masses_a.append(float(cols[7]))
    # Total mass conserved exactly
    expected_total = 12.011 + 1.008 + 1.008 + 15.999 + 1.008
    assert abs(sum(masses_a) - expected_total) < 1e-3

    # Second call must be strictly idempotent (0 further changes)
    res2 = apply_hmr_to_itp(itp, h_mass_amu=3.024)
    assert res2["repartitioned_h_atoms"] == 0


def test_net_itp_charge_detection(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    prism_pkg_root = repo_root / "prism"
    if str(prism_pkg_root) not in sys.path:
        sys.path.insert(0, str(prism_pkg_root))
    from prism.builder.workflow_fep import FEPWorkflowMixin

    ff_dir = tmp_path / "LIG.gaff2"
    ff_dir.mkdir()
    (ff_dir / "LIG.itp").write_text(
        "[ atoms ]\n"
        "  1  c3  1  LIG  C1  1  0.2500  12.011\n"
        "  2  o   1  LIG  O1  1 -0.2500  15.999\n",
        encoding="utf-8",
    )
    q = FEPWorkflowMixin._net_itp_charge(ff_dir)
    assert q is not None and abs(q) < 1e-6


def test_guard_cli_lazy_imports_and_bounded_sdf_inspection(tmp_path: Path) -> None:
    # Importing md_harness.guards.cli must NOT eagerly import delivery_audit or verifier
    code = (
        "import sys; import md_harness.guards.cli; "
        "assert 'md_harness.guards.delivery_audit' not in sys.modules; "
        "assert 'md_harness.verifier.gandalf' not in sys.modules; "
        "print('LAZY_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_OK" in proc.stdout

    from md_harness.guards.preflight import inspect_sdf_file

    one_3d = (
        "mol_ok\n  RDKit          3D\n\n"
        "  2  1  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    1.0900    0.0000    0.8500 H   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0\nM  END\n$$$$\n"
    )
    one_flat = (
        "mol_flat\n  RDKit          2D\n\n"
        "  1  0  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "M  END\n$$$$\n"
    )
    sdf = tmp_path / "mixed.sdf"
    sdf.write_text(one_3d + one_flat, encoding="utf-8")

    # Bounded non-MD inspection reads only the first record (fast path)
    fast = inspect_sdf_file(sdf, max_records=1)
    assert fast.ok is True
    assert fast.record_count == 1
    assert fast.is_flat_2d is False

    # Unbounded MD/FEP inspection still checks all records and catches flat 2D record #2
    full = inspect_sdf_file(sdf, max_records=None)
    assert full.ok is True
    assert full.record_count == 2
    assert full.is_flat_2d is True


def test_ledger_batch_write_indexed_retirements_and_dedup_verify(tmp_path: Path) -> None:
    from md_harness.ledger.store import WorkspaceLedger

    ledger = WorkspaceLedger(tmp_path / "ledger")
    ledger.init()
    art_file = tmp_path / "shared.sdf"
    art_file.write_text("dummy sdf content\n", encoding="utf-8")

    with ledger.batch_write():
        art1 = ledger.attach_artifact(art_file, kind="sdf", producer="molcat")
        art2 = ledger.attach_artifact(art_file, kind="sdf", producer="molcat")
        meas_ids = []
        for i in range(25):
            cand = ledger.add_candidate(f"{'C' * (i + 1)}O", source="molcat", parent_id=f"CAND_{i:02d}")
            m = ledger.record_measurement(
                parent_id=cand.parent_id,
                endpoint="docking_score",
                value=-7.0 - 0.1 * i,
                evidence_class="predicted_model",
                source="unidock",
                metadata={"artifact_id": art1.artifact_id},
                premise_scope={"receptor_id": "rec_v1"},
            )
            meas_ids.append(m.record_id)

    assert len(ledger.list_candidates()) == 25
    assert len(ledger.list_measurements()) == 25

    ledger.retire_premise(
        premise_key="receptor_id",
        premise_value="rec_v1",
        reason="crystal replaced",
    )
    active_after = ledger.list_measurements(view="active")
    all_after = ledger.list_measurements(view="all")
    assert len(active_after) == 0
    assert len(all_after) == 25
    assert all(m.is_retired for m in all_after)

    checks = ledger.verify_artifacts()
    assert len(checks) == 2
    assert all(c["ok"] is True for c in checks)


def test_job_manager_eof_tail_and_gpu_lease_dirty_only(tmp_path: Path) -> None:
    from md_harness.dispatch.gpu_lease import GpuLeaseManager
    from md_harness.dispatch.job_manager import _tail_text

    big_log = tmp_path / "md.log"
    lines = [f"step {i:06d} energy {-1000.0 - i * 0.01:.2f}" for i in range(5000)]
    big_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tail = _tail_text(big_log, 10).splitlines()
    assert len(tail) == 10
    assert tail[0] == lines[-10]
    assert tail[-1] == lines[-1]

    mgr = GpuLeaseManager(state_dir=tmp_path / "leases", pool="0")
    mgr.lease(count=1, owner="holder", slots_per_gpu=1, workload="fep")
    mtime1 = mgr.state_path.stat().st_mtime_ns
    # Waiting/status check when no state changed must not rewrite leases.json
    st = mgr.status()
    assert len(st["leases"]) == 1
    assert mgr.state_path.stat().st_mtime_ns == mtime1


def test_molcat_stream_slice_and_alert_fast_path(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from molcat.runner import _slice_library

    csv_path = tmp_path / "lib.csv"
    csv_path.write_text(
        "id,smiles\n" + "".join(f"m{i},{'C' * (i + 2)}\n" for i in range(50)),
        encoding="utf-8",
    )
    out_csv = tmp_path / "slice.csv"
    n = _slice_library(csv_path, out_csv, limit=5)
    assert n == 5
    out_lines = out_csv.read_text(encoding="utf-8").splitlines()
    assert len(out_lines) == 6
    assert out_lines[0] == "id,smiles"

    from rdkit import Chem
    from molcat.chemistry.alerts import catalog_view

    # Non-sulfur molecule takes fast path unchanged
    ibu = Chem.MolFromSmiles("CC(C)Cc1ccc(C(C)C(=O)O)cc1")
    assert catalog_view(ibu) is ibu

    # Charge-separated sulfoxide is still neutralized properly
    dmso_charged = Chem.MolFromSmiles("C[S+]([O-])C")
    norm = catalog_view(dmso_charged)
    assert Chem.MolToSmiles(norm) == "CS(C)=O"


def test_molorigin_gemmi_transform_and_epo_token_cache() -> None:
    gemmi = pytest.importorskip("gemmi")
    np = pytest.importorskip("numpy")

    # Verify gemmi.Transform(Mat33(R.T), Vec3(t)) matches row-vector (v @ R + t) identically
    theta = 0.73
    R = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    t = np.array([1.25, -3.5, 4.75])
    pts = [np.array([1.0, 2.0, 3.0]), np.array([-4.5, 0.25, 8.1])]

    model = gemmi.Model(1)
    ch = gemmi.Chain("A")
    res = gemmi.Residue()
    res.name = "ALA"
    for idx, p in enumerate(pts):
        atom = gemmi.Atom()
        atom.name = f"C{idx}"
        atom.pos = gemmi.Position(*p.tolist())
        res.add_atom(atom)
    ch.add_residue(res)
    model.add_chain(ch)

    tr = gemmi.Transform(gemmi.Mat33(R.T.tolist()), gemmi.Vec3(*t.tolist()))
    model.transform_pos_and_adp(tr)

    for idx, p in enumerate(pts):
        expected = p @ R + t
        actual = model[0][0][idx].pos
        assert abs(actual.x - expected[0]) < 1e-5
        assert abs(actual.y - expected[1]) < 1e-5
        assert abs(actual.z - expected[2]) < 1e-5

    # Verify EPO token caching avoids redundant OAuth POST calls
    from molorigin.providers.patents import EPO

    epo = EPO.__new__(EPO)
    epo.id = "epo"
    epo.env = ("EPO_OPS_KEY", "EPO_OPS_SECRET")
    call_count = 0

    def _fake_request(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return mock.Mock(data={"access_token": f"tok_{call_count}", "expires_in": "1200"})

    epo.request = _fake_request
    with mock.patch("molorigin.providers.patents.credential", side_effect=lambda k, s: f"val_{k}"):
        t1 = epo.token()
        t2 = epo.token()
    assert t1 == t2 == "tok_1"
    assert call_count == 1
