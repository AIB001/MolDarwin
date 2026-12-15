"""MM/PBSA metadata and selection tests using only synthetic files and no driver execution."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from prism import runner
from prism.mmpbsa import MMPBSAGenerator
from prism.physics_readout import extract_method_readout


def _write_driver(root, ns=None, amber=False):
    root.mkdir(exist_ok=True)
    generator = MMPBSAGenerator(str(root), "amber14sb", "gaff2", 300, traj_ns=ns, gmx2amber=amber)
    generator.generate_input()
    generator.generate_script()


def _write_report(root, value="-3.2"):
    root.mkdir(exist_ok=True)
    (root / "FINAL_RESULTS_MMPBSA.dat").write_text(f"DELTA TOTAL {value} 0.1\n")


@pytest.mark.parametrize("ns,amber", [(None, False), (1.5, True), (2.0, False)])
def test_native_readout_preserves_sampling_and_hashes(tmp_path, ns, amber):
    _write_driver(tmp_path, ns, amber)
    _write_report(tmp_path)
    row = extract_method_readout("mmpbsa", tmp_path, mmpbsa_protocol="  series-a  ")
    meta = row["metadata"]
    assert meta["mmpbsa_protocol"] == "series-a"
    assert meta["diagnostic_only"] and meta["convergence_unreported"]
    assert meta["sampling"] == ("trajectory" if ns else "single_frame")
    assert meta["trajectory_ns"] == ns
    assert meta["backend"] == ("MMPBSA.py" if amber else "gmx_MMPBSA")
    assert [Path(a["path"]).name for a in meta["artifacts"]] == [
        "FINAL_RESULTS_MMPBSA.dat",
        "mmpbsa_run.sh",
        "mmpbsa.in",
    ]
    for artifact in meta["artifacts"]:
        assert artifact["sha256"] == hashlib.sha256(Path(artifact["path"]).read_bytes()).hexdigest()


def test_no_protocol_or_sampling_inferred_from_an_energy_alone(tmp_path):
    _write_report(tmp_path)
    meta = extract_method_readout("mmpbsa", tmp_path)["metadata"]
    assert "mmpbsa_protocol" not in meta
    assert meta["sampling"] == "unknown" and meta["trajectory_ns"] is None
    with pytest.raises(ValueError, match="protocol"):
        extract_method_readout("mmpbsa", tmp_path, mmpbsa_protocol="  ")


def test_cli_readout_labels_only_mmpbsa_in_a_mixed_summary(tmp_path, monkeypatch):
    pytest.importorskip("md_harness")
    monkeypatch.delenv("MOLDARWIN_LEDGER_DIR", raising=False)
    _write_report(tmp_path / "first")
    _write_report(tmp_path / "second", "-2.0")
    profile = tmp_path / "umbrella"
    profile.mkdir()
    (profile / "pmf.xvg").write_text("0 1\n1 2\n")
    (profile / "histo.xvg").write_text("0 1 1\n1 1 2\n")
    output = tmp_path / "out"
    assert (
        runner.main(
            [
                "readout",
                "--mmpbsa-dir",
                f"A={tmp_path / 'first'}",
                "--mmpbsa-dir",
                f"B={tmp_path / 'second'}",
                "--pmf-dir",
                f"A={tmp_path}",
                "--mmpbsa-protocol",
                "matched",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    a, b, pmf = json.loads((output / "prism_summary.json").read_text())["records"]
    assert [a["parent_id"], b["parent_id"]] == ["A", "B"]
    assert "mmpbsa_protocol" not in pmf["metadata"]
    for row in (a, b):
        assert row["metadata"]["mmpbsa_protocol"] == "matched"
        assert row["metadata"]["diagnostic_only"] is True


@pytest.mark.parametrize("label,dirs", [("   ", ["--mmpbsa-dir", "unused"]), ("p", ["--pmf-dir", "unused"])])
def test_invalid_cli_group_is_rejected_before_io(tmp_path, label, dirs):
    with pytest.raises(SystemExit) as exc:
        runner.main(["readout", "--mmpbsa-protocol", label, *dirs, "--output-dir", str(tmp_path / "out")])
    assert exc.value.code == 2 and not (tmp_path / "out").exists()


def _worker_result(tmp_path, monkeypatch, run, *options, receptor="fixture", mdp="settings", missing=False):
    root = tmp_path / run
    root.mkdir()
    monkeypatch.chdir(root)
    protein = root / "protein.pdb"
    protein.write_text(receptor)
    ligand = root / f"{run}.mol2"
    ligand.write_text("fixture")
    args = runner.build_parser().parse_args(
        [
            "mmpbsa",
            "--protein",
            str(protein),
            "--ligand",
            str(ligand),
            "--output-dir",
            str(root),
            "--execute-driver",
            *options,
        ]
    )
    command = runner._build_prism_command(args, root)
    assert "--mmpbsa-protocol" not in command
    base = root / "GMX_PROLIG_MMPBSA"

    def fake_run(argv, **kwargs):
        if argv == command:
            _write_driver(base, args.mmpbsa_traj, args.gmx2amber)
            settings = root / "mdps"
            settings.mkdir()
            for name in ("em", "nvt", "npt", "md"):
                if not missing or name != "npt":
                    (settings / f"{name}.mdp").write_text(mdp)
        else:
            assert argv == ["bash", "-e", str(base / "mmpbsa_run.sh")]
            _write_report(base)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    spec = {"options": vars(args), "state": str(root / "state.json"), "run_id": run, "command": command}
    assert runner._run_lifecycle(spec) == 0
    row = json.loads((root / "prism_summary.json").read_text())["records"][0]
    assert row["metadata"]["diagnostic_only"] and row["parent_id"] == run
    return row["metadata"]


def test_worker_uses_explicit_label_or_groups_only_verified_protocols(tmp_path, monkeypatch):
    def group(run, *args, **kwargs):
        return _worker_result(tmp_path, monkeypatch, run, *args, **kwargs).get("mmpbsa_protocol")

    auto = group("A")
    assert auto.startswith("prism-mmpbsa-v1:") and group("B") == auto
    assert group("C", "--mmpbsa-protocol", "manual") == "manual"
    assert group("D", missing=True) is None
    assert group("E", "--extra-arg=--custom") is None
    for run, args, kwargs in [
        ("F", [], {"receptor": "another fixture"}),
        ("G", [], {"mdp": "other settings"}),
        ("H", ["--mmpbsa-traj", "1.5"], {}),
        ("I", ["--gmx2amber"], {}),
        ("J", ["--ligand-ff", "gaff"], {}),
    ]:
        other = group(run, *args, **kwargs)
        assert other and other != auto
