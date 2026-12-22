"""Real PRISM 1.2.0 CLI compatibility, GROMACS 2026 hardening, and raw physics readout tests."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import random
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from md_harness.bridges.cli import main as bridge_cli_main
from md_harness.bridges.prism_to_cat import extract_prism_measurements
from md_harness.dispatch.gpu_lease import GpuLeaseManager
from md_harness.dispatch.subagent_runner import MAX_RECEIPT_BYTES, validate_receipt
from md_harness.ledger.store import WorkspaceLedger

MOL_LAB_ROOT = Path(__file__).resolve().parent.parent.parent
PRISM_DIR = MOL_LAB_ROOT / "prism"
ETALON_PRISM_ASSET = (
    PRISM_DIR if (PRISM_DIR / "prism").is_dir() else (MOL_LAB_ROOT / "etalon" / "asset" / "prism")
)

VALID_PDB = """\
ATOM      1  N   ASP A  10      10.000  10.000  10.000  1.00 20.00           N
ATOM      2  CA  ASP A  10      11.450  10.000  10.000  1.00 20.00           C
ATOM      3  C   ASP A  10      12.000  11.420  10.000  1.00 20.00           C
ATOM      4  OD1 ASP A  10      11.800   9.100  11.200  1.00 20.00           O
ATOM      5  N   PHE A  18      14.500  10.200  10.300  1.00 20.00           N
ATOM      6  CA  PHE A  18      15.900  10.500  10.100  1.00 20.00           C
ATOM      7  C   PHE A  18      16.400  11.850  10.500  1.00 20.00           C
END
"""

VALID_3D_H_SDF = """\
ref_lig
  MolDarwin3D

  5  4  0  0  0  0  0  0  0  0999 V2000
    1.2000    0.5000    0.3000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.8291    1.1291    0.9291 H   0  0  0  0  0  0  0  0  0  0  0  0
    0.5709   -0.1291    0.9291 H   0  0  0  0  0  0  0  0  0  0  0  0
    0.5709    1.1291   -0.3291 H   0  0  0  0  0  0  0  0  0  0  0  0
    1.8291   -0.1291   -0.3291 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  1  3  1  0  0  0  0
  1  4  1  0  0  0  0
  1  5  1  0  0  0  0
M  END
$$$$
"""

BLANK_TITLE_V2000_SDF = """\

  MolDarwin3D

  5  4  0  0  0  0  0  0  0  0999 V2000
    2.0000    1.0000    0.5000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.6291    1.6291    1.1291 H   0  0  0  0  0  0  0  0  0  0  0  0
    1.3709    0.3709    1.1291 H   0  0  0  0  0  0  0  0  0  0  0  0
    1.3709    1.6291   -0.1291 H   0  0  0  0  0  0  0  0  0  0  0  0
    2.6291    0.3709   -0.1291 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  1  3  1  0  0  0  0
  1  4  1  0  0  0  0
  1  5  1  0  0  0  0
M  END
$$$$
"""

UNSAFE_TITLE_V3000_SDF = """\
   123!@#unsafe title
  MolDarwin3D

  0  0  0  0  0  0            999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 5 4 0 0 0
M  V30 BEGIN ATOM
M  V30 1 C 1.0000 2.0000 3.0000 0
M  V30 2 H 1.6300 2.6300 3.6300 0
M  V30 3 H 0.3700 1.3700 3.6300 0
M  V30 4 H 0.3700 2.6300 2.3700 0
M  V30 5 H 1.6300 1.3700 2.3700 0
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 1 1 2
M  V30 2 1 1 3
M  V30 3 1 1 4
M  V30 4 1 1 5
M  V30 END BOND
M  V30 END CTAB
M  END
$$$$
"""

FLAT_2D_SDF = """\
flat_mut
  RDKit          2D

  2  1  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.4000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
M  END
$$$$
"""


def _load_prism_modules() -> tuple[Any, Any]:
    phys_spec = importlib.util.spec_from_file_location(
        "prism_physics_readout_test", PRISM_DIR / "physics_readout.py"
    )
    assert phys_spec is not None and phys_spec.loader is not None
    phys_mod = importlib.util.module_from_spec(phys_spec)
    sys.modules["prism_physics_readout"] = phys_mod
    phys_spec.loader.exec_module(phys_mod)

    run_spec = importlib.util.spec_from_file_location(
        "prism_runner_real_test", PRISM_DIR / "runner.py"
    )
    assert run_spec is not None and run_spec.loader is not None
    run_mod = importlib.util.module_from_spec(run_spec)
    run_spec.loader.exec_module(run_mod)
    return phys_mod, run_mod


@contextlib.contextmanager
def _isolated_real_prism_cli() -> Iterator[tuple[Any, Any, Any, MagicMock]]:
    """Import real ``etalon/asset/prism`` CLI routers read-only and restore ``sys.modules`` cleanly."""
    saved_path = list(sys.path)
    saved_dont_write = sys.dont_write_bytecode
    stub_names = (
        "yaml",
        "numpy",
        "pandas",
        "scipy",
        "scipy.stats",
        "matplotlib",
        "matplotlib.pyplot",
    )
    saved_stubs = {name: sys.modules.get(name) for name in stub_names}
    saved_prism = {
        k: v for k, v in sys.modules.items() if k == "prism" or k.startswith("prism.")
    }

    sys.dont_write_bytecode = True
    try:
        for k in list(saved_prism):
            sys.modules.pop(k, None)

        if "yaml" not in sys.modules or sys.modules["yaml"] is None:
            yaml_stub = types.ModuleType("yaml")
            yaml_stub.safe_load = lambda *_a, **_kw: {}  # type: ignore[attr-defined]
            yaml_stub.dump = lambda *_a, **_kw: ""  # type: ignore[attr-defined]
            yaml_stub.YAMLError = ValueError  # type: ignore[attr-defined]
            sys.modules["yaml"] = yaml_stub
        for mod_name in stub_names[1:]:
            if mod_name not in sys.modules or sys.modules[mod_name] is None:
                mod_stub = MagicMock()
                if mod_name == "numpy":
                    mod_stub.bool_ = bool
                    mod_stub.number = float
                    mod_stub.ndarray = list
                sys.modules[mod_name] = mod_stub

        sys.path.insert(0, str(ETALON_PRISM_ASSET))
        import prism.cli as real_prism_cli

        core_stub = types.ModuleType("prism.builder.core")
        mock_builder_cls = MagicMock()
        core_stub.PRISMBuilder = mock_builder_cls  # type: ignore[attr-defined]
        sys.modules["prism.builder.core"] = core_stub

        import prism.fep.analysis.cli as real_fep_analyze_cli
        import prism.generation.cli as real_gen_cli

        yield real_prism_cli, real_gen_cli, real_fep_analyze_cli, mock_builder_cls
    finally:
        for k in [k for k in sys.modules if k == "prism" or k.startswith("prism.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_prism)
        for name, orig in saved_stubs.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig
        sys.path[:] = saved_path
        sys.dont_write_bytecode = saved_dont_write


def _format_gro_frame(
    title: str,
    atoms: list[tuple[int, str, str, int, float, float, float]],
    box_nm: tuple[float, float, float] = (5.0, 5.0, 5.0),
) -> str:
    """Format one GROMACS ``.gro`` frame from coordinates in Angstroms (converted to nm)."""
    lines = [title, f"{len(atoms):5d}"]
    for resid, resname, atom_name, atom_id, x_A, y_A, z_A in atoms:
        lines.append(
            f"{resid:5d}{resname:<5s}{atom_name:>5s}{atom_id:5d}"
            f"{x_A / 10.0:8.3f}{y_A / 10.0:8.3f}{z_A / 10.0:8.3f}"
        )
    lines.append(f"{box_nm[0]:10.5f}{box_nm[1]:10.5f}{box_nm[2]:10.5f}")
    return "\n".join(lines) + "\n"


def _rotate_z_90(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Exact 90-degree proper rotation around +Z: (x, y, z) -> (-y, x, z)."""
    return (-y, x, z)


def _write_synthetic_fep_leg(
    leg_dir: Path,
    *,
    true_dg_kcal: float,
    n_windows: int = 5,
    n_frames: int = 50,
    temp_k: float = 310.0,
    work_sigma_kcal: float = 0.28,
    seed: int = 42,
) -> None:
    """Write realistic GROMACS ``window_00..04/dhdl.xvg`` files in kJ/mol satisfying Crooks balance."""
    rng = random.Random(seed)
    lambdas = [i / (n_windows - 1) for i in range(n_windows)]
    # Quadratic free energy profile G(lambda) = true_dg * (0.4 * lam + 0.6 * lam^2)
    # so G(1) - G(0) == true_dg_kcal and dG/dlam = true_dg * (0.4 + 1.2 * lam).
    g_at = [true_dg_kcal * (0.4 * lam + 0.6 * lam * lam) for lam in lambdas]
    dg_dlam_at = [true_dg_kcal * (0.4 + 1.2 * lam) for lam in lambdas]
    kt_kcal = 0.0019872042586408316 * temp_k

    for w_idx, lam_k in enumerate(lambdas):
        win_dir = leg_dir / f"window_{w_idx:02d}"
        win_dir.mkdir(parents=True, exist_ok=True)
        header = [
            "# GROMACS 2026 dhdl.xvg",
            '@ title "dH/d\\xl\\f{} and \\xD\\f{}H"',
            f'@ subtitle "T = {temp_k:.1f} (K) \\xl\\f{{}} state {w_idx}: fep-lambda = {lam_k:.4f}"',
            '@ xaxis label "Time (ps)"',
            '@ yaxis label "(kJ/mol)"',
            f'@ s0 legend "dH/d\\xl\\f{{}} \\xl\\f{{}} = {lam_k:.4f}"',
        ]
        for j_idx, lam_j in enumerate(lambdas):
            header.append(f'@ s{j_idx + 1} legend "\\xD\\f{{}}H \\xl\\f{{}} to {lam_j:.4f}"')
        header.append('@ s6 legend "pV (kJ/mol)"')

        rows = list(header)
        for step in range(n_frames):
            t_ps = step * 2.0
            dhdl_kj = (dg_dlam_at[w_idx] + rng.gauss(0.0, 0.12)) * 4.184
            delta_h_kj: list[float] = []
            for j_idx in range(n_windows):
                if j_idx == w_idx:
                    delta_h_kj.append(0.0)
                else:
                    # Exact Gaussian Crooks work distribution:
                    # mean(Delta H_{k->j}) = (G_j - G_k) + sigma^2 / (2 * kT)
                    step_dist = abs(j_idx - w_idx)
                    sig = work_sigma_kcal * math.sqrt(step_dist)
                    mean_work_kcal = (g_at[j_idx] - g_at[w_idx]) + (sig * sig) / (2.0 * kt_kcal)
                    w_kcal = mean_work_kcal + rng.gauss(0.0, sig)
                    delta_h_kj.append(w_kcal * 4.184)
            cols_str = " ".join(f"{val:12.5f}" for val in [dhdl_kj, *delta_h_kj, 0.05])
            rows.append(f"{t_ps:10.3f} {cols_str}")
        (win_dir / "dhdl.xvg").write_text("\n".join(rows) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Real PRISM 1.2.0 CLI Compatibility (md, fep, fep-analyze, generate, prepare-md)
# ---------------------------------------------------------------------------


def test_real_prism_1_2_0_cli_accepts_runner_commands_and_executes_prepare_md(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _phys_mod, runner_mod = _load_prism_modules()
    parser = runner_mod.build_parser()

    protein = tmp_path / "receptor.pdb"
    protein.write_text(VALID_PDB, encoding="utf-8")
    pocket = tmp_path / "pocket.pdb"
    pocket.write_text(VALID_PDB, encoding="utf-8")
    ref_sdf = tmp_path / "ref.sdf"
    ref_sdf.write_text(VALID_3D_H_SDF, encoding="utf-8")
    mut_sdf = tmp_path / "mut.sdf"
    mut_sdf.write_text(BLANK_TITLE_V2000_SDF, encoding="utf-8")

    with _isolated_real_prism_cli() as (real_cli, real_gen_cli, real_fep_cli, mock_builder_cls):
        # 1a. MD command -> real prism.cli.main() -> PRISMBuilder(fep_mode=False)
        md_out = tmp_path / "md_out"
        md_out.mkdir()
        md_args = parser.parse_args(
            [
                "md",
                "--protein",
                str(protein),
                "--ligand",
                str(mut_sdf),
                "--output-dir",
                str(md_out),
            ]
        )
        md_cmd = runner_mod._build_prism_command(md_args, md_out)
        assert "fep" not in md_cmd
        assert ".sanitized_inputs" in md_cmd[md_cmd.index("-lf") + 1]
        real_cli.main(md_cmd[1:])
        assert mock_builder_cls.call_args.kwargs["fep_mode"] is False
        assert mock_builder_cls.call_args.kwargs["ligand_forcefield"] == "gaff2"
        assert mock_builder_cls.call_args.kwargs["forcefield"] == "amber14sb"

        # 1b. FEP command (both --reference/--mutant and repeatable --ligand) -> real prism.cli.main()
        fep_out = tmp_path / "fep_out"
        fep_out.mkdir()
        fep_args = parser.parse_args(
            [
                "fep",
                "--protein",
                str(protein),
                "--reference",
                str(ref_sdf),
                "--mutant",
                str(mut_sdf),
                "--lambda-windows",
                "16",
                "--distance-cutoff",
                "0.55",
                "--charge-strategy",
                "mean",
                "--output-dir",
                str(fep_out),
            ]
        )
        fep_cmd = runner_mod._build_prism_command(fep_args, fep_out)
        assert fep_cmd[1] != "fep"  # NO bogus positional 'fep' subcommand!
        assert "--fep" in fep_cmd and "--mutant" in fep_cmd
        mock_builder_cls.reset_mock()
        real_cli.main(fep_cmd[1:])
        fep_kw = mock_builder_cls.call_args.kwargs
        assert fep_kw["fep_mode"] is True
        assert ".sanitized_inputs" in fep_kw["mutant_ligand"]
        assert Path(fep_kw["mutant_ligand"]).read_text(encoding="utf-8").splitlines()[0] == "MUT"
        assert fep_kw["lambda_windows"] == 16
        assert fep_kw["distance_cutoff"] == pytest.approx(0.55)
        assert fep_kw["charge_strategy"] == "mean"

        # Also check 2x --ligand resolution rule
        fep2_args = parser.parse_args(
            [
                "fep",
                "--protein",
                str(protein),
                "--ligand",
                str(ref_sdf),
                "--ligand",
                str(mut_sdf),
                "--output-dir",
                str(fep_out),
            ]
        )
        fep2_cmd = runner_mod._build_prism_command(fep2_args, fep_out)
        mock_builder_cls.reset_mock()
        real_cli.main(fep2_cmd[1:])
        assert mock_builder_cls.call_args.kwargs["fep_mode"] is True

        # 1c. FEP --fep-analyze -> real prism.fep.analysis.cli.parse_arguments()
        fa_args = parser.parse_args(
            [
                "fep",
                "--fep-analyze",
                "--output-dir",
                str(fep_out),
                "--extra-arg=--bound-dir",
                "--extra-arg=fep_proj/bound",
                "--extra-arg=--unbound-dir",
                "--extra-arg=fep_proj/unbound",
                "--extra-arg=-o",
                "--extra-arg=report.html",
            ]
        )
        fa_cmd = runner_mod._build_prism_command(fa_args, fep_out)
        assert fa_cmd[1] == "--fep-analyze"
        parsed_fa = real_fep_cli.parse_arguments(fa_cmd[2:])
        assert parsed_fa.bound_dir == "fep_proj/bound"
        assert parsed_fa.unbound_dir == "fep_proj/unbound"

        # 1d. generate -> real prism.generation.cli.build_parser()
        gen_out = tmp_path / "gen_run"
        gen_args = parser.parse_args(
            [
                "generate",
                "--model",
                "targetdiff",
                "--protein",
                str(protein),
                "--pocket",
                str(pocket),
                "--reference-ligand",
                str(ref_sdf),
                "--num-samples",
                "25",
                "--seed",
                "7",
                "--output-dir",
                str(gen_out),
            ]
        )
        gen_cmd = runner_mod._build_prism_command(gen_args, gen_out)
        assert gen_cmd[1] == "generate"
        parsed_gen = real_gen_cli.build_parser().parse_args(gen_cmd[2:])
        assert parsed_gen.model == ["targetdiff"]
        assert parsed_gen.num_samples == 25

        # 1e. prepare-md -> parser check + REAL end-to-end execution through real prism.cli.main!
        mol_h_dir = gen_out / "models" / "targetdiff" / "molecules_h"
        mol_h_dir.mkdir(parents=True)
        cand_h = mol_h_dir / "cand_001.sdf"
        cand_h.write_text(VALID_3D_H_SDF, encoding="utf-8")
        (gen_out / "manifest.json").write_text(
            json.dumps(
                {
                    "status": "COMPLETED",
                    "request": {"protein": str(protein)},
                    "models": {
                        "targetdiff": {
                            "candidates": [
                                {
                                    "candidate_id": "cand_001",
                                    "audit_status": "PASS",
                                    "hydrogenated_path": str(cand_h),
                                    "canonical_smiles": "C",
                                    "quality_flags": [],
                                }
                            ]
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        prep_out = tmp_path / "md_ready_inputs"
        prep_args = parser.parse_args(
            [
                "prepare-md",
                str(gen_out),
                "--output-dir",
                str(prep_out),
                "--model",
                "targetdiff",
                "--only-pass",
                "--limit",
                "5",
                "--overwrite",
            ]
        )
        prep_cmd = runner_mod._build_prism_command(prep_args, prep_out)
        assert prep_cmd[1] == "prepare-md"
        parsed_prep = real_gen_cli.build_prepare_md_parser().parse_args(prep_cmd[2:])
        assert parsed_prep.only_pass is True
        assert parsed_prep.limit == 5

    capsys.readouterr()  # clear optional-dependency import notices from real prism

    # Run prism-runner prepare-md using a tiny wrapper invoking REAL etalon/asset/prism prepare_md_main!
    real_prep_wrapper = tmp_path / "invoke_real_prepare_md.py"
    real_prep_wrapper.write_text(
        "import sys, types\n"
        "sys.dont_write_bytecode = True\n"
        f"sys.path.insert(0, {str(ETALON_PRISM_ASSET)!r})\n"
        "yaml_stub = types.ModuleType('yaml')\n"
        "yaml_stub.safe_load = lambda *a, **kw: {}\n"
        "yaml_stub.YAMLError = ValueError\n"
        "sys.modules['yaml'] = yaml_stub\n"
        "import prism.cli\n"
        "raise SystemExit(prism.cli.main(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    ledger_dir = tmp_path / "prep_ledger"
    rc = runner_mod.main(
        [
            "prepare-md",
            str(gen_out),
            "--output-dir",
            str(prep_out),
            "--only-pass",
            "--limit",
            "5",
            "--overwrite",
            "--cli-bin",
            f"{sys.executable} -B {real_prep_wrapper}",
            "--ledger-dir",
            str(ledger_dir),
            "--json",
        ]
    )
    assert rc == 0
    prep_receipt = json.loads(capsys.readouterr().out)
    assert prep_receipt["status"] == "ok"
    assert prep_receipt["metrics"]["exported_valid_count"] == 1
    assert validate_receipt(prep_receipt) == []
    assert (prep_out / "receipt.json").stat().st_size <= MAX_RECEIPT_BYTES
    assert (prep_out / "ligands" / "cand_001.sdf").is_file()
    assert (prep_out / "md_manifest.json").is_file()
    ledger = WorkspaceLedger(ledger_dir)
    assert len(ledger.list_receipts()) == 1
    assert any(a.kind == "sdf" for a in ledger.list_artifacts(producer="prism"))

    # Empty generation run -> prepare-md MUST fail closed with EMPTY_PREPARE_MD_OUTPUT!
    empty_gen = tmp_path / "empty_gen_run"
    empty_gen.mkdir()
    (empty_gen / "manifest.json").write_text(
        json.dumps({"status": "COMPLETED", "models": {"targetdiff": {"candidates": []}}}),
        encoding="utf-8",
    )
    empty_prep_out = tmp_path / "empty_prep_out"
    rc_empty = runner_mod.main(
        [
            "prepare-md",
            str(empty_gen),
            "--output-dir",
            str(empty_prep_out),
            "--cli-bin",
            f"{sys.executable} -B {real_prep_wrapper}",
            "--json",
        ]
    )
    assert rc_empty == 1
    empty_receipt = json.loads(capsys.readouterr().out)
    assert empty_receipt["status"] == "error"
    assert empty_receipt["metrics"]["error_code"] == "EMPTY_PREPARE_MD_OUTPUT"
    assert "empty_prepare_md_output" in empty_receipt["warnings"]
    assert validate_receipt(empty_receipt) == []


# ---------------------------------------------------------------------------
# 2. Fail-Closed FEP_MUTANT_LIGAND_REQUIRED & Dual-Ligand 3D/H Preflight
# ---------------------------------------------------------------------------


def test_fep_fails_closed_without_mutant_or_with_2d_mutant_before_gpu_lease(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _phys_mod, runner_mod = _load_prism_modules()
    protein = tmp_path / "protein.pdb"
    protein.write_text(VALID_PDB, encoding="utf-8")
    ref_sdf = tmp_path / "ref_3d.sdf"
    ref_sdf.write_text(VALID_3D_H_SDF, encoding="utf-8")
    flat_mut = tmp_path / "mut_2d.sdf"
    flat_mut.write_text(FLAT_2D_SDF, encoding="utf-8")

    gpu_dir = tmp_path / "gpu_state"
    jobs_dir = tmp_path / "fep_jobs"

    # Single --ligand with no --mutant -> FEP_MUTANT_LIGAND_REQUIRED, zero GPU leased!
    rc_missing = runner_mod.main(
        [
            "fep",
            "--protein",
            str(protein),
            "--ligand",
            str(ref_sdf),
            "--output-dir",
            str(tmp_path / "fep_no_mut"),
            "--jobs-dir",
            str(jobs_dir),
            "--gpu-state-dir",
            str(gpu_dir),
            "--gpu-pool",
            "0",
            "--json",
        ]
    )
    assert rc_missing == 1
    rec_missing = json.loads(capsys.readouterr().out)
    assert rec_missing["status"] == "error"
    assert rec_missing["metrics"]["preflight_ok"] is False
    assert rec_missing["metrics"]["preflight_code"] == "FEP_MUTANT_LIGAND_REQUIRED"
    assert "fep_mutant_ligand_required" in rec_missing["warnings"]
    assert validate_receipt(rec_missing) == []
    assert GpuLeaseManager(state_dir=gpu_dir, pool="0").status()["free_gpu_ids"] == ["0"]
    assert not jobs_dir.exists()

    # Valid 3D ref + flat 2D mutant -> validate_cat_to_prism rejects mutant before GPU lease!
    rc_2d_mut = runner_mod.main(
        [
            "fep",
            "--protein",
            str(protein),
            "--ligand",
            str(ref_sdf),
            "--mutant",
            str(flat_mut),
            "--output-dir",
            str(tmp_path / "fep_2d_mut"),
            "--jobs-dir",
            str(jobs_dir),
            "--gpu-state-dir",
            str(gpu_dir),
            "--gpu-pool",
            "0",
            "--json",
        ]
    )
    assert rc_2d_mut == 1
    rec_2d = json.loads(capsys.readouterr().out)
    assert rec_2d["status"] == "error"
    assert "flat_2d_sdf" in rec_2d["warnings"]
    assert GpuLeaseManager(state_dir=gpu_dir, pool="0").status()["free_gpu_ids"] == ["0"]
    assert not jobs_dir.exists()


# ---------------------------------------------------------------------------
# 3. Blank-Title SDF Sanitization, GRO Column Corruption Guard, & SDF-vs-GRO Check
# ---------------------------------------------------------------------------


def test_sdf_sanitization_gro_integrity_fail_closed_and_sdf_gro_drift(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    phys_mod, runner_mod = _load_prism_modules()

    # 3a. V2000 blank title & V3000 unsafe title sanitization without in-place mutation
    blank_src = tmp_path / "blank_v2000.sdf"
    blank_src.write_text(BLANK_TITLE_V2000_SDF, encoding="utf-8")
    orig_bytes = blank_src.read_bytes()
    clean_out = tmp_path / "clean_v2000.sdf"
    rep_v2 = phys_mod.sanitize_ligand_sdf(blank_src, out_path=clean_out, fallback_name="LIG")
    assert blank_src.read_bytes() == orig_bytes  # source untouched!
    assert rep_v2["titles_repaired"] == 1
    assert rep_v2["has_explicit_hydrogens"] is True
    assert rep_v2["is_3d"] is True
    assert clean_out.read_text(encoding="utf-8").splitlines()[0] == "LIG"

    v3_src = tmp_path / "unsafe_v3000.sdf"
    v3_src.write_text(UNSAFE_TITLE_V3000_SDF, encoding="utf-8")
    v3_out = tmp_path / "clean_v3000.sdf"
    rep_v3 = phys_mod.sanitize_ligand_sdf(v3_src, out_path=v3_out, fallback_name="MOL_A")
    assert rep_v3["titles_repaired"] == 1
    assert rep_v3["total_atoms"] == 5
    assert v3_out.read_text(encoding="utf-8").splitlines()[0] == "MOL_A"

    # 3b. verify_sdf_matches_gro within <= 0.02 A vs > 0.02 A drift
    matched_gro = tmp_path / "LIG_matched.gro"
    matched_gro.write_text(
        _format_gro_frame(
            "LIG matched",
            [
                (1, "LIG", "C1", 1, 2.005, 1.000, 0.500),  # 0.005 A shift <= 0.02 A
                (1, "LIG", "H1", 2, 2.629, 1.629, 1.129),
                (1, "LIG", "H2", 3, 1.371, 0.371, 1.129),
                (1, "LIG", "H3", 4, 1.371, 1.629, -0.129),
                (1, "LIG", "H4", 5, 2.629, 0.371, -0.129),
            ],
        ),
        encoding="utf-8",
    )
    ok_match = phys_mod.verify_sdf_matches_gro(clean_out, matched_gro, tol_A=0.02)
    assert ok_match["valid"] is True
    assert ok_match["max_displacement_A"] <= 0.02

    drifted_gro = tmp_path / "LIG_drifted.gro"
    drifted_gro.write_text(
        _format_gro_frame(
            "LIG drifted",
            [
                (1, "LIG", "C1", 1, 2.080, 1.000, 0.500),  # 0.080 A shift > 0.02 A!
                (1, "LIG", "H1", 2, 2.629, 1.629, 1.129),
                (1, "LIG", "H2", 3, 1.371, 0.371, 1.129),
                (1, "LIG", "H3", 4, 1.371, 1.629, -0.129),
                (1, "LIG", "H4", 5, 2.629, 0.371, -0.129),
            ],
        ),
        encoding="utf-8",
    )
    bad_match = phys_mod.verify_sdf_matches_gro(clean_out, drifted_gro, tol_A=0.02)
    assert bad_match["valid"] is False
    assert bad_match["errors"][0]["code"] == "COORDINATE_DRIFT_EXCEEDED"

    # 3c. Corrupted 'IG  L' .gro caught by validate_gro_integrity AND blocks --execute-driver!
    corrupted_gro_text = (
        "PRISM corrupted build\n"
        "    2\n"
        "    1LIG     C1    1   0.200   0.100   0.050\n"
        "    1LIG     H1IG  L   0.263   0.163   0.113\n"
        "   5.00000   5.00000   5.00000\n"
    )
    corrupted_gro = tmp_path / "bad_col.gro"
    corrupted_gro.write_text(corrupted_gro_text, encoding="utf-8")
    gro_chk = phys_mod.validate_gro_integrity(corrupted_gro)
    assert gro_chk["valid"] is False
    assert gro_chk["errors"][0]["reason"] == "corrupted_columns"

    protein = tmp_path / "protein.pdb"
    protein.write_text(VALID_PDB, encoding="utf-8")
    fake_bad_prism = tmp_path / "fake_bad_gro_prism.py"
    driver_marker = tmp_path / "driver_should_not_run.txt"
    fake_bad_prism.write_text(
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('-o') + 1])\n"
        "md_dir = out / 'GMX_PROLIG_MD'\n"
        "md_dir.mkdir(parents=True, exist_ok=True)\n"
        f"(md_dir / 'solv_ions.gro').write_text({corrupted_gro_text!r})\n"
        f"(out / 'localrun.sh').write_text('echo boom > {str(driver_marker)}\\n')\n",
        encoding="utf-8",
    )
    rc = runner_mod.main(
        [
            "md",
            "--protein",
            str(protein),
            "--ligand",
            str(blank_src),
            "--output-dir",
            str(tmp_path / "corrupt_build_out"),
            "--jobs-dir",
            str(tmp_path / "corrupt_jobs"),
            "--dry-run-gpu",
            "--cli-bin",
            f"{sys.executable} -B {fake_bad_prism}",
            "--wait",
            "--execute-driver",
            "--json",
        ]
    )
    assert rc == 1
    bad_receipt = json.loads(capsys.readouterr().out)
    assert bad_receipt["status"] == "error"
    assert "corrupted_gro_coordinates" in bad_receipt["warnings"]
    assert "sdf_blank_or_unsafe_title_repaired" in bad_receipt["warnings"]
    assert bad_receipt["metrics"]["gro_valid"] is False
    assert not driver_marker.exists()  # Fail-closed BEFORE driver execution!
    assert validate_receipt(bad_receipt) == []


# ---------------------------------------------------------------------------
# 4. GROMACS 2026 MD & FEP Patching (POSRES, CPU-PME EM, GPU Update, Invariant Masses)
# ---------------------------------------------------------------------------


def test_gromacs2026_md_and_fep_hardening_and_runner_driver_preference(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    phys_mod, runner_mod = _load_prism_modules()

    # 4a. MD tree with sibling ../mdps/*.mdp and ../LIG.amb2gmx/{LIG.itp, posre_LIG.itp}
    build_root = tmp_path / "prism_md_tree"
    md_dir = build_root / "GMX_PROLIG_MD"
    mdps_dir = build_root / "mdps"
    amb_dir = build_root / "LIG.amb2gmx"
    md_dir.mkdir(parents=True)
    mdps_dir.mkdir()
    amb_dir.mkdir()

    (mdps_dir / "em.mdp").write_text("integrator = steep\ndefine = -DPOSRES\n", encoding="utf-8")
    (mdps_dir / "nvt.mdp").write_text("integrator = md\ngen-seed = -1\n", encoding="utf-8")
    (mdps_dir / "npt.mdp").write_text("integrator = md\ndefine = -DPOSRES\nnsteps = 250000\n", encoding="utf-8")
    (mdps_dir / "md.mdp").write_text("integrator = md\ndt = 0.002\nnsteps = 250000000\n", encoding="utf-8")
    (amb_dir / "posre_LIG.itp").write_text("[ position_restraints ]\n1 1 1000 1000 1000\n", encoding="utf-8")
    (amb_dir / "LIG.itp").write_text("[ moleculetype ]\nLIG 3\n", encoding="utf-8")
    (md_dir / "solv_ions.gro").write_text(
        _format_gro_frame("system", [(1, "LIG", "C1", 1, 1.0, 1.0, 1.0)]),
        encoding="utf-8",
    )

    patch_rep = phys_mod.patch_gromacs2026_md_dir(
        md_dir,
        ligand_resname="LIG",
        prod_ns=4.0,
        staged_equilibration=True,
    )
    assert set(patch_rep["staged_mdps"]) == {"em.mdp", "nvt.mdp", "npt.mdp", "md.mdp"}
    assert patch_rep["posre"]["patched"] is True
    lig_itp_txt = (amb_dir / "LIG.itp").read_text(encoding="utf-8")
    assert "#ifdef POSRES" in lig_itp_txt and '#include "posre_LIG.itp"' in lig_itp_txt
    assert patch_rep["md_nsteps"] == 2000000
    assert "nsteps = 2000000" in (md_dir / "md.mdp").read_text(encoding="utf-8")
    assert (md_dir / "npt_release.mdp").is_file()

    script_txt = (md_dir / "run_md_gmx2026.sh").read_text(encoding="utf-8")
    assert "-r solv_ions.gro" in script_txt
    assert "-pme cpu" in script_txt
    assert "-nb gpu -pme gpu -bonded gpu -update gpu" in script_txt
    assert "GMX_GEN_SEED" in script_txt

    # 4b. FEP invariant dummy masses & 500ns -> 2ns + calc-lambda-neighbors = -1 MDP patch
    fep_dir = tmp_path / "GMX_PROLIG_FEP"
    common_dir = fep_dir / "common"
    fep_mdps = fep_dir / "mdps"
    common_dir.mkdir(parents=True)
    fep_mdps.mkdir(parents=True)

    hybrid_itp = common_dir / "hybrid.itp"
    hybrid_itp.write_text(
        "[ moleculetype ]\nHYB 3\n\n[ atoms ]\n"
        ";   nr       type  resnr residue  atom   cgnr     charge       mass  typeB    chargeB      massB\n"
        "     1         ca      1    HYB     C1      1   -0.12000   12.01100     ca   -0.12000   12.01100\n"
        "     2         ha      1    HYB     H1      1    0.12000    1.00800  DUM_ha    0.00000   12.01100\n"
        "     3     DUM_ca      1    HYB     C2      1    0.00000    1.00800     ca   -0.10000   12.01100\n",
        encoding="utf-8",
    )
    mass_rep = phys_mod.enforce_invariant_dummy_masses(hybrid_itp)
    assert mass_rep["changed_atoms"] == 2
    assert (common_dir / "hybrid.itp.prism_original").is_file()
    patched_itp_lines = [
        ln.split()
        for ln in hybrid_itp.read_text(encoding="utf-8").splitlines()
        if ln.strip() and ln.strip()[0].isdigit()
    ]
    assert float(patched_itp_lines[1][7]) == pytest.approx(float(patched_itp_lines[1][10])) == pytest.approx(1.008)
    assert float(patched_itp_lines[2][7]) == pytest.approx(float(patched_itp_lines[2][10])) == pytest.approx(12.011)

    for idx in range(2):
        (fep_mdps / f"prod_{idx:02d}.mdp").write_text(
            f"integrator = sd\ndt = 0.002\nnsteps = 250000000\ninit-lambda-state = {idx}\n"
            "nstxout = 5000\nnstvout = 5000\ncoul-lambdas = 0.0 1.0\nvdw-lambdas = 0.0 1.0\n",
            encoding="utf-8",
        )
    fep_mdp_rep = phys_mod.patch_prism_fep_mdps(
        fep_dir,
        prod_ns=1.5,
        calc_lambda_neighbors=-1,
        zero_trr=True,
        coupled_lambdas=[0.0, 0.5, 1.0],
    )
    assert fep_mdp_rep["prod_mdp_count"] == 3
    assert fep_mdp_rep["target_nsteps"] == 750000
    prod02_txt = (fep_mdps / "prod_02.mdp").read_text(encoding="utf-8")
    assert "nsteps = 750000" in prod02_txt
    assert "calc-lambda-neighbors = -1" in prod02_txt
    assert "nstxout = 0" in prod02_txt and "nstvout = 0" in prod02_txt
    assert "0.0000 0.5000 1.0000" in prod02_txt

    # 4c. Runner --harden-gmx2026 prefers run_md_gmx2026.sh and auto-extracts prism_summary.json!
    protein = tmp_path / "prot.pdb"
    protein.write_text(VALID_PDB, encoding="utf-8")
    lig_sdf = tmp_path / "cand_auto.sdf"
    lig_sdf.write_text(VALID_3D_H_SDF, encoding="utf-8")

    base_atoms = [
        (1, "ASP", "N", 1, 10.0, 10.0, 10.0),
        (1, "ASP", "CA", 2, 11.45, 10.0, 10.0),
        (1, "ASP", "C", 3, 12.0, 11.4, 10.0),
        (1, "ASP", "OD1", 4, 11.8, 9.2, 11.0),
        (2, "PHE", "N", 5, 14.5, 10.2, 10.3),
        (2, "PHE", "CA", 6, 15.9, 10.5, 10.1),
        (2, "PHE", "C", 7, 16.4, 11.8, 10.5),
        (3, "LIG", "N1", 8, 12.2, 9.8, 11.5),
        (3, "LIG", "C1", 9, 13.4, 10.1, 11.2),
    ]
    two_frame_gro = _format_gro_frame("frame0 t= 0.000", base_atoms) + _format_gro_frame(
        "frame1 t= 500.000", base_atoms
    )
    fake_gmx = tmp_path / "fake_gmx.sh"
    fake_gmx.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$1" = "mdrun" ]; then\n'
        "  deffnm=''\n"
        "  while [ $# -gt 0 ]; do\n"
        '    if [ "$1" = "-deffnm" ]; then deffnm="$2"; shift 2; else shift; fi\n'
        "  done\n"
        '  if [ "$deffnm" = "em" ]; then\n'
        "    cp solv_ions.gro em.gro\n"
        '    echo "Maximum force = 310.0" > em.log\n'
        '  elif [ "$deffnm" = "md" ]; then\n'
        f"    cat << 'EOF' > md.gro\n{two_frame_gro}EOF\n"
        "  fi\n"
        "fi\n",
        encoding="utf-8",
    )
    fake_gmx.chmod(0o755)

    fake_prism_build = tmp_path / "fake_prism_harden.py"
    fake_prism_build.write_text(
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "out = pathlib.Path(args[args.index('-o') + 1])\n"
        "md = out / 'GMX_PROLIG_MD'\n"
        "md.mkdir(parents=True, exist_ok=True)\n"
        f"(md / 'solv_ions.gro').write_text({_format_gro_frame('init', base_atoms)!r})\n"
        "(md / 'em.mdp').write_text('integrator = steep\\n')\n"
        "(md / 'md.mdp').write_text('integrator = md\\ndt = 0.002\\nnsteps = 250000\\n')\n"
        "(md / 'topol.top').write_text('; topol\\n')\n"
        "(out / 'localrun.sh').write_text('exit 99\\n')\n",
        encoding="utf-8",
    )
    harden_out = tmp_path / "hardened_md_run"
    rc = runner_mod.main(
        [
            "md",
            "--protein",
            str(protein),
            "--ligand",
            str(lig_sdf),
            "--parent-id",
            "cand_auto",
            "--output-dir",
            str(harden_out),
            "--jobs-dir",
            str(tmp_path / "harden_jobs"),
            "--dry-run-gpu",
            "--cli-bin",
            f"{sys.executable} -B {fake_prism_build}",
            "--gmx-bin",
            str(fake_gmx),
            "--harden-gmx2026",
            "--prod-ns",
            "0.5",
            "--wait",
            "--execute-driver",
            "--json",
        ]
    )
    assert rc == 0
    harden_receipt = json.loads(capsys.readouterr().out)
    assert harden_receipt["status"] == "ok"
    assert harden_receipt["metrics"]["gmx2026_hardened"] is True
    assert harden_receipt["metrics"]["driver_executed"] is True
    assert harden_receipt["metrics"]["prism_summary_extracted"] is True
    assert (harden_out / "prism_summary.json").is_file()
    assert any(
        Path(a["path"]).name == "prism_summary.json" for a in harden_receipt["artifacts"]
    )
    assert validate_receipt(harden_receipt) == []


# ---------------------------------------------------------------------------
# 5. Pure-Python Multi-Frame PBC Kabsch MD + Raw dhdl.xvg 3-Cycle FEP + Control Gate -> prism-to-cat
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("anchor", [None, "A"])
def test_fep_reference_gates_real_molcat_decisions(tmp_path, reverse, anchor):
    from md_harness.bridges.prism_to_cat import build_prism_to_cat_handoff

    phys, _ = _load_prism_modules()
    edges = [
        dict(from_id=a, to_id=b, ddg_kcal_mol=dg, ddg_err_kcal_mol=0.1,
             phase_space_overlap=0.3, hysteresis_kcal_mol=0.1, converged=True)
        for a, b, dg in [("A", "B", -3), ("B", "C", 2)]
    ]
    if reverse:
        edges.reverse()
    network = phys.analyze_fep_network(edges, anchor_ligand=anchor)
    summary = phys.compile_prism_bridge_summary(fep_edges=edges, fep_network=network)
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(summary))
    report = build_prism_to_cat_handoff(summary_paths=[path], ledger_dir=tmp_path / "ledger")
    assert report["ok"]
    feedback = report["dmta_feedback"]
    assert feedback["validated_fep_winners"] == (["B", "C"] if anchor else [])
    assert feedback["molcat_veto_gates"]["excluded_parent_ids"] == []


def test_pure_python_md_pbc_kabsch_and_3cycle_fep_readout_and_control_gate_into_prism_to_cat(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    phys_mod, runner_mod = _load_prism_modules()

    # 5a. Build a 10-frame multi-frame .gro where frames 1..9 undergo a 90-deg global protein+ligand
    #     rotation + global translation + a +50 A (+5.0 nm) periodic box jump on the ligand,
    #     with only 0.25 A true local pocket jitter!
    box_nm = (5.0, 5.0, 5.0)  # 50 A cubic box
    prot_template = [
        (10, "ASP", "N", 1, 10.0, 10.0, 10.0),
        (10, "ASP", "CA", 2, 11.45, 10.0, 10.0),
        (10, "ASP", "C", 3, 12.0, 11.4, 10.0),
        (10, "ASP", "OD1", 4, 11.8, 9.2, 11.0),
        (18, "PHE", "N", 5, 14.5, 10.2, 10.3),
        (18, "PHE", "CA", 6, 15.9, 10.5, 10.1),
        (18, "PHE", "C", 7, 16.4, 11.8, 10.5),
        (22, "LEU", "N", 8, 13.0, 13.5, 11.8),
        (22, "LEU", "CA", 9, 13.4, 14.8, 12.2),
        (22, "LEU", "C", 10, 14.8, 15.0, 12.5),
    ]
    lig_bound_template = [
        (99, "LIG", "N1", 11, 12.2, 9.6, 11.6),  # within 3.5 A of ASP10:OD1 (H-bond!)
        (99, "LIG", "C1", 12, 13.4, 10.2, 11.3),
        (99, "LIG", "C2", 13, 14.6, 10.4, 11.6),
        (99, "LIG", "H1", 14, 11.9, 9.1, 12.3),
    ]

    def _write_md_traj_dir(
        target_dir: Path,
        *,
        drift_per_frame_A: float,
        pbc_jump: bool,
        em_force: float = 420.0,
    ) -> Path:
        target_dir.mkdir(parents=True, exist_ok=True)
        chunks: list[str] = []
        for f_idx in range(10):
            t_ps = f_idx * 200.0
            atoms_frame: list[tuple[int, str, str, int, float, float, float]] = []
            for resid, resname, aname, aid, x, y, z in prot_template:
                if f_idx > 0:
                    rx, ry, rz = _rotate_z_90(x, y, z)
                    x, y, z = rx + 20.0, ry + 15.0, rz + 5.0
                atoms_frame.append((resid, resname, aname, aid, x, y, z))
            for resid, resname, aname, aid, x, y, z in lig_bound_template:
                lx = x + f_idx * drift_per_frame_A + (0.20 if f_idx > 0 and drift_per_frame_A == 0.0 else 0.0)
                ly, lz = y, z
                if f_idx > 0:
                    rx, ry, rz = _rotate_z_90(lx, ly, lz)
                    lx, ly, lz = rx + 20.0, ry + 15.0, rz + 5.0
                    if pbc_jump:
                        lx += 50.0  # +1 periodic box jump in X!
                        ly -= 50.0  # -1 periodic box jump in Y!
                atoms_frame.append((resid, resname, aname, aid, lx, ly, lz))
            chunks.append(_format_gro_frame(f"MD step={f_idx * 100} t= {t_ps:.3f}", atoms_frame, box_nm))
        (target_dir / "md.gro").write_text("".join(chunks), encoding="utf-8")
        (target_dir / "em.log").write_text(
            f"Steepest Descents converged to Fmax < 1000 in 180 steps\nMaximum force = {em_force:.2f}\n",
            encoding="utf-8",
        )
        return target_dir

    winner_md_dir = _write_md_traj_dir(
        tmp_path / "md_cand_winner", drift_per_frame_A=0.0, pbc_jump=True
    )
    weak_md_dir = _write_md_traj_dir(
        tmp_path / "md_cand_weak", drift_per_frame_A=3.0, pbc_jump=False
    )

    # Native localrun.sh writes production trajectories into a nested directory.
    native_root = tmp_path / "native"
    _write_md_traj_dir(
        native_root / "GMX_PROLIG_MD" / "prod", drift_per_frame_A=0.0, pbc_jump=True
    )
    native = phys_mod.extract_md_readout(native_root)
    assert native["parent_id"] == "native"
    assert native["ligand_rmsd_angstrom"] < 1

    ro_winner = phys_mod.extract_md_readout(winner_md_dir, parent_id="cand_winner")
    assert ro_winner["schema"] == "md-prism-md-readout/1"
    assert ro_winner["analysis_backend"] == "pure_python_multiframe_gro"
    assert ro_winner["converged"] is True
    assert ro_winner["protein_rmsd_angstrom"] == pytest.approx(0.0, abs=0.02)
    assert ro_winner["ligand_rmsd_angstrom"] == pytest.approx(0.20, abs=0.03)
    assert ro_winner["contact_occupancy"] == pytest.approx(1.0)
    assert ro_winner["hbond_occupancy"] == pytest.approx(1.0)
    assert ro_winner["simulation_ns"] == pytest.approx(1.8)
    assert ro_winner["em_max_force"] == pytest.approx(420.0)

    ro_weak = phys_mod.extract_md_readout(weak_md_dir, parent_id="cand_weak")
    assert ro_weak["ligand_rmsd_angstrom"] > 8.0
    assert ro_weak["contact_occupancy"] < 0.5

    # 5b. Build a 3-edge closed thermodynamic FEP cycle with real GROMACS dhdl.xvg files:
    #     ref_anchor -> cand_winner: true ddG = -2.0 kcal/mol (bound=4.0, unbound=6.0)
    #     cand_winner -> cand_weak:  true ddG = +3.8 kcal/mol (bound=5.8, unbound=2.0)
    #     cand_weak -> ref_anchor:   true ddG = -1.7 kcal/mol (bound=1.3, unbound=3.0)
    #     True cycle closure residual = (-2.0) + (+3.8) + (-1.7) = +0.10 kcal/mol <= 1.0 kcal/mol!
    fep_ab = tmp_path / "fep_ref_to_winner"
    _write_synthetic_fep_leg(fep_ab / "bound", true_dg_kcal=4.0, seed=11)
    _write_synthetic_fep_leg(fep_ab / "unbound", true_dg_kcal=6.0, seed=12)

    fep_bc = tmp_path / "fep_winner_to_weak"
    _write_synthetic_fep_leg(fep_bc / "bound", true_dg_kcal=5.8, seed=21)
    _write_synthetic_fep_leg(fep_bc / "unbound", true_dg_kcal=2.0, seed=22)

    fep_ca = tmp_path / "fep_weak_to_ref"
    _write_synthetic_fep_leg(fep_ca / "bound", true_dg_kcal=1.3, seed=31)
    _write_synthetic_fep_leg(fep_ca / "unbound", true_dg_kcal=3.0, seed=32)

    for edge_root in (fep_ab, fep_bc, fep_ca):
        hybrid = edge_root / "common" / "hybrid" / "hybrid.itp"
        hybrid.parent.mkdir(parents=True)
        hybrid.write_text(
            "[ atoms ]\n1 C 1 HYB C1 1 0 12 C 0 12\n2 C 1 HYB C2 2 0 12 C 0 12\n"
            "[ bonds ]\n1 2 1 0.15 200 0.15 200\n", encoding="ascii"
        )

    edge_ab = phys_mod.extract_fep_edge_readout(fep_ab, from_id="ref_anchor", to_id="cand_winner")
    assert edge_ab["estimator"] in {"BAR_stdlib", "MBAR_alchemlyb"}
    assert edge_ab["ddg_kcal_mol"] == pytest.approx(-2.0, abs=0.18)
    assert edge_ab["phase_space_overlap"] >= 0.03
    assert edge_ab["hysteresis_kcal_mol"] < 0.5
    assert edge_ab["ddg_err_kcal_mol"] > 0.0

    # 5c. Positive crystal control replicas (2 healthy bound replicas) + prism-runner readout -> prism-to-cat
    ctrl_ok_1 = _write_md_traj_dir(tmp_path / "ctrl_ok_rep1", drift_per_frame_A=0.0, pbc_jump=True)
    ctrl_ok_2 = _write_md_traj_dir(tmp_path / "ctrl_ok_rep2", drift_per_frame_A=0.05, pbc_jump=False)

    readout_ok_dir = tmp_path / "readout_calibrated"
    ledger_ok_dir = tmp_path / "ledger_calibrated"
    rc_ro = runner_mod.main(
        [
            "readout",
            "--md-dir",
            str(winner_md_dir),
            "--parent-id",
            "cand_winner",
            "--md-dir",
            str(weak_md_dir),
            "--parent-id",
            "cand_weak",
            "--fep-dir",
            str(fep_ab),
            "--from-id",
            "ref_anchor",
            "--to-id",
            "cand_winner",
            "--fep-dir",
            str(fep_bc),
            "--from-id",
            "cand_winner",
            "--to-id",
            "cand_weak",
            "--fep-dir",
            str(fep_ca),
            "--from-id",
            "cand_weak",
            "--to-id",
            "ref_anchor",
            "--anchor-ligand",
            "ref_anchor",
            "--control-dir",
            str(ctrl_ok_1),
            "--control-dir",
            str(ctrl_ok_2),
            "--output-dir",
            str(readout_ok_dir),
            "--ledger-dir",
            str(ledger_ok_dir),
            "--json",
        ]
    )
    assert rc_ro == 0
    ro_receipt = json.loads(capsys.readouterr().out)
    assert ro_receipt["status"] == "ok"
    assert ro_receipt["metrics"]["control_gate_passed"] is True
    assert ro_receipt["metrics"]["cycles_checked"] == 1
    assert ro_receipt["metrics"]["fep_network_converged"] is True
    assert validate_receipt(ro_receipt) == []
    assert (readout_ok_dir / "receipt.json").stat().st_size <= MAX_RECEIPT_BYTES

    summary_ok_path = readout_ok_dir / "prism_summary.json"
    summary_ok = json.loads(summary_ok_path.read_text(encoding="utf-8"))
    assert summary_ok["schema"] == "md-prism-summary/1"
    assert summary_ok["control_gate"]["passed_gate"] is True
    assert summary_ok["fep_network"]["max_cycle_closure_abs_kcal_mol"] < 1.0
    mle_dg = summary_ok["fep_network"]["relative_dg_kcal_mol"]
    assert mle_dg["ref_anchor"] == 0.0
    assert mle_dg["cand_winner"] == pytest.approx(-2.0, abs=0.25)
    assert mle_dg["cand_weak"] == pytest.approx(1.75, abs=0.25)

    # Verify md-bridge prism-to-cat consumes prism_summary.json cleanly into WorkspaceLedger!
    extracted_ok = extract_prism_measurements(summary_ok_path)
    assert extracted_ok["ok"] is True
    assert extracted_ok["rejected_count"] == 0
    assert all(m["evidence_class"] == "measured_here" for m in extracted_ok["measurements"])

    rc_bridge_ok = bridge_cli_main(
        [
            "prism-to-cat",
            "--summary",
            str(summary_ok_path),
            "--ledger-dir",
            str(ledger_ok_dir),
            "--json",
        ]
    )
    assert rc_bridge_ok == 0
    bridge_ok = json.loads(capsys.readouterr().out)
    assert bridge_ok["ok"] is True
    assert bridge_ok["ledger_commit"]["measured_here_recorded"] >= 10
    assert "cand_winner" in bridge_ok["dmta_feedback"]["validated_survivor_ids"]
    assert "cand_weak" in bridge_ok["dmta_feedback"]["molcat_veto_gates"]["excluded_parent_ids"]

    # 5d. Failing positive crystal control (2 unstable crystal control replicas drifting > 2.5 A)
    #     MUST demote every record to converged=False, status="protocol_control_failed",
    #     so prism-to-cat commits ZERO measured_here records (all diagnostic predicted_model)!
    ctrl_bad_1 = _write_md_traj_dir(tmp_path / "ctrl_bad_rep1", drift_per_frame_A=0.8, pbc_jump=False)
    ctrl_bad_2 = _write_md_traj_dir(tmp_path / "ctrl_bad_rep2", drift_per_frame_A=0.9, pbc_jump=False)

    readout_bad_ctrl_dir = tmp_path / "readout_failed_control"
    ledger_bad_ctrl_dir = tmp_path / "ledger_failed_control"
    rc_bad_ctrl = runner_mod.main(
        [
            "readout",
            "--md-dir",
            str(winner_md_dir),
            "--parent-id",
            "cand_winner",
            "--fep-dir",
            str(fep_ab),
            "--from-id",
            "ref_anchor",
            "--to-id",
            "cand_winner",
            "--control-dir",
            str(ctrl_bad_1),
            "--control-dir",
            str(ctrl_bad_2),
            "--output-dir",
            str(readout_bad_ctrl_dir),
            "--ledger-dir",
            str(ledger_bad_ctrl_dir),
            "--json",
        ]
    )
    assert rc_bad_ctrl == 0
    bad_ctrl_receipt = json.loads(capsys.readouterr().out)
    assert bad_ctrl_receipt["metrics"]["control_gate_passed"] is False
    assert "protocol_control_failed" in bad_ctrl_receipt["warnings"]
    assert validate_receipt(bad_ctrl_receipt) == []

    summary_bad_ctrl_path = readout_bad_ctrl_dir / "prism_summary.json"
    summary_bad_ctrl = json.loads(summary_bad_ctrl_path.read_text(encoding="utf-8"))
    assert summary_bad_ctrl["control_gate"]["passed_gate"] is False
    assert len(summary_bad_ctrl["records"]) >= 1
    for rec in summary_bad_ctrl["records"]:
        assert rec["converged"] is False
        assert rec["status"] == "protocol_control_failed"

    rc_bridge_demoted = bridge_cli_main(
        [
            "prism-to-cat",
            "--summary",
            str(summary_bad_ctrl_path),
            "--ledger-dir",
            str(ledger_bad_ctrl_dir),
            "--json",
        ]
    )
    assert rc_bridge_demoted == 0
    bridge_demoted = json.loads(capsys.readouterr().out)
    assert bridge_demoted["ok"] is True
    assert bridge_demoted["ledger_commit"]["measured_here_recorded"] == 0
    assert bridge_demoted["ledger_commit"]["diagnostic_recorded"] >= 5
    ledger_demoted = WorkspaceLedger(ledger_bad_ctrl_dir)
    assert len(ledger_demoted.list_measurements(evidence_class="measured_here")) == 0
    assert len(ledger_demoted.list_measurements(evidence_class="predicted_model")) >= 5


@pytest.mark.parametrize(
    ("method", "options", "expected"),
    [
        (
            "mmpbsa",
            ["--gmx2amber", "--mmpbsa-traj", "3"],
            {"gmx2amber": True, "mmpbsa_traj_ns": 3.0},
        ),
        ("rest2", ["--replica-number", "4", "--t-ref", "310"], {"n_replicas": 4, "t_ref": 310.0}),
        (
            "pmf",
            ["--pull-vector", "7", "12", "--pull-mode", "pocket"],
            {"pullvec": (7, 12), "pull_mode": "pocket"},
        ),
    ],
)
def test_specialized_methods_reach_native_builder(
    tmp_path: Path, method: str, options: list[str], expected: dict
) -> None:
    _, runner = _load_prism_modules()
    protein, ligand = tmp_path / "receptor.pdb", tmp_path / "ligand.sdf"
    protein.write_text(VALID_PDB)
    ligand.write_text(VALID_3D_H_SDF)
    args = runner.build_parser().parse_args(
        [
            method,
            "--protein",
            str(protein),
            "--ligand",
            str(ligand),
            "--output-dir",
            str(tmp_path),
            *options,
        ]
    )
    cmd = runner._build_prism_command(args, tmp_path)
    with _isolated_real_prism_cli() as (cli, _, _, builder):
        cli.main(cmd[1:])
        kw = builder.call_args.kwargs
        for name in ("rest2", "pmf", "mmpbsa", "fep"):
            assert kw[name + "_mode"] is (name == method)
        for key, value in expected.items():
            assert kw[key] == value
