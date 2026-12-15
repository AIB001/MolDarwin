"""Read synthetic native PRISM output files without invoking a builder or simulation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from prism.physics_readout import compile_prism_bridge_summary, extract_method_readout

METHODS = ("mmpbsa", "pmf", "rest2")
PB_REPORT = """\
GENERALIZED BORN:
DELTA TOTAL      -111.2  8.0  1.0

POISSON BOLTZMANN:
Differences (Complex - Receptor - Ligand):
Energy Component            Average      Std. Dev.     Std. Err. of Mean
DELTA TOTAL                  -12.50          1.25                  0.125
"""
PROFILE = """\
# gmx wham
@    title "Potential of mean force"
@    xaxis label "Distance (nm)"
@    yaxis label "Energy (kcal/mol)"
0.0   1
0.5  -2
1.0   2
"""
HISTOGRAM = """\
# window histograms
@ s0 legend "0"
@ s1 legend "1"
0.0  3  0
0.5  1  2
1.0  0  2
"""
LADDER = """\
# REST2 Temperature Ladder
# replica  T_effective(K)  lambda
        0          300.00  1.000000
        1          320.00  0.937500
        2          375.00  0.800000
"""
LOG = """\
Replica exchange at step 100 time 0.2
Repl ex  0 x  1    2
Repl pr  .82
Replica exchange at step 200 time 0.4
Repl ex  0    1    2
Finished mdrun on rank 0
"""


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _native_output(root: Path, method: str) -> Path:
    directory = root / ("GMX_PROLIG_" + method.upper())
    if method == "mmpbsa":
        _write(directory / "FINAL_RESULTS_MMPBSA.dat", PB_REPORT)
    elif method == "pmf":
        _write(directory / "umbrella" / "pmf.xvg", PROFILE)
        _write(directory / "umbrella" / "histo.xvg", HISTOGRAM)
    else:
        _write(directory / "temperature_ladder.txt", LADDER)
        for i in range(3):
            _write(directory / f"replica_{i}" / "prod.log", LOG)
    return directory


@pytest.mark.parametrize("method", METHODS)
def test_native_paths_metadata_and_files_survive_compilation(tmp_path: Path, method: str):
    parent = tmp_path / "compound-7"
    directory = _native_output(parent, method)
    record = extract_method_readout(method, parent)
    assert record == extract_method_readout(method, directory)
    assert record["parent_id"] == parent.name
    assert record["method"] == method and record["result_type"] == f"prism_{method}"
    assert record["quality_passed"] is True and record["status"] == "ok"
    assert record["metadata"]["diagnostic_only"] is True
    assert record["metadata"]["convergence_unreported"] is True
    assert not record.get("converged")
    assert {item["path"]: item["sha256"] for item in record["metadata"]["artifacts"]} == {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in directory.rglob("*") if path.is_file()
    }
    summary = compile_prism_bridge_summary(method_readouts=[record])
    assert summary["schema"] == "md-prism-summary/1"
    assert summary["records"] == summary["results"] == [record]


@pytest.mark.parametrize(
    "report",
    [
        PB_REPORT,
        "DELTA TOTAL = -12.50 +/- 1.25\n",
        "Poisson-Boltzmann:\nΔTOTAL   -12.50   0.55   1.25   0.1   0.2\n",
    ],
)
def test_mmpbsa_uses_pb_total_and_sample_standard_deviation(tmp_path: Path, report: str):
    _write(tmp_path / "FINAL_RESULTS_MMPBSA.dat", report)
    result = extract_method_readout("mmpbsa", tmp_path, parent_id="explicit")
    assert result["parent_id"] == "explicit"
    assert result["metrics"] == {"mmpbsa_kcal_mol": -12.5, "mmpbsa_std": 1.25}


@pytest.mark.parametrize(
    "report",
    [
        "GENERALIZED BORN:\nDELTA TOTAL = -8.0\n",
        "DELTA TOTAL = -8.0\nDELTA TOTAL = -7.0\n",
        "DELTA TOTAL = nan\n",
        "DELTA TOTAL = -5.0 +/- -1.0\n",
    ],
)
def test_unusable_or_ambiguous_mmpbsa_report_is_rejected(tmp_path: Path, report: str):
    _write(tmp_path / "FINAL_RESULTS_MMPBSA.dat", report)
    with pytest.raises(ValueError):
        extract_method_readout("mmpbsa", tmp_path)


@pytest.mark.parametrize(
    "profile",
    [PROFILE, '@ yaxis label "Energy (kJ/mol)"\n0.0 4.184\n0.5 -8.368\n1.0 8.368\n'],
)
def test_pmf_reports_span_and_adjacent_window_overlap(tmp_path: Path, profile: str):
    directory = _native_output(tmp_path, "pmf")
    _write(directory / "umbrella" / "pmf.xvg", profile)
    result = extract_method_readout("pmf", directory)
    assert result["metrics"] == pytest.approx(
        {
            "pmf_span_kcal_mol": 4.0,
            "pmf_windows": 2,
            "pmf_bins": 3,
            "pmf_min_overlap": 0.25,
            "pmf_reference_bins": 1,
            "pmf_well_depth_kcal_mol": 4.0,
            "pmf_barrier_kcal_mol": 4.0,
        }
    )


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("pmf.xvg", "0 1\n0 2\n"),
        ("pmf.xvg", "0 nan\n1 2\n"),
        ("histo.xvg", "0 1\n1 2\n"),
        ("histo.xvg", "0 1 1\n0 2 2\n"),
        ("histo.xvg", "0 1 1\n1 2\n"),
        ("histo.xvg", "0 1 1\n1 2 -1\n"),
        ("histo.xvg", "0 1 0\n1 2 0\n"),
    ],
)
def test_invalid_wham_inputs_do_not_create_a_readout(tmp_path: Path, name: str, text: str):
    directory = _native_output(tmp_path, "pmf")
    _write(directory / "umbrella" / name, text)
    with pytest.raises(ValueError):
        extract_method_readout("pmf", directory)


def test_rest2_counts_one_exchange_stream_across_copied_logs(tmp_path: Path):
    directory = _native_output(tmp_path, "rest2")
    result = extract_method_readout("rest2", directory, expected_replicas=3)
    assert result["metrics"] == {"rest2_replicas": 3, "rest2_exchange_events": 2, "rest2_accepted_swaps": 1}
    with pytest.raises(ValueError):
        extract_method_readout("rest2", directory, expected_replicas=4)
    _write(directory / "temperature_ladder.txt", LADDER.replace("375.00", "0.00"))
    with pytest.raises(ValueError):
        extract_method_readout("rest2", directory)


@pytest.mark.parametrize(
    "text",
    [
        LOG.split("Finished")[0],
        LOG.replace("0 x  1", "0 x  3"),
        "Fatal error:\n" + LOG,
        "LINCS WARNING\n" + LOG,
        "Finished mdrun\n",
    ],
)
def test_rest2_incomplete_or_failed_logs_are_rejected(tmp_path: Path, text: str):
    directory = _native_output(tmp_path, "rest2")
    # Failure in one replica is sufficient. No exchange stream anywhere is also invalid.
    indices = range(3) if text == "Finished mdrun\n" else [1]
    for i in indices:
        _write(directory / f"replica_{i}" / "prod.log", text)
    with pytest.raises(ValueError):
        extract_method_readout("rest2", directory)


@pytest.mark.parametrize(
    ("method", "file"),
    [
        ("mmpbsa", "FINAL_RESULTS_MMPBSA.dat"),
        ("pmf", "umbrella/pmf.xvg"),
        ("pmf", "umbrella/histo.xvg"),
        ("rest2", "replica_2/prod.log"),
    ],
)
def test_required_result_file_missing(tmp_path: Path, method: str, file: str):
    directory = _native_output(tmp_path, method)
    (directory / file).unlink()
    with pytest.raises(FileNotFoundError):
        extract_method_readout(method, directory)


@pytest.mark.parametrize("method", ["pmf", "rest2"])
def test_failed_sampling_quality_survives_compilation(tmp_path: Path, method: str):
    directory = _native_output(tmp_path, method)
    if method == "pmf":
        _write(directory / "umbrella" / "histo.xvg", "0 1 0\n0.5 0 0\n1 0 1\n")
    else:
        for i in range(3):
            _write(directory / f"replica_{i}" / "prod.log", LOG.replace(" x ", "   "))
    record = extract_method_readout(method, directory)
    summary = compile_prism_bridge_summary(method_readouts=[record])
    (row,) = summary["records"]
    assert row["quality_passed"] is False
    assert row["status"] == "failed_quality" and not row.get("converged")


@pytest.mark.parametrize("primary", ["prism_md", "prism_fep"])
def test_mixed_methods_keep_distinct_rows_and_respect_control_failure(tmp_path: Path, primary: str):
    rows = [extract_method_readout(name, _native_output(tmp_path, name), parent_id="same") for name in METHODS]
    if primary == "prism_md":
        inputs = {"md_readouts": [{"parent_id": "same", "converged": True, "ligand_rmsd_angstrom": 0.7}]}
    else:
        inputs = {
            "fep_edges": [{"from_id": "ref", "to_id": "same", "converged": True, "ddg_kcal_mol": 0.7}],
            "fep_network": {},
        }
    summary = compile_prism_bridge_summary(**inputs, method_readouts=rows)
    records = {row["result_type"]: row for row in summary["records"]}
    assert set(records) == {primary, "prism_mmpbsa", "prism_pmf", "prism_rest2"}
    assert records[primary]["converged"] is True
    assert all(row["parent_id"] == "same" for row in records.values())
    assert all(records[row["result_type"]] == row for row in rows)
    # A failed control must veto even a caller-supplied positive convergence flag.
    reported = [dict(row, converged=True) for row in rows]
    failed = compile_prism_bridge_summary(**inputs, method_readouts=reported, control_gate={"passed_gate": False})
    for row in failed["records"]:
        assert row["status"] == "protocol_control_failed"
        assert row["converged"] is False
        if row["result_type"] != primary:
            assert row["quality_passed"] is False and row["control_gate_passed"] is False
    assert all(row["converged"] and row["status"] == "ok" and row["quality_passed"] for row in reported)
