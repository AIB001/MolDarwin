"""Profile-relative PMF diagnostics from synthetic WHAM files."""

from pathlib import Path

import pytest

from prism.physics_readout import extract_method_readout


def _read_profile(tmp_path: Path, values: list[float], header: str = "") -> dict:
    directory = tmp_path / "umbrella"
    directory.mkdir()
    rows = "".join(f"{i} {value}\n" for i, value in enumerate(values))
    (directory / "pmf.xvg").write_text(header + rows, encoding="utf-8")
    (directory / "histo.xvg").write_text("0 1 1\n1 1 3\n", encoding="utf-8")
    return extract_method_readout("pmf", tmp_path, parent_id="test")


@pytest.mark.parametrize(
    ("header", "factor"),
    [
        ("", 1.0),
        ('@ title "Input kJ/mol"\n@ yaxis label "PMF (kCal/mol)"\n', 1.0),
        ('@ yaxis label "PMF (kJ/mol)"\n', 4.184),
        ('@ title "PMF (kJ/mol)"\n@ yaxis label "Energy"\n', 4.184),
    ],
)
def test_tail_mean_and_forward_barrier_are_distinct_from_span(tmp_path: Path, header: str, factor: float):
    profile = [10, -3, 5] + [1] * 15 + [2, 4]
    record = _read_profile(tmp_path, [v * factor for v in profile], header)
    metrics = record["metrics"]
    assert metrics["pmf_reference_bins"] == 2
    assert metrics["pmf_span_kcal_mol"] == pytest.approx(13)
    assert metrics["pmf_well_depth_kcal_mol"] == pytest.approx(6)
    assert metrics["pmf_barrier_kcal_mol"] == pytest.approx(8)
    assert record["quality_passed"] is True
    assert record["metadata"]["diagnostic_only"] is True
    assert record["metadata"]["convergence_unreported"] is True


def test_short_tail_excludes_the_minimum_and_earlier_bins(tmp_path: Path):
    metrics = _read_profile(tmp_path, [8] * 28 + [-3, 2])["metrics"]
    assert metrics["pmf_reference_bins"] == 1
    assert metrics["pmf_well_depth_kcal_mol"] == metrics["pmf_barrier_kcal_mol"] == 5


def test_terminal_minimum_preserves_overlap_without_inventing_a_barrier(tmp_path: Path):
    record = _read_profile(tmp_path, [8, 2, -3])
    assert record["quality_passed"] is True
    assert record["metrics"] == {
        "pmf_bins": 3,
        "pmf_windows": 2,
        "pmf_span_kcal_mol": 11,
        "pmf_min_overlap": 0.75,
        "pmf_reference_bins": 0,
    }


def test_flat_profile_can_report_a_measured_zero(tmp_path: Path):
    metrics = _read_profile(tmp_path, [2, 2])["metrics"]
    assert metrics["pmf_reference_bins"] == 1
    assert metrics["pmf_well_depth_kcal_mol"] == metrics["pmf_barrier_kcal_mol"] == 0


@pytest.mark.parametrize("unit", ["kT", "kBT", "k_B T", "cal/mol", "J/mol", "kcal/mol or kJ/mol"])
def test_unsupported_or_ambiguous_units_do_not_imply_kcal(tmp_path: Path, unit: str):
    with pytest.raises(ValueError, match="PMF energy units"):
        _read_profile(tmp_path, [0, 1], f'@ yaxis label "Energy ({unit})"\n')


def test_single_bin_profile_cannot_define_a_readout(tmp_path: Path):
    with pytest.raises(ValueError, match="Insufficient data"):
        _read_profile(tmp_path, [2])
