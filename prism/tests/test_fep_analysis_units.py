"""Synthetic FEP energy and diagnostic regressions. No simulation or production data."""

import json
import logging
import math
import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from prism.fep.analysis import FEPAnalyzer, FEPMultiEstimatorAnalyzer, MultiEstimatorReportGenerator, cli
from prism.fep.analysis.core.convergence import compute_bootstrap, compute_time_convergence
from prism.fep.analysis.core.diagnostics import build_convergence_summary
from prism.fep.analysis.core.estimators import (
    compute_free_energy_alchemlyb,
    compute_free_energy_gmx_bar,
    summarize_repeat_results,
)
from prism.fep.analysis.core.models import FEResults, MultiEstimatorResults
from prism.fep.analysis.core.profiles import build_lambda_profiles, extract_lambda_data
from prism.fep.analysis.core.xvg_parser import parse_leg_data
from prism.fep.analysis.plots import build_bootstrap_html

LOGGER = logging.getLogger(__name__)


def window(dg, error=0.25, unit="kT", temperature=310.0, rows=5):
    frame = pd.DataFrame({"dg": [dg] * rows, "error": [error] * rows})
    frame.attrs.update(energy_unit=unit, temperature=temperature)
    return frame


class Replay:
    """Replay a fixed fit in the input units, including a TI derivative and an overlap matrix."""

    def fit(self, frame):
        dg, error = frame.iloc[0]
        self.delta_f_ = pd.DataFrame([[0, dg], [-dg, 0]])
        self.d_delta_f_ = pd.DataFrame([[0, error], [error, 0]])
        self.dhdl = pd.DataFrame([[dg / 4, dg / 4], [dg, dg / 2]])
        for output in (self.delta_f_, self.d_delta_f_, self.dhdl):
            output.attrs = frame.attrs.copy()
        self.overlap_matrix = np.array([[0.7, 0.3], [0.2, 0.8]])
        return self


@pytest.mark.parametrize("temperature", [298.15, 310.0])
@pytest.mark.parametrize("unit", ["kT", "kJ/mol", "kcal/mol"])
def test_same_fit_in_three_units_at_two_temperatures(unit, temperature):
    scale = {"kT": 0.0019872042586408316 * temperature, "kJ/mol": 1 / 4.184, "kcal/mol": 1}[unit]
    bound = [window(-1.5 / scale, 0.125 / scale, unit, temperature, rows) for rows in (4, 9)]
    bound[0].attrs["window_id"] = 0  # Plain pandas concat drops mismatched attrs.
    unbound = [window(0.5 / scale, 0.25 / scale, unit, temperature)]
    dg, error, fitted, overlap = compute_free_energy_alchemlyb(Replay, bound, LOGGER)
    assert (dg, error) == pytest.approx((-1.5, 0.125))
    for name in ("BAR", "MBAR", "TI"):
        profile = extract_lambda_data(fitted, name)
        assert profile["cumulative_dg"] == pytest.approx([0, -1.5])
        assert profile["cumulative_dg_error"] == pytest.approx([0, 0.125])
        if name == "TI":
            assert profile["dhdl"] == pytest.approx([-0.75, -2.25])
        else:
            assert profile["state_dg"] == pytest.approx([0, -1.5])
            assert profile["overlap_matrix"] == overlap.tolist()
    assert fitted.delta_f_.attrs["energy_unit"] == unit
    assert fitted.delta_f_.iloc[0, -1] == pytest.approx(-1.5 / scale)
    time = compute_time_convergence([bound], [unbound], Replay, n_points=2)
    assert time["bound"][-1] == pytest.approx({"frac": 1, "dg": -1.5, "err": 0.125})
    assert time["unbound"][0] == pytest.approx({"frac": 0.5, "dg": 0.5, "err": 0.25})
    boot = compute_bootstrap([bound], [unbound], Replay, n_bootstrap=3)
    assert boot["ddG_values"] == pytest.approx([-2.0] * 3)
    assert boot["ddG_mean"] == pytest.approx(-2.0)
    assert boot["ddG_stderr"] == pytest.approx(0.0)


def test_process_resampling_preserves_reduced_units():
    result = compute_bootstrap([[window(-2)]], [[window(1)]], Replay, n_bootstrap=3, n_jobs=2)
    assert result["ddG_values"] == pytest.approx([-3 * 0.0019872042586408316 * 310] * 3)


def test_fit_rejects_nonfinite_estimate_and_reordered_uncertainty():
    with pytest.raises(ValueError, match="finite energy"):
        compute_free_energy_alchemlyb(Replay, [window(math.nan)], LOGGER)
    fitted = Replay().fit(window(1))
    fitted.d_delta_f_.columns = [1, 0]
    with pytest.raises(ValueError, match="uncertainty states"):
        extract_lambda_data(fitted, "BAR")


@pytest.mark.parametrize(
    "field, value",
    [
        ("energy_unit", "eV"),
        ("temperature", 0),
        ("temperature", math.nan),
        ("temperature", True),
        ("temperature", -1),
        ("temperature", math.inf),
        ("energy_unit", None),
        ("temperature", None),
    ],
)
def test_invalid_or_missing_metadata_is_not_guessed(field, value):
    frame = window(1)
    if value is None:
        del frame.attrs[field]
    else:
        frame.attrs[field] = value
    with pytest.raises(ValueError, match=field):
        compute_free_energy_alchemlyb(Replay, [frame], LOGGER)


@pytest.mark.parametrize("conflict", [{"energy_unit": "kcal/mol"}, {"temperature": 298.15}])
def test_mismatches_fail_before_concat_and_in_optional_diagnostics(conflict):
    first, other = window(1), window(2)
    other.attrs.update(conflict)
    with pytest.raises(ValueError, match="energy_unit|temperature"):
        compute_free_energy_alchemlyb(Replay, [first, other], LOGGER)
    with pytest.raises(ValueError, match="energy_unit|temperature"):
        build_lambda_profiles([Replay().fit(first)], [Replay().fit(other)], "MBAR")
    for diagnostic in (compute_time_convergence, compute_bootstrap):
        with pytest.raises(ValueError, match="energy_unit|temperature"):
            diagnostic([[first]], [[other]], Replay)

    class BadFit(Replay):
        def fit(self, frame):
            super().fit(frame)
            self.d_delta_f_.attrs.update(conflict)
            return self

    for diagnostic in (compute_time_convergence, compute_bootstrap):
        with pytest.raises(ValueError, match="energy_unit|temperature"):
            diagnostic([[first]], [[first]], BadFit)
    with pytest.raises(ValueError, match="energy_unit|temperature"):
        compute_free_energy_alchemlyb(BadFit, [first], LOGGER)

    class RelabelledFit(Replay):
        def fit(self, frame):
            return super().fit(other)

    with pytest.raises(ValueError, match="differs from input"):
        compute_free_energy_alchemlyb(RelabelledFit, [first], LOGGER)
    ti = Replay().fit(first)
    ti.dhdl.attrs.update(conflict)
    with pytest.raises(ValueError, match="energy_unit|temperature"):
        extract_lambda_data(ti, "TI")


@pytest.mark.parametrize("error", [None, math.nan, math.inf, -0.5, 0.0])
def test_missing_or_nonfinite_error_is_not_a_measured_zero(error):
    class Estimator(Replay):
        def fit(self, frame):
            super().fit(frame)
            if error is None:
                del self.d_delta_f_
            return self

    frames = [window(1, error)]
    dg, err, fitted, _ = compute_free_energy_alchemlyb(Estimator, frames, LOGGER)
    expected = 0.0 if error == 0 else None
    assert err == expected
    assert extract_lambda_data(fitted, "MBAR")["cumulative_dg_error"][-1] == expected
    summary = summarize_repeat_results([(dg, err), (dg, 0.0)], [(dg, 0.0), (dg, 0.0)])
    assert summary["delta_g_error"] == expected
    time = compute_time_convergence([frames], [frames], Estimator, n_points=1)
    assert time["bound"][0]["err"] == expected
    result = FEResults(delta_g_error=error, time_convergence=time)
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False))["delta_g_error"] == expected


def test_paired_counts_unknown_convergence_and_singleton_bootstrap():
    frames = [[window(1)]]
    time = compute_time_convergence(frames, frames, Replay, n_points=3)
    time["bound"].pop(0)
    time["unbound"].pop()
    boot = compute_bootstrap(frames, [[window(2)]], Replay, n_bootstrap=1)
    summary = build_convergence_summary(time, boot)
    assert summary["time_convergence"]["n_points"] == 1
    assert summary["time_convergence"]["converged"] is None
    assert summary["bootstrap"]["mean_delta_g"] == boot["ddG_mean"] != 0
    assert summary["bootstrap"]["stderr_delta_g"] is boot["ddG_std"] is None
    assert "N/A" in build_bootstrap_html(boot)
    assert build_convergence_summary(None, None) == {"time_convergence_performed": False, "bootstrap_performed": False}
    with pytest.raises(ValueError, match="point"):
        build_convergence_summary({"bound": [{"dg": 1}], "unbound": []}, None)
    with pytest.raises(ValueError, match="bootstrap"):
        build_convergence_summary(None, {**boot, "n_bootstrap": 2})
    with pytest.raises(ValueError, match="bootstrap"):
        build_convergence_summary(None, {**boot, "ddG_mean": False})
    del boot["ddG_stderr"]
    with pytest.raises(ValueError, match="bootstrap"):
        build_convergence_summary(None, boot)


def write_leg(path, dg_kcal, temperature=310.0):
    """Identical noise on each leg isolates the shift from a linear energy profile."""
    rng = random.Random(42)
    states = [0, 0.25, 0.5, 0.75, 1]
    for i, state in enumerate(states):
        directory = path / f"window_{i:02d}"
        directory.mkdir(parents=True)
        lines = [
            r'@ title "dH/d\xl\f{} and \xD\f{}H"',
            rf'@ subtitle "T = {temperature} (K) \xl\f{{}} state {i}: fep-lambda = {state:.4f}"',
            '@ xaxis label "Time (ps)"',
            '@ yaxis label "(kJ/mol)"',
            rf'@ s0 legend "dH/d\xl\f{{}} fep-lambda = {state:.4f}"',
        ]
        for j, target in enumerate(states, 1):
            lines.append(rf'@ s{j} legend "\xD\f{{}}H \xl\f{{}} to {target:.4f}"')
        for step in range(50):
            derivative = 4.184 * dg_kcal + rng.gauss(0, 0.2)
            work = [4.184 * dg_kcal * (target - state) + rng.gauss(0, 0.5) for target in states]
            work[i] = 0.0
            lines.append(" ".join(map(str, [step * 2, derivative, *work])))
        (directory / "dhdl.xvg").write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def test_real_fits_recover_two_leg_shift_and_ignore_pre_fix_cache(tmp_path):
    pytest.importorskip("alchemlyb")
    from alchemlyb.estimators import MBAR
    from alchemlyb.parsing import gmx
    from prism.physics_readout import extract_fep_edge_readout

    bound = write_leg(tmp_path / "bound", -1)
    unbound = write_leg(tmp_path / "unbound", 1)
    frames = parse_leg_data(bound, "bound", "MBAR", 310, gmx, LOGGER)
    dg, error, fitted, _ = compute_free_energy_alchemlyb(MBAR, frames, LOGGER)
    assert fitted.delta_f_.attrs["energy_unit"] == "kT"
    assert dg == pytest.approx(fitted.delta_f_.iloc[0, -1] * 310 * 0.0019872042586408316)
    assert error == pytest.approx(fitted.d_delta_f_.iloc[0, -1] * 310 * 0.0019872042586408316)
    options = dict(skip_bootstrap=True, skip_time_convergence=True, temperature=310)
    single = FEPAnalyzer(bound, unbound, estimator="MBAR", **options).analyze()
    assert single.delta_g == pytest.approx(-2.0, abs=1e-5)
    raw = extract_fep_edge_readout(tmp_path, discard_fraction=0, temp_k=310)
    assert raw["estimator"] == "MBAR_alchemlyb"
    assert raw["ddg_kcal_mol"] == pytest.approx(single.delta_g, abs=1e-4)
    with pytest.raises(ValueError, match="temperature"):
        extract_fep_edge_readout(tmp_path, discard_fraction=0, temp_k=300)
    assert single.delta_g_error >= error > 0
    estimators = ["MBAR", "BAR", "TI"]
    cache = tmp_path / "cache.json"
    old = MultiEstimatorResults(
        methods={name: FEResults(delta_g=-0.77595) for name in estimators},
        metadata={"estimators_used": estimators, "temperature": 310},
    )
    cache.write_text(json.dumps(old.to_dict()))
    analyzer = FEPMultiEstimatorAnalyzer(bound, unbound, estimators, show_progress=False, cache_file=cache, **options)
    multi = analyzer.analyze()
    assert set(multi.methods) == set(estimators)
    for name, result in multi.methods.items():
        assert result.delta_g == pytest.approx(-2.0, abs=1e-5), name
        assert result.lambda_profiles["bound"][0]["cumulative_dg"][-1] == pytest.approx(result.delta_g_bound)
        assert result.metadata["energy_unit"] == "kcal/mol"
        assert result.convergence == single.convergence
    assert multi.methods["MBAR"].delta_g_error == pytest.approx(single.delta_g_error)
    assert single.lambda_profiles["bound"][0]["cumulative_dg_error"][-1] == pytest.approx(error)
    assert multi.methods["BAR"].delta_g_error is None
    assert analyzer.analyze().to_dict() == json.loads(json.dumps(multi.to_dict(), allow_nan=False))
    report = MultiEstimatorReportGenerator(multi).generate(tmp_path / "multi.html")
    assert "N/A" in report.read_text()
    with pytest.raises(ValueError, match="temperature"):
        FEPAnalyzer(bound, unbound, temperature=298.15, allow_mock=True).analyze()


def test_cli_bar_missing_endpoint_error_and_multi_diagnostic_summary(tmp_path, monkeypatch):
    pytest.importorskip("alchemlyb")
    bound = write_leg(tmp_path / "bound", -1)
    unbound = write_leg(tmp_path / "unbound", 1)
    report, data = tmp_path / "report.html", tmp_path / "data.json"
    args = ["--bound-dir", str(bound), "--unbound-dir", str(unbound), "--estimator", "BAR"]
    assert cli.main([*args, "--json", str(data), "--output", str(report)]) == 0
    result = json.loads(data.read_text())
    assert result["delta_g_error"] is None
    assert result["lambda_profiles"]["bound"][0]["cumulative_dg_error"][-1] is None
    assert result["time_convergence"]["bound"][-1]["err"] is None
    assert result["time_convergence"]["bound"][-1]["dg"] == pytest.approx(result["delta_g_bound"])
    assert result["convergence"]["time_convergence"]["n_points"] == 10
    assert result["convergence"]["time_convergence"]["converged"] is None
    boot = result["bootstrap"]
    assert result["convergence"]["bootstrap"] == {
        "n_bootstrap": 50,
        "mean_delta_g": boot["ddG_mean"],
        "stderr_delta_g": boot["ddG_stderr"],
    }
    assert boot["ddG_mean"] == pytest.approx(-2.0, abs=0.1)
    assert boot["ddG_stderr"] == pytest.approx(np.std(boot["ddG_values"], ddof=1) / math.sqrt(50))
    assert "N/A" in report.read_text()
    assert "NaN" not in data.read_text()
    from prism.fep.analysis.analyzers import multi

    monkeypatch.setattr(multi, "compute_time_convergence", lambda *a, **kw: result["time_convergence"])
    monkeypatch.setattr(multi, "compute_bootstrap", lambda *a, **kw: boot)
    methods = FEPMultiEstimatorAnalyzer(bound, unbound, ["BAR"], show_progress=False).analyze().methods
    assert methods["BAR"].convergence == result["convergence"]


def test_parser_rejects_conflicting_metadata_before_fit(tmp_path):
    directory = tmp_path / "window_00"
    directory.mkdir()
    xvg = directory / "dhdl.xvg"
    xvg.write_text('@ yaxis label "(kcal/mol)"\n0 0\n')
    gmx = SimpleNamespace(extract_dHdl=lambda *args, **kwargs: window(1, temperature=300))
    with pytest.raises(ValueError, match="kJ/mol"):
        parse_leg_data(tmp_path, "bound", "TI", 310, gmx, LOGGER)
    xvg.write_text('@ yaxis label "(kJ/mol)"\n0 0\n')
    with pytest.raises(ValueError, match="temperature"):
        parse_leg_data(tmp_path, "bound", "TI", 310, gmx, LOGGER)


@pytest.mark.parametrize("error, expected", [(" +/- 0.4184", 0.1), (" +/- 0", 0), (" +/- nan", None), ("", None)])
def test_gmx_bar_reads_labelled_total_not_detailed_reduced_table(tmp_path, monkeypatch, error, expected):
    directory = tmp_path / "window_00"
    directory.mkdir()
    (directory / "dhdl.xvg").touch()
    output = SimpleNamespace(
        stdout=f"Detailed results in kT:\nFinal results in kJ/mol:\ntotal 0 - 1, DG -4.184{error}\n"
    )
    monkeypatch.setattr("prism.fep.analysis.core.estimators.subprocess.run", lambda *a, **kw: output)
    dg, err = compute_free_energy_gmx_bar(tmp_path, "bound", 310, LOGGER)
    assert dg == pytest.approx(-1)
    assert err == pytest.approx(expected)
    output.stdout = "Temperature: 290 K\n" + output.stdout
    with pytest.raises(ValueError, match="temperature"):
        compute_free_energy_gmx_bar(tmp_path, "bound", 310, LOGGER)
    output.stdout = "total 0 - 1, DG -4.184 +/- 0.1\n"
    with pytest.raises(ValueError, match="unit"):
        compute_free_energy_gmx_bar(tmp_path, "bound", 310, LOGGER)
