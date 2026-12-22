"""Synthetic fixed-window XVGs for the dependency-free FEP readout."""

import pytest

from prism import physics_readout as phys


def write_window(root, index, subtitle, columns, *, unit="kJ/mol", frames=8):
    path = root / f"window_{index:02d}" / "dhdl.xvg"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f'@ subtitle "{subtitle}"']
    if unit:
        lines.append(rf'@ yaxis label "dH/d\xl\f{{}} and \xD\f{{}}H ({unit} [\xl\f{{}}]\S-1\N)"')
    for i, (label, _) in enumerate(columns):
        lines.append(f'@ s{i} legend "{label}"')
    for step in range(frames):
        values = [v[step] if isinstance(v, list) else v for _, v in columns]
        lines.append(" ".join(map(str, [step, *values])))
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def estimate(root, files):
    return phys._estimate_leg_stdlib(files, leg_dir=root, discard_fraction=0, temp_k=310)


def scalar_window(root, i, *, targets=(0, 1), subtitle="T = 310 (K)", unit="kJ/mol"):
    scale = 1 if unit == "kcal/mol" else 4.184
    columns = [(rf"dH/d\xl\f{{}} \xl\f{{}} = {i:.4f}", scale)]
    columns.extend((rf"\xD\f{{}}H \xl\f{{}} to {j:.4f}", (j - i) * scale) for j in targets)
    return write_window(root, i, subtitle, columns, unit=unit)


@pytest.mark.parametrize("unit", ["kJ/mol", "kcal/mol"])
def test_permuted_full_work_columns_reproduce_one_kcal(tmp_path, unit):
    baseline = estimate(tmp_path, [scalar_window(tmp_path, i, unit=unit) for i in (0, 1)])
    permuted = estimate(tmp_path, [scalar_window(tmp_path, i, unit=unit, targets=(1, 0)) for i in (0, 1)])
    assert permuted == baseline
    assert baseline["estimator"] == "BAR_stdlib"
    assert baseline["dg_kcal_mol"] == baseline["dg_ti_kcal_mol"] == 1.0
    assert baseline["dg_first_half_kcal_mol"] == baseline["dg_second_half_kcal_mol"] == 1.0
    assert baseline["overlap_min"] == 0.5
    assert baseline["state_coverage"] == [[0.0], [1.0]]


def test_multidimensional_sparse_neighbors_and_reordered_derivatives(tmp_path):
    states = [(0, 0), (1, 0), (1, 1)]
    energies = [0, 1, 3]
    files = []
    for i, (coul, vdw) in enumerate(states):
        subtitle = rf"T = 310 (K) \xl\f{{}} state {i}: (coul-lambda, vdw-lambda) = {states[i]}"
        columns = [(f"dH/dlambda coul-lambda = {coul}", 4.184), (f"dH/dlambda vdw-lambda = {vdw}", 8.368)]
        if i == 1:
            columns.reverse()
        for j in reversed(range(3)):
            if abs(i - j) == 1:
                columns.append((f"Delta H to {states[j]}", 4.184 * (energies[j] - energies[i])))
        files.append(write_window(tmp_path, i, subtitle, columns))
    result = estimate(tmp_path, files)
    assert result["estimator"] == "BAR_stdlib"
    assert result["dg_kcal_mol"] == result["dg_ti_kcal_mol"] == 3.0
    assert result["adjacent_lambda_overlap"] == [0.5, 0.5]
    assert result["state_coverage"] == [[0, 0], [1, 0], [1, 1]]


def test_distinct_close_states_are_not_rounded_or_assigned_by_nearest_neighbor(tmp_path):
    states = [0, 0.4999, 0.5, 1]
    files = []
    for i, state in enumerate(states):
        subtitle = rf"T = 310 (K) \xl\f{{}} state {i}: fep-lambda = {state:.4f}"
        columns = [("Potential Energy (kJ/mol)", 42)]
        for j in (2, 0, 3, 1):
            columns.append((rf"\xD\f{{}}H \xl\f{{}} to {states[j]:.4f}", 4.184 * (j - i)))
        columns.append(("pV (kJ/mol)", 0.05))
        files.append(write_window(tmp_path, i, subtitle, columns))
    result = estimate(tmp_path, files)
    assert result["dg_kcal_mol"] == 3.0
    assert result["state_coverage"] == [[v] for v in states]


def test_bar_without_derivatives_uses_explicit_state_ids_even_for_short_traces(tmp_path):
    def run(reverse):
        files = []
        for i in (0, 1):
            sign = 1 - 2 * i
            columns = [(f"Delta H to state {i}", 0), (f"Delta H to lambda_{1 - i}", [4 * sign, 4.368 * sign])]
            if reverse:
                columns.reverse()
            files.append(write_window(tmp_path, i, f"state {i}: fep-lambda = {i}", columns, frames=2))
        return estimate(tmp_path, files)

    result = run(True)
    assert result == run(False)
    assert result["dg_kcal_mol"] == 1.0
    assert result["dg_ti_kcal_mol"] is None
    assert result["uncertainty_kcal_mol"] > 0


def test_ti_only_requires_no_work_columns_in_entire_leg(tmp_path):
    result = estimate(tmp_path, [scalar_window(tmp_path, i, targets=()) for i in (0, 1)])
    assert result["estimator"] == "TI_stdlib"
    assert result["dg_kcal_mol"] == 1.0
    with pytest.raises(ValueError, match="missing|Missing"):
        estimate(tmp_path, [scalar_window(tmp_path, 0), scalar_window(tmp_path, 1, targets=())])


@pytest.mark.parametrize("target", ["0", "state 0", "state 0 (1)", "(1, 0)", "0.9999", "state 2", "", "nan"])
def test_invalid_target_never_guesses_from_position_or_falls_back_to_ti(tmp_path, target):
    columns = [("dH/dlambda = 0", 4.184), ("Delta H to 0", 0), (f"Delta H to {target}", 4.184)]
    first = write_window(tmp_path, 0, "state 0: fep-lambda = 0", columns)
    with pytest.raises(ValueError, match="state|target|lambda"):
        estimate(tmp_path, [first, scalar_window(tmp_path, 1)])


@pytest.mark.parametrize("index, state, value", [(2, 1, 1), (1, 2, 1), (1, 0, 1), (1, 1, 0), (1, 1, 0.5)])
def test_missing_duplicate_or_noncontiguous_sampled_state(tmp_path, index, state, value):
    last = write_window(tmp_path, index, f"state {state}: fep-lambda = {value}", [("Delta H to 0", -4.184)])
    with pytest.raises(ValueError, match="window|state|endpoint"):
        estimate(tmp_path, [scalar_window(tmp_path, 0), last])


@pytest.mark.parametrize(
    "subtitle, derivatives",
    [
        ("T = 310 (K)", []),
        ("state 0: fep-lambda = 0", [("dH/dlambda = 1", 4.184)]),
        ("state 0: state 1: fep-lambda = 0", []),
        ("state 0: (coul-lambda, vdw-lambda) = (0)", []),
        ("state 0", [("dH/dlambda coul-lambda = 0", 0), ("dH/dlambda coul-lambda = 0", 0)]),
    ],
)
def test_rejects_missing_ambiguous_or_contradictory_sample_labels(tmp_path, subtitle, derivatives):
    first = write_window(tmp_path, 0, subtitle, [*derivatives, ("Delta H to 1", 4.184)])
    with pytest.raises(ValueError, match="state|component"):
        estimate(tmp_path, [first, scalar_window(tmp_path, 1)])


@pytest.mark.parametrize("subtitle", ["T = 300 (K)", "T = nan (K)", "T = 310 (C)", "T = 300 (K) T = 310 (K)"])
def test_rejects_invalid_or_conflicting_declared_temperature(tmp_path, subtitle):
    with pytest.raises(ValueError, match="temperature"):
        estimate(tmp_path, [scalar_window(tmp_path, 0, subtitle=subtitle), scalar_window(tmp_path, 1)])


@pytest.mark.parametrize("unit", [None, "kcal/mol", "kJ/mol or kcal/mol", "kT", "J/mol"])
def test_missing_unsupported_or_mixed_units(tmp_path, unit):
    with pytest.raises(ValueError, match="unit"):
        estimate(tmp_path, [scalar_window(tmp_path, 0), scalar_window(tmp_path, 1, unit=unit)])


def test_conflicting_series_and_axis_units(tmp_path):
    first = write_window(tmp_path, 0, "state 0: fep-lambda = 0", [("Delta H to 1 (kcal/mol)", 1)])
    with pytest.raises(ValueError, match="unit"):
        estimate(tmp_path, [first, scalar_window(tmp_path, 1)])
