"""Synthetic protocol-to-MDP checks. No GROMACS installation or simulation required."""

import json
import re

import pytest
import yaml

from prism.builder import core as builder_core
from prism.fep.gromacs.mdp_templates import _generate_lambda_schedule, validate_fep_mdps, write_fep_mdps
from prism.fep.modeling.core import FEPScaffoldBuilder
from prism.utils.mdp import parse_mdp_file


def _states(mdp):
    return list(zip(*(map(float, mdp[f"{key}-lambdas"].split()) for key in ("coul", "vdw", "bonded", "mass"))))


@pytest.mark.parametrize("n", [2, 3, 11, 32])
def test_decoupled_writer_reaches_b_once_without_repeating_boundary(tmp_path, n):
    write_fep_mdps(tmp_path, lambda_windows=n, soft_core_alpha=0.4, soft_core_sigma=0.42)
    states = _states(parse_mdp_file(tmp_path / "prod_00.mdp"))
    assert len(set(states)) == len(states) == n
    assert states[0] == (0,) * 4 and states[-1] == (1,) * 4
    assert states.count((1, 0, 1, 1)) == int(n > 2)
    for left, right in zip(states, states[1:]):
        assert all(a <= b for a, b in zip(left, right))
    for prefix in ("em_short", "npt_short", "prod"):
        for i in range(n):
            mdp = parse_mdp_file(tmp_path / f"{prefix}_{i:02d}.mdp")
            assert int(mdp["init-lambda-state"]) == i
            assert _states(mdp) == states
            assert (float(mdp["sc-alpha"]), float(mdp["sc-sigma"])) == (0.4, 0.42)


@pytest.mark.parametrize("wrapped", [False, True])
def test_builder_yaml_reaches_every_leg_repeat_and_stage(tmp_path, monkeypatch, wrapped):
    monkeypatch.setattr(builder_core, "GromacsEnvironment", lambda: None)
    monkeypatch.setattr(builder_core, "SystemBuilder", lambda *args, **kwargs: None)
    monkeypatch.setattr(builder_core.PRISMBuilder, "_print_initialization_info", lambda self: None)
    general = tmp_path / "general.yaml"
    general.write_text("simulation: {temperature: 295, dt: 0.002}\nfep: {soft_core_alpha: 0.6}\n")
    fep_file = tmp_path / "fep.yaml"
    values = {
        "lambda": {
            "strategy": "custom",
            "custom_coul_lambdas": [0, 0.004, 0.004, 1],
            "custom_vdw_lambdas": [0, 0, 0.6, 1],
            "custom_bonded_lambdas": [0, 0.1, 0.2, 1],
            "custom_mass_lambdas": [0, 0, 0.3, 1],
        },
        "soft_core": {"alpha": 0.4, "sigma": 0.42, "power": 2, "coul": False},
        "simulation": {
            "temperature": 300, "production_time_ns": 5,
            "equilibration_nvt_time_ps": 6, "equilibration_npt_time_ps": 8, "per_window_npt_time_ps": 2,
        },
        "output": {"nstdhdl": 40, "calc_lambda_neighbors": -1},
        "execution": {"mode": "repex"},
        "replicas": 2,
    }
    fep_file.write_text(yaml.safe_dump({"fep": values} if wrapped else values))
    builder = builder_core.PRISMBuilder(
        "test.pdb", "test.sdf", tmp_path / "builder", fep_mode=True, config_path=general, fep_config=fep_file,
    )
    assert builder.config["lambda"] == values["lambda"]
    assert builder.config["soft_core"] == values["soft_core"]
    assert builder.config["execution"]["mode"] == "repex"
    scaffold = FEPScaffoldBuilder(
        tmp_path / "scaffold", config=builder.config, lambda_strategy=builder.lambda_strategy,
        lambda_distribution=builder.lambda_distribution, lambda_windows=builder.lambda_windows,
    )
    assert scaffold.lambda_windows == 4
    layout = scaffold._prepare_layout()
    (layout.hybrid_dir / "hybrid.itp").write_text("[ atoms ]\n1 X 1 HYB X\n")
    gro = "Test\n1\n    1HYB      X    1   0.000   0.000   0.000\n   1.0 1.0 1.0\n"
    (layout.hybrid_dir / "hybrid.gro").write_text(gro)

    def fake_copy(source, destination, leg):
        (destination / "input" / "conf.gro").write_text(gro)

    monkeypatch.setattr(scaffold.leg_writer, "copy_prism_system_to_leg", fake_copy)
    scaffold._write_bound_leg_from_prism(layout, tmp_path)
    scaffold._write_unbound_leg_from_prism(layout, tmp_path)
    scaffold._replicate_repeat_layout(layout)
    scaffold._validate_scaffold_consistency(layout)
    scaffold._write_manifest(layout, tmp_path / "test.pdb", layout.hybrid_dir)
    manifest = json.loads((layout.root / "fep_scaffold.json").read_text())
    assert manifest["lambda_windows"] == 4 and manifest["lambda_strategy"] == "custom"
    for leg in ("bound", "unbound"):
        for repeat in ("repeat1", "repeat2"):
            directory = layout.root / leg / repeat / "mdps"
            assert json.loads((directory / "lambda_schedule.json").read_text()) == manifest["protocol"]
            for stage, steps in (("nvt", 3000), ("npt", 4000)):
                mdp = parse_mdp_file(directory / f"{stage}.mdp")
                assert float(mdp["ref_t"]) == float(mdp["gen_temp"]) == 300
                assert int(mdp["nsteps"]) == steps
            for stage in ("em_short", "npt_short", "prod"):
                mdp = parse_mdp_file(directory / f"{stage}_02.mdp")
                assert _states(mdp) == [(0,) * 4, (0.004, 0, 0.1, 0), (0.004, 0.6, 0.2, 0.3), (1,) * 4]
                assert [mdp[f"sc-{k}"] for k in ("alpha", "sigma", "power", "coul")] == ["0.4", "0.42", "2", "no"]
                assert mdp["calc-lambda-neighbors"] == "-1" and mdp["nstdhdl"] == "40"
                if stage == "prod":
                    assert float(mdp["ref-t"]) == 300 and int(mdp["nsteps"]) == 2_500_000
                elif stage == "npt_short":
                    assert float(mdp["ref_t"]) == 300 and int(mdp["nsteps"]) == 2000


def test_writer_preserves_explicit_defaults_and_nested_stage_sizes(tmp_path):
    config = {"fep": {
        "soft_core_alpha": 0.8, "soft_core_sigma": 0.6,
        "lambda": {"coul_windows": 3, "vdw_windows": 2, "distribution": "linear"},
    }}
    write_fep_mdps(tmp_path, config=config, soft_core_alpha=0.5, soft_core_sigma=0.3)
    mdp = parse_mdp_file(tmp_path / "prod_00.mdp")
    assert mdp["sc-alpha"] == "0.5" and mdp["sc-sigma"] == "0.3"
    assert _states(mdp) == [(0,) * 4, (0.5, 0, 0.5, 0.5), (1, 0, 1, 1), (1, 0.5, 1, 1), (1,) * 4]


@pytest.mark.parametrize("strategy", ["coupled", "decoupled"])
def test_quadratic_precision_survives_formatting(strategy):
    data = _generate_lambda_schedule(strategy, "quadratic", quadratic_exponent=3, total_windows=64)
    states = _states({key.replace("_", "-"): value for key, value in data.items()})
    assert len(set(states)) == 64
    assert 0 < states[1][0] < 0.005


@pytest.mark.parametrize("config", [
    {"lambda": {"windows": 1}},
    {"lambda": {"strategy": "unknown"}},
    {"lambda": {"windows": 11, "coul_windows": 2, "vdw_windows": 3}},
    {"lambda": {"distribution": "quadratic", "quadratic_exponent": float("nan")}},
    {"fep": {"lambda": "invalid"}},
    {"fep": {"soft_core": {"sigma": 0}}},
    {"soft_core": {"alpha": float("inf")}},
    {"soft_core": {"power": 3}},
    {"soft_core": {"coul": "maybe"}},
    {"output": {"calc_lambda_neighbors": 0}},
    {"output": {"nstdhdl": 0}},
    {"simulation": {"temperature": -1}},
    {"simulation": {"production_time_ns": 0}},
    {"simulation": {"dt": 0}},
])
def test_unsupported_protocol_fails_before_writing(tmp_path, config):
    with pytest.raises(ValueError):
        write_fep_mdps(tmp_path, config=config)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("overrides", [
    {"custom_vdw_lambdas": [0, 1]},
    {"custom_vdw_lambdas": [0, 0.1, 0.5]},
    {"custom_coul_lambdas": [0, 0, 1]},
    {"custom_coul_lambdas": [0, float("nan"), 1]},
    {"custom_vdw_lambdas": [0, -0.1, 1]},
    {"custom_mass_lambdas": [0.1, 0.2, 1]},
    {"custom_bonded_lambdas": [0, 0.7, 0.4, 1], "custom_coul_lambdas": [0, 0.2, 0.4, 1],
     "custom_vdw_lambdas": [0, 0, 0.3, 1]},
    {"windows": 7},
])
def test_invalid_custom_states_rejected(tmp_path, overrides):
    params = {"strategy": "custom", "custom_coul_lambdas": [0, 0.2, 1], "custom_vdw_lambdas": [0, 0, 1], **overrides}
    with pytest.raises(ValueError):
        write_fep_mdps(tmp_path, config={"lambda": params})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("stage,key,value", [
    ("em", "nsteps", "100"),
    ("nvt", "gen_temp", "301"),
    ("npt", "dt", "0.004"),
    ("em_short_00", "sc-sigma", "0.7"),
    ("npt_short_01", "mass-lambdas", "0 0"),
    ("prod_00", "ref-t", "315"),
    ("prod_01", "init-lambda-state", "0"),
    ("prod_01", "nsteps", "10"),
    ("prod_01", "calc-lambda-neighbors", "0"),
])
def test_detects_changed_mdp_after_generation(tmp_path, stage, key, value):
    write_fep_mdps(tmp_path, lambda_windows=2)
    protocol = json.loads((tmp_path / "lambda_schedule.json").read_text())
    path = tmp_path / f"{stage}.mdp"
    path.write_text(re.sub(rf"(?m)^{key}\s*=.*", f"{key} = {value}", path.read_text()))
    with pytest.raises(ValueError, match=stage):
        validate_fep_mdps(tmp_path, protocol)


def test_rejects_extra_missing_and_duplicate_settings(tmp_path):
    write_fep_mdps(tmp_path, lambda_windows=2)
    protocol = json.loads((tmp_path / "lambda_schedule.json").read_text())
    prod = tmp_path / "prod_01.mdp"
    stale = tmp_path / "prod_02.mdp"
    stale.write_text(prod.read_text())
    with pytest.raises(ValueError, match="prod_02"):
        validate_fep_mdps(tmp_path, protocol)
    stale.unlink()
    prod.write_text(prod.read_text() + "ref_t = 310\n")
    with pytest.raises(ValueError, match="ref-t"):
        validate_fep_mdps(tmp_path, protocol)
    prod.unlink()
    with pytest.raises(ValueError, match="prod_01"):
        validate_fep_mdps(tmp_path, protocol)
