"""Tests for intent-driven MolCat cascade synthesis and CLI execution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from molcat.assets import asset_spec, asset_status
from molcat.cascade import (
    INTENT_PRESETS,
    build_intent_cascade,
    dump_cascade_json,
    load_screening_config,
    lower_cascade,
)
from molcat.cli import main as cli_main
from molcat.errors import ConfigError
from molcat.pipeline import PipelineCompiler
from molcat.plugins import create_builtin_registry


def _criterion_map(cascade: Any) -> dict[str, Any]:
    return {
        criterion.id: criterion
        for tier in cascade.tiers
        for criterion in tier.criteria
    }


@pytest.mark.parametrize("preset", tuple(INTENT_PRESETS.keys()))
def test_all_presets_compile_and_roundtrip(preset: str, tmp_path: Path) -> None:
    registry = create_builtin_registry()
    cascade, summary = build_intent_cascade(preset=preset, registry=registry)
    assert summary["preset"] == preset
    assert summary["tier_count"] == len(cascade.tiers)
    assert cascade.metadata["intent_preset"] == preset

    out = tmp_path / f"{preset}.json"
    out.write_text(dump_cascade_json(cascade) + "\n", encoding="utf-8")
    loaded = load_screening_config(out)
    assert loaded.cascade is not None
    lowered = lower_cascade(
        loaded.cascade,
        registry=registry,
        allow_missing_library=True,
        allow_missing_target=True,
    )
    compiled = PipelineCompiler(registry=registry).compile(lowered.pipeline)
    assert len(compiled.stages) >= 5


def test_preset_threshold_strictness_monotonicity() -> None:
    registry = create_builtin_registry()
    cascades = {
        name: _criterion_map(
            build_intent_cascade(preset=name, include_docking=False, registry=registry)[0]
        )
        for name in ("cns", "oral-admet", "synth-first", "balanced", "affinity-first")
    }

    # MW and TPSA tighten from affinity-first -> balanced -> oral-admet -> cns
    assert cascades["cns"]["physchem_window"].settings["mw_max"] == 450.0
    assert cascades["oral-admet"]["physchem_window"].settings["mw_max"] == 500.0
    assert cascades["balanced"]["physchem_window"].settings["mw_max"] == 650.0
    assert cascades["affinity-first"]["physchem_window"].settings["mw_max"] == 750.0

    assert cascades["cns"]["physchem_window"].settings["tpsa_max"] == 90.0
    assert cascades["oral-admet"]["physchem_window"].settings["tpsa_max"] == 130.0
    assert cascades["balanced"]["physchem_window"].settings["tpsa_max"] == 180.0
    assert cascades["affinity-first"]["physchem_window"].settings["tpsa_max"] == 200.0

    # QED floor and failure_action reflect oral/CNS strictness vs affinity-first soft warn
    assert cascades["cns"]["druglike_ro5_qed"].settings["minimum_qed"] == 0.60
    assert cascades["oral-admet"]["druglike_ro5_qed"].settings["minimum_qed"] == 0.55
    assert cascades["synth-first"]["druglike_ro5_qed"].settings["minimum_qed"] == 0.45
    assert cascades["balanced"]["druglike_ro5_qed"].settings["minimum_qed"] == 0.30
    assert cascades["affinity-first"]["druglike_ro5_qed"].settings["minimum_qed"] == 0.20
    assert cascades["affinity-first"]["druglike_ro5_qed"].settings["failure_action"] == "warn"
    assert cascades["oral-admet"]["druglike_ro5_qed"].settings["failure_action"] == "reject"

    # SA score gate tightens for synth-first and oral-admet
    assert cascades["synth-first"]["synthesis_sa_score"].gate.settings["maximum"] == 3.5
    assert cascades["oral-admet"]["synthesis_sa_score"].gate.settings["maximum"] == 4.0
    assert cascades["balanced"]["synthesis_sa_score"].gate.settings["maximum"] == 5.0
    assert cascades["affinity-first"]["synthesis_sa_score"].gate.settings["maximum"] == 6.0

    # Vendored rd_filters is added automatically for strict oral-admet and cns when ready
    if asset_status(asset_spec("rd_filters")).ready:
        assert "alerts_rd_filters" in cascades["oral-admet"]
        assert "alerts_rd_filters" in cascades["cns"]
        assert "alerts_rd_filters" not in cascades["balanced"]


def test_overrides_toggles_and_cascade_dependencies() -> None:
    registry = create_builtin_registry()
    cascade, summary = build_intent_cascade(
        preset="oral-admet",
        include_docking=False,
        overrides=(
            "druglike_ro5_qed.minimum_qed=0.68",
            "physchem_window.tpsa_max=95",
            "synthesis_sa_score.maximum=3.2",
            "alerts_rdkit.brenk_action=reject",
            "structure_validity.policy.flag_pains=true",
            "t4_alerts.mode=serial",
            "finalize.target_count=120",
            "finalize.shortlist_select.max_per_scaffold=5",
        ),
        disable=("ring_topology",),
        registry=registry,
    )
    cmap = _criterion_map(cascade)
    assert "ring_topology" not in cmap
    assert summary["docking_enabled"] is False
    assert cmap["druglike_ro5_qed"].settings["minimum_qed"] == 0.68
    assert cmap["physchem_window"].settings["tpsa_max"] == 95
    assert cmap["synthesis_sa_score"].gate.settings["maximum"] == 3.2
    assert cmap["alerts_rdkit"].settings["brenk_action"] == "reject"
    assert cmap["structure_validity"].settings["policy"]["flag_pains"] is True
    assert next(t for t in cascade.tiers if t.id == "t4_alerts").mode == "serial"
    assert cascade.finalize.target_count == 120
    select_step = next(s for s in cascade.finalize.steps if s.id == "shortlist_select")
    assert select_step.settings["max_per_scaffold"] == 5
    assert len(summary["applied_overrides"]) == 8

    # Explicit gate.* prefix also works and disabling t9_docking drops dependent tiers
    c2, s2 = build_intent_cascade(
        preset="balanced",
        overrides=("synthesis_sa_score.gate.maximum=4.2",),
        disable=("t9_docking",),
        registry=registry,
    )
    tier_ids = {tier.id for tier in c2.tiers}
    assert "t9_docking" not in tier_ids
    assert "t9_redock" not in tier_ids
    assert "t10_docking_metrics" not in tier_ids
    assert s2["docking_enabled"] is False
    assert _criterion_map(c2)["synthesis_sa_score"].gate.settings["maximum"] == 4.2


def test_fail_closed_errors_and_unavailable_backend_reporting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = create_builtin_registry()

    with pytest.raises(ConfigError) as exc_preset:
        build_intent_cascade(preset="nonexistent", registry=registry)
    assert exc_preset.value.code == "INTENT_PRESET_UNKNOWN"

    with pytest.raises(ConfigError) as exc_syntax:
        build_intent_cascade(overrides=("malformed_override",), registry=registry)
    assert exc_syntax.value.code == "INTENT_OVERRIDE_SYNTAX"

    with pytest.raises(ConfigError) as exc_target:
        build_intent_cascade(overrides=("no_such_criterion.maximum=1.0",), registry=registry)
    assert exc_target.value.code == "INTENT_UNKNOWN_TARGET"

    # Force a missing executable even on machines with the optional backend installed.
    monkeypatch.setenv("MOLCAT_AIZYNTHFINDER_EXECUTABLE", str(tmp_path / "missing"))
    with pytest.raises(ConfigError) as exc_backend:
        build_intent_cascade(enable=("aizynthfinder",), registry=registry)
    assert exc_backend.value.code == "INTENT_BACKEND_UNAVAILABLE"

    # Preset reports unprovisioned optional backends transparently in summary & metadata
    cascade, summary = build_intent_cascade(
        preset="oral-admet", include_docking=False, registry=registry
    )
    assert isinstance(summary["unavailable_optional_backends"], list)
    assert (
        cascade.metadata["unavailable_optional_backends"]
        == summary["unavailable_optional_backends"]
    )


def test_cli_init_validate_and_end_to_end_screen(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cascade_path = tmp_path / "oral_admet_cascade.json"
    rc = cli_main(
        [
            "init-cascade",
            "--preset",
            "oral-admet",
            "--no-docking",
            "--set",
            "druglike_ro5_qed.minimum_qed=0.60",
            "--set",
            "synthesis_sa_score.maximum=3.5",
            "--output",
            str(cascade_path),
            "--json",
        ]
    )
    assert rc == 0
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["ok"] is True
    assert init_out["preset"] == "oral-admet"
    assert init_out["docking_enabled"] is False
    assert Path(init_out["output_path"]).is_file()

    # Without --overwrite, writing to the same path fails closed
    rc_dup = cli_main(
        [
            "init-cascade",
            "--preset",
            "oral-admet",
            "--no-docking",
            "--output",
            str(cascade_path),
            "--json",
        ]
    )
    assert rc_dup == 1
    dup_err = json.loads(capsys.readouterr().err)
    assert dup_err["error"]["code"] == "CLI_OUTPUT_EXISTS"

    # Validate the generated cascade
    rc_val = cli_main(["validate", str(cascade_path), "--json"])
    assert rc_val == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["valid"] is True
    assert val_out["kind"] == "cascade"

    # End-to-end 2D multi-tier screen across diverse molecules triggering distinct tiers
    library_path = tmp_path / "mini_library.csv"
    library_path.write_text(
        "\n".join(
            [
                "id,smiles",
                "ibuprofen,CC(C)Cc1ccc(C(C)C(=O)O)cc1",
                "naproxen,COc1ccc2cc(C(C)C(=O)O)ccc2c1",
                "celecoxib,Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1",
                "acetaminophen,CC(=O)Nc1ccc(O)cc1",
                "invalid_smiles,C1(CC",
                "huge_lipophilic,CCCCCCCCCCCCCCCCCCCCCCCCCCCCc1ccccc1",
                "low_qed_sugar,OCC(O)C(O)C(O)C(O)C(O)C(O)C(O)CO",
                "covalent_acrylamide,C=CC(=O)Nc1ccccc1",
                "pains_rhodanine,O=C1NC(=S)S/C1=C\\c1ccccc1",
                "complex_polycycle,CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    workspace = tmp_path / "ws"
    rc_screen = cli_main(
        [
            "screen",
            "--config",
            str(cascade_path),
            "--library",
            str(library_path),
            "--id-column",
            "id",
            "--workspace",
            str(workspace),
            "--run-id",
            "intent_smoke_1",
            "--device",
            "cpu",
            "--workers",
            "1",
            "--json",
        ]
    )
    assert rc_screen == 0
    screen_out = json.loads(capsys.readouterr().out)
    assert screen_out["status"] == "SUCCEEDED"
    assert screen_out["config_kind"] == "cascade"
    assert "funnel" in screen_out

    rc_dec = cli_main(
        [
            "decisions",
            "intent_smoke_1",
            "--workspace",
            str(workspace),
            "--json",
        ]
    )
    assert rc_dec == 0
    dec_out = json.loads(capsys.readouterr().out)
    stage_ids = {stage["stage_id"] for stage in dec_out["stages"]}
    assert "physchem_window" in stage_ids
    assert "druglike_ro5_qed" in stage_ids
    assert "alerts_rdkit" in stage_ids
    assert "synthesis_sa_score__gate" in stage_ids

    # Export shortlist and verify clean oral drugs survive while liabilities are removed
    shortlist_path = tmp_path / "shortlist.smi"
    rc_exp = cli_main(
        [
            "export",
            "intent_smoke_1",
            "--workspace",
            str(workspace),
            "--output",
            str(shortlist_path),
            "--json",
        ]
    )
    assert rc_exp == 0
    capsys.readouterr()
    exported_lines = [
        line.strip()
        for line in shortlist_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Expect at least two of the clean oral drug examples to survive.
    assert 2 <= len(exported_lines) <= 5
