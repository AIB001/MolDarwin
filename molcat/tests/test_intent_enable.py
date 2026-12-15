"""Configuration-only checks for explicit catalogue module requests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from molcat.cascade import (
    build_intent_cascade,
    defaults,
    load_screening_config,
    lower_cascade,
)
from molcat.cli import main as cli_main
from molcat.errors import ConfigError


def test_cli_adds_routes_once_with_settings_and_native_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # preflight tests the existence of these paths. No engine should execute.
    config = tmp_path / "config.yaml"
    config.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "policy.json"
    result = cli_main(
        [
            "init-cascade",
            "--preset",
            "synth-first",
            "--no-docking",
            "--enable",
            "aizynthfinder",
            "--enable",
            "retrosynthesis_routes",
            "--set",
            f"aizynthfinder.executable={sys.executable}",
            "--set",
            f"retrosynthesis_routes.config_path={config}",
            "--set",
            "retrosynthesis_routes.gate.maximum=7",
            "--set",
            'aizynthfinder.stocks=["fixture"]',
            "--output",
            str(output),
            "--json",
        ]
    )
    assert result == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["intent_enabled"] == ["retrosynthesis_routes"]
    assert "retrosynthesis_routes" not in {
        item["id"] for item in summary["unavailable_optional_backends"]
    }
    cascade = load_screening_config(output).cascade
    assert cascade is not None
    assert cascade.metadata["intent_enabled"] == summary["intent_enabled"]
    assert cascade.tiers[-1].id == "t13_retrosynthesis"
    (route,) = cascade.tiers[-1].criteria
    assert route.criterion == "retrosynthesis_routes"
    assert route.backend == "synthesis.aizynthfinder@0.2.0"
    assert route.settings["config_path"] == str(config)
    assert route.settings["stocks"] == ["fixture"]
    assert route.gate is not None
    assert route.gate.settings["maximum"] == 7
    assert route.gate.settings["expected_direction"] == "HIGHER_HARDER"
    lowered = lower_cascade(cascade, allow_missing_library=True)
    assert [o.role for o in lowered.origins if o.criterion_id == route.id] == [
        "criterion",
        "threshold",
    ]


def test_catalogue_option_without_intent_alias_and_unambiguous_plugin_ref(
    tmp_path: Path,
) -> None:
    reference = tmp_path / "references.csv"
    reference.write_text("id,smiles\n", encoding="utf-8")
    cascade, summary = build_intent_cascade(
        include_docking=False,
        enable=(
            "rdkit_reference_similarity",
            "reference_similarity",
            "applicability.rdkit_reference_similarity@0.1.0",
            "rdkit_sa_score",
            "synthesis_sa_score",
        ),
        overrides=(f"rdkit_reference_similarity.reference_path={reference}",),
    )
    assert summary["intent_enabled"] == ["reference_similarity", "synthesis_sa_score"]
    active = [c for t in cascade.tiers for c in t.criteria]
    assert [c.id for c in active].count("synthesis_sa_score") == 1
    (added,) = [c for c in active if c.id == "reference_similarity"]
    assert added.settings["reference_path"] == str(reference)
    assert added.gate is None

    reference.unlink()
    with pytest.raises(ConfigError, match="reference") as error:
        build_intent_cascade(
            include_docking=False,
            enable=("reference_similarity",),
            overrides=(f"reference_similarity.reference_path={reference}",),
        )
    assert error.value.code == "INTENT_BACKEND_UNAVAILABLE"


@pytest.mark.skipif(sys.platform != "linux", reason="OpenADMET is Linux-only")
def test_openadmet_added_before_preset_and_override_with_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Force the preset to start without OpenADMET, even on a provisioned host.
    monkeypatch.setattr(defaults, "_openadmet_paths_resolve", lambda registry: False)
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.pth").touch()
    paths = (f"openadmet.executable={sys.executable}", f"openadmet.model_dir={model}")

    with pytest.raises(ConfigError, match=r"model\.json") as error:
        build_intent_cascade(
            preset="oral-admet", include_docking=False, enable=("openadmet",), overrides=paths
        )
    assert error.value.code == "INTENT_BACKEND_UNAVAILABLE"

    (model / "model.json").touch()
    for extra, expected in [((), 6.0), (("openadmet.maximum=5.8",), 5.8)]:
        cascade, summary = build_intent_cascade(
            preset="oral-admet",
            include_docking=False,
            enable=("openadmet", "admet_herg_openadmet"),
            overrides=(*paths, *extra),
        )
        tier = next(t for t in cascade.tiers if t.id == "t6_admet")
        assert tier.mode == ("any" if len(tier.criteria) > 1 else "all")
        (added,) = [c for c in tier.criteria if c.id == "admet_herg_openadmet"]
        assert added.gate is not None
        assert added.gate.settings["maximum"] == expected
        assert summary["intent_enabled"] == ["admet_herg_openadmet"]

    if len(tier.criteria) > 1:
        with pytest.raises(ConfigError, match="unrelated ADMET endpoints"):
            build_intent_cascade(
                preset="oral-admet",
                include_docking=False,
                enable=("openadmet",),
                overrides=(*paths, "admet_herg_ai.gate.endpoint_id=aqueous_solubility"),
            )


@pytest.mark.parametrize(
    ("name", "disabled", "code"),
    [
        ("not_in_catalogue", (), "INTENT_UNKNOWN_TARGET"),
        ("rascore", (), "INTENT_BACKEND_UNAVAILABLE"),
        ("chemistry.medchem_rules@0.1.0", (), "INTENT_ENABLE_AMBIGUOUS"),
        ("rdkit_sa_score", ("t5_synthesis",), "INTENT_ENABLE_CONFLICT"),
        ("rdkit_etkdgv3", (), "INTENT_ENABLE_CONFLICT"),
        ("docking_score", (), "INTENT_ENABLE_CONFLICT"),
    ],
)
def test_enable_rejects_invalid_or_conflicting_requests(
    name: str, disabled: tuple[str, ...], code: str
) -> None:
    with pytest.raises(ConfigError) as error:
        build_intent_cascade(include_docking=False, enable=(name,), disable=disabled)
    assert error.value.code == code


def test_repeated_aliases_keep_existing_policy_and_record_disabled_ids() -> None:
    cascade, summary = build_intent_cascade(
        preset="oral-admet",
        enable=("druglike_ro5_qed", "rdkit_drug_likeness"),
        disable=("ring_topology",),
        include_docking=False,
    )
    assert summary["intent_enabled"] == ["druglike_ro5_qed"]
    assert summary["intent_disabled"] == ["ring_topology"]
    (qed,) = [c for t in cascade.tiers for c in t.criteria if c.id == "druglike_ro5_qed"]
    assert qed.settings["minimum_qed"] == 0.55


def test_optional_lilly_without_command_is_reported_but_explicit_request_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A metadata-only package can be discovered by the native availability
    # probe, but provides no binaries. No package is imported or installed.
    from molcat.cascade import availability

    (tmp_path / "medchem.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    availability.is_importable.cache_clear()
    try:
        cascade, summary = build_intent_cascade(include_docking=False)
        assert all(c.id != "alerts_lilly_demerits" for t in cascade.tiers for c in t.criteria)
        assert any(
            item["id"] == "alerts_lilly_demerits"
            for item in summary["unavailable_optional_backends"]
        )
        with pytest.raises(ConfigError) as error:
            build_intent_cascade(include_docking=False, enable=("lilly_medchem",))
        assert error.value.code == "INTENT_BACKEND_UNAVAILABLE"

        # Same registered adapter, distinct questions. Never let the oral
        # consensus criterion satisfy an explicit ADMET rules request.
        cascade, summary = build_intent_cascade(
            include_docking=False, enable=("medchem_admet_rules",)
        )
        assert summary["intent_enabled"] == ["admet_rules"]
        rules = [c for t in cascade.tiers for c in t.criteria if "medchem_rules@" in c.backend]
        assert [c.id for c in rules] == ["druglike_oral_consensus", "admet_rules"]
        assert rules[-1].settings["rules"] == "rule_of_egan"
        rule_tier = next(t for t in cascade.tiers if t.id == "t6_admet_rules")
        assert rule_tier.mode == "all"
        assert [c.id for c in rule_tier.criteria] == ["admet_rules"]
    finally:
        availability.is_importable.cache_clear()


@pytest.mark.parametrize("name", ["custom_model", "chemprop_checkpoint"])
def test_explicit_project_models_verify_manifest_bytes_and_gate_without_loading(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from molcat.cascade import availability
    from molcat.plugins.builtin import chemprop_model, custom_model

    # Only package discovery is needed for authoring. The payload is inert and
    # the module placeholders fail loudly if planning tries to run inference.
    for module in ("chemprop", "torch", "onnxruntime"):
        (tmp_path / f"{module}.py").write_text("raise AssertionError\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    availability.is_importable.cache_clear()
    try:
        is_onnx = name == "custom_model"
        bundle = tmp_path / "bundle"
        bundle.mkdir()
        args: tuple[str, ...] = (f"{name}.bundle_dir={bundle}", f"{name}.maximum=1")
        if not is_onnx:
            args += (f"{name}.allow_unsafe_model_deserialization=true",)

        def configure(digest: str, endpoint: str = "fixture") -> str:
            cascade, _ = build_intent_cascade(
                include_docking=False,
                enable=(name,),
                overrides=(
                    *args,
                    f"{name}.expected_bundle_sha256={digest}",
                    f"{name}.gate.endpoint_id={endpoint}",
                ),
            )
            (tier,) = [t for t in cascade.tiers if any(c.id == name for c in t.criteria)]
            assert tier.mode == ("serial" if is_onnx else "all")
            assert len(tier.criteria) == 1
            return tier.id

        with pytest.raises(ConfigError, match="bundle has no"):
            configure("a" * 64)

        payload = b"static metadata test"
        model = bundle / ("fixture.onnx" if is_onnx else "fixture.pt")
        model.write_bytes(payload)
        manifest = {
            "model_name": "fixture",
            "endpoint_id": "fixture",
            "task": "regression",
            "model": {
                "file": model.name,
                "sha256": hashlib.sha256(payload).hexdigest(),
                **({"n_features": 32} if is_onnx else {}),
            },
        }
        if is_onnx:
            manifest["representation"] = {"blocks": [{"kind": "morgan", "n_bits": 32}]}
        adapter = custom_model if is_onnx else chemprop_model
        (bundle / adapter.MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")
        inspect = (
            custom_model.inspect_model_bundle if is_onnx else chemprop_model.inspect_chemprop_bundle
        )
        digest = inspect(bundle)["bundle_sha256"]
        with pytest.raises(ConfigError, match="expected_bundle_sha256"):
            configure("a" * 64)
        with pytest.raises(ConfigError, match="endpoint_id"):
            configure(digest, endpoint="wrong")
        assert configure(digest) == ("t6_custom" if is_onnx else "t6_project_prediction")
        model.write_bytes(b"changed")
        with pytest.raises(ConfigError, match="sha256 pinned"):
            configure(digest)
    finally:
        availability.is_importable.cache_clear()


def test_enable_order_is_stable_across_shared_and_new_tiers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from molcat.cascade import availability

    (tmp_path / "FPSim2.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    availability.is_importable.cache_clear()
    try:
        config = tmp_path / "config.yaml"
        config.write_text("{}\n", encoding="utf-8")
        reference = tmp_path / "reference.csv"
        reference.write_text("id,smiles\n", encoding="utf-8")
        modules = ("aizynthfinder", "fpsim2", "rdkit_reference_similarity")
        overrides = (
            f"aizynthfinder.executable={sys.executable}",
            f"aizynthfinder.config_path={config}",
            f"rdkit_reference_similarity.reference_path={reference}",
            f"fpsim2.reference_path={reference}",
        )
        first, _ = build_intent_cascade(enable=modules, overrides=overrides, include_docking=False)
        second, _ = build_intent_cascade(
            enable=modules[::-1], overrides=overrides, include_docking=False
        )
        assert first == second
    finally:
        availability.is_importable.cache_clear()


def test_copyleft_opt_in_is_local_to_this_invocation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A stand-in executable is only inspected by the path probe.
    args = [
        "init-cascade",
        "--enable",
        "gnina",
        "--set",
        f"gnina.executable={sys.executable}",
        "--json",
    ]
    assert cli_main(args) == 1
    assert "--allow-copyleft" in json.loads(capsys.readouterr().err)["error"]["message"]
    assert cli_main([*args, "--allow-copyleft"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["intent_enabled"] == ["docking_cnn_rescore"]
    assert "allow_copyleft" not in json.dumps(data["cascade"])
    assert cli_main(args) == 1
    assert "INTENT_BACKEND_UNAVAILABLE" in capsys.readouterr().err
