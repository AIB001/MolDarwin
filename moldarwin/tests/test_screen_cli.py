"""Argument validation for the offline screen commands."""

import json
from unittest.mock import Mock

import pytest

from md_harness.rsi import cli, screen


@pytest.mark.parametrize(
    "flag, value, hint",
    [
        ("--panel-sha256", "a" * 63, "64"),
        ("--panel-sha256", "A" * 64, "lowercase"),
        ("--trace-sha256", "g" * 64, "hex"),
        ("--trace-sha256", "b" * 64 + "\n", "64"),
        ("--task-id", "", "blank"),
        ("--task-id", " \t ", "blank"),
    ],
)
def test_grade_rejects_invalid_arguments_before_reading_inputs(
    tmp_path, capsys, monkeypatch, flag, value, hint
):
    grade = Mock()
    monkeypatch.setattr(screen, "grade_screen", grade)
    options = {
        "--panel": str(tmp_path / "panel.json"),
        "--panel-sha256": "a" * 64,
        "--screen-dir": str(tmp_path / "frozen"),
        "--trace-sha256": "b" * 64,
        "--task-id": "review",
        "--output-dir": str(tmp_path / "out"),
    }
    options[flag] = value
    args = [arg for pair in options.items() for arg in pair]
    assert cli.main(["grade-screen", *args, "--json"]) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    result = json.loads(captured.out)
    assert result["ok"] is False
    assert flag in result["error"] and hint in result["error"]
    grade.assert_not_called()
    assert not (tmp_path / "out").exists()


def _prepare_args(root, *manifests):
    args = ["prepare-screen", "--lab", str(root / "lab.csv"), "--output-dir", str(root / "out")]
    for manifest in manifests:
        args.extend(["--generation-manifest", str(manifest)])
    return args


@pytest.mark.parametrize("alias", ["manifest.json", "run", "link.json", "hardlink.json", "missing"])
def test_prepare_rejects_duplicate_manifest_references(tmp_path, capsys, monkeypatch, alias):
    prepare = Mock()
    monkeypatch.setattr(screen, "prepare_screen", prepare)
    run = tmp_path / "run"
    run.mkdir()
    manifest = run / "manifest.json"
    if alias != "missing":
        manifest.touch()
    duplicate = run if alias == "run" else run / alias
    if alias == "link.json":
        duplicate.symlink_to(manifest)
    elif alias == "hardlink.json":
        duplicate.hardlink_to(manifest)
    elif alias == "missing":
        duplicate = manifest
    assert cli.main(_prepare_args(tmp_path, manifest, duplicate)) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "duplicate" in captured.err.lower() and "--generation-manifest" in captured.err
    assert str(duplicate) in captured.err and "Traceback" not in captured.err
    prepare.assert_not_called()
    assert not (tmp_path / "out").exists()


def test_prepare_reports_unresolvable_manifest(tmp_path, capsys):
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    assert cli.main(["--json", *_prepare_args(tmp_path, loop)]) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    result = json.loads(captured.out)
    assert result["ok"] is False
    assert "--generation-manifest" in result["error"] and str(loop) in result["error"]


def test_prepare_forwards_distinct_manifests_in_order(tmp_path, monkeypatch):
    manifests = [tmp_path / name / "manifest.json" for name in ("second", "first")]
    prepare = Mock(return_value={"parent_count": 1, "panel_sha256": "a" * 64})
    monkeypatch.setattr(screen, "prepare_screen", prepare)
    assert cli.main(_prepare_args(tmp_path, *manifests)) == 0
    assert prepare.call_args.kwargs["manifests"] == manifests


@pytest.mark.parametrize("value", ["0", "-1", "101"])
def test_prepare_rejects_invalid_recall_threshold(tmp_path, capsys, value):
    args = _prepare_args(tmp_path, tmp_path / "run")
    assert cli.main([*args, "--min-lab-recall-percent", value, "--json"]) == 1
    assert "--min-lab-recall-percent" in json.loads(capsys.readouterr().out)["error"]
    assert not (tmp_path / "out").exists()


def test_prepare_invalid_seed_is_a_usage_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main([*_prepare_args(tmp_path, tmp_path / "run"), "--seed", "bad"])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "--seed" in message and "Traceback" not in message
