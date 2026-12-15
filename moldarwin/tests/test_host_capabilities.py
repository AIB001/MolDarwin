"""Test specialist discovery with local executables and no pillar dependencies."""

import json
import shlex
import shutil
from pathlib import Path

import pytest

from md_harness.host import capabilities
from md_harness.host.cli import main
from md_harness.host.profiles import find_repo_root


def _executable(folder: Path, name: str, code: str) -> None:
    path = folder / name
    path.write_text(f"#!/bin/sh\n{code}\n")
    path.chmod(0o755)


def test_query_uses_lead_and_preserves_native_reports(tmp_path, monkeypatch, capsys):
    root = find_repo_root()
    for folder in ("profiles", "skills"):
        shutil.copytree(root / folder, tmp_path / folder)
    lead = tmp_path / "profiles" / "lead-e2e.json"
    data = json.loads(lead.read_text())
    data["subagents"][0]["summary"] = "Example specialist."
    lead.write_text(json.dumps(data))
    monkeypatch.setenv("PATH", str(tmp_path))
    for name, args, schema in (
        ("molorigin", ["capabilities"], "md-molorigin-capabilities/1"),
        ("molcat", ["capabilities", "--json"], "molcat.capabilities/v1"),
        ("prism-runner", ["capabilities", "--json"], "md-prism-capabilities/1"),
    ):
        native = {"schema": schema, "extra": {"origin": name}}
        _executable(
            tmp_path,
            name,
            f'[ "$*" = "{shlex.join(args)}" ] || exit 2\necho {shlex.quote(json.dumps(native))}',
        )
    assert main(["capabilities", "--repo-root", str(tmp_path), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["profile"] == "lead-e2e" and result["all_available"]
    roles = result["roles"]
    assert set(roles) == {"molcat", "molorigin", "prism"}
    assert roles["molorigin"]["summary"] == "Example specialist."
    assert roles["molcat"]["skills"] == ["molcat-pillar", "molcat-cascade-design"]
    assert roles["prism"]["capabilities"]["extra"]["origin"] == "prism-runner"


def test_single_role_does_not_run_other_tools(tmp_path, monkeypatch, capsys):
    marker = tmp_path / "called"
    monkeypatch.setenv("PATH", str(tmp_path))
    _executable(tmp_path, "molcat", f": > {shlex.quote(str(marker))}")
    assert main(["--json", "capabilities", "--role", "prism"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert not result["all_available"] and list(result["roles"]) == ["prism"]
    prism = result["roles"]["prism"]
    assert not prism["available"] and prism["error"] == "command_not_found"
    assert prism["skills"] == ["prism-pillar"] and prism["summary"]
    assert "prism-runner" in prism["cli_tools"]
    assert prism["command"] == ["prism-runner", "capabilities", "--json"]
    assert not marker.exists()


@pytest.mark.parametrize(
    ("program", "reason"),
    [
        ("echo 'unstructured output'", "invalid_json"),
        ("echo '{}'", "unexpected_schema"),
        ("echo 'private details' >&2\nexit 1", "command_failed"),
        ("exec /bin/sleep 3", "timeout"),
        ("printf '%513s' x", "report_too_large"),
    ],
)
def test_probe_failure_is_local(tmp_path, monkeypatch, capsys, program, reason):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(capabilities, "MAX_REPORT_BYTES", 512)
    if reason == "timeout":
        monkeypatch.setattr(capabilities, "TIMEOUT_SECONDS", 0.5)
    _executable(tmp_path, "molcat", program)
    _executable(tmp_path, "molorigin", """echo '{"schema":"md-molorigin-capabilities/1"}'""")
    assert main(["capabilities", "--json"]) == 0
    output = capsys.readouterr()
    assert "private details" not in output.out + output.err
    result = json.loads(output.out)
    assert not result["all_available"]
    assert result["roles"]["molorigin"]["available"]
    cat = result["roles"]["molcat"]
    assert not cat["available"] and cat["capabilities"] is None
    assert cat["error"] == reason
