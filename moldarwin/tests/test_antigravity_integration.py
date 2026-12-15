"""End-to-end tests for MolDarwin <-> Antigravity tri-host integration and plugin export."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from md_harness.dispatch.subagent_runner import SubagentRunner, SubagentTask, validate_receipt
from md_harness.guards.cli import build_hooks_manifest
from md_harness.guards.cli import main as guard_cli_main
from md_harness.host import (
    export_antigravity_plugin,
    install_profile,
    parse_skill_frontmatter,
    run_doctor,
)
from md_harness.host.cli import main as host_cli_main
from md_harness.host.installer import (
    ANTIGRAVITY_PLUGIN_ALLOWED_FIELDS,
    MAX_ENTRY_DOC_LINES,
    verify_target_install,
)

FLAT_2D_SDF = """\
flat_mol
  MDTest  2D

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.2500    1.2990    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  2  3  1  0
M  END
$$$$
"""


def test_antigravity_pre_tool_wire_format_and_camelcase_payloads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    flat_sdf = tmp_path / "flat_ligand.sdf"
    flat_sdf.write_text(FLAT_2D_SDF, encoding="utf-8")

    # 1. MD/FEP command with flat 2D SDF via Antigravity run_command toolCall -> deny
    bad_md_payload = tmp_path / "pre_bad_md.json"
    bad_md_payload.write_text(
        json.dumps(
            {
                "conversationId": "conv-agy-001",
                "workspacePaths": [str(tmp_path)],
                "hookEventName": "PreToolUse",
                "toolCall": {
                    "id": "toolu_01",
                    "name": "run_command",
                    "args": {"CommandLine": f"prism -pf rec.pdb -lf {flat_sdf} -o out_dir"},
                },
            }
        ),
        encoding="utf-8",
    )
    rc = guard_cli_main(["pre-tool", "--wire-format", "antigravity", "--input", str(bad_md_payload)])
    assert rc == 0
    out_md = json.loads(capsys.readouterr().out)
    assert out_md["decision"] == "deny"
    assert "FLAT_2D_SDF_FOR_MD_FEP" in out_md["reason"]

    # 2. Antigravity read_file PascalCase Path targeting /opt/md_harness -> deny
    bad_read_payload = tmp_path / "pre_bad_read.json"
    bad_read_payload.write_text(
        json.dumps(
            {
                "conversationId": "conv-agy-001",
                "workspacePaths": [str(tmp_path)],
                "hookEventName": "PreToolUse",
                "toolCall": {
                    "id": "toolu_02",
                    "name": "read_file",
                    "args": {"Path": "/opt/md_harness/src/md_harness/guards/preflight.py"},
                },
            }
        ),
        encoding="utf-8",
    )
    rc = guard_cli_main(["pre-tool", "--wire-format", "antigravity", "--input", str(bad_read_payload)])
    assert rc == 0
    out_read = json.loads(capsys.readouterr().out)
    assert out_read["decision"] == "deny"
    assert "HARNESS_SOURCE_INSPECTION_BLOCKED" in out_read["reason"]

    # 3. Clean command -> allow
    ok_payload = tmp_path / "pre_ok.json"
    ok_payload.write_text(
        json.dumps(
            {
                "conversationId": "conv-agy-001",
                "workspacePaths": [str(tmp_path)],
                "hookEventName": "PreToolUse",
                "toolCall": {
                    "id": "toolu_03",
                    "name": "run_command",
                    "args": {"CommandLine": "md-harness doctor --json"},
                },
            }
        ),
        encoding="utf-8",
    )
    rc = guard_cli_main(["pre-tool", "--wire-format", "antigravity", "--input", str(ok_payload)])
    assert rc == 0
    assert json.loads(capsys.readouterr().out) == {"decision": "allow"}

    # 4. Malformed JSON fails open with {"decision": "allow"} and exit code 0
    corrupt_payload = tmp_path / "corrupt.json"
    corrupt_payload.write_text("{not-valid-json", encoding="utf-8")
    rc = guard_cli_main(["pre-tool", "--wire-format", "antigravity", "--input", str(corrupt_payload)])
    assert rc == 0
    assert json.loads(capsys.readouterr().out) == {"decision": "allow"}


def test_antigravity_stop_continue_decision_and_termination_reasons(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "stop_state"

    # 0. Non-MolDarwin plain workspace with no deliverables / .md_harness -> immediate allow
    plain_payload = tmp_path / "stop_plain.json"
    plain_payload.write_text(
        json.dumps(
            {
                "conversationId": "conv-plain",
                "workspacePaths": [str(ws)],
                "hookEventName": "Stop",
                "terminationReason": "NO_TOOL_CALL",
            }
        ),
        encoding="utf-8",
    )
    rc = guard_cli_main(
        [
            "stop",
            "--wire-format",
            "antigravity",
            "--evidence-first",
            "--state-dir",
            str(state_dir),
            "--input",
            str(plain_payload),
        ]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out) == {"decision": "allow"}

    # 1. USER_CANCELED bypasses Stop Gate without consuming block budget
    canceled_payload = tmp_path / "stop_canceled.json"
    canceled_payload.write_text(
        json.dumps(
            {
                "conversationId": "conv-gated",
                "workspacePaths": [str(ws)],
                "hookEventName": "Stop",
                "terminationReason": "USER_CANCELED",
            }
        ),
        encoding="utf-8",
    )
    rc = guard_cli_main(
        [
            "stop",
            "--wire-format",
            "antigravity",
            "--deliverable",
            "final_candidate.sdf",
            "--max-blocks",
            "2",
            "--state-dir",
            str(state_dir),
            "--input",
            str(canceled_payload),
        ]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out) == {"decision": "allow"}

    # 2. Normal NO_TOOL_CALL with missing deliverable emits {"decision": "continue"} up to max_blocks=2
    normal_payload = tmp_path / "stop_normal.json"
    normal_payload.write_text(
        json.dumps(
            {
                "conversationId": "conv-gated",
                "workspacePaths": [str(ws)],
                "hookEventName": "Stop",
                "terminationReason": "NO_TOOL_CALL",
            }
        ),
        encoding="utf-8",
    )
    for attempt in (1, 2):
        rc = guard_cli_main(
            [
                "stop",
                "--wire-format",
                "antigravity",
                "--deliverable",
                "final_candidate.sdf",
                "--max-blocks",
                "2",
                "--state-dir",
                str(state_dir),
                "--input",
                str(normal_payload),
            ]
        )
        assert rc == 0
        resp = json.loads(capsys.readouterr().out)
        assert resp["decision"] == "continue"
        assert f"({attempt}/2)" in resp["reason"]

    # 3. Third stop attempt hits max_blocks=2 cap and allows termination cleanly
    rc = guard_cli_main(
        [
            "stop",
            "--wire-format",
            "antigravity",
            "--deliverable",
            "final_candidate.sdf",
            "--max-blocks",
            "2",
            "--state-dir",
            str(state_dir),
            "--input",
            str(normal_payload),
        ]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out) == {"decision": "allow"}


def test_antigravity_hooks_manifest_and_workspace_install(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hooks_obj = build_hooks_manifest(guard_cmd="md-guard", wire_format="antigravity")
    assert "moldarwin-guard" in hooks_obj
    guard_cfg = hooks_obj["moldarwin-guard"]
    assert guard_cfg["enabled"] is True
    assert guard_cfg["PreToolUse"][0]["matcher"] == "run_command|read_file|view_file"
    # Stop in Antigravity hooks.json must be a flat list of handler objects (no matcher wrapper)
    assert isinstance(guard_cfg["Stop"], list)
    assert "matcher" not in guard_cfg["Stop"][0]
    assert "--wire-format antigravity" in guard_cfg["Stop"][0]["command"]

    target = tmp_path / "agy_ws"
    manifest = install_profile(
        "antigravity",
        "lead-e2e",
        target,
        executor_model="deepseek-v4.1-flash-1017",
    )
    assert manifest["host"] == "antigravity"
    assert manifest["entry_doc"] == "AGENTS.md"
    assert manifest["entry_doc_lines"] < MAX_ENTRY_DOC_LINES
    assert verify_target_install(target)["ok"] is True

    agents_md = (target / "AGENTS.md").read_text(encoding="utf-8")
    assert "`.agents/agents/prism.md`" in agents_md
    assert "`.agents/skills/pillar-boundaries/SKILL.md`" in agents_md

    agent_files = sorted(p.name for p in (target / ".agents" / "agents").glob("*.md"))
    assert agent_files == ["molcat.md", "molorigin.md", "prism.md"]
    for name in ("molorigin", "molcat", "prism"):
        meta, _ = parse_skill_frontmatter((target / ".agents" / "agents" / f"{name}.md").read_text(encoding="utf-8"))
        assert meta["name"] == name
        assert meta["description"]

    installed_hooks = json.loads((target / ".agents" / "hooks.json").read_text(encoding="utf-8"))
    assert installed_hooks["moldarwin-guard"]["enabled"] is True
    assert isinstance(installed_hooks["moldarwin-guard"]["Stop"], list)

    # Switching target to lead-smdd cleans up .agents/agents
    install_profile("antigravity", "lead-smdd", target, pack_name="pack-lead-optimization")
    assert not (target / ".agents" / "agents").exists()
    assert verify_target_install(target)["ok"] is True

    # Doctor checks antigravity line budgets across all profiles and packs
    report = run_doctor(target=target)
    assert report["ok"] is True, report["errors"]
    for p_rep in report["profiles"]:
        assert p_rep["entry_lines"]["antigravity"] < MAX_ENTRY_DOC_LINES
    for pk_rep in report["packs"]:
        assert pk_rep["entry_lines"]["antigravity"] < MAX_ENTRY_DOC_LINES

    # CLI print-hooks --wire-format antigravity
    rc = guard_cli_main(["print-hooks", "--wire-format", "antigravity"])
    assert rc == 0
    cli_hooks = json.loads(capsys.readouterr().out)
    assert "moldarwin-guard" in cli_hooks


def test_export_antigravity_plugin_and_live_hook_wrapper_execution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plugin_dir = tmp_path / "plugins" / "moldarwin"
    rc = host_cli_main(
        [
            "export-plugin",
            "--output-dir",
            str(plugin_dir),
            "--profile",
            "lead-e2e",
            "--json",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] is True
    assert summary["plugin_name"] == "moldarwin"
    assert summary["rules_lines"] < MAX_ENTRY_DOC_LINES
    assert set(summary["subagents"]) == {"molorigin", "molcat", "prism"}
    assert summary["hooks_enabled"] is True

    # Validate strict plugin.json schema compliance
    plugin_json = json.loads((plugin_dir / "plugin.json").read_text(encoding="utf-8"))
    assert set(plugin_json.keys()) <= ANTIGRAVITY_PLUGIN_ALLOWED_FIELDS
    assert plugin_json["name"] == "moldarwin"
    assert plugin_json["logo"] == "assets/logo.svg"
    assert len(plugin_json["suggestedPrompts"]) == 3
    assert (plugin_dir / "assets" / "logo.svg").is_file()
    assert (plugin_dir / "README.md").is_file()

    # Validate rules/AGENTS.md has NO YAML frontmatter and points to plugin-relative paths
    rules_md = (plugin_dir / "rules" / "AGENTS.md").read_text(encoding="utf-8")
    assert not rules_md.startswith("---")
    assert "`skills/pillar-boundaries/SKILL.md`" in rules_md
    assert "`agents/prism.md`" in rules_md
    for role, names in summary["subagent_skills"].items():
        definition = (plugin_dir / "agents" / f"{role}.md").read_text()
        for name in names:
            path = f"skills/{name}/SKILL.md"
            assert f"`{path}`" in definition
            assert (plugin_dir / path).is_file()

    # Execute bundled hooks.json command via `sh -c` from cwd=plugin_dir (Antigravity runtime contract)
    hooks_json = json.loads((plugin_dir / "hooks.json").read_text(encoding="utf-8"))
    pre_cmd = hooks_json["moldarwin-guard"]["PreToolUse"][0]["hooks"][0]["command"]

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTHONPATH", "MOLDARWIN_REPO_ROOT", "MOLDARWIN_PYTHON_BIN"}
    }
    clean_env["PLUGIN_ROOT"] = str(plugin_dir)

    allow_proc = subprocess.run(
        ["sh", "-c", pre_cmd],
        cwd=str(plugin_dir),
        env=clean_env,
        input=json.dumps(
            {
                "conversationId": "live-plugin-test",
                "workspacePaths": [str(tmp_path)],
                "toolCall": {"name": "run_command", "args": {"CommandLine": "echo ok"}},
            }
        ),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(allow_proc.stdout) == {"decision": "allow"}

    deny_proc = subprocess.run(
        ["sh", "-c", pre_cmd],
        cwd=str(plugin_dir),
        env=clean_env,
        input=json.dumps(
            {
                "conversationId": "live-plugin-test",
                "workspacePaths": [str(tmp_path)],
                "toolCall": {
                    "name": "read_file",
                    "args": {"Path": "/opt/md_harness/src/md_harness/host/installer.py"},
                },
            }
        ),
        text=True,
        capture_output=True,
        check=True,
    )
    deny_out = json.loads(deny_proc.stdout)
    assert deny_out["decision"] == "deny"
    assert "HARNESS_SOURCE_INSPECTION_BLOCKED" in deny_out["reason"]

    # Portable plugin export omits machine-local paths and fails open gracefully if md-guard is absent
    portable_dir = tmp_path / "portable_plugin"
    export_antigravity_plugin(portable_dir, profile_name="lead-smdd", portable=True)
    wrapper_txt = (portable_dir / "hooks" / "run_md_guard.sh").read_text(encoding="utf-8")
    assert str(Path(sys.executable).resolve()) not in wrapper_txt
    fail_open_proc = subprocess.run(
        ["sh", "-c", "./hooks/run_md_guard.sh pre-tool --wire-format antigravity"],
        cwd=str(portable_dir),
        env={"PATH": "/usr/bin:/bin"},
        input="{}",
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(fail_open_proc.stdout) == {"decision": "allow"}


def test_subagent_runner_supports_antigravity_host(tmp_path: Path) -> None:
    fake_agy = tmp_path / "fake_agy.sh"
    fake_agy.write_text(
        "#!/bin/sh\n"
        'printf \'{"status":"ok","summary":"Antigravity subagent completed PRISM prep","metrics":{"fep_edges":4}}\\n\'\n',
        encoding="utf-8",
    )
    fake_agy.chmod(0o755)

    runner = SubagentRunner(runs_dir=tmp_path / "runs")
    receipt = runner.run_one(
        SubagentTask(
            role="prism",
            host="antigravity",
            host_bin=str(fake_agy),
            prompt="Prepare 4 GROMACS 2026 RBFE edges",
            run_id="agy-prism-01",
        )
    )
    assert receipt["status"] == "ok"
    assert receipt["metrics"]["fep_edges"] == 4
    assert validate_receipt(receipt) == []
