"""Tests for dual-host profile compiler (Codex CLI & Claude Code) and profile isolation."""

from __future__ import annotations

import json
import re
import shlex
import shutil
from pathlib import Path

import pytest

from md_harness.dispatch.cli import subagent_main
from md_harness.host import (
    find_repo_root,
    install_profile,
    list_profiles,
    load_profile,
    load_skill,
    parse_skill_frontmatter,
    run_doctor,
    validate_profile,
)
from md_harness.host.cli import main as host_cli_main
from md_harness.host.installer import MAX_ENTRY_DOC_LINES, verify_target_install
from md_harness.host.profiles import MAX_SKILL_LINES

FORBIDDEN_CORE_STRINGS = (
    "/tmp/task_description.txt",
    "smdd-admet",
    "smdd-boltz",
    "lead-rounds",
    "next_assay",
)


def test_list_profiles_and_doctor_pass(capsys: pytest.CaptureFixture[str]) -> None:
    profiles = list_profiles()
    names = [p.name for p in profiles]
    assert names == [
        "lead-e2e",
        "lead-smdd",
        "rsi-reviewer",
        "sub-molcat",
        "sub-molorigin",
        "sub-prism",
    ]

    report = run_doctor()
    assert report["ok"] is True, report["errors"]
    assert report["errors"] == []
    for p_report in report["profiles"]:
        assert p_report["ok"] is True
        assert p_report["entry_lines"]["claude"] < MAX_ENTRY_DOC_LINES
        assert p_report["entry_lines"]["codex"] < MAX_ENTRY_DOC_LINES

    rc = host_cli_main(["list-profiles", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert len(out["profiles"]) == 6


def test_all_skills_under_line_budget_and_smdd_free() -> None:
    root = find_repo_root()
    skill_files = sorted((root / "skills").rglob("SKILL.md"))
    assert len(skill_files) == 13
    assert root / "skills/meta/review-memory/SKILL.md" in skill_files
    assert root / "skills/methods/molcat-cascade-design/SKILL.md" in skill_files
    for sf in skill_files:
        text = sf.read_text(encoding="utf-8")
        meta, body = parse_skill_frontmatter(text)
        assert meta.get("name")
        assert meta.get("description")
        assert body.strip()
        assert len(text.splitlines()) < MAX_SKILL_LINES, f"{sf} exceeds {MAX_SKILL_LINES} lines"
        for forbidden in FORBIDDEN_CORE_STRINGS:
            assert forbidden not in text, f"Forbidden string {forbidden!r} found in {sf}"


def test_lead_smdd_isolation_claude_and_codex(tmp_path: Path) -> None:
    claude_dir = tmp_path / "claude_smdd"
    claude_manifest = install_profile("claude", "lead-smdd", claude_dir)

    assert claude_manifest["skills"] == [
        "problem-framing",
        "budgeted-experiment-design",
        "falsification-and-delivery",
        "2d-sar-modeling",
        "3d-structure-and-lead-design",
    ]
    assert claude_manifest["subagents"] == []
    assert claude_manifest["entry_doc_lines"] < MAX_ENTRY_DOC_LINES

    installed_claude_skills = sorted(
        p.parent.name for p in (claude_dir / ".claude" / "skills").rglob("SKILL.md")
    )
    assert installed_claude_skills == [
        "2d-sar-modeling",
        "3d-structure-and-lead-design",
        "budgeted-experiment-design",
        "falsification-and-delivery",
        "problem-framing",
    ]
    assert not (claude_dir / ".claude" / "agents").exists()

    settings = json.loads((claude_dir / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert "PreToolUse" in settings["hooks"]
    assert "Stop" in settings["hooks"]
    assert "PostToolUse" not in settings["hooks"]
    assert settings["hooks"]["PreToolUse"][0]["hooks"][0]["command"] == "md-guard pre-tool"
    assert settings["hooks"]["Stop"][0]["hooks"][0]["command"] == "md-guard stop"

    # Codex + optional --codex-home
    codex_dir = tmp_path / "codex_smdd"
    codex_home = tmp_path / "codex_home"
    codex_manifest = install_profile("codex", "lead-smdd", codex_dir, codex_home=codex_home)
    assert codex_manifest["entry_doc"] == "AGENTS.md"
    assert codex_manifest["entry_doc_lines"] < MAX_ENTRY_DOC_LINES
    assert len((codex_dir / "AGENTS.md").read_text(encoding="utf-8").splitlines()) < MAX_ENTRY_DOC_LINES

    codex_skills = sorted(
        p.parent.name for p in (codex_dir / ".agents" / "skills").rglob("SKILL.md")
    )
    home_skills = sorted(p.parent.name for p in (codex_home / "skills").rglob("SKILL.md"))
    assert codex_skills == installed_claude_skills
    assert home_skills == installed_claude_skills
    assert len(codex_manifest["external_files"]) == 5

    hooks_manifest = json.loads((codex_dir / ".md_harness" / "hooks.json").read_text(encoding="utf-8"))
    assert hooks_manifest["hooks"]["pre_tool"]["command"] == "md-guard pre-tool"
    assert hooks_manifest["hooks"]["stop"]["command"] == "md-guard stop"
    assert "post_tool" not in hooks_manifest["hooks"]

    # Target digest verification passes and catches tampering
    verify_ok = verify_target_install(codex_dir)
    assert verify_ok["ok"] is True
    (codex_dir / "AGENTS.md").write_text("tampered\n", encoding="utf-8")
    verify_bad = verify_target_install(codex_dir)
    assert verify_bad["ok"] is False
    assert any("SHA-256 mismatch" in err for err in verify_bad["errors"])


def test_lead_e2e_mounts_orchestration_and_agents_without_rsi(tmp_path: Path) -> None:
    claude_dir = tmp_path / "claude_e2e"
    manifest = install_profile("claude", "lead-e2e", claude_dir)
    assert set(manifest["skills"]) == {
        "problem-framing",
        "budgeted-experiment-design",
        "falsification-and-delivery",
        "pillar-boundaries",
        "parallel-dispatch-and-arbitration",
    }
    assert "offline-evolution-review" not in manifest["skills"]
    assert manifest["subagents"] == ["molorigin", "molcat", "prism"]
    assert manifest["entry_doc_lines"] < MAX_ENTRY_DOC_LINES

    agent_files = sorted(p.name for p in (claude_dir / ".claude" / "agents").glob("*.md"))
    assert agent_files == ["molcat.md", "molorigin.md", "prism.md"]
    for agent_name in ("molorigin", "molcat", "prism"):
        content = (claude_dir / ".claude" / "agents" / f"{agent_name}.md").read_text(encoding="utf-8")
        meta, _ = parse_skill_frontmatter(content)
        assert meta["name"] == agent_name
        assert meta["description"]

    # Switching the same target directory to lead-smdd removes stale agents & orchestration skills
    install_profile("claude", "lead-smdd", claude_dir)
    assert not (claude_dir / ".claude" / "agents").exists()
    remaining_skills = sorted(
        p.parent.name for p in (claude_dir / ".claude" / "skills").rglob("SKILL.md")
    )
    assert "pillar-boundaries" not in remaining_skills
    assert "parallel-dispatch-and-arbitration" not in remaining_skills


@pytest.mark.parametrize("host", ["codex", "claude", "both", "antigravity"])
@pytest.mark.parametrize("pack_name", [None, "pack-fbdd"])
def test_lead_e2e_blind_first_screen_entry(
    host: str, pack_name: str | None, tmp_path: Path
) -> None:
    install_profile(host, "lead-e2e", tmp_path, pack_name=pack_name)
    entry = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    if pack_name:
        assert f"Active Pack: `{pack_name}`" in entry

    # An active pack replaces the Lead summary, invariants and CLI cheatsheet.
    for phrase in (
        "independent curator", "fresh ranker session", "pool.csv", "semi-decoys",
        "at least two PRISM models", "50,000", "md-bridge freeze-screen",
        "global Top 20%", "Recall@20% >= 50%", "all registered lab parents", "failed attempts",
    ):
        assert phrase in entry
    assert "Hit@20" not in entry and "at least one predeclared lab parent" not in entry
    assert "prepare-screen" not in entry and "grade-screen" not in entry


@pytest.mark.parametrize("host", ["claude", "antigravity", "codex"])
def test_lead_installs_and_dispatches_specialist_skills(
    host: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "lead"
    manifest = install_profile(host, "lead-e2e", target)
    base = ".claude" if host == "claude" else ".agents"
    entry = (target / "AGENTS.md").read_text()
    files = {f["path"] for f in manifest["files"]}
    assert set(manifest["subagent_skills"]) == {"molcat", "molorigin", "prism"}
    for role, names in manifest["subagent_skills"].items():
        agent = f"{base}/agents/{role}.md"
        assert agent in files and f"`{agent}`" in entry
        text = (target / agent).read_text()
        skills = [load_skill(rel) for rel in load_profile(f"sub-{role}").skills]
        assert names == [s.name for s in skills]
        if host == "claude":
            assert json.loads(parse_skill_frontmatter(text)[0]["skills"]) == names
        for skill in skills:
            path = f"{base}/skills/{skill.name}/SKILL.md"
            assert path in files and f"`{path}`" in text
            assert (target / path).read_bytes() == skill.source_path.read_bytes()
    assert verify_target_install(target)["ok"]

    fake = tmp_path / "fake_host"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "assert 'AGENTS.md' in ' '.join(sys.argv)\n"
        "assert 'sub-molcat' in Path('AGENTS.md').read_text()\n"
        "print(json.dumps({'status': 'ok', 'metrics': {"
        "'skills': sorted(p.parent.name for p in Path.cwd().rglob('SKILL.md'))}}))\n"
    )
    fake.chmod(0o755)
    monkeypatch.chdir(target)
    if host == "codex":
        commands = re.findall(r"`md-subagent (run [^`]+)`", entry)
        assert len(commands) == 3
        argv = shlex.split(next(cmd for cmd in commands if "--role molcat" in cmd))
    else:
        argv = ["run", "--host", host, "--role", "molcat", "--prompt", "Review inputs."]
    argv.extend(["--host-bin", str(fake)])
    assert subagent_main(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["metrics"]["skills"] == ["molcat-cascade-design", "molcat-pillar"]

    damaged = target / base / "skills" / "molcat-pillar" / "SKILL.md"
    damaged.write_text("changed after installation")
    assert not verify_target_install(target)["ok"]
    assert subagent_main(argv) == 1
    assert "modified molcat" in json.loads(capsys.readouterr().out)["summary"]
    install_profile(host, "lead-smdd", target)
    assert not damaged.exists()
    assert not (target / base / "agents").exists()


def test_pillar_and_rsi_profiles_are_strictly_isolated(tmp_path: Path) -> None:
    expected = {
        "sub-molorigin": ["molorigin-pillar"],
        "sub-molcat": ["molcat-pillar", "molcat-cascade-design"],
        "sub-prism": ["prism-pillar"],
        "rsi-reviewer": ["offline-evolution-review"],
    }
    for profile_name, expected_skills in expected.items():
        for host in ("claude", "codex"):
            target = tmp_path / f"{profile_name}_{host}"
            manifest = install_profile(host, profile_name, target)
            assert manifest["skills"] == expected_skills
            assert manifest["subagents"] == []
            assert manifest["entry_doc_lines"] < MAX_ENTRY_DOC_LINES
            assert not (target / ".claude" / "agents").exists()


def test_cli_init_and_doctor_target(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "cli_codex"
    codex_home = tmp_path / "cli_codex_home"
    rc = host_cli_main(
        [
            "init",
            "--host",
            "codex",
            "--profile",
            "lead-e2e",
            "--target",
            str(target),
            "--codex-home",
            str(codex_home),
            "--json",
        ]
    )
    assert rc == 0
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["ok"] is True
    assert Path(init_out["manifest_path"]).is_file()

    rc_doc = host_cli_main(["doctor", "--target", str(target), "--json"])
    assert rc_doc == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["ok"] is True
    assert doc_out["target_verification"]["ok"] is True


def test_validation_rejects_post_tool_rsi_leak_and_oversized_skill(tmp_path: Path) -> None:
    # Copy repo profiles/skills into tmp_path for negative mutation tests
    src_root = find_repo_root()
    fake_root = tmp_path / "fake_moldarwin"
    shutil.copytree(src_root / "profiles", fake_root / "profiles")
    shutil.copytree(src_root / "skills", fake_root / "skills")

    # 1. post_tool hook rejected by load_profile
    bad_hook_path = fake_root / "profiles" / "bad-hook.json"
    bad_hook_data = json.loads((fake_root / "profiles" / "lead-smdd.json").read_text(encoding="utf-8"))
    bad_hook_data["name"] = "bad-hook"
    bad_hook_data["hooks"]["post_tool"] = "nag-user"
    bad_hook_path.write_text(json.dumps(bad_hook_data), encoding="utf-8")
    with pytest.raises(ValueError, match="post_tool"):
        load_profile("bad-hook", repo_root=fake_root)

    # 2. RSI skill mounted in lead profile rejected
    rsi_leak_path = fake_root / "profiles" / "lead-leak.json"
    rsi_leak_data = json.loads((fake_root / "profiles" / "lead-e2e.json").read_text(encoding="utf-8"))
    rsi_leak_data["name"] = "lead-leak"
    rsi_leak_data["skills"].append("rsi/offline-evolution-review")
    rsi_leak_path.write_text(json.dumps(rsi_leak_data), encoding="utf-8")
    leak_profile = load_profile("lead-leak", repo_root=fake_root)
    leak_errors = validate_profile(leak_profile, repo_root=fake_root)
    assert any("must not mount RSI skill" in err for err in leak_errors)

    # 3. Skill >= 120 lines rejected
    bloated_skill = fake_root / "skills" / "meta" / "problem-framing" / "SKILL.md"
    bloated_skill.write_text(
        bloated_skill.read_text(encoding="utf-8") + ("\nextra line" * 130),
        encoding="utf-8",
    )
    loaded = load_skill("meta/problem-framing", repo_root=fake_root)
    assert loaded.line_count >= MAX_SKILL_LINES
    smdd_profile = load_profile("lead-smdd", repo_root=fake_root)
    bloat_errors = validate_profile(smdd_profile, repo_root=fake_root)
    assert any("must be < 120" in err for err in bloat_errors)


def test_md_verifier_mounted_in_e2e_subagents_and_reviewer_not_lead_smdd() -> None:
    root = find_repo_root()
    for pname in ("lead-e2e", "rsi-reviewer", "sub-molorigin", "sub-molcat", "sub-prism"):
        prof = load_profile(pname, repo_root=root)
        assert "md-verifier" in prof.cli_tools, f"md-verifier missing in {pname}"
    e2e = load_profile("lead-e2e", repo_root=root)
    for sub in e2e.subagents:
        assert "md-verifier" in sub.cli_tools, f"md-verifier missing in subagent {sub.name}"
        assert sub.cli_tools == load_profile(sub.profile, repo_root=root).cli_tools
    assert "md-gpu" in load_profile("sub-molcat", repo_root=root).cli_tools
    assert "prism-runner" in load_profile("sub-prism", repo_root=root).cli_tools
    smdd = load_profile("lead-smdd", repo_root=root)
    assert "md-verifier" not in smdd.cli_tools
    assert "md-ledger" not in smdd.cli_tools
    assert "md-oracle-proxy" not in smdd.cli_tools


def test_ease_executor_profile_compilation_cli_init_and_doctor_line_caps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = find_repo_root()
    report = run_doctor(repo_root=root)
    assert report["ok"] is True, report["errors"]
    exec_models = sorted(e["model"] for e in report["executors"])
    assert exec_models == ["deepseek-v4.1-flash-1017", "gpt-6.2-sol"]
    for p_rep in report["profiles"]:
        for model_name in exec_models:
            assert p_rep["entry_lines_by_executor"][model_name]["codex"] < MAX_ENTRY_DOC_LINES
            assert p_rep["entry_lines_by_executor"][model_name]["claude"] < MAX_ENTRY_DOC_LINES
    for pk_rep in report["packs"]:
        for model_name in exec_models:
            assert pk_rep["entry_lines_by_executor"][model_name]["codex"] < MAX_ENTRY_DOC_LINES
            assert pk_rep["entry_lines_by_executor"][model_name]["claude"] < MAX_ENTRY_DOC_LINES
            if pk_rep["pack_id"] == "pack-lead-optimization":
                assert pk_rep["entry_lines_by_executor"][model_name]["codex"] < 50

    target = tmp_path / "ease_codex"
    rc = host_cli_main(
        [
            "init",
            "--host",
            "codex",
            "--profile",
            "lead-smdd",
            "--pack",
            "pack-lead-optimization",
            "--executor-model",
            "deepseek-v4.1-flash-1017",
            "--target",
            str(target),
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["executor_model"] == "deepseek-v4.1-flash-1017"
    assert out["entry_doc_lines"] < 50
    agents_md = (target / "AGENTS.md").read_text(encoding="utf-8")
    assert "## Executor Steering (`deepseek-v4.1-flash-1017`)" in agents_md
    assert "black-box contracts" in agents_md
    assert (target / ".md_harness" / "executor_profile.json").is_file()
    assert verify_target_install(target)["ok"] is True

    # Strict executor raises FileNotFoundError (CLI returns 1), while strict_executor=False tolerates unknown model.
    rc_bad = host_cli_main(
        [
            "init",
            "--host",
            "codex",
            "--profile",
            "lead-smdd",
            "--executor-model",
            "nonexistent-model-999",
            "--target",
            str(tmp_path / "bad_exec"),
            "--json",
        ]
    )
    assert rc_bad == 1
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["ok"] is False

    tolerant_dir = tmp_path / "tolerant_exec"
    tolerant_manifest = install_profile(
        "codex",
        "lead-smdd",
        tolerant_dir,
        executor_model="nonexistent-model-999",
        strict_executor=False,
    )
    assert tolerant_manifest["executor_model"] is None
    assert not (tolerant_dir / ".md_harness" / "executor_profile.json").exists()

    # Core src/md_harness and profiles/ remain 100% free of forbidden benchmark strings.
    for path in [*(root / "src" / "md_harness").rglob("*.py"), *(root / "profiles").rglob("*.json")]:
        txt = path.read_text(encoding="utf-8")
        for forbidden in FORBIDDEN_CORE_STRINGS:
            assert forbidden not in txt, f"Forbidden string {forbidden!r} leaked into {path}"
