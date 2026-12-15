"""Check PRISM discovery against registered interfaces without launching engines."""

import argparse
import ast
import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest

from prism import runner


@pytest.mark.parametrize(
    "task,command,args",
    [
        ("pose-check", "md", ["--config", "SHORT_MD_YAML"]),
        ("stability", "md", []),
        ("endpoint-score", "mmpbsa", []),
        ("ensemble-score", "mmpbsa", ["--mmpbsa-traj", "NS"]),
        ("relative-affinity", "fep", ["--fep-mode", "standard"]),
        ("lambda-exchange", "fep", ["--fep-mode", "repex"]),
        ("path-profile", "pmf", []),
        ("affinity-alternative", "pmf", []),
        ("enhanced-sampling", "rest2", []),
        ("fep-network", "readout", ["--fep-dir", "EDGE", "--anchor-ligand", "ID"]),
    ],
)
def test_task_matches_runner_catalog(task, command, args, capsys):
    assert runner.main(["capabilities", "--task", task, "--json"]) == 0
    choice = json.loads(capsys.readouterr().out)
    assert choice == runner.capabilities()["tasks"][task]
    assert choice["runner"] == command
    assert choice["args"] == args
    assert all(choice[key] for key in ("scenario", "requires", "evidence", "limitations"))


def test_unknown_task_is_an_error(capsys):
    with pytest.raises(SystemExit) as exc:
        runner.main(["capabilities", "--task", "unknown"])
    assert exc.value.code == 2
    assert "Unknown PRISM task" in capsys.readouterr().err


@pytest.mark.parametrize(
    "conditions,decision",
    [
        (["--mapping", "reliable"], "fep"),
        (["--mapping", "unknown", "--path-defined", "--reference-defined"], "review"),
        (["--mapping", "unreliable", "--path-defined"], "review"),
        (["--mapping", "unreliable", "--reference-defined"], "review"),
        (["--mapping", "unreliable", "--path-defined", "--reference-defined"], "pmf"),
        (["--mapping", "reliable", "--sampling-quality", "insufficient"], "review"),
        (["--question", "path-profile", "--path-defined", "--sampling-quality", "unknown"], "review"),
        (["--question", "path-profile", "--path-defined", "--sampling-quality", "adequate"], "pmf"),
        (["--question", "path-profile", "--mapping", "reliable"], "review"),
    ],
)
def test_conditional_affinity_choice_is_actionable_without_starting_a_job(conditions, decision, capsys):
    task = "affinity-alternative"
    assert runner.main(["capabilities", "--task", task, *conditions, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == runner.capabilities(task, **result["conditions"])
    assert result["decision"] == decision
    assert result["runner"] == (None if decision == "review" else decision)
    assert result["reason"] and result["task"] == task
    assert result["args"] == (["--fep-mode", "standard"] if decision == "fep" else [])
    if decision == "pmf" and result["conditions"]["question"] == "relative-affinity":
        assert "PMF span" in result["limitations"]
        assert any("standard-state" in item for item in result["evidence"])


def test_selection_guidance_and_invalid_conditions():
    guide = runner.capabilities("affinity-alternative")
    assert guide["decision"] == "guidance" and guide["decision_rules"]
    with pytest.raises(ValueError):
        runner.capabilities("path-profile", mapping="reliable")
    with pytest.raises(ValueError):
        runner.capabilities("affinity-alternative", mapping="unreliable", path_defined="false")
    with pytest.raises(ValueError):
        runner.capabilities("affinity-alternative", sampling_quality="not-known")


def test_native_only_choice_from_standalone_entry(tmp_path):
    script = Path(__file__).resolve().parents[1] / "runner.py"
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(script), "capabilities", "--task", "protonation"],
        capture_output=True,
        check=True,
        cwd=tmp_path,
        text=True,
        timeout=15,
    )
    task = json.loads(result.stdout)
    assert task["interface"] == "python"
    assert task["runner"] is None
    assert task["entry"].endswith(".audit_fep_pair_protonation")


def test_options_and_readouts_are_real_parser_entries():
    catalog = runner.capabilities()
    parser = runner.build_parser()
    commands = next(action.choices for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    assert set(commands) == set(catalog["runner_commands"])
    for name, spec in catalog["methods"].items():
        assert spec["runner"] == name
        assert set(spec["options"]) <= commands[name]._option_string_actions.keys()
        assert spec["readout"] in commands["readout"]._option_string_actions
    for task in catalog["tasks"].values():
        if task["runner"] is None:
            assert task["method"] in catalog["native_only"]
        else:
            assert task["runner"] in commands


def test_generation_models_and_mmpbsa_keywords_match_native_apis():
    from prism.generation.registry import model_capabilities
    from prism.mmpbsa import MMPBSAGenerator

    catalog = runner.capabilities()
    for model, spec in model_capabilities().items():
        assert model in catalog["generation"][spec["generation_mode"]]
    details = catalog["methods"]["mmpbsa"]
    for spec in (details, catalog["tasks"]["endpoint-score"], catalog["tasks"]["ensemble-score"]):
        assert spec["cost_tier"] == "intermediate" and spec["score_role"] == "triage"
        assert "MolCat shortlist" in spec["ranking"]
        assert spec["protocol_option"] == "--mmpbsa-protocol"
    signature = inspect.signature(MMPBSAGenerator.generate_input)
    for keyword in ("max_frames", "keep_files"):
        assert details["python_options"][keyword] == signature.parameters[keyword].default
        assert "--" + keyword.replace("_", "-") not in details["options"]


def test_mcp_inventory_matches_server_decorators_without_loading_sdk():
    source = Path(__file__).resolve().parents[1] / "prism" / "mcp"
    mcp = runner.capabilities()["mcp"]
    tools, resources, prompts = {}, [], []
    for path in source.glob("*.py"):
        module = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(module):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call) or not isinstance(dec.func, ast.Attribute):
                    continue
                if dec.func.attr == "tool":
                    tools.setdefault(path.stem, []).append(node.name)
                elif dec.func.attr == "resource":
                    resources.append(ast.literal_eval(dec.args[0]))
                elif dec.func.attr == "prompt":
                    prompts.append(node.name)
    assert mcp["tools"] == tools
    assert set(mcp["resources"]) == set(resources)
    assert set(mcp["prompts"]) == set(prompts)
