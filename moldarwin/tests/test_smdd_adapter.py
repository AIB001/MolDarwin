"""Unit tests for the SMDD vNext adapter (`parse_brief`, `setup_task`, and `run_smdd_vnext`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from adapters.smdd.parse_brief import parse_smdd_brief
from adapters.smdd.run_smdd_vnext import (
    build_codex_hooks_json,
    build_episode_bundle,
    build_prompt,
    family_uses_oracles,
    is_429_aborted_events,
    load_plan_tasks,
    prune_heavy_boltz_artifacts,
    task_family_code,
)
from adapters.smdd.setup_task import setup_smdd_task
from md_harness.rsi.episode import parse_episode_dict

MOLDARWIN_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_001_DESC = """\
You are provided with a set of active molecules and a set of inactive molecules for a protein target (Cocaine esterase) in 'actives.smi' and 'inactives.smi', along with the target protein sequence in 'protein.fasta'.
Write a Python script 'solution.py' that defines a function `check_pharmacophore(smiles: str) -> bool`.
"""

SAMPLE_002_DESC = """\
You are given a protein receptor structure (receptor.pdb). The binding pocket center is located at coordinates (54.076771, 17.858023, -15.745606) in Angstroms with a pocket radius of 12 Angstroms. Your task is to identify the 3 most conserved pharmacophoric interaction points within this binding pocket. The valid interaction types are: Donor, Acceptor, Aromatic, Hydrophobic, Cation, Anion. Output a CSV file titled 'solution.csv' with columns x,y,z,type containing exactly 3 rows (no header).
"""

SAMPLE_003_DESC = """\
You are given a protein-ligand complex (complex.pdb). The target ligand is on chain L. A 3D reference structure of this ligand is provided in reference.sdf. Your task is to design a new molecule with a significantly different scaffold (the MCS atom count between the Bemis-Murcko scaffolds of your molecule and the reference, divided by the larger scaffold heavy atom count, must be < 0.65; additionally, overall Morgan fingerprint Tanimoto similarity must be < 0.5) to the ligand that maintains the same binding interactions and has binding probability > 0.7 as calculated by Boltz. The pocket is defined by residues (chain, 1-indexed SEQRES position): P:10, P:18, P:31. Output a single SMILES string to a file titled `solution.smi`.
"""

SAMPLE_004_DESC = """\
You are given a co-folded protein-ligand complex (complex.pdb) and a reference ligand (reference.sdf). Modify the reference ligand to optimize the following properties:
- cyp3a4: decrease by at least 0.1 from baseline 0.6862
While holding these properties approximately constant:
- binding_affinity: keep within 0.3 of baseline (-0.7193) (increase tolerance)
- herg: keep within 0.1 of baseline (0.7627) (increase tolerance)
- bbb: keep within 0.1 of baseline (0.8375) (change tolerance)
- solubility: keep within 0.5 of baseline (-5.7312) (decrease tolerance)
The output molecule must satisfy ALL of the following hard constraints:
- SMILES validity: must be parseable
- Molecular weight: < 600 Da
- LogP: between -1 and 5
- TPSA: < 140 A^2
- H-bond donors: <= 5
- H-bond acceptors: <= 10
- Rotatable bonds: <= 10
- Net formal charge: between -2 and +2
- Synthetic accessibility: SA score < 4.5
- PAINS filter: must pass
- Structural alerts: must pass Brenk/NIH
- Tanimoto similarity to reference: >= 0.7
Output a single SMILES string to a file titled `solution.smi`.
"""

SAMPLE_005_DESC = """\
You are given 2 molecular fragments with 3D poses inside a protein binding pocket. Design a single drug-like molecule that covalently links all fragments and binds to the target.
Fragments:
  - Fragment 0: see fragment_0.sdf
  - Fragment 1: see fragment_1.sdf
Protein pocket: see pocket.pdb
The pocket is defined by residues (chain, 1-indexed SEQRES position): A:18, A:26, A:43.
The output molecule must satisfy ALL of the following hard constraints:
- Molecular weight: < 600 Da
- Fragment incorporation: all fragments
- Fragment linking: covalently connected
- Boltz binding: affinity_probability_binary > 0.7
- Boltz affinity: affinity_pred_value < -1.4404
- Fragment 3D pose RMSD: < 2.0 A
Output a single SMILES string to `solution.smi`.
"""


def test_parse_brief_covers_all_five_smdd_families() -> None:
    s1 = parse_smdd_brief(SAMPLE_001_DESC, task_id="smdd_001_O00748_0")
    assert s1["task_family"] == "001_2d_pharmacophore"
    assert s1["deliverable"]["file_path"] == "solution.py"
    assert s1["deliverable"]["entrypoint"] == "check_pharmacophore"

    s2 = parse_smdd_brief(SAMPLE_002_DESC, task_id="smdd_002_O75874_0")
    assert s2["task_family"] == "002_3d_pharmacophore"
    assert s2["deliverable"]["file_path"] == "solution.csv"
    assert s2["deliverable"]["row_count"] == 3
    assert s2["geometry"]["pocket_radius"] == 12.0

    s3 = parse_smdd_brief(SAMPLE_003_DESC, task_id="smdd_003_1JVP_1")
    assert s3["task_family"] == "003_scaffold_hopping"
    assert s3["geometry"]["ligand_chain"] == "L"
    assert s3["geometry"]["pocket_residues"] == [["P", 10], ["P", 18], ["P", 31]]
    hard3 = {r["property"]: r for r in s3["scorecard_rules"]["hard"]}
    assert hard3["scaffold_mcs"]["value"] == 0.65
    assert hard3["tanimoto_similarity"]["value"] == 0.5
    assert hard3["affinity_probability_binary"]["value"] == 0.7

    s4 = parse_smdd_brief(SAMPLE_004_DESC, task_id="smdd_004_A2A_Adenosine_0")
    assert s4["task_family"] == "004_lead_optimization"
    assert len(s4["scorecard_rules"]["optimize"]) == 1
    assert s4["scorecard_rules"]["optimize"][0]["property"] == "cyp3a4"
    assert len(s4["scorecard_rules"]["hold"]) == 4
    hard4 = {r["property"]: r for r in s4["scorecard_rules"]["hard"]}
    assert hard4["mw"]["value"] == 600.0
    assert hard4["tanimoto_similarity"]["value"] == 0.7

    s5 = parse_smdd_brief(SAMPLE_005_DESC, task_id="smdd_005_O60674_0")
    assert s5["task_family"] == "005_fragment_assembly"
    assert len(s5["geometry"]["fragments"]) == 2
    hard5 = {r["property"]: r for r in s5["scorecard_rules"]["hard"]}
    assert hard5["affinity_pred_value"]["value"] == -1.4404
    assert hard5["fragment_pose_rmsd"]["value"] == 2.0


def test_setup_smdd_task_compiles_thin_lead_smdd_workspace(tmp_path: Path) -> None:
    brief = tmp_path / "task_description.txt"
    brief.write_text(SAMPLE_004_DESC, encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()

    res = setup_smdd_task(
        target=ws,
        brief_path=brief,
        host="codex",
        repo_root=MOLDARWIN_ROOT,
        task_id="smdd_004_A2A_Adenosine_0",
    )
    assert res["ok"] is True
    assert res["pack_id"] == "pack-lead-optimization"
    assert res["pack_generation"] == "gen1"
    assert res["briefing_lines"] == 6
    assert (ws / "AGENTS.md").is_file()
    agents_txt = (ws / "AGENTS.md").read_text(encoding="utf-8")
    assert len(agents_txt.splitlines()) < 50
    assert "md-ledger" not in agents_txt
    assert "md-oracle-proxy" not in agents_txt
    # Pack-scoped isolation: 004 mounts md-chem & md-complex, zero 2D-SAR or fragment noise
    assert "pack-lead-optimization" in agents_txt
    assert "md-chem scorecard" in agents_txt
    assert "md-chem mmp" in agents_txt
    assert "md-sar" not in agents_txt
    assert "md-fragment" not in agents_txt
    skills_dir = ws / ".agents" / "skills"
    assert sorted(p.name for p in skills_dir.iterdir()) == [
        "budgeted-experiment-design",
        "falsification-and-delivery",
        "pack-lead-optimization",
        "problem-framing",
    ]
    active_pack = json.loads((ws / ".md_harness" / "active_pack.json").read_text(encoding="utf-8"))
    assert active_pack["pack_id"] == "pack-lead-optimization"
    rules = json.loads((ws / ".md_harness" / "scorecard_rules.json").read_text(encoding="utf-8"))
    assert len(rules["optimize"]) == 1
    assert len(rules["hold"]) == 4


def test_task_family_code_and_oracle_routing() -> None:
    assert task_family_code("smdd_001_O00748_0") == "001"
    assert task_family_code("smdd_004_BRD2_13") == "004"
    assert family_uses_oracles("001") is False
    assert family_uses_oracles("002") is False
    assert family_uses_oracles("003") is True
    assert family_uses_oracles("004") is True
    assert family_uses_oracles("005") is True
    with pytest.raises(ValueError):
        task_family_code("invalid_task_name")


def test_build_prompt_and_codex_hooks_have_no_post_tool_nagging() -> None:
    p_bare_001 = build_prompt(
        arm="bare_codex",
        family_code="001",
        input_files=["actives.smi", "inactives.smi"],
        output_file="solution.py",
        description="Find 2D pharmacophore.",
    )
    assert "smdd-admet" not in p_bare_001
    assert "md-pocket" not in p_bare_001

    p_tools_004 = build_prompt(
        arm="md_vnext_tools_only",
        family_code="004",
        input_files=["complex.pdb", "reference.sdf"],
        output_file="solution.smi",
        description="Optimize CYP3A4.",
    )
    assert "smdd-admet" in p_tools_004
    assert "md-pocket" in p_tools_004
    assert "AGENTS.md" not in p_tools_004

    p_lead_004 = build_prompt(
        arm="md_vnext_lead_smdd",
        family_code="004",
        input_files=["complex.pdb", "reference.sdf"],
        output_file="solution.smi",
        description="Optimize CYP3A4.",
        briefing_text="1. Invariant line.\n",
    )
    assert "AGENTS.md" in p_lead_004
    assert "1. Invariant line." in p_lead_004

    hooks = build_codex_hooks_json(output_file="solution.smi")["hooks"]
    assert set(hooks.keys()) == {"PreToolUse", "Stop"}
    assert "PostToolUse" not in hooks
    assert "--wire-format codex" in hooks["PreToolUse"][0]["hooks"][0]["command"]
    assert "--deliverable solution.smi" in hooks["Stop"][0]["hooks"][0]["command"]


def test_episode_bundle_parses_with_md_rsi_and_pruning(tmp_path: Path) -> None:
    ep_dict = build_episode_bundle(
        run_id="run1",
        harness_version="vnext-0.1.0",
        arm="md_vnext_lead_smdd",
        task_id="smdd_004_BRD2_13",
        solver_result={
            "wall_s": 412.5,
            "returncode": 0,
            "timed_out": False,
            "input_tokens": 12000,
            "output_tokens": 3500,
            "turns": 14,
        },
        grade_receipt={"status": "passed", "wall_s": 95.2},
        deliverable_sha256="abc123",
        admet_calls=6,
        boltz_calls=2,
        proxy_reused_calls=1,
        trace_path="/tmp/events.jsonl",
    )
    parsed = parse_episode_dict(ep_dict)
    assert parsed.passed is True
    assert parsed.profile == "lead-smdd"
    assert parsed.cost["admet_calls"] == 6.0
    assert parsed.cost["proxy_reused_calls"] == 1.0

    # Plan loader accepts both list and dict formats
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        json.dumps({"tasks": ["smdd_004_BRD2_13", {"task_id": "smdd_003_1JVP_1"}]}),
        encoding="utf-8",
    )
    assert load_plan_tasks(plan_file) == ["smdd_004_BRD2_13", "smdd_003_1JVP_1"]

    # Prune heavy Boltz arrays while preserving JSON/YAML and workspace deliverables
    ws = tmp_path / "ws"
    boltz_dir = ws / "boltz_results" / "call_1"
    boltz_dir.mkdir(parents=True)
    (ws / "solution.smi").write_text("CCO\n", encoding="utf-8")
    (boltz_dir / "affinity.json").write_text('{"ok": true}\n', encoding="utf-8")
    (boltz_dir / "pae.npz").write_bytes(b"0" * 4096)
    (boltz_dir / "model.cif").write_text("data_test\n", encoding="utf-8")
    reclaimed = prune_heavy_boltz_artifacts(ws)
    assert reclaimed >= 4096
    assert (ws / "solution.smi").is_file()
    assert (boltz_dir / "affinity.json").is_file()
    assert not (boltz_dir / "pae.npz").exists()
    assert not (boltz_dir / "model.cif").exists()


def test_is_429_aborted_events_catches_mid_run_draft_and_ignores_recovered() -> None:
    aborted = (
        '{"type":"turn.started"}\n'
        '{"type":"error","message":"Reconnecting... 1/5"}\n'
        '{"type":"turn.failed","error":{"message":"unexpected status 429 Too Many Requests: Rate limit"}}\n'
    )
    assert is_429_aborted_events(aborted, returncode=1) is True
    assert is_429_aborted_events(aborted, returncode=0) is True

    recovered = (
        '{"type":"turn.started"}\n'
        '{"type":"error","message":"429 Too Many Requests; retrying"}\n'
        '{"type":"turn.completed","usage":{"input_tokens":100}}\n'
    )
    assert is_429_aborted_events(recovered, returncode=0) is False
    assert is_429_aborted_events('{"type":"turn.completed"}\n', returncode=0) is False


def test_smdd_runner_defaults_and_intern_ai_endpoint_resolution(tmp_path: Path) -> None:
    from adapters.smdd.run_smdd_vnext import LEAD_SMDD_CLIS, build_parser, resolve_model_endpoint

    args = build_parser().parse_args(["--tasks", "smdd_001_O00748_0"])
    assert args.model == "deepseek-v4.1-flash-1017"
    assert args.reasoning_effort == "high"
    assert "md-verifier" in LEAD_SMDD_CLIS

    cfg = tmp_path / "intern.toml"
    cfg.write_text(
        'model_provider = "intern_ai"\n'
        'model = "deepseek-v4.1-flash-1017"\n'
        'model_reasoning_effort = "high"\n'
        '[model_providers.intern_ai]\n'
        'name = "intern_ai"\n'
        'base_url = "https://discovery-api.intern-ai.org.cn/v1"\n'
        'wire_api = "responses"\n',
        encoding="utf-8",
    )
    host, port, provider = resolve_model_endpoint(cfg)
    assert host == "discovery-api.intern-ai.org.cn"
    assert port == 443
    assert provider == "intern_ai"


def test_setup_smdd_task_respects_ood_unspanned_without_default_pack_override(
    tmp_path: Path,
) -> None:
    ood_brief = tmp_path / "ood_task.txt"
    ood_brief.write_text(
        SAMPLE_004_DESC
        + "\nConstraint addendum: conjugate a covalent warhead onto a macrocycle PROTAC degrader.\n",
        encoding="utf-8",
    )
    ws = tmp_path / "ws_ood"
    ws.mkdir()

    res = setup_smdd_task(
        target=ws,
        brief_path=ood_brief,
        host="codex",
        repo_root=MOLDARWIN_ROOT,
        task_id="smdd_004_OOD_PROTAC_0",
        executor_model="deepseek-v4.1-flash-1017",
    )
    assert res["ok"] is True
    assert res["route_status"] == "OOD_UNSPANNED"
    assert res["pack_id"] is None
    assert not (ws / ".md_harness" / "active_pack.json").exists()
    agents_txt = (ws / "AGENTS.md").read_text(encoding="utf-8")
    assert "Active Domain Pack" not in agents_txt
    assert len(agents_txt.splitlines()) < 65
    contract = json.loads((ws / ".md_harness" / "task_contract.json").read_text(encoding="utf-8"))
    assert contract["schema"] == "md-gso-task-contract/1"
    assert contract["route_status"] == "OOD_UNSPANNED"
    assert contract["active_pack"] is None
    assert any("EXCLUSION_PREDICATE:" in r for r in contract["ood_reasons"])


def test_setup_smdd_task_preseals_gsr_eval_graph_gso_contract_ledger_and_proxy(
    tmp_path: Path,
) -> None:
    from adapters.smdd.run_smdd_vnext import count_reused_audit_calls
    from adapters.smdd.setup_task import build_oracle_proxy_config, compile_rules_to_gsr
    from md_harness.ledger import WorkspaceLedger
    from md_harness.verifier.gsr import evaluate_gsr_graph

    # 1. Task without numeric rules (001) emits minimal deliverable_valid VETO_GATE GSR graph.
    s1 = parse_smdd_brief(SAMPLE_001_DESC, task_id="smdd_001_O00748_0")
    g1 = compile_rules_to_gsr(s1["scorecard_rules"], rubric_id="smdd_001_O00748_0")
    assert g1["compiled"] is True
    assert len(g1["nodes"]) == 1
    assert g1["nodes"][0]["metric"] == "deliverable_valid"
    assert evaluate_gsr_graph(g1, {"deliverable_valid": True})["passed"] is True
    assert evaluate_gsr_graph(g1, {"deliverable_valid": False})["passed"] is False

    # 2. Lead optimization (004) pre-seals GSR eval_graph.json + GSO task_contract.json + WorkspaceLedger.
    brief = tmp_path / "task_004.txt"
    brief.write_text(SAMPLE_004_DESC, encoding="utf-8")
    ws = tmp_path / "ws_004"
    ws.mkdir()
    res = setup_smdd_task(
        target=ws,
        brief_path=brief,
        host="codex",
        repo_root=MOLDARWIN_ROOT,
        task_id="smdd_004_A2A_Adenosine_0",
        executor_model="deepseek-v4.1-flash-1017",
    )
    assert res["pack_id"] == "pack-lead-optimization"
    assert res["installed_executor_profile"] == "deepseek-v4.1-flash-1017"
    agents_lines = (ws / "AGENTS.md").read_text(encoding="utf-8").splitlines()
    assert len(agents_lines) < 50

    eval_graph = json.loads((ws / ".md_harness" / "eval_graph.json").read_text(encoding="utf-8"))
    assert eval_graph["schema"] == "md-gsr-graph/1"
    assert eval_graph["output_node"] == "pareto_objectives"
    pareto_node = next(n for n in eval_graph["nodes"] if n["id"] == "pareto_objectives")
    assert pareto_node["reducer"] == "lcb_worst_margin"

    contract = json.loads((ws / ".md_harness" / "task_contract.json").read_text(encoding="utf-8"))
    assert contract["schema"] == "md-gso-task-contract/1"
    assert contract["task_id"] == "smdd_004_A2A_Adenosine_0"
    assert contract["route_status"] == "SPANNED_MATCH"
    assert contract["active_pack"] == "pack-lead-optimization"
    assert contract["executor_model"] == "deepseek-v4.1-flash-1017"
    assert contract["gsr_graph_sha256"] == eval_graph["graph_sha256"]
    assert contract["budget_funnel"]["uses_oracles"] is True
    assert len(contract["postcondition_gates"]) >= 10

    ledger = WorkspaceLedger.for_workspace(ws)
    sealed = ledger.get_evaluation_contract()
    assert sealed is not None
    assert sealed["contract_sha256"] == res["contract_sha256"]
    assert sealed["contract"]["gsr_graph_sha256"] == eval_graph["graph_sha256"]

    # Unknown experimental executor model is tolerated without crashing setup_smdd_task.
    ws_unknown_exec = tmp_path / "ws_unknown_exec"
    ws_unknown_exec.mkdir()
    res_unknown = setup_smdd_task(
        target=ws_unknown_exec,
        brief_path=brief,
        host="codex",
        repo_root=MOLDARWIN_ROOT,
        task_id="smdd_004_A2A_Adenosine_0",
        executor_model="experimental-future-model",
    )
    assert res_unknown["installed_executor_profile"] is None
    assert res_unknown["executor_model"] == "experimental-future-model"

    # Proxy config includes --ledger-dir /workspace/.md_harness/ledger; hooks include --evidence-first.
    proxy_cfg = build_oracle_proxy_config()
    assert "--ledger-dir" in proxy_cfg["command"]
    idx = proxy_cfg["command"].index("--ledger-dir")
    assert proxy_cfg["command"][idx + 1] == "/workspace/.md_harness/ledger"
    hooks = build_codex_hooks_json(output_file="solution.smi")
    assert "--evidence-first" in hooks["hooks"]["Stop"][0]["hooks"][0]["command"]

    # count_reused_audit_calls counts ONLY in_flight and completed, ignoring fresh forwarded rows.
    audit_file = tmp_path / "reuse.jsonl"
    audit_file.write_text(
        "\n".join(
            [
                json.dumps({"tool": "predict_admet", "reuse": "fresh"}),
                json.dumps({"tool": "predict_admet", "reuse": "completed"}),
                json.dumps({"tool": "predict_boltz", "reuse": "fresh"}),
                json.dumps({"tool": "predict_boltz", "reuse": "in_flight"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert count_reused_audit_calls(audit_file) == 2

