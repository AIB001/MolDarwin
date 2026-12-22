"""Full-stack end-to-end through-wiring integration tests across all 4 MolDarwin loops.

Proves zero disconnected islands across:
  1. Loop 1 (Single-Task Hot Path):
     `setup_smdd_task` (GSO `task_contract.json` + sealed GSR `eval_graph.json` + EASE executor
     compilation + OOD span respect) -> `md-guard pre-tool` (`/opt/md_harness` source-read block)
     -> live `md-oracle-proxy` Unix-domain socket (dedup + zero-tax `WorkspaceLedger` commit)
     -> `md-guard stop --evidence-first` (auto-discovered GSR/scorecard + ARBITER deficit
     counterexample on block 1/2 -> allow on verified winner) -> `md-verifier audit-evidence`.
  2. Loop 2 (Cross-Pillar Active DMTA & Premise Cascade):
     `molorigin/runner.py` + `molcat/runner.py` + `prism/runner.py` (`--ledger-dir` receipt &
     artifact commit) -> `md-bridge run-campaign` (`origin-to-cat` literature & structure
     retirement -> `cat-to-prism` 3-Zone uncertainty routing & pose hypotheses -> `prism-to-cat`
     VerMem provenance, kinetic-trap falsification cascade, disagreement resolution, & Round-2
     veto gates -> Round-2 re-triage -> `Sauron` deliverable audit receipt).
  3. Loop 3 & Loop 4 (`Memory -> Physics Wiki -> Skill -> SOP -> Gandalf/RuHarness -> SIM`):
     `md-evo ingest` (auto `physics_wiki.json` distillation + `EvolveMem` blind-spot diagnosis)
     -> `md-evo extract-sop` & `md-evo recommend-tools` (`SciToolAgent-Evo` UCB1) -> `md-evo
     evolve` (mandatory `VerMem` wiki/leak gate + `SIM` `casebook.jsonl` strict block) -> `md-rsi
     record-generation` (held-out ratchet + auto `casebook.jsonl` writeback) -> `md-evo
     promote-pool` (`exploration -> exploitation`) -> `md-verifier evolve-rubric` (`RuHarness` +
     two-sided `Gandalf` calibration) -> `md-evo sesa-challenge` & `md-evo eval-stream`.
"""

from __future__ import annotations

import importlib.util
import json
import socketserver
import sys
import tempfile
import threading
from pathlib import Path

import pytest

from md_harness.bridges.cli import main as bridge_cli_main
from md_harness.evo.cli import main as evo_cli_main
from md_harness.guards.cli import main as guard_cli_main
from md_harness.guards.oracle_proxy import forward_unix_rpc, serve_unix_proxy
from md_harness.host.installer import install_profile
from md_harness.host.packs import route_domain_pack
from md_harness.host.profiles import find_repo_root
from md_harness.instruments.chem import main as chem_cli_main
from md_harness.instruments.complex import main as complex_cli_main
from md_harness.ledger.store import WorkspaceLedger
from md_harness.rsi.casebook import verify_casebook_chain
from md_harness.rsi.cli import main as rsi_cli_main
from md_harness.verifier.cli import main as verifier_cli_main
from md_harness.verifier.gsr import compile_gsr_graph

REPO_ROOT = find_repo_root()
MOL_LAB_ROOT = REPO_ROOT.parent
HAS_RDKIT = importlib.util.find_spec("rdkit") is not None


def _make_3d_explicit_h_sdf_record(
    name: str,
    *,
    smiles: str,
    score: float,
    uncertainty: float,
    protonation_state_id: str,
    pose_cluster: str,
    strain_kcal_mol: float = 1.8,
) -> str:
    """Construct a valid V2000 3D explicit-H SDF record with SD metadata tags."""
    lines = [
        name,
        "  MolDarwin3D",
        "",
        "  5  4  0  0  0  0  0  0  0  0999 V2000",
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0",
        "    1.0900    0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0",
        "   -0.3633    1.0278    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0",
        "   -0.3633   -0.5139    0.8901 H   0  0  0  0  0  0  0  0  0  0  0  0",
        "   -0.3633   -0.5139   -0.8901 H   0  0  0  0  0  0  0  0  0  0  0  0",
        "  1  2  1  0  0  0  0",
        "  1  3  1  0  0  0  0",
        "  1  4  1  0  0  0  0",
        "  1  5  1  0  0  0  0",
        "M  END",
        ">  <parent_id>",
        name,
        "",
        ">  <smiles>",
        smiles,
        "",
        ">  <score>",
        f"{score:.4f}",
        "",
        ">  <uncertainty>",
        f"{uncertainty:.4f}",
        "",
        ">  <protonation_state_id>",
        protonation_state_id,
        "",
        ">  <pose_cluster>",
        pose_cluster,
        "",
        ">  <strain_kcal_mol>",
        f"{strain_kcal_mol:.2f}",
        "",
        "$$$$",
    ]
    return "\n".join(lines) + "\n"


def _make_minimal_pdb(ligand_x_offset: float = 0.0) -> str:
    return (
        "ATOM      1  CA  ASP A  10       0.000   0.000   0.000  1.00 20.00           C\n"
        "ATOM      2  OD1 ASP A  10       1.200   0.300   0.100  1.00 20.00           O\n"
        "ATOM      3  CA  PHE A  18       4.500   0.000   0.000  1.00 20.00           C\n"
        "ATOM      4  CZ  PHE A  18       4.200   1.400   0.200  1.00 20.00           C\n"
        f"HETATM    5  N1  LIG L   1       {2.850 + ligand_x_offset:5.3f}   0.400   0.150  1.00 20.00           N\n"
        f"HETATM    6  C1  LIG L   1       {3.950 + ligand_x_offset:5.3f}   1.100   0.250  1.00 20.00           C\n"
        "END\n"
    )


def test_loop1_hotpath_gso_ease_proxy_ledger_stop_arbiter_and_sauron(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Prove the full Loop-1 single-task hot path executes end-to-end with pure MolDarwin core."""
    # 1. OOD Span Respect check: an excluded modality (PROTAC) backs off cleanly to pack_id=None
    ood_route = route_domain_pack(
        input_files=["complex.pdb", "reference.sdf"],
        brief_text=(
            "Design a PROTAC degrader given complex.pdb and reference.sdf. "
            "Optimize the following properties: cyp3a4: decrease by at least 0.1 from baseline 0.68. "
            "Output a single SMILES string to `solution.smi`."
        ),
        deliverable="solution.smi",
        repo_root=REPO_ROOT,
    )
    assert ood_route["pack_id"] is None
    assert ood_route["route_status"] == "OOD_UNSPANNED"

    # 2. Spanned lead-optimization task: compile profile + active pack + EASE executor steering,
    #    seal GSO task_contract + GSR eval_graph + scorecard_rules directly in pure core.
    route_res = route_domain_pack(
        input_files=["complex.pdb", "reference.sdf"],
        brief_text=(
            "You are given a co-folded protein-ligand complex (complex.pdb) and a reference ligand "
            "(reference.sdf). Modify the reference ligand to optimize the following properties:\n"
            "- cyp3a4: decrease by at least 0.1 from baseline 0.6800\n"
            "While holding these properties approximately constant:\n"
            "- herg: keep within 0.1 of baseline (0.5000)\n"
            "The output molecule must satisfy ALL of the following hard constraints:\n"
            "- Molecular weight: < 500 Da\n"
            "- Tanimoto similarity to reference: >= 0.7\n"
            "Output a single SMILES string to a file titled `solution.smi`.\n"
        ),
        deliverable="solution.smi",
        repo_root=REPO_ROOT,
    )
    assert route_res["pack_id"] == "pack-lead-optimization"

    ws = tmp_path / "ws"
    (ws / "complex.pdb").parent.mkdir(parents=True, exist_ok=True)
    (ws / "complex.pdb").write_text(_make_minimal_pdb(), encoding="utf-8")

    install_profile(
        "codex",
        "lead-smdd",
        ws,
        pack_name=route_res["pack_id"],
        executor_model="deepseek-v4.1-flash-1017",
        repo_root=REPO_ROOT,
    )
    agents_md = (ws / "AGENTS.md").read_text(encoding="utf-8")
    assert len(agents_md.splitlines()) < 50
    assert "Executor Steering" in agents_md
    assert "deepseek-v4.1-flash-1017" in agents_md

    scorecard_rules = {
        "schema": "md-scorecard-rules/1",
        "optimize": [{"metric": "cyp3a4", "direction": "decrease", "target": 0.58, "op": "<="}],
        "hold": [{"metric": "herg", "min": 0.40, "max": 0.60}],
        "hard": [
            {"metric": "mw", "op": "<", "target": 500.0},
            {"metric": "tanimoto_similarity", "op": ">=", "target": 0.70},
        ],
    }
    (ws / ".md_harness" / "scorecard_rules.json").write_text(
        json.dumps(scorecard_rules, indent=2) + "\n", encoding="utf-8"
    )
    gsr_graph = compile_gsr_graph(
        {
            "rubric_id": "lead_opt_e2e",
            "nodes": [
                {"id": "cyp3a4_gate", "kind": "VETO_GATE", "metric": "cyp3a4", "op": "<=", "threshold": 0.58},
                {"id": "herg_low", "kind": "VETO_GATE", "metric": "herg", "op": ">=", "threshold": 0.40},
                {"id": "herg_high", "kind": "VETO_GATE", "metric": "herg", "op": "<=", "threshold": 0.60},
                {"id": "mw_gate", "kind": "VETO_GATE", "metric": "mw", "op": "<", "threshold": 500.0},
                {"id": "sim_gate", "kind": "VETO_GATE", "metric": "tanimoto_similarity", "op": ">=", "threshold": 0.70},
            ],
        }
    )
    (ws / ".md_harness" / "eval_graph.json").write_text(
        json.dumps(gsr_graph, indent=2) + "\n", encoding="utf-8"
    )
    task_contract = {
        "schema": "md-gso-task-contract/1",
        "task_id": "lead_opt_TEST_0",
        "deliverable": {"file_path": "solution.smi"},
        "eval_graph_path": ".md_harness/eval_graph.json",
    }
    (ws / ".md_harness" / "task_contract.json").write_text(
        json.dumps(task_contract, indent=2) + "\n", encoding="utf-8"
    )

    ledger = WorkspaceLedger.for_workspace(ws)
    ledger.set_evaluation_contract(task_contract)
    sealed = ledger.get_evaluation_contract()
    assert sealed is not None
    assert sealed["contract"]["schema"] == "md-gso-task-contract/1"
    assert (ws / ".md_harness" / "eval_graph.json").is_file()

    # 3. Preflight guard blocks solver reading /opt/md_harness/src internals
    bad_hook_in = tmp_path / "pre_bad.json"
    bad_hook_in.write_text(
        json.dumps(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "sed -n '1,120p' /opt/md_harness/src/md_harness/instruments/sar.py"},
            }
        ),
        encoding="utf-8",
    )
    assert guard_cli_main(["pre-tool", "--workspace", str(ws), "--input", str(bad_hook_in)]) == 0
    pre_out = json.loads(capsys.readouterr().out)
    assert pre_out["allowed"] is False
    assert any(d["code"] == "HARNESS_SOURCE_INSPECTION_BLOCKED" for d in pre_out["defects"])

    # 4. Compiled SOP instruments (`md-complex counterexamples` & optional `md-chem funnel`)
    clash_pdb = tmp_path / "clash_complex.pdb"
    clash_pdb.write_text(_make_minimal_pdb(ligand_x_offset=-1.55), encoding="utf-8")
    assert (
        complex_cli_main(
            [
                "counterexamples",
                "--reference",
                str(ws / "complex.pdb"),
                "--candidate",
                str(clash_pdb),
                "--clash-cutoff",
                "2.2",
                "--json",
            ]
        )
        == 0
    )
    cx_out = json.loads(capsys.readouterr().out)
    assert cx_out["ok"] is True
    assert cx_out["clash_count"] >= 1

    if HAS_RDKIT:
        assert (
            chem_cli_main(
                [
                    "funnel",
                    "--smiles",
                    "c1ccccc1C(=O)Nc2ccc(F)cc2",
                    "--rules",
                    str(ws / ".md_harness" / "scorecard_rules.json"),
                    "--max-analogs",
                    "16",
                    "--top",
                    "4",
                    "--json",
                ]
            )
            == 0
        )
        funnel_out = json.loads(capsys.readouterr().out)
        assert funnel_out["ok"] is True
        assert len(funnel_out["top_k_for_oracle"]) >= 1

    # 5. Live Unix-domain `md-oracle-proxy` zero-tax commits `measured_here` into WorkspaceLedger
    bad_smi = "CC(=O)Nc1ccc(F)cc1"
    good_smi = "COc1ccc(NC(=O)C2CC2)cc1F"
    upstream_calls = {"count": 0}

    class _UpstreamHandler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            req = json.loads(self.rfile.read().decode("utf-8"))
            upstream_calls["count"] += 1
            smi = req.get("smiles", "")
            if smi == bad_smi:
                resp = {
                    "call_number": upstream_calls["count"],
                    "cyp3a4": 0.6400,  # fails <= 0.5800
                    "herg": 0.5100,
                    "mw": 310.0,
                    "tanimoto_similarity": 0.78,
                    "budget_remaining": 14,
                }
            else:
                resp = {
                    "call_number": upstream_calls["count"],
                    "cyp3a4": 0.4200,  # passes <= 0.5800
                    "herg": 0.5200,  # passes [0.40, 0.60]
                    "mw": 342.0,  # passes < 500
                    "tanimoto_similarity": 0.81,  # passes >= 0.70
                    "budget_remaining": 13,
                }
            self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))

    with tempfile.TemporaryDirectory(dir="/tmp") as sock_dir:
        sock_root = Path(sock_dir)
        upstream_sock = sock_root / "up.sock"
        listen_sock = sock_root / "proxy.sock"
        audit_log = ws / ".md_harness" / "oracle_proxy_reuse.jsonl"

        with socketserver.ThreadingUnixStreamServer(str(upstream_sock), _UpstreamHandler) as up_srv:
            t = threading.Thread(target=up_srv.serve_forever, daemon=True)
            t.start()
            try:
                with serve_unix_proxy(
                    listen_sock,
                    upstream_sock,
                    audit_log=audit_log,
                    dedup_tools=("predict_admet",),
                    ledger_dir=ledger.root,
                ) as proxy:
                    r1 = forward_unix_rpc(listen_sock, {"tool": "predict_admet", "smiles": bad_smi})
                    r1_dup = forward_unix_rpc(
                        listen_sock, {"tool": "predict_admet", "smiles": bad_smi}
                    )
                    r2 = forward_unix_rpc(
                        listen_sock, {"tool": "predict_admet", "smiles": good_smi}
                    )
                    assert r1["cyp3a4"] == 0.64
                    assert r1_dup["reused"] == "completed"
                    assert r2["cyp3a4"] == 0.42
                    assert upstream_calls["count"] == 2
                    assert proxy.stats()["ledger_commits"] >= 2
            finally:
                up_srv.shutdown()
                t.join(timeout=2.0)

    # Confirm Zero-Tax Hooked Memory populated WorkspaceLedger automatically
    assert len(ledger.list_candidates()) == 2
    assert len(ledger.list_measurements(evidence_class="measured_here", view="active")) >= 8

    # 6. Solver writes failing draft `solution.smi` -> Stop gate auto-discovers GSR & ledger
    #    and blocks with an exact ARBITER numeric deficit counterexample!
    sol_path = ws / "solution.smi"
    sol_path.write_text(bad_smi + "\n", encoding="utf-8")
    stop_state = tmp_path / "guard_state"
    stop_in = tmp_path / "stop_in.json"
    stop_in.write_text(json.dumps({"session_id": "e2e_s1", "cwd": str(ws)}), encoding="utf-8")

    assert (
        guard_cli_main(
            [
                "stop",
                "--workspace",
                str(ws),
                "--deliverable",
                "solution.smi",
                "--state-dir",
                str(stop_state),
                "--evidence-first",
                "--input",
                str(stop_in),
            ]
        )
        == 0
    )
    stop_block = json.loads(capsys.readouterr().out)
    assert stop_block["allowed"] is False
    assert "cyp3a4" in stop_block["reason"]
    assert stop_block.get("counterexamples")

    # 7. Solver updates `solution.smi` to verified winner -> Stop gate allows & Sauron verifies!
    sol_path.write_text(good_smi + "\n", encoding="utf-8")
    assert (
        guard_cli_main(
            [
                "stop",
                "--workspace",
                str(ws),
                "--deliverable",
                "solution.smi",
                "--state-dir",
                str(stop_state),
                "--evidence-first",
                "--input",
                str(stop_in),
            ]
        )
        == 0
    )
    stop_allow = json.loads(capsys.readouterr().out)
    assert stop_allow["allowed"] is True

    assert (
        verifier_cli_main(
            [
                "audit-evidence",
                "--deliverable",
                str(sol_path),
                "--ledger-dir",
                str(ledger.root),
                "--json",
            ]
        )
        == 0
    )
    sauron_receipt = json.loads(capsys.readouterr().out)
    assert sauron_receipt["schema"] == "md-evidence-receipt/1"
    assert sauron_receipt["passed"] is True


def test_loop2_cross_pillar_active_dmta_campaign_and_runner_ledger_commits(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Prove MolOrigin -> MolCat (3-Zone) -> PRISM (falsification cascade) -> Round-2 DMTA loop."""
    if str(MOL_LAB_ROOT) not in sys.path:
        sys.path.insert(0, str(MOL_LAB_ROOT))
    from molcat import runner as molcat_runner
    from molorigin import runner as molorigin_runner
    from prism import runner as prism_runner

    shared_ledger_dir = tmp_path / "campaign_ledger"
    ledger = WorkspaceLedger(shared_ledger_dir)
    ledger.init()

    # 1. Execute real pillar runner CLIs with `--ledger-dir` and verify receipts auto-commit
    fake_origin_bin = tmp_path / "fake_molorigin.py"
    fake_origin_bin.write_text(
        'import json\nprint(json.dumps({"ok": True, "sources_checked": 4}))\n',
        encoding="utf-8",
    )
    origin_out = tmp_path / "origin_probe_run"
    assert (
        molorigin_runner.main(
            [
                "probe",
                "--output-dir",
                str(origin_out),
                "--cli-bin",
                f"{sys.executable} {fake_origin_bin}",
                "--ledger-dir",
                str(shared_ledger_dir),
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()

    # Stage a MolOrigin target bundle with one active crystal structure, one retired structure,
    # and two starting series compounds.
    bundle_dir = tmp_path / "origin_bundle"
    exp_dir = bundle_dir / "structures" / "experimental"
    rec_pdb = exp_dir / "aligned" / "TGT_KINASE" / "PDB_ACTIVE_1_ref.pdb"
    rec_pdb.parent.mkdir(parents=True)
    rec_pdb.write_text(_make_minimal_pdb(), encoding="utf-8")
    (bundle_dir / "run.json").write_text(
        json.dumps({"targets": ["TGT_KINASE"], "mode": "inhibitor"}), encoding="utf-8"
    )
    (bundle_dir / "dossier.json").write_text(
        json.dumps(
            {
                "target": "TGT_KINASE",
                "activities": [
                    {
                        "candidate_id": "cand_winner",
                        "ki_nm": 42.0,
                        "assay_type": "biochemical",
                        "structure_id": "PDB_ACTIVE_1",
                        "pmid": "11223344",
                    },
                    {
                        "candidate_id": "cand_trap",
                        "ic50_nm": 85.0,
                        "assay_type": "cellular",
                        "structure_id": "PDB_OBSOLETE_0",
                        "pmid": "22334455",
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (exp_dir / "index.json").write_text(
        json.dumps(
            {
                "structures": [
                    {
                        "pdb_id": "PDB_ACTIVE_1",
                        "status": "pdb_written",
                        "resolution_angstrom": [1.75],
                    },
                    {
                        "pdb_id": "PDB_OBSOLETE_0",
                        "status": "obsolete",
                        "superseded_by": "PDB_ACTIVE_1",
                        "reason": "superseded apo mutant crystal",
                    },
                ],
                "alignments": [
                    {
                        "accession": "TGT_KINASE",
                        "pdb_id": "PDB_ACTIVE_1",
                        "status": "reference",
                        "rmsd_angstrom": 0.0,
                        "file": "aligned/TGT_KINASE/PDB_ACTIVE_1_ref.pdb",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (bundle_dir / "compounds").mkdir(parents=True)
    (bundle_dir / "compounds" / "index.json").write_text(
        json.dumps(
            {
                "compounds": [
                    {
                        "candidate_id": "cand_winner",
                        "rdkit_smiles": "COc1ccc(NC(=O)C2CC2)cc1F",
                        "identity_status": "resolved",
                    },
                    {
                        "candidate_id": "cand_trap",
                        "rdkit_smiles": "CN(C)c1ccc(C(=O)Nc2ccccc2)cc1",
                        "identity_status": "resolved",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    # 2. MolCat Round-1 3D explicit-H candidates across all 3 statistical uncertainty zones:
    #    - cand_high_conf: score=9.2 +/- 0.15 -> accept_high_conf
    #    - cand_winner:    score=7.6 +/- 0.90 -> escalate_high_fidelity (sent to PRISM)
    #    - cand_trap:      score=7.5 +/- 0.95 -> escalate_high_fidelity (sent to PRISM, kinetic trap!)
    #    - cand_low:       score=4.1 +/- 0.20 -> reject_cheap
    r1_sdf = tmp_path / "molcat_round1.sdf"
    r1_sdf.write_text(
        "".join(
            [
                _make_3d_explicit_h_sdf_record(
                    "cand_high_conf",
                    smiles="Cc1cc(F)ccc1NC(=O)C1CC1",
                    score=9.2,
                    uncertainty=0.15,
                    protonation_state_id="prot_neutral_A",
                    pose_cluster="cluster_canonical",
                ),
                _make_3d_explicit_h_sdf_record(
                    "cand_winner",
                    smiles="COc1ccc(NC(=O)C2CC2)cc1F",
                    score=7.6,
                    uncertainty=0.90,
                    protonation_state_id="prot_neutral_A",
                    pose_cluster="cluster_canonical",
                ),
                _make_3d_explicit_h_sdf_record(
                    "cand_trap",
                    smiles="CN(C)c1ccc(C(=O)Nc2ccccc2)cc1",
                    score=7.5,
                    uncertainty=0.95,
                    protonation_state_id="prot_tautomer_BAD",
                    pose_cluster="cluster_flipped_trap",
                    strain_kcal_mol=5.4,
                ),
                _make_3d_explicit_h_sdf_record(
                    "cand_low",
                    smiles="CCCCCCCC",
                    score=4.1,
                    uncertainty=0.20,
                    protonation_state_id="prot_apolar",
                    pose_cluster="cluster_surface",
                ),
            ]
        ),
        encoding="utf-8",
    )

    # Verify MolCat & PRISM runner `--ledger-dir` commits too
    molcat_lib = tmp_path / "lib.smi"
    molcat_lib.write_text("COc1ccc(NC(=O)C2CC2)cc1F\tcand_winner\n", encoding="utf-8")
    molcat_spec = tmp_path / "filter_spec.json"
    molcat_spec.write_text(
        json.dumps(
            {
                "name": "e2e-triage",
                "library": {"path": str(molcat_lib), "format": "delimited"},
                "filters": [
                    {"id": "mw", "plugin": "descriptor.rdkit_properties@0.1.0", "max": 550.0}
                ],
                "finalize": {"export_format": "sdf"},
            }
        ),
        encoding="utf-8",
    )
    fake_molcat_bin = tmp_path / "fake_molcat.py"
    fake_molcat_bin.write_text(
        'import json\nprint(json.dumps({"ok": True, "passed_count": 1}))\n',
        encoding="utf-8",
    )
    assert (
        molcat_runner.main(
            [
                "--spec",
                str(molcat_spec),
                "--workspace",
                str(tmp_path / "molcat_run"),
                "--skip-doctor",
                "--cli-bin",
                f"{sys.executable} {fake_molcat_bin}",
                "--ledger-dir",
                str(shared_ledger_dir),
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()

    prism_stage_dir = tmp_path / "prism_md_stage"
    prism_stage_dir.mkdir()
    (prism_stage_dir / "prefix_metrics.json").write_text(
        json.dumps(
            {
                "fmax": 420.0,
                "temperature_k": 300.2,
                "target_temperature_k": 300.0,
                "temperature_std_k": 2.5,
                "density_kg_m3": 1012.0,
                "ligand_rmsd_angstrom": 1.4,
                "adjacent_lambda_overlap": 0.18,
            }
        ),
        encoding="utf-8",
    )
    assert (
        prism_runner.main(
            [
                "check-prefix",
                "--output-dir",
                str(prism_stage_dir),
                "--stage",
                "all",
                "--ledger-dir",
                str(shared_ledger_dir),
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert len(ledger.list_receipts()) >= 3

    # 3. PRISM physics results:
    #    - cand_winner converges cleanly with strong ΔΔG = -2.1 kcal/mol & stable 0.9 Å RMSD
    #    - cand_trap unbinds (RMSD = 4.6 Å > 3.5 Å) + unfavorable ΔΔG = +2.3 kcal/mol -> FALSIFIED!
    prism_summary = tmp_path / "prism_fep_summary.json"
    prism_summary.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "parent_id": "cand_winner",
                        "converged": True,
                        "ddg_kcal_mol": -2.10,
                        "ddg_err_kcal_mol": 0.25,
                        "hysteresis_kcal_mol": 0.35,
                        "phase_space_overlap": 0.22,
                        "ligand_rmsd_angstrom": 0.92,
                        "contact_occupancy": 0.88,
                        "premise_scope": {
                            "protonation_state_id": "prot_neutral_A",
                            "pose_cluster": "cluster_canonical",
                        },
                    },
                    {
                        "parent_id": "cand_trap",
                        "converged": True,
                        "ddg_kcal_mol": 2.30,
                        "ddg_err_kcal_mol": 0.40,
                        "hysteresis_kcal_mol": 0.60,
                        "phase_space_overlap": 0.14,
                        "ligand_rmsd_angstrom": 4.60,
                        "contact_occupancy": 0.12,
                        "premise_scope": {
                            "protonation_state_id": "prot_tautomer_BAD",
                            "pose_cluster": "cluster_flipped_trap",
                        },
                    },
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Round-2 candidate pool contains a fresh analog sharing the falsified premise `prot_tautomer_BAD`
    # plus a clean Round-2 analog on `prot_neutral_A`.
    r2_sdf = tmp_path / "molcat_round2.sdf"
    r2_sdf.write_text(
        "".join(
            [
                _make_3d_explicit_h_sdf_record(
                    "cand_r2_same_bad_tautomer",
                    smiles="CN(C)c1ccc(C(=O)Nc2ccc(Cl)cc2)cc1",
                    score=8.6,
                    uncertainty=0.20,
                    protonation_state_id="prot_tautomer_BAD",
                    pose_cluster="cluster_flipped_trap",
                ),
                _make_3d_explicit_h_sdf_record(
                    "cand_r2_clean_lead",
                    smiles="COc1ccc(NC(=O)C2CCC2)cc1F",
                    score=8.9,
                    uncertainty=0.18,
                    protonation_state_id="prot_neutral_A",
                    pose_cluster="cluster_canonical",
                ),
            ]
        ),
        encoding="utf-8",
    )

    # 4. Run full `md-bridge run-campaign` CLI over the shared ledger!
    campaign_out = tmp_path / "dmta_campaign_out"
    rc = bridge_cli_main(
        [
            "run-campaign",
            "--output-dir",
            str(campaign_out),
            "--ledger-dir",
            str(shared_ledger_dir),
            "--origin-bundle",
            str(bundle_dir),
            "--round1-input",
            str(r1_sdf),
            "--receptor",
            str(rec_pdb),
            "--prism-summary",
            str(prism_summary),
            "--round2-input",
            str(r2_sdf),
            "--route-uncertainty",
            "--score-key",
            "score",
            "--uncertainty-key",
            "uncertainty",
            "--pass-threshold",
            "8.0",
            "--fail-threshold",
            "5.5",
            "--json",
        ]
    )
    assert rc == 0
    camp = json.loads(capsys.readouterr().out)
    assert camp["ok"] is True
    assert camp["schema"] == "md-dmta-campaign/1"

    # Verify 3-Zone Uncertainty split on Round 1
    routing = camp["stages"]["cat_to_prism_round1"]["uncertainty_routing"]
    assert "cand_high_conf" in routing["accept_high_conf_ids"]
    assert "cand_winner" in routing["prism_escalation_ids"]
    assert "cand_trap" in routing["prism_escalation_ids"]
    assert "cand_low" in routing["reject_cheap_ids"]

    # Verify active falsification cascade retired `cand_trap` AND blocked `cand_r2_same_bad_tautomer`!
    hyp_trap = ledger.get_hypothesis("hyp_pose_cand_trap")
    assert hyp_trap is not None and hyp_trap.status == "falsified"
    retirements = ledger.list_retirements()
    assert any(r.premise_value == "PDB_OBSOLETE_0" for r in retirements)
    assert any(
        r.premise_value in ("prot_tautomer_BAD", "cluster_flipped_trap") for r in retirements
    )

    final_ids = set(camp["survivor_ids"])
    assert "cand_winner" in final_ids
    assert "cand_high_conf" in final_ids
    assert "cand_r2_clean_lead" in final_ids
    assert "cand_trap" not in final_ids
    assert "cand_r2_same_bad_tautomer" not in final_ids
    assert "cand_low" not in final_ids

    # Independent Sauron deliverable verification passed!
    assert camp["sauron_receipt"]["passed"] is True


def test_loop3_and_loop4_wiki_sop_vermem_casebook_gandalf_ruharness_sesa_circuit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Prove the complete second-order evolution & co-evolving verifier loop end-to-end."""
    # Stage an isolated copy of repo packs/profiles/skills so we mutate cleanly in tmp_path
    fake_repo = tmp_path / "moldarwin_repo"
    for folder in ("profiles", "skills", "packs"):
        src_dir = REPO_ROOT / folder
        dst_dir = fake_repo / folder
        import shutil

        shutil.copytree(src_dir, dst_dir)

    # 1. Validate all 5 seeded `physics_wiki.json` files link cleanly to playbooks
    for pack_id in (
        "pack-ligand-sar",
        "pack-pocket-mapping",
        "pack-scaffold-hopping",
        "pack-lead-optimization",
        "pack-fbdd",
    ):
        assert (
            evo_cli_main(
                ["wiki", "--pack", pack_id, "--validate", "--repo-root", str(fake_repo), "--json"]
            )
            == 0
        )
        w_out = json.loads(capsys.readouterr().out)
        assert w_out["ok"] is True
        assert w_out["entry_count"] >= 3

    # 2. Simulate two failed run trajectories containing:
    #    (a) an unexplained novel solver error (`SOLVER_METAL_VALENCE_COLLAPSE`) -> triggers EvolveMem
    #        retriever blind-spot diagnosis + Physics Wiki distillation;
    #    (b) AST-identical scratch helper scripts (with renamed variables) across 2 tasks -> triggers
    #        `md-evo extract-sop` discovery!
    run_dir = tmp_path / "sim_run"
    script_tmpl_a = (
        "import json\nfrom pathlib import Path\n"
        "def rank_ batch_X(rows_in, cutoff_val):\n"
        "    kept = []\n"
        "    for item in rows_in:\n"
        "        margin = float(item.get('score', 0.0)) - cutoff_val\n"
        "        if margin >= 0.05 and not item.get('alert'):\n"
        "            kept.append((margin, item['id']))\n"
        "    kept.sort(reverse=True)\n"
        "    Path('shortlist.json').write_text(json.dumps(kept[:5]))\n"
        "    return len(kept)\n"
    ).replace("rank_ batch_X", "rank_batch_alpha")
    script_tmpl_b = (
        script_tmpl_a.replace("rank_batch_alpha", "select_top_beta")
        .replace("rows_in", "candidates")
        .replace("cutoff_val", "min_thr")
        .replace("kept", "winners")
    )

    results_lines: list[str] = []
    for idx, (tid, script_code) in enumerate(
        [("smdd_004_T1_0", script_tmpl_a), ("smdd_004_T2_0", script_tmpl_b)], start=1
    ):
        ws_dir = run_dir / "work" / "md_vnext_lead_smdd" / tid / "workspace"
        log_dir = run_dir / "work" / "md_vnext_lead_smdd" / tid / "logs"
        ws_dir.mkdir(parents=True)
        log_dir.mkdir(parents=True)
        (ws_dir / f"helper_{idx}.py").write_text(script_code, encoding="utf-8")
        (log_dir / "primary.events.jsonl").write_text(
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {
                        "type": "command_execution",
                        "command": f"python helper_{idx}.py",
                        "exit_code": 0,
                        "aggregated_output": (
                            "SOLVER_METAL_VALENCE_COLLAPSE coordination octahedron distorted"
                        ),
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        results_lines.append(
            json.dumps(
                {
                    "arm": "md_vnext_lead_smdd",
                    "task_id": tid,
                    "status": "failed",
                    "passed": False,
                    "wall_s": 180.0,
                    "admet_calls": 4,
                    "boltz_calls": 1,
                    "error": "SOLVER_METAL_VALENCE_COLLAPSE coordination octahedron distorted",
                }
            )
        )
    (run_dir / "results.jsonl").write_text("\n".join(results_lines) + "\n", encoding="utf-8")

    # Ingest runs -> distills blind-spot into physics_wiki.json & diagnoses retriever blind spot
    assert (
        evo_cli_main(
            [
                "ingest",
                "--pack",
                "pack-lead-optimization",
                "--variant",
                "gen1_obs",
                "--run-dir",
                str(run_dir),
                "--repo-root",
                str(fake_repo),
                "--json",
            ]
        )
        == 0
    )
    ing_out = json.loads(capsys.readouterr().out)
    assert ing_out["ok"] is True
    assert ing_out["wiki_update"]["entries_after"] >= ing_out["wiki_update"]["entries_before"]
    assert ing_out["reflection"]["retriever_diagnosis"]["blind_spot_detected"] is True

    # Extract recurring AST-normalized SOP candidate + query SciToolAgent-Evo UCB ontology
    assert (
        evo_cli_main(
            [
                "extract-sop",
                str(run_dir / "work" / "md_vnext_lead_smdd" / "smdd_004_T1_0" / "workspace" / "helper_1.py"),
                str(run_dir / "work" / "md_vnext_lead_smdd" / "smdd_004_T2_0" / "workspace" / "helper_2.py"),
                "--min-task-support",
                "2",
                "--min-lines",
                "8",
                "--json",
            ]
        )
        == 0
    )
    sop_out = json.loads(capsys.readouterr().out)
    assert len(sop_out["candidates"]) == 1
    assert sop_out["candidates"][0]["interface"]["param_count"] <= 6

    assert (
        evo_cli_main(
            [
                "recommend-tools",
                "--artifact",
                "complex.pdb",
                "--artifact",
                "reference.sdf",
                "--json",
            ]
        )
        == 0
    )
    rec_tools = json.loads(capsys.readouterr().out)
    assert rec_tools["ok"] is True
    assert rec_tools["count"] >= 3

    # 3. Mandatory VerMem Gate on `md-evo evolve`:
    #    - Blocks target leakage (`DHODH_7`) or unknown `knowledge_refs` (`rc=1`);
    #    - Admits a valid `exploration` stepping-stone bullet referencing `physics_wiki.json`.
    bad_delta = tmp_path / "bad_delta.json"
    bad_delta.write_text(
        json.dumps(
            [
                {
                    "op": "ADD",
                    "id": "pr_leaked",
                    "section": "principle",
                    "pool": "exploration",
                    "text": "Special rule tuned for DHODH_7.",
                    "knowledge_refs": ["nonexistent_wiki_entry"],
                }
            ]
        ),
        encoding="utf-8",
    )
    assert (
        evo_cli_main(
            [
                "evolve",
                "--pack",
                "pack-lead-optimization",
                "--new-variant",
                "gen2_bad",
                "--delta-file",
                str(bad_delta),
                "--repo-root",
                str(fake_repo),
                "--json",
            ]
        )
        == 1
    )
    bad_ev = json.loads(capsys.readouterr().out)
    assert bad_ev["vermem_blocked"] is True

    wiki_entries = json.loads(
        (fake_repo / "packs" / "pack-lead-optimization" / "physics_wiki.json").read_text(
            encoding="utf-8"
        )
    )["entries"]
    valid_wiki_id = wiki_entries[0]["entry_id"]

    good_delta = tmp_path / "good_delta.json"
    good_delta.write_text(
        json.dumps(
            [
                {
                    "op": "ADD",
                    "id": "pr_metal_chelation_guard",
                    "section": "principle",
                    "pool": "exploration",
                    "text": "Pre-check coordination geometry before scoring metal-adjacent analogs.",
                    "precondition": "metal cofactor within 4.0 A of pocket",
                    "postcondition": "donor geometry preserved without steric clash",
                    "knowledge_refs": [valid_wiki_id],
                }
            ]
        ),
        encoding="utf-8",
    )
    assert (
        evo_cli_main(
            [
                "evolve",
                "--pack",
                "pack-lead-optimization",
                "--new-variant",
                "gen2_step",
                "--delta-file",
                str(good_delta),
                "--repo-root",
                str(fake_repo),
                "--json",
            ]
        )
        == 0
    )
    good_ev = json.loads(capsys.readouterr().out)
    assert good_ev["ok"] is True

    # 4. Held-out RSI ratchet -> auto-writes causal decision to `SIM` `casebook.jsonl`
    #    An unrelated lineage verdict cannot promote an unsupported exploration bullet.
    base_ep_dir = tmp_path / "heldout_base"
    cand_ep_dir = tmp_path / "heldout_cand"
    base_ep_dir.mkdir()
    cand_ep_dir.mkdir()
    for idx in range(3):
        tid = f"smdd_004_HELD_{idx}"
        base_pass = idx == 0
        cand_pass = True
        for folder, passed_flag in ((base_ep_dir, base_pass), (cand_ep_dir, cand_pass)):
            (folder / f"{tid}.json").write_text(
                json.dumps(
                    {
                        "schema": "md-episode/1",
                        "episode_id": f"{folder.name}_{tid}",
                        "harness_version": "0.1.0",
                        "profile": "lead-smdd",
                        "task_id": tid,
                        "status": "passed" if passed_flag else "failed",
                        "passed": passed_flag,
                        "cost": {"wall_s": 120.0},
                        "deliverable_sha256": "b" * 64,
                        "failures": [] if passed_flag else ["grade_failed"],
                        "trace_path": "/tmp/t.jsonl",
                    }
                ),
                encoding="utf-8",
            )

    assert (
        rsi_cli_main(
            [
                "record-generation",
                "--pack",
                "pack-lead-optimization",
                "--generation",
                "gen2",
                "--diagnosis",
                "Metal coordination pre-check eliminated false-positive drift",
                "--mutation-b",
                "Added pr_metal_chelation_guard",
                "--no-update-pack",
                "--baseline",
                str(base_ep_dir),
                "--candidate",
                str(cand_ep_dir),
                "--claims-verified",
                "--evidence",
                "pytest_e2e_green",
                "--problem-class",
                "metal_coordination_drift",
                "--model",
                "deepseek-v4.1-flash-1017",
                "--repo-root",
                str(fake_repo),
                "--json",
            ]
        )
        == 0
    )
    rgen_out = json.loads(capsys.readouterr().out)
    assert rgen_out["record"]["verdict"] == "ADMIT"
    assert rgen_out["casebook_record"]["verdict"] == "ADMIT"
    cb_chain = verify_casebook_chain(fake_repo / "packs" / "casebook.jsonl")
    assert cb_chain["valid"] is True

    assert (
        evo_cli_main(
            [
                "promote-pool",
                "--pack",
                "pack-lead-optimization",
                "--bullet-id",
                "pr_metal_chelation_guard",
                "--new-variant",
                "gen2",
                "--repo-root",
                str(fake_repo),
                "--json",
            ]
        )
        == 1
    )
    prom_out = json.loads(capsys.readouterr().out)
    assert "positive net credit and evidence" in prom_out["error"]
    assert "pr_metal_chelation_guard" not in (fake_repo / "packs/pack-lead-optimization/SKILL.md").read_text()

    # 5. Co-Evolving Verifier (`Gandalf` two-sided anchor calibration + `RuHarness` escape fix)
    #    & `SESA` weak-boundary challenge generation + `EvoLink-Bench` stream audit!
    assert verifier_cli_main(["gandalf-eval", "--json"]) == 0
    gandalf_out = json.loads(capsys.readouterr().out)
    assert gandalf_out["calibrated"] is True
    assert gandalf_out["deadlock_risk"] is False
    assert gandalf_out["reward_hacking_risk"] is False

    assert (
        evo_cli_main(
            [
                "sesa-challenge",
                "--pack",
                "pack-lead-optimization",
                "--repo-root",
                str(fake_repo),
                "--json",
            ]
        )
        == 0
    )
    sesa_out = json.loads(capsys.readouterr().out)
    assert sesa_out["challenge_count"] >= 1

    stream_file = tmp_path / "stream.json"
    stream_file.write_text(
        json.dumps(
            [
                {"episode_id": "e1", "task_id": "t1", "passed": True, "active_retired_leaks": 0},
                {"episode_id": "e2", "task_id": "t2", "passed": True, "active_retired_leaks": 0},
            ]
        ),
        encoding="utf-8",
    )
    assert (
        evo_cli_main(["eval-stream", "--stream", str(stream_file), "--fail-on-contamination", "--json"])
        == 0
    )
    stream_out = json.loads(capsys.readouterr().out)
    assert stream_out["contamination_verdict"] == "CLEAN_ISOLATION"
