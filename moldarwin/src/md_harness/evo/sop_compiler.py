"""SOP programmatic compiler, AST clone deduplicator, LOTS counterfactual attribution, and SciToolAgent-Evo ontology.

Implements Loop 3 progressive compilation (Memory -> Physics Wiki -> Skill -> SOP Tool):
  1. AST-normalized Python scratch-script fingerprinting & clone discovery across tasks.
  2. MCP-GRANITE interface granularity gating & mounted-instrument deduplication.
  3. True counterfactual tool attribution (paired/ablated or stratified LOTS).
  4. Typed DAG scientific tool ontology across MolOrigin, MolCat, PRISM, and md-* instruments
     with UCB exploration-exploitation recommendation.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import json
import math
import re
import textwrap
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SOP_CANDIDATE_SCHEMA = "md-sop-candidate/1"
SOP_EXTRACTION_SCHEMA = "md-sop-extraction/1"
COUNTERFACTUAL_TOOL_SCHEMA = "md-counterfactual-tool-value/1"
TOOL_ONTOLOGY_SCHEMA = "md-tool-ontology/1"

VALID_CAUSAL_VERDICTS: tuple[str, ...] = (
    "ESSENTIAL",
    "HELPFUL",
    "NEUTRAL_PRUNE",
    "HARMFUL_PRUNE",
)

VALID_FIDELITY_TIERS: tuple[str, ...] = (
    "L0_deterministic",
    "L1_heuristic_ml",
    "L2_physics_3d",
    "L3_alchemical_fep",
)

VALID_REVERSIBILITY_CLASSES: tuple[str, ...] = ("R0", "R1", "R2", "R3")

_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins)) | frozenset({"Path"})
_MD_CLI_RE = re.compile(r"\b(md-(?:chem|complex|pocket|sar|fragment)(?:\s+[a-z][a-z0-9_-]*)?)\b")
_HEREDOC_PY_RE = re.compile(
    r"python3?\s+(?:-\s*)?<<['\"]?([A-Za-z0-9_]+)['\"]?\n(.*?)\n\1\b",
    re.DOTALL,
)
_INLINE_PY_C_RE = re.compile(r"""python3?\s+-c\s+(['"])(.*?)\1""", re.DOTALL)
_FLAG_EXTRACT_RE = re.compile(r"--[A-Za-z0-9][A-Za-z0-9_-]*")

# Already-mounted CLI instrument capabilities used to deduplicate trivial wrapper clones.
KNOWN_INSTRUMENT_CAPABILITIES: dict[str, dict[str, Any]] = {
    "md-chem profile": {
        "pillar": "instruments",
        "cli_token": "md-chem profile",
        "signature_calls": frozenset(
            {
                "MolWt",
                "MolLogP",
                "CalcTPSA",
                "FilterCatalog",
                "TanimotoSimilarity",
                "GetScaffoldForMol",
            }
        ),
        "summary": "RDKit validity, physicochemical descriptors, PAINS/Brenk alerts, and reference Tanimoto/Murcko MCS.",
    },
    "md-chem scorecard": {
        "pillar": "instruments",
        "cli_token": "md-chem scorecard",
        "signature_calls": frozenset(),
        "summary": "Pure-math constraint & hold-constant normalized margin calculator.",
    },
    "md-chem mmp": {
        "pillar": "instruments",
        "cli_token": "md-chem mmp",
        "signature_calls": frozenset({"FindMCS", "GetSubstructMatch", "TanimotoSimilarity"}),
        "summary": "Matched Molecular Pair delta attribution & 2-/3-site orthogonal Pareto combinations.",
    },
    "md-chem analogs": {
        "pillar": "instruments",
        "cli_token": "md-chem analogs",
        "signature_calls": frozenset({"ReactionFromSmarts", "RunReactants"}),
        "summary": "SMARTS medicinal-chemistry bioisostere and analog enumerator.",
    },
    "md-chem funnel": {
        "pillar": "instruments",
        "cli_token": "md-chem funnel",
        "signature_calls": frozenset(
            {"ReactionFromSmarts", "RunReactants", "FilterCatalog", "FindMCS", "TanimotoSimilarity"}
        ),
        "summary": "Compiled SOP: analog enumeration + hard-gate filtering + orthogonal edit-site clustering + ARBITER counterexamples.",
    },
    "md-complex interactions": {
        "pillar": "instruments",
        "cli_token": "md-complex interactions",
        "signature_calls": frozenset({"PDBComplex"}),
        "summary": "7-class 3D protein-ligand interaction fingerprint (PLIP or pure-Python 3D).",
    },
    "md-complex diff": {
        "pillar": "instruments",
        "cli_token": "md-complex diff",
        "signature_calls": frozenset(),
        "summary": "Reference vs candidate 3D IFP Jaccard comparison across single poses or ensembles.",
    },
    "md-complex pose-rmsd": {
        "pillar": "instruments",
        "cli_token": "md-complex pose-rmsd",
        "signature_calls": frozenset({"GetBestRMS", "CalcRMS", "AlignMol"}),
        "summary": "Pocket C-alpha-aligned and Horn quaternion Kabsch fragment heavy-atom RMSD.",
    },
    "md-complex boltz-spec": {
        "pillar": "instruments",
        "cli_token": "md-complex boltz-spec",
        "signature_calls": frozenset(),
        "summary": "Boltz-2 YAML/JSON co-folding specification generator.",
    },
    "md-complex screen-hops": {
        "pillar": "instruments",
        "cli_token": "md-complex screen-hops",
        "signature_calls": frozenset({"EmbedMultipleConfs", "GetCrippenO3A", "MMFFOptimizeMolecule"}),
        "summary": "Rigid 3D CrippenO3A alignment and local IFP Jaccard pre-screening for scaffold hops.",
    },
    "md-complex counterexamples": {
        "pillar": "instruments",
        "cli_token": "md-complex counterexamples",
        "signature_calls": frozenset(),
        "summary": "Compiled SOP: 3D pose steric clash, lost anchor, and excess-contact ARBITER counterexample auditor.",
    },
    "md-pocket cavity": {
        "pillar": "instruments",
        "cli_token": "md-pocket cavity",
        "signature_calls": frozenset(),
        "summary": "Connected 3D binding cavity grid, hotspot NMS, and intramolecular salt-bridge gating.",
    },
    "md-pocket vectors": {
        "pillar": "instruments",
        "cli_token": "md-pocket vectors",
        "signature_calls": frozenset(),
        "summary": "Holo ligand exit-vector ray casting and unobstructed pocket growth clearance.",
    },
    "md-sar contrast": {
        "pillar": "instruments",
        "cli_token": "md-sar contrast",
        "signature_calls": frozenset(),
        "summary": "Active vs inactive chemotype clustering and discriminating pharmacophore pair extraction.",
    },
    "md-sar benchmark": {
        "pillar": "instruments",
        "cli_token": "md-sar benchmark",
        "signature_calls": frozenset(),
        "summary": "Leave-one-scaffold-out out-of-fold SAR baseline benchmark.",
    },
    "md-sar validate": {
        "pillar": "instruments",
        "cli_token": "md-sar validate",
        "signature_calls": frozenset(),
        "summary": "Isolated subprocess SAR classifier validation with bioisosteric perturbations and 65-drug decoys.",
    },
    "md-fragment geometry": {
        "pillar": "instruments",
        "cli_token": "md-fragment geometry",
        "signature_calls": frozenset(),
        "summary": "Crystal fragment exit-vector gap distance, dihedral geometry, and bridge clash check.",
    },
    "md-fragment screen": {
        "pillar": "instruments",
        "cli_token": "md-fragment screen",
        "signature_calls": frozenset({"ConstrainedEmbed"}),
        "summary": "Constrained 3D fragment linking/growing pre-screen for strain, clashes, and unique match hygiene.",
    },
    "md-fragment check-incorporation": {
        "pillar": "instruments",
        "cli_token": "md-fragment check-incorporation",
        "signature_calls": frozenset(),
        "summary": "Exact fragment substructure incorporation and duplicate-match risk audit.",
    },
}


# ---------------------------------------------------------------------------
# 1. AST-Normalized Scratch Script Fingerprinting & SOP Extraction
# ---------------------------------------------------------------------------


def _strip_docstring_stmts(body: list[ast.stmt]) -> list[ast.stmt]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def _resolve_attr_chain(node: ast.AST, alias_map: Mapping[str, str]) -> str | None:
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        root = alias_map.get(cur.id, cur.id)
        parts.append(root)
        return ".".join(reversed(parts))
    if parts:
        return ".".join(reversed(parts))
    return None


class _CanonicalASTNormalizer(ast.NodeTransformer):
    """Canonicalize variable/function/arg identifiers while preserving imports, calls, and control flow."""

    def __init__(self) -> None:
        super().__init__()
        self.imported_modules: set[str] = set()
        self.alias_map: dict[str, str] = {}
        self.call_chains: list[str] = []
        self.cli_invocations: set[str] = set()
        self.control_flow: list[str] = []
        self.function_param_counts: list[int] = []
        self.argparse_flag_count: int = 0
        self.sys_argv_indices: set[int] = set()

        self._var_map: dict[str, str] = {}
        self._fn_map: dict[str, str] = {}
        self._cls_map: dict[str, str] = {}
        self._scope_arg_maps: list[dict[str, str]] = []

    def _canon_var(self, name: str) -> str:
        if name == "_":
            return "_"
        for scope in reversed(self._scope_arg_maps):
            if name in scope:
                return scope[name]
        if name in self.alias_map:
            return self.alias_map[name]
        if name in self._fn_map:
            return self._fn_map[name]
        if name in self._cls_map:
            return self._cls_map[name]
        if name in _BUILTIN_NAMES:
            return name
        if name not in self._var_map:
            self._var_map[name] = f"v_{len(self._var_map)}"
        return self._var_map[name]

    def visit_Module(self, node: ast.Module) -> ast.Module:
        node.body = _strip_docstring_stmts(node.body)
        # Pre-register imports, top-level functions, and classes so forward references normalize cleanly
        for stmt in node.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    self.imported_modules.add(alias.name.split(".")[0])
                    self.imported_modules.add(alias.name)
                    bound = alias.asname or alias.name.split(".")[0]
                    target = alias.name if alias.asname else alias.name.split(".")[0]
                    self.alias_map[bound] = target
            elif isinstance(stmt, ast.ImportFrom):
                mod = stmt.module or ""
                if mod:
                    self.imported_modules.add(mod.split(".")[0])
                    self.imported_modules.add(mod)
                for alias in stmt.names:
                    bound = alias.asname or alias.name
                    fq = f"{mod}.{alias.name}" if mod else alias.name
                    self.alias_map[bound] = fq
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if stmt.name not in self._fn_map:
                    self._fn_map[stmt.name] = f"fn_{len(self._fn_map)}"
            elif isinstance(stmt, ast.ClassDef) and stmt.name not in self._cls_map:
                self._cls_map[stmt.name] = f"cls_{len(self._cls_map)}"
        self.generic_visit(node)
        return node

    def visit_Import(self, node: ast.Import) -> ast.Import:
        new_aliases: list[ast.alias] = []
        for alias in sorted(node.names, key=lambda a: a.name):
            self.imported_modules.add(alias.name.split(".")[0])
            new_aliases.append(ast.alias(name=alias.name, asname=None))
        node.names = new_aliases
        return node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.ImportFrom:
        mod = node.module or ""
        if mod:
            self.imported_modules.add(mod.split(".")[0])
        new_aliases = [
            ast.alias(name=alias.name, asname=None)
            for alias in sorted(node.names, key=lambda a: a.name)
        ]
        node.names = new_aliases
        return node

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
        if node.name not in self._fn_map:
            self._fn_map[node.name] = f"fn_{len(self._fn_map)}"
        canon_fn_name = self._fn_map[node.name]
        node.body = _strip_docstring_stmts(node.body)

        all_args: list[ast.arg] = (
            list(node.args.posonlyargs)
            + list(node.args.args)
            + list(node.args.kwonlyargs)
        )
        if node.args.vararg is not None:
            all_args.append(node.args.vararg)
        if node.args.kwarg is not None:
            all_args.append(node.args.kwarg)

        effective_params = [a for a in all_args if a.arg not in ("self", "cls")]
        self.function_param_counts.append(len(effective_params))

        arg_scope: dict[str, str] = {}
        for idx, arg_obj in enumerate(all_args):
            if arg_obj.arg in ("self", "cls"):
                arg_scope[arg_obj.arg] = arg_obj.arg
            else:
                cname = f"arg_{idx}"
                arg_scope[arg_obj.arg] = cname
                arg_obj.arg = cname
            arg_obj.annotation = None

        node.returns = None
        node.name = canon_fn_name
        self._scope_arg_maps.append(arg_scope)
        try:
            self.generic_visit(node)
        finally:
            self._scope_arg_maps.pop()
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.control_flow.append("FunctionDef")
        return self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        self.control_flow.append("AsyncFunctionDef")
        return self._visit_func(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self.control_flow.append("ClassDef")
        if node.name not in self._cls_map:
            self._cls_map[node.name] = f"cls_{len(self._cls_map)}"
        node.name = self._cls_map[node.name]
        node.body = _strip_docstring_stmts(node.body)
        self.generic_visit(node)
        return node

    def visit_For(self, node: ast.For) -> ast.AST:
        self.control_flow.append("For")
        self.generic_visit(node)
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.control_flow.append("While")
        self.generic_visit(node)
        return node

    def visit_If(self, node: ast.If) -> ast.AST:
        self.control_flow.append("If")
        self.generic_visit(node)
        return node

    def visit_Try(self, node: ast.Try) -> ast.AST:
        self.control_flow.append("Try")
        for handler in node.handlers:
            if handler.name:
                handler.name = self._canon_var(handler.name)
        self.generic_visit(node)
        return node

    def visit_With(self, node: ast.With) -> ast.AST:
        self.control_flow.append("With")
        self.generic_visit(node)
        return node

    def visit_ListComp(self, node: ast.ListComp) -> ast.AST:
        self.control_flow.append("ListComp")
        self.generic_visit(node)
        return node

    def visit_DictComp(self, node: ast.DictComp) -> ast.AST:
        self.control_flow.append("DictComp")
        self.generic_visit(node)
        return node

    def visit_SetComp(self, node: ast.SetComp) -> ast.AST:
        self.control_flow.append("SetComp")
        self.generic_visit(node)
        return node

    def visit_Return(self, node: ast.Return) -> ast.AST:
        self.control_flow.append("Return")
        self.generic_visit(node)
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        chain = _resolve_attr_chain(node.value, self.alias_map)
        if (
            chain == "sys.argv"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)
            and node.slice.value >= 1
        ):
            self.sys_argv_indices.add(int(node.slice.value))
        self.generic_visit(node)
        return node

    def _scan_seq_for_cli(self, elts: Sequence[ast.expr]) -> None:
        str_tokens = [
            str(elt.value)
            for elt in elts[:2]
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
        ]
        if str_tokens:
            joined = " ".join(str_tokens)
            for match in _MD_CLI_RE.finditer(joined):
                self.cli_invocations.add(match.group(1))

    def visit_List(self, node: ast.List) -> ast.AST:
        self._scan_seq_for_cli(node.elts)
        self.generic_visit(node)
        return node

    def visit_Tuple(self, node: ast.Tuple) -> ast.AST:
        self._scan_seq_for_cli(node.elts)
        self.generic_visit(node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        chain = _resolve_attr_chain(node.func, self.alias_map)
        if chain:
            # Record non-local call chains (attributes, builtins, or imported symbols)
            is_user_fn = isinstance(node.func, ast.Name) and node.func.id in self._fn_map
            if not is_user_fn:
                self.call_chains.append(chain)
            if chain.endswith(".add_argument"):
                self.argparse_flag_count += 1

        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._canon_var(node.id)
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        val = node.value
        if isinstance(val, str):
            cli_hits = [m.group(1) for m in _MD_CLI_RE.finditer(val)]
            if cli_hits:
                for hit in cli_hits:
                    self.cli_invocations.add(hit)
                return ast.Constant(value="CLI:" + "|".join(sorted(set(cli_hits))))
            return ast.Constant(value="<STR>")
        if isinstance(val, bool):
            return ast.Constant(value=val)
        if isinstance(val, (int, float)):
            return ast.Constant(value=0)
        return node


def normalize_script_ast_fingerprint(code: str) -> dict[str, Any]:
    """Parse a Python scratch script with ``ast`` and emit a clone-invariant structural fingerprint.

    Canonicalizes variable, argument, class, and function identifiers (plus import aliases
    and literal file/threshold constants) while preserving imported modules, RDKit/CLI call
    chains, control-flow topology, and interface parameter count.
    """
    text = textwrap.dedent(str(code or "")).strip()
    if not text:
        raise ValueError("Cannot fingerprint empty Python script")

    tree = ast.parse(text)
    normalizer = _CanonicalASTNormalizer()
    canon_tree = normalizer.visit(tree)
    ast.fix_missing_locations(canon_tree)

    canonical_ast = ast.dump(canon_tree, annotate_fields=True, include_attributes=False)
    ast_sha256 = hashlib.sha256(canonical_ast.encode("utf-8")).hexdigest()

    fn_max_params = max(normalizer.function_param_counts, default=0)
    param_count = max(
        fn_max_params,
        normalizer.argparse_flag_count,
        len(normalizer.sys_argv_indices),
    )
    non_empty_lines = sum(
        1 for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
    )

    raw_cli = normalizer.cli_invocations
    pruned_cli = sorted(
        c for c in raw_cli if not any(other != c and other.startswith(f"{c} ") for other in raw_cli)
    )
    dedup_calls = list(dict.fromkeys(normalizer.call_chains))
    return {
        "ok": True,
        "ast_sha256": ast_sha256,
        "canonical_ast": canonical_ast,
        "imported_modules": sorted(normalizer.imported_modules),
        "call_chains": dedup_calls,
        "cli_invocations": pruned_cli,
        "control_flow_shape": list(normalizer.control_flow),
        "function_count": len(normalizer.function_param_counts),
        "param_count": param_count,
        "line_count": non_empty_lines,
    }


def _match_existing_instrument(
    call_chains: Sequence[str],
    cli_invocations: Sequence[str],
) -> str | None:
    """Return existing mounted instrument ID if candidate merely wraps or duplicates one tool."""
    leaf_calls = {c.split(".")[-1] for c in call_chains}
    rdkit_or_domain_calls = {
        leaf
        for leaf in leaf_calls
        if leaf
        not in {
            "run",
            "check_output",
            "Popen",
            "system",
            "loads",
            "dumps",
            "load",
            "dump",
            "read_text",
            "write_text",
            "open",
            "print",
            "len",
            "sorted",
            "min",
            "max",
            "sum",
            "append",
            "extend",
            "strip",
            "split",
            "splitlines",
            "get",
            "items",
            "keys",
            "values",
            "setdefault",
            "update",
            "pop",
            "join",
            "format",
            "replace",
            "lower",
            "upper",
            "startswith",
            "endswith",
            "Path",
            "ArgumentParser",
            "add_argument",
            "parse_args",
        }
    }
    # 1. Pure thin wrapper around a single already-mounted md-* CLI subcommand
    if len(cli_invocations) == 1 and not rdkit_or_domain_calls:
        only_cli = cli_invocations[0]
        if only_cli in KNOWN_INSTRUMENT_CAPABILITIES:
            return only_cli

    # 2. Exact match to a single mounted instrument's signature RDKit capability set
    if not cli_invocations and rdkit_or_domain_calls:
        non_trivial = rdkit_or_domain_calls - {"MolFromSmiles", "MolToSmiles", "SDMolSupplier"}
        if non_trivial:
            for inst_name, spec in KNOWN_INSTRUMENT_CAPABILITIES.items():
                sig_set = spec["signature_calls"]
                if sig_set and non_trivial == sig_set:
                    return inst_name
    return None


def _normalize_cli_command_template(cmd: str) -> tuple[str, list[str]] | None:
    stripped = cmd.strip()
    if not stripped:
        return None
    hits = [m.group(1) for m in _MD_CLI_RE.finditer(stripped)]
    if not hits:
        return None
    flags = sorted(set(_FLAG_EXTRACT_RE.findall(stripped)))
    head = hits[0]
    template = f"{head} {' '.join(flags)}".strip()
    return template, flags


def _collect_snippets_from_sources(
    sources: Sequence[Path | str | Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract ``(python_scripts, cli_pipelines)`` tagged with ``task_id`` from mixed sources."""
    py_items: list[dict[str, Any]] = []
    pipeline_items: list[dict[str, Any]] = []

    def _ingest_commands(task_id: str, commands: Sequence[str], origin: str) -> None:
        cli_steps: list[str] = []
        cli_flags: set[str] = set()
        for idx, raw_cmd in enumerate(commands):
            cmd = str(raw_cmd or "")
            if not cmd.strip():
                continue
            for h_idx, match in enumerate(_HEREDOC_PY_RE.finditer(cmd)):
                py_items.append(
                    {
                        "task_id": task_id,
                        "origin": f"{origin}:heredoc_{idx}_{h_idx}",
                        "code": match.group(2),
                    }
                )
            for c_idx, match in enumerate(_INLINE_PY_C_RE.finditer(cmd)):
                py_items.append(
                    {
                        "task_id": task_id,
                        "origin": f"{origin}:inline_{idx}_{c_idx}",
                        "code": match.group(2),
                    }
                )
            norm = _normalize_cli_command_template(cmd)
            if norm is not None:
                tmpl, flags = norm
                if not cli_steps or cli_steps[-1] != tmpl:
                    cli_steps.append(tmpl)
                cli_flags.update(flags)
        if len(cli_steps) >= 2:
            pipeline_items.append(
                {
                    "task_id": task_id,
                    "origin": origin,
                    "steps": cli_steps,
                    "flags": sorted(cli_flags),
                    "raw_command_count": len(commands),
                }
            )

    def _ingest_events_file(ev_path: Path, task_id: str) -> None:
        cmds: list[str] = []
        for ln in ev_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                ev = json.loads(ln)
            except Exception:
                cmds.append(ln.strip())
                continue
            if isinstance(ev, Mapping):
                item = ev.get("item")
                raw_c = item.get("command") if isinstance(item, Mapping) else None
                if not raw_c:
                    raw_c = ev.get("command") or ev.get("cmd")
                if raw_c:
                    cmds.append(str(raw_c))
        if cmds:
            _ingest_commands(task_id, cmds, str(ev_path))

    def _infer_tid_from_file(file_path: Path, root_dir: Path | None = None) -> str:
        generic_containers = {"", ".", "logs", "scratch", "workspace", "work"}
        for parent in (file_path.parent, file_path.parent.parent):
            if parent.name and parent.name not in generic_containers:
                if root_dir is None or parent != root_dir:
                    return parent.name
        if root_dir is not None:
            rel_parts = file_path.relative_to(root_dir).parts
            for seg in rel_parts[:-1]:
                if seg not in generic_containers:
                    return seg
        return file_path.stem

    def _ingest_path(path: Path, explicit_tid: str | None = None) -> None:
        if not path.exists():
            return
        if path.is_file():
            tid = explicit_tid or _infer_tid_from_file(path)
            if path.suffix == ".py":
                py_items.append(
                    {
                        "task_id": tid,
                        "origin": str(path),
                        "code": path.read_text(encoding="utf-8", errors="ignore"),
                    }
                )
            elif path.suffix in (".jsonl", ".log", ".sh"):
                _ingest_events_file(path, tid)
            return

        # Directory scan: scratch .py files and primary.events.jsonl logs
        for py_file in sorted(path.rglob("*.py")):
            tid = explicit_tid or _infer_tid_from_file(py_file, root_dir=path)
            py_items.append(
                {
                    "task_id": tid,
                    "origin": str(py_file),
                    "code": py_file.read_text(encoding="utf-8", errors="ignore"),
                }
            )
        for ev_file in sorted(path.rglob("*.jsonl")):
            if ev_file.name == "results.jsonl":
                continue
            tid = explicit_tid or _infer_tid_from_file(ev_file, root_dir=path)
            _ingest_events_file(ev_file, tid)

    for src_idx, src in enumerate(sources):
        if isinstance(src, (str, Path)):
            _ingest_path(Path(src).expanduser(), None)
            continue
        if not isinstance(src, Mapping):
            continue

        tid = str(src.get("task_id") or src.get("id") or f"task_{src_idx}")
        if src.get("path") is not None:
            _ingest_path(Path(str(src["path"])).expanduser(), tid)

        for code_key in ("code", "script", "python"):
            raw_code = src.get(code_key)
            if isinstance(raw_code, str) and raw_code.strip():
                py_items.append(
                    {
                        "task_id": tid,
                        "origin": str(src.get("name") or f"{tid}:{code_key}"),
                        "code": raw_code,
                    }
                )

        raw_scripts = src.get("scripts")
        if isinstance(raw_scripts, Sequence) and not isinstance(raw_scripts, (str, bytes)):
            for s_idx, s_entry in enumerate(raw_scripts):
                if isinstance(s_entry, str) and s_entry.strip():
                    py_items.append(
                        {"task_id": tid, "origin": f"{tid}:scripts[{s_idx}]", "code": s_entry}
                    )
                elif isinstance(s_entry, Mapping):
                    sc = s_entry.get("code") or s_entry.get("script")
                    if isinstance(sc, str) and sc.strip():
                        py_items.append(
                            {
                                "task_id": tid,
                                "origin": str(s_entry.get("name") or f"{tid}:scripts[{s_idx}]"),
                                "code": sc,
                            }
                        )

        raw_cmds = src.get("commands")
        if isinstance(raw_cmds, Sequence) and not isinstance(raw_cmds, (str, bytes)):
            _ingest_commands(tid, [str(c) for c in raw_cmds], f"{tid}:commands")

    return py_items, pipeline_items


def extract_recurring_sop_candidates(
    sources: Sequence[Path | Mapping[str, Any]],
    *,
    min_task_support: int = 2,
    min_lines: int = 10,
    max_interface_params: int = 6,
) -> dict[str, Any]:
    """Discover recurring AST-cloned scripts and command pipelines ready for SOP promotion.

    Applies:
      - Structural AST fingerprinting (`normalize_script_ast_fingerprint`) to unify cloned
        helper scripts across distinct tasks;
      - `MCP-GRANITE` interface granularity gate (`param_count <= max_interface_params`);
      - Deduplication against already-mounted instruments (`KNOWN_INSTRUMENT_CAPABILITIES`).
    """
    py_items, pipeline_items = _collect_snippets_from_sources(sources)

    ast_clusters: dict[str, dict[str, Any]] = {}
    for item in py_items:
        code = item["code"]
        raw_line_count = len([ln for ln in code.strip().splitlines() if ln.strip()])
        if raw_line_count < min_lines:
            continue
        try:
            fp = normalize_script_ast_fingerprint(code)
        except (SyntaxError, ValueError):
            continue
        if max(fp["line_count"], raw_line_count) < min_lines:
            continue

        sha = fp["ast_sha256"]
        bucket = ast_clusters.setdefault(
            sha,
            {
                "fingerprint": fp,
                "tasks": set(),
                "origins": [],
                "max_lines": max(fp["line_count"], raw_line_count),
            },
        )
        bucket["tasks"].add(item["task_id"])
        bucket["origins"].append(item["origin"])
        bucket["max_lines"] = max(bucket["max_lines"], fp["line_count"], raw_line_count)

    candidates: list[dict[str, Any]] = []
    deduplicated_existing: list[dict[str, Any]] = []
    rejected_granularity: list[dict[str, Any]] = []

    for sha, bucket in sorted(
        ast_clusters.items(),
        key=lambda kv: (-len(kv[1]["tasks"]), -len(kv[1]["origins"]), kv[0]),
    ):
        tasks = sorted(bucket["tasks"])
        if len(tasks) < min_task_support:
            continue
        fp = bucket["fingerprint"]
        param_count = int(fp["param_count"])
        matched_inst = _match_existing_instrument(fp["call_chains"], fp["cli_invocations"])

        if matched_inst is not None:
            deduplicated_existing.append(
                {
                    "ast_sha256": sha,
                    "matched_instrument": matched_inst,
                    "task_support": len(tasks),
                    "supporting_tasks": tasks,
                    "reason": "ALREADY_MOUNTED_INSTRUMENT_CAPABILITY",
                }
            )
            continue

        if param_count > max_interface_params:
            rejected_granularity.append(
                {
                    "ast_sha256": sha,
                    "task_support": len(tasks),
                    "supporting_tasks": tasks,
                    "param_count": param_count,
                    "max_interface_params": max_interface_params,
                    "reason": "MCP_GRANITE_PARAM_LIMIT_EXCEEDED",
                }
            )
            continue

        candidates.append(
            {
                "schema": SOP_CANDIDATE_SCHEMA,
                "candidate_id": f"sop_{sha[:12]}",
                "kind": "python_ast_sop",
                "ast_sha256": sha,
                "task_support": len(tasks),
                "supporting_tasks": tasks,
                "clone_count": len(bucket["origins"]),
                "origins": bucket["origins"][:10],
                "line_count": int(bucket["max_lines"]),
                "interface": {
                    "param_count": param_count,
                    "max_interface_params": max_interface_params,
                    "mcp_granite_compliant": True,
                },
                "imported_modules": fp["imported_modules"],
                "call_chains": fp["call_chains"],
                "cli_invocations": fp["cli_invocations"],
                "control_flow_shape": fp["control_flow_shape"],
                "promotion_status": "READY_FOR_PROMOTION",
            }
        )

    # Also detect recurring multi-step CLI pipelines across tasks
    pipe_clusters: dict[str, dict[str, Any]] = {}
    for p_item in pipeline_items:
        if max(len(p_item["steps"]), p_item["raw_command_count"]) < min_lines:
            continue
        canon_pipe = " -> ".join(p_item["steps"])
        p_sha = hashlib.sha256(canon_pipe.encode("utf-8")).hexdigest()
        bucket = pipe_clusters.setdefault(
            p_sha,
            {
                "steps": p_item["steps"],
                "flags": set(),
                "tasks": set(),
                "origins": [],
                "line_count": max(len(p_item["steps"]), p_item["raw_command_count"]),
            },
        )
        bucket["flags"].update(p_item["flags"])
        bucket["tasks"].add(p_item["task_id"])
        bucket["origins"].append(p_item["origin"])

    for p_sha, bucket in sorted(
        pipe_clusters.items(),
        key=lambda kv: (-len(kv[1]["tasks"]), kv[0]),
    ):
        tasks = sorted(bucket["tasks"])
        if len(tasks) < min_task_support:
            continue
        param_count = len(bucket["flags"])
        if param_count > max_interface_params:
            rejected_granularity.append(
                {
                    "ast_sha256": p_sha,
                    "task_support": len(tasks),
                    "supporting_tasks": tasks,
                    "param_count": param_count,
                    "max_interface_params": max_interface_params,
                    "reason": "MCP_GRANITE_PARAM_LIMIT_EXCEEDED",
                }
            )
            continue
        candidates.append(
            {
                "schema": SOP_CANDIDATE_SCHEMA,
                "candidate_id": f"sop_pipe_{p_sha[:10]}",
                "kind": "cli_pipeline_sop",
                "ast_sha256": p_sha,
                "task_support": len(tasks),
                "supporting_tasks": tasks,
                "clone_count": len(bucket["origins"]),
                "origins": bucket["origins"][:10],
                "line_count": int(bucket["line_count"]),
                "interface": {
                    "param_count": param_count,
                    "max_interface_params": max_interface_params,
                    "mcp_granite_compliant": True,
                },
                "imported_modules": [],
                "call_chains": [],
                "cli_invocations": list(bucket["steps"]),
                "control_flow_shape": ["PipelineSequence"],
                "promotion_status": "READY_FOR_PROMOTION",
            }
        )

    return {
        "ok": True,
        "schema": SOP_EXTRACTION_SCHEMA,
        "min_task_support": min_task_support,
        "min_lines": min_lines,
        "max_interface_params": max_interface_params,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "deduplicated_existing": deduplicated_existing,
        "rejected_granularity": rejected_granularity,
    }


# ---------------------------------------------------------------------------
# 2. True Counterfactual Tool Attribution (LOTS)
# ---------------------------------------------------------------------------


def _episode_used_tool(tool_name: str, ep: Mapping[str, Any]) -> bool:
    target = tool_name.strip().lower()
    if not target:
        return False

    if "tool_used" in ep and ep.get("tool") in (None, "") or (
        str(ep.get("tool", "")).strip().lower() == target and "tool_used" in ep
    ):
        return bool(ep["tool_used"])

    rec_tool = str(ep.get("tool") or "").strip().lower()
    if rec_tool:
        if rec_tool == target or rec_tool.startswith(f"{target} "):
            return bool(ep.get("adopted", ep.get("used", True)))

    for list_key in ("executed_tools", "tools", "used_tools"):
        raw_list = ep.get(list_key)
        if isinstance(raw_list, Sequence) and not isinstance(raw_list, (str, bytes)):
            for item in raw_list:
                tok = str(item).strip().lower()
                if tok == target or tok.startswith(f"{target} ") or target in tok:
                    return True

    raw_cmds = ep.get("commands")
    if isinstance(raw_cmds, Sequence) and not isinstance(raw_cmds, (str, bytes)):
        for cmd in raw_cmds:
            if target in str(cmd).lower():
                return True

    cmd_single = ep.get("command")
    if isinstance(cmd_single, str) and target in cmd_single.lower():
        return bool(ep.get("adopted", ep.get("used", True)))

    return False


def _episode_pass_score(ep: Mapping[str, Any]) -> float:
    if "passed" in ep and ep["passed"] is not None:
        val = ep["passed"]
        if isinstance(val, bool):
            return 1.0 if val else 0.0
        if isinstance(val, (int, float)):
            return 1.0 if float(val) >= 1.0 else max(0.0, min(1.0, float(val)))
    if "status" in ep:
        return 1.0 if str(ep.get("status", "")).strip().lower() == "passed" else 0.0
    for key in ("primary_fitness", "primary", "reward", "score"):
        if isinstance(ep.get(key), (int, float)) and not isinstance(ep.get(key), bool):
            return max(0.0, min(1.0, float(ep[key])))
    return 0.0


def _episode_turns(ep: Mapping[str, Any]) -> float:
    for key in ("turns", "turn_count", "step_count", "num_turns"):
        val = ep.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    if isinstance(ep.get("steps"), (int, float)) and not isinstance(ep.get("steps"), bool):
        return float(ep["steps"])
    raw_cmds = ep.get("commands")
    if isinstance(raw_cmds, Sequence) and not isinstance(raw_cmds, (str, bytes)):
        return float(len(raw_cmds))
    if isinstance(ep.get("wall_s"), (int, float)) and not isinstance(ep.get("wall_s"), bool):
        return float(ep["wall_s"]) / 30.0
    return 0.0


def _episode_cli_errors(ep: Mapping[str, Any]) -> float:
    for key in ("cli_errors", "error_count", "errors", "friction"):
        if key not in ep:
            continue
        raw = ep[key]
        if isinstance(raw, bool):
            return 1.0 if raw else 0.0
        if isinstance(raw, (int, float)):
            return float(raw)
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            return float(len(raw))
    rc = ep.get("exit_code")
    if isinstance(rc, (int, float)) and int(rc) != 0:
        return 1.0
    return 0.0


def evaluate_counterfactual_tool_value(
    tool_name: str,
    episode_traces: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute LOTS counterfactual outcome & efficiency attribution for ``tool_name``.

    Prefers paired task-level counterfactual diffs (same ``task_id`` observed with and
    without ``tool_name``) and falls back cleanly to stratified comparison across episodes.
    """
    with_eps: list[dict[str, Any]] = []
    without_eps: list[dict[str, Any]] = []
    with_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    without_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for idx, ep in enumerate(episode_traces):
        if not isinstance(ep, Mapping):
            continue
        raw_tid = ep.get("task_id") or ep.get("id")
        tid = str(raw_tid).strip() if raw_tid is not None else ""
        rec = {
            "task_id": tid or f"ep_{idx}",
            "has_explicit_tid": bool(tid),
            "pass_score": _episode_pass_score(ep),
            "turns": _episode_turns(ep),
            "cli_errors": _episode_cli_errors(ep),
        }
        if _episode_used_tool(tool_name, ep):
            with_eps.append(rec)
            if rec["has_explicit_tid"]:
                with_by_task[rec["task_id"]].append(rec)
        else:
            without_eps.append(rec)
            if rec["has_explicit_tid"]:
                without_by_task[rec["task_id"]].append(rec)

    paired_tids = sorted(set(with_by_task) & set(without_by_task))

    if paired_tids:
        mode = "paired_counterfactual"
        pass_shifts: list[float] = []
        turn_reductions: list[float] = []
        err_deltas: list[float] = []
        for tid in paired_tids:
            w_grp = with_by_task[tid]
            wo_grp = without_by_task[tid]
            pw = sum(x["pass_score"] for x in w_grp) / len(w_grp)
            pwo = sum(x["pass_score"] for x in wo_grp) / len(wo_grp)
            tw = sum(x["turns"] for x in w_grp) / len(w_grp)
            two = sum(x["turns"] for x in wo_grp) / len(wo_grp)
            ew = sum(x["cli_errors"] for x in w_grp) / len(w_grp)
            ewo = sum(x["cli_errors"] for x in wo_grp) / len(wo_grp)
            pass_shifts.append(pw - pwo)
            turn_reductions.append(two - tw)
            err_deltas.append(ew - ewo)
        pass_rate_shift = sum(pass_shifts) / len(pass_shifts)
        turn_reduction = sum(turn_reductions) / len(turn_reductions)
        cli_error_delta = sum(err_deltas) / len(err_deltas)
    elif with_eps and without_eps:
        mode = "stratified_observational"
        pw = sum(x["pass_score"] for x in with_eps) / len(with_eps)
        pwo = sum(x["pass_score"] for x in without_eps) / len(without_eps)
        tw = sum(x["turns"] for x in with_eps) / len(with_eps)
        two = sum(x["turns"] for x in without_eps) / len(without_eps)
        ew = sum(x["cli_errors"] for x in with_eps) / len(with_eps)
        ewo = sum(x["cli_errors"] for x in without_eps) / len(without_eps)
        pass_rate_shift = pw - pwo
        turn_reduction = two - tw
        cli_error_delta = ew - ewo
    else:
        mode = "single_arm_unpaired"
        pass_rate_shift = 0.0
        turn_reduction = 0.0
        cli_error_delta = (
            sum(x["cli_errors"] for x in with_eps) / len(with_eps) if with_eps else 0.0
        )

    # Causal verdict classification
    if not with_eps:
        verdict = "NEUTRAL_PRUNE"
    elif mode == "single_arm_unpaired":
        mean_pass_w = sum(x["pass_score"] for x in with_eps) / len(with_eps)
        if mean_pass_w <= 0.0 and cli_error_delta >= 1.0:
            verdict = "HARMFUL_PRUNE"
        elif mean_pass_w >= 0.5 and cli_error_delta < 1.0:
            verdict = "HELPFUL"
        else:
            verdict = "NEUTRAL_PRUNE"
    else:
        if pass_rate_shift < -0.05 or (
            pass_rate_shift <= 0.0 and (cli_error_delta >= 1.0 or turn_reduction <= -2.0)
        ):
            verdict = "HARMFUL_PRUNE"
        elif pass_rate_shift >= 0.25:
            verdict = "ESSENTIAL"
        elif pass_rate_shift > 0.02 or (
            pass_rate_shift >= -0.02 and turn_reduction >= 1.5 and cli_error_delta <= 0.5
        ):
            verdict = "HELPFUL"
        else:
            verdict = "NEUTRAL_PRUNE"

    return {
        "ok": True,
        "schema": COUNTERFACTUAL_TOOL_SCHEMA,
        "tool_name": tool_name,
        "attribution_mode": mode,
        "episodes_with_tool": len(with_eps),
        "episodes_without_tool": len(without_eps),
        "paired_task_count": len(paired_tids),
        "paired_tasks": paired_tids,
        "pass_rate_shift": round(pass_rate_shift, 4),
        "turn_reduction": round(turn_reduction, 4),
        "cli_error_delta": round(cli_error_delta, 4),
        "causal_verdict": verdict,
    }


# ---------------------------------------------------------------------------
# 3. SciToolAgent-Evo Typed Scientific Tool Ontology & UCB Gate
# ---------------------------------------------------------------------------

SCIENTIFIC_TOOL_ONTOLOGY: dict[str, Any] = {
    "schema": TOOL_ONTOLOGY_SCHEMA,
    "fidelity_tiers": list(VALID_FIDELITY_TIERS),
    "reversibility_classes": list(VALID_REVERSIBILITY_CLASSES),
    "tools": {
        # --- MolOrigin Pillar ---
        "probe": {
            "pillar": "molorigin",
            "aliases": ["molorigin:probe", "molorigin probe"],
            "inputs_required": ["target_identifier"],
            "outputs_produced": ["target_metadata", "protein_sequence"],
            "fidelity_tier": "L0_deterministic",
            "reversibility_class": "R1",
            "upstream_dependencies": [],
        },
        "dossier": {
            "pillar": "molorigin",
            "aliases": ["molorigin:dossier", "molorigin dossier"],
            "inputs_required": ["target_metadata"],
            "outputs_produced": ["target_dossier", "pocket_definition"],
            "fidelity_tier": "L0_deterministic",
            "reversibility_class": "R1",
            "upstream_dependencies": ["probe"],
        },
        "ligand-table": {
            "pillar": "molorigin",
            "aliases": ["molorigin:ligand-table", "molorigin ligand-table"],
            "inputs_required": ["target_metadata"],
            "outputs_produced": ["activity_panel_2d", "smiles_2d"],
            "fidelity_tier": "L0_deterministic",
            "reversibility_class": "R1",
            "upstream_dependencies": ["probe"],
        },
        "inventory-3d": {
            "pillar": "molorigin",
            "aliases": ["molorigin:inventory-3d", "molorigin inventory-3d"],
            "inputs_required": ["target_metadata"],
            "outputs_produced": ["receptor_structure_3d", "complex_structure_3d"],
            "fidelity_tier": "L0_deterministic",
            "reversibility_class": "R1",
            "upstream_dependencies": ["probe"],
        },
        "af3-import": {
            "pillar": "molorigin",
            "aliases": ["molorigin:af3-import", "molorigin af3-import"],
            "inputs_required": ["protein_sequence"],
            "outputs_produced": ["receptor_structure_3d"],
            "fidelity_tier": "L1_heuristic_ml",
            "reversibility_class": "R1",
            "upstream_dependencies": ["probe"],
        },
        "source-sdf": {
            "pillar": "molorigin",
            "aliases": ["molorigin:source-sdf", "molorigin source-sdf"],
            "inputs_required": ["smiles_2d"],
            "outputs_produced": ["sourced_catalog_sdf"],
            "fidelity_tier": "L0_deterministic",
            "reversibility_class": "R1",
            "upstream_dependencies": ["ligand-table"],
        },
        "review-feedback": {
            "pillar": "molorigin",
            "aliases": ["molorigin review-feedback"],
            "inputs_required": ["reviewed_bundle", "dmta_feedback"],
            "outputs_produced": ["evidence_review_queue"],
            "fidelity_tier": "L0_deterministic",
            "reversibility_class": "R0",
            "upstream_dependencies": [],
        },
        # --- MolCat Pillar ---
        "init-cascade": {
            "pillar": "molcat",
            "aliases": ["molcat init-cascade"],
            "inputs_required": ["screening_intent"],
            "outputs_produced": ["cascade_config"],
            "fidelity_tier": "L0_deterministic",
            "reversibility_class": "R0",
            "upstream_dependencies": [],
        },
        "curate-2d": {
            "pillar": "molcat",
            "aliases": ["molcat:curate-2d", "molcat curate-2d"],
            "inputs_required": ["smiles_2d"],
            "outputs_produced": ["curated_smiles_2d"],
            "fidelity_tier": "L0_deterministic",
            "reversibility_class": "R0",
            "upstream_dependencies": ["ligand-table"],
        },
        "alerts-pains": {
            "pillar": "molcat",
            "aliases": ["molcat:alerts-pains", "molcat alerts-pains"],
            "inputs_required": ["curated_smiles_2d"],
            "outputs_produced": ["clean_library_2d"],
            "fidelity_tier": "L0_deterministic",
            "reversibility_class": "R0",
            "upstream_dependencies": ["curate-2d"],
        },
        "pharmacophore-screen": {
            "pillar": "molcat",
            "aliases": ["molcat:pharmacophore-screen", "molcat pharmacophore-screen"],
            "inputs_required": ["clean_library_2d", "pharmacophore_hypothesis"],
            "outputs_produced": ["pharmacophore_hits_2d"],
            "fidelity_tier": "L1_heuristic_ml",
            "reversibility_class": "R1",
            "upstream_dependencies": ["alerts-pains", "md-pocket", "md-sar"],
        },
        "gpu-dock": {
            "pillar": "molcat",
            "aliases": ["molcat:gpu-dock", "molcat gpu-dock"],
            "inputs_required": ["receptor_structure_3d", "clean_library_2d"],
            "outputs_produced": ["docked_poses_3d", "complex_structure_3d"],
            "fidelity_tier": "L2_physics_3d",
            "reversibility_class": "R2",
            "upstream_dependencies": ["inventory-3d", "alerts-pains"],
        },
        "uncertainty-route": {
            "pillar": "molcat",
            "aliases": ["molcat:uncertainty-route", "molcat uncertainty-route"],
            "inputs_required": ["docked_poses_3d"],
            "outputs_produced": ["prioritized_3d_shortlist"],
            "fidelity_tier": "L1_heuristic_ml",
            "reversibility_class": "R1",
            "upstream_dependencies": ["gpu-dock"],
        },
        # --- PRISM Pillar ---
        "gen-3d-h": {
            "pillar": "prism",
            "aliases": ["prism:gen-3d-h", "prism gen-3d-h", "prism-runner generate"],
            "inputs_required": ["smiles_2d"],
            "outputs_produced": ["protonated_ligand_3d"],
            "fidelity_tier": "L2_physics_3d",
            "reversibility_class": "R1",
            "upstream_dependencies": ["curate-2d"],
        },
        "prefix-check": {
            "pillar": "prism",
            "aliases": ["prism:prefix-check", "prism prefix-check", "prism-runner check-prefix"],
            "inputs_required": ["receptor_structure_3d", "protonated_ligand_3d"],
            "outputs_produced": ["validated_system_inputs_3d"],
            "fidelity_tier": "L0_deterministic",
            "reversibility_class": "R0",
            "upstream_dependencies": ["inventory-3d", "gen-3d-h"],
        },
        "ff-build-r3": {
            "pillar": "prism",
            "aliases": ["prism:ff-build-r3", "prism ff-build-r3"],
            "inputs_required": ["validated_system_inputs_3d"],
            "outputs_produced": ["parameterized_topology_3d"],
            "fidelity_tier": "L2_physics_3d",
            "reversibility_class": "R3",
            "upstream_dependencies": ["prefix-check"],
        },
        "md-stability": {
            "pillar": "prism",
            "aliases": ["prism:md-stability", "prism md-stability", "prism-runner md"],
            "inputs_required": ["parameterized_topology_3d"],
            "outputs_produced": ["equilibrated_trajectory_3d"],
            "fidelity_tier": "L2_physics_3d",
            "reversibility_class": "R2",
            "upstream_dependencies": ["ff-build-r3"],
        },
        "fep-alchemical": {
            "pillar": "prism",
            "aliases": ["prism:fep-alchemical", "prism fep-alchemical", "prism-runner fep"],
            "inputs_required": ["equilibrated_trajectory_3d"],
            "outputs_produced": ["relative_binding_free_energy"],
            "fidelity_tier": "L3_alchemical_fep",
            "reversibility_class": "R3",
            "upstream_dependencies": ["md-stability"],
        },
        # These methods produce diagnostic readouts. Convergence requires separate evidence.
        "mmpbsa": {
            "pillar": "prism",
            "aliases": ["prism-runner mmpbsa", "prism --mmpbsa"],
            "inputs_required": ["parameterized_topology_3d"],
            "outputs_produced": ["mmpbsa_diagnostics", "mmpbsa_scores"],
            "fidelity_tier": "L2_physics_3d",
            "reversibility_class": "R2",
            "upstream_dependencies": ["ff-build-r3"],
        },
        "pmf": {
            "pillar": "prism",
            "aliases": ["prism-runner pmf", "prism --pmf"],
            "inputs_required": ["parameterized_topology_3d"],
            "outputs_produced": ["pmf_window_diagnostics", "pmf_path_profile"],
            "fidelity_tier": "L2_physics_3d",
            "reversibility_class": "R2",
            "upstream_dependencies": ["ff-build-r3"],
        },
        "rest2": {
            "pillar": "prism",
            "aliases": ["prism-runner rest2", "prism --rest2"],
            "inputs_required": ["parameterized_topology_3d"],
            "outputs_produced": ["replica_exchange_diagnostics"],
            "fidelity_tier": "L2_physics_3d",
            "reversibility_class": "R2",
            "upstream_dependencies": ["ff-build-r3"],
        },
        # --- Stateless md-* Scientific Instruments ---
        "md-pocket": {
            "pillar": "instruments",
            "aliases": ["md-pocket cavity", "md-pocket vectors"],
            "inputs_required": ["receptor_structure_3d"],
            "outputs_produced": ["pocket_hotspots_3d", "pharmacophore_hypothesis"],
            "fidelity_tier": "L0_deterministic",
            "reversibility_class": "R0",
            "upstream_dependencies": ["inventory-3d", "af3-import"],
        },
        "md-complex": {
            "pillar": "instruments",
            "aliases": [
                "md-complex interactions",
                "md-complex diff",
                "md-complex pose-rmsd",
                "md-complex screen-hops",
                "md-complex counterexamples",
                "md-complex boltz-spec",
            ],
            "inputs_required": ["complex_structure_3d"],
            "outputs_produced": ["interaction_fingerprint_3d", "pose_counterexamples_3d"],
            "fidelity_tier": "L0_deterministic",
            "reversibility_class": "R0",
            "upstream_dependencies": ["inventory-3d", "gpu-dock"],
        },
        "md-sar": {
            "pillar": "instruments",
            "aliases": ["md-sar contrast", "md-sar benchmark", "md-sar validate"],
            "inputs_required": ["activity_panel_2d"],
            "outputs_produced": ["pharmacophore_hypothesis", "validated_sar_classifier"],
            "fidelity_tier": "L0_deterministic",
            "reversibility_class": "R0",
            "upstream_dependencies": ["ligand-table"],
        },
        "md-chem": {
            "pillar": "instruments",
            "aliases": [
                "md-chem profile",
                "md-chem scorecard",
                "md-chem mmp",
                "md-chem analogs",
                "md-chem funnel",
            ],
            "inputs_required": ["smiles_2d"],
            "outputs_produced": [
                "curated_smiles_2d",
                "clean_library_2d",
                "orthogonal_shortlist_2d",
            ],
            "fidelity_tier": "L0_deterministic",
            "reversibility_class": "R0",
            "upstream_dependencies": ["ligand-table"],
        },
        "md-fragment": {
            "pillar": "instruments",
            "aliases": [
                "md-fragment geometry",
                "md-fragment screen",
                "md-fragment check-incorporation",
            ],
            "inputs_required": ["placed_fragments_3d"],
            "outputs_produced": ["linked_candidates_2d", "smiles_2d"],
            "fidelity_tier": "L0_deterministic",
            "reversibility_class": "R0",
            "upstream_dependencies": ["inventory-3d"],
        },
    },
}

_FIDELITY_ORDER = {tier: idx for idx, tier in enumerate(VALID_FIDELITY_TIERS)}
_REVERSIBILITY_ORDER = {rev: idx for idx, rev in enumerate(VALID_REVERSIBILITY_CLASSES)}


def _expand_artifact_vocabulary(available_artifacts: Sequence[str]) -> set[str]:
    """Normalize both canonical artifact tags and common workspace filenames/extensions."""
    expanded: set[str] = set()
    for raw in available_artifacts:
        tok = str(raw or "").strip()
        if not tok:
            continue
        expanded.add(tok)
        low = tok.lower()
        expanded.add(low)
        name = Path(low).name

        if "actives" in name or "inactives" in name:
            expanded.update({"activity_panel_2d", "smiles_2d"})
        if name.endswith((".smi", ".smiles")):
            expanded.add("smiles_2d")
        if "fragment" in name and name.endswith((".sdf", ".mol")):
            expanded.update({"placed_fragments_3d", "smiles_2d"})
        elif name.endswith((".sdf", ".mol")):
            expanded.update({"reference_ligand_3d", "smiles_2d"})
            if "3d" in name or "protonated" in name or "h" in name:
                expanded.add("protonated_ligand_3d")
        if "complex" in name and name.endswith((".pdb", ".cif", ".mmcif")):
            expanded.update({"complex_structure_3d", "receptor_structure_3d"})
        elif name.endswith((".pdb", ".cif", ".mmcif")):
            expanded.add("receptor_structure_3d")
        if name.endswith((".fasta", ".fa")):
            expanded.add("protein_sequence")
        if low in ("uniprot", "pdb_id", "target", "gene_symbol"):
            expanded.add("target_identifier")
    return expanded


def _build_ontology_alias_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for tool_id, spec in SCIENTIFIC_TOOL_ONTOLOGY["tools"].items():
        lookup[tool_id.lower()] = tool_id
        lookup[f"{spec['pillar']}:{tool_id}".lower()] = tool_id
        for alias in spec.get("aliases") or ():
            lookup[str(alias).strip().lower()] = tool_id
    return lookup


_ONTOLOGY_ALIAS_LOOKUP = _build_ontology_alias_lookup()


def _resolve_ontology_tool_id(raw_name: str) -> str | None:
    text = str(raw_name or "").strip().lower()
    if not text:
        return None
    for prefix in ("md-harness call ", "moldarwin call "):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
            if text.startswith("prism "):
                text = "prism-runner " + text[len("prism "):]
            break
    if text in _ONTOLOGY_ALIAS_LOOKUP:
        return _ONTOLOGY_ALIAS_LOOKUP[text]
    tokens = text.split()
    if len(tokens) >= 2 and f"{tokens[0]} {tokens[1]}" in _ONTOLOGY_ALIAS_LOOKUP:
        return _ONTOLOGY_ALIAS_LOOKUP[f"{tokens[0]} {tokens[1]}"]
    if tokens and tokens[0] in _ONTOLOGY_ALIAS_LOOKUP:
        return _ONTOLOGY_ALIAS_LOOKUP[tokens[0]]
    return None


def _extract_history_reward(record: Mapping[str, Any]) -> float:
    for key in ("reward", "lift", "score", "primary_fitness", "primary"):
        val = record.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    if "passed" in record and record["passed"] is not None:
        return 1.0 if bool(record["passed"]) else 0.0
    if "exit_code" in record and isinstance(record["exit_code"], (int, float)):
        return 1.0 if int(record["exit_code"]) == 0 else 0.0
    return 0.5


def validate_tool_ontology_dag(
    ontology: Mapping[str, Any] = SCIENTIFIC_TOOL_ONTOLOGY,
) -> list[str]:
    """Validate schema, fidelity/reversibility enums, and DAG acyclicity of the tool ontology."""
    errors: list[str] = []
    if ontology.get("schema") != TOOL_ONTOLOGY_SCHEMA:
        errors.append(f"Unexpected ontology schema {ontology.get('schema')!r}")
    tools = ontology.get("tools")
    if not isinstance(tools, Mapping) or not tools:
        return [*errors, "Ontology 'tools' must be a non-empty mapping"]

    for tool_id, node in tools.items():
        if node.get("fidelity_tier") not in VALID_FIDELITY_TIERS:
            errors.append(f"Tool {tool_id!r} has invalid fidelity_tier {node.get('fidelity_tier')!r}")
        if node.get("reversibility_class") not in VALID_REVERSIBILITY_CLASSES:
            errors.append(
                f"Tool {tool_id!r} has invalid reversibility_class {node.get('reversibility_class')!r}"
            )
        if not node.get("inputs_required"):
            errors.append(f"Tool {tool_id!r} must declare non-empty inputs_required")
        if not node.get("outputs_produced"):
            errors.append(f"Tool {tool_id!r} must declare non-empty outputs_produced")
        for dep in node.get("upstream_dependencies") or ():
            if dep not in tools:
                errors.append(f"Tool {tool_id!r} references unknown upstream dependency {dep!r}")

    # Cycle check via 3-color DFS
    state: dict[str, int] = {}

    def _dfs(node_id: str) -> bool:
        state[node_id] = 1
        for dep in tools[node_id].get("upstream_dependencies") or ():
            if dep not in tools:
                continue
            st = state.get(dep, 0)
            if st == 1:
                errors.append(f"Cycle detected in tool ontology involving {node_id!r} -> {dep!r}")
                return False
            if st == 0 and not _dfs(dep):
                return False
        state[node_id] = 2
        return True

    for tid in tools:
        if state.get(tid, 0) == 0:
            _dfs(tid)
    return errors


def recommend_scientific_tools(
    available_artifacts: Sequence[str],
    *,
    history: Sequence[Mapping[str, Any]] = (),
    exploration_c: float = 0.7,
) -> list[dict[str, Any]]:
    """Filter ``SCIENTIFIC_TOOL_ONTOLOGY`` by input prerequisites and rank via UCB1.

    UCB score:
        ``mean_reward + exploration_c * sqrt(ln(N + 1) / (n_i + 1))``
    where ``N`` is total historical tool trials and ``n_i`` is trials of tool ``i``.
    """
    available = _expand_artifact_vocabulary(available_artifacts)
    rewards_by_tool: dict[str, list[float]] = defaultdict(list)
    total_trials = 0

    for rec in history:
        if not isinstance(rec, Mapping):
            continue
        raw_tool = rec.get("tool") or rec.get("tool_id") or rec.get("command") or ""
        tid = _resolve_ontology_tool_id(str(raw_tool))
        if tid is None:
            continue
        rewards_by_tool[tid].append(_extract_history_reward(rec))
        total_trials += 1

    c_val = max(0.0, float(exploration_c))
    recommendations: list[dict[str, Any]] = []

    for tool_id, node in SCIENTIFIC_TOOL_ONTOLOGY["tools"].items():
        req = [str(x) for x in node["inputs_required"]]
        if not all(r in available or r.lower() in available for r in req):
            continue

        tool_rewards = rewards_by_tool.get(tool_id, [])
        n_i = len(tool_rewards)
        mean_reward = (sum(tool_rewards) / n_i) if n_i > 0 else 0.0
        bonus = c_val * math.sqrt(math.log(total_trials + 1.0) / (n_i + 1.0))
        ucb_score = mean_reward + bonus

        recommendations.append(
            {
                "tool_id": tool_id,
                "pillar": node["pillar"],
                "fidelity_tier": node["fidelity_tier"],
                "reversibility_class": node["reversibility_class"],
                "inputs_required": req,
                "outputs_produced": list(node["outputs_produced"]),
                "upstream_dependencies": list(node["upstream_dependencies"]),
                "trials": n_i,
                "total_trials": total_trials,
                "mean_reward": round(mean_reward, 6),
                "exploration_bonus": round(bonus, 6),
                "ucb_score": round(ucb_score, 6),
            }
        )

    recommendations.sort(
        key=lambda item: (
            -item["ucb_score"],
            _FIDELITY_ORDER.get(item["fidelity_tier"], 99),
            _REVERSIBILITY_ORDER.get(item["reversibility_class"], 99),
            item["tool_id"],
        )
    )
    return recommendations
