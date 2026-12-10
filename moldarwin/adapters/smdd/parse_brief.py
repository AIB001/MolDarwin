"""Parse SMDD public task descriptions (001-005) into generic md-chem scorecard JSON rules."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

SMDD_BRIEF_SCHEMA = "md-smdd-task-spec/1"

_FLOAT_RE = r"[+-]?\d+(?:\.\d+)?"


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\r\n?", "\n", text).strip()


def _detect_family(text: str) -> str:
    lower = text.lower()
    if "check_pharmacophore" in lower or ("actives.smi" in lower and "inactives.smi" in lower):
        return "001_2d_pharmacophore"
    if "pharmacophoric interaction points" in lower or (
        "pocket center" in lower and "solution.csv" in lower
    ):
        return "002_3d_pharmacophore"
    if "significantly different scaffold" in lower or "bemis-murcko" in lower:
        return "003_scaffold_hopping"
    if "modify the reference ligand to optimize" in lower or "holding these properties" in lower:
        return "004_lead_optimization"
    if "molecular fragments with 3d poses" in lower or "covalently links all fragments" in lower:
        return "005_fragment_assembly"
    return "unknown"


def _parse_deliverable(text: str, family: str) -> dict[str, Any]:
    if family == "001_2d_pharmacophore":
        fn_match = re.search(r"function\s+[`'\"]?([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", text)
        return {
            "file_path": "solution.py",
            "format": "python",
            "entrypoint": fn_match.group(1) if fn_match else "check_pharmacophore",
        }
    if family == "002_3d_pharmacophore":
        n_match = re.search(r"exactly\s+(\d+)\s+rows", text, re.IGNORECASE)
        return {
            "file_path": "solution.csv",
            "format": "csv",
            "columns": ["x", "y", "z", "type"],
            "header": False,
            "row_count": int(n_match.group(1)) if n_match else 3,
        }
    file_match = re.search(
        r"(?:to\s+(?:a\s+file\s+titled\s+)?|[`'\"])(solution\.[a-z0-9]+)[`'\"]?",
        text,
        re.IGNORECASE,
    )
    path = file_match.group(1) if file_match else "solution.smi"
    fmt = "smiles" if path.endswith(".smi") else path.rsplit(".", 1)[-1]
    return {"file_path": path, "format": fmt}


def _parse_inputs(text: str) -> list[str]:
    found = re.findall(
        r"\b(actives\.smi|inactives\.smi|protein\.fasta|receptor\.pdb|complex\.pdb|"
        r"reference\.sdf|pocket\.pdb|fragment_\d+\.sdf)\b",
        text,
    )
    seen: list[str] = []
    for item in found:
        if item not in seen:
            seen.append(item)
    return seen


def _parse_pocket_residues(text: str) -> list[list[Any]]:
    match = re.search(
        r"pocket is defined by residues[^:]*:\s*([^\n]+(?:\n(?![A-Z][a-z]|-\s|Output)[^\n]+)*)",
        text,
        re.IGNORECASE,
    )
    if not match:
        return []
    block = match.group(1)
    # Stop before sentence boundary like "Output a single SMILES"
    block = re.split(r"\.\s+Output|\bOutput\b|\bThe output\b", block, maxsplit=1)[0]
    residues: list[list[Any]] = []
    for chain, resnum in re.findall(r"\b([A-Za-z0-9])\s*:\s*(\d+)\b", block):
        residues.append([chain, int(resnum)])
    return residues


def _parse_geometry(text: str, family: str) -> dict[str, Any]:
    geometry: dict[str, Any] = {}
    center_match = re.search(
        rf"coordinates\s*\(\s*({_FLOAT_RE})\s*,\s*({_FLOAT_RE})\s*,\s*({_FLOAT_RE})\s*\)",
        text,
        re.IGNORECASE,
    )
    if center_match:
        geometry["pocket_center"] = [float(center_match.group(i)) for i in (1, 2, 3)]

    radius_match = re.search(rf"pocket radius of\s+({_FLOAT_RE})", text, re.IGNORECASE)
    if radius_match:
        geometry["pocket_radius"] = float(radius_match.group(1))

    types_match = re.search(
        r"valid\s+interaction types are:\s*([^\.\n]+)",
        text,
        re.IGNORECASE,
    )
    if types_match:
        geometry["valid_interaction_types"] = [
            tok.strip() for tok in types_match.group(1).split(",") if tok.strip()
        ]

    n_points_match = re.search(r"identify the\s+(\d+)\s+most conserved", text, re.IGNORECASE)
    if n_points_match:
        geometry["n_points"] = int(n_points_match.group(1))

    chain_match = re.search(r"target ligand\s+is on chain\s+([A-Za-z0-9])", text, re.IGNORECASE)
    if chain_match:
        geometry["ligand_chain"] = chain_match.group(1)

    residues = _parse_pocket_residues(text)
    if residues:
        geometry["pocket_residues"] = residues

    frags = re.findall(r"Fragment\s+(\d+)\s*:\s*see\s+(fragment_\d+\.sdf)", text, re.IGNORECASE)
    if frags:
        geometry["fragments"] = [{"index": int(idx), "file": fname} for idx, fname in frags]

    if family == "001_2d_pharmacophore":
        target_match = re.search(r"protein target\s*\(([^)]+)\)", text, re.IGNORECASE)
        if target_match:
            geometry["target_name"] = target_match.group(1).strip()

    return geometry


def _parse_optimize_rules(text: str) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    pattern = re.compile(
        rf"-\s*([a-zA-Z0-9_]+)\s*:\s*(decrease|increase)\s+by\s+at\s+least\s+({_FLOAT_RE})\s+"
        rf"from\s+baseline\s+({_FLOAT_RE})",
        re.IGNORECASE,
    )
    for prop, direction_raw, delta_s, base_s in pattern.findall(text):
        direction = direction_raw.lower()
        delta = float(delta_s)
        baseline = float(base_s)
        if direction == "decrease":
            op = "<="
            target = round(baseline - delta, 6)
        else:
            op = ">="
            target = round(baseline + delta, 6)
        rules.append(
            {
                "property": prop.strip().lower(),
                "direction": direction,
                "baseline": baseline,
                "delta": delta,
                "op": op,
                "target": target,
            }
        )
    return rules


def _parse_hold_rules(text: str) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    pattern = re.compile(
        rf"-\s*([a-zA-Z0-9_]+)\s*:\s*keep\s+within\s+({_FLOAT_RE})\s+of\s+baseline\s+"
        rf"\(\s*({_FLOAT_RE})\s*\)\s*(?:\(\s*(change|decrease|increase)\s+tolerance\s*\))?",
        re.IGNORECASE,
    )
    for prop, tol_s, base_s, mode_raw in pattern.findall(text):
        tol = float(tol_s)
        baseline = float(base_s)
        mode = (mode_raw or "change").lower()
        rule: dict[str, Any] = {
            "property": prop.strip().lower(),
            "baseline": baseline,
            "tolerance": tol,
            "mode": mode,
        }
        if mode == "change":
            rule["min"] = round(baseline - tol, 6)
            rule["max"] = round(baseline + tol, 6)
        elif mode == "decrease":
            rule["op"] = ">="
            rule["min"] = round(baseline - tol, 6)
        elif mode == "increase":
            rule["op"] = "<="
            rule["max"] = round(baseline + tol, 6)
        rules.append(rule)
    return rules


def _parse_hard_rules(text: str, family: str) -> list[dict[str, Any]]:
    hard: list[dict[str, Any]] = []
    seen_props: set[str] = set()

    def add_rule(rule: dict[str, Any]) -> None:
        prop = rule["property"]
        if prop not in seen_props:
            seen_props.add(prop)
            hard.append(rule)

    if re.search(r"SMILES\s+validity", text, re.IGNORECASE) or family in {
        "003_scaffold_hopping",
        "004_lead_optimization",
        "005_fragment_assembly",
    }:
        add_rule({"property": "smiles_validity", "op": "==", "value": 1, "boolean": True})

    m = re.search(rf"Molecular\s+weight:\s*(<=|<)\s*({_FLOAT_RE})", text, re.IGNORECASE)
    if m:
        add_rule({"property": "mw", "op": m.group(1), "value": float(m.group(2))})

    m = re.search(rf"LogP:\s*between\s+({_FLOAT_RE})\s+and\s+({_FLOAT_RE})", text, re.IGNORECASE)
    if m:
        add_rule(
            {"property": "logp", "op": "between", "min": float(m.group(1)), "max": float(m.group(2))}
        )

    m = re.search(rf"TPSA:\s*(<=|<)\s*({_FLOAT_RE})", text, re.IGNORECASE)
    if m:
        add_rule({"property": "tpsa", "op": m.group(1), "value": float(m.group(2))})

    m = re.search(rf"H-bond\s+donors:\s*(<=|<)\s*({_FLOAT_RE})", text, re.IGNORECASE)
    if m:
        add_rule({"property": "hbd", "op": m.group(1), "value": float(m.group(2))})

    m = re.search(rf"H-bond\s+acceptors:\s*(<=|<)\s*({_FLOAT_RE})", text, re.IGNORECASE)
    if m:
        add_rule({"property": "hba", "op": m.group(1), "value": float(m.group(2))})

    m = re.search(rf"Rotatable\s+bonds:\s*(<=|<)\s*({_FLOAT_RE})", text, re.IGNORECASE)
    if m:
        add_rule({"property": "rotatable_bonds", "op": m.group(1), "value": float(m.group(2))})

    m = re.search(
        rf"Net\s+formal\s+charge:\s*between\s+({_FLOAT_RE})\s+and\s+({_FLOAT_RE})",
        text,
        re.IGNORECASE,
    )
    if m:
        add_rule(
            {
                "property": "formal_charge",
                "op": "between",
                "min": float(m.group(1)),
                "max": float(m.group(2)),
            }
        )

    m = re.search(rf"SA\s+score\s*(<=|<)\s*({_FLOAT_RE})", text, re.IGNORECASE)
    if m:
        add_rule({"property": "sa_score", "op": m.group(1), "value": float(m.group(2))})

    if re.search(r"PAINS\s+filter:\s*must\s+pass", text, re.IGNORECASE):
        add_rule({"property": "pains_pass", "op": "==", "value": 1, "boolean": True})

    if re.search(r"Structural\s+alerts:\s*must\s+pass", text, re.IGNORECASE):
        add_rule({"property": "structural_alerts_pass", "op": "==", "value": 1, "boolean": True})

    # Tanimoto similarity (004 >= 0.7 or 003 < 0.5)
    m = re.search(
        rf"Tanimoto\s+similarity(?:\s+to\s+reference)?(?:\s*:\s*|\s+must\s+be\s+)(>=|>|<=|<)\s*({_FLOAT_RE})",
        text,
        re.IGNORECASE,
    )
    if m:
        add_rule({"property": "tanimoto_similarity", "op": m.group(1), "value": float(m.group(2))})

    # Scaffold MCS (003 < 0.65)
    m = re.search(
        rf"Bemis-Murcko\s+scaffolds.*?must\s+be\s+(<=|<)\s*({_FLOAT_RE})",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if m:
        add_rule({"property": "scaffold_mcs", "op": m.group(1), "value": float(m.group(2))})

    # Fragment incorporation & linking (005)
    if re.search(r"Fragment\s+incorporation:", text, re.IGNORECASE):
        add_rule({"property": "fragment_incorporation", "op": "==", "value": 1, "boolean": True})
    if re.search(r"Fragment\s+linking:", text, re.IGNORECASE):
        add_rule({"property": "fragment_linking", "op": "==", "value": 1, "boolean": True})

    # Boltz binding probability (003 / 004 / 005)
    m = re.search(
        rf"(?:affinity_probability_binary|binding\s+probability)\s*(>=|>)\s*({_FLOAT_RE})",
        text,
        re.IGNORECASE,
    )
    if m:
        add_rule(
            {
                "property": "affinity_probability_binary",
                "op": m.group(1),
                "value": float(m.group(2)),
            }
        )

    # Boltz binding affinity (005)
    m = re.search(rf"affinity_pred_value\s*(<=|<)\s*({_FLOAT_RE})", text, re.IGNORECASE)
    if m:
        add_rule({"property": "affinity_pred_value", "op": m.group(1), "value": float(m.group(2))})

    # Fragment 3D pose RMSD (005)
    m = re.search(rf"Fragment\s+3D\s+pose\s+RMSD:\s*(<=|<)\s*({_FLOAT_RE})", text, re.IGNORECASE)
    if m:
        add_rule({"property": "fragment_pose_rmsd", "op": m.group(1), "value": float(m.group(2))})

    return hard


def parse_smdd_brief(text: str, *, task_id: str | None = None) -> dict[str, Any]:
    """Parse a public SMDD task description (001-005) into structured spec + scorecard rules."""
    cleaned = _normalize_whitespace(text)
    family = _detect_family(cleaned)
    deliverable = _parse_deliverable(cleaned, family)
    inputs = _parse_inputs(cleaned)
    geometry = _parse_geometry(cleaned, family)
    optimize = _parse_optimize_rules(cleaned)
    hold = _parse_hold_rules(cleaned)
    hard = _parse_hard_rules(cleaned, family)

    return {
        "schema": SMDD_BRIEF_SCHEMA,
        "task_id": task_id,
        "task_family": family,
        "deliverable": deliverable,
        "inputs": inputs,
        "geometry": geometry,
        "scorecard_rules": {
            "optimize": optimize,
            "hold": hold,
            "hard": hard,
        },
    }


def parse_smdd_brief_file(path: Path | str, *, task_id: str | None = None) -> dict[str, Any]:
    """Read a public SMDD task description text file and parse it."""
    brief_path = Path(path).expanduser().resolve()
    text = brief_path.read_text(encoding="utf-8")
    spec = parse_smdd_brief(text, task_id=task_id)
    spec["source_brief"] = str(brief_path)
    return spec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smdd-parse-brief",
        description="Parse a public SMDD task description (001-005) into md-chem scorecard rules.",
    )
    parser.add_argument("brief", type=Path, help="Path to public task_description.txt")
    parser.add_argument("--task-id", default=None, help="Optional task identifier")
    parser.add_argument("--out", type=Path, default=None, help="Write JSON output to file")
    parser.add_argument(
        "--scorecard-only",
        action="store_true",
        help="Emit only the generic {optimize, hold, hard} rules object for md-chem scorecard",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    spec = parse_smdd_brief_file(args.brief, task_id=args.task_id)
    payload = spec["scorecard_rules"] if args.scorecard_only else spec
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
