"""Independent, additive postconditions for local task deliverables."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from md_harness.bridges.review import digest

CHECKS = ("structured", "artifact", "checksum")


def delivery_contract(workflow: dict) -> dict:
    """Freeze caller requirements separately from the replaceable policy."""
    checks = workflow.get("require", [])
    outputs = workflow.get("outputs", [])
    report = workflow.get("native_report")
    if (
        not isinstance(checks, list)
        or any(key not in CHECKS for key in checks)
        or len(checks) != len(set(checks))
        or not isinstance(outputs, list)
        or any(
            not isinstance(p, str)
            or not p
            or Path(p).is_absolute()
            or ".." in Path(p).parts
            or p == "."
            or str(Path(p)) != p
            for p in outputs
        )
        or len(outputs) != len(set(outputs))
        or ("native_report" in workflow and report not in outputs)
    ):
        raise ValueError("Invalid delivery contract")
    return {
        "base_require": sorted(checks),
        "outputs": sorted(outputs),
        "native_report": report,
    }


def check_delivery(
    record: dict, output: dict | None, root: Path, workspace: Path, binding: dict | None = None
) -> tuple[list[str], list[str], str, dict | None]:
    """Apply the same non-negotiable checks at dispatch and independent replay."""
    if (output and record.get("owner") == "molcat" and record.get("pillar_operation") == "status"
            and output.get("schema_version") == "molcat.run/v1" and output.get("status") == "SUCCEEDED"):
        output = {**output, "status": "ok"}
    if output and "pillar_operation" in record and "status" not in output and "ok" not in output:
        from md_harness.dispatch.pillars import structured_report

        # Apply the same shape check on initial receipt and replay. Never add artifacts.
        if structured_report(record["owner"], record["pillar_operation"], output):
            output = {**output, "ok": True}
    facts, errors, files = evidence(output, root)
    errors.extend("missing_" + key for key in record["base_require"] if key not in facts)
    if record.get("reject_empty_delivery") and (output or {}).get("artifacts") == []:
        errors.append("missing_artifact")
    if "table" in record or binding is not None:
        from md_harness.dispatch.adaptation import prepare_table

        try:
            selection = prepare_table(
                record["owner"],
                binding,
                workspace,
                root.parent / "table",
                replay=True,
            )
            if selection != record.get("table"):
                errors.append("table_mismatch")
        except (ValueError, KeyError, OSError, TypeError):
            errors.append("invalid_table_evidence")
    review = None
    if not errors and record["outputs"]:
        # Only compare paths after evidence() verifies confinement, files and digests.
        # A worker may use absolute paths for workspace-relative contract outputs.
        declared = set()
        for item in (output or {}).get("artifacts", []):
            name = item["path"] if isinstance(item, dict) else item
            try:
                declared.add(str((root / name).resolve().relative_to(root.resolve())))
            except (OSError, RuntimeError, ValueError):
                errors.append("unavailable_artifact")
        if not set(record["outputs"]) <= declared:
            errors.append("missing_output")
        elif record["native_report"] is not None:
            from md_harness.dispatch.native import stage_review

            try:
                review, _ = stage_review(record["owner"], root / record["native_report"], workspace)
                if review["required"]:
                    errors.append("review_required")
            except (ValueError, OSError, TypeError, KeyError, ImportError):
                errors.append("invalid_native_report")
    return facts, errors, files, review


def evidence(output: dict | None, workspace: Path) -> tuple[list[str], list[str], str]:
    """Observe output bytes. A declared but invalid artifact is always a failure."""
    observed, failures, hashes = [], [], []

    def result(error=None):
        return observed, failures + ([error] if error else []), digest(hashes)

    if output is None:
        return result()
    if output.get("ok", True) is not True or output.get("status", "ok") != "ok":
        failures.append("child_failed")
    if output.get("ok") is True or output.get("status") == "ok":
        observed.append("structured")
    items = output.get("artifacts", [])
    if not isinstance(items, list):
        return result("invalid_artifacts")
    if not items:
        return result()
    root = workspace.resolve()
    complete = True
    for item in items:
        obj = item if isinstance(item, dict) else {"path": item}
        name = obj.get("path")
        if not isinstance(name, str) or not name:
            return result("invalid_artifact_path")
        try:
            path = (root / name).resolve()
            if not path.is_relative_to(root) or not path.is_file() or not path.stat().st_size:
                return result("unavailable_artifact")
            sha = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(65536), b""):
                    sha.update(chunk)
            hashes.append(sha.hexdigest())
            if "sha256" not in obj:
                complete = False
            elif hashes[-1] != obj["sha256"]:
                return result("checksum_mismatch")
        except (OSError, ValueError, RuntimeError):
            return result("unavailable_artifact")
    observed.append("artifact")
    if complete:
        observed.append("checksum")
    return result()


def verify_execution(trace_path: Path, workspace: Path) -> dict:
    """Recompute facts from the original outputs and check the selected installed rule."""
    from md_harness.dispatch.recipes import revision, select_plan, symbols
    from md_harness.dispatch.subagent_runner import _try_parse_json_stdout

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    if not isinstance(trace, dict) or not isinstance(trace.get("execution"), dict):
        raise ValueError("Expected an execution-enabled subagent trace")
    record = trace["execution"].copy()
    if record.pop("sha256", None) != digest(record) or record.get("owner") != trace.get("role"):
        raise ValueError("Inconsistent execution record")
    if (
        record.get("schema") != "md-execution/1"
        or record.get("revision") != revision()
        or record.get("source") not in ("auto", "explicit")
        or record.get("run") != digest(trace.get("run_id"))
        or not isinstance(trace.get("stdout"), str)
        or not {
            "owner",
            "interface",
            "rule",
            "require",
            "facts",
            "raw_ok",
            "base_require",
            "outputs",
            "native_report",
        }
        <= record.keys()
    ):
        raise ValueError("Inconsistent execution revision or run")
    symbols(record.get("steps"), 4)
    symbols(record.get("traits"))
    contract = delivery_contract(
        {
            "require": record["base_require"],
            "outputs": record["outputs"],
            **(
                {"native_report": record["native_report"]}
                if record["native_report"] is not None
                else {}
            ),
        }
    )
    if contract != trace.get("delivery") or any(record[k] != v for k, v in contract.items()):
        raise ValueError("Changed delivery contract")
    plan = select_plan(record["owner"], record["interface"], record["traits"], workspace)
    reasons = []
    if record["rule"] != plan.get("id") or record["require"] != plan.get("require", []):
        reasons.append("policy_mismatch")
    if record["source"] == "auto" and record["steps"] != plan.get("steps", []):
        reasons.append("plan_mismatch")
    routes = trace.get("pillar_calls", [])
    if routes or "pillar_calls" in record:
        if record.get("pillar_calls") != digest(routes):
            reasons.append("changed_dispatch")
    attempted = trace.get("preparations", [])
    if record.get("preparations") != digest(attempted):
        reasons.append("changed_preparation")
    if (
        not isinstance(attempted, list)
        or any(
            not isinstance(a, dict) or a.get("ok") is not True or a.get("exit_code") != 0
            for a in attempted
        )
        or [a.get("tool") for a in attempted] != record["steps"]
    ):
        reasons.append("incomplete_preparation")
    if trace.get("exit_code") != 0 or trace.get("status") != "ok" or not record["raw_ok"]:
        reasons.append("process_failed")
    facts, errors, files, review = check_delivery(
        record,
        _try_parse_json_stdout(trace["stdout"]),
        trace_path.parent / "workspace",
        workspace,
        trace.get("prepare_table"),
    )
    if review != trace.get("review"):
        reasons.append("review_changed")
    if facts != record["facts"] or record.get("output") != digest([trace["stdout"], files]):
        reasons.append("evidence_changed")
    reasons.extend(errors)
    reasons.extend("missing_" + k for k in plan.get("require", []) if k not in facts)
    return {
        "ok": not reasons,
        "rule": plan.get("id"),
        "facts": facts,
        "failures": reasons,
        **contract,
        **({"review": review} if review is not None else {}),
    }
