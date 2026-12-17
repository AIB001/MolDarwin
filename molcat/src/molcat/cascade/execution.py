"""Reconcile a cascade with durable run state and artifact row counts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from molcat.artifacts import LocalArtifactStore, canonical_json_bytes, sha256_bytes
from molcat.cascade.funnel import FunnelReport
from molcat.cascade.lower import LoweredCascade
from molcat.cascade.models import CascadeConfig
from molcat.errors import PipelineError
from molcat.io.atomic import atomic_write_bytes
from molcat.runtime.models import RunState, validate_run_id

REPORT_SCHEMA = "molcat.module_execution/v1"


def report_path(workspace: Path, run_id: str) -> Path:
    """Reject symlinks before publication and before read-only verification."""
    validate_run_id(run_id)
    current = workspace
    for name in ("reports", run_id, "module_execution_report.json"):
        current = current / name
        if current.is_symlink():
            raise ValueError(f"unsafe execution report path: {current}")
    return current


def _skipped(cascade: CascadeConfig) -> list[dict[str, str]]:
    """Record known omissions without pretending every other plugin was requested."""
    reasons: dict[str, str] = {}
    unavailable = cascade.metadata.get("unavailable_optional_backends")
    if isinstance(unavailable, list):
        for item in unavailable:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                reasons[item["id"]] = str(item.get("reason") or "unavailable")
    omitted = cascade.metadata.get("intent_omitted")
    if isinstance(omitted, dict):
        reasons.update({name: str(reason) for name, reason in omitted.items()})
    disabled = cascade.metadata.get("intent_disabled")
    if isinstance(disabled, list):
        for name in disabled:
            if isinstance(name, str):
                reasons[name] = "disabled by request"
    for tier in cascade.tiers:
        for criterion in tier.criteria:
            if not tier.enabled or not criterion.enabled:
                reasons[criterion.id] = "disabled in cascade"
            else:
                reasons.pop(criterion.id, None)
    for step in (cascade.standardize, *cascade.finalize.steps):
        if step is not None and not step.enabled:
            reasons[step.id] = "disabled in cascade"
    return [{"id": name, "reason": reasons[name]} for name in sorted(reasons)]


def execution_report(
    cascade: CascadeConfig,
    lowered: LoweredCascade,
    state: RunState,
    funnel: FunnelReport,
    store: LocalArtifactStore,
    *,
    config_sha256: str,
    library_sha256: str | None,
) -> dict[str, Any]:
    """Only saved stages can contribute execution evidence. Keep cache hits distinct."""
    counts = {
        step.stage_id: step
        for step in (
            funnel.ingest,
            *funnel.preparation,
            *(step for tier in funnel.tiers for step in tier.steps),
            *funnel.finalize,
        )
        if step is not None
    }
    settings = {stage.id: stage.config for stage in lowered.pipeline.stages}
    origins = {origin.stage_id: origin for origin in lowered.origins}
    stages = []
    exclusion_results: dict[str, Any] = {}
    priority_results: dict[str, Any] = {}
    mmpbsa_results: dict[str, Any] = {}
    for saved in state.stages:
        origin = origins[saved.stage_id]
        step = counts[saved.stage_id]
        # Checkpoints contain the fully resolved plugin settings. Failed or
        # pending steps have only their requested settings.
        effective = settings[saved.stage_id]
        if saved.output_ref is not None:
            manifest = store.get_manifest(saved.output_ref.artifact_id)
            params = manifest.metadata.get("plugin_config")
            if isinstance(params, dict):
                effective = params
            response = manifest.metadata.get("response_metadata")
            if isinstance(response, dict) and effective.get("excluded_parent_ids"):
                exclusion_results[saved.stage_id] = response.get("parent_exclusions")
            if isinstance(response, dict) and effective.get("priority_parent_ids"):
                priority_results[saved.stage_id] = response.get("priority_selection")
            if isinstance(response, dict) and effective.get("mmpbsa_scores"):
                mmpbsa_results[saved.stage_id] = response.get("mmpbsa_selection")
            if origin.role == "ingest":
                digest = response.get("source_blob_sha256") if isinstance(response, dict) else None
                if digest is not None and digest != library_sha256:
                    raise PipelineError(
                        "library differs from the verified run's input snapshot",
                        code="CASCADE_INPUT_CHANGED",
                    )
        stages.append(
            {
                **saved.model_dump(mode="json"),
                **step.as_dict(),
                "tier_id": origin.tier_id,
                "settings": effective,
            }
        )
    return {
        "schema": REPORT_SCHEMA,
        "run_id": state.run_id,
        "revision_id": state.revision_id,
        "status": state.status.value,
        "error": state.error.model_dump(mode="json") if state.error else None,
        "preset": cascade.metadata.get("intent_preset"),
        "config_sha256": config_sha256,
        "library_sha256": library_sha256,
        "library": lowered.library_path,
        "requested": cascade.metadata.get("intent_enabled", []),
        **(
            {"prism_feedback": cascade.metadata["prism_feedback"]}
            if "prism_feedback" in cascade.metadata
            else {}
        ),
        **({"parent_exclusions": exclusion_results} if exclusion_results else {}),
        **({"priority_selection": priority_results} if priority_results else {}),
        **({"mmpbsa_selection": mmpbsa_results} if mmpbsa_results else {}),
        "stages": stages,
        "skipped": _skipped(cascade),
        "funnel": funnel.as_dict(),
    }


def publish_report(workspace: Path, report: dict[str, Any]) -> dict[str, str]:
    path = report_path(workspace, report["run_id"])
    data = canonical_json_bytes(report) + b"\n"
    atomic_write_bytes(path, data)
    return {
        "module_execution_report": str(path),
        "module_execution_report_sha256": sha256_bytes(data),
    }
