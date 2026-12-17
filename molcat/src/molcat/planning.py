"""Local and MCP cascade clients sharing the CLI preflight and execution path."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _cascade(
    config_path: str | Path,
    library: str | Path,
    workspace: str | Path,
    *,
    dry_run: bool,
    molecule_format: str = "auto",
    smiles_column: str | None = None,
    id_column: str | None = None,
    target: dict[str, Any] | None = None,
    allow_copyleft: bool = False,
    workers: int = 0,
    device: str = "auto",
    run_id: str | None = None,
    force: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    from molcat.cli import _TargetArguments, screen_payload

    source = Path(library).expanduser().resolve()
    if not source.is_file() and not (
        source.is_dir() and molecule_format in {"auto", "mol2-directory"}
    ):
        raise FileNotFoundError(source)
    if workers < 0:
        raise ValueError("workers must be nonnegative")
    reader = {"smiles_column": smiles_column, "id_column": id_column}
    code, payload = screen_payload(
        Path(config_path).expanduser().resolve(),
        library=source,
        workspace=Path(workspace).expanduser().resolve(),
        molecule_format=molecule_format,
        reader={key: value for key, value in reader.items() if value},
        target=_TargetArguments(),
        target_override=target,
        allow_copyleft=allow_copyleft,
        workers=workers or None,
        device=device,
        run_id=run_id or None,
        force=force,
        resume=resume,
        dry_run=dry_run,
        as_json=True,
        cascade_only=True,
    )
    payload["stage_count"] = len(payload["stages"])
    if dry_run:
        payload["assets_provisioned"] = payload["assets"]
        payload["backends_required"] = payload["backends"]
    else:
        payload["ok"] = code == 0 and payload.get("status") == "SUCCEEDED"
        payload["stages"] = [
            {
                "stage_id": stage["stage_id"],
                "plugin": stage["plugin_key"],
                "status": stage["status"],
                "attempts": stage["attempts"],
                "artifact_id": (stage.get("output_ref") or {}).get("artifact_id"),
                "error": stage.get("error"),
            }
            for stage in payload["stages"]
        ]
    return payload


def plan_screen(
    config_path: str | Path, library: str | Path, workspace: str | Path, **options: Any
) -> dict[str, Any]:
    """Return a JSON-ready cascade plan without executing any stages."""
    return _cascade(config_path, library, workspace, dry_run=True, **options)


def screen_cascade(
    config_path: str | Path, library: str | Path, workspace: str | Path, **options: Any
) -> dict[str, Any]:
    """Run in a worker and preserve execution evidence and resume checks."""
    return _cascade(config_path, library, workspace, dry_run=False, **options)
