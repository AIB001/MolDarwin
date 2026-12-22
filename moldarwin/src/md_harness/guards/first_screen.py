"""Blind, predeclared first-screen delivery checks shared by dispatch and Stop."""

from __future__ import annotations

import csv
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from md_harness.ledger.models import canonical_json_bytes, sha256_bytes, sha256_file

SCREEN_ERRORS = (OSError, ValueError, TypeError, LookupError, AttributeError, OverflowError, RuntimeError, csv.Error)


def _local_file(path: Path) -> Path:
    if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"Missing or non-local first-screen file: {path.name}")
    return path


@dataclass(frozen=True)
class FirstScreen:
    """Only public registration data belongs in the isolated ranker's workspace."""

    pool_sha256: str
    top_percent: int = 20
    screen_dir: str = "artifacts/molcat/round1"

    def __post_init__(self) -> None:
        from md_harness.bridges.screen import rank_cutoff

        if not isinstance(self.pool_sha256, str) or not re.fullmatch("[0-9a-f]{64}", self.pool_sha256):
            raise ValueError("first_screen requires a pinned pool_sha256")
        rank_cutoff(0, self.top_percent)
        if (
            not isinstance(self.screen_dir, str)
            or not self.screen_dir.isprintable()
            or self.screen_dir == "."
            or Path(self.screen_dir).is_absolute()
            or ".." in Path(self.screen_dir).parts
            or str(Path(self.screen_dir)) != self.screen_dir
        ):
            raise ValueError("screen_dir must be a relative directory inside the workspace")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FirstScreen:
        return cls(
            pool_sha256=data.get("pool_sha256", ""),
            top_percent=data.get("top_percent", cls.top_percent),
            screen_dir=data.get("screen_dir", cls.screen_dir),
        )

    def contract(self) -> dict[str, Any]:
        return {"task_type": "first_screen", **asdict(self)}

    def stage(self, source: Path, workspace: Path) -> None:
        from md_harness.bridges.screen import _blind_pool

        pool = workspace / "pool.csv"
        if not source.is_file() or sha256_file(source) != self.pool_sha256:
            raise ValueError("Registered pool does not match pool_sha256")
        shutil.copyfile(source, pool)
        if sha256_file(pool) != self.pool_sha256:
            raise ValueError("Pool changed during staging")
        try:
            _blind_pool(pool)
        except csv.Error as exc:
            raise ValueError("Invalid registered pool CSV") from exc
        contract = workspace / ".md_harness" / "task_contract.json"
        contract.parent.mkdir(exist_ok=True)
        contract.write_bytes(canonical_json_bytes(self.contract()) + b"\n")

    def verify(self, workspace: Path) -> dict[str, Any]:
        """Reconstruct the canonical freeze without grading or changing the attempt."""
        from md_harness.bridges import screen

        root = workspace / self.screen_dir
        receipt = _local_file(root / "receipt.json")
        raw = receipt.read_bytes()
        frozen = screen._load_json(raw.decode("utf-8"))
        if not isinstance(frozen, dict) or frozen.get("schema") != "md-frozen-screen/1":
            raise ValueError("Invalid frozen screen receipt")
        paths = {
            "pool": workspace / "pool.csv",
            "scores": workspace / "scores.json",
            "trace": root / "funnel_trace.jsonl",
            "shortlist": root / screen.SHORTLIST_NAME,
        }
        exits = workspace / "exits.jsonl"
        if exits.exists() or exits.is_symlink():
            paths["exits"] = exits
        for path in paths.values():
            _local_file(path)
        for name in ("trace", "shortlist"):
            path = paths[name]
            if frozen.get(f"{name}_path") not in (str(path), str(path.relative_to(workspace))):
                raise ValueError(f"Frozen {name} path does not belong to this attempt")

        # An internally consistent set of child-supplied hashes is not evidence of
        # full coverage. Replay the bridge's exact parent join, ranking and CSV writer.
        with TemporaryDirectory() as scratch:
            expected = screen.freeze_screen(
                pool=paths["pool"], scores=paths["scores"], exits=paths.get("exits"),
                output_dir=Path(scratch) / "freeze", ledger_dir=None, top_percent=self.top_percent,
            )
        expected.update(trace_path=frozen["trace_path"], shortlist_path=frozen["shortlist_path"])
        if expected["sha256"]["pool"] != self.pool_sha256:
            raise ValueError("Frozen pool differs from registration")
        if canonical_json_bytes(frozen) != canonical_json_bytes(expected):
            raise ValueError("Frozen receipt differs from the registered whole-pool replay")
        for name, path in paths.items():
            if sha256_file(_local_file(path)) != expected["sha256"][name]:
                raise ValueError(f"Frozen {name} hash mismatch")
        if _local_file(receipt).read_bytes() != raw:
            raise ValueError("Frozen receipt changed during verification")
        return {**frozen, "receipt_sha256": sha256_bytes(raw)}
