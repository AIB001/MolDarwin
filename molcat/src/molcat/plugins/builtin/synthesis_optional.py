"""Optional synthesis models, with one registered evidence row per input parent."""

from __future__ import annotations

import importlib
import json
import math
import os
import subprocess
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from importlib import metadata
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import Field, ValidationError, ValidationInfo, field_validator

from molcat.chemistry.datasets import (
    discover_contract_files,
    iter_contract_batches,
    require_single_input,
)
from molcat.config.canonical import canonical_json, canonical_sha256
from molcat.config.models import StrictFrozenModel
from molcat.contracts import PARENT_V1, SYNTHESIS_SCORE_V1
from molcat.errors import PluginError
from molcat.plugins.api import PendingOutput, StageContext, StageRequest, StageResponse
from molcat.plugins.builtin._machine_paths import absolute_path
from molcat.plugins.manifest import Cardinality, Determinism, PluginDescriptor, PluginKind


class ProxyConfig(StrictFrozenModel):
    schema_version: int = Field(default=1, ge=1, le=1)
    batch_size: int = Field(default=2048, ge=1, le=65536)


class RAScoreConfig(ProxyConfig):
    # The upstream XGBoost scorer deserializes its bundled pickle on construction.
    allow_unsafe_model_deserialization: bool = False


class SyntheseusConfig(StrictFrozenModel):
    schema_version: int = Field(default=1, ge=1, le=1)
    executable: str
    inventory_smiles_file: str
    model_dir: str
    model_class: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$", max_length=64)
    max_molecules: int = Field(default=100, ge=1, le=10000)
    time_limit_s: int = Field(default=60, ge=1, le=86400)

    @field_validator("executable", "inventory_smiles_file", "model_dir")
    @classmethod
    def validate_path(cls, value: str, info: ValidationInfo) -> str:
        return absolute_path(value, field=info.field_name or "path")


def _descriptor(key: str, label: str, description: str) -> PluginDescriptor:
    return PluginDescriptor(
        id=f"synthesis.{key}",
        version="0.1.0",
        kind=PluginKind.SYNTHESIS,
        inputs=(PARENT_V1.id,),
        outputs=(PARENT_V1.id, SYNTHESIS_SCORE_V1.id),
        output_ports={"primary": PARENT_V1.id, "synthesis_scores": SYNTHESIS_SCORE_V1.id},
        cardinality=Cardinality.ONE_TO_ONE,
        # Installed checkpoints and stock can change independently of the config.
        determinism=Determinism.NON_DETERMINISTIC,
        display_name=label,
        description=description,
    )


def _load_proxy(engine: str, config: ProxyConfig) -> Callable[[str], Any]:
    if engine == "rascore":
        if not isinstance(config, RAScoreConfig) or not config.allow_unsafe_model_deserialization:
            raise PluginError(
                "RAscore requires explicit trust in its packaged XGB weights",
                code="INTENT_MODEL_TRUST_REQUIRED",
            )
        module = importlib.import_module("RAscore.RAscore_XGB")
        return module.RAScorerXGB().predict
    if engine == "syba":
        model = importlib.import_module("syba.syba").SybaClassifier()
        model.fitDefaultScore()
        return lambda smiles: model.predict(smi=smiles)
    raise PluginError("Unknown synthesis backend", code="SYNTHESIS_BACKEND_UNKNOWN")


def _search_scores(config: SyntheseusConfig, smiles: list[str]) -> list[float]:
    """Run one CPU batch in its own environment. Missing records are failures."""
    executable = Path(config.executable)
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError("Syntheseus executable is unavailable")
    if not Path(config.inventory_smiles_file).is_file() or not Path(config.model_dir).is_dir():
        raise ValueError("Syntheseus requires local stock and a local model directory")
    with tempfile.TemporaryDirectory(prefix="molcat-search-") as folder:
        root = Path(folder)
        targets = root / "targets.smi"
        targets.write_text("\n".join(smiles) + "\n", encoding="utf-8")
        out = root / "results"
        argv = [
            str(executable),
            "search",
            f"search_targets_file={targets}",
            f"inventory_smiles_file={config.inventory_smiles_file}",
            f"model_class={config.model_class}",
            f"model_dir={config.model_dir}",
            f"time_limit_s={config.time_limit_s}",
            f"results_dir={out}",
            "append_timestamp_to_dir=false",
            "use_gpu=false",
            "num_routes_to_plot=0",
            "save_graph=false",
        ]
        env = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP"):
            env.pop(key, None)
        try:
            subprocess.run(
                argv,
                cwd=root,
                env=env,
                check=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=120 + len(smiles) * config.time_limit_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise PluginError("Syntheseus timed out", code="SYNTHESIS_SEARCH_TIMEOUT") from exc
        except subprocess.CalledProcessError as exc:
            raise PluginError(
                "Syntheseus search failed",
                code="SYNTHESIS_SEARCH_FAILED",
                context={"exit_code": exc.returncode},
            ) from exc
        run = out / config.model_class
        scores = []
        for index, expected in enumerate(smiles):
            directory = run if len(smiles) == 1 else run / str(index)
            stats = json.loads((directory / "stats.json").read_text(encoding="utf-8"))
            if (
                not isinstance(stats, dict)
                or type(stats.get("index")) is not int
                or stats["index"] != index
                or stats.get("smiles") != expected
            ):
                raise ValueError(f"Syntheseus target mismatch at position {index}")
            seconds = stats.get("soln_time_wallclock")
            if type(seconds) not in (int, float) or math.isnan(seconds) or seconds < 0:
                raise ValueError("Invalid Syntheseus solution time")
            # The native search uses positive infinity for a completed unsolved target.
            scores.append(0.0 if seconds == math.inf else 1.0)
        return scores


class _SynthesisModel:
    descriptor: PluginDescriptor
    config_model: type[ProxyConfig] | type[SyntheseusConfig]

    def execute(self, request: StageRequest, context: StageContext) -> StageResponse:
        source = require_single_input(request.inputs, contract_id=PARENT_V1.id)
        engine = self.descriptor.id.split(".")[-1]
        try:
            config = self.config_model.model_validate(dict(request.config))
        except ValidationError as exc:
            raise PluginError(
                "Invalid synthesis model settings",
                code="PLUGIN_CONFIG_INVALID",
                context={"engine": engine, "errors": str(exc)},
            ) from exc
        try:
            return self._score(source, context, engine, config)
        except PluginError:
            raise
        except Exception as exc:
            raise PluginError(
                f"{engine} failed: {exc}",
                code="SYNTHESIS_SCORE_FAILED",
                context={"engine": engine, "error_type": type(exc).__name__},
            ) from exc

    def _score(self, source, context, engine, config):
        paths = {
            "primary": "datasets/parents/part-00000.parquet",
            "synthesis_scores": "datasets/synthesis_scores/part-00000.parquet",
        }
        search = isinstance(config, SyntheseusConfig)
        provenance = {
            "engine": engine,
            "plugin": self.descriptor.key,
            "settings": config.model_dump(mode="json"),
        }
        if search:
            files = discover_contract_files(source, PARENT_V1)
            if sum(pq.read_metadata(path).num_rows for path in files) > config.max_molecules:
                raise PluginError(
                    "Syntheseus shortlist exceeds max_molecules", code="SYNTHESIS_INPUT_LIMIT"
                )
            batch_size = config.max_molecules
            predict = None
        else:
            batch_size = config.batch_size
            predict = _load_proxy(engine, config)
            try:
                provenance["version"] = metadata.version(engine)
            except metadata.PackageNotFoundError:
                provenance["version"] = "unknown"
        method = engine + ":sha256:" + canonical_sha256(provenance)
        count = 0
        with ExitStack() as stack:
            writers = {}
            for port, contract in (
                ("primary", PARENT_V1),
                ("synthesis_scores", SYNTHESIS_SCORE_V1),
            ):
                path = context.staging_root / paths[port]
                path.parent.mkdir(parents=True, exist_ok=True)
                stream = stack.enter_context(path.open("xb"))
                writers[port] = stack.enter_context(
                    pq.ParquetWriter(stream, contract.schema, compression="zstd")
                )
            for batch in iter_contract_batches(source, PARENT_V1, batch_size=batch_size):
                if not batch.num_rows:
                    continue
                count += batch.num_rows
                if search and count > config.max_molecules:
                    raise PluginError(
                        "Syntheseus shortlist exceeds max_molecules", code="SYNTHESIS_INPUT_LIMIT"
                    )
                rows = batch.select(["parent_id", "parent_smiles"]).to_pylist()
                smiles = [row["parent_smiles"] for row in rows]
                if any(
                    not isinstance(s, str) or not s or any(c.isspace() for c in s) for s in smiles
                ):
                    raise ValueError("Invalid registered parent SMILES")
                values = _search_scores(config, smiles) if search else [predict(s) for s in smiles]
                evidence = []
                for row, value in zip(rows, values, strict=True):
                    if isinstance(value, (bool, str, bytes)) or not math.isfinite(float(value)):
                        raise ValueError(f"Invalid {engine} score for {row['parent_id']}")
                    score = float(value)
                    if engine == "rascore" and not 0 <= score <= 1:
                        raise ValueError("RAscore probability outside [0, 1]")
                    warnings = (
                        (["SEARCH_UNSOLVED"] if not score else [])
                        if search
                        else ["SYNTHESIS_PROXY_NOT_ROUTE"]
                    )
                    evidence.append(
                        {
                            "parent_id": row["parent_id"],
                            "method_id": method,
                            "direction": "HIGHER_EASIER",
                            "score": score,
                            "domain": self.descriptor.description,
                            "warning_codes_json": canonical_json(warnings),
                        }
                    )
                writers["primary"].write_batch(batch)
                writers["synthesis_scores"].write_table(
                    pa.Table.from_pylist(evidence, schema=SYNTHESIS_SCORE_V1.schema)
                )
        if not count:
            raise PluginError("No parents supplied", code="SYNTHESIS_EMPTY_INPUT")
        return StageResponse(
            outputs={
                "primary": PendingOutput(PARENT_V1.id, (paths["primary"],), {"row_count": count}),
                "synthesis_scores": PendingOutput(
                    SYNTHESIS_SCORE_V1.id,
                    (paths["synthesis_scores"],),
                    {"row_count": count, "method_id": method},
                ),
            },
            metadata={
                "input_count": count,
                "output_count": count,
                "method_id": method,
                "direction": "HIGHER_EASIER",
                "backend": engine,
                "proxy_not_route": not search,
            },
        )


class RAScorePlugin(_SynthesisModel):
    descriptor = _descriptor("rascore", "RAscore", "XGB probability of search success")
    config_model = RAScoreConfig


class SybaPlugin(_SynthesisModel):
    descriptor = _descriptor("syba", "SYBA", "Signed SYBA accessibility score")
    config_model = ProxyConfig


class SyntheseusPlugin(_SynthesisModel):
    descriptor = _descriptor("syntheseus", "Syntheseus", "Search solved within budget (1 or 0)")
    config_model = SyntheseusConfig
