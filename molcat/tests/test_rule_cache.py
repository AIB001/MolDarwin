"""Synthetic local inputs for stage, shard, and process-local rule caches."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from molcat.errors import ArtifactIntegrityError, PluginError
from molcat.plugins import create_builtin_registry
from molcat.plugins.builtin import rd_filters_alerts as alerts
from molcat.runtime import LocalRunner, StageRunStatus
from molcat.runtime.cache import stage_cache_key
from molcat.runtime.cache_inputs import external_input_digests


def _rules(path: Path, symbol: str) -> str:
    data = f"rule_id,rule_set_name,description,smarts,max\n1,Glaxo,example,{symbol},0\n"
    path.write_bytes(data.encode())
    return hashlib.sha256(data.encode()).hexdigest()


def _pipeline(root, **config):
    source = root / "source.csv"
    source.write_text("smiles\nCCO\nCCN\nCCC\n", encoding="utf-8")
    return {
        "name": "synthetic",
        "stages": [
            {"id": "input", "slot": "source", "plugin": "source.delimited_smiles@0.1.0",
             "config": {"path": str(source)}},
            {"id": "register", "slot": "standardize",
             "plugin": "chemistry.rdkit_standardize@0.1.0"},
            {"id": "rules", "slot": "gate", "plugin": "chemistry.rd_filters_alerts@0.1.0",
             "config": {"alerts_path": str(root / "rules.csv"), **config}},
            {"id": "select", "slot": "selector", "plugin": "select.native_hash_budget@0.1.0",
             "config": {"target_count": 1}},
        ],
    }


def _rows(runner, stage, port="primary"):
    ref = runner.store.verify(stage.output_ref.artifact_id).dataset_ref(port)
    root = runner.store.resolve_dataset(ref)
    return pq.read_table([root / name for name in ref.file_paths]).to_pylist()


def test_stage_and_catalog_follow_same_path_edits(tmp_path):
    rules = tmp_path / "rules.csv"
    first = _rules(rules, "O")
    stamp = rules.stat()
    runner = LocalRunner(tmp_path / "workspace", plugins=create_builtin_registry())
    pipeline = runner.compile(_pipeline(tmp_path))
    gate = pipeline.stages[2]
    key = stage_cache_key(gate)
    original = runner.run(pipeline, run_id="first")
    assert {p["parent_smiles"] for p in _rows(runner, original.stages[2])} == {"CCC", "CCN"}
    cached = runner.run(pipeline, run_id="same")
    assert cached.stages[2].status is StageRunStatus.CACHED
    assert cached.stages[2].cache_key == original.stages[2].cache_key
    runner.run(pipeline, run_id="same", resume=True)

    second = _rules(rules, "N")
    os.utime(rules, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert second != first and stage_cache_key(gate) != key
    with pytest.raises(ArtifactIntegrityError, match="cache key"):
        runner.run(pipeline, run_id="same", resume=True)
    changed = runner.run(pipeline, run_id="changed")
    assert changed.stages[1].status is StageRunStatus.CACHED
    assert changed.stages[2].status is StageRunStatus.SUCCEEDED
    assert changed.stages[2].cache_key != original.stages[2].cache_key
    manifest = runner.store.verify(changed.stages[2].output_ref.artifact_id)
    assert manifest.metadata["external_inputs_sha256"] == {"alerts_path": second}
    assert manifest.metadata["response_metadata"]["alerts_sha256"] == second
    assert {p["parent_smiles"] for p in _rows(runner, changed.stages[2])} == {"CCC", "CCO"}
    registered = {p["parent_id"] for p in _rows(runner, changed.stages[1])}
    filtered = {d["entity_id"] for d in _rows(runner, changed.stages[2], "decisions")
                if d["outcome"] == "REJECT"}
    ranked_out = {s["parent_id"] for s in _rows(runner, changed.stages[3], "selection")
                  if not s["selected"]}
    retained = {p["parent_id"] for p in _rows(runner, changed.stages[3])}
    assert len(filtered) == len(ranked_out) == len(retained) == 1
    assert registered == filtered | ranked_out | retained


def test_pinned_table_is_reverified_on_warm_hits(tmp_path):
    path = tmp_path / "rules.csv"
    pin = _rules(path, "O")
    runner = LocalRunner(tmp_path / "workspace", plugins=create_builtin_registry())
    pipeline = _pipeline(tmp_path, expected_alerts_sha256=pin)
    runner.run(pipeline, run_id="first")
    prepared = alerts._prepared(str(path), pin, ("Glaxo",))
    assert alerts._prepared(str(path), pin, ("Glaxo",))[-1] is prepared[-1]
    _rules(path, "N")
    with pytest.raises(PluginError) as error:
        alerts._prepared(str(path), pin, ("Glaxo",))
    assert error.value.code == "RD_FILTERS_ALERTS_DIGEST_MISMATCH"
    with pytest.raises(PluginError) as error:
        runner.run(pipeline, run_id="second")
    assert error.value.code == "RD_FILTERS_ALERTS_DIGEST_MISMATCH"


def test_unpinned_memo_compiles_new_bytes_at_same_path(tmp_path):
    path = tmp_path / "rules.csv"
    _rules(path, "O")
    original = alerts._prepared(str(path), None, ("Glaxo",))
    changed = _rules(path, "N")
    updated = alerts._prepared(str(path), None, ("Glaxo",))
    assert updated[1] == changed and updated[2]["1"].smarts == "N"
    assert updated[-1] is not original[-1]


def test_parent_substitution_with_unchanged_counts_is_not_published(tmp_path, monkeypatch):
    _rules(tmp_path / "rules.csv", "O")
    runner = LocalRunner(tmp_path / "workspace", plugins=create_builtin_registry())
    execute = alerts.RdFiltersAlertsPlugin.execute

    def substitute(self, request, context):
        response = execute(self, request, context)
        path = context.staging_root / response.outputs["decisions"].file_paths[0]
        data = pq.read_table(path)
        rows = data.to_pylist()
        rows[0]["entity_id"] = "parent:sha256:" + "0" * 64
        pq.write_table(pa.Table.from_pylist(rows, schema=data.schema), path)
        return response

    monkeypatch.setattr(alerts.RdFiltersAlertsPlugin, "execute", substitute)
    with pytest.raises(PluginError) as error:
        runner.run(_pipeline(tmp_path), run_id="incomplete")
    assert error.value.code == "RUNTIME_PARENT_COVERAGE_MISMATCH"
    assert {
        runner.store.get_manifest(ref.artifact_id).producer.plugin_id
        for ref in runner.store.list_refs()
    } == {"source.delimited_smiles", "chemistry.rdkit_standardize"}


def test_rule_replaced_between_lookup_and_execution(tmp_path, monkeypatch):
    path = tmp_path / "rules.csv"
    _rules(path, "O")
    runner = LocalRunner(tmp_path / "workspace", plugins=create_builtin_registry())
    execute = alerts.RdFiltersAlertsPlugin.execute

    def replace_and_execute(self, request, context):
        _rules(path, "N")
        return execute(self, request, context)

    monkeypatch.setattr(alerts.RdFiltersAlertsPlugin, "execute", replace_and_execute)
    with pytest.raises(PluginError) as error:
        runner.run(_pipeline(tmp_path), run_id="change")
    assert error.value.code == "RD_FILTERS_ALERTS_DIGEST_MISMATCH"


def test_additional_rule_files_are_content_bound(tmp_path):
    path = tmp_path / "rules.csv"
    for plugin, config in (
        ("chemistry.medchem_alerts", {"alerts_db_path": str(path)}),
        ("applicability.rdkit_reference_similarity", {"reference_path": str(path)}),
        ("synthesis.aizynthfinder", {"dependency_files": {"policy": str(path)}}),
    ):
        _rules(path, "O")
        original = external_input_digests(plugin, config)
        _rules(path, "N")
        assert external_input_digests(plugin, config) != original
