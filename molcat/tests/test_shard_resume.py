"""Range and input integrity across interrupted, adaptive Parquet maps."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from molcat.parallel import ShardError, ShardOutcome, ShardTask, StageResources, shards
from molcat.parallel.progress import read_progress


def _write(path: Path, values: range) -> None:
    pq.write_table(pa.table({"id": pa.array(values, type=pa.int64())}), path, row_group_size=97)


def _copy(task: ShardTask) -> ShardOutcome:
    batches = list(shards.iter_shard_batches(task, batch_size=83))
    table = pa.Table.from_batches(batches, schema=pa.schema([("id", pa.int64())]))
    pq.write_table(table, task.output_paths["primary"])
    return ShardOutcome(table.num_rows, {"primary": table.num_rows}, {"seen": table.num_rows})


def _run(root: Path, attempt: str, lanes: int = 1, **options):
    return shards.run_sharded(
        worker=options.pop("worker", _copy),
        input_files=options.pop("input_files", [root / "input.parquet"]),
        output_paths={"primary": "part-00000.parquet"},
        staging_root=root / attempt,
        resources=StageResources(
            checkpoint_dir=root / "checkpoints", workers=lanes, devices=("cpu",) * lanes,
            shard_rows=65_536,
        ),
        **options,
    )


def _ids(root: Path, result) -> list[int]:
    return pq.read_table([root / path for path in result.file_paths["primary"]])["id"].to_pylist()


@pytest.mark.parametrize(("before", "after", "ceiling", "expected_reuse"), [
    (4, 1, 65_536, 0), (1, 4, 65_536, 0), (1, 4, 12_500, 1),
])
def test_interrupted_adaptive_map(
    tmp_path, monkeypatch, before, after, ceiling, expected_reuse,
):
    _write(tmp_path / "input.parquet", range(50_000))
    write_checkpoint = shards._write_checkpoint

    def interrupt(*args, **kwargs):
        write_checkpoint(*args, **kwargs)
        raise InterruptedError("after first completed shard")

    with monkeypatch.context() as patch:
        patch.setattr(shards, "_write_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            _run(tmp_path, "first", before, shard_rows=ceiling)
    assert len(list((tmp_path / "checkpoints").glob("*.done"))) == 1
    result = _run(tmp_path, "retry", after, shard_rows=ceiling)
    assert result.reused_count == expected_reuse
    assert result.rows_in == result.rows_out["primary"] == result.total("seen") == 50_000
    assert _ids(tmp_path / "retry", result) == list(range(50_000))


def test_input_and_policy_binding(tmp_path):
    first = tmp_path / "input.parquet"
    second = tmp_path / "second.parquet"
    side = tmp_path / "side.parquet"
    _write(first, range(7))
    _write(second, range(7, 13))
    _write(side, range(1))
    options = dict(input_files=[first, second], side_inputs={"extra": [side]},
                   stage_id="filter", config={"policy": 1}, shard_rows=5)
    assert _run(tmp_path, "first", **options).reused_count == 0
    assert _run(tmp_path, "same", **options).reused_count == 3
    _write(first, range(20, 27))
    changed = _run(tmp_path, "changed", **options)
    assert changed.reused_count == 0
    assert _ids(tmp_path / "changed", changed) == [*range(20, 27), *range(7, 13)]
    options["input_files"].reverse()
    assert _run(tmp_path, "reordered", **options).reused_count == 0
    _write(side, range(1, 2))
    assert _run(tmp_path, "side", **options).reused_count == 0
    options["config"]["policy"] = 2
    assert _run(tmp_path, "policy", **options).reused_count == 0
    options["stage_id"] = "other"
    assert _run(tmp_path, "stage", **options).reused_count == 0


def test_verified_model_can_move_between_retries(tmp_path):
    _write(tmp_path / "input.parquet", range(9))
    runtime = {"model_id": "model:one", "snapshot_root": "temporary-snapshot-1"}
    config = {"molcat.runtime": runtime}
    _run(tmp_path, "first", config=config)
    runtime["snapshot_root"] = "temporary-snapshot-2"
    assert _run(tmp_path, "relocated", config=config).reused_count == 1
    runtime["model_id"] = "model:two"
    assert _run(tmp_path, "changed", config=config).reused_count == 0


@pytest.mark.parametrize("change", [
    {"row_offset": 0}, {"rows_in": 0}, {"rows_in": "3"}, {"rows_out": {"primary": 4}},
    {"identity": None}, {"schema": None}, {"metadata": []}, {"metadata": {"seen": 500}},
])
def test_invalid_marker_only_recomputes_its_own_range(tmp_path, change):
    _write(tmp_path / "input.parquet", range(9))
    _run(tmp_path, "first", shard_rows=3)
    marker = tmp_path / "checkpoints/shard-00001.done"
    marker.write_text(json.dumps({**json.loads(marker.read_text()), **change}))
    result = _run(tmp_path, "retry", shard_rows=3)
    assert result.reused_count == 2
    assert _ids(tmp_path / "retry", result) == list(range(9))


def test_empty_input_and_filter_are_not_short_reads(tmp_path):
    _write(tmp_path / "input.parquet", range(0))
    assert _run(tmp_path, "empty").rows_in == 0
    assert _run(tmp_path, "retry").reused_count == 1

    def filtered(task):
        _write(task.output_paths["primary"], range(0))
        return ShardOutcome(task.row_count, {"primary": 0})

    _write(tmp_path / "input.parquet", range(9))
    result = _run(tmp_path, "filter", worker=filtered)
    assert result.rows_in == 9 and result.rows_out == {"primary": 0}


def test_short_worker_and_invalid_partition_never_publish(tmp_path, monkeypatch):
    _write(tmp_path / "input.parquet", range(6))

    def short(task):
        return replace(_copy(task), rows_in=task.row_count - 1)

    with pytest.raises(ShardError, match="processed 5 of 6"):
        _run(tmp_path, "short", worker=short)
    monkeypatch.setattr(shards, "plan_shards", lambda *_: ((0, 3), (2, 3)))
    with pytest.raises(ShardError, match="partition"):
        _run(tmp_path, "overlap")
    assert not list((tmp_path / "checkpoints").glob("*.done"))


def test_failed_and_unprocessed_ranges_remain_distinct_on_retry(tmp_path):
    _write(tmp_path / "input.parquet", range(9))
    interrupted = True

    def worker(task):
        if interrupted and task.index == 1:
            raise ValueError("synthetic failure")
        return _copy(task)

    with pytest.raises(ShardError, match="synthetic failure"):
        _run(tmp_path, "first", shard_rows=3, worker=worker)
    progress = read_progress(tmp_path / "checkpoints")
    assert progress["rows_completed"] == 3
    assert progress["rows_failed"] == progress["rows_unprocessed"] == 3
    interrupted = False
    result = _run(tmp_path, "retry", shard_rows=3, worker=worker)
    assert result.reused_count == 1 and result.rows_in == 9
    progress = read_progress(tmp_path / "checkpoints")
    assert progress["rows_failed"] == progress["rows_unprocessed"] == 0


def _split(task, produced):
    root = task.output_paths["primary"].parent / "quality"
    for index, offset in enumerate(range(0, task.row_count, 3)):
        directory = root / f"shard-{index:05d}"
        directory.mkdir(parents=True, exist_ok=True)
        yield replace(task, index=index, row_offset=offset, row_count=3,
                      input_files=(produced.output_paths["primary"],),
                      output_paths={"primary": directory / "primary.parquet"})


def _join(task, produced, chunks):
    # The existing ordered join also reads the already-verified markers by index.
    for item in (produced, *chunks):
        root = item.output_paths["primary"].parent.parent
        assert shards._read_checkpoint(root, item.index, ("primary",)) is not None
    table = pq.read_table([chunk.output_paths["primary"] for chunk in chunks])
    pq.write_table(table, task.output_paths["primary"])
    return ShardOutcome(table.num_rows, {"primary": table.num_rows})


def test_split_producer_and_chunk_resume(tmp_path):
    source = tmp_path / "input.parquet"
    _write(source, range(12))
    options = dict(batch_shards=6, postprocess=_copy, postprocess_split=_split,
                   postprocess_join=_join)
    _run(tmp_path, "first", **options)
    root = tmp_path / "checkpoints"
    (root / "shard-00000.done").unlink()
    (root / "shard-00000/quality/shard-00000.done").unlink()
    result = _run(tmp_path, "retry", **options)
    assert result.reused_count == 1
    assert _ids(tmp_path / "retry", result) == list(range(12))
    assert read_progress(root)["producer_batches_reused"] == 1
    assert read_progress(root)["quality_chunks_reused"] == 1
    _write(source, range(20, 32))
    result = _run(tmp_path, "changed", **options)
    assert result.reused_count == 0
    assert read_progress(root)["producer_batches_reused"] == 0
    assert read_progress(root)["quality_chunks_reused"] == 0
    assert _ids(tmp_path / "changed", result) == list(range(20, 32))
