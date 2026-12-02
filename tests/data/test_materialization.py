"""Temporary input storage validates ownership and replays only written data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from pydantic import ValidationError

from tributo.data.materialization import (
    InputMaterialization,
    materialization_path,
    prepare_shards,
)


@pytest.mark.parametrize(
    "path",
    [
        "relative",
        "s3://bucket",
        "s3://bucket/",
        "s3://user:password@bucket/scratch",
        "s3://bucket/scratch?access_key=value",
        "s3://user:password@bucket\uff0fname/scratch",
        "s3://bucket/../scratch",
        "https://bucket/scratch",
    ],
)
def test_materialization_rejects_unsafe_or_unsupported_paths(path: str) -> None:
    with pytest.raises(ValidationError) as exc:
        InputMaterialization(path=path)
    message = str(exc.value)
    assert path not in message
    assert "input_value" not in message
    assert "user:password" not in message


def test_materialization_defaults_and_explicit_s3_prefix() -> None:
    assert materialization_path({}) is None
    assert materialization_path({"materialization": {}}) == ""
    assert (
        InputMaterialization(path="s3://bucket/scratch/").path == "s3://bucket/scratch"
    )
    assert (
        InputMaterialization(path="S3://bucket/scratch/").path == "s3://bucket/scratch"
    )
    with pytest.raises(ValidationError):
        materialization_path({"materialization": {"path": "/scratch", "enabled": True}})


@pytest.mark.parametrize("fail_read", [False, True], ids=["replay", "source-fails"])
def test_preparation_consumes_source_once_and_cleans_partial_files(
    tmp_path: Path, fail_read: bool
) -> None:
    batches = [pa.table({"id": [1, 3]}), pa.table({"id": [5]})]

    class Source:
        calls = 0

        def iter_batches(self, **kwargs):
            assert kwargs["batch_format"] == "pyarrow"
            self.calls += 1
            yield batches[0]
            if fail_read:
                raise RuntimeError("source disconnected")
            yield batches[1]

    source = Source()
    if fail_read:
        with pytest.raises(RuntimeError, match="source disconnected"):
            with prepare_shards(str(tmp_path), "attempt", 0, {"train": source}, 2):
                raise AssertionError("partial input must not become prepared")
    else:
        with prepare_shards(
            str(tmp_path), "attempt", 0, {"train": source}, 2
        ) as shards:
            prepared = shards["train"]
            assert prepared.rows == 3
            assert prepared.size_bytes == Path(prepared.path).stat().st_size
            for _ in range(2):
                frames = list(prepared.iter_frames(2))
                assert [int(row) for frame in frames for row in frame["id"]] == [
                    1,
                    3,
                    5,
                ]
            assert source.calls == 1
    assert source.calls == 1
    assert not list(tmp_path.iterdir())


def test_empty_shard_replays_no_rows_and_creates_no_file(tmp_path: Path) -> None:
    class Source:
        def iter_batches(self, **kwargs):
            yield pa.table({"id": pa.array([], type=pa.int64())})

    with prepare_shards(str(tmp_path), "attempt", 0, {"input": Source()}, 2) as shards:
        shard = shards["input"]
        assert (shard.rows, shard.size_bytes) == (0, 0)
        assert list(shard.iter_frames(2)) == []
        assert shard.row_group_count() == 0
    assert not list(tmp_path.iterdir())


def test_preparation_rejects_a_role_that_escapes_its_owned_directory(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="input role"):
        with prepare_shards(str(tmp_path), "attempt", 0, {"../foreign": object()}, 2):
            raise AssertionError("invalid input role")
    assert not list(tmp_path.iterdir())


def test_prepared_tensor_columns_preserve_shape_and_dtype(tmp_path: Path) -> None:
    from ray.data.extensions import ArrowTensorArray

    values = np.arange(12, dtype=np.float32).reshape(3, 4)

    class Source:
        def iter_batches(self, **kwargs):
            yield pa.table({"embedding": ArrowTensorArray.from_numpy(values)})

    with prepare_shards(str(tmp_path), "attempt", 0, {"input": Source()}, 2) as shards:
        frames = list(shards["input"].iter_frames(2))
        actual = np.concatenate([frame["embedding"].to_numpy() for frame in frames])
        np.testing.assert_array_equal(actual, values)
        assert actual.dtype == values.dtype
    assert not list(tmp_path.iterdir())


def test_replay_preserves_physical_columns_with_named_index_metadata(
    tmp_path: Path,
) -> None:
    original = pd.DataFrame(
        {"entity_id": [10, 20, 30], "feature": [0.25, 0.5, 0.75]}
    ).set_index("entity_id")
    table = pa.Table.from_pandas(original, preserve_index=True)
    assert table.schema.pandas_metadata["index_columns"] == ["entity_id"]

    class Source:
        def iter_batches(self, **kwargs):
            yield table

    with prepare_shards(str(tmp_path), "attempt", 0, {"input": Source()}, 2) as shards:
        frames = list(shards["input"].iter_frames(2))
        actual_frame = pd.concat(frames, ignore_index=True)
        pd.testing.assert_frame_equal(
            actual_frame, original.reset_index()[table.column_names]
        )
        batches = [
            shards["input"].read_numpy_row_group(index)
            for index in range(shards["input"].row_group_count())
        ]
        assert all(set(batch) == {"entity_id", "feature"} for batch in batches)
        np.testing.assert_array_equal(
            np.concatenate([batch["entity_id"] for batch in batches]), [10, 20, 30]
        )
        np.testing.assert_array_equal(
            np.concatenate([batch["feature"] for batch in batches]), [0.25, 0.5, 0.75]
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("tensor_format", ["ray", "arrow-native"])
@pytest.mark.parametrize("dtype", [np.float32, np.int64])
def test_numpy_replay_keeps_tensor_dimensions_and_numeric_dtype(
    tmp_path: Path, tensor_format: str, dtype: type
) -> None:
    from ray.data.extensions import ArrowTensorArray

    values = np.arange(12, dtype=dtype).reshape(3, 2, 2)
    tensors = (
        pa.FixedShapeTensorArray.from_numpy_ndarray(values)
        if tensor_format == "arrow-native"
        else ArrowTensorArray.from_numpy(values)
    )
    table = pa.table(
        {"entity_id": [1, 3, 5], "embedding": tensors, "all_null": pa.nulls(3)}
    )

    class Source:
        def iter_batches(self, **kwargs):
            yield table

    with prepare_shards(str(tmp_path), "attempt", 0, {"input": Source()}, 2) as shards:
        batches = [
            shards["input"].read_numpy_row_group(index)
            for index in range(shards["input"].row_group_count())
        ]
        assert shards["input"].row_group_count() == 1
        addressed = shards["input"].read_numpy_row_group(0)
        np.testing.assert_array_equal(addressed["embedding"], values)
        assert addressed["embedding"].dtype == values.dtype
        actual = np.concatenate([batch["embedding"] for batch in batches])
        assert actual.shape == values.shape and actual.dtype == values.dtype
        np.testing.assert_array_equal(actual, values)
        np.testing.assert_array_equal(
            np.concatenate([batch["entity_id"] for batch in batches]), [1, 3, 5]
        )
        nulls = np.concatenate([batch["all_null"] for batch in batches])
        assert nulls.dtype == np.float32 and bool(np.isnan(nulls).all())
    assert not list(tmp_path.iterdir())
