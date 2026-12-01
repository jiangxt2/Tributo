"""Ray worker coverage for bounded XGBoost stages."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import ray

from tributo.algorithms.api import AlgorithmExecutionError, WorkerResources
from tributo.algorithms.builtin.xgboost.data_config import StageRowsDataConfig
from tributo.algorithms.builtin.xgboost.stages import XGBoostStageRunner

pytestmark = pytest.mark.distributed


@pytest.fixture(scope="module")
def local_ray() -> Any:
    already_initialized = ray.is_initialized()
    if not already_initialized:
        ray.init(num_cpus=2, include_dashboard=False)
    yield
    if not already_initialized:
        # Ray 2.59 closes its reaper process with an unclosed-pipe warning on
        # macOS. Keep the warning visible while allowing shutdown to finish.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "always", message="unclosed file", category=ResourceWarning
            )
            ray.shutdown()


def _uneven_dataset(rows: int) -> Any:
    values = pd.DataFrame({"id": list(range(rows)), "label": list(range(rows))})
    return ray.data.from_pandas([values.iloc[:-1], values.iloc[-1:]])


@ray.remote(num_cpus=1)
def _read_ids(iterator: Any) -> list[int]:
    return [int(value) for batch in iterator.iter_batches() for value in batch["id"]]


@pytest.mark.parametrize(
    ("rows", "workers", "sizes"),
    [(140, 2, [70, 70]), (141, 2, [70, 71]), (3, 3, [1, 1, 1]), (1, 1, [1])],
)
def test_stage_shards_preserve_each_row(
    local_ray: Any, rows: int, workers: int, sizes: list[int]
) -> None:
    dataset = _uneven_dataset(rows).materialize()
    shards = StageRowsDataConfig(dataset, rows, workers).configure(
        {"train": dataset}, workers, None, None
    )
    actual = ray.get([_read_ids.remote(shard["train"]) for shard in shards])
    assert [len(shard) for shard in actual] == sizes
    assert sorted(value for shard in actual for value in shard) == list(range(rows))


def test_stage_rejects_fewer_rows_than_workers(local_ray: Any, tmp_path: Path) -> None:
    runner = XGBoostStageRunner(
        worker_count=2,
        resources_per_worker=WorkerResources(num_cpus=1),
        storage_path=str(tmp_path),
        input_binding_digest="test-input",
    )
    with pytest.raises(AlgorithmExecutionError, match="insufficient rows"):
        runner.fit(
            "too-small",
            _uneven_dataset(1),
            feature_names=("id",),
            label_name="label",
            params={"objective": "reg:squarederror"},
            num_boost_round=1,
        )


def test_stage_config_rejects_changed_worker_count(local_ray: Any) -> None:
    dataset = _uneven_dataset(3).materialize()
    config = StageRowsDataConfig(dataset, 3, 2)
    with pytest.raises(AlgorithmExecutionError, match="shard count"):
        config.configure({"train": dataset}, 3, None, None)


def test_stage_trains_with_uneven_blocks(local_ray: Any, tmp_path: Path) -> None:
    runner = XGBoostStageRunner(
        worker_count=2,
        resources_per_worker=WorkerResources(num_cpus=1),
        storage_path=str(tmp_path),
        input_binding_digest="test-input",
    )
    result = runner.fit(
        "uneven",
        _uneven_dataset(141),
        feature_names=("id",),
        label_name="label",
        params={"objective": "reg:squarederror", "nthread": 1},
        num_boost_round=1,
    )
    assert result.row_count == 141
    assert sorted(
        worker["rows_processed"] for worker in result.evidence["workers"]
    ) == [
        70,
        71,
    ]
