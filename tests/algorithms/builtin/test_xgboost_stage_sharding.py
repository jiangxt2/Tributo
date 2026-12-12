"""Ray worker coverage for bounded XGBoost stages."""

from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pandas as pd
import pytest
import ray
from ray.train.v2.api.exceptions import WorkerGroupError

from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    AlgorithmExecutionError,
    ResolvedAlgorithmPlan,
    WorkerResources,
)
from tributo.algorithms.builtin.xgboost.algorithm import DistributedXGBoost
from tributo.algorithms.builtin.xgboost.data_config import StageRowsDataConfig
from tributo.algorithms.builtin.xgboost.stages import XGBoostStageRunner
from tributo.integrations.algorithm_runtimes.ray_data_config import (
    EmptyWorkerShards,
    ExactCoverageDataConfig,
    split_dataset_rows,
)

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


def _fit_algorithm(monkeypatch: pytest.MonkeyPatch) -> tuple[DistributedXGBoost, Mock]:
    plan = cast(
        ResolvedAlgorithmPlan,
        SimpleNamespace(runtime=SimpleNamespace(worker_count=2, resume_from=None)),
    )
    algorithm = DistributedXGBoost(plan)
    build_trainer = Mock()
    monkeypatch.setattr(algorithm, "build_trainer", build_trainer)
    return algorithm, build_trainer


def _empty_shards(*roles: str) -> object:
    return SimpleNamespace(return_value=EmptyWorkerShards(roles))


@pytest.mark.parametrize(
    "empty_roles",
    [
        pytest.param((), id="healthy"),
        pytest.param(("train",), id="train-only"),
        pytest.param(("validation",), id="validation-only"),
        pytest.param(("train", "validation"), id="both-roles"),
    ],
)
def test_xgboost_fit_repartitions_each_empty_role_once(
    monkeypatch: pytest.MonkeyPatch, empty_roles: tuple[str, ...]
) -> None:
    algorithm, build_trainer = _fit_algorithm(monkeypatch)
    expected_rows = {"train": 5, "validation": 3}
    datasets = {role: Mock() for role in expected_rows}
    for role, dataset in datasets.items():
        dataset.materialize.return_value.count.return_value = expected_rows[role]
        dataset.materialize.return_value.split_at_indices.return_value = (
            object(),
            object(),
        )
    fit_attempts: list[set[str]] = []
    result = object()

    def fit_trainer(_: object) -> object:
        assigned = build_trainer.call_args.kwargs["assigned_shards"]
        fit_attempts.append(set(assigned))
        index = len(fit_attempts) - 1
        if index < len(empty_roles):
            return _empty_shards(empty_roles[index])
        return result

    assert algorithm._fit({}, datasets, expected_rows, fit_trainer) is result
    assert fit_attempts == [set(empty_roles[:i]) for i in range(len(empty_roles) + 1)]
    for role, dataset in datasets.items():
        assert dataset.materialize.call_count == int(role in empty_roles)
        if role in empty_roles:
            dataset.materialize.return_value.split_at_indices.assert_called_once_with(
                [expected_rows[role] // 2]
            )


@pytest.mark.parametrize("role", ["train", "validation"])
def test_xgboost_fit_rejects_insufficient_rows_before_building_trainer(
    monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    algorithm, build_trainer = _fit_algorithm(monkeypatch)
    with pytest.raises(
        AlgorithmConfigurationError, match=f"{role} input has 1 rows for 2 workers"
    ):
        algorithm._fit({}, {role: object()}, {role: 1}, Mock())
    build_trainer.assert_not_called()


def test_xgboost_fit_propagates_other_worker_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algorithm, build_trainer = _fit_algorithm(monkeypatch)
    error = WorkerGroupError("invalid feature", {0: ValueError("invalid feature")})
    dataset = Mock()
    with pytest.raises(WorkerGroupError) as raised:
        algorithm._fit({}, {"train": dataset}, {"train": 5}, Mock(side_effect=error))
    assert raised.value is error
    build_trainer.assert_called_once()
    dataset.materialize.assert_not_called()


def test_xgboost_fit_propagates_a_second_empty_shard_for_the_same_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algorithm, build_trainer = _fit_algorithm(monkeypatch)
    dataset = Mock()
    dataset.materialize.return_value.count.return_value = 5
    dataset.materialize.return_value.split_at_indices.return_value = (
        object(),
        object(),
    )
    with pytest.raises(AlgorithmExecutionError, match="still empty.*train"):
        algorithm._fit(
            {},
            {"train": dataset},
            {"train": 5},
            Mock(return_value=_empty_shards("train")),
        )
    assert build_trainer.call_count == 2
    dataset.materialize.assert_called_once()


def test_xgboost_fit_rejects_changed_rows_during_repartition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algorithm, build_trainer = _fit_algorithm(monkeypatch)
    dataset = Mock()
    dataset.materialize.return_value.count.return_value = 4
    with pytest.raises(AlgorithmExecutionError, match=r"expected 5, found 4"):
        algorithm._fit(
            {},
            {"train": dataset},
            {"train": 5},
            Mock(return_value=_empty_shards("train")),
        )
    build_trainer.assert_called_once()
    dataset.materialize.return_value.split_at_indices.assert_not_called()


def test_preassigned_shards_work_when_ray_requests_roles_separately(
    local_ray: Any,
) -> None:
    train = ray.data.range(7, override_num_blocks=1).materialize()
    validation = ray.data.range(5, override_num_blocks=1).materialize()
    config = ExactCoverageDataConfig(
        datasets_to_split=["train", "validation"],
        assigned_shards={
            "train": split_dataset_rows(train, 7, 2),
            "validation": split_dataset_rows(validation, 5, 2),
        },
    )
    for role, dataset, expected in (
        ("train", train, [list(range(3)), list(range(3, 7))]),
        ("validation", validation, [list(range(2)), list(range(2, 5))]),
    ):
        assignments = config.configure({role: dataset}, 2, None, None)
        rows = ray.get([_read_ids.remote(worker[role]) for worker in assignments])
        assert rows == expected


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
