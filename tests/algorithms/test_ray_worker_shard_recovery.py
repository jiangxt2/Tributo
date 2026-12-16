"""Exercise bounded input sharding with real Ray Data and training workers."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import ray
from ray.data.expressions import col

from tests.training.jobs.tune_objectives_gate_job import Case, configuration
from tests.training.jobs.xgboost_quality_job import (
    _TrainingFixtureGateway,
    _verify_empty_shard_recovery,
    _verify_tune_empty_shard_recovery,
)
from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    InputBinding,
    ResolvedAlgorithmPlan,
    RuntimeTopology,
)
from tributo.algorithms.builtin.xgboost.algorithm import DistributedXGBoost
from tributo.algorithms.builtin.xlearner.algorithm import _lossless_folds
from tributo.algorithms.composition import build_algorithm_dispatcher
from tributo.algorithms.spi import ResolvedInputLease, WorkerInputPayload
from tributo.cli import _algorithm_execution_inputs
from tributo.config import AlgorithmExecutionConfig
from tributo.data import RayDataHandle
from tributo.integrations.algorithm_inputs import IngestionInputRuntimeAdapter
from tributo.integrations.algorithm_runtimes.ray_data_config import (
    dataset_for_row_count,
)

pytestmark = pytest.mark.distributed


@pytest.fixture(scope="module", autouse=True)
def ray_runtime() -> Iterator[None]:
    ray.init(num_cpus=6, include_dashboard=False)
    try:
        yield
    finally:
        # Ray 2.59 may leave a reaper pipe warning on macOS teardown.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "always", message="unclosed file", category=ResourceWarning
            )
            ray.shutdown()


@pytest.mark.parametrize(
    "algorithm",
    ["lightgbm", "linear_regression", "logistic_regression", "kmeans", "dnn", "pu"],
)
@pytest.mark.parametrize(
    ("rows", "blocks"),
    [(65, 4), (65, 1), (1, 1)],
    ids=["normal", "empty-shard", "too-few-rows"],
)
def test_training_preserves_requested_workers(
    algorithm: str,
    rows: int,
    blocks: int,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = tmp_path / "train.parquet"
    pq.write_table(
        pa.table(
            {
                "x": [i / 64 for i in range(rows)],
                "z": [(i % 7) / 7 for i in range(rows)],
                "label": [i % 2 for i in range(rows)],
                "target": [i / 32 for i in range(rows)],
            }
        ),
        source,
    )
    config = configuration(Case(algorithm, "", (1, 2)), tmp_path, source)
    if algorithm == "pu":
        # Each PU update needs both label groups. Keep the 65-row remainder
        # in the first update so this test isolates worker sharding.
        config.algorithm_config["training"]["batch_size"] = 65
    request, inputs, resolution = _algorithm_execution_inputs(
        config.model_copy(update={"worker_count": 2})
    )
    gateway = _TrainingFixtureGateway({source.name: blocks})
    dispatcher = build_algorithm_dispatcher(ingestion_gateway=gateway)
    if rows < 2:
        with pytest.raises(
            AlgorithmConfigurationError, match="train input has 1 rows for 2 workers"
        ):
            dispatcher.execute(request, inputs, resolution_context=resolution)
        return

    with caplog.at_level(logging.WARNING):
        result = dispatcher.execute(request, inputs, resolution_context=resolution)
    receipt = result.execution_receipt
    assert result.execution.status == "succeeded"
    assert receipt is not None and receipt.distributed
    assert len(receipt.workers) == 2
    worker_rows = [worker.input_rows["train"] for worker in receipt.workers]
    assert min(worker_rows) > 0 and sum(worker_rows) == rows
    if blocks == 1:
        assert sorted(worker_rows) == [32, 33]
    if algorithm in {"lightgbm", "dnn", "pu"}:
        recovery_logs = [
            record
            for record in caplog.records
            if record.message.startswith("Repartitioning")
        ]
        assert len(recovery_logs) == int(blocks == 1)


@pytest.mark.parametrize(
    "topology",
    [RuntimeTopology.RAY_MAP_REDUCE, RuntimeTopology.RAY_ITERATIVE_OPTIMIZATION],
)
@pytest.mark.parametrize(("rows", "blocks"), [(65, 4), (65, 1), (1, 1)])
def test_ray_task_inputs_preserve_row_ids(
    topology: RuntimeTopology, rows: int, blocks: int
) -> None:
    source = ray.data.range(rows, override_num_blocks=blocks)
    lease = ResolvedInputLease(handle=RayDataHandle(source), provenance={})
    plan = cast(
        ResolvedAlgorithmPlan,
        SimpleNamespace(
            runtime=SimpleNamespace(topology=topology, worker_count=2),
            primary_input_binding=InputBinding(
                name="train",
                resolver_id="tributo.ingestion",
                reference="train",
                feature_names=("id",),
            ),
            distribution_spec=SimpleNamespace(distributed_min_workers=2),
        ),
    )

    @ray.remote
    def consume(shard: ray.data.Dataset) -> list[int]:
        return [row["id"] for row in shard.iter_rows()]

    try:
        adapter = IngestionInputRuntimeAdapter()
        if rows < 2:
            with pytest.raises(
                AlgorithmConfigurationError,
                match="train input has 1 rows for 2 workers",
            ):
                adapter.bind(lease, plan)
            return
        assignment = adapter.bind(lease, plan)
        try:
            shards = [
                cast(RayDataHandle, cast(WorkerInputPayload, item).value).dataset
                for item in assignment.payloads
            ]
            ids = ray.get([consume.remote(shard) for shard in shards])
            assert all(ids)
            assert sorted(row for shard_ids in ids for row in shard_ids) == list(
                range(rows)
            )
        finally:
            assignment.close()
    finally:
        lease.close()


def test_xlearner_preserves_stratified_fold_membership() -> None:
    dataset = ray.data.from_items(
        [{"id": row, "treatment": row % 2} for row in range(11)],
        override_num_blocks=1,
    )
    folds = _lossless_folds(dataset, "treatment", fold_count=2, seed=11)
    treated, control = zip(*folds, strict=True)
    for shards, group in ((treated, 1), (control, 0)):
        ids = [[row["id"] for row in shard.iter_rows()] for shard in shards]
        expected = list(range(group, 11, 2))
        assert sorted(row for fold_ids in ids for row in fold_ids) == expected
        assert [len(fold_ids) for fold_ids in ids] == [
            (len(expected) + 1) // 2,
            len(expected) // 2,
        ]


def test_xgboost_standalone_and_tune_recover_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "recovery"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    _verify_empty_shard_recovery(root)


@pytest.mark.parametrize("role", ["train", "validation"])
def test_xgboost_tune_recovers_only_the_empty_role(
    role: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _verify_tune_empty_shard_recovery(tmp_path, frozenset({role}))


def test_filtered_lazy_input_is_rejected_before_building_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "train.parquet"
    pq.write_table(
        pa.table({"x": [1.0, 2.0, 3.0], "z": [0.0, 1.0, 1.0], "label": [1, 0, 1]}),
        source,
    )
    config = configuration(
        Case("xgboost", "", (1, 2), binary_objective=True), tmp_path, source
    ).model_dump(mode="json")
    config["worker_count"] = 2
    config["input"]["ingestion"]["transforms"] = {
        "steps": [{"type": "filter_eq", "column": "z", "value": 0.0}]
    }
    request, inputs, resolution = _algorithm_execution_inputs(
        AlgorithmExecutionConfig.model_validate(config)
    )

    def unexpected_trainer(*args: object, **kwargs: object) -> None:
        pytest.fail(
            "insufficient filtered input must be rejected before building the trainer"
        )

    monkeypatch.setattr(DistributedXGBoost, "build_trainer", unexpected_trainer)
    with pytest.raises(
        AlgorithmConfigurationError,
        match="XGBoost train input has 1 rows for 2 workers",
    ):
        build_algorithm_dispatcher().execute(
            request, inputs, resolution_context=resolution
        )


def test_counting_lazy_input_reuses_source_execution() -> None:
    @ray.remote(num_cpus=0)
    class RowCounter:
        def __init__(self) -> None:
            self.rows = 0

        def record(self, rows: int) -> None:
            self.rows += rows

        def count(self) -> int:
            return self.rows

    counter = RowCounter.remote()

    def observe_source(batch: pa.Table) -> pa.Table:
        ray.get(counter.record.remote(batch.num_rows))
        return batch

    try:
        dataset = (
            ray.data.range(65, override_num_blocks=1)
            .map_batches(observe_source, batch_format="pyarrow")
            .filter(expr=col("id") > 0)
        )
        assert ray.get(counter.count.remote()) == 0
        prepared = dataset_for_row_count(dataset)
        assert prepared.count() == 64
        assert sorted(row["id"] for row in prepared.iter_rows()) == list(range(1, 65))
        assert ray.get(counter.count.remote()) == 65
    finally:
        ray.kill(counter)
