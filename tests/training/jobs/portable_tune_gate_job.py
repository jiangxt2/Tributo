"""Run real fit-only Portable Tune trials in the owned Ray Jobs cluster."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import ray
import torch
from ray import tune
from ray.data import DataContext
from ray.tune.schedulers import ASHAScheduler

from tests.training.jobs.distributed_algorithm_gate_job import _stage_parquet
from tributo.algorithms.api import (
    AlgorithmOperation,
    AlgorithmRequest,
    ExecutionProfile,
    ExecutionRequest,
    InputBinding,
    WorkerResources,
)
from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
from tributo.data import IngestionRequest, ParquetSourceConfig
from tributo.integrations.algorithm_inputs import (
    INGESTION_RESOLVER_ID,
    IngestionInputInvocation,
)
from tributo.training.portable_tune import PortableTuneRunner


def _reference_train_loss(
    seed: int, batch_size: int, steps: int, learning_rate: float
) -> float:
    """Measure full training loss for the fixture in one CPU process."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    features = torch.zeros((batch_size, 2))
    labels = torch.ones((batch_size, 1))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = loss_fn(model(features), labels)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    return math.fsum(losses) / steps


def main() -> int:
    from tributo_test_torch_recipe_algorithm import DESCRIPTOR

    root = Path(os.environ["TRIBUTO_DISTRIBUTED_GATE_ROOT"])
    root.mkdir(parents=True, exist_ok=True)
    data_path = root / "input"
    worker_count, rows_per_worker = 2, 16
    epochs, batch_size, learning_rate = 3, 8, 0.1
    # Identical shards and zero features make first-epoch loss depend only on
    # the seeded bias. Seed 7 starts closer to the positive labels than seed 3.
    shard: dict[str, list[object]] = {
        "f0": [0.0] * rows_per_worker,
        "f1": [0.0] * rows_per_worker,
        "label": [1.0] * rows_per_worker,
    }
    for rank in range(worker_count):
        _stage_parquet(str(data_path / f"part-{rank}.parquet"), shard)
    strong_seed, weak_seed = 7, 3
    expected_train_loss = _reference_train_loss(
        strong_seed,
        batch_size=batch_size * worker_count,
        steps=epochs * (rows_per_worker // batch_size),
        learning_rate=learning_rate,
    )
    request_key = "tests.tune-input"
    values = {
        request_key: IngestionInputInvocation(
            IngestionRequest(
                source=ParquetSourceConfig(path=str(data_path)), engine="ray"
            )
        )
    }
    request = ExecutionRequest(
        algorithm_request=AlgorithmRequest(
            algorithm=DESCRIPTOR.name,
            operation=AlgorithmOperation.FIT,
            input_binding=InputBinding(
                name="train",
                resolver_id=INGESTION_RESOLVER_ID,
                reference=request_key,
                feature_names=("f0", "f1"),
                label_name="label",
            ),
            algorithm_config={
                "model": {"input_features": 2},
                "loss": {},
                "optimizer": {"learning_rate": learning_rate},
                "metrics": {},
                "training": {
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "seed": strong_seed,
                },
                "ray": {"max_failures": 0, "storage_path": str(root / "ray")},
                "output": {"bundle_uri": str(root / "bundle")},
            },
        ),
        profile=ExecutionProfile.CLUSTER,
        worker_count=worker_count,
        resources_per_worker=WorkerResources(num_cpus=1),
    )
    ray.init()
    try:
        DataContext.get_current().target_min_block_size = 1
        runner = PortableTuneRunner(
            DESCRIPTOR,
            request,
            tune.TuneConfig(
                metric="train_loss",
                mode="min",
                max_concurrent_trials=1,
                scheduler=ASHAScheduler(
                    time_attr="epoch", max_t=epochs, grace_period=1, reduction_factor=2
                ),
            ),
            {"training.seed": tune.grid_search([strong_seed, weak_seed])},
            InputExecutionContext(values=values),
            InputResolutionContext(values=values),
            progress_attr="epoch",
        )
        results = runner.run(
            run_config=tune.RunConfig(
                name="tributo-portable-tune", storage_path=str(root / "tune" / "trials")
            )
        )
        records = [results[index] for index in range(len(results))]
        if any(result.error is not None for result in records):
            raise AssertionError("a portable Tune trial failed")
        if any(
            "train_loss" not in result.metrics
            or not math.isfinite(float(result.metrics["train_loss"]))
            for result in records
        ):
            raise AssertionError("portable Tune did not report a finite target metric")
        histories = {}
        expected_histories = {strong_seed: list(range(1, epochs + 1)), weak_seed: [1]}
        for result in records:
            frame = result.metrics_dataframe
            if frame is None:
                raise AssertionError("portable Tune returned no metric history")
            seed = result.config["training.seed"]
            epoch_history = frame["epoch"].dropna().tolist()
            if epoch_history != expected_histories[seed]:
                raise AssertionError(
                    f"Unexpected ASHA epoch history for seed {seed}: {epoch_history}"
                )
            train_loss = result.metrics["train_loss"]
            if seed == strong_seed and not math.isclose(
                train_loss, expected_train_loss, rel_tol=1e-6
            ):
                raise AssertionError(
                    f"ASHA retained train_loss={train_loss}; "
                    f"expected full training loss {expected_train_loss}"
                )
            histories[str(seed)] = epoch_history
        # Keep the result marker on its own line after Ray's progress output.
        print(
            "\nRESULT: "
            + json.dumps(
                [
                    {
                        "num_trials": len(records),
                        "num_errors": results.num_errors,
                        "trial_seeds": sorted(
                            result.config["training.seed"] for result in records
                        ),
                        "epoch_histories": histories,
                        "bundle_manifests": len(
                            list((root / "bundle").rglob("manifest.json"))
                        ),
                    }
                ],
                sort_keys=True,
            )
        )
        return 0
    finally:
        ray.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
