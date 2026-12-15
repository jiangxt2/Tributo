"""Run real fit-only Portable Tune trials in the owned Ray Jobs cluster."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import ray
from ray import tune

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


def main() -> int:
    from tributo_test_torch_recipe_algorithm import DESCRIPTOR

    root = Path(os.environ["TRIBUTO_DISTRIBUTED_GATE_ROOT"])
    root.mkdir(parents=True, exist_ok=True)
    data_path = root / "input.parquet"
    _stage_parquet(
        str(data_path),
        {
            "f0": [float(index % 4) for index in range(32)],
            "f1": [float(index // 4) for index in range(32)],
            "label": [float(index % 2) for index in range(32)],
        },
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
                "optimizer": {"learning_rate": 0.1},
                "metrics": {},
                "training": {"epochs": 3, "batch_size": 8, "seed": 3},
                "ray": {"max_failures": 0, "storage_path": str(root / "ray")},
                "output": {"bundle_uri": str(root / "bundle")},
            },
        ),
        profile=ExecutionProfile.CLUSTER,
        worker_count=1,
        resources_per_worker=WorkerResources(num_cpus=1.1),
    )
    ray.init()
    try:
        runner = PortableTuneRunner(
            DESCRIPTOR,
            request,
            tune.TuneConfig(metric="train_loss", mode="min", max_concurrent_trials=1),
            {"training.seed": tune.grid_search([3, 7])},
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
        for result in records:
            frame = result.metrics_dataframe
            if frame is None:
                raise AssertionError("portable Tune returned no metric history")
            epochs = [int(value) for value in frame["epoch"].dropna()]
            if epochs != [1, 2, 3]:
                raise AssertionError(
                    "Torch Tune did not report each epoch exactly once"
                )
            histories[str(result.config["training.seed"])] = epochs
        print(
            "RESULT: "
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
