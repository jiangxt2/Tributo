"""Run an isolated out-of-tree Torch recipe on an existing Ray cluster."""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from dataclasses import replace
from importlib.metadata import entry_points
from pathlib import Path
from typing import TYPE_CHECKING, cast

import ray
from ray.data import DataContext

from tests.training.jobs.distributed_algorithm_gate_job import (
    _BorrowedDockerRayRuntimeManager,
    _execute,
    _stage_parquet,
)

if TYPE_CHECKING:
    from tributo.algorithms.api import AlgorithmRegistration
    from tributo.exporting.models import PluginLoadDiagnostic


def _run_metric_recipe(root: Path, base: AlgorithmRegistration) -> dict[str, float]:
    """Exercise Policy, Recipe, worker reduction and final metric delivery together."""
    from tests.support import torch_recipe
    from tributo.algorithms import build_algorithm_dispatcher
    from tributo.algorithms.api import (
        AlgorithmOperation,
        AlgorithmRequest,
        ExecutionProfile,
        ExecutionRequest,
        InputBinding,
        QualifiedReference,
        ResultPolicy,
        TorchPolicy,
    )
    from tributo.algorithms.core import RayRuntimeManager
    from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
    from tributo.data import IngestionRequest, ParquetSourceConfig, ReadOptions
    from tributo.integrations.algorithm_inputs import (
        INGESTION_RESOLVER_ID,
        IngestionInputInvocation,
    )
    from tributo.training.registry import get_execution_registry

    # Register a second implementation without changing the external Wheel or
    # its default, Bundle-producing implementation.
    distribution = base.distribution_spec
    assert distribution is not None and isinstance(distribution.policy, TorchPolicy)
    scores = torch_recipe.StatefulMetricRecipe.scores
    implementation = replace(
        base.implementation,
        implementation_id="example.torch_recipe.stateful_metrics",
        implementation_ref=QualifiedReference.parse(
            "tests.support.torch_recipe:StatefulMetricRecipe"
        ),
        code_digest=hashlib.sha256(
            Path(torch_recipe.__file__).read_bytes()
        ).hexdigest(),
    )
    registration = replace(
        base,
        implementation=implementation,
        is_default=False,
        distribution_spec=replace(
            distribution,
            policy=replace(distribution.policy, stateful_metrics=scores),
            result_policy=ResultPolicy.FIT_ONLY,
        ),
    )
    get_execution_registry().register(registration)

    # The first feature is the fixed logit. One shard runs out before the other.
    data = root / "metric-input"
    _stage_parquet(
        str(data / "part-0.parquet"), {"f0": [-1.0], "f1": [0.0], "label": [0.0]}
    )
    _stage_parquet(
        str(data / "part-1.parquet"),
        {"f0": [-1.0, 1.0, 3.0], "f1": [0.0] * 3, "label": [1.0] * 3},
    )
    values = {
        "metrics": IngestionInputInvocation(
            request=IngestionRequest(
                source=ParquetSourceConfig(path=str(data)),
                engine="ray",
                read_options=ReadOptions(target_parallelism=2),
            )
        )
    }
    request = ExecutionRequest(
        algorithm_request=AlgorithmRequest(
            algorithm=base.spec.name,
            operation=AlgorithmOperation.FIT,
            implementation_id=implementation.implementation_id,
            input_binding=InputBinding(
                name="train",
                resolver_id=INGESTION_RESOLVER_ID,
                reference="metrics",
                feature_names=("f0", "f1"),
                label_name="label",
            ),
            algorithm_config={
                "model": {"input_features": 2},
                "training": {"epochs": 1, "batch_size": 2, "seed": 7},
                "ray": {
                    "storage_path": str(root / "metric-results"),
                    "max_failures": 0,
                },
            },
        ),
        profile=ExecutionProfile.CLUSTER,
        worker_count=2,
    )
    run = build_algorithm_dispatcher(
        runtime_manager=cast(RayRuntimeManager, _BorrowedDockerRayRuntimeManager())
    ).execute(
        request,
        InputExecutionContext(values),
        resolution_context=InputResolutionContext(values=values),
    )
    receipt = run.execution_receipt
    assert receipt is not None and receipt.distributed
    assert sorted(worker.input_rows["train"] for worker in receipt.workers) == [1, 3]
    # With batch size two, the shorter shard must join the second step with zero rows.
    assert all(worker.collective_steps == 2 for worker in receipt.workers)
    return {name: float(run.execution.metrics[name]) for name in (*scores, "accuracy")}


def main() -> int:
    if os.environ.get("TRIBUTO_DISTRIBUTED_GATE_PROFILE") != "torch-recipe":
        raise AssertionError("Torch recipe Gate profile is missing")
    ray.init()
    # Keep the two small fixture files in separate Ray Data read blocks.
    DataContext.get_current().target_min_block_size = 1
    from tributo.plugin import discover_algorithm_descriptors

    diagnostics: list[PluginLoadDiagnostic] = []
    descriptors = discover_algorithm_descriptors(diagnostics)
    matches = [
        descriptor
        for descriptor in descriptors
        if descriptor.name == "third_party_binary_linear"
    ]
    if len(matches) != 1:
        visible_entry_points = []
        for entry_point in entry_points(group="tributo.algorithms"):
            distribution = getattr(entry_point, "dist", None)
            metadata = getattr(distribution, "metadata", None)
            visible_entry_points.append(
                {
                    "distribution": metadata.get("Name", "") if metadata else "",
                    "name": entry_point.name,
                    "value": entry_point.value,
                }
            )
        diagnostic_records = [
            diagnostic.model_dump(mode="json") for diagnostic in diagnostics
        ]
        relevant_paths = [
            path
            for path in sys.path
            if "_ray_pkg" in path or "tributo-test-torch-recipe-algorithm" in path
        ]
        raise AssertionError(
            "Torch recipe descriptor was not isolated and discovered: "
            f"matches={len(matches)}, selector={os.environ.get('TRIBUTO_PLUGINS')!r}, "
            f"visible_entry_points={json.dumps(visible_entry_points, sort_keys=True)}, "
            f"diagnostics={json.dumps(diagnostic_records, sort_keys=True)}, "
            f"relevant_sys_path={json.dumps(relevant_paths)}"
        )
    root = Path(os.environ["TRIBUTO_DISTRIBUTED_GATE_ROOT"])
    rng = random.Random(42)
    records: dict[str, list[object]] = {
        "f0": [rng.gauss(0.0, 1.0) for _ in range(65)],
        "f1": [rng.gauss(0.0, 1.0) for _ in range(65)],
        "label": [float(index % 3 == 0) for index in range(65)],
    }
    data_path = root / "data"
    single_input_block = (
        os.environ.get("TRIBUTO_TORCH_RECIPE_SINGLE_INPUT_BLOCK") == "1"
    )
    if single_input_block:
        _stage_parquet(str(data_path / "part-0.parquet"), records)
    else:
        _stage_parquet(
            str(data_path / "part-0.parquet"), {k: v[:32] for k, v in records.items()}
        )
        _stage_parquet(
            str(data_path / "part-1.parquet"), {k: v[32:] for k, v in records.items()}
        )
    result = _execute(
        "third_party_binary_linear",
        str(data_path),
        str(root / "bundle"),
        profile="cluster",
        worker_count=2,
        runtime_manager=_BorrowedDockerRayRuntimeManager(),
        expected_rows=65,
        target_parallelism=1 if single_input_block else 2,
    )
    assert os.environ.get("RAY_TRAIN_V2_ENABLED") == "1"
    if not single_input_block:
        result["distributed_scores"] = _run_metric_recipe(root, matches[0].registration)
    print(f"RESULT: {json.dumps([result], sort_keys=True)}")
    ray.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
