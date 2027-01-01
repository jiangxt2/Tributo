"""Local CPU Ray integration for distributed TabM and reloaded Bundles."""

import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import ray
import torch

from tests.training.jobs.tabular_torch_stable_gate_job import _decode_cli_result
from tributo.algorithms import build_algorithm_dispatcher
from tributo.algorithms.core import LocalRuntimeOptions, RayRuntimeManager
from tributo.config import AlgorithmExecutionConfig
from tributo.inference import InferenceRequest, run_inference
from tributo.integrations.algorithm_inputs.execution_config import (
    algorithm_execution_inputs,
)

pytestmark = pytest.mark.distributed


def _observe_worker(config: dict[str, Any], *, root: Path, original: Any) -> Any:
    """Capture the real training input and post-step weights per local rank."""
    import ray.train

    from tributo.algorithms.api.torch_runtime import TorchLossContribution
    from tributo.algorithms.builtin.tabm.recipe import TabMRecipe

    step = TabMRecipe.training_step
    batches = []
    models = []

    def observe(recipe: Any, modules: Any, batch: Any, context: Any) -> Any:
        features = batch.keyword["features"]
        assert len(features) == len(batch.targets) == batch.local_rows
        batches.append(features[:, 0].tolist())
        models.append(modules["model"].module.model)
        result = step(recipe, modules, batch, context)
        if not batch.local_rows:
            assert isinstance(result.loss, TorchLossContribution)
            assert isinstance(result.loss.numerator, torch.Tensor)
            assert result.loss.normalizer == result.loss.numerator.item() == 0
            assert result.metrics[recipe.quality_metric].normalizer == 0
        return result

    with patch.object(TabMRecipe, "training_step", observe):
        result = original(config)
    if models:
        rank = ray.train.get_context().get_world_rank()
        torch.save((batches, models[-1].state_dict()), root / f"rank-{rank}.pt")
    return result


def _reference(
    x: torch.Tensor, y: torch.Tensor, outputs: int, root: Path, batch_size: int
) -> np.ndarray:
    import tabm

    torch.manual_seed(7)
    model = tabm.TabM.make(
        n_num_features=2, d_out=outputs, k=3, n_blocks=1, d_block=8, dropout=0.0
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    steps = [torch.arange(len(x))]
    states = []
    if outputs != 3:
        shards = []
        for rank in range(2):
            batches, state = torch.load(root / f"rank-{rank}.pt", weights_only=True)
            assert batches[0]
            shards.append(batches)
            states.append(state)
        assert (
            sorted(v for shard in shards for batch in shard for v in batch)
            == x[:, 0].tolist()
        )
        if batch_size == 16:
            assert sorted([len(batch) for batch in shard] for shard in shards) == [
                [16, 0],
                [16, 1],
            ]
            # Ray can assign either shard to rank zero. Replay the union of
            # real rows at each optimizer step using the unique first feature.
            steps = [
                torch.isin(x[:, 0], torch.tensor(a + b))
                for a, b in zip(*shards, strict=True)
            ]
    for indices in steps:
        optimizer.zero_grad()
        raw = model(x[indices])
        targets = y[indices]
        if outputs == 1:
            loss = (raw.squeeze(-1) - targets[:, None]).square().mean()
        else:
            loss = torch.nn.functional.cross_entropy(
                raw.flatten(0, 1), targets.repeat_interleave(3)
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    for state in states:
        torch.testing.assert_close(state, model.state_dict(), rtol=1e-5, atol=1e-6)
    with torch.no_grad():
        predictions = model.eval()(x)
        return np.asarray(
            (predictions if outputs == 1 else predictions.softmax(-1)).mean(1).numpy()
        )


def _cli(root: Path, args: list[str], payload: str) -> str:
    path = root / "request.json"
    path.write_text(payload, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "tributo.cli", *args, "--config", str(path)],
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize(
    ("outputs", "batch_size"),
    [
        pytest.param(2, 64, id="binary"),
        pytest.param(3, 64, id="multiclass"),
        pytest.param(1, 64, id="regression"),
        pytest.param(1, 16, id="exhausted-rank"),
    ],
)
def test_local_tabm(tmp_path: Path, outputs: int, batch_size: int) -> None:
    # Each owned local Ray driver must start in a fresh process.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.training.test_tabm_local",
            str(tmp_path),
            str(outputs),
            str(batch_size),
        ],
        check=True,
        timeout=300,
    )


def _exercise(tmp_path: Path, outputs: int, batch_size: int) -> None:
    ids = torch.arange(33)
    x = torch.stack([ids.float() / 16 - 1, (ids % 5).float() / 4], dim=1)
    y = ids % outputs if outputs > 1 else x[:, 0] * 2 - x[:, 1]
    source = tmp_path / "input"
    source.mkdir()
    table = pa.table(
        {
            "row_id": ids.numpy(),
            "x": x[:, 0].numpy(),
            "y": x[:, 1].numpy(),
            "label": y.numpy(),
        }
    )
    if batch_size == 16:
        pq.write_table(table.slice(0, 16), source / "0.parquet")
        pq.write_table(table.slice(16), source / "1.parquet")
    else:
        for i, start in enumerate(range(0, len(ids), 9)):
            pq.write_table(table.slice(start, 9), source / f"{i}.parquet")
    model = {"k": 3, "n_blocks": 1, "d_block": 8, "dropout": 0.0}
    if outputs > 2:
        model["num_classes"] = outputs
    data = {"source": {"type": "parquet", "path": str(source)}, "engine": "ray"}
    config = AlgorithmExecutionConfig.model_validate(
        {
            "algorithm": "tabm",
            "profile": "local",
            "worker_count": 2,
            "local_runtime": {"num_cpus": 4},
            "implementation_id": "tributo.official.tabm.regression"
            if outputs == 1
            else None,
            "input": {"ingestion": data, "features": ["x", "y"], "label": "label"},
            "algorithm_config": {
                "model": model,
                "optimizer": {"learning_rate": 0.01},
                "training": {"epochs": 1, "batch_size": batch_size, "seed": 7},
                "ray": {"storage_path": str(tmp_path / "ray"), "max_failures": 0},
                "output": {"bundle_uri": str(tmp_path / "bundle")},
            },
        }
    )
    if outputs == 3:
        result = _decode_cli_result(
            _cli(tmp_path, ["algo", "run"], config.model_dump_json(exclude_none=True))
        )
        receipt = result["execution_receipt"]
        bundle = result["outputs"]
    else:
        request, inputs, resolution = algorithm_execution_inputs(config)
        manager = RayRuntimeManager(
            default_local_options=LocalRuntimeOptions(num_cpus=4)
        )
        from functools import partial

        from tributo.integrations.algorithm_runtimes import ray_train_torch

        traced = partial(
            _observe_worker,
            root=tmp_path,
            original=ray_train_torch.torch_recipe_train_loop_per_worker,
        )
        with patch.object(
            ray_train_torch, "torch_recipe_train_loop_per_worker", traced
        ):
            run = build_algorithm_dispatcher(runtime_manager=manager).execute(
                request, inputs, resolution_context=resolution
            )
        assert run.execution.status == "succeeded"
        assert run.execution_receipt is not None
        receipt = run.execution_receipt.to_dict()
        bundle = run.execution.outputs
    workers = receipt["workers"]
    assert receipt["input_complete"] and receipt["distributed"]
    assert {w["rank"] for w in workers} == {0, 1}
    assert all(w["input_rows"]["train"] > 0 for w in workers)
    assert sum(w["input_rows"]["train"] for w in workers) == len(ids)
    assert {w["model_state_digest"] for w in workers} == {
        receipt["state"]["global_model_digest"]
    }
    if batch_size == 16:
        assert all(w["collective_steps"] == 2 for w in workers)
    expected = _reference(x, y, outputs, tmp_path, batch_size)
    output = tmp_path / "predictions"
    inference = InferenceRequest.model_validate(
        {
            "model": {
                "kind": "bundle",
                "uri": bundle["bundle_uri"],
                "expected_manifest_sha256": bundle["manifest_sha256"],
            },
            "input": data,
            "input_binding": {
                "tensors": [
                    {
                        "tensor_name": "features",
                        "columns": ["x", "y"],
                        "dtype": "float32",
                    }
                ],
                "passthrough_columns": ["row_id"],
            },
            "output_binding": {
                "tensors": [
                    {
                        "tensor_name": "output",
                        "column": "prediction",
                        "semantic": "tensor",
                        "squeeze_singleton": outputs == 1,
                    }
                ]
            },
            "execution": {"batch_size": 8, "concurrency": 1},
            "result_sink": {"sink_id": "parquet-v1", "uri": str(output)},
        }
    )
    if outputs == 2:
        _cli(
            tmp_path,
            ["infer", "--master", "local", "--json"],
            inference.model_dump_json(exclude_none=True),
        )
    else:
        ray.init(address="local", num_cpus=4, include_dashboard=False)
        try:
            result_inference = run_inference(inference)
            assert result_inference.status == "succeeded", result_inference.failure
        finally:
            ray.shutdown()
    actual = pq.read_table(output).sort_by("row_id")
    assert actual["row_id"].to_pylist() == ids.tolist()
    np.testing.assert_allclose(
        np.asarray(actual["prediction"].to_pylist()).reshape(len(ids), outputs),
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


if __name__ == "__main__":
    _exercise(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
