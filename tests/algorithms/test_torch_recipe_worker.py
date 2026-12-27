"""Unit tests for the Ray-native default Torch recipe training."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import ray
import ray.train

from tributo.algorithms import (
    TorchBatch,
    TorchLossContribution,
    TorchMetricContribution,
    TorchMetricPlan,
    TorchMetricSpec,
    TorchModuleSet,
    TorchOptimizationPlan,
    TorchRecipe,
    TorchRuntimeContext,
    TorchStageContext,
    TorchStageRunIdentity,
    TorchStepResult,
)
from tributo.algorithms.api import (
    AlgorithmExecutionError,
    DistributionStrategy,
    ResultPolicy,
)
from tributo.algorithms.torch_components import metric_states
from tributo.integrations.algorithm_runtimes.ray_train_torch import (
    _reduce_metric_totals,
    _tune_reporter_for_stage,
    torch_recipe_train_loop_per_worker,
)
from tributo.training.portable_tune import _trial_reporter

torch = pytest.importorskip("torch")
ray_train_torch = pytest.importorskip("ray.train.torch")


class BinaryLinearRecipe(TorchRecipe):
    def build_modules(self, context: object) -> TorchModuleSet:
        return TorchModuleSet(
            {"model": torch.nn.Linear(2, 1), "loss": torch.nn.MSELoss()}
        )

    def adapt_batch(self, batch: object, context: object) -> TorchBatch:
        del context
        features = torch.stack((batch["x1"], batch["x2"]), dim=1)
        return TorchBatch(
            positional=(features,),
            targets=batch["label"].reshape(-1, 1),
            local_rows=len(batch["label"]),
        )

    def training_step(
        self, modules: TorchModuleSet, batch: TorchBatch, context: object
    ) -> TorchStepResult:
        del context
        predictions = modules["model"](batch.positional[0])
        numerator = torch.nn.functional.mse_loss(
            predictions, batch.targets, reduction="sum"
        )
        return TorchStepResult(
            outputs={"prediction": predictions},
            loss=TorchLossContribution(numerator, batch.local_rows),
        )

    def configure_optimizers(
        self, modules: TorchModuleSet, context: object
    ) -> TorchOptimizationPlan:
        del context
        return TorchOptimizationPlan(
            torch.optim.SGD(modules["model"].parameters(), lr=0.1)
        )

    def metric_plan(self, context: TorchRuntimeContext) -> TorchMetricPlan:
        del context
        return TorchMetricPlan({"train_loss": "sum_count"})

    def artifact_plan(self, context: object) -> dict[str, object]:
        del context
        return {"source_kind": "torch_module"}


class UnexpectedMetricRecipe(BinaryLinearRecipe):
    def training_step(
        self, modules: TorchModuleSet, batch: TorchBatch, context: object
    ) -> TorchStepResult:
        step = super().training_step(modules, batch, context)
        return TorchStepResult(
            outputs=step.outputs,
            loss=step.loss,
            metrics={"unexpected": TorchMetricContribution(1.0, 1.0)},
        )


class CoverageCountingRecipe(BinaryLinearRecipe):
    def training_step(
        self, modules: TorchModuleSet, batch: TorchBatch, context: object
    ) -> TorchStepResult:
        result = super().training_step(modules, batch, context)
        positive = int((batch.targets > 0).sum().item())
        return TorchStepResult(
            outputs=result.outputs,
            loss=result.loss,
            coverage_counts={
                "coverage.positive": positive,
                "coverage.unlabeled": batch.local_rows - positive,
            },
        )


class DropoutRecipe(BinaryLinearRecipe):
    def build_modules(self, context: object) -> TorchModuleSet:
        return TorchModuleSet(
            {
                "model": torch.nn.Sequential(torch.nn.Dropout(), torch.nn.Linear(2, 1)),
                "loss": torch.nn.MSELoss(),
            }
        )


class StatefulDropoutRecipe(DropoutRecipe):
    scores = {"r2": TorchMetricSpec("r2"), "rmse": TorchMetricSpec("rmse")}

    def metric_plan(self, context: TorchRuntimeContext) -> TorchMetricPlan:
        return TorchMetricPlan(
            {"train_loss": "sum_count"}, stateful_metrics=self.scores
        )

    def training_step(
        self, modules: TorchModuleSet, batch: TorchBatch, context: object
    ) -> TorchStepResult:
        result = super().training_step(modules, batch, context)
        return replace(
            result,
            metric_states=metric_states(
                result.outputs["prediction"], batch.targets, self.scores
            ),
        )


class _Iterator:
    def __init__(self, batches: list[dict[str, Any]]) -> None:
        self._batches = batches
        self.calls: list[dict[str, Any]] = []

    def iter_torch_batches(self, **kwargs: Any):
        self.calls.append(kwargs)
        yield from self._batches


class _TrainContext:
    def get_world_rank(self) -> int:
        return 0

    def get_world_size(self) -> int:
        return 1


class _RuntimeContext:
    def get_worker_id(self) -> str:
        return "worker-0"

    def get_node_id(self) -> str:
        return "node-0"

    def get_assigned_resources(self) -> dict[str, float]:
        return {"CPU": 1.0}


def test_tune_reporter_is_limited_to_the_final_stage() -> None:
    plan = SimpleNamespace(
        distribution_spec=SimpleNamespace(
            strategy=DistributionStrategy.RAY_TRAIN_TORCH,
            result_policy=ResultPolicy.FIT_ONLY,
            policy=SimpleNamespace(
                execution_plan=SimpleNamespace(final_stage_id="final")
            ),
        )
    )
    reporter = object()
    token = _trial_reporter.set(reporter)
    try:
        assert _tune_reporter_for_stage(plan, "early") is None
        assert _tune_reporter_for_stage(plan, "final") is reporter
    finally:
        _trial_reporter.reset(token)


@pytest.mark.parametrize(
    ("reducer", "message"),
    [
        ("sum_count", "zero global normalizer"),
        ("min", "no global contribution"),
    ],
)
def test_periodic_metrics_omit_empty_totals(reducer: str, message: str) -> None:
    totals = {"train_loss": [3.0, 2.0], "aux": [0.0, 0.0]}
    reducers = {"train_loss": "sum_count", "aux": reducer}
    device = torch.device("cpu")

    assert _reduce_metric_totals(
        totals,
        reducers,
        device=device,
        dist=torch.distributed,
        world_size=1,
        allow_empty=True,
    ) == {"train_loss": 1.5}
    with pytest.raises(AlgorithmExecutionError, match=message):
        _reduce_metric_totals(
            totals, reducers, device=device, dist=torch.distributed, world_size=1
        )


@pytest.mark.parametrize("progress_attr", [None, "epoch"])
@pytest.mark.parametrize("epochs", [1, 3])
@pytest.mark.parametrize(
    "recipe_name", ["BinaryLinearRecipe", "CoverageCountingRecipe"]
)
def test_recipe_worker_reports_typed_checkpoint_and_exact_coverage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    epochs: int,
    recipe_name: str,
    progress_attr: str | None,
) -> None:
    data = _Iterator(
        [
            {
                "x1": torch.tensor([0.0, 1.0]),
                "x2": torch.tensor([0.0, 1.0]),
                "label": torch.tensor([0.0, 1.0]),
            },
            {
                "x1": torch.tensor([1.0]),
                "x2": torch.tensor([0.0]),
                "label": torch.tensor([1.0]),
            },
        ]
    )
    val_data = _Iterator(
        [
            {
                "x1": torch.tensor([0.5]),
                "x2": torch.tensor([0.5]),
                "label": torch.tensor([1.0]),
            }
        ]
    )
    reports: list[tuple[dict[str, Any], set[str]]] = []

    def report(metrics: dict[str, Any], checkpoint: Any | None = None) -> None:
        if checkpoint is None:
            reports.append((dict(metrics), set()))
            return
        with checkpoint.as_directory() as directory:
            reports.append(
                (dict(metrics), {path.name for path in Path(directory).iterdir()})
            )

    monkeypatch.setattr(ray_train_torch, "prepare_model", lambda model: model)
    monkeypatch.setattr(ray.train, "get_context", lambda: _TrainContext())
    monkeypatch.setattr(
        ray.train,
        "get_dataset_shard",
        lambda name: (
            data
            if name == "train"
            else val_data
            if name == "val"
            else (_ for _ in ()).throw(KeyError(name))
        ),
    )
    monkeypatch.setattr(
        ray.train,
        "get_checkpoint",
        lambda: (_ for _ in ()).throw(AssertionError("retry state must not be read")),
    )
    monkeypatch.setattr(ray.train, "report", report)
    monkeypatch.setattr(ray, "get_runtime_context", lambda: _RuntimeContext())
    monkeypatch.setattr(
        "tributo.integrations.algorithm_runtimes.ray_train_torch._validate_module_digest",
        lambda reference, digest: None,
    )
    identity = TorchStageRunIdentity(
        "aabbccdd",
        "11223344",
        "train",
        1,
        "example",
        "example.binary",
        "0" * 64,
        "1" * 64,
        "2" * 64,
    )
    runtime = TorchRuntimeContext(
        {},
        "example.binary",
        1,
        "1" * 64,
        "2" * 64,
        identity,
        input_binding_digest="3" * 64,
    )
    stage = TorchStageContext(runtime, "train", 0, True, ("train", "val"))
    result = torch_recipe_train_loop_per_worker(
        {
            "training": {"epochs": epochs, "batch_size": 2},
            "_core_tune_progress_attr": progress_attr,
            "_core_implementation_ref": f"tests.algorithms.test_torch_recipe_worker:{recipe_name}",
            "_core_implementation_code_digest": "0" * 64,
            "_core_input_binding_digest": "3" * 64,
            "_core_stage_context": stage.to_dict(),
            "_core_rebalance_empty_train": True,
        }
    )
    assert result is None
    assert len(reports) == (epochs if progress_attr is not None else 1)
    final_metrics, final_files = reports[-1]
    assert final_metrics["checkpoint_descriptor"]["completed_step"] == 2 * epochs
    if progress_attr is not None:
        assert [metrics[progress_attr] for metrics, _ in reports[:-1]] == list(
            range(1, epochs)
        )
        assert all(not files for _, files in reports[:-1])
        assert final_metrics[progress_attr] == epochs
    expected_rows = {
        "train": 3,
        "val": 1,
    }
    if recipe_name == "CoverageCountingRecipe":
        expected_rows.update({"coverage.positive": 2, "coverage.unlabeled": 1})
    worker = final_metrics["execution_workers"][0]
    assert worker["input_rows"] == expected_rows
    assert worker["rows_processed"] == 3 * epochs
    assert worker["batch_count"] == 2 * epochs
    assert len(data.calls) == epochs
    assert {
        "model.pt",
        "torch_execution_evidence.json",
        "torch_checkpoint_descriptor.json",
    } <= final_files


@pytest.mark.parametrize("stateful", [False, True], ids=["legacy", "stateful"])
def test_recipe_worker_runs_default_validation_in_eval_mode(
    monkeypatch: pytest.MonkeyPatch,
    stateful: bool,
) -> None:
    epochs = 3 if stateful else 1
    recipe = StatefulDropoutRecipe if stateful else DropoutRecipe
    batch = {
        "x1": torch.tensor([0.0, 1.0]),
        "x2": torch.tensor([0.0, 1.0]),
        "label": torch.tensor([0.0, 1.0]),
    }
    shards = {
        "train": _Iterator([batch]),
        "val": _Iterator([{**batch, "label": torch.tensor([0.0, 2.0])}]),
        "test": _Iterator([{**batch, "label": torch.tensor([2.0, 3.0])}]),
    }
    forward_modes: list[tuple[bool, bool]] = []
    predictions: list[Any] = []

    def observe_dropout(module: Any, inputs: object) -> None:
        del inputs
        forward_modes.append((module.training, torch.is_grad_enabled()))

    def prepare_model(model: Any) -> Any:
        model[0].register_forward_pre_hook(observe_dropout)
        model.register_forward_hook(
            lambda _model, _inputs, output: predictions.append(output.detach())
        )
        return model

    report = Mock()
    monkeypatch.setattr(ray_train_torch, "prepare_model", prepare_model)
    monkeypatch.setattr(ray.train, "get_context", lambda: _TrainContext())
    monkeypatch.setattr(ray.train, "get_dataset_shard", shards.__getitem__)
    monkeypatch.setattr(ray.train, "report", report)
    monkeypatch.setattr(ray, "get_runtime_context", lambda: _RuntimeContext())
    monkeypatch.setattr(
        "tributo.integrations.algorithm_runtimes.ray_train_torch._validate_module_digest",
        lambda reference, digest: None,
    )
    identity = TorchStageRunIdentity(
        "aabbccdd",
        "11223344",
        "train",
        1,
        "example",
        "example.binary",
        "0" * 64,
        "1" * 64,
        "2" * 64,
    )
    runtime = TorchRuntimeContext(
        {},
        "example.binary",
        1,
        "1" * 64,
        "2" * 64,
        identity,
        input_binding_digest="3" * 64,
    )
    stage = TorchStageContext(runtime, "train", 0, True, tuple(shards))
    torch_recipe_train_loop_per_worker(
        {
            "training": {"epochs": epochs, "batch_size": 2},
            "_core_implementation_ref": f"tests.algorithms.test_torch_recipe_worker:{recipe.__name__}",
            "_core_stateful_metrics": {
                k: v.to_dict() for k, v in StatefulDropoutRecipe.scores.items()
            }
            if stateful
            else {},
            "_core_tune_progress_attr": "epoch" if stateful else None,
            "_core_implementation_code_digest": "0" * 64,
            "_core_input_binding_digest": "3" * 64,
            "_core_stage_context": stage.to_dict(),
        }
    )

    assert forward_modes == [(True, True)] * epochs + [(False, False), (False, False)]
    assert report.call_count == epochs
    metrics = report.call_args.args[0]
    assert metrics["execution_workers"][0]["input_rows"] == {
        "train": 2,
        "val": 2,
        "test": 2,
    }
    val_targets = torch.tensor([0.0, 2.0]).reshape(-1, 1)
    test_targets = torch.tensor([2.0, 3.0]).reshape(-1, 1)
    assert metrics["val_loss"] == pytest.approx(
        (predictions[-2] - val_targets).square().mean().item()
    )
    assert metrics["test_loss"] == pytest.approx(
        (predictions[-1] - test_targets).square().mean().item()
    )
    if not stateful:
        assert "rmse" not in metrics and "r2" not in metrics
        return
    targets = batch["label"][:, None].double()
    for i, call in enumerate(report.call_args_list[:-1]):
        periodic = call.args[0]
        assert periodic["epoch"] == i + 1
        assert "val_rmse" not in periodic
        residual = (predictions[i] - targets).square().sum().item()
        assert periodic["r2"] == pytest.approx(1 - residual / 0.5)
    for prefix, output, expected in (
        ("", torch.cat(predictions[:epochs]), targets.repeat(epochs, 1)),
        ("val_", predictions[-2], val_targets.double()),
        ("test_", predictions[-1], test_targets.double()),
    ):
        error = (output - expected).square()
        variation = (expected - expected.mean()).square().sum()
        assert metrics[prefix + "rmse"] == pytest.approx(error.mean().sqrt().item())
        assert metrics[prefix + "r2"] == pytest.approx(
            1 - (error.sum() / variation).item()
        )


@pytest.mark.parametrize(
    "mixed_empty_shard",
    [
        pytest.param(True, id="recover-mixed-empty-shard"),
        pytest.param(False, id="keep-nonempty-shards"),
    ],
)
def test_torch_stage_repartitions_only_after_empty_shard_signal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mixed_empty_shard: bool,
) -> None:
    from ray.air.result import Result as TrainV1Result
    from ray.train.v2.torch import torch_trainer as v2_torch_trainer

    from tributo.algorithms.api import (
        AlgorithmOperation,
        AlgorithmRequest,
        ExecutionProfile,
        ExecutionRequest,
        InputBinding,
    )
    from tributo.algorithms.builtin.tabular_torch.descriptor import DNN_DESCRIPTOR
    from tributo.algorithms.core import AlgorithmPlanner, AlgorithmRegistrationRegistry
    from tributo.algorithms.spi import (
        InputResolutionContext,
        RuntimeExecutionEnvelope,
        WorkerInputPayload,
    )
    from tributo.data import IngestionRequest, ParquetSourceConfig, RayDataHandle
    from tributo.integrations.algorithm_inputs import (
        IngestionInputInvocation,
        IngestionInputResolver,
    )
    from tributo.integrations.algorithm_runtimes.ray_train_torch import (
        RayTrainTorchRuntime,
    )

    resolver = IngestionInputResolver()
    registry = AlgorithmRegistrationRegistry()
    registry.register(DNN_DESCRIPTOR.registration)
    binding = InputBinding(
        name="train",
        resolver_id=resolver.resolver_id,
        reference="training",
        feature_names=("x1", "x2"),
        label_name="label",
    )
    plan = AlgorithmPlanner(registry, {resolver.resolver_id: resolver}).plan(
        ExecutionRequest(
            algorithm_request=AlgorithmRequest(
                algorithm="dnn",
                operation=AlgorithmOperation.FIT,
                input_binding=binding,
                algorithm_config={
                    "model": {"input_features": 2},
                    "output": {"bundle_uri": str(tmp_path / "bundle")},
                },
            ),
            profile=ExecutionProfile.LOCAL,
            worker_count=2,
        ),
        InputResolutionContext(
            values={
                "training": IngestionInputInvocation(
                    request=IngestionRequest(
                        source=ParquetSourceConfig(path=str(tmp_path / "data.parquet")),
                        engine="ray",
                    )
                )
            }
        ),
    )

    train = Mock()
    train.select_columns.return_value = train
    train.count.return_value = 5
    train.materialize.return_value = train
    train.split_at_indices.return_value = [Mock(), Mock()]
    payloads = tuple(
        WorkerInputPayload(
            "train",
            binding,
            RayDataHandle(train),
            partition_index=rank,
            partition_count=2,
        )
        for rank in range(2)
    )
    envelope = RuntimeExecutionEnvelope("aabbccdd", plan, payloads)

    class StageFitComplete(Exception):
        pass

    class FitResult:
        def __init__(self, return_value: bool | None) -> None:
            self.return_value = return_value

        @property
        def metrics(self) -> dict[str, float]:
            # Stop where Runtime hands the successful fit to checkpoint handling.
            raise StageFitComplete

    # A plugin may pass through a key that looks like a worker setting.
    # Both the first attempt and the retry must use only the policy.
    from tributo.integrations.algorithm_runtimes import ray_train_torch as runtime

    original_config = runtime._torch_algorithm_context_config

    def delegated_config(current: Any) -> dict[str, object]:
        config = original_config(current)
        config["_core_stateful_metrics"] = {"unexpected": {"kind": "rmse"}}
        return config

    monkeypatch.setattr(runtime, "_torch_algorithm_context_config", delegated_config)
    fit_configs: list[bool] = []
    reports = Mock()
    monkeypatch.setattr(ray.train, "report", reports)
    monkeypatch.setattr(
        ray.train,
        "get_context",
        lambda: SimpleNamespace(get_world_rank=lambda: 0, get_world_size=lambda: 2),
    )
    monkeypatch.setattr(ray.train, "get_dataset_shard", lambda name: _Iterator([]))
    monkeypatch.setattr(ray_train_torch, "prepare_model", lambda model: model)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def reduce_first_batch(tensor, **kwargs):
        assert tensor.item() == 0
        tensor.fill_(1)  # Only the other rank received a batch.

    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        reduce_first_batch,
    )

    def build_trainer(
        train_loop_per_worker, *, train_loop_config, scaling_config, **kwargs
    ):
        def fit():
            assert scaling_config.num_workers == 2
            assert train_loop_config["_core_stateful_metrics"] == {}
            fit_configs.append(
                train_loop_config.get("_core_rebalance_empty_train", False)
            )
            worker_value = (
                train_loop_per_worker(train_loop_config)
                if mixed_empty_shard and len(fit_configs) == 1
                else None
            )
            return FitResult(worker_value)

        return SimpleNamespace(fit=fit)

    # The driver may have loaded the public Ray Train V1 aliases earlier.
    monkeypatch.setattr(ray.train, "Result", TrainV1Result)
    monkeypatch.setattr(v2_torch_trainer, "TorchTrainer", build_trainer)
    with pytest.raises(StageFitComplete):
        RayTrainTorchRuntime().execute(envelope)

    reports.assert_not_called()
    if mixed_empty_shard:
        assert fit_configs == [True, False]
        train.materialize.assert_called_once_with()
        train.split_at_indices.assert_called_once_with([2])
    else:
        assert fit_configs == [True]
        train.materialize.assert_not_called()
        train.split_at_indices.assert_not_called()


def test_recipe_worker_replays_ray_retry_from_stage_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _Iterator(
        [
            {
                "x1": torch.tensor([0.0, 1.0]),
                "x2": torch.tensor([0.0, 1.0]),
                "label": torch.tensor([0.0, 1.0]),
            }
        ]
    )
    reports: list[dict[str, Any]] = []

    def get_dataset_shard(name: str) -> _Iterator:
        if name == "train":
            return data
        raise KeyError(name)

    monkeypatch.setattr(ray.train, "get_context", lambda: _TrainContext())
    monkeypatch.setattr(ray.train, "get_dataset_shard", get_dataset_shard)
    monkeypatch.setattr(ray_train_torch, "prepare_model", lambda model: model)

    monkeypatch.setattr(
        ray.train,
        "get_checkpoint",
        lambda: (_ for _ in ()).throw(AssertionError("retry state must not be read")),
    )
    monkeypatch.setattr(
        ray.train,
        "report",
        lambda metrics, checkpoint=None: reports.append(dict(metrics)),
    )
    monkeypatch.setattr(ray, "get_runtime_context", lambda: _RuntimeContext())
    monkeypatch.setattr(
        "tributo.integrations.algorithm_runtimes.ray_train_torch._validate_module_digest",
        lambda reference, digest: None,
    )

    config = {
        "model": {"input_features": 2},
        "optimizer": {"learning_rate": 0.1},
        "training": {"epochs": 2, "batch_size": 2, "seed": 7},
        "_core_implementation_ref": "tests.support.torch_recipe:BinaryLinearRecipe",
        "_core_implementation_code_digest": "0" * 64,
        "_core_input_binding_digest": "a" * 64,
        "_core_feature_names": ["x1", "x2"],
        "_core_label_name": "label",
        "_core_stage_context": TorchStageContext(
            TorchRuntimeContext(
                {},
                "example.binary_linear",
                1,
                "1" * 64,
                "2" * 64,
                TorchStageRunIdentity(
                    "aabbccdd",
                    "11223344",
                    "train",
                    1,
                    "binary",
                    "example.binary_linear",
                    "0" * 64,
                    "1" * 64,
                    "2" * 64,
                ),
                input_binding_digest="a" * 64,
            ),
            "train",
            0,
            True,
            ("train",),
        ).to_dict(),
    }
    torch.manual_seed(101)
    torch_recipe_train_loop_per_worker(config)
    torch.manual_seed(202)
    torch_recipe_train_loop_per_worker(config)

    assert len(reports) == 2
    assert all(
        report["checkpoint_descriptor"]["completed_step"] == 2 for report in reports
    )
    assert reports[0]["model_state_digest"] == reports[1]["model_state_digest"]


@pytest.mark.parametrize(
    "recipe,specs",
    [
        pytest.param("UnexpectedMetricRecipe", {}, id="scalar-key"),
        pytest.param("BinaryLinearRecipe", {"r2": {"kind": "r2"}}, id="missing-state"),
        pytest.param(
            "StatefulDropoutRecipe",
            {"r2": {"kind": "rmse"}, "rmse": {"kind": "rmse"}},
            id="wrong-state-kind",
        ),
    ],
)
def test_recipe_worker_rejects_metric_plan_drift(
    monkeypatch: pytest.MonkeyPatch,
    recipe: str,
    specs: dict[str, dict[str, str]],
) -> None:
    data = _Iterator(
        [
            {
                "x1": torch.tensor([0.0]),
                "x2": torch.tensor([0.0]),
                "label": torch.tensor([0.0]),
            }
        ]
    )
    monkeypatch.setattr(ray.train, "get_context", lambda: _TrainContext())
    monkeypatch.setattr(
        ray.train,
        "get_dataset_shard",
        lambda name: data if name == "train" else (_ for _ in ()).throw(KeyError(name)),
    )
    monkeypatch.setattr(ray_train_torch, "prepare_model", lambda model: model)
    monkeypatch.setattr(ray, "get_runtime_context", lambda: _RuntimeContext())
    monkeypatch.setattr(
        "tributo.integrations.algorithm_runtimes.ray_train_torch._validate_module_digest",
        lambda reference, digest: None,
    )
    stage = TorchStageContext(
        TorchRuntimeContext(
            {},
            "example.unexpected_metric",
            1,
            "1" * 64,
            "2" * 64,
            TorchStageRunIdentity(
                "aabbccdd",
                "11223344",
                "train",
                1,
                "example",
                "example.unexpected_metric",
                "0" * 64,
                "1" * 64,
                "2" * 64,
            ),
            input_binding_digest="3" * 64,
        ),
        "train",
        0,
        True,
        ("train",),
    )
    with pytest.raises(
        AlgorithmExecutionError,
        match="metrics do not match TorchMetricPlan",
    ):
        torch_recipe_train_loop_per_worker(
            {
                "training": {"epochs": 1, "batch_size": 1},
                "_core_implementation_ref": f"tests.algorithms.test_torch_recipe_worker:{recipe}",
                "_core_stateful_metrics": specs,
                "_core_implementation_code_digest": "0" * 64,
                "_core_input_binding_digest": "3" * 64,
                "_core_stage_context": stage.to_dict(),
            }
        )
