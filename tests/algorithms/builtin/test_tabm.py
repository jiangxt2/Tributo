"""TabM training and delivery semantics against the upstream model."""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from click.testing import CliRunner

from tributo.algorithms import build_algorithm_dispatcher
from tributo.algorithms.api.errors import AlgorithmConfigurationError
from tributo.algorithms.api.torch_runtime import TorchLossContribution
from tributo.algorithms.builtin.tabm.descriptor import TabMConfigValidator
from tributo.algorithms.builtin.tabm.recipe import TabMRecipe, TabMRegressionRecipe
from tributo.algorithms.spi import (
    TorchArtifactContext,
    TorchBatchContext,
    TorchBuildContext,
    TorchRuntimeContext,
    TorchStageContext,
    TorchStepContext,
)
from tributo.cli import main
from tributo.config import AlgorithmExecutionConfig
from tributo.integrations.algorithm_inputs.execution_config import (
    algorithm_execution_inputs,
)


def _stage(outputs: int) -> TorchStageContext:
    options = {"k": 3, "d_block": 8, "n_blocks": 1, "dropout": 0.0}
    if outputs > 2:
        options["num_classes"] = outputs
    runtime = TorchRuntimeContext(
        algorithm_config={"model": options},
        implementation_id="tabm",
        world_size=2,
        policy_digest="1" * 64,
        execution_plan_digest="2" * 64,
        input_bindings={"train": {"feature_names": ["x", "y"]}},
    )
    return TorchStageContext(runtime, "train", 0, True, ("train",))


@pytest.mark.parametrize(
    "outputs", [2, 3, 1], ids=["binary", "multiclass", "regression"]
)
def test_members_and_dynamic_onnx(outputs: int, tmp_path: Path) -> None:
    stage = _stage(outputs)
    recipe = TabMRegressionRecipe() if outputs == 1 else TabMRecipe()
    torch.manual_seed(7)
    modules = recipe.build_modules(TorchBuildContext(stage.runtime, stage))
    model = modules["model"]
    assert isinstance(model, torch.nn.Module)
    model.eval()
    x = torch.randn(7, 2)
    y = torch.arange(7) % outputs if outputs > 1 else torch.linspace(-2, 2, 7)
    batch = recipe.adapt_batch(
        {"x": x[:, 0], "y": x[:, 1], "label": y},
        TorchBatchContext(stage, feature_names=("x", "y"), label_name="label"),
    )
    ctx = TorchStepContext(stage, 0, 0)
    step = recipe.validation_step(modules, batch, ctx)
    raw = model.get_submodule("model")(x)
    if outputs == 1:
        loss = torch.stack([(pred[:, 0] - y).square() for pred in raw.unbind(1)]).mean()
        expected = raw.mean(1)
    else:
        loss = torch.stack(
            [torch.nn.functional.cross_entropy(pred, y) for pred in raw.unbind(1)]
        ).mean()
        expected = raw.softmax(-1).mean(1)
        assert not torch.allclose(expected, raw.mean(1).softmax(-1))
    assert isinstance(step.loss, TorchLossContribution)
    assert isinstance(step.loss.numerator, torch.Tensor)
    torch.testing.assert_close(step.loss.numerator / step.loss.normalizer, loss)
    torch.testing.assert_close(step.outputs["output"], expected)
    empty = recipe.adapt_batch(
        {"x": x[:0, 0], "y": x[:0, 1], "label": y[:0]},
        TorchBatchContext(stage, feature_names=("x", "y"), label_name="label"),
    )
    zero = recipe.training_step(modules, empty, ctx)
    assert isinstance(zero.outputs["output"], torch.Tensor)
    assert zero.outputs["output"].shape == (0, outputs)
    assert isinstance(zero.loss, TorchLossContribution)
    assert isinstance(zero.loss.numerator, torch.Tensor)
    assert zero.loss.normalizer == 0 and zero.loss.numerator.item() == 0
    zero.loss.numerator.backward()
    assert all(p.grad is not None and not p.grad.any() for p in model.parameters())
    assert zero.metrics[recipe.quality_metric].normalizer == 0
    artifact = recipe.artifact_plan(TorchArtifactContext(stage))
    assert artifact.output_signature[0]["shape"] == ("batch", outputs)
    path = tmp_path / "model.onnx"
    torch.onnx.export(
        model,
        (x[:1],),
        path,
        opset_version=18,
        dynamo=False,
        input_names=["features"],
        output_names=["output"],
        dynamic_axes={"features": {0: "batch"}},
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for size in (1, 4, 7):
        (actual,) = session.run(["output"], {"features": x[:size].numpy()})
        np.testing.assert_allclose(
            actual, expected[:size].detach().numpy(), rtol=1e-5, atol=1e-6
        )


@pytest.mark.parametrize("label", [-1, 3, 0.5, float("nan")])
def test_invalid_class_index(label: float) -> None:
    with pytest.raises(ValueError, match="class indices|finite"):
        TabMRecipe().adapt_batch(
            {"x": [1], "y": [2], "label": [label]},
            TorchBatchContext(_stage(3), feature_names=("x", "y"), label_name="label"),
        )


@pytest.mark.parametrize(
    "model",
    [{"k": True}, {"d_block": 0}, {"num_classes": 1}, {"dropout": 1}, {"d_out": 3}],
)
def test_invalid_model_options(model: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="model"):
        TabMConfigValidator().validate(
            {"model": model, "output": {"bundle_uri": "bundle"}}
        )


def test_fractional_label_is_rejected_before_float32_rounding() -> None:
    with pytest.raises(ValueError, match="integer class indices"):
        TabMRecipe().adapt_batch(
            {
                "x": [1],
                "y": [2],
                "label": torch.tensor([1.000000001], dtype=torch.float64),
            },
            TorchBatchContext(_stage(2), feature_names=("x", "y"), label_name="label"),
        )


def test_training_requires_tabm_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = _stage(2)
    monkeypatch.setitem(sys.modules, "tabm", None)
    with pytest.raises(AlgorithmConfigurationError, match=r"tributo\[tabm\]"):
        TabMRecipe().build_modules(TorchBuildContext(stage.runtime, stage))


def test_regression_rejects_class_count() -> None:
    stage = _stage(3)
    with pytest.raises(ValueError, match="does not accept num_classes"):
        TabMRegressionRecipe().build_modules(TorchBuildContext(stage.runtime, stage))


def test_regression_rejects_class_count_during_planning(tmp_path: Path) -> None:
    config = AlgorithmExecutionConfig.model_validate(
        {
            "algorithm": "tabm",
            "profile": "local",
            "worker_count": 2,
            "input": {
                "ingestion": {
                    "source": {"type": "parquet", "path": str(tmp_path / "input")},
                    "engine": "ray",
                },
                "features": ["x", "y"],
                "label": "label",
            },
            "algorithm_config": {
                "model": {"num_classes": 3},
                "output": {"bundle_uri": str(tmp_path / "bundle")},
            },
        }
    )
    dispatcher = build_algorithm_dispatcher()
    request, _, context = algorithm_execution_inputs(config)
    dispatcher.plan(request, context)
    regression = config.model_copy(
        update={"implementation_id": "tributo.official.tabm.regression"}
    )
    request, _, context = algorithm_execution_inputs(regression)
    with pytest.raises(AlgorithmConfigurationError, match=r"model\.num_classes"):
        dispatcher.plan(request, context)

    path = tmp_path / "regression.json"
    path.write_text(regression.model_dump_json(exclude_none=True), encoding="utf-8")
    result = CliRunner().invoke(main, ["algo", "run", "--config", str(path)])
    assert result.exit_code == 1
    assert "model.num_classes" in result.output
