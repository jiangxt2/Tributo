"""Isolation checks for the out-of-tree Torch recipe package fixture."""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

import pytest

from tributo.algorithms import (
    TorchBatchContext,
    TorchMetricContribution,
    TorchRecipe,
    TorchRuntimeContext,
    TorchStageContext,
)
from tributo.algorithms.api import ExecutionProfile, ResultPolicy
from tributo.algorithms.torch_components import (
    binary_accuracy,
    binary_cross_entropy_loss,
    dense_column_batch,
    mean_absolute_error,
    mean_squared_error,
    mean_squared_error_loss,
    multiclass_accuracy,
    multiclass_cross_entropy_loss,
)


def _fixture_source() -> Path:
    return (
        Path(__file__).parents[1] / "fixtures" / "torch_recipe_algorithm_plugin" / "src"
    )


def test_out_of_tree_recipe_uses_no_builtin_or_worker_loop() -> None:
    module_path = (
        _fixture_source() / "tributo_test_torch_recipe_algorithm" / "__init__.py"
    )
    source = module_path.read_text(encoding="utf-8")

    assert "tributo.algorithms.builtin" not in source
    assert "train_loop_per_worker" not in source
    assert "ray.train" not in source
    assert "BundleExportService" not in source


def test_out_of_tree_recipe_descriptor_uses_public_lowering_contract() -> None:
    module_name = "tributo_test_torch_recipe_algorithm"
    sys.path.insert(0, str(_fixture_source()))
    try:
        sys.modules.pop(module_name, None)
        module = importlib.import_module(module_name)
    finally:
        sys.path.remove(str(_fixture_source()))

    assert issubclass(module.ThirdPartyBinaryLinearRecipe, TorchRecipe)
    distribution = module.DESCRIPTOR.registration.distribution_spec
    assert distribution is not None
    assert distribution.result_policy is ResultPolicy.BUNDLE_REQUIRED
    assert distribution.supported_execution_profiles == (
        ExecutionProfile.CLUSTER,
        ExecutionProfile.LOCAL,
    )
    assert module.DESCRIPTOR.registration.implementation.flavor_id == (
        "onnx-runtime-v1"
    )


def _batch_context(*, weight_name: str | None = None) -> TorchBatchContext:
    runtime = TorchRuntimeContext({}, "example.binary", 1, "1" * 64, "2" * 64)
    stage = TorchStageContext(runtime, "train", 0, True, ("train",))
    return TorchBatchContext(
        stage,
        feature_names=("second", "first"),
        label_name="label",
        weight_name=weight_name,
    )


def test_dense_column_batch_uses_binding_order_and_explicit_dtypes() -> None:
    torch = pytest.importorskip("torch")
    batch = dense_column_batch(
        {"first": [1, 2], "second": [3, 4], "label": [0, 1], "ignored": [5, 6]},
        _batch_context(),
        feature_dtype=torch.float64,
        target_dtype=torch.int64,
    )
    assert batch.local_rows == 2
    torch.testing.assert_close(
        batch.positional[0], torch.tensor([[3, 1], [4, 2]], dtype=torch.float64)
    )
    torch.testing.assert_close(batch.targets, torch.tensor([[0], [1]]))


@pytest.mark.parametrize(
    ("columns", "weight_name", "message"),
    [
        ({"first": [1], "label": [0]}, None, "missing column 'second'"),
        ({"first": [1], "second": [[2]], "label": [0]}, None, "one-dimensional"),
        ({"first": [1, 2], "second": [3], "label": [0]}, None, "equal length"),
        ({"first": [1], "second": [2], "label": [0]}, "w", "sample-weight"),
    ],
)
def test_dense_column_batch_rejects_unsupported_bindings(
    columns: dict[str, object], weight_name: str | None, message: str
) -> None:
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match=message):
        dense_column_batch(columns, _batch_context(weight_name=weight_name))


@pytest.mark.parametrize("target_dtype", ["int64", "bool"])
def test_binary_components_produce_sums_and_row_counts(target_dtype: str) -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[0.0], [-2.0]], requires_grad=True)
    targets = torch.tensor([[1], [1]], dtype=getattr(torch, target_dtype))
    loss = binary_cross_entropy_loss(logits, targets)
    accuracy = binary_accuracy(logits, targets)

    assert loss.normalizer == accuracy.normalizer == 2
    assert loss.numerator.item() == pytest.approx(math.log(2) + math.log1p(math.exp(2)))
    assert accuracy.numerator == 1
    loss.numerator.backward()
    torch.testing.assert_close(logits.grad, logits.detach().sigmoid() - targets.float())


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_binary_cross_entropy_preserves_soft_labels_under_autocast(
    dtype_name: str,
) -> None:
    torch = pytest.importorskip("torch")
    dtype = getattr(torch, dtype_name)
    logits = torch.tensor([20.0], dtype=dtype, requires_grad=True)
    reference_logits = logits.detach().clone().requires_grad_()
    targets = torch.tensor([0.9999], dtype=torch.float32)

    with torch.autocast(device_type="cpu", dtype=dtype):
        loss = binary_cross_entropy_loss(logits, targets)
        reference = torch.nn.functional.binary_cross_entropy_with_logits(
            reference_logits, targets, reduction="sum"
        )

    (gradient,) = torch.autograd.grad(loss.numerator, logits)
    (reference_gradient,) = torch.autograd.grad(reference, reference_logits)
    assert loss.normalizer == 1
    torch.testing.assert_close(loss.numerator, reference)
    torch.testing.assert_close(gradient, reference_gradient, rtol=0, atol=0)


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_binary_accuracy_preserves_logit_decision_boundary(dtype_name: str) -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor([-0.0001, 0.0, 0.0001], dtype=getattr(torch, dtype_name))
    targets = torch.tensor([0, 1, 1])

    accuracy = binary_accuracy(logits, targets)

    assert accuracy.numerator == accuracy.normalizer == 3


def test_binary_components_preserve_zero_row_batches_and_backward() -> None:
    torch = pytest.importorskip("torch")
    batch = dense_column_batch(
        {"first": [], "second": [], "label": []}, _batch_context()
    )
    assert batch.positional[0].shape == (0, 2)
    assert batch.targets.shape == (0, 1)
    assert batch.local_rows == 0

    logits = torch.empty((0, 1), requires_grad=True)
    loss = binary_cross_entropy_loss(logits, batch.targets)
    accuracy = binary_accuracy(logits, batch.targets)
    assert loss.normalizer == accuracy.normalizer == accuracy.numerator == 0
    assert loss.numerator.item() == 0
    loss.numerator.backward()
    assert logits.grad.shape == (0, 1)


@pytest.mark.parametrize("component", [binary_cross_entropy_loss, binary_accuracy])
def test_binary_components_reject_shape_mismatch(component) -> None:
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="matching"):
        component(torch.zeros((2, 1)), torch.zeros(2))


def test_multiclass_components_accept_dense_labels_and_match_pytorch() -> None:
    torch = pytest.importorskip("torch")
    batch = dense_column_batch(
        {"first": [1, 2], "second": [3, 4], "label": [1, 2]},
        _batch_context(),
        target_dtype=torch.int32,
    )
    logits = torch.tensor([[0.5, 1.5, 1.5], [1.0, 0.0, -1.0]], requires_grad=True)
    loss = multiclass_cross_entropy_loss(logits, batch.targets)
    reference = torch.nn.functional.cross_entropy(
        logits, torch.tensor([1, 2]), reduction="sum"
    )
    assert loss.normalizer == 2
    torch.testing.assert_close(loss.numerator, reference)
    torch.testing.assert_close(
        torch.autograd.grad(loss.numerator, logits),
        torch.autograd.grad(reference, logits),
    )
    assert multiclass_accuracy(logits, batch.targets) == TorchMetricContribution(1, 2)


def test_multiclass_loss_matches_pytorch_under_autocast() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[1.0, 2.0, -3.0]], dtype=torch.bfloat16, requires_grad=True)
    indices = torch.tensor([1])
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = multiclass_cross_entropy_loss(logits, indices)
        reference = torch.nn.functional.cross_entropy(logits, indices, reduction="sum")
    assert loss.normalizer == 1
    torch.testing.assert_close(loss.numerator, reference)
    torch.testing.assert_close(
        torch.autograd.grad(loss.numerator, logits),
        torch.autograd.grad(reference, logits),
    )


@pytest.mark.parametrize(
    ("logits", "targets", "message"),
    [
        pytest.param([1.0, 2.0], [0], "logits", id="missing-class-axis"),
        pytest.param([[1, 2]], [0], "floating point", id="integer-logits"),
        pytest.param([[1.0]], [0], "two classes", id="one-class"),
        pytest.param([[1.0, 2.0]], [[0, 1]], "shape", id="one-hot"),
        pytest.param([[1.0, 2.0]], [0, 1], "row counts", id="row-mismatch"),
        pytest.param([[1.0, 2.0]], [0.5], "integer", id="fractional-label"),
        pytest.param([[1.0, 2.0]], [True], "integer", id="boolean-label"),
        pytest.param([[1.0, 2.0]], [-100], "indices must be in", id="ignore-index"),
        pytest.param([[1.0, 2.0]], [2], "indices must be in", id="out-of-range"),
    ],
)
def test_multiclass_components_reject_invalid_inputs(
    logits: list, targets: list, message: str
) -> None:
    torch = pytest.importorskip("torch")
    for component in (multiclass_cross_entropy_loss, multiclass_accuracy):
        with pytest.raises(ValueError, match=message):
            component(torch.tensor(logits), torch.tensor(targets))


def test_regression_components_pair_rows_without_broadcasting() -> None:
    torch = pytest.importorskip("torch")
    predictions = torch.tensor([[2.0], [3.0]], requires_grad=True)
    targets = torch.tensor([5, 2])
    loss = mean_squared_error_loss(predictions, targets)
    assert loss.normalizer == 2
    assert loss.numerator.item() == 10
    loss.numerator.backward()
    torch.testing.assert_close(predictions.grad, torch.tensor([[-6.0], [2.0]]))
    assert mean_absolute_error(predictions, targets) == TorchMetricContribution(4, 2)
    assert mean_squared_error(predictions, targets) == TorchMetricContribution(10, 2)


@pytest.mark.parametrize(
    ("predictions", "targets", "message"),
    [
        pytest.param([[1.0, 2.0]], [1], "predictions", id="multiple-outputs"),
        pytest.param([1.0], [[1, 2]], "targets", id="multiple-targets"),
        pytest.param([1.0, 2.0], [1], "row counts", id="row-mismatch"),
        pytest.param([1], [1], "floating point", id="integer-prediction"),
        pytest.param([1.0], [1j], "targets", id="complex-target"),
        pytest.param([1.0], [True], "targets", id="boolean-target"),
    ],
)
def test_regression_components_reject_invalid_inputs(
    predictions: list, targets: list, message: str
) -> None:
    torch = pytest.importorskip("torch")
    for component in (mean_squared_error_loss, mean_absolute_error, mean_squared_error):
        with pytest.raises(ValueError, match=message):
            component(torch.tensor(predictions), torch.tensor(targets))


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_regression_components_preserve_target_precision_under_autocast(
    dtype_name: str,
) -> None:
    torch = pytest.importorskip("torch")
    dtype = getattr(torch, dtype_name)
    predictions = torch.tensor([20.0], dtype=dtype, requires_grad=True)
    targets = torch.tensor([[20.001]], dtype=torch.float32)
    with torch.autocast(device_type="cpu", dtype=dtype):
        loss = mean_squared_error_loss(predictions, targets)
        reference = torch.nn.functional.mse_loss(
            predictions, targets[:, 0], reduction="sum"
        )
        mse = mean_squared_error(predictions, targets)
        mae = mean_absolute_error(predictions, targets)
    torch.testing.assert_close(loss.numerator, reference)
    torch.testing.assert_close(
        torch.autograd.grad(loss.numerator, predictions),
        torch.autograd.grad(reference, predictions),
        rtol=0,
        atol=0,
    )
    assert mse == TorchMetricContribution(reference.item(), 1)
    assert mae == TorchMetricContribution(targets.item() - 20.0, 1)


def test_empty_shards_contribute_zero_and_allow_backward() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.empty((0, 3), requires_grad=True)
    indices = torch.empty((0, 1), dtype=torch.long)
    predictions = torch.empty((0, 1), requires_grad=True)
    targets = torch.empty(0)
    zero = TorchMetricContribution(0, 0)
    assert multiclass_accuracy(logits, indices) == zero
    assert mean_absolute_error(predictions, targets) == zero
    assert mean_squared_error(predictions, targets) == zero
    for loss, inputs in (
        (multiclass_cross_entropy_loss(logits, indices), logits),
        (mean_squared_error_loss(predictions, targets), predictions),
    ):
        assert loss.numerator.item() == loss.normalizer == 0
        loss.numerator.backward()
        assert inputs.grad.shape == inputs.shape
