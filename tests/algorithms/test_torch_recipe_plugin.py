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
from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    ExecutionProfile,
    ResultPolicy,
    TorchMetricSpec,
    TorchMetricState,
)
from tributo.algorithms.torch_components import (
    binary_accuracy,
    binary_cross_entropy_loss,
    binary_f1,
    binary_precision,
    binary_recall,
    dense_column_batch,
    huber_loss,
    mean_absolute_error,
    mean_absolute_error_loss,
    mean_squared_error,
    mean_squared_error_loss,
    metric_states,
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


def test_binary_scores_use_positive_counts_and_the_logit_boundary() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor(
        [[0.0], [-0.0001], [1.0], [-2.0], [-1.0]], dtype=torch.float16
    )
    targets = torch.tensor([[True], [True], [False], [True], [False]])
    assert binary_precision(logits, targets) == TorchMetricContribution(1, 2)
    assert binary_recall(logits, targets) == TorchMetricContribution(1, 3)
    assert binary_f1(logits, targets) == TorchMetricContribution(2, 5)


@pytest.mark.parametrize(
    ("logit", "label", "message"),
    [
        pytest.param(float("nan"), 0, "finite", id="nonfinite-logit"),
        pytest.param(1, 1, "floating-point", id="integer-logit"),
        pytest.param(0.0, 0.5, "0 or 1", id="soft-label"),
        pytest.param(0.0, -1, "0 or 1", id="negative-label"),
        pytest.param(0.0, 1 + 0j, "0 or 1", id="complex-label"),
    ],
)
def test_binary_scores_reject_invalid_inputs(
    logit: float, label: int | float | complex, message: str
) -> None:
    torch = pytest.importorskip("torch")
    for component in (binary_precision, binary_recall, binary_f1):
        with pytest.raises(ValueError, match=message):
            component(torch.tensor([logit]), torch.tensor([label]))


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
    for component in (binary_precision, binary_recall, binary_f1):
        assert component(logits, batch.targets) == TorchMetricContribution(0, 0)
    assert loss.normalizer == accuracy.normalizer == accuracy.numerator == 0
    assert loss.numerator.item() == 0
    loss.numerator.backward()
    assert logits.grad.shape == (0, 1)


@pytest.mark.parametrize(
    "component",
    [
        binary_cross_entropy_loss,
        binary_accuracy,
        binary_precision,
        binary_recall,
        binary_f1,
    ],
)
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


@pytest.mark.parametrize(
    ("dtype_name", "scores", "rows"),
    [
        pytest.param("float16", [64.0, 0.0, 0.0], 1024, id="fp16-sum-overflow"),
        pytest.param("bfloat16", [1.0, 0.0, -1.0], 4, id="bf16-rounding"),
        pytest.param("float64", [1.0 + 2**-30, 1.0], 2, id="preserve-fp64"),
    ],
)
def test_multiclass_loss_matches_full_and_split_batches_without_autocast(
    dtype_name: str, scores: list[float], rows: int
) -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor(
        [scores] * rows, dtype=getattr(torch, dtype_name), requires_grad=True
    )
    labels = torch.ones(rows, dtype=torch.long)
    with torch.autocast(device_type="cpu", enabled=False):
        reference = torch.nn.functional.cross_entropy(
            logits if dtype_name == "float64" else logits.float(),
            labels,
            reduction="sum",
        )
        full = multiclass_cross_entropy_loss(logits, labels)
        shards = [
            multiclass_cross_entropy_loss(x, y)
            for x, y in zip(logits.chunk(2), labels.chunk(2), strict=True)
        ]
    assert full.normalizer == sum(shard.normalizer for shard in shards) == rows
    split_sum = torch.stack([shard.numerator for shard in shards]).sum()
    expected_grad = torch.autograd.grad(reference, logits)
    for total in (full.numerator, split_sum):
        torch.testing.assert_close(total, reference)
        torch.testing.assert_close(torch.autograd.grad(total, logits), expected_grad)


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


def test_absolute_and_huber_losses_match_pytorch_sums_and_gradients() -> None:
    torch = pytest.importorskip("torch")
    predictions = torch.tensor([1.0, 1.5, 3.0, -2.0], requires_grad=True)
    targets = torch.ones((4, 1))
    # Include zero error, the quadratic region, the transition and the linear region.
    for loss, reference in (
        (
            mean_absolute_error_loss(predictions, targets),
            torch.nn.functional.l1_loss(predictions, targets[:, 0], reduction="sum"),
        ),
        (
            huber_loss(predictions, targets, delta=2.0),
            torch.nn.functional.huber_loss(
                predictions, targets[:, 0], delta=2.0, reduction="sum"
            ),
        ),
    ):
        assert loss.normalizer == 4
        torch.testing.assert_close(loss.numerator, reference)
        torch.testing.assert_close(
            torch.autograd.grad(loss.numerator, predictions),
            torch.autograd.grad(reference, predictions),
        )


@pytest.mark.parametrize("delta", [0.0, -1.0, float("nan"), float("inf"), True])
def test_huber_loss_requires_positive_finite_delta(delta: float) -> None:
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="delta must be finite and positive"):
        huber_loss(torch.ones(1), torch.zeros(1), delta=delta)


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
    for component in (
        mean_squared_error_loss,
        mean_absolute_error_loss,
        huber_loss,
        mean_absolute_error,
        mean_squared_error,
    ):
        with pytest.raises(ValueError, match=message):
            component(torch.tensor(predictions), torch.tensor(targets))


@pytest.mark.parametrize(
    ("dtype_name", "values"),
    [
        pytest.param("float16", [200.0, 200.0], id="mse-sum-overflow"),
        pytest.param(
            "float16", [24000.0, -24000.0, 24000.0], id="l1-and-huber-overflow"
        ),
        pytest.param("bfloat16", [256.0, 1.0], id="small-error-lost-in-sum"),
    ],
)
def test_low_precision_regression_matches_float32_without_autocast(
    dtype_name: str, values: list[float]
) -> None:
    torch = pytest.importorskip("torch")
    predictions = torch.tensor(
        values, dtype=getattr(torch, dtype_name), requires_grad=True
    )
    targets = torch.zeros_like(predictions)
    with torch.autocast(device_type="cpu", enabled=False):
        for component, native, metric in (
            (mean_squared_error_loss, torch.nn.functional.mse_loss, mean_squared_error),
            (
                mean_absolute_error_loss,
                torch.nn.functional.l1_loss,
                mean_absolute_error,
            ),
            (huber_loss, torch.nn.functional.huber_loss, None),
        ):
            reference = native(predictions.float(), targets.float(), reduction="sum")
            expected_grad = torch.autograd.grad(reference, predictions)
            for size in (len(values), 1):
                shards = list(
                    zip(predictions.split(size), targets.split(size), strict=True)
                )
                losses = [component(p, t) for p, t in shards]
                total = torch.stack([loss.numerator for loss in losses]).sum()
                assert sum(loss.normalizer for loss in losses) == len(values)
                torch.testing.assert_close(total, reference)
                torch.testing.assert_close(
                    torch.autograd.grad(total, predictions), expected_grad
                )
                if metric is not None:
                    scores = [metric(p, t) for p, t in shards]
                    assert sum(s.numerator for s in scores) == reference.item()
                    assert sum(s.normalizer for s in scores) == len(values)


def test_regression_preserves_float64_inputs() -> None:
    torch = pytest.importorskip("torch")
    precise = torch.tensor([1.0 + 2**-30], dtype=torch.float64)
    rounded = torch.ones(1, dtype=torch.float32)
    for predictions, targets in ((precise, rounded), (rounded, precise)):
        loss = mean_squared_error_loss(predictions, targets)
        assert loss.numerator.dtype == torch.float64
        assert loss.numerator.item() == 2**-60


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_regression_components_preserve_target_precision_under_autocast(
    dtype_name: str,
) -> None:
    torch = pytest.importorskip("torch")
    dtype = getattr(torch, dtype_name)
    predictions = torch.tensor([20.0], dtype=dtype, requires_grad=True)
    targets = torch.tensor([[20.001]], dtype=torch.float32)
    for component, native in (
        (mean_squared_error_loss, torch.nn.functional.mse_loss),
        (mean_absolute_error_loss, torch.nn.functional.l1_loss),
        (huber_loss, torch.nn.functional.huber_loss),
    ):
        with torch.autocast(device_type="cpu", dtype=dtype):
            loss = component(predictions, targets)
            reference = native(predictions, targets[:, 0], reduction="sum")
        torch.testing.assert_close(loss.numerator, reference)
        torch.testing.assert_close(
            torch.autograd.grad(loss.numerator, predictions),
            torch.autograd.grad(reference, predictions),
            rtol=0,
            atol=0,
        )
    with torch.autocast(device_type="cpu", dtype=dtype):
        mse = mean_squared_error(predictions, targets)
        mae = mean_absolute_error(predictions, targets)
    error = targets - 20.0
    assert mse == TorchMetricContribution(error.square().item(), 1)
    assert mae == TorchMetricContribution(error.item(), 1)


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
        (mean_absolute_error_loss(predictions, targets), predictions),
        (huber_loss(predictions, targets), predictions),
    ):
        inputs.grad = None
        assert loss.numerator.item() == loss.normalizer == 0
        loss.numerator.backward()
        assert inputs.grad.shape == inputs.shape


def test_metric_states_are_bounded_and_keep_threshold_ties() -> None:
    torch = pytest.importorskip("torch")
    specs = {"auc": TorchMetricSpec("roc_auc", thresholds=(0.5,))}
    logits = torch.tensor([-1.0, 0.0, 2.0], requires_grad=True)
    labels = torch.tensor([0, 1, 0])
    assert metric_states(logits, labels, specs)["auc"].values == (1, 1, 0, 1)
    assert metric_states(logits[:0], labels[:0], specs)["auc"].values == (0, 0, 0, 0)
    with pytest.raises(ValueError, match="binary labels"):
        metric_states(logits, torch.tensor([0, 1, 2]), specs)
    with pytest.raises(ValueError, match="num_classes"):
        metric_states(
            logits[:, None], labels, {"p": TorchMetricSpec("precision", 2, "macro")}
        )
    with pytest.raises(AlgorithmConfigurationError, match="non-finite"):
        metric_states(
            torch.tensor([float("inf")]), labels[:1], {"x": TorchMetricSpec("rmse")}
        )
    with pytest.raises(AlgorithmConfigurationError, match="size"):
        TorchMetricState(specs["auc"], (1,))
    with pytest.raises(AlgorithmConfigurationError, match="integers"):
        TorchMetricState(specs["auc"], (1, 0, 0, 0.5))
    with pytest.raises(AlgorithmConfigurationError, match="empty state"):
        TorchMetricState(TorchMetricSpec("rmse"), (0, 1))
    with pytest.raises(AlgorithmConfigurationError, match="Inconsistent"):
        TorchMetricState(TorchMetricSpec("precision", 2, 0), (2, 1, 1, 0, 0, 0))


@pytest.mark.parametrize(
    "last_counts",
    [
        pytest.param((2, 0, 2, 1), id="positive-total-changed"),
        pytest.param((2, 1, 2, 0), id="negative-total-changed"),
        pytest.param((3, 0, 1, 0), id="same-size-different-class-totals"),
        pytest.param((2, 0, 0, 2), id="true-positives-increased"),
        pytest.param((0, 2, 2, 0), id="false-positives-increased"),
    ],
)
def test_roc_auc_rejects_inconsistent_threshold_counts(
    last_counts: tuple[int, int, int, int],
) -> None:
    spec = TorchMetricSpec("roc_auc", thresholds=(0.2, 0.5, 0.8))
    # Each threshold contributes TN, FP, FN, TP for the same two positives and two negatives.
    with pytest.raises(AlgorithmConfigurationError, match="ROC-AUC"):
        TorchMetricState(spec, (0, 2, 0, 2, 1, 1, 1, 1, *last_counts))


def test_regression_state_preserves_large_integer_labels_and_mixed_precision() -> None:
    torch = pytest.importorskip("torch")
    labels = torch.tensor([2**27, 2**27 + 2])
    state = metric_states(
        torch.tensor([0.0, 0.0], dtype=torch.float32),
        labels,
        {"r": TorchMetricSpec("r2")},
    )
    assert state["r"].values[2:] == (2**27 + 1, 2)
    error = metric_states(
        torch.tensor([400.0], dtype=torch.float16),
        torch.tensor([0]),
        {"r": TorchMetricSpec("rmse")},
    )
    assert error["r"].values == (1, 160000)
