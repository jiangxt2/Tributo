"""TabM member objectives and the aggregated ONNX inference model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from tributo.algorithms.api.errors import AlgorithmConfigurationError
from tributo.algorithms.api.torch_runtime import (
    TorchLossContribution,
    TorchMetricContribution,
)
from tributo.algorithms.builtin.tabular_torch.recipe import (
    _BaseDenseRecipe,
    _dense_batch,
    _feature_and_label_names,
)
from tributo.algorithms.spi import (
    TorchArtifactContext,
    TorchArtifactPlan,
    TorchBatch,
    TorchBatchContext,
    TorchBuildContext,
    TorchModuleSet,
    TorchRuntimeContext,
    TorchStepContext,
    TorchStepResult,
)


def _width(runtime: TorchRuntimeContext) -> int:
    train = runtime.input_bindings.get("train")
    features = train.get("feature_names") if isinstance(train, Mapping) else None
    if not isinstance(features, (list, tuple)) or not features:
        raise ValueError("TabM requires named numeric features")
    return len(features)


def _aggregate(members: Any, regression: bool) -> Any:
    return (members if regression else members.softmax(dim=-1)).mean(dim=1)


class TabMRecipe(_BaseDenseRecipe):
    """Use two logits per member for binary classification."""

    quality_metric = "accuracy"
    task_type = "classification"

    def _dimensions(self, runtime: TorchRuntimeContext) -> tuple[int, int]:
        options = runtime.algorithm_config.get("model", {})
        if self.task_type == "regression":
            if "num_classes" in options:
                raise ValueError("TabM regression does not accept num_classes")
            return _width(runtime), 1
        return _width(runtime), int(options.get("num_classes", 2))

    def build_modules(self, context: TorchBuildContext) -> TorchModuleSet:
        try:
            import tabm
            import torch
        except ImportError as exc:
            raise AlgorithmConfigurationError(
                "Install tributo[tabm] on the driver and all training workers"
            ) from exc

        width, outputs = self._dimensions(context.runtime)
        options = dict(context.runtime.algorithm_config.get("model", {}))
        options.pop("num_classes", None)
        regression = self.task_type == "regression"

        class Predictor(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = tabm.TabM.make(
                    n_num_features=width, d_out=outputs, **options
                )

            def forward(
                self, features: torch.Tensor, members: bool | None = None
            ) -> torch.Tensor:
                if members:
                    return cast(torch.Tensor, self.model(features))
                # With only a dense numeric matrix, upstream column_stack([x])
                # is an identity unsupported by the TorchScript ONNX exporter.
                model = self.model
                hidden = model.backbone(model.ensemble_view(features))
                # Apply the per-member affine head without tracing TabM's
                # Python shape checks on the fixed K and hidden dimensions.
                head = model.output
                raw = torch.einsum("bkd,kdo->bko", hidden, head.weight) + head.bias
                return cast(torch.Tensor, _aggregate(raw, regression))

        return TorchModuleSet({"model": Predictor(), "loss": torch.nn.Identity()})

    def adapt_batch(self, batch: object, context: TorchBatchContext) -> TorchBatch:
        import torch

        dense = _dense_batch(batch, context, binary=False)
        if self.task_type != "regression":
            _, classes = self._dimensions(context.stage.runtime)
            # Validate the original column before float32 rounding can turn
            # a fractional class index into a valid integer.
            columns = cast(Mapping[str, Any], batch)
            _, name = _feature_and_label_names(columns, context)
            labels = torch.as_tensor(columns[name])
            if labels.is_floating_point() and not bool(
                (labels == labels.trunc()).all()
            ):
                raise ValueError("TabM labels must be integer class indices")
            labels = cast(torch.Tensor, dense.targets)
            if not bool(((labels >= 0) & (labels < classes)).all()):
                raise ValueError(
                    f"TabM labels must be integer class indices in [0, {classes})"
                )
        return dense

    def training_step(
        self, modules: TorchModuleSet, batch: TorchBatch, context: TorchStepContext
    ) -> TorchStepResult:
        import torch
        import torch.nn.functional as F

        model = cast(torch.nn.Module, modules["model"])
        raw = model(batch.keyword["features"], members=True)
        targets = cast(torch.Tensor, batch.targets)
        regression = self.task_type == "regression"
        output = _aggregate(raw.detach(), regression)
        if regression:
            losses = (raw.squeeze(-1) - targets).square()
            metric = (output - targets).abs()
        else:
            labels = targets.long()
            losses = F.cross_entropy(
                raw.transpose(1, 2), labels.expand(-1, raw.size(1)), reduction="none"
            )
            metric = output.argmax(dim=1, keepdim=True).eq(labels)
        # Exhausted ranks still participate in DDP with a graph-connected zero.
        rows = batch.local_rows
        return TorchStepResult(
            outputs={"output": output},
            loss=TorchLossContribution(losses[:rows].mean(dim=1).sum(), rows),
            metrics={
                self.quality_metric: TorchMetricContribution(
                    metric[:rows].sum().item(), rows
                )
            },
        )

    def artifact_plan(self, context: TorchArtifactContext) -> TorchArtifactPlan:
        width, outputs = self._dimensions(context.stage.runtime)
        return TorchArtifactPlan(
            source_kind="torch_module",
            task_type=self.task_type,
            input_signature=(
                {"name": "features", "dtype": "float32", "shape": ("batch", width)},
            ),
            output_signature=(
                {"name": "output", "dtype": "float32", "shape": ("batch", outputs)},
            ),
            targets=(
                {
                    "name": "onnx-model",
                    "format": "onnx",
                    "exporter_id": "torch-onnx-v1",
                    "options": {"dynamo": False},
                },
            ),
            roles={"inference": "onnx-model"},
        )


class TabMRegressionRecipe(TabMRecipe):
    """Average scalar predictions in the original target scale."""

    quality_metric = "mae"
    task_type = "regression"
