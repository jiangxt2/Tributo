"""Bounded CPU RealMLP training and numeric ONNX delivery for PyTabKit 1.8."""

from __future__ import annotations

from collections.abc import Mapping
from importlib.metadata import version
from typing import Any, cast

import numpy as np

from tributo.algorithms.api import (
    AlgorithmExecutionError,
    AlgorithmExecutionResult,
    ResolvedAlgorithmPlan,
)
from tributo.algorithms.api.errors import EstimatorInputError
from tributo.algorithms.builtin.classical.contracts import (
    REALMLP_MAX_CLASSES,
    REALMLP_MAX_FEATURES,
    REALMLP_MAX_ROWS,
)
from tributo.algorithms.builtin.classical.models import SklearnModel
from tributo.algorithms.builtin.classical.random_forest import PickleCodec
from tributo.algorithms.spi import JoblibEstimatorRecipe, MaterializedTabularInputView


def _numeric(values: tuple[object, ...]) -> np.ndarray:
    data = np.asarray(values)
    if data.ndim != 1 or data.dtype.kind not in "iuf":
        raise EstimatorInputError("RealMLP requires scalar numeric columns")
    with np.errstate(over="ignore"):
        data = data.astype(np.float32)
    if not np.isfinite(data).all():
        raise EstimatorInputError("RealMLP requires finite float32 values")
    return data


class RealMLPRecipe(JoblibEstimatorRecipe):
    """Use the estimator runtime's single fit task and PyTabKit preprocessing."""

    def build_estimator(self, config: Mapping[str, Any]) -> object:
        from pytabkit import RealMLP_TD_Classifier, RealMLP_TD_Regressor

        factory = (
            RealMLP_TD_Regressor
            if config["task"] == "regression"
            else RealMLP_TD_Classifier
        )
        return factory(
            device="cpu",
            random_state=config["seed"],
            n_epochs=config["n_epochs"],
            n_cv=1,
            n_repeats=1,
            n_refit=0,
            n_threads=1,
        )

    def fit_arguments(
        self, inputs: Mapping[str, object], config: Mapping[str, Any]
    ) -> tuple[tuple[object, ...], Mapping[str, object]]:
        view = cast(MaterializedTabularInputView, inputs["train"])
        if not 32 <= view.row_count <= REALMLP_MAX_ROWS:
            raise EstimatorInputError(
                f"RealMLP requires 32 to {REALMLP_MAX_ROWS} rows, got {view.row_count}"
            )
        self.features = tuple(view.feature_names)
        if (
            not 1 <= len(self.features) <= REALMLP_MAX_FEATURES
            or view.label_name is None
        ):
            raise EstimatorInputError("RealMLP requires 1 to 64 features and one label")
        columns = view.columns()
        y = columns[view.label_name]
        if config["task"] == "regression":
            labels = _numeric(y)
            if labels.min() == labels.max():
                raise EstimatorInputError(
                    "RealMLP regression requires a nonconstant target"
                )
        else:
            labels = np.asarray(y)
            if (
                labels.ndim != 1
                or labels.dtype.kind not in "iu"
                or labels.max().item() > np.iinfo(np.int64).max
            ):
                raise EstimatorInputError(
                    "RealMLP classification requires int64 labels"
                )
            labels = labels.astype(np.int64)
            count = len(np.unique(labels))
            if not 2 <= count <= REALMLP_MAX_CLASSES:
                raise EstimatorInputError(
                    f"RealMLP requires 2 to {REALMLP_MAX_CLASSES} classes, got {count}"
                )
        x = np.column_stack([_numeric(columns[name]) for name in self.features])
        return (x, labels), {}

    def parallelism_contract(self) -> Mapping[str, object]:
        return {"fit_operations": ("fit",), "exactness": "exact"}

    def extract_model(self, fitted_estimator: object) -> SklearnModel:
        task = (
            "classification" if hasattr(fitted_estimator, "classes_") else "regression"
        )
        return SklearnModel(fitted_estimator, self.features, task)

    def model_codec(self) -> PickleCodec:
        return PickleCodec()


def _numeric_module(estimator: Any, classes: list[int]) -> Any:
    import torch

    # PyTabKit fits some transforms outside the network for single-split training.
    fitted = estimator.alg_interface_.model

    class NumericRealMLP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.static = fitted.creator.static_model
            self.network = fitted.model
            self.register_buffer("labels", torch.tensor(classes, dtype=torch.int64))

        def forward(self, features: torch.Tensor) -> Any:
            inputs = self.static({"x_cont": features, "x_cat": features[:, :0].long()})
            split = {key: value.unsqueeze(0) for key, value in inputs.items()}
            scores = self.network(split)["x_cont"]
            if classes:
                probabilities = torch.softmax(scores, dim=-1).mean(dim=0)
                return torch.index_select(
                    self.labels, 0, probabilities.argmax(dim=1)
                ), probabilities
            return scores.mean(dim=0)

    return NumericRealMLP().eval()


def export_realmlp(
    *, model: SklearnModel, plan: ResolvedAlgorithmPlan, run_id: str | None = None
) -> AlgorithmExecutionResult:
    """Publish a self-contained ONNX graph, including the fitted label mapping."""
    import torch

    from tributo.exporting.models import (
        BundleOutputConfig,
        CheckpointField,
        ExportCheckpointV1,
        ExportSource,
        ExportTarget,
    )
    from tributo.exporting.service import BundleExportService

    output = plan.algorithm_config["output"]
    classes = [int(label) for label in getattr(model.estimator, "classes_", ())]
    if model.task == "classification" and len(classes) < 2:
        raise AlgorithmExecutionError(
            "RealMLP classifier did not expose fitted classes"
        )
    width = len(model.feature_names)
    fields = (
        (
            CheckpointField(name="label", dtype="int64", shape=("batch",)),
            CheckpointField(
                name="probabilities", dtype="float32", shape=("batch", len(classes))
            ),
        )
        if classes
        else (CheckpointField(name="variable", dtype="float32", shape=("batch", 1)),)
    )
    source = ExportSource(
        source_kind="torch_module",
        model_object=_numeric_module(model.estimator, classes),
        feature_schema={
            "input_names": ["float_input"],
            "output_names": [field.name for field in fields],
        },
        sample_inputs={"float_input": torch.zeros((4, width), dtype=torch.float32)},
        model_config_data={
            "feature_names": list(model.feature_names),
            "classes": classes,
        },
        metadata={
            "framework": "pytabkit",
            "framework_version": version("pytabkit"),
            "task_type": model.task,
        },
        checkpoint_contract=ExportCheckpointV1(
            trainer_type="realmlp",
            architecture_id="realmlp",
            input_schema=(
                CheckpointField(
                    name="float_input", dtype="float32", shape=("batch", width)
                ),
            ),
            output_schema=fields,
            task_type=model.task,
            framework="pytabkit",
            framework_version=version("pytabkit"),
        ),
    )
    bundle = BundleExportService().export_bundle(
        source,
        BundleOutputConfig(
            bundle_uri=output["bundle_uri"],
            storage_profile=output.get("storage_profile"),
            request_id=run_id,
            run_id=run_id,
            targets=[
                ExportTarget(
                    name="onnx-model", format="onnx", exporter_id="torch-onnx-v1"
                )
            ],
            roles={"inference": "onnx-model"},
        ),
    )
    return AlgorithmExecutionResult(
        status="succeeded",
        outputs={
            "bundle_id": bundle.bundle_id,
            "bundle_uri": bundle.canonical_uri,
            "execution_id": bundle.execution_id,
            "manifest_sha256": bundle.manifest_sha256,
        },
    )
