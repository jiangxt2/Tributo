"""Ray-native tabular feature preparation shared by training runtimes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, TypeVar, cast

from tributo._common.cpu_io import cpu_io_call
from tributo._common.immutable import deep_thaw
from tributo._common.ray_options import native_options
from tributo.algorithms.api.errors import AlgorithmConfigurationError
from tributo.algorithms.api.models import (
    InputBinding,
    ResolvedAlgorithmPlan,
    ResolvedInputDescriptor,
    canonical_digest,
)
from tributo.training.features.ray_preprocessing import (
    RayFeatureColumn,
    RayFittedPreprocessing,
    RayPreprocessingSpec,
    RayPreprocessorState,
    RayPreprocessorStep,
    build_ray_preprocessor,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd
    from ray.data import Dataset, Preprocessor

    from tributo._common.cpu_io import CpuIOConfig

_T = TypeVar("_T")
_ACTIVE: ContextVar[RayFittedPreprocessing | None] = ContextVar(
    "tributo_ray_fitted_preprocessing", default=None
)
_CHECKPOINT_FILE = "ray_preprocessing.json"
_CHECKPOINT_HASH = "fitted_preprocessing_sha256"


def is_ray_preprocessing(plan: ResolvedAlgorithmPlan) -> bool:
    return (plan.preprocessing or {}).get("kind") == "ray_data"


def current_ray_preprocessing() -> RayFittedPreprocessing | None:
    return _ACTIVE.get()


@contextmanager
def ray_preprocessing_scope(state: RayFittedPreprocessing | None) -> Iterator[None]:
    token = _ACTIVE.set(state)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def _export_with_state(
    operation: Callable[..., _T],
    state: RayFittedPreprocessing,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> _T:
    with ray_preprocessing_scope(state):
        return operation(*args, **kwargs)


def export_with_ray_preprocessing(
    policy: CpuIOConfig | None,
    operation: Callable[..., _T],
    *args: Any,
    fitted_preprocessing: RayFittedPreprocessing | None = None,
    **kwargs: Any,
) -> _T:
    """Carry request-scoped state to an exporter even on a separate CPU node."""
    state = fitted_preprocessing
    if state is None:
        return cpu_io_call(policy, operation, *args, **kwargs)
    return cast(
        _T, cpu_io_call(policy, _export_with_state, operation, state, args, kwargs)
    )


def _requires_row_index_check(processor: Preprocessor) -> bool:
    """Select an observable row identity for user-supplied batch transforms."""
    from ray.data import Preprocessor, preprocessors
    from ray.data.preprocessor import BatchFormat

    cls = type(processor)
    if cls is preprocessors.TorchVisionPreprocessor:
        torchvision = cast(preprocessors.TorchVisionPreprocessor, processor)
        if torchvision.batched:
            raise ValueError("batched TorchVision transforms cannot verify row order")
    if cls.__name__ in preprocessors.__all__ and (
        getattr(preprocessors, cls.__name__) is cls
    ):
        return False
    # Ray's Arrow bridge can restore the caller's index after a transform.
    # Only a direct pandas transform returns its own observable row identity.
    if (
        cls.transform_batch is not Preprocessor.transform_batch
        or cls._transform_batch is not Preprocessor._transform_batch
        or processor._determine_transform_to_use() is not BatchFormat.PANDAS
    ):
        raise ValueError(
            "custom Ray preprocessing must use a pandas transform that preserves row order"
        )
    return True


def transform_ray_frame(processor: Preprocessor, frame: pd.DataFrame) -> pd.DataFrame:
    """Check Ray's public batch result at the tabular integration boundary."""
    import numpy as np
    import pandas as pd
    from ray.data import preprocessors

    if type(processor) is preprocessors.Chain:
        for step in processor.preprocessors:
            frame = transform_ray_frame(step, frame)
        return frame

    check_index = _requires_row_index_check(processor)
    # Native Ray transforms can assign Series using a default positional index.
    expected_index = (
        pd.RangeIndex(-len(frame) - 1, -1) if check_index else pd.RangeIndex(len(frame))
    )
    inputs = (
        frame
        if frame.index.identical(expected_index)
        else frame.set_axis(expected_index, axis="index")
    )
    if type(processor) is preprocessors.TorchVisionPreprocessor:
        # Ray drops the column name when converting a one-column DataFrame.
        arrays = {name: inputs[name].to_numpy() for name in inputs.columns}
        for name in processor.columns:
            if arrays[name].dtype.kind == "O":
                # Raw JSON batches carry vectors as lists rather than ndarrays.
                arrays[name] = (
                    inputs[name]
                    .map(
                        lambda value: (
                            np.asarray(value) if isinstance(value, list) else value
                        )
                    )
                    .to_numpy()
                )
        result = processor.transform_batch(arrays)
        if isinstance(result, dict):
            result = pd.DataFrame(
                {
                    name: values if values.ndim == 1 else list(values)
                    for name, values in result.items()
                },
                index=inputs.index,
            )
    else:
        result = processor.transform_batch(inputs)
    if not isinstance(result, pd.DataFrame) or len(result) != len(frame):
        raise ValueError("Ray preprocessing must preserve table rows")
    if check_index and not result.index.equals(expected_index):
        raise ValueError(
            "custom Ray preprocessing must preserve row identity and order"
        )
    if not result.index.identical(frame.index):
        result = result.set_axis(frame.index, axis="index")
    return result


def _transform_training_batch(
    batch: object,
    *,
    features: Preprocessor | None,
    labels: Preprocessor | None,
    raw_columns: tuple[str, ...],
    output_columns: tuple[str, ...],
    label: str | None,
    label_output: str | None,
) -> pd.DataFrame:
    import pandas as pd

    if not isinstance(batch, pd.DataFrame):
        raise TypeError("Ray preprocessing expects a pandas batch")
    if features is not None:
        transformed = transform_ray_frame(features, batch.loc[:, list(raw_columns)])
        collisions = (
            set(transformed.columns).intersection(batch.columns).difference(raw_columns)
        )
        if collisions:
            raise ValueError(
                f"Ray feature transform replaced reserved columns: {sorted(collisions)}"
            )
        result = batch.drop(columns=list(raw_columns)).copy(deep=False)
        for name in output_columns:
            result[name] = transformed[name].array
    else:
        result = batch.copy(deep=False)
    if labels is not None and label is not None and label in batch.columns:
        transformed_label = transform_ray_frame(labels, batch.loc[:, [label]])
        result[label] = transformed_label[label_output or label].array
    return result


def _read_layout(batch: object, *, output_columns: tuple[str, ...]) -> pd.DataFrame:
    import numpy as np
    import pandas as pd

    if not isinstance(batch, pd.DataFrame):
        raise TypeError("Ray preprocessing expects a pandas batch")
    if batch.empty:
        return pd.DataFrame({"width": pd.Series(dtype="int64")})
    return pd.DataFrame(
        {
            "width": [
                int(value.size) if value.ndim == 1 else -1 if value.ndim else 0
                for name in output_columns
                for value in (np.asarray(batch[name].iloc[0]),)
            ]
        }
    )


def prepare_ray_roles(
    datasets: Mapping[str, Dataset],
    spec: RayPreprocessingSpec,
    *,
    raw_columns: tuple[str, ...],
    label: str | None,
    invocation: Mapping[str, object],
    replay: RayFittedPreprocessing | None = None,
) -> tuple[dict[str, Dataset], RayFittedPreprocessing]:
    """Fit independently per training scope and bind the resulting model columns."""
    if "train" not in datasets:
        raise ValueError("Ray Data preprocessing requires a train role")
    train = datasets["train"]
    configuration_sha256 = canonical_digest(
        spec.model_dump(mode="json", exclude={"trusted_checkpoint"})
    )
    if replay is not None and (
        replay.configuration_sha256 != configuration_sha256
        or replay.raw_columns != raw_columns
    ):
        raise ValueError(
            "checkpoint Ray preprocessing does not match configuration and columns"
        )
    features = None
    if replay is not None:
        features = replay.load(unsafe=spec.trusted_checkpoint)
    elif spec.reference is not None:
        supplied = invocation.get(spec.reference)
        if not isinstance(supplied, RayPreprocessorState):
            raise ValueError("native Ray preprocessor reference is missing")
        if supplied.digest != spec.reference_sha256:
            raise ValueError("native Ray preprocessor reference digest mismatch")
        features = supplied.restore(unsafe=True)
    elif spec.steps:
        features = build_ray_preprocessor(spec.steps)
    output_columns = spec.output_columns or raw_columns
    if features is None and not set(output_columns).issubset(raw_columns):
        raise ValueError(
            "output_columns may only select raw feature columns when feature preprocessing is absent"
        )
    state = None
    stateless: tuple[RayPreprocessorStep, ...] = ()
    if features is not None and replay is None:
        features.fit(train.select_columns(list(raw_columns)))
        if features.fit_status().name == "NOT_FITTABLE" and spec.steps:
            stateless = spec.steps
        else:
            state = RayPreprocessorState.capture(features)
    labels = None
    if spec.label_steps:
        if label is None:
            raise ValueError("label preprocessing requires a bound label column")
        if replay is not None:
            if replay.label_state is None:
                raise ValueError("checkpoint is missing fitted Ray label state")
            labels = replay.label_state.restore(unsafe=spec.trusted_checkpoint)
        else:
            labels = build_ray_preprocessor(spec.label_steps)
            labels.fit(train.select_columns([label]))

    def transform_fitted_batch(batch: object) -> pd.DataFrame:
        return _transform_training_batch(
            batch,
            features=features,
            labels=labels,
            raw_columns=raw_columns,
            output_columns=output_columns,
            label=label,
            label_output=spec.label_output_column,
        )

    def transform_options(scope: str) -> dict[str, Any]:
        return native_options(
            "preprocessing." + scope,
            spec.ray_options.get(scope, {}),
            {"batch_format": "pandas", "udf_modifying_row_count": False},
            owned=("fn", "fn_args", "fn_kwargs"),
        )

    transformed = {
        role: dataset.map_batches(
            transform_fitted_batch, **transform_options("map_batches")
        )
        for role, dataset in datasets.items()
    }
    if replay is not None:
        fitted = replay
    else:
        # Probe layout on a worker. The driver receives only column widths.
        def model_column_widths(batch: object) -> pd.DataFrame:
            return _read_layout(batch, output_columns=output_columns)

        widths = (
            transformed["train"]
            .limit(1)
            .map_batches(
                model_column_widths,
                **native_options(
                    "preprocessing.layout",
                    spec.ray_options.get("layout", {}),
                    {"batch_format": "pandas"},
                    owned=("fn", "fn_args", "fn_kwargs", "udf_modifying_row_count"),
                ),
            )
            .take(len(output_columns))
        )
        if len(widths) != len(output_columns) or any(
            row["width"] < 0 for row in widths
        ):
            raise ValueError(
                "Ray feature output must be nonempty scalar or vector columns"
            )
        fitted = RayFittedPreprocessing(
            raw_columns=raw_columns,
            columns=tuple(
                RayFeatureColumn(name=name, width=row["width"] or None)
                for name, row in zip(output_columns, widths, strict=True)
            ),
            state=state,
            stateless=stateless,
            label_state=RayPreprocessorState.capture(labels)
            if labels is not None
            else None,
            configuration_sha256=configuration_sha256,
        )
    if any(column.width is not None for column in fitted.columns):
        bind_batch = partial(_bind_model_batch, columns=fitted.columns)
        transformed = {
            role: dataset.map_batches(bind_batch, **transform_options("bind"))
            for role, dataset in transformed.items()
        }
    return transformed, fitted


def _bind_model_batch(
    batch: pd.DataFrame, *, columns: tuple[RayFeatureColumn, ...]
) -> pd.DataFrame:
    return RayFittedPreprocessing(
        raw_columns=tuple(column.name for column in columns), columns=columns
    ).bind_batch(batch)


def model_execution_plan(
    plan: ResolvedAlgorithmPlan, fitted: RayFittedPreprocessing
) -> ResolvedAlgorithmPlan:
    """Derive the execution binding without rewriting the source's planned identity."""
    original = plan.input_bindings
    bindings = []
    for binding in original.bindings:
        if binding.feature_names != fitted.raw_columns:
            raise AlgorithmConfigurationError(
                "Ray preprocessing requires the same raw feature binding for each role"
            )
        bindings.append(replace(binding, feature_names=fitted.output_columns))
    descriptors = tuple(
        replace(
            descriptor,
            binding_digest=canonical_digest(binding.descriptor_payload()),
            resolver_payload={
                **descriptor.resolver_payload,
                _CHECKPOINT_HASH: fitted.digest,
            },
        )
        for binding, descriptor in zip(
            bindings, plan.input_descriptors.descriptors, strict=True
        )
    )
    config = deep_thaw(plan.algorithm_config)
    if isinstance(data := config.get("data"), dict) and data.get("feature_columns"):
        if tuple(data["feature_columns"]) != fitted.raw_columns:
            raise AlgorithmConfigurationError(
                "data.feature_columns must match the raw input binding"
            )
        data["feature_columns"] = list(fitted.output_columns)
    execution_plan = replace(
        plan,
        input_binding=(
            bindings[0]
            if isinstance(plan.input_binding, InputBinding)
            else replace(original, bindings=tuple(bindings))
        ),
        input_descriptor=(
            descriptors[0]
            if isinstance(plan.input_descriptor, ResolvedInputDescriptor)
            else replace(plan.input_descriptors, descriptors=descriptors)
        ),
        preprocessing=None,
        algorithm_config=config,
        config_digest=canonical_digest(config),
    )
    return replace(
        execution_plan,
        plan_id=canonical_digest(execution_plan.to_dict(include_plan_id=False)),
    )


def write_ray_checkpoint_state(
    directory: Path, state: RayFittedPreprocessing | None
) -> dict[str, str]:
    if state is None:
        return {}
    (directory / _CHECKPOINT_FILE).write_bytes(state.canonical_bytes())
    return {_CHECKPOINT_HASH: state.digest}


def load_ray_checkpoint_state(plan: ResolvedAlgorithmPlan) -> RayFittedPreprocessing:
    from tributo.training.checkpoint_io import open_runtime_checkpoint

    resume_from = plan.runtime.resume_from
    if resume_from is None:
        raise ValueError("Ray preprocessing checkpoint reference is missing")
    with open_runtime_checkpoint(resume_from, plan.runtime.cpu_io) as directory:
        manifest = json.loads((directory / "manifest.json").read_bytes())
        digest = manifest.get(_CHECKPOINT_HASH)
        if (
            not isinstance(digest, str)
            or manifest.get("algorithm") != plan.resolution.algorithm
            or manifest.get("implementation_id") != plan.resolution.implementation_id
        ):
            raise ValueError("checkpoint does not contain compatible Ray preprocessing")
        payload = (directory / _CHECKPOINT_FILE).read_bytes()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("checkpoint Ray preprocessing digest mismatch")
        return RayFittedPreprocessing.model_validate_json(payload)


def check_ray_checkpoint_state(
    plan: ResolvedAlgorithmPlan, manifest: Mapping[str, Any]
) -> None:
    expected = fitted_preprocessing_digest(plan)
    if manifest.get(_CHECKPOINT_HASH) != expected:
        raise ValueError("checkpoint Ray preprocessing differs from the model binding")


def fitted_preprocessing_digest(plan: ResolvedAlgorithmPlan) -> object:
    return plan.primary_input_descriptor.resolver_payload.get(_CHECKPOINT_HASH)
