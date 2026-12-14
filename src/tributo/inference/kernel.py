"""Format-neutral batch-kernel contracts and table/tensor binding."""

from __future__ import annotations

import logging
import time
from typing import ClassVar, Literal, Protocol, runtime_checkable

import numpy as np

from tributo._common.logging import (
    active_logging_policy,
    apply_logging_policy,
    emit_event,
)
from tributo._common.logging_policy import LoggingPolicy
from tributo._common.reporting.session import producer_scope
from tributo.inference.contracts import (
    InputBindingSpec,
    OutputBindingSpec,
    PreprocessingInput,
)
from tributo.util.annotations import PublicAPI


@runtime_checkable
@PublicAPI(stability="alpha")
class PredictionKernel(Protocol):
    """Process-local prediction capability returned by a runtime provider."""

    def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]: ...

    def close(self) -> None: ...


@runtime_checkable
@PublicAPI(stability="alpha")
class PredictionKernelFactory(Protocol):
    """Serializable factory that loads one prediction kernel inside a worker."""

    factory_id: ClassVar[str]

    def create(self) -> PredictionKernel: ...


@runtime_checkable
@PublicAPI(stability="alpha")
class ModelKernelProvider(Protocol):
    """Resolve an opaque model selection into a worker-local kernel factory."""

    provider_id: ClassVar[str]

    def prediction_factory(self, model: object) -> PredictionKernelFactory: ...


def _retained_result_columns(
    inputs: InputBindingSpec,
    outputs: OutputBindingSpec,
    preprocessing: PreprocessingInput | None,
) -> tuple[str, ...]:
    columns = list(inputs.passthrough_columns)
    if outputs.preserve_features:
        if preprocessing is not None and preprocessing.mode == "raw":
            columns.extend(preprocessing.raw_columns)
        else:
            columns.extend(
                column for binding in inputs.tensors for column in binding.columns
            )
    return tuple(dict.fromkeys(columns))


@PublicAPI(stability="alpha")
class KernelBatchPredictor:
    """Bind table batches to one format-neutral resident prediction kernel."""

    def __init__(
        self,
        kernel_factory: PredictionKernelFactory,
        input_binding: InputBindingSpec,
        output_binding: OutputBindingSpec,
        *,
        preprocessing: PreprocessingInput | None = None,
        _reporting_policy: str | None = None,
        _logging_policy: str | None = None,
    ) -> None:
        policy = (
            LoggingPolicy.deserialize(_logging_policy)
            if _logging_policy is not None
            else active_logging_policy()
        )
        apply_logging_policy(policy)
        started = time.monotonic()
        self._reporting_policy = _reporting_policy
        with producer_scope(self._reporting_policy):
            self._kernel = kernel_factory.create()
            if (
                preprocessing is None
                and getattr(self._kernel, "fitted_preprocessing", None) is not None
            ):
                self._kernel.close()
                raise ValueError("fitted preprocessing requires an explicit input mode")
            emit_event(
                logging.getLogger(__name__),
                "tributo.model.ready",
                level=logging.DEBUG,
                phase="model_load",
                status="succeeded",
                duration_ms=(time.monotonic() - started) * 1000,
            )
        self._input_binding = input_binding
        self._output_binding = output_binding
        self._preprocessing = preprocessing
        self._closed = False

    def __call__(self, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Compile table columns into named tensors and bind named outputs."""
        with producer_scope(self._reporting_policy):
            return self._predict(batch)

    def _predict(self, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        original_batch = batch
        if self._preprocessing is not None:
            batch = self._prepare_features(batch)
        retained_columns = _retained_result_columns(
            self._input_binding, self._output_binding, self._preprocessing
        )
        _validate_columns(
            original_batch,
            columns=tuple(
                column
                for column in retained_columns
                if not (
                    self._preprocessing is not None
                    and self._preprocessing.mode == "raw"
                    and column in self._preprocessing.raw_columns
                    and column not in self._input_binding.passthrough_columns
                )
            ),
            null_policy=self._input_binding.null_policy,
            nan_policy=self._input_binding.nan_policy,
        )

        inputs = {
            binding.tensor_name: _build_input_tensor(
                batch,
                columns=binding.columns,
                dtype=binding.dtype,
                single_column_mode=binding.single_column_mode,
                null_policy=self._input_binding.null_policy,
                nan_policy=self._input_binding.nan_policy,
            )
            for binding in self._input_binding.tensors
        }
        input_rows = _tensor_row_count(inputs, kind="input")
        raw_outputs = self._kernel.predict(inputs)

        result = {
            column: np.asarray(original_batch[column]) for column in retained_columns
        }
        for binding in self._output_binding.tensors:
            if binding.tensor_name not in raw_outputs:
                raise KeyError(
                    f"Model output {binding.tensor_name!r} is missing; available: "
                    f"{sorted(raw_outputs)}"
                )
            if binding.column in result:
                raise ValueError(
                    f"Output column {binding.column!r} collides with a retained "
                    "input column"
                )
            output = np.asarray(raw_outputs[binding.tensor_name])
            if output.ndim == 0:
                raise ValueError(
                    f"Model output {binding.tensor_name!r} must preserve the batch "
                    "dimension"
                )
            if output.shape[0] != input_rows:
                raise ValueError(
                    f"Model output {binding.tensor_name!r} changed batch row count "
                    f"from {input_rows} to {output.shape[0]}"
                )
            if binding.squeeze_singleton and output.ndim == 2 and output.shape[1] == 1:
                output = output[:, 0]
            if binding.dtype is not None:
                output = output.astype(binding.dtype, copy=False)
            result[binding.column] = output
        return result

    def _prepare_features(self, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Verify state identity and apply it before tensor construction."""
        from tributo.training.features.fitted import FittedPreprocessing

        config = self._preprocessing
        assert config is not None
        state = getattr(self._kernel, "fitted_preprocessing", None)
        if not isinstance(state, FittedPreprocessing):
            raise ValueError("prediction kernel has no verified fitted preprocessing")
        if config.state_sha256 is not None and config.state_sha256 != state.digest:
            raise ValueError("preprocessing state digest does not match model")
        columns = tuple(
            column
            for binding in self._input_binding.tensors
            for column in binding.columns
        )
        if columns != state.output_columns:
            raise ValueError(
                "model feature binding does not match fitted feature order"
            )
        if config.mode == "prepared":
            return batch
        if config.raw_columns != tuple(feature.name for feature in state.features):
            raise ValueError("raw feature binding does not match fitted feature order")
        for name in config.raw_columns:
            if name not in batch:
                raise ValueError(f"missing raw feature {name!r}")
            if np.asarray(batch[name]).ndim != 1:
                raise ValueError(f"raw feature {name!r} must be one-dimensional")
        collisions = set(state.output_columns).intersection(
            set(self._input_binding.passthrough_columns) - set(config.raw_columns)
        )
        if collisions:
            raise ValueError("model features collide with passthrough columns")
        import pandas as pd

        transformed = state.transform_batch(
            pd.DataFrame({name: batch[name] for name in config.raw_columns})
        )
        return {**batch, **{name: transformed[name].to_numpy() for name in columns}}

    def close(self) -> None:
        """Release kernel resources; safe to call repeatedly."""
        if self._closed:
            return
        self._closed = True
        with producer_scope(self._reporting_policy, _initialize=False):
            self._kernel.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _build_input_tensor(
    batch: dict[str, np.ndarray],
    *,
    columns: tuple[str, ...],
    dtype: str | None,
    single_column_mode: Literal["vector", "scalar"],
    null_policy: str,
    nan_policy: str,
) -> np.ndarray:
    _validate_columns(
        batch,
        columns=columns,
        null_policy=null_policy,
        nan_policy=nan_policy,
    )

    arrays = [np.asarray(batch[column]) for column in columns]
    if single_column_mode == "scalar":
        if len(arrays) != 1 or arrays[0].ndim != 1:
            raise ValueError(
                "scalar single-column input must be a one-dimensional batch column"
            )
        tensor = arrays[0]
    elif len(arrays) == 1 and arrays[0].ndim > 1:
        tensor = arrays[0]
    else:
        tensor = np.column_stack(arrays)
    if dtype is not None:
        target_dtype = np.dtype(dtype)
        if target_dtype.kind not in {"f", "c"} and _contains_non_finite(tensor):
            raise ValueError(
                "Non-finite floating-point values cannot be safely converted to "
                f"integer dtype {target_dtype.name!r}"
            )
        tensor = tensor.astype(target_dtype, copy=False)
    if nan_policy == "error" and _contains_nan(tensor):
        raise ValueError(
            "NaN values are not allowed by nan_policy='error'; use "
            "nan_policy='allow' only when the model defines missing-value semantics"
        )
    return np.asarray(tensor)


def _tensor_row_count(tensors: dict[str, np.ndarray], *, kind: str) -> int:
    row_count: int | None = None
    for name, tensor in tensors.items():
        if tensor.ndim == 0:
            raise ValueError(f"Model {kind} {name!r} must include a batch dimension")
        if row_count is None:
            row_count = int(tensor.shape[0])
        elif tensor.shape[0] != row_count:
            raise ValueError(
                f"Model {kind} tensors disagree on batch row count: "
                f"expected {row_count}, got {tensor.shape[0]} for {name!r}"
            )
    if row_count is None:  # InputBindingSpec requires at least one tensor.
        raise ValueError(f"Model {kind} tensors must not be empty")
    return row_count


def _validate_columns(
    batch: dict[str, np.ndarray],
    *,
    columns: tuple[str, ...],
    null_policy: str,
    nan_policy: str,
) -> None:
    missing = [column for column in columns if column not in batch]
    if missing:
        raise KeyError(
            f"Batch is missing input columns {missing}; available: {sorted(batch)}"
        )
    if null_policy == "error":
        null_columns = [column for column in columns if _contains_null(batch[column])]
        if null_columns:
            raise ValueError(f"NULL values are not allowed in columns {null_columns}")
    if nan_policy == "error":
        nan_columns = [
            column for column in columns if _contains_nan(np.asarray(batch[column]))
        ]
        if nan_columns:
            raise ValueError(
                f"NaN values are not allowed in columns {nan_columns} by "
                "nan_policy='error'; use "
                "nan_policy='allow' only when the model defines missing-value semantics"
            )


def _contains_null(value: np.ndarray) -> bool:
    if np.ma.isMaskedArray(value) and bool(np.any(np.ma.getmaskarray(value))):
        return True
    array = np.asarray(value)
    if array.dtype.kind != "O":
        return False
    return any(value is None for value in array.ravel())


def _contains_nan(array: np.ndarray) -> bool:
    if array.dtype.kind in {"f", "c"}:
        return bool(np.any(np.isnan(array)))
    if array.dtype.kind != "O":
        return False
    return any(
        isinstance(value, (float, np.floating)) and bool(np.isnan(value))
        for value in array.ravel()
    )


def _contains_non_finite(array: np.ndarray) -> bool:
    if array.dtype.kind in {"f", "c"}:
        return bool(np.any(~np.isfinite(array)))
    if array.dtype.kind != "O":
        return False
    return any(
        isinstance(value, (float, np.floating, complex, np.complexfloating))
        and not bool(np.isfinite(value))
        for value in array.ravel()
    )


__all__ = [
    "KernelBatchPredictor",
    "ModelKernelProvider",
    "PredictionKernel",
    "PredictionKernelFactory",
]
