"""Infer a complete Iceberg result schema without executing the Ray graph."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from tributo.inference.kernel import _retained_result_columns

if TYPE_CHECKING:
    import pyarrow as pa
    import ray.data

    from tributo.inference.contracts import PreparedInferencePlan


_ACTIVE_RESULT: ContextVar[
    tuple[object, ray.data.Dataset, PreparedInferencePlan] | None
]
_ACTIVE_RESULT = ContextVar("tributo_inference_result_schema", default=None)


@contextmanager
def result_schema_scope(
    predicted: object, source: ray.data.Dataset, plan: PreparedInferencePlan
) -> Iterator[None]:
    """Expose the hint to the sink only for this prediction dataset."""
    token = _ACTIVE_RESULT.set((predicted, source, plan))
    try:
        yield
    finally:
        _ACTIVE_RESULT.reset(token)


def known_result_schema(dataset: object) -> pa.Schema | None:
    """Resolve a hint on demand while preserving the existing sink protocol."""
    active = _ACTIVE_RESULT.get()
    if active is None or active[0] is not dataset:
        return None
    _, source, plan = active
    return _infer_result_schema(source, plan)


def _infer_result_schema(
    source: ray.data.Dataset, plan: PreparedInferencePlan
) -> pa.Schema | None:
    import pyarrow as pa

    signature = {field.name: field for field in plan.output_signature.output_fields}
    outputs: list[pa.Field] = []
    for binding in plan.output_binding.tensors:
        field = signature.get(binding.tensor_name)
        if field is None:
            return None
        shape = field.shape
        if len(shape) != 1 and not (
            binding.squeeze_singleton and len(shape) == 2 and shape[1] == 1
        ):
            # Ray represents unsqueezed tensors as extension arrays, not scalars.
            return None
        try:
            dtype = pa.from_numpy_dtype(binding.dtype or field.dtype)
        except (TypeError, pa.ArrowNotImplementedError):
            return None
        if not _iceberg_scalar(dtype):
            return None
        outputs.append(pa.field(binding.column, dtype))

    retained = _retained_result_columns(
        plan.input_binding, plan.output_binding, plan.preprocessing
    )
    if not retained:
        return pa.schema(outputs)
    metadata = source.schema(fetch_if_missing=False)
    input_schema = getattr(metadata, "base_schema", metadata)
    if not isinstance(input_schema, pa.Schema):
        return None

    preprocessing = plan.preprocessing
    unchecked_raw_columns = (
        set(preprocessing.raw_columns) - set(plan.input_binding.passthrough_columns)
        if preprocessing is not None and preprocessing.mode == "raw"
        else set()
    )
    retained_fields: list[pa.Field] = []
    for column in retained:
        index = input_schema.get_field_index(column)
        if index < 0:
            return None
        input_field = input_schema.field(index)
        dtype = input_field.type
        if not _iceberg_scalar(dtype) or (
            input_field.nullable
            and pa.types.is_integer(dtype)
            and (
                plan.input_binding.nan_policy == "allow"
                or column in unchecked_raw_columns
            )
        ):
            # Nullable integers can become float64 with NaN in the NumPy batch.
            return None
        retained_fields.append(pa.field(column, dtype))
    return pa.schema(retained_fields + outputs)


def _iceberg_scalar(dtype: pa.DataType) -> bool:
    import pyarrow as pa

    return (
        pa.types.is_boolean(dtype)
        or pa.types.is_signed_integer(dtype)
        or dtype in (pa.uint8(), pa.uint16(), pa.float32(), pa.float64())
        or pa.types.is_string(dtype)
        or pa.types.is_large_string(dtype)
        or pa.types.is_binary(dtype)
        or pa.types.is_large_binary(dtype)
    )
