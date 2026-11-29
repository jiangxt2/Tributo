"""Ray Data Lance Binding using the public Lance reader."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pyarrow as pa

from tributo.data._s3 import to_lance_storage_options
from tributo.data.bindings._shared import (
    prepare_ray_transforms,
    residual_decisions,
    runtime_s3_profile,
    wrap_ray_handle,
)
from tributo.data.engine_binding import (
    BindingCompilation,
    BindingCompileRequest,
    BindingStageError,
    binding_stage,
)
from tributo.data.ingestion import TransformDecision
from tributo.data.scan_plan import (
    AsOfVersionRef,
    NumericVersionRef,
    SnapshotVersionRef,
    TableScan,
    TagVersionRef,
    UriTableRef,
)
from tributo.data.transform_compiler import CompiledPipeline
from tributo.exceptions import JobConfigurationError


@dataclass(frozen=True)
class _RayLanceNativePlan:
    dataset: Any
    input_schema: pa.Schema
    transforms: CompiledPipeline
    transport_id: str


def _require_lance(plan: Any) -> TableScan:
    if (
        not isinstance(plan, TableScan)
        or plan.connector_id != "lance"
        or not isinstance(plan.table, UriTableRef)
    ):
        raise JobConfigurationError("Lance binding requires a URI-backed TableScan")
    return plan


def _reject_lance_snapshot_ref(plan: TableScan) -> None:
    """Reject Iceberg snapshot identifiers at the Lance binding boundary."""
    if isinstance(plan.version_ref, SnapshotVersionRef):
        raise BindingStageError.framework_diagnostic(
            "validate_capabilities",
            error_type=JobConfigurationError,
            diagnostic_code="unsupported_lance_snapshot_ref",
            diagnostic=(
                "Lance bindings accept numeric versions, tags, and supported "
                "as-of timestamps; Iceberg snapshot identifiers are not Lance "
                "versions"
            ),
        )


class RayLanceBinding:
    """Compile Lance requests into native lazy Ray Data plans."""

    def compile(self, request: BindingCompileRequest) -> BindingCompilation:
        with binding_stage("validate_capabilities"):
            plan = _require_lance(request.plan)
            _reject_lance_snapshot_ref(plan)
            if isinstance(plan.version_ref, AsOfVersionRef):
                raise BindingStageError.framework_diagnostic(
                    "validate_capabilities",
                    error_type=JobConfigurationError,
                    diagnostic_code="unsupported_lance_asof",
                    diagnostic="Ray Lance binding does not support as-of versions",
                )
        with binding_stage("classify_transforms"):
            decisions = residual_decisions(request.transforms)
        with binding_stage("build_native_plan"):
            native_plan = self._build(request, plan)
        with binding_stage("wrap_handle"):
            return self._wrap(native_plan, decisions)

    @staticmethod
    def _build(request: BindingCompileRequest, plan: TableScan) -> _RayLanceNativePlan:
        import ray.data

        if not isinstance(plan.table, UriTableRef):
            raise JobConfigurationError("Lance URI table is required")
        options: dict[str, Any] = {}
        if isinstance(plan.version_ref, NumericVersionRef):
            options["version"] = plan.version_ref.version
        elif isinstance(plan.version_ref, TagVersionRef):
            options["version"] = plan.version_ref.tag
        columns = plan.options.get("columns")
        if columns:
            options["columns"] = list(columns)
        row_filter = plan.options.get("filter")
        if row_filter:
            options["filter"] = row_filter
        scanner_options = request.runtime_options.get("scanner_options")
        if scanner_options:
            if not isinstance(scanner_options, Mapping):
                raise JobConfigurationError(
                    "Lance scanner_options must be a validated mapping"
                )
            forwarded_scanner_options = dict(scanner_options)
            late_materialization = forwarded_scanner_options.get("late_materialization")
            if isinstance(late_materialization, tuple):
                forwarded_scanner_options["late_materialization"] = list(
                    late_materialization
                )
            options["scanner_options"] = forwarded_scanner_options
        if plan.table.uri.lower().startswith("s3://"):
            options["storage_options"] = to_lance_storage_options(
                runtime_s3_profile(request.runtime_options)
            )
            transport_id = "s3"
        else:
            transport_id = "local"
        if request.read_options.target_parallelism is not None:
            options["override_num_blocks"] = request.read_options.target_parallelism
        if request.read_options.concurrency is not None:
            options["concurrency"] = request.read_options.concurrency
        dataset = ray.data.read_lance(plan.table.uri, **options)
        schema, transforms = prepare_ray_transforms(dataset, request.transforms)
        return _RayLanceNativePlan(dataset, schema, transforms, transport_id)

    @staticmethod
    def _wrap(
        native_plan: _RayLanceNativePlan,
        decisions: tuple[TransformDecision, ...],
    ) -> BindingCompilation:
        return wrap_ray_handle(
            native_plan,
            decisions,
            reader_api="ray.data.read_lance",
            transport_id=native_plan.transport_id,
            distribution_version=importlib.metadata.version,
            split_detail="Lance fragments and blocks are delegated to Ray Data",
        )
