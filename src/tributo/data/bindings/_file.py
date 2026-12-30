"""Shared Ray Data file-reader orchestration for Parquet, CSV, and HDFS."""

from __future__ import annotations

import importlib.metadata
from typing import Any, ClassVar, cast

import pyarrow.fs as pafs

from tributo._common.cpu_io import current_cpu_io, io_remote_args
from tributo._common.ray_options import native_options
from tributo.data._s3 import to_pyarrow_s3_kwargs
from tributo.data.bindings._shared import (
    _RayReadPlan,
    prepare_ray_transforms,
    ray_file_options,
    require_file_scan,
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
from tributo.data.scan_plan import FileScan
from tributo.exceptions import JobConfigurationError


class RayFileBinding:
    """Keep common file orchestration while Ray owns the native reader."""

    supports_ray_options = True
    connector_id: ClassVar[str]
    reader_api: ClassVar[str]
    native_plan_type: ClassVar[type[Any]]
    filesystem_ids: ClassVar[frozenset[str]] = frozenset({"local", "file", "s3"})
    plan_includes_transport: ClassVar[bool] = True
    split_detail: ClassVar[str] = "physical blocks are delegated to Ray Data"
    supports_cpu_io: ClassVar[bool] = True

    def compile(self, request: BindingCompileRequest) -> BindingCompilation:
        with binding_stage("validate_capabilities"):
            plan = self.validate_capabilities(request)
        with binding_stage("classify_transforms"):
            decisions = self.classify_transforms(request)
        with binding_stage("build_native_plan"):
            native_plan = self._build(request, plan)
        with binding_stage("wrap_handle"):
            return self._wrap(native_plan, decisions)

    def validate_capabilities(self, request: BindingCompileRequest) -> FileScan:
        return require_file_scan(
            request.plan,
            connector_id=self.connector_id,
            filesystem_ids=self.filesystem_ids,
        )

    def classify_transforms(
        self, request: BindingCompileRequest
    ) -> tuple[TransformDecision, ...]:
        return residual_decisions(request.transforms)

    def _read_target(
        self, request: BindingCompileRequest, plan: FileScan
    ) -> tuple[str, dict[str, Any]]:
        options = ray_file_options(plan, request.read_options)
        path = plan.uri
        if plan.filesystem_id == "s3":
            profile = runtime_s3_profile(request.runtime_options)
            options["filesystem"] = pafs.S3FileSystem(**to_pyarrow_s3_kwargs(profile))
            path = path.removeprefix("s3://")
        return path, options

    def _build(self, request: BindingCompileRequest, plan: FileScan) -> _RayReadPlan:
        return self.build_native_plan(request, plan)

    def build_native_plan(
        self, request: BindingCompileRequest, plan: FileScan
    ) -> _RayReadPlan:
        import ray.data

        path, options = self._read_target(request, plan)
        reader = (
            ray.data.read_parquet
            if self.connector_id == "parquet"
            else ray.data.read_csv
        )
        policy = current_cpu_io()
        options = native_options(
            self.reader_api,
            request.ray_options,
            options,
            objects=request.runtime_context.ray_objects,
            owned=("paths", "filesystem", "catalog", "columns"),
            io="reader",
        )
        if self.connector_id == "parquet" and "merge_schema" in options:
            import inspect

            if type(options["merge_schema"]) is not bool:
                raise BindingStageError.framework_diagnostic(
                    "build_native_plan",
                    error_type=JobConfigurationError,
                    diagnostic_code="invalid_merge_schema",
                    diagnostic="ray_options.merge_schema requires a boolean",
                )
            if "merge_schema" not in inspect.signature(reader).parameters:
                raise BindingStageError.framework_diagnostic(
                    "build_native_plan",
                    error_type=JobConfigurationError,
                    diagnostic_code="invalid_merge_schema",
                    diagnostic="ray_options.merge_schema requires Ray 2.61.0 or later",
                )
            if options["merge_schema"] and (
                policy is not None
                or not ray.data.DataContext.get_current().use_datasource_v2
                or options.get("schema") is not None
            ):
                raise BindingStageError.framework_diagnostic(
                    "build_native_plan",
                    error_type=JobConfigurationError,
                    diagnostic_code="invalid_merge_schema",
                    diagnostic="merge_schema requires V2 without CPU I/O or an explicit schema",
                )
        if policy is None:
            dataset = reader(path, **options)
            schema, transforms = prepare_ray_transforms(dataset, request.transforms)
        else:
            # In Ray 2.59, the V2 ListFiles operator has no per-read label
            # parameter. Use the native V1 reader in this isolated plan task.
            # Remove the override once V2 passes the isolation test with both
            # file listing and scan tasks constrained to the CPU pool.
            context = ray.data.DataContext.get_current()
            previous_v2 = context.use_datasource_v2
            previous_labels = context.execution_options.label_selector
            try:
                context.use_datasource_v2 = False
                context.execution_options.label_selector = io_remote_args(
                    policy, {"label_selector": previous_labels}
                )["label_selector"]
                dataset = reader(path, **options)
                schema, transforms = prepare_ray_transforms(dataset, request.transforms)
            finally:
                context.use_datasource_v2 = previous_v2
                context.execution_options.label_selector = previous_labels
            # Computation appended by the caller keeps its own scheduler options.
            dataset.context.execution_options.label_selector = previous_labels
        if self.plan_includes_transport:
            return cast(
                _RayReadPlan,
                self.native_plan_type(dataset, schema, transforms, plan.filesystem_id),
            )
        return cast(_RayReadPlan, self.native_plan_type(dataset, schema, transforms))

    def _wrap(
        self, native_plan: _RayReadPlan, decisions: tuple[TransformDecision, ...]
    ) -> BindingCompilation:
        return self.wrap_handle(native_plan, decisions)

    def wrap_handle(
        self, native_plan: _RayReadPlan, decisions: tuple[TransformDecision, ...]
    ) -> BindingCompilation:
        return wrap_ray_handle(
            native_plan,
            decisions,
            reader_api=self.reader_api,
            transport_id=getattr(native_plan, "transport_id", "hdfs"),
            distribution_version=importlib.metadata.version,
            split_detail=self.split_detail,
        )
