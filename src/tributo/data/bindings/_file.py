"""Shared Ray Data file-reader orchestration for Parquet, CSV, and HDFS."""

from __future__ import annotations

import importlib.metadata
from typing import Any, ClassVar, cast

import pyarrow.fs as pafs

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
    binding_stage,
)
from tributo.data.ingestion import TransformDecision
from tributo.data.scan_plan import FileScan


class RayFileBinding:
    """Keep common file orchestration while Ray owns the native reader."""

    connector_id: ClassVar[str]
    reader_api: ClassVar[str]
    native_plan_type: ClassVar[type[Any]]
    filesystem_ids: ClassVar[frozenset[str]] = frozenset({"local", "file", "s3"})
    plan_includes_transport: ClassVar[bool] = True
    split_detail: ClassVar[str] = "physical blocks are delegated to Ray Data"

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
        dataset = reader(path, **options)
        schema, transforms = prepare_ray_transforms(dataset, request.transforms)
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
