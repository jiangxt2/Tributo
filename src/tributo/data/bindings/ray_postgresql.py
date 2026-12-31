"""Ray Data PostgreSQL Binding using the public SQL reader."""

from __future__ import annotations

import importlib.metadata
from dataclasses import dataclass
from typing import Any

import pyarrow as pa

from tributo._common.ray_options import native_options
from tributo.data.bindings._postgresql import (
    PsycopgConnectionFactory,
    compile_table_query,
)
from tributo.data.bindings._shared import (
    prepare_ray_transforms,
    residual_decisions,
    wrap_ray_handle,
)
from tributo.data.bindings._sql_shared import require_sql_table, resolve_sql_target
from tributo.data.engine_binding import (
    BindingCompilation,
    BindingCompileRequest,
    BindingStageError,
    binding_stage,
)
from tributo.data.ingestion import TransformDecision
from tributo.data.scan_plan import SqlScan, SqlShardMode
from tributo.data.transform_compiler import CompiledPipeline
from tributo.exceptions import JobConfigurationError


@dataclass(frozen=True)
class _RayPostgreSqlNativePlan:
    dataset: Any
    input_schema: pa.Schema
    transforms: CompiledPipeline


class RayPostgreSqlBinding:
    """Compile structured PostgreSQL reads into native Ray Data plans."""

    supports_cpu_io = True
    supports_ray_options = True

    def compile(self, request: BindingCompileRequest) -> BindingCompilation:
        with binding_stage("validate_capabilities"):
            plan = require_sql_table(request.plan, "postgresql")
            if plan.sharding.mode is not SqlShardMode.SINGLE:
                raise BindingStageError.framework_diagnostic(
                    "validate_capabilities",
                    error_type=JobConfigurationError,
                    diagnostic_code="unsupported_postgresql_parallel_read",
                    diagnostic=(
                        "Ray Data PostgreSQL binding cannot honor automatic or "
                        "parallel shard requirements; use a single read"
                    ),
                )
        with binding_stage("classify_transforms"):
            decisions = residual_decisions(request.transforms)
        with binding_stage("build_native_plan"):
            native_plan = self._build(request, plan)
        with binding_stage("wrap_handle"):
            return self._wrap(native_plan, decisions)

    @staticmethod
    def _build(
        request: BindingCompileRequest, plan: SqlScan
    ) -> _RayPostgreSqlNativePlan:
        import ray.data

        target = resolve_sql_target(plan, request.runtime_options)
        options: dict[str, Any] = {}
        if request.read_options.concurrency is not None:
            options["concurrency"] = request.read_options.concurrency
        dataset = ray.data.read_sql(
            compile_table_query(plan),
            PsycopgConnectionFactory(target),
            **native_options(
                "read_sql",
                request.ray_options,
                options,
                objects=request.runtime_context.ray_objects,
                owned=("sql", "connection_factory", "sql_params"),
                io="reader",
            ),
        )
        schema, transforms = prepare_ray_transforms(dataset, request.transforms)
        return _RayPostgreSqlNativePlan(dataset, schema, transforms)

    @staticmethod
    def _wrap(
        native_plan: _RayPostgreSqlNativePlan,
        decisions: tuple[TransformDecision, ...],
    ) -> BindingCompilation:
        return wrap_ray_handle(
            native_plan,
            decisions,
            reader_api="ray.data.read_sql",
            transport_id="postgresql_dbapi",
            distribution_version=importlib.metadata.version,
            split_count=1,
            split_detail="PostgreSQL batches are delegated to Ray Data",
            diagnostics=("database metadata I/O was used for schema inference",),
        )
