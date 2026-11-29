"""Ray Data Parquet Binding using the public reader API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import pyarrow as pa

from tributo.data.bindings._file import RayFileBinding
from tributo.data.bindings._file import importlib as importlib
from tributo.data.bindings._file import pafs as pafs
from tributo.data.engine_binding import BindingCompileRequest
from tributo.data.scan_plan import FileScan
from tributo.data.transform_compiler import CompiledPipeline


@dataclass(frozen=True)
class _RayNativePlan:
    dataset: Any
    input_schema: pa.Schema
    transforms: CompiledPipeline
    transport_id: str


class RayParquetBinding(RayFileBinding):
    """Compile Parquet requests into native Ray Data plans."""

    connector_id = "parquet"
    reader_api = "ray.data.read_parquet"
    native_plan_type = _RayNativePlan

    def build_native_plan(
        self, request: BindingCompileRequest, plan: FileScan
    ) -> _RayNativePlan:
        """Create a lazy plan through ``ray.data.read_parquet``."""
        return cast(_RayNativePlan, super().build_native_plan(request, plan))
