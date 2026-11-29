"""Ray Data CSV Binding using the public reader API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pyarrow as pa

from tributo.data.bindings._file import RayFileBinding
from tributo.data.bindings._file import importlib as importlib
from tributo.data.transform_compiler import CompiledPipeline


@dataclass(frozen=True)
class _RayCsvNativePlan:
    dataset: Any
    input_schema: pa.Schema
    transforms: CompiledPipeline
    transport_id: str


class RayCsvBinding(RayFileBinding):
    """Compile CSV requests into native Ray Data plans."""

    connector_id = "csv"
    reader_api = "ray.data.read_csv"
    native_plan_type = _RayCsvNativePlan
