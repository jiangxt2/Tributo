"""Gateway-backed input fixtures shared by algorithm bridge tests."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from tests.support.runtime_versions import RAY_VERSION
from tributo.data import (
    IngestionDescriptor,
    IngestionOpenResult,
    IngestionPlanReceipt,
    IngestionRequest,
    ParquetSourceConfig,
    RayDataHandle,
)
from tributo.data.scan_plan import ScanKind
from tributo.integrations.algorithm_inputs import IngestionInputInvocation


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass
class StubRayDataset:
    columns: Mapping[str, Sequence[object]]
    selected: tuple[str, ...] = ()
    row_limit: int | None = None
    streaming_split_calls: list[tuple[int, bool]] = field(default_factory=list)
    count_calls: int = 0
    materialize_calls: int = 0
    split_calls: list[tuple[int, bool]] = field(default_factory=list)
    index_split_calls: list[list[int]] = field(default_factory=list)

    def count(self) -> int:
        self.count_calls += 1
        return len(next(iter(self.columns.values())))

    def select_columns(self, columns: list[str]) -> StubRayDataset:
        missing = sorted(set(columns) - set(self.columns))
        if missing:
            raise ValueError(f"missing columns: {missing}")
        self.selected = tuple(columns)
        return self

    def materialize(self) -> StubRayDataset:
        self.materialize_calls += 1
        return self

    def limit(self, count: int) -> StubRayDataset:
        self.row_limit = count
        return self

    def iter_batches(
        self, *, batch_format: str, prefetch_batches: int = 1
    ) -> Iterable[dict[str, list[object]]]:
        del prefetch_batches
        if batch_format != "numpy":
            raise ValueError("test fixture requires numpy batches")
        yield {
            name: list(self.columns[name][: self.row_limit]) for name in self.selected
        }

    def streaming_split(
        self,
        split_count: int,
        *,
        equal: bool,
    ) -> tuple[StubRayDataset, ...]:
        """Mirror Ray Data's public contiguous streaming split for bridge tests."""
        self.streaming_split_calls.append((split_count, equal))
        return self._default_split(split_count)

    def split(self, split_count: int, *, equal: bool) -> tuple[StubRayDataset, ...]:
        self.split_calls.append((split_count, equal))
        return self._default_split(split_count)

    def _default_split(self, split_count: int) -> tuple[StubRayDataset, ...]:
        row_count = len(next(iter(self.columns.values())))
        return self._split_at(
            [row_count * rank // split_count for rank in range(1, split_count)]
        )

    def split_at_indices(self, indices: list[int]) -> tuple[StubRayDataset, ...]:
        self.index_split_calls.append(indices)
        return self._split_at(indices)

    def _split_at(self, indices: list[int]) -> tuple[StubRayDataset, ...]:
        boundaries = [0, *indices, len(next(iter(self.columns.values())))]
        return tuple(
            StubRayDataset(
                {name: values[start:stop] for name, values in self.columns.items()},
                selected=tuple(self.columns),
            )
            for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)
        )


@dataclass
class StubIngestionGateway:
    """Return typed handles while preserving the real Gateway contracts."""

    columns: Mapping[str, Sequence[object]]
    lifecycle_events: list[str] = field(default_factory=list)
    describe_calls: int = 0
    open_calls: int = 0

    def describe(self, request: IngestionRequest) -> IngestionDescriptor:
        self.describe_calls += 1
        request_digest = _digest(request.model_dump_json())
        handle_kind: Literal["ray_data"] = "ray_data"
        distribution = "ray"
        return IngestionDescriptor(
            request_digest=request_digest,
            source_ref=_digest(f"source:{request_digest}"),
            dataset_ref=_digest(f"dataset:{request_digest}"),
            logical_plan_digest=_digest(f"plan:{request_digest}"),
            engine_id=request.engine,
            provider_id="tributo.parquet",
            connector_id="parquet",
            binding_id=f"tests.{distribution}.parquet",
            scan_kind=ScanKind.FILE,
            handle_kind=handle_kind,
            deferred_validations=("runtime_connectivity", "worker_versions"),
            binding_distribution=distribution,
            binding_distribution_version=RAY_VERSION,
            capability_version=1,
        )

    def open(
        self,
        request: IngestionRequest,
        runtime_context: object = None,
    ) -> IngestionOpenResult:
        del runtime_context
        self.open_calls += 1
        descriptor = self.describe(request)
        handle = RayDataHandle(StubRayDataset(self.columns))
        engine_version = RAY_VERSION
        receipt = IngestionPlanReceipt(
            request_digest=descriptor.request_digest,
            engine_id=descriptor.engine_id,
            engine_version=engine_version,
            provider_id=descriptor.provider_id,
            connector_id=descriptor.connector_id,
            binding_id=descriptor.binding_id,
            scan_kind=descriptor.scan_kind,
            logical_plan_version=1,
            logical_plan_digest=descriptor.logical_plan_digest,
            source_ref=descriptor.source_ref,
            dataset_ref=descriptor.dataset_ref,
            transform_ir_version=1,
            transform_digest=_digest("empty-transform"),
            binding_distribution=descriptor.binding_distribution,
            binding_distribution_version=descriptor.binding_distribution_version,
            reader_api=f"tests.read_{descriptor.connector_id}",
            transport_id="tests.in_process",
        )
        return IngestionOpenResult(
            handle=handle,
            receipt=receipt,
            close_callback=lambda: self.lifecycle_events.append("closed"),
            cancel_callback=lambda: self.lifecycle_events.append("cancelled"),
        )


def ingestion_invocation(
    *,
    engine: Literal["ray"] = "ray",
    credentials: bool = False,
) -> IngestionInputInvocation:
    s3 = (
        {
            "access_key_id": "fixture-access-key",
            "secret_access_key": "fixture-secret-key",
        }
        if credentials
        else None
    )
    return IngestionInputInvocation(
        IngestionRequest(
            source=ParquetSourceConfig(
                path="s3://fixture-bucket/algorithm-input.parquet",
                s3=s3,
            ),
            engine=engine,
            trace_context={"trace_id": "algorithm-input-test"},
        ),
    )


__all__ = [
    "StubIngestionGateway",
    "StubRayDataset",
    "ingestion_invocation",
]
