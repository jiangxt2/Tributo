"""Source Bindings delegate scans to public engine or connector APIs."""

from __future__ import annotations

import sys
from datetime import datetime
from decimal import Decimal
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import pyarrow as pa
import pytest
from fsspec.implementations.webhdfs import WebHDFS as RealWebHDFS

from tests.support.runtime_versions import RAY_VERSION
from tributo.data._clickhouse_query import query_params_digest
from tributo.data.bindings._postgresql import compile_table_query
from tributo.data.bindings._sql_shared import resolve_sql_connection, resolve_sql_target
from tributo.data.bindings.ray_clickhouse import RayClickHouseBinding
from tributo.data.bindings.ray_csv import RayCsvBinding
from tributo.data.bindings.ray_doris import RayDorisBinding
from tributo.data.bindings.ray_hdfs import (
    RayHdfsCsvBinding,
    RayHdfsParquetBinding,
)
from tributo.data.bindings.ray_iceberg import RayIcebergBinding
from tributo.data.bindings.ray_postgresql import RayPostgreSqlBinding
from tributo.data.engine_binding import (
    BindingCompileRequest,
    BindingStageError,
    EngineBinding,
)
from tributo.data.ingestion import (
    IngestionRuntimeContext,
    RayDataHandle,
    ReadOptions,
)
from tributo.data.provider_builtins import ClickHouseProvider
from tributo.data.refs import digest
from tributo.data.scan_plan import (
    CatalogTableRef,
    FileScan,
    ParameterizedQuery,
    SqlScan,
    SqlShardMode,
    SqlShardRequirement,
    SqlTableRead,
    TableScan,
)
from tributo.data.source_config import SqlPartitioning, SqlSourceConfig
from tributo.data.transform_ir import TransformPipeline
from tributo.exceptions import JobConfigurationError

_SCHEMA = pa.schema([("id", pa.int64())])


class _RayDataset:
    def schema(self, fetch_if_missing: bool = True) -> pa.Schema:
        del fetch_if_missing
        return _SCHEMA


def _request(
    plan: FileScan | TableScan | SqlScan,
    *,
    runtime_options: dict[str, Any] | None = None,
    read_options: ReadOptions | None = None,
) -> BindingCompileRequest:
    return BindingCompileRequest(
        plan=plan,
        runtime_options=runtime_options or {},
        transforms=TransformPipeline(),
        read_options=read_options or ReadOptions(),
        source_ref="0" * 64,
        runtime_context=IngestionRuntimeContext(),
    )


@pytest.mark.parametrize(
    ("binding", "engine_version", "handle_type"),
    [
        (RayCsvBinding(), RAY_VERSION, RayDataHandle),
    ],
)
def test_csv_bindings_use_public_engine_readers(
    monkeypatch: pytest.MonkeyPatch,
    binding: EngineBinding,
    engine_version: str,
    handle_type: type[RayDataHandle],
) -> None:
    ray_calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        "ray.data.read_csv",
        lambda path, **kwargs: ray_calls.append((path, kwargs)) or _RayDataset(),
    )
    monkeypatch.setattr(
        f"{type(binding).__module__}.importlib.metadata.version",
        lambda name: engine_version,
    )
    plan = FileScan(
        provider_id="tributo.csv",
        connector_id="csv",
        uri="/data/input.csv",
        filesystem_id="local",
        options={"columns": ["id"]},
    )

    result = binding.compile(_request(plan))

    assert isinstance(result.handle, handle_type)
    assert result.reader_api == "ray.data.read_csv"
    assert len(ray_calls) == 1


@pytest.mark.parametrize(
    ("binding", "connector_id", "reader_name"),
    [
        (RayHdfsParquetBinding(), "parquet", "read_parquet"),
        (RayHdfsCsvBinding(), "csv", "read_csv"),
    ],
)
def test_hdfs_bindings_use_pyarrow_filesystem_and_ray_reader(
    monkeypatch: pytest.MonkeyPatch,
    binding: EngineBinding,
    connector_id: str,
    reader_name: str,
) -> None:
    filesystem = object()
    calls: list[tuple[str, dict[str, Any]]] = []

    class _HadoopFileSystem:
        @staticmethod
        def from_uri(uri: str) -> tuple[object, str]:
            return filesystem, "/warehouse/input"

    monkeypatch.setattr(
        "tributo.data.bindings.ray_hdfs.pafs.HadoopFileSystem",
        _HadoopFileSystem,
    )
    monkeypatch.setattr(
        f"ray.data.{reader_name}",
        lambda path, **kwargs: calls.append((path, kwargs)) or _RayDataset(),
    )
    monkeypatch.setattr(
        "tributo.data.bindings.ray_hdfs.importlib.metadata.version",
        lambda name: RAY_VERSION,
    )
    plan = FileScan(
        provider_id=f"tributo.{connector_id}",
        connector_id=connector_id,
        uri=f"hdfs://namenode/warehouse/input.{connector_id}",
        filesystem_id="hdfs",
        options={"columns": ["id"]},
    )

    result = binding.compile(
        _request(plan, read_options=ReadOptions(target_parallelism=4))
    )

    assert isinstance(result.handle, RayDataHandle)
    assert calls[0][0] == "/warehouse/input"
    assert calls[0][1]["filesystem"] is filesystem
    assert calls[0][1]["override_num_blocks"] == 4
    assert result.transport_id == "hdfs"


def test_hdfs_parquet_falls_back_only_for_missing_native_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class _HadoopFileSystem:
        @staticmethod
        def from_uri(uri: str) -> tuple[object, str]:
            del uri
            raise OSError("Unable to load libhdfs")

    class _WebHDFS(RealWebHDFS):
        def __init__(self, host: str, **kwargs: Any) -> None:
            del host
            calls.append(kwargs)
            super().__init__("namenode", **kwargs)

    monkeypatch.setattr(
        "tributo.data.bindings.ray_hdfs.pafs.HadoopFileSystem",
        _HadoopFileSystem,
    )
    monkeypatch.setattr(
        "fsspec.implementations.webhdfs.WebHDFS",
        _WebHDFS,
    )
    monkeypatch.setenv("TRIBUTO_HDFS_DATA_PROXY_HOST", "hdfs")
    monkeypatch.setenv("TRIBUTO_HDFS_WEB_PORT", "9870")
    monkeypatch.setattr(
        "ray.data.read_parquet",
        lambda path, **kwargs: _RayDataset(),
    )
    monkeypatch.setattr(
        "tributo.data.bindings.ray_hdfs.importlib.metadata.version",
        lambda name: RAY_VERSION,
    )

    result = RayHdfsParquetBinding().compile(
        _request(
            FileScan(
                provider_id="tributo.parquet",
                connector_id="parquet",
                uri="hdfs://namenode/warehouse/input.parquet",
                filesystem_id="hdfs",
                options={"columns": ["id"]},
            )
        )
    )

    assert isinstance(result.handle, RayDataHandle)
    assert calls[0]["user"] is None
    assert calls[0]["data_proxy"]("http://datanode:9864/x") == ("http://hdfs:9864/x")


def test_hdfs_parquet_preserves_non_loader_oserror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _HadoopFileSystem:
        @staticmethod
        def from_uri(uri: str) -> tuple[object, str]:
            del uri
            raise OSError("connection refused")

    monkeypatch.setattr(
        "tributo.data.bindings.ray_hdfs.pafs.HadoopFileSystem",
        _HadoopFileSystem,
    )

    with pytest.raises(OSError, match="connection refused"):
        RayHdfsParquetBinding()._filesystem("hdfs://namenode/warehouse/input.parquet")


def test_hdfs_parquet_preserves_loader_oserror_without_webhdfs_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _HadoopFileSystem:
        @staticmethod
        def from_uri(uri: str) -> tuple[object, str]:
            del uri
            raise OSError("Unable to load libhdfs")

    monkeypatch.setattr(
        "tributo.data.bindings.ray_hdfs.pafs.HadoopFileSystem",
        _HadoopFileSystem,
    )
    monkeypatch.delenv("TRIBUTO_HDFS_WEB_PORT", raising=False)

    with pytest.raises(OSError, match="Unable to load libhdfs"):
        RayHdfsParquetBinding()._filesystem("hdfs://namenode/warehouse/input.parquet")


def _iceberg_plan() -> TableScan:
    return TableScan(
        provider_id="tributo.iceberg",
        connector_id="iceberg",
        table=CatalogTableRef(
            catalog_id="prod", namespace=("analytics",), table="events"
        ),
        options={"selected_fields": ["id"]},
    )


def test_ray_iceberg_binding_delegates_catalog_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "ray.data.read_iceberg",
        lambda **kwargs: calls.append(kwargs) or _RayDataset(),
    )
    monkeypatch.setattr(
        "tributo.data.bindings.ray_iceberg.importlib.metadata.version",
        lambda name: RAY_VERSION,
    )

    result = RayIcebergBinding().compile(
        _request(
            _iceberg_plan(),
            runtime_options={
                "catalog_name": "prod",
                "catalog_properties": {"type": "rest", "uri": "http://catalog"},
            },
        )
    )

    assert isinstance(result.handle, RayDataHandle)
    assert calls[0]["table_identifier"] == "analytics.events"
    assert calls[0]["selected_fields"] == ("id",)
    assert calls[0]["catalog_kwargs"]["name"] == "prod"
    assert result.reader_api == "ray.data.read_iceberg"


def test_sql_binding_port_error_is_structured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRIBUTO_POSTGRESQL_PORT", "not-a-port")
    plan = SqlScan(
        provider_id="tributo.postgresql",
        connector_id="postgresql",
        target=SqlTableRead(schema="public", table="events"),
    )

    with pytest.raises(JobConfigurationError, match="port must be an integer"):
        resolve_sql_target(plan, {"host": "postgres", "database": "analytics"})


def _sql_plan(connector_id: str) -> SqlScan:
    return SqlScan(
        provider_id=f"tributo.{connector_id}",
        connector_id=connector_id,
        target=SqlTableRead(schema="analytics", table="events", projection=("id",)),
        sharding=SqlShardRequirement(
            mode=SqlShardMode.PARALLEL,
            columns=("id",),
            target_partitions=6,
        ),
    )


def _auto_sql_plan(connector_id: str) -> SqlScan:
    return SqlScan(
        provider_id=f"tributo.{connector_id}",
        connector_id=connector_id,
        target=SqlTableRead(schema="analytics", table="events", projection=("id",)),
        sharding=SqlShardRequirement(
            mode=SqlShardMode.AUTO,
            target_partitions=6,
        ),
    )


def test_ray_doris_binding_delegates_to_external_connector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    module = ModuleType("ray_doris")
    module.read_doris = lambda **kwargs: calls.append(kwargs) or _RayDataset()
    monkeypatch.setitem(sys.modules, "ray_doris", module)
    monkeypatch.setattr(
        "tributo.data.bindings.ray_doris.importlib.metadata.version",
        lambda name: RAY_VERSION,
    )

    result = RayDorisBinding().compile(
        _request(
            _sql_plan("doris"),
            runtime_options={
                "host": "doris.example",
                "port": 9030,
                "database": "analytics",
                "user": "reader",
                "password": "secret",
                "protocol": "mysql",
                "tablet_size": 128,
                "on_query_plan_error": "error",
                "ray_remote_args": {
                    "num_cpus": 1.5,
                    "scheduling_strategy": "SPREAD",
                    "max_retries": 3,
                },
            },
            read_options=ReadOptions(target_parallelism=2, batch_size=128),
        )
    )

    assert isinstance(result.handle, RayDataHandle)
    assert calls[0]["table"] == "analytics.events"
    assert calls[0]["override_num_blocks"] == 6
    assert calls[0]["batch_size"] == 128
    assert calls[0]["tablet_size"] == 128
    assert calls[0]["on_query_plan_error"] == "error"
    assert calls[0]["ray_remote_args"] == {
        "num_cpus": 1.5,
        "scheduling_strategy": "SPREAD",
        "max_retries": 3,
    }
    assert result.reader_api == "ray_doris.read_doris"
    assert result.transport_id == "mysql"


def test_ray_doris_query_uses_single_reader_and_residual_transforms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tributo.data.transform_ir import FilterEq

    calls: list[dict[str, Any]] = []
    schema_fetches: list[bool] = []

    class QueryDataset(_RayDataset):
        def schema(self, fetch_if_missing: bool = True) -> pa.Schema:
            schema_fetches.append(fetch_if_missing)
            return _SCHEMA

    module = ModuleType("ray_doris")
    module.read_doris = lambda **kwargs: calls.append(kwargs) or QueryDataset()
    monkeypatch.setitem(sys.modules, "ray_doris", module)
    monkeypatch.setattr(
        "tributo.data.bindings.ray_doris.importlib.metadata.version",
        lambda name: RAY_VERSION,
    )
    applied: list[set[int]] = []
    monkeypatch.setattr(
        "tributo.data.bindings.ray_doris.apply_pipeline_to_ray_ds",
        lambda compiled, dataset, *, ordinals: applied.append(ordinals) or dataset,
    )
    query = "SELECT id FROM analytics.events"
    plan = SqlScan(
        provider_id="tributo.doris",
        connector_id="doris",
        target=ParameterizedQuery(digest(query)),
    )
    request = _request(plan, runtime_options={"database": "analytics", "sql": query})
    request = BindingCompileRequest(
        plan=request.plan,
        runtime_options=request.runtime_options,
        transforms=TransformPipeline(steps=(FilterEq(column="id", value=7),)),
        read_options=request.read_options,
        source_ref=request.source_ref,
        runtime_context=request.runtime_context,
    )
    result = RayDorisBinding().compile(request)
    assert len(calls) == 1
    assert calls[0]["query"] == query
    assert "table" not in calls[0] and "filter" not in calls[0]
    assert schema_fetches == [True]
    assert applied == [{0}]
    assert result.transform_decisions[0].residual_required


def test_ray_doris_query_does_not_require_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRIBUTO_DORIS_DB", raising=False)
    calls: list[dict[str, Any]] = []
    module = ModuleType("ray_doris")
    module.read_doris = lambda **kwargs: calls.append(kwargs) or _RayDataset()
    monkeypatch.setitem(sys.modules, "ray_doris", module)
    monkeypatch.setattr(
        "tributo.data.bindings.ray_doris.importlib.metadata.version",
        lambda name: RAY_VERSION,
    )
    query = "SELECT 1 AS id"
    plan = SqlScan(
        provider_id="tributo.doris",
        connector_id="doris",
        target=ParameterizedQuery(digest(query)),
    )
    RayDorisBinding().compile(_request(plan, runtime_options={"sql": query}))
    assert calls[0]["query"] == query
    assert "database" not in calls[0]


def test_ray_doris_table_still_requires_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRIBUTO_DORIS_DB", raising=False)
    plan = SqlScan(
        provider_id="tributo.doris",
        connector_id="doris",
        target=SqlTableRead(table="events"),
    )
    with pytest.raises(BindingStageError, match="invalid_configuration"):
        RayDorisBinding().compile(_request(plan))


@pytest.mark.parametrize(
    ("runtime", "read_options"),
    [
        pytest.param({"sql": "SELECT 2"}, ReadOptions(), id="query-mismatch"),
        pytest.param({"protocol": "flight"}, ReadOptions(), id="flight"),
        pytest.param({"params": {"id": 1}}, ReadOptions(), id="parameters"),
        pytest.param({"tablet_size": 2}, ReadOptions(), id="tablet-size"),
        pytest.param({"on_query_plan_error": "error"}, ReadOptions(), id="policy"),
        pytest.param({"http_port": 8031}, ReadOptions(), id="http-port"),
        pytest.param({}, ReadOptions(target_parallelism=2), id="parallelism"),
    ],
)
def test_ray_doris_query_rejects_incompatible_options(
    runtime: dict[str, Any], read_options: ReadOptions
) -> None:
    query = "SELECT 1 AS id"
    plan = SqlScan(
        provider_id="tributo.doris",
        connector_id="doris",
        target=ParameterizedQuery(digest(query)),
    )
    runtime = {"database": "analytics", "sql": query, **runtime}
    with pytest.raises(BindingStageError, match="invalid_configuration"):
        RayDorisBinding().compile(
            _request(plan, runtime_options=runtime, read_options=read_options)
        )


def test_doris_query_schema_error_does_not_expose_sql(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query = "SELECT private_data FROM analytics.events"

    class FailingDataset:
        def schema(self, fetch_if_missing: bool = True) -> pa.Schema:
            raise RuntimeError(query)

    module = ModuleType("ray_doris")
    module.read_doris = lambda **kwargs: FailingDataset()
    monkeypatch.setitem(sys.modules, "ray_doris", module)
    plan = SqlScan(
        provider_id="tributo.doris",
        connector_id="doris",
        target=ParameterizedQuery(digest(query)),
    )
    with pytest.raises(BindingStageError) as exc_info:
        RayDorisBinding().compile(
            _request(plan, runtime_options={"database": "analytics", "sql": query})
        )
    assert query not in str(exc_info.value)
    assert exc_info.value.stage == "read_schema"


@pytest.mark.parametrize(
    ("diagnostic_code", "mysql_error_code", "expected_code", "expected_number"),
    [
        ("mysql_describe_failed", 1146, "mysql_describe_failed", 1146),
        ("password=secret", True, None, None),
    ],
    ids=["future-diagnostics", "reject-unsafe-fields"],
)
def test_doris_binding_accepts_new_connector_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    diagnostic_code: str,
    mysql_error_code: int | bool,
    expected_code: str | None,
    expected_number: int | None,
) -> None:
    class FutureDorisError(RuntimeError):
        pass

    FutureDorisError.__module__ = "ray_doris.errors"
    error = FutureDorisError("password=secret")
    vars(error).update(
        diagnostic_code=diagnostic_code, mysql_error_code=mysql_error_code
    )

    def read(**_: Any) -> Any:
        raise error

    module = ModuleType("ray_doris")
    module.read_doris = read
    monkeypatch.setitem(sys.modules, "ray_doris", module)
    with pytest.raises(BindingStageError) as captured:
        RayDorisBinding().compile(
            _request(_sql_plan("doris"), runtime_options={"database": "analytics"})
        )

    assert captured.value.stage == "read_source"
    assert captured.value.exception_type == "FutureDorisError"
    assert captured.value.source_diagnostic_code == expected_code
    assert captured.value.mysql_error_code == expected_number
    assert "secret" not in str(captured.value)
    assert captured.value.__context__ is None


def test_ray_clickhouse_binding_delegates_bounded_range_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    module = ModuleType("ray_clickhouse")
    module.read_clickhouse = lambda **kwargs: calls.append(kwargs) or _RayDataset()
    monkeypatch.setitem(sys.modules, "ray_clickhouse", module)
    monkeypatch.setattr(
        "tributo.data.bindings.ray_clickhouse.importlib.metadata.version",
        lambda name: RAY_VERSION,
    )

    result = RayClickHouseBinding().compile(
        _request(
            _sql_plan("clickhouse"),
            runtime_options={
                "host": "clickhouse.example",
                "port": 8123,
                "database": "analytics",
                "user": "reader",
                "password": "secret",
            },
            read_options=ReadOptions(
                batch_size=128,
                target_split_size_bytes=4096,
                concurrency=2,
            ),
        )
    )

    assert isinstance(result.handle, RayDataHandle)
    assert calls == [
        {
            "host": "clickhouse.example",
            "port": 8123,
            "database": "analytics",
            "table": "events",
            "username": "reader",
            "password": "secret",
            "columns": ("id",),
            "split": "range",
            "range_column": "id",
            "batch_rows": 128,
            "batch_bytes": 4096,
            "concurrency": 2,
            "target_tasks": 6,
            "max_tasks": 6,
            "override_num_blocks": 6,
        }
    ]
    assert result.reader_api == "ray_clickhouse.read_clickhouse"
    assert result.transport_id == "clickhouse.http.arrow_stream"
    assert result.physical_splits.detail is not None
    assert "range" in result.physical_splits.detail


def test_ray_clickhouse_query_delegates_parameters_and_keeps_transforms_residual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tributo.data.transform_ir import FilterEq

    calls: list[dict[str, Any]] = []
    module = ModuleType("ray_clickhouse")
    module.read_clickhouse = lambda **kwargs: calls.append(kwargs) or _RayDataset()
    monkeypatch.setitem(sys.modules, "ray_clickhouse", module)
    monkeypatch.setattr(
        "tributo.data.bindings.ray_clickhouse.importlib.metadata.version",
        lambda name: RAY_VERSION,
    )
    applied: list[set[int]] = []
    monkeypatch.setattr(
        "tributo.data.bindings.ray_clickhouse.apply_pipeline_to_ray_ds",
        lambda compiled, dataset, *, ordinals: applied.append(ordinals) or dataset,
    )
    query = "SELECT id FROM events WHERE id = %(id)s"
    params = {"id": 7}
    plan = SqlScan(
        provider_id="tributo.clickhouse",
        connector_id="clickhouse",
        target=ParameterizedQuery(digest(query)),
        options={"params_digest": query_params_digest(params)},
    )
    request = _request(
        plan, runtime_options={"database": "analytics", "sql": query, "params": params}
    )
    request = BindingCompileRequest(
        plan=request.plan,
        runtime_options=request.runtime_options,
        transforms=TransformPipeline(steps=(FilterEq(column="id", value=7),)),
        read_options=request.read_options,
        source_ref=request.source_ref,
        runtime_context=request.runtime_context,
    )
    result = RayClickHouseBinding().compile(request)
    assert len(calls) == 1
    assert calls[0]["query"] == query
    assert calls[0]["query_parameters"] == params
    assert calls[0]["split"] == "single"
    assert "table" not in calls[0] and "columns" not in calls[0]
    assert applied == [{0}]
    assert result.transform_decisions[0].residual_required


@pytest.mark.parametrize(
    ("planned_value", "runtime_value", "runtime_query"),
    [
        pytest.param(7, 7, "SELECT 2", id="query"),
        pytest.param(7, 8, None, id="different-value"),
        pytest.param(Decimal("1.25"), "1.25", None, id="decimal-and-string"),
        pytest.param(
            datetime(2026, 1, 1, 8, 30),
            "2026-01-01T08:30:00",
            None,
            id="datetime-and-string",
        ),
    ],
)
def test_ray_clickhouse_query_rejects_runtime_plan_mismatch(
    planned_value: Any, runtime_value: Any, runtime_query: str | None
) -> None:
    query = "SELECT %(id)s AS id"
    params = {"id": planned_value}
    plan = SqlScan(
        provider_id="tributo.clickhouse",
        connector_id="clickhouse",
        target=ParameterizedQuery(digest(query)),
        options={"params_digest": query_params_digest(params)},
    )
    runtime = {
        "database": "analytics",
        "sql": runtime_query or query,
        "params": {"id": runtime_value},
    }
    with pytest.raises(BindingStageError, match="invalid_configuration"):
        RayClickHouseBinding().compile(_request(plan, runtime_options=runtime))


@pytest.mark.parametrize(
    "target",
    [
        pytest.param(
            ParameterizedQuery(digest("SELECT 1 AS id")),
            id="query",
        ),
        pytest.param(
            SqlTableRead(schema="analytics", table="events"),
            id="table",
        ),
    ],
)
def test_ray_clickhouse_single_read_rejects_parallelism_hint(
    target: ParameterizedQuery | SqlTableRead,
) -> None:
    plan = SqlScan(
        provider_id="tributo.clickhouse",
        connector_id="clickhouse",
        target=target,
    )
    with pytest.raises(BindingStageError) as exc_info:
        RayClickHouseBinding().compile(
            _request(
                plan,
                read_options=ReadOptions(target_parallelism=2),
            )
        )
    assert exc_info.value.diagnostic_code == "single_sql_read_rejects_parallelism_hint"
    diagnostic = exc_info.value.diagnostic or ""
    assert "remove target_parallelism" in diagnostic
    assert ("'auto'" in diagnostic) is isinstance(target, SqlTableRead)
    assert ("'parallel'" in diagnostic) is isinstance(target, SqlTableRead)


def test_ray_clickhouse_query_requires_a_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRIBUTO_CLICKHOUSE_DB", raising=False)
    query = "SELECT 1 AS id"
    plan = SqlScan(
        provider_id="tributo.clickhouse",
        connector_id="clickhouse",
        target=ParameterizedQuery(digest(query)),
    )
    with pytest.raises(BindingStageError, match="invalid_configuration"):
        RayClickHouseBinding().compile(_request(plan, runtime_options={"sql": query}))


def test_sql_connection_repr_hides_password() -> None:
    connection = resolve_sql_connection(
        "clickhouse", {"database": "analytics", "password": "secret-password"}
    )
    assert "secret-password" not in repr(connection)


def test_ray_clickhouse_binding_maps_auto_to_partition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    module = ModuleType("ray_clickhouse")
    module.read_clickhouse = lambda **kwargs: calls.append(kwargs) or _RayDataset()
    monkeypatch.setitem(sys.modules, "ray_clickhouse", module)
    monkeypatch.setattr(
        "tributo.data.bindings.ray_clickhouse.importlib.metadata.version",
        lambda name: RAY_VERSION,
    )

    RayClickHouseBinding().compile(
        _request(
            _auto_sql_plan("clickhouse"),
            runtime_options={
                "host": "clickhouse.example",
                "port": 8123,
                "database": "analytics",
            },
        )
    )

    assert calls[0]["split"] == "partition"
    assert calls[0]["target_tasks"] == 6
    assert calls[0]["override_num_blocks"] == 6


@pytest.fixture
def clickhouse_readers(monkeypatch: pytest.MonkeyPatch) -> tuple[MagicMock, MagicMock]:
    driver = ModuleType("clickhouse_connect")
    get_client = driver.get_client = MagicMock()
    monkeypatch.setitem(sys.modules, "clickhouse_connect", driver)
    connector = ModuleType("ray_clickhouse")
    read_clickhouse = connector.read_clickhouse = MagicMock(return_value=_RayDataset())
    monkeypatch.setitem(sys.modules, "ray_clickhouse", connector)
    monkeypatch.setattr(
        "tributo.data.bindings.ray_clickhouse.importlib.metadata.version",
        lambda name: RAY_VERSION,
    )
    return get_client, read_clickhouse


def _clickhouse_table_request(
    partitioning: SqlPartitioning | None = None,
    target_parallelism: int | None = None,
) -> BindingCompileRequest:
    provider = ClickHouseProvider()
    source = provider.normalize(
        SqlSourceConfig(
            dialect="clickhouse",
            database="analytics",
            table="events",
            partitioning=partitioning,
        )
    )
    return _request(
        provider.plan(source),
        runtime_options=dict(source.runtime_options),
        read_options=ReadOptions(target_parallelism=target_parallelism),
    )


@pytest.mark.parametrize(
    ("engine", "expected_split"),
    [
        pytest.param("View", "single", id="view"),
        pytest.param("Distributed", "single", id="distributed"),
        pytest.param("ReplicatedMergeTree", "partition", id="mergetree"),
        pytest.param("MaterializedView", "partition", id="unhandled-engine"),
    ],
)
def test_clickhouse_default_split_uses_table_engine(
    clickhouse_readers: tuple[MagicMock, MagicMock], engine: str, expected_split: str
) -> None:
    get_client, read_clickhouse = clickhouse_readers
    metadata = get_client.return_value.__enter__.return_value
    metadata.query.return_value.result_rows = [(engine,)]

    RayClickHouseBinding().compile(_clickhouse_table_request())

    metadata.query.assert_called_once_with(
        "SELECT engine FROM system.tables "
        "WHERE database = %(database)s AND name = %(table)s",
        parameters={"database": "analytics", "table": "events"},
        settings={"max_execution_time": 300},
    )
    get_client.return_value.__exit__.assert_called_once()
    assert read_clickhouse.call_count == 1
    assert read_clickhouse.call_args.kwargs["split"] == expected_split


@pytest.mark.parametrize(
    ("partitioning", "target_parallelism", "expected_split"),
    [
        pytest.param(
            SqlPartitioning(mode="auto"), None, "partition", id="explicit-auto"
        ),
        pytest.param(
            SqlPartitioning(mode="parallel", column="id"),
            None,
            "range",
            id="explicit-parallel",
        ),
        pytest.param(
            SqlPartitioning(mode="single"), None, "single", id="explicit-single"
        ),
        pytest.param(None, 2, "partition", id="parallelism-hint"),
    ],
)
def test_clickhouse_explicit_hints_skip_default_engine_lookup(
    clickhouse_readers: tuple[MagicMock, MagicMock],
    partitioning: SqlPartitioning | None,
    target_parallelism: int | None,
    expected_split: str,
) -> None:
    get_client, read_clickhouse = clickhouse_readers
    RayClickHouseBinding().compile(
        _clickhouse_table_request(partitioning, target_parallelism)
    )

    get_client.assert_not_called()
    assert read_clickhouse.call_args.kwargs["split"] == expected_split
    if target_parallelism is not None:
        assert read_clickhouse.call_args.kwargs["target_tasks"] == target_parallelism


def test_clickhouse_default_split_propagates_engine_discovery_error(
    clickhouse_readers: tuple[MagicMock, MagicMock],
) -> None:
    get_client, read_clickhouse = clickhouse_readers
    metadata = get_client.return_value.__enter__.return_value
    metadata.query.side_effect = PermissionError("private driver diagnostic")

    with pytest.raises(BindingStageError, match="build_native_plan") as exc_info:
        RayClickHouseBinding().compile(_clickhouse_table_request())

    assert exc_info.value.exception_type == "PermissionError"
    assert "private driver diagnostic" not in str(exc_info.value)
    get_client.return_value.__exit__.assert_called_once()
    read_clickhouse.assert_not_called()


def test_ray_clickhouse_range_rejects_multiple_columns() -> None:
    plan = SqlScan(
        provider_id="tributo.clickhouse",
        connector_id="clickhouse",
        target=SqlTableRead(schema="analytics", table="events"),
        sharding=SqlShardRequirement(
            mode=SqlShardMode.PARALLEL,
            columns=("id", "tenant_id"),
        ),
    )

    with pytest.raises(BindingStageError) as exc_info:
        RayClickHouseBinding().compile(_request(plan))

    assert exc_info.value.diagnostic_code == "clickhouse_range_requires_one_column"


def test_ray_clickhouse_range_rejects_percentile_bounds() -> None:
    plan = SqlScan(
        provider_id="tributo.clickhouse",
        connector_id="clickhouse",
        target=SqlTableRead(schema="analytics", table="events"),
        sharding=SqlShardRequirement(
            mode=SqlShardMode.PARALLEL,
            columns=("id",),
        ),
        options={"partition_bound_strategy": "percentile"},
    )

    with pytest.raises(BindingStageError) as exc_info:
        RayClickHouseBinding().compile(_request(plan))

    assert exc_info.value.diagnostic_code == "clickhouse_range_strategy_unsupported"


def test_ray_doris_binding_rejects_unvalidated_ray_remote_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = ModuleType("ray_doris")
    module.read_doris = lambda **kwargs: _RayDataset()
    monkeypatch.setitem(sys.modules, "ray_doris", module)
    with pytest.raises(BindingStageError, match="invalid_configuration"):
        RayDorisBinding().compile(
            _request(
                _sql_plan("doris"),
                runtime_options={
                    "host": "doris.example",
                    "port": 9030,
                    "database": "analytics",
                    "user": "reader",
                    "password": "secret",
                    "protocol": "mysql",
                    "ray_remote_args": {"resources": {"olap_worker": 1}},
                },
            )
        )


@pytest.mark.parametrize(
    ("binding", "engine_version", "handle_type"),
    [
        (RayPostgreSqlBinding(), RAY_VERSION, RayDataHandle),
    ],
)
def test_postgresql_bindings_delegate_to_public_sql_readers(
    monkeypatch: pytest.MonkeyPatch,
    binding: EngineBinding,
    engine_version: str,
    handle_type: type[RayDataHandle],
) -> None:
    ray_calls: list[tuple[str, Any, dict[str, Any]]] = []
    monkeypatch.setattr(
        "ray.data.read_sql",
        lambda query, factory, **kwargs: (
            ray_calls.append((query, factory, kwargs)) or _RayDataset()
        ),
    )
    monkeypatch.setattr(
        f"{type(binding).__module__}.importlib.metadata.version",
        lambda name: engine_version,
    )
    plan = SqlScan(
        provider_id="tributo.postgresql",
        connector_id="postgresql",
        target=SqlTableRead(
            schema="feature_store",
            table='event"facts',
            projection=("id",),
        ),
        sharding=SqlShardRequirement(),
        options={"partition_bound_strategy": "min-max"},
    )

    result = binding.compile(
        _request(
            plan,
            runtime_options={
                "host": "postgres.example",
                "port": 5432,
                "database": "analytics",
                "user": "reader",
                "password": "top-secret",
            },
        )
    )

    assert isinstance(result.handle, handle_type)
    calls = ray_calls
    assert calls[0][0] == ('SELECT "id" FROM "feature_store"."event""facts"')
    assert "top-secret" not in repr(calls[0][1])
    assert result.reader_api == "ray.data.read_sql"


def test_ray_postgresql_parallel_read_fails_closed() -> None:
    plan = SqlScan(
        provider_id="tributo.postgresql",
        connector_id="postgresql",
        target=SqlTableRead(schema="public", table="events"),
        sharding=SqlShardRequirement(
            mode=SqlShardMode.PARALLEL,
            columns=("id",),
            target_partitions=6,
        ),
    )

    with pytest.raises(BindingStageError) as exc_info:
        RayPostgreSqlBinding().compile(_request(plan))

    assert exc_info.value.diagnostic_code == "unsupported_postgresql_parallel_read"
    assert "use a single read" in str(exc_info.value)


def test_postgresql_query_compiler_rejects_raw_query_plan() -> None:
    from tributo.data.scan_plan import ParameterizedQuery

    plan = SqlScan(
        provider_id="tributo.postgresql",
        connector_id="postgresql",
        target=ParameterizedQuery(query_digest="0" * 64),
    )

    with pytest.raises(JobConfigurationError, match="structured SqlTableRead"):
        compile_table_query(plan)


def test_postgresql_database_env_is_not_confused_with_table_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRIBUTO_POSTGRESQL_DB", "warehouse")
    plan = SqlScan(
        provider_id="tributo.postgresql",
        connector_id="postgresql",
        target=SqlTableRead(schema="feature_store", table="events"),
    )

    target = resolve_sql_target(plan, {"host": "postgres.example"})

    assert target.database == "warehouse"
    assert plan.target.schema == "feature_store"
