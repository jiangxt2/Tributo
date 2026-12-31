"""Built-in Ray write bindings.

Each binding validates the typed handle, delegates native writes, and returns
a small credential-free receipt.
"""

from __future__ import annotations

import importlib.metadata
import os
import re
from collections.abc import Mapping
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

from tributo._common.ray_options import native_options
from tributo._common.runtime_versions import RAY_VERSION_SPEC
from tributo.data.contracts.handles import RayDataHandle
from tributo.data.contracts.modes import WriteMode
from tributo.data.writing._native import (
    create_iceberg_table,
    descriptor,
    iceberg_context,
    iceberg_create_options,
    native_path,
    ray_filesystem,
    ray_mode,
    write_receipt,
)
from tributo.data.writing.capabilities import WriteCapability
from tributo.data.writing.contracts import (
    WriteAmbiguousError,
    WriteCapabilityError,
    WriteDescriptor,
    WriteExecutionContext,
    WriteHandle,
    WriteReceipt,
)
from tributo.data.writing.targets import LogicalWritePlan


def _ray_descriptor(
    target_kind: str, binding_id: str, capabilities: WriteCapability
) -> WriteDescriptor:
    dependencies: tuple[str, ...] = (
        ("pyiceberg",)
        if target_kind == "iceberg"
        else ("ray-clickhouse",)
        if target_kind == "clickhouse"
        else ("ray-doris",)
        if target_kind == "doris"
        else ()
    )
    return descriptor(
        engine_id="tributo.ray_data",
        target_kind=target_kind,
        binding_id=binding_id,
        engine_version_spec=RAY_VERSION_SPEC,
        dependency_distributions=dependencies,
        capabilities=capabilities,
        installation_hint=(
            "Install ray-clickhouse: uv sync --locked --extra clickhouse"
            if target_kind == "clickhouse"
            else "Install ray-doris: uv sync --locked --extra mysql"
            if target_kind == "doris"
            else None
        ),
    )


_FILE_MODES = frozenset({WriteMode.APPEND, WriteMode.OVERWRITE})
_CLICKHOUSE_MODES = frozenset({WriteMode.APPEND})
_PARQUET_OPTIONS = frozenset({"compression", "min_rows_per_file"})
_ICEBERG_OPTIONS = frozenset({"create_kwargs", "snapshot_properties"})
_CLICKHOUSE_OPTIONS = frozenset(
    {
        "batch_bytes",
        "batch_rows",
        "columns",
        "concurrency",
        "connect_timeout_seconds",
        "insert_mode",
        "query_timeout_seconds",
        "secure",
    }
)
_DORIS_CONNECTION_OPTIONS = frozenset(
    {
        "mysql_port",
        "http_secure",
        "http_ca_file",
        "mysql_ca_file",
        "connect_timeout_seconds",
        "redirect_hosts",
        "redirect_ports",
        "redirect_policy",
    }
)
_DORIS_WRITE_OPTIONS = frozenset(
    {
        "operation",
        "format",
        "batch_rows",
        "batch_bytes",
        "max_filter_ratio",
        "strict_mode",
        "request_timeout_seconds",
        "load_properties",
        "concurrency",
    }
)
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class _RayFileWriteBinding:
    """Shared file write preparation; Ray owns the actual writer."""

    supports_cpu_io = True
    supports_ray_options = True
    supports_ray_objects = True
    target_kind: Literal["parquet", "csv"]
    binding_id: str
    _descriptor: WriteDescriptor

    def describe(
        self, plan: LogicalWritePlan, input_handle: WriteHandle
    ) -> WriteDescriptor:
        _require_ray(plan, input_handle, self.target_kind)
        return self._descriptor.model_copy(deep=True)

    def execute(
        self,
        plan: LogicalWritePlan,
        input_handle: WriteHandle,
        context: WriteExecutionContext,
    ) -> WriteReceipt:
        input_handle = _require_ray(plan, input_handle, self.target_kind)
        if self.target_kind == "parquet":
            kwargs: dict[str, Any] = {"mode": ray_mode(plan.mode)}
            if "compression" in plan.options:
                kwargs["compression"] = str(plan.options["compression"])
            min_rows = plan.options.get("min_rows_per_file")
            if min_rows is not None:
                kwargs["min_rows_per_file"] = int(min_rows)
        else:
            kwargs = {"mode": ray_mode(plan.mode)}
        filesystem = ray_filesystem(
            context.runtime_options,
            required=plan.target.lower().startswith("s3://"),
        )
        if filesystem is not None:
            kwargs["filesystem"] = filesystem
        writer = (
            input_handle.dataset.write_parquet
            if self.target_kind == "parquet"
            else input_handle.dataset.write_csv
        )
        objects = context.ray_objects
        if self.target_kind == "parquet":
            stream = objects.get(
                "arrow_open_stream_args",
                context.ray_options.get("arrow_open_stream_args"),
            )
            # Ray applies stream compression after writer options, then runs the callback.
            explicit = "compression" in kwargs or "compression" in context.ray_options
            compression = kwargs.get(
                "compression", context.ray_options.get("compression")
            )
            if isinstance(stream, Mapping) and "compression" in stream:
                if explicit and stream["compression"] != compression:
                    raise ValueError(
                        "arrow_open_stream_args conflicts with compression"
                    )
                compression = stream["compression"]
                explicit = True
            callback = objects.get("arrow_parquet_args_fn")
            if explicit and callback is not None:
                # Ray invokes this on workers and merges the result last.
                def checked_args() -> dict[str, Any]:
                    overrides: dict[str, Any] = callback()
                    if (
                        "compression" in overrides
                        and overrides["compression"] != compression
                    ):
                        raise ValueError(
                            "arrow_parquet_args_fn conflicts with compression"
                        )
                    return overrides

                objects = {**objects, "arrow_parquet_args_fn": checked_args}
        writer(
            native_path(plan.target),
            **native_options(
                f"write_{self.target_kind}",
                context.ray_options,
                kwargs,
                defaults={"compression": "zstd"}
                if self.target_kind == "parquet"
                else {},
                owned=("path", "mode", "filesystem", "catalog"),
                objects=objects,
                io="connector",
            ),
        )
        return write_receipt(
            plan=plan,
            binding_id=self.binding_id,
            native_api=f"ray.data.Dataset.write_{self.target_kind}",
        )


class RayParquetWriteBinding(_RayFileWriteBinding):
    """Delegate Parquet writes to ``ray.data.Dataset.write_parquet``."""

    target_kind = "parquet"
    binding_id = "tributo.ray.parquet"
    _descriptor = _ray_descriptor(
        "parquet",
        binding_id,
        WriteCapability(
            supported_modes=_FILE_MODES,
            supported_options=_PARQUET_OPTIONS,
            distributed=True,
            native_metrics=False,
            can_create_target=True,
        ),
    )


class RayCsvWriteBinding(_RayFileWriteBinding):
    """Delegate CSV writes to ``ray.data.Dataset.write_csv``."""

    target_kind = "csv"
    binding_id = "tributo.ray.csv"
    _descriptor = _ray_descriptor(
        "csv",
        binding_id,
        WriteCapability(
            supported_modes=_FILE_MODES,
            distributed=True,
            native_metrics=False,
            can_create_target=True,
        ),
    )


class RayIcebergWriteBinding:
    """Use Ray Data for file writes and PyIceberg for atomic table creation."""

    supports_cpu_io = True
    supports_ray_options = True
    supports_ray_objects = True
    binding_id = "tributo.ray.iceberg"
    _descriptor = _ray_descriptor(
        "iceberg",
        binding_id,
        WriteCapability(
            supported_modes=frozenset(
                {WriteMode.APPEND, WriteMode.CREATE, WriteMode.OVERWRITE}
            ),
            supported_options=_ICEBERG_OPTIONS,
            distributed=True,
            native_metrics=False,
            can_create_target=True,
        ),
    )

    def describe(
        self, plan: LogicalWritePlan, input_handle: WriteHandle
    ) -> WriteDescriptor:
        _require_ray(plan, input_handle, "iceberg")
        iceberg_create_options(plan.options, plan.runtime_options)
        return self._descriptor.model_copy(deep=True)

    def execute(
        self,
        plan: LogicalWritePlan,
        input_handle: WriteHandle,
        context: WriteExecutionContext,
    ) -> WriteReceipt:
        from pyiceberg.catalog import load_catalog
        from pyiceberg.catalog.rest import RestCatalog
        from pyiceberg.exceptions import NoSuchTableError, TableAlreadyExistsError

        input_handle = _require_ray(plan, input_handle, "iceberg")
        catalog_name, table_identifier, properties = iceberg_context(
            context.runtime_options, plan.target
        )
        location, table_properties = iceberg_create_options(
            plan.options, context.runtime_options
        )
        native = native_options(
            "write_iceberg",
            context.ray_options,
            {"snapshot_properties": dict(plan.options["snapshot_properties"])}
            if "snapshot_properties" in plan.options
            else {},
            owned=("table_identifier", "catalog_kwargs", "catalog", "mode"),
            objects=context.ray_objects,
            io="connector",
        )
        catalog = load_catalog(catalog_name, **properties)
        snapshot_properties = dict(plan.options.get("snapshot_properties", {}))
        mode = plan.mode
        try:
            catalog.load_table(table_identifier)
        except NoSuchTableError:
            if not isinstance(catalog, RestCatalog):
                if context.ray_options or context.ray_objects:
                    raise WriteCapabilityError(
                        "Iceberg creation does not call write_iceberg"
                    ) from None
                create_iceberg_table(
                    input_handle.dataset,
                    catalog,
                    table_identifier,
                    location=location,
                    table_properties=table_properties,
                    snapshot_properties=snapshot_properties,
                )
                return write_receipt(
                    plan=plan,
                    binding_id=self.binding_id,
                    native_api="pyiceberg.catalog.Catalog.create_table_transaction",
                )
            # REST servers can assign both the location and the table's storage
            # credentials. Let the catalog create it before Ray writes any files.
            schema = input_handle.schema_hint
            if schema is None:
                inferred = input_handle.dataset.schema()
                schema = getattr(inferred, "base_schema", inferred)
            catalog.create_table(
                identifier=table_identifier,
                schema=schema,
                location=location,
                properties=table_properties,
            )
            if mode is WriteMode.CREATE:
                mode = WriteMode.APPEND
        else:
            if mode is WriteMode.CREATE:
                raise TableAlreadyExistsError("Iceberg target table already exists")
        input_handle.dataset.write_iceberg(
            table_identifier=table_identifier,
            catalog_kwargs={"name": catalog_name, **properties},
            mode=ray_mode(mode),
            **native,
        )
        return write_receipt(
            plan=plan,
            binding_id=self.binding_id,
            native_api="ray.data.Dataset.write_iceberg",
        )


class RayClickHouseWriteBinding:
    """Delegate append-only table writes to the public ray-clickhouse facade."""

    binding_id = "tributo.ray.clickhouse"
    _descriptor = _ray_descriptor(
        "clickhouse",
        binding_id,
        WriteCapability(
            supported_modes=_CLICKHOUSE_MODES,
            supported_options=_CLICKHOUSE_OPTIONS,
            distributed=True,
            native_metrics=True,
            requires_existing_target=True,
            can_create_target=False,
            supports_empty_input=True,
        ),
    )

    @staticmethod
    def is_available() -> bool:
        try:
            importlib.metadata.version("ray-clickhouse")
        except importlib.metadata.PackageNotFoundError:
            return False
        return True

    def describe(
        self, plan: LogicalWritePlan, input_handle: WriteHandle
    ) -> WriteDescriptor:
        _require_ray(plan, input_handle, "clickhouse")
        _clickhouse_target(plan.target)
        _clickhouse_username(plan.runtime_options)
        _clickhouse_password_env(plan.runtime_options)
        return self._descriptor.model_copy(deep=True)

    supports_cpu_io = True
    supports_ray_options = True
    supports_ray_objects = True

    def execute(
        self,
        plan: LogicalWritePlan,
        input_handle: WriteHandle,
        context: WriteExecutionContext,
    ) -> WriteReceipt:
        input_handle = _require_ray(plan, input_handle, "clickhouse")
        host, port, database, table = _clickhouse_target(plan.target)
        password_env = _clickhouse_password_env(context.runtime_options)
        username = _clickhouse_username(context.runtime_options)

        from ray_clickhouse import write_clickhouse

        kwargs: dict[str, Any] = {
            "host": host,
            "port": port,
            "database": database,
            "table": table,
            "username": username,
            "password_env": password_env,
            "write_mode": "append",
        }
        for name in _CLICKHOUSE_OPTIONS:
            if name in plan.options:
                kwargs[name] = plan.options[name]
        native = write_clickhouse(
            input_handle.dataset,
            **native_options(
                "write_clickhouse",
                context.ray_options,
                kwargs,
                owned=(
                    "dataset",
                    "host",
                    "database",
                    "table",
                    "port",
                    "username",
                    "password_env",
                    "write_mode",
                ),
                objects=context.ray_objects,
                io="connector",
            ),
        )
        if str(native.status) != "confirmed" or int(native.ambiguous_batches) != 0:
            raise WriteCapabilityError(
                "ray-clickhouse write completed without an unambiguous confirmation"
            )
        return WriteReceipt(
            request_digest=plan.request_digest,
            engine_id=plan.engine_id,
            binding_id=self.binding_id,
            target_kind=plan.target_kind,
            target_ref=plan.target,
            mode=plan.mode,
            committed=True,
            rows_written=int(native.rows_written),
            bytes_written=int(native.bytes_written),
            diagnostics=("ray_clickhouse.write_clickhouse",),
            metadata={
                "batches_written": int(native.batches_written),
                "ambiguous_batches": int(native.ambiguous_batches),
                "native_status": str(native.status),
            },
        )


class RayDorisWriteBinding:
    """Delegate writes to the public ray-doris Stream Load facade."""

    binding_id = "tributo.ray.doris"
    _descriptor = _ray_descriptor(
        "doris",
        binding_id,
        WriteCapability(
            supported_modes=frozenset({WriteMode.APPEND}),
            supported_options=_DORIS_CONNECTION_OPTIONS | _DORIS_WRITE_OPTIONS,
            distributed=True,
            native_metrics=True,
            requires_existing_target=True,
            can_create_target=False,
            supports_empty_input=True,
        ),
    )

    def describe(
        self, plan: LogicalWritePlan, input_handle: WriteHandle
    ) -> WriteDescriptor:
        _require_ray(plan, input_handle, "doris")
        _doris_target(plan.target)
        _doris_username(plan.runtime_options)
        _doris_password_env(plan.runtime_options)
        return self._descriptor.model_copy(deep=True)

    supports_cpu_io = True
    supports_ray_options = True
    supports_ray_objects = True

    def execute(
        self,
        plan: LogicalWritePlan,
        input_handle: WriteHandle,
        context: WriteExecutionContext,
    ) -> WriteReceipt:
        handle = _require_ray(plan, input_handle, "doris")
        host, port, database, table = _doris_target(plan.target)
        from ray.exceptions import RayTaskError, WorkerCrashedError
        from ray_doris import (
            DorisAmbiguousWriteError,
            DorisConnection,
            DorisTable,
            write_doris,
        )

        connection = DorisConnection(
            host=host,
            http_port=port,
            username=_doris_username(context.runtime_options),
            password_env=_doris_password_env(context.runtime_options),
            **{
                name: plan.options[name]
                for name in _DORIS_CONNECTION_OPTIONS
                if name in plan.options
            },
        )
        try:
            result = write_doris(
                handle.dataset,
                connection=connection,
                table=DorisTable(database, table),
                **native_options(
                    "write_doris",
                    context.ray_options,
                    {
                        name: plan.options[name]
                        for name in _DORIS_WRITE_OPTIONS
                        if name in plan.options
                    },
                    owned=("dataset", "connection", "table"),
                    objects=context.ray_objects,
                    io="connector",
                ),
            )
        except Exception as exc:
            cause = exc.cause if isinstance(exc, RayTaskError) else exc
            if isinstance(cause, DorisAmbiguousWriteError):
                raise WriteAmbiguousError(
                    "Doris may have accepted a batch; reconcile before retrying",
                    source_error_type="DorisAmbiguousWriteError",
                ) from None
            if isinstance(cause, WorkerCrashedError):
                raise WriteAmbiguousError(
                    "A Ray worker exited during the write; reconcile before retrying",
                    source_error_type="WorkerCrashedError",
                ) from None
            raise
        if result.status in {"publish_timeout", "mixed"}:
            raise WriteAmbiguousError(
                "Doris completed the load, but visibility may be delayed; "
                "wait or check visibility and do not resubmit the write",
                source_error_type="DorisPublishTimeout",
            )
        if result.status != "success":
            raise WriteAmbiguousError(
                "Doris returned an unrecognized write status; reconcile before retrying",
                source_error_type="DorisWriteResult",
            )
        return WriteReceipt(
            request_digest=plan.request_digest,
            engine_id=plan.engine_id,
            binding_id=self.binding_id,
            target_kind=plan.target_kind,
            target_ref=plan.target,
            mode=plan.mode,
            committed=True,
            rows_written=result.loaded_rows,
            bytes_written=result.uploaded_bytes,
            diagnostics=("ray_doris.write_doris",),
            metadata={
                "native_status": result.status,
                "batches": result.batches,
                "attempted_rows": result.attempted_rows,
                "filtered_rows": result.filtered_rows,
            },
        )


def _clickhouse_target(target: str) -> tuple[str, int, str, str]:
    parsed = urlsplit(target)
    if (
        parsed.scheme.lower() != "clickhouse"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.hostname is None
    ):
        raise WriteCapabilityError(
            "ClickHouse write target must be clickhouse://host:port/database/table "
            "without credentials, query, or fragment"
        )
    try:
        parsed_port = parsed.port
    except ValueError:
        raise WriteCapabilityError("ClickHouse write target port is invalid") from None
    port = 8123 if parsed_port is None else parsed_port
    if port < 1 or port > 65_535:
        raise WriteCapabilityError("ClickHouse write target port is invalid")
    raw_path = parsed.path.split("/")
    if len(raw_path) != 3 or raw_path[0] or not raw_path[1] or not raw_path[2]:
        raise WriteCapabilityError(
            "ClickHouse write target must contain exactly database/table"
        )
    path = tuple(unquote(value) for value in raw_path[1:])
    if any("/" in value for value in path):
        raise WriteCapabilityError(
            "ClickHouse write target database/table must be path segments"
        )
    return parsed.hostname, port, path[0], path[1]


def _doris_target(target: str) -> tuple[str, int, str, str]:
    parsed = urlsplit(target)
    if (
        parsed.scheme.lower() != "doris"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.hostname is None
    ):
        raise WriteCapabilityError(
            "Doris write target must be doris://host:port/database/table without credentials, query, or fragment"
        )
    try:
        port = 8030 if parsed.port is None else parsed.port
    except ValueError:
        raise WriteCapabilityError("Doris write target port is invalid") from None
    parts = parsed.path.split("/")
    if not 1 <= port <= 65535 or len(parts) != 3 or not parts[1] or not parts[2]:
        raise WriteCapabilityError(
            "Doris write target must contain a valid port and database/table"
        )
    database, table = (unquote(part) for part in parts[1:])
    if any("/" in part or "\x00" in part for part in (database, table)):
        raise WriteCapabilityError(
            "Doris write target database/table must be path segments"
        )
    return parsed.hostname, port, database, table


def _doris_username(runtime_options: Mapping[str, Any]) -> str:
    user = runtime_options.get("user", os.getenv("TRIBUTO_DORIS_USER", "root"))
    if not isinstance(user, str) or not user:
        raise WriteCapabilityError("Doris write user must be a non-empty string")
    return user


def _doris_password_env(runtime_options: Mapping[str, Any]) -> str | None:
    reference = runtime_options.get("credential_ref")
    if reference is None:
        return (
            "TRIBUTO_DORIS_PASSWORD" if "TRIBUTO_DORIS_PASSWORD" in os.environ else None
        )
    if not isinstance(reference, str) or not reference.startswith("env://"):
        raise WriteCapabilityError("Doris write credential_ref must use env://VARIABLE")
    name = reference.removeprefix("env://")
    if _ENV_NAME.fullmatch(name) is None:
        raise WriteCapabilityError(
            "Doris write credential_ref must name a portable environment variable"
        )
    return name


def _clickhouse_password_env(runtime_options: Mapping[str, Any]) -> str | None:
    reference = runtime_options.get("credential_ref")
    if reference is None:
        return (
            "TRIBUTO_CLICKHOUSE_PASSWORD"
            if "TRIBUTO_CLICKHOUSE_PASSWORD" in os.environ
            else None
        )
    if not isinstance(reference, str) or not reference.startswith("env://"):
        raise WriteCapabilityError(
            "ClickHouse write credential_ref must use env://VARIABLE"
        )
    name = reference.removeprefix("env://")
    if _ENV_NAME.fullmatch(name) is None:
        raise WriteCapabilityError(
            "ClickHouse write credential_ref must name a portable environment variable"
        )
    return name


def _clickhouse_username(runtime_options: Mapping[str, Any]) -> str:
    configured = runtime_options.get("user")
    if configured is None:
        configured = os.getenv("TRIBUTO_CLICKHOUSE_USER", "default")
    if not isinstance(configured, str) or not configured:
        raise WriteCapabilityError("ClickHouse write user must be a non-empty string")
    return configured


def _require_ray(
    plan: LogicalWritePlan, handle: WriteHandle, target_kind: str
) -> RayDataHandle:
    if plan.engine_id != "tributo.ray_data" or plan.target_kind != target_kind:
        raise WriteCapabilityError("Ray write binding received an incompatible plan")
    if not isinstance(handle, RayDataHandle):
        raise WriteCapabilityError("Ray write binding requires a RayDataHandle")
    return handle
