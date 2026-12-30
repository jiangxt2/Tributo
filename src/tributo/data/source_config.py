"""Typed source configuration for built-in and registered providers.

Canonical models, projection helpers, and the ``BuiltinSourceConfig``,
``SourceConfig``, and ``CanonicalSourceInput`` aliases are stable contracts.
Configuration accepts trusted runtime input. Keep raw dumps and Pydantic
validation details within that boundary. Provider execution and private
options keep their own stability and capability boundaries.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    field_validator,
    model_serializer,
    model_validator,
)

from tributo._common.config import StrictConfigModel
from tributo._common.ray_options import RayOptions, serialize_ray_options
from tributo.data.base import S3Config
from tributo.util.annotations import PublicAPI

# ---------------------------------------------------------------------------
# Individual source configs
# ---------------------------------------------------------------------------

_SqlDialect = Literal["clickhouse", "doris", "postgresql", "mysql"]


@PublicAPI(stability="stable")
class RayReadTaskOptions(StrictConfigModel):
    """Validated Ray task options supported by the Doris read Binding.

    This deliberately exposes a small, portable subset of ``ray_remote_args``.
    Placement remains owned by Ray; Tributo only permits the OLAP read policy
    required by the Doris Binding.

    ``scheduling_strategy`` is intentionally limited to ``"SPREAD"`` and
    ``max_retries`` must be non-negative; arbitrary Ray resource dictionaries
    are not part of this configuration contract.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    num_cpus: StrictFloat | StrictInt | None = Field(default=None, gt=0)
    scheduling_strategy: Literal["SPREAD"] | None = None
    max_retries: StrictInt | None = Field(default=None, ge=0)

    @field_validator("num_cpus")
    @classmethod
    def _validate_finite_num_cpus(
        cls, value: StrictFloat | StrictInt | None
    ) -> StrictFloat | StrictInt | None:
        if value is not None and not math.isfinite(float(value)):
            raise ValueError("num_cpus must be finite")
        return value


@PublicAPI(stability="stable")
class ParquetSourceConfig(StrictConfigModel):
    """Parquet source (local filesystem or S3).

    Attributes:
        type: Discriminator value.
        path: File or directory path (local absolute, or S3 URI).
        columns: Column names to read (``None`` = all columns).
        s3: S3 authentication (``None`` = no S3 / env fallback).
    """

    _serialize_ray_options = model_serializer(mode="wrap")(serialize_ray_options)
    ray_options: RayOptions = Field(default_factory=dict, validate_default=True)
    type: Literal["parquet"] = "parquet"  # noqa: A003
    path: str = Field(min_length=1)
    columns: list[str] | None = None
    s3: S3Config | None = Field(default=None, repr=False)


@PublicAPI(stability="stable")
class CsvSourceConfig(StrictConfigModel):
    """CSV source (local filesystem or S3).

    Attributes:
        type: Discriminator value.
        path: File path.
        s3: S3 authentication (``None`` = no S3 / env fallback).
        columns: Column names to read (``None`` = all columns).
    """

    _serialize_ray_options = model_serializer(mode="wrap")(serialize_ray_options)
    ray_options: RayOptions = Field(default_factory=dict, validate_default=True)
    type: Literal["csv"] = "csv"  # noqa: A003
    path: str = Field(min_length=1)
    s3: S3Config | None = Field(default=None, repr=False)
    columns: list[str] | None = None


@PublicAPI(stability="stable")
class SqlSourceConfig(StrictConfigModel):
    """Unified SQL data source for ClickHouse, Doris, PostgreSQL, and MySQL.

    The ``dialect`` field selects a logical Provider. Execution is delegated
    to a Ray Data or installed third-party Binding.

    Attributes:
        type: Discriminator value.
        dialect: Database dialect.
        host: Hostname (``None`` = env fallback).
        port: Port (``None`` = dialect default).
        database: Database name (``None`` = env fallback). Doris query reads
            can omit it when the query uses fully qualified table names.
        database_schema: Optional schema for structured table reads.
        user: Username (``None`` = env fallback).
        password: Password (``None`` = env fallback).
        sql: Trusted read query. ClickHouse supports the SELECT/WITH subset
            accepted by ray-clickhouse; Doris delegates trusted SQL to ray-doris.
            Other SQL sources require table reads.
        params: Scalar named query parameters for ClickHouse query reads.
            ``None`` means no parameters.
        columns: Column names to project in the SQL reader (``None`` = all
            columns).
        tablet_size: Doris tablet grouping size (Doris only).
        on_query_plan_error: Doris query-plan error policy (Doris only).
        ray_remote_args: Typed Doris Ray task options (Doris only).
    """

    _serialize_ray_options = model_serializer(mode="wrap")(serialize_ray_options)
    ray_options: RayOptions = Field(default_factory=dict, validate_default=True)
    type: Literal["sql"] = "sql"  # noqa: A003
    dialect: _SqlDialect
    host: str | None = None
    port: int | None = None
    http_port: int | None = None
    flight_port: int | None = None
    database: str | None = None
    database_schema: str | None = None
    user: str | None = Field(default=None, repr=False)
    password: str | None = Field(default=None, repr=False)
    sql: str = Field(default="", repr=False)
    table: str | None = None
    protocol: Literal["mysql", "flight"] | None = None
    tablet_size: StrictInt | None = Field(default=None, gt=0)
    on_query_plan_error: Literal["single_task", "error"] | None = None
    ray_remote_args: RayReadTaskOptions | None = None
    params: dict[str, Any] | None = Field(default=None, repr=False)
    columns: list[str] | None = None
    partitioning: SqlPartitioning | None = None

    @model_validator(mode="after")
    def _require_one_read_target(self) -> "SqlSourceConfig":
        has_sql = bool(self.sql.strip())
        has_table = bool(self.table and self.table.strip())
        if has_sql == has_table:
            raise ValueError("SqlSourceConfig requires exactly one of sql or table")
        return self

    @model_validator(mode="after")
    def _normalize_empty_params(self) -> "SqlSourceConfig":
        """Normalize empty params dict to None.

        ``params={}`` is semantically identical to ``params=None``
        (no parameterization).  Downstream routing checks ``is not None``
        to decide whether a query is parameterized.
        """
        if self.params == {}:
            object.__setattr__(self, "params", None)
        return self

    @model_validator(mode="after")
    def _validate_protocol(self) -> "SqlSourceConfig":
        if self.dialect == "doris" and self.table and self.protocol is None:
            object.__setattr__(self, "protocol", "mysql")
        if self.dialect != "doris" and self.protocol is not None:
            raise ValueError("protocol is only valid for Doris table reads")
        if self.dialect != "doris" and any(
            value is not None
            for value in (
                self.tablet_size,
                self.on_query_plan_error,
                self.ray_remote_args,
            )
        ):
            raise ValueError(
                "tablet_size, on_query_plan_error, and ray_remote_args are "
                "only valid for Doris sources"
            )
        return self


# ---------------------------------------------------------------------------
# SQL partitioning hint for compatible source bindings
# ---------------------------------------------------------------------------


@PublicAPI(stability="stable")
class SqlPartitioning(BaseModel):
    """Performance hint for SQL result partitioning.

    Engine-neutral requirement mapped by the selected Binding.
    """

    mode: Literal["single", "auto", "parallel"] = "parallel"
    column: str | None = None
    num_partitions: int | None = Field(default=None, ge=1)
    bound_strategy: Literal["min-max", "percentile"] = "min-max"

    @model_validator(mode="after")
    def _validate_mode(self) -> "SqlPartitioning":
        if self.mode == "parallel" and not self.column:
            raise ValueError("parallel SQL partitioning requires a column")
        if self.mode != "parallel" and self.column is not None:
            raise ValueError("SQL partitioning column is only valid for parallel mode")
        if self.mode == "single" and self.num_partitions is not None:
            raise ValueError("single SQL partitioning cannot declare num_partitions")
        return self


@PublicAPI(stability="stable")
class IcebergSourceConfig(StrictConfigModel):
    """Iceberg table source.

    Attributes:
        type: Discriminator value.
        catalog: Catalog name (e.g. ``"gravitino"``).
        table: Fully qualified table name.
        catalog_properties: PyIceberg catalog connection properties.
        s3: S3 authentication config for object storage access.
        snapshot_id: Specific snapshot to read (``None`` = current).
        row_filter: Optional Iceberg row filter expression.
        selected_fields: Optional column projection.
    """

    _serialize_ray_options = model_serializer(mode="wrap")(serialize_ray_options)
    ray_options: RayOptions = Field(default_factory=dict, validate_default=True)
    type: Literal["iceberg"] = "iceberg"  # noqa: A003
    catalog: str = Field(min_length=1)
    table: str = Field(min_length=1)
    catalog_properties: dict[str, str] = Field(default_factory=dict, repr=False)
    s3: dict[str, str] | None = Field(default=None, repr=False)
    snapshot_id: int | None = None
    row_filter: str | None = None
    selected_fields: list[str] | None = None


# ---------------------------------------------------------------------------
# Two-level source input
# ---------------------------------------------------------------------------

# Built-in types keep the Pydantic discriminated union (all discriminators are Literal).
BuiltinSourceConfig = Annotated[
    Union[ParquetSourceConfig, CsvSourceConfig, SqlSourceConfig, IcebergSourceConfig],
    Field(discriminator="type"),
]

# Keep SourceConfig alias for backward compatibility.
SourceConfig = BuiltinSourceConfig


@PublicAPI(stability="stable")
class ProviderSourceConfig(StrictConfigModel):
    """Target ``provider/uri`` canonical source shape.

    Attributes:
        provider: Full provider ID (e.g. ``"tributo.parquet"``). Short
            aliases are resolved by the ProviderRegistry, but the persisted
            config stores the full ID.
        uri: Canonical URI of the bounded data source (``s3://``, local
            path, or a dialect-specific connection reference).
        options: Provider-validated options (format options, table
            references, SQL query digest, etc.). May carry runtime credentials
            and are excluded from ``repr``. Persisted source identities are
            credential-free; ordinary model dumps and validation details
            must remain inside the trusted configuration boundary.
    """

    _serialize_ray_options = model_serializer(mode="wrap")(serialize_ray_options)
    ray_options: RayOptions = Field(default_factory=dict, validate_default=True)
    provider: str = Field(min_length=1)
    uri: str = Field(min_length=1)
    options: dict[str, Any] = Field(default_factory=dict, repr=False)


# Canonical input union: existing type/path/dialect shapes plus the target
# provider/uri shape. No discriminator — the shape is matched structurally
# (a dict containing "provider" resolves to ProviderSourceConfig; the mixed
# shape carrying both "provider" and "type" fails against both members).
CanonicalSourceInput = BuiltinSourceConfig | ProviderSourceConfig


def _provider_projection_option(source: ProviderSourceConfig) -> str | None:
    """Resolve projection metadata through the Provider SPI."""
    # Local import avoids source_config -> provider -> source_config at module load.
    from tributo.data.provider_registry import resolve_provider

    return resolve_provider(source).projection_option_name


@PublicAPI(stability="stable")
def source_projection(source: CanonicalSourceInput) -> list[str] | None:
    """Return the provider-native projection configured on ``source``.

    The helper deliberately only handles providers with a documented
    projection option.  Unknown providers must define their own projection
    contract instead of receiving a silently ignored option.
    """
    if isinstance(source, (ParquetSourceConfig, CsvSourceConfig, SqlSourceConfig)):
        return list(source.columns) if source.columns else None
    if isinstance(source, IcebergSourceConfig):
        return list(source.selected_fields) if source.selected_fields else None
    option_name = _provider_projection_option(source)
    if option_name is None:
        return None
    value = source.options.get(option_name)
    if value is None:
        return None
    if not isinstance(value, list) or not all(
        isinstance(column, str) for column in value
    ):
        raise ValueError(f"source option {option_name!r} must be a list of strings")
    return list(value) if value else None


@PublicAPI(stability="stable")
def apply_source_projection(
    source: CanonicalSourceInput, columns: list[str]
) -> CanonicalSourceInput:
    """Apply ``columns`` using the source's native projection option.

    An existing projection may be narrowed only when every requested column
    is already present.  Requesting a column outside the existing projection
    fails before the provider opens a dataset, preventing a partial read.
    """
    if not columns:
        return source
    if not all(isinstance(column, str) and column for column in columns):
        raise ValueError("source projection columns must be non-empty strings")

    existing = source_projection(source)
    if existing is not None and any(column not in existing for column in columns):
        missing = [column for column in columns if column not in existing]
        raise ValueError(
            "requested projection contains columns outside the configured "
            f"source projection: {missing!r}"
        )

    if isinstance(source, (ParquetSourceConfig, CsvSourceConfig, SqlSourceConfig)):
        return source.model_copy(update={"columns": list(columns)})
    if isinstance(source, IcebergSourceConfig):
        return source.model_copy(update={"selected_fields": list(columns)})

    option_name = _provider_projection_option(source)
    if option_name is None:
        raise ValueError(
            f"provider {source.provider!r} does not declare a projection option"
        )
    options = dict(source.options)
    options[option_name] = list(columns)
    return source.model_copy(update={"options": options})
