"""Platform metadata and deployment-owned access policy."""

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    field_validator,
    model_validator,
)

from tributo.data.transform_ir import TransformPipeline

if TYPE_CHECKING:
    from tributo.data.source_config import SqlSourceConfig

Identifier = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
]
Name = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]
Dialect = Literal["doris", "clickhouse"]


class PlatformModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ServingPolicy(PlatformModel):
    """A deployment-owned namespace on an isolated Serve target."""

    prefix: Identifier
    port: int = Field(ge=1024, le=65535)
    model_roots: tuple[str, ...] = Field(min_length=1)

    @field_validator("model_roots")
    @classmethod
    def validate_roots(cls, roots: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_model_path(root) for root in roots)

    def allows(self, location: str) -> bool:
        path = _model_path(location)
        return any(path.startswith(root + "/") for root in self.model_roots)


def _model_path(location: str) -> str:
    from urllib.parse import unquote

    parts = urlsplit(location)
    if (
        parts.username
        or parts.query
        or parts.fragment
        or ".." in Path(unquote(parts.path)).parts
    ):
        raise ValueError("Invalid storage target.")
    if (
        parts.scheme == "s3"
        and parts.netloc
        and parts.path.strip("/")
        and "%" not in location
    ):
        return location.rstrip("/")
    if parts.scheme in {"file", ""} and not parts.netloc:
        path = Path(unquote(parts.path))
        if path.is_absolute() and path.resolve() != Path("/"):
            return str(path.resolve())
    raise ValueError("Specify a dedicated model directory or S3 prefix.")


class SourceTarget(PlatformModel):
    dialect: Dialect
    host: str
    port: int = Field(ge=1, le=65535)
    database: Identifier
    http_port: int | None = Field(default=None, ge=1, le=65535)
    metadata_ref: Identifier
    worker_ref: Identifier

    @field_validator("host")
    @classmethod
    def validate_host(cls, host: str) -> str:
        if not host or any(
            char
            not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-:"
            for char in host
        ):
            raise ValueError("Expected a deployment-owned host name or address.")
        return host

    @model_validator(mode="after")
    def validate_protocol(self) -> Self:
        if self.http_port is not None and self.dialect != "doris":
            raise ValueError(
                "The separate HTTP planning port is only supported for Doris."
            )
        return self


TargetKind = Literal["local", "ray_cluster"]


class ClusterTarget(PlatformModel):
    serving: ServingPolicy | None = None
    dashboard: str
    kind: TargetKind | None = None
    instance: Name
    environment: Name
    retain_training_jobs: bool = False

    @property
    def supports_local_prediction(self) -> bool:
        return urlsplit(self.dashboard).hostname in {"localhost", "127.0.0.1", "::1"}

    @property
    def runtime_kind(self) -> TargetKind:
        return self.kind or "ray_cluster"


class Deployment(PlatformModel):
    project: Identifier
    sources: dict[Identifier, SourceTarget]
    clusters: dict[Identifier, ClusterTarget] = Field(default_factory=dict)
    prediction_output: Path | None = None

    @field_validator("prediction_output")
    @classmethod
    def absolute_prediction_output(cls, value: Path | None) -> Path | None:
        if value is not None and not value.is_absolute():
            raise ValueError("Expected an absolute local prediction output directory.")
        return value.resolve() if value is not None else None


class Credentials(PlatformModel):
    username: str = Field(min_length=1)
    password: SecretStr


class PlatformError(Exception):
    def __init__(self, message: str, status: int = 409):
        super().__init__(message)
        self.status = status


def credentials(ref: str) -> Credentials:
    value = os.environ.get(f"TRIBUTO_PLATFORM_CREDENTIAL_{ref}")
    try:
        result = Credentials.model_validate_json(value or "")
    except ValueError:
        raise PlatformError(
            "The selected credential reference is unavailable."
        ) from None
    if not result.password.get_secret_value():
        raise PlatformError("The selected credential reference is unavailable.")
    return result


class SourceInput(PlatformModel):
    name: Name
    target: Identifier


class SourceRevision(SourceInput):
    target_config: SourceTarget
    id: UUID
    revision: UUID


def source_target(deployment: Deployment, source: SourceRevision) -> SourceTarget:
    active = deployment.sources.get(source.target)
    if active is None or active != source.target_config:
        raise PlatformError("The pinned source target is no longer authorized.")
    return active


def worker_source(
    deployment: Deployment,
    source: SourceRevision,
    dataset: "DatasetInput",
) -> "SqlSourceConfig":
    from tributo.data.source_config import SqlPartitioning, SqlSourceConfig

    target = source_target(deployment, source)
    identity = credentials(target.worker_ref)
    return SqlSourceConfig(
        dialect=target.dialect,
        host=target.host,
        port=target.port,
        http_port=target.http_port,
        database=target.database,
        table=dataset.table,
        columns=list(dataset.columns),
        partitioning=SqlPartitioning(mode="single")
        if target.dialect == "clickhouse"
        else None,
        user=identity.username,
        password=identity.password.get_secret_value(),
    )


class Column(PlatformModel):
    name: Identifier
    type: str
    nullable: bool | None = None


class DatasetInput(PlatformModel):
    name: Name
    source_revision: UUID
    table: Identifier
    columns: tuple[Identifier, ...] = Field(min_length=1, max_length=128)
    filters: TransformPipeline = Field(default_factory=TransformPipeline)

    @model_validator(mode="after")
    def validate_projection(self) -> Self:
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("Columns must be unique.")
        if len(self.filters.steps) > 32 or any(
            not step.type.startswith("filter_")
            or getattr(step, "column", None) not in self.columns
            for step in self.filters.steps
        ):
            raise ValueError("Use structured filters on selected columns.")
        if len(self.filters.model_dump_json()) > 8192:
            raise ValueError("Filters exceed the supported size.")
        return self


class DatasetRevision(DatasetInput):
    id: UUID
    revision: UUID
    schema_columns: tuple[Column, ...]
    reference_type: Literal["live"] = "live"


class ProfileInput(PlatformModel):
    name: Name
    target: Identifier


class RuntimeProfile(ProfileInput):
    id: UUID
    revision: UUID
    instance: Name
    environment: Name
    kind: TargetKind | None = None
    prediction_available: bool | None = None


class MappingInput(PlatformModel):
    revision: UUID
    features: tuple[Identifier, ...] = Field(min_length=1, max_length=128)
    label: Identifier | None = None
    identity: Identifier | None = None
    treatment: Identifier | None = None


AlgorithmName = Annotated[
    str, StringConstraints(pattern=r"^[a-z][a-z0-9_.-]*$", max_length=128)
]
TrainingRole = Annotated[str, StringConstraints(min_length=1, max_length=128)]


class BindingInput(PlatformModel):
    workflow: AlgorithmName
    roles: dict[TrainingRole, MappingInput]
    configuration: dict[str, Any] = Field(default_factory=dict)


def read_deployment(raw: str) -> Deployment:
    # Report configuration errors without echoing a deployment's values.
    try:
        return Deployment.model_validate(json.loads(raw))
    except ValueError:
        raise ValueError("Invalid TRIBUTO_PLATFORM_CONFIG.") from None
