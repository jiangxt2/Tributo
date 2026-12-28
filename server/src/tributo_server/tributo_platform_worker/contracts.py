"""Platform metadata and deployment-owned access policy."""

import json
import os
import re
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


class PredictionStorage(PlatformModel):
    """Explicit opt-in to distributed writes on a trusted cluster."""

    root: str
    read_roots: tuple[str, ...] = Field(min_length=1)
    storage_profile: Identifier | None = None

    @field_validator("root")
    @classmethod
    def normalize_root(cls, root: str) -> str:
        return cls._prefix(root)

    @field_validator("read_roots")
    @classmethod
    def normalize_inputs(cls, roots: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(cls._prefix(root) for root in roots)

    @staticmethod
    def _prefix(root: str) -> str:
        parts = urlsplit(root)
        if (
            parts.query
            or parts.fragment
            or "%" in root
            or "\\" in root
            or ".." in parts.path.split("/")
            or "//" in parts.path
        ):
            raise ValueError("Invalid storage prefix.")
        if (
            parts.scheme == "s3"
            and parts.netloc
            and all(c in "abcdefghijklmnopqrstuvwxyz0123456789.-" for c in parts.netloc)
            and parts.path.strip("/")
        ):
            return root.rstrip("/")
        if (
            not parts.scheme
            and not parts.netloc
            and Path(root).is_absolute()
            and root.strip("/")
        ):
            resolved = Path(root).resolve()
            if resolved == Path("/"):
                raise ValueError("Do not grant the file system root.")
            return str(resolved)
        raise ValueError("Expected a dedicated shared directory or S3 prefix.")

    @model_validator(mode="after")
    def check_backend(self):
        if self.root.startswith("s3://") != bool(self.storage_profile):
            raise ValueError("Only S3 output requires a storage profile.")
        return self

    def permits(self, value: str, *, scan: bool = True) -> bool:
        if value.startswith("file:///"):
            value = value[7:]
        try:
            path = self._prefix(value)
            if not any(
                path == prefix or path.startswith(prefix + "/")
                for prefix in self.read_roots
            ):
                return False
            if scan and not path.startswith("s3://") and Path(path).is_dir():
                # Arrow follows symlinks during discovery. Check the tree before
                # handing it to Ray, including links to other directories.
                pending = [path]
                while pending:
                    with os.scandir(pending.pop()) as entries:
                        for entry in entries:
                            if entry.is_symlink():
                                return False
                            if entry.is_dir(follow_symlinks=False):
                                pending.append(entry.path)
            return True
        except (OSError, RuntimeError, ValueError):
            return False


class DorisOutput(PlatformModel):
    """One deployment-approved table. Passwords stay in the runtime environment."""

    host: str = Field(pattern=r"^[A-Za-z0-9.:-]+$")
    database: Identifier
    table: Identifier
    user: Name
    password_env: Identifier
    mysql_port: int = Field(default=9030, ge=1, le=65535)
    http_port: int = Field(default=8030, ge=1, le=65535)
    redirect_hosts: tuple[str, ...] = ()
    redirect_ports: tuple[Annotated[int, Field(ge=1, le=65535)], ...] = (8040,)

    @field_validator("password_env")
    @classmethod
    def separate_input_credentials(cls, name: str) -> str:
        # Prediction workers set these variables from the input connection.
        if re.fullmatch(r"TRIBUTO_(DORIS|CLICKHOUSE|POSTGRESQL)_(USER|PASSWORD)", name):
            raise ValueError("Use a dedicated password variable for Doris output.")
        return name

    def request(self):
        from tributo.data import DataWriteTargetRequest

        host = f"[{self.host}]" if ":" in self.host else self.host
        return DataWriteTargetRequest(
            target_kind="doris",
            target=f"doris://{host}:{self.http_port}/{self.database}/{self.table}",
            options={
                "operation": "load",
                "mysql_port": self.mysql_port,
                "redirect_hosts": list(self.redirect_hosts),
                "redirect_ports": list(self.redirect_ports),
            },
            runtime_options={
                "user": self.user,
                "credential_ref": f"env://{self.password_env}",
            },
        )


class ClusterTarget(PlatformModel):
    doris_outputs: dict[Identifier, DorisOutput] = Field(default_factory=dict)
    serving: ServingPolicy | None = None
    dashboard: str
    kind: TargetKind | None = None
    tuning_output: Path | None = None
    instance: Name
    environment: Name
    retain_training_jobs: bool = False
    prediction: PredictionStorage | None = None

    @property
    def supports_local_prediction(self) -> bool:
        return urlsplit(self.dashboard).hostname in {"localhost", "127.0.0.1", "::1"}

    @property
    def runtime_kind(self) -> TargetKind:
        return self.kind or "ray_cluster"

    @field_validator("tuning_output")
    @classmethod
    def validate_tuning_storage(cls, path):
        if path is not None and (not path.is_absolute() or path == Path("/")):
            raise ValueError("Choose a dedicated absolute shared Tune directory.")
        return path


class Deployment(PlatformModel):
    project: Identifier
    sources: dict[Identifier, SourceTarget]
    clusters: dict[Identifier, ClusterTarget] = Field(default_factory=dict)
    prediction_output: Path | None = None

    def can_predict(self, target: ClusterTarget) -> bool:
        return target.prediction is not None or (
            self.prediction_output is not None and target.supports_local_prediction
        )

    def result_uri(self, target: ClusterTarget, attempt: UUID) -> str:
        if target.prediction:
            remote = target.prediction
            uri = f"{remote.root}/{self.project}/{attempt}"
            if not remote.storage_profile and str(Path(uri).resolve()) != uri:
                raise ValueError("The shared output directory was redirected.")
            return uri
        if target.supports_local_prediction and self.prediction_output:
            return str(self.prediction_output / str(attempt))
        raise ValueError("No authorized prediction storage.")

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
    doris_outputs: tuple[Identifier, ...] = ()
    prediction_available: bool | None = None
    prediction_storage: Literal["shared", "s3"] | None = None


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
