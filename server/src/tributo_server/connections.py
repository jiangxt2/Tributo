"""Reusable connection settings for logical datasets and direct job inputs."""

import os
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal
from urllib.parse import unquote, urlsplit
from uuid import UUID

from fastapi import APIRouter
from pydantic import Field, TypeAdapter, field_validator, model_validator

from tributo.data import IngestionRequest
from tributo.data.refs import _credential_paths

from . import source_metadata
from .platform_store import PlatformStore
from .tributo_platform_worker.contracts import (
    Deployment,
    Identifier,
    Name,
    PlatformError,
    PlatformModel,
    SourceRevision,
    credentials,
    source_target,
)
from .workspace import attach_check, check_and_record, load_checks

PORTS = {"clickhouse": 8123, "doris": 9030, "postgresql": 5432}


def safe_location(value: str | None) -> str | None:
    if not value:
        return None
    try:
        decoded = unquote(value)
        parts = urlsplit(decoded)
        if _credential_paths(decoded) or (
            parts.scheme and (parts.query or parts.fragment)
        ):
            return None
    except ValueError:
        return None
    return value


def safe_uri(value: str, schemes: tuple[str, ...]) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme not in schemes
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.port == 0
    ):
        raise ValueError("Expected a credential-free connection address.")
    return value.rstrip("/")


class Settings(PlatformModel):
    name: Name | None = None


class Managed(Settings):
    target: Identifier


class Database(Settings):
    kind: Literal["clickhouse", "doris", "postgresql"]
    host: str = Field(pattern=r"^[a-zA-Z0-9.:-]+$", max_length=253)
    port: int | None = Field(default=None, ge=1, le=65535)
    database: Identifier | None = None
    database_schema: Identifier | None = None
    http_port: int | None = Field(default=None, ge=1, le=65535)
    credential_ref: Identifier | None = None

    @model_validator(mode="after")
    def check_protocol(self):
        if self.http_port and self.kind != "doris":
            raise ValueError("HTTP planning port applies to Doris.")
        if self.database_schema and self.kind != "postgresql":
            raise ValueError("Schema applies to PostgreSQL.")
        return self

    @property
    def location(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{host}:{self.port or PORTS[self.kind]}"


class Local(Settings):
    kind: Literal["local"]
    root: str = Field(min_length=1)

    @field_validator("root")
    @classmethod
    def absolute_path(cls, value: str) -> str:
        if not Path(value).is_absolute():
            raise ValueError("Use an absolute directory.")
        return os.path.normpath(value)

    @property
    def location(self) -> str:
        return self.root


class ObjectStore(Settings):
    kind: Literal["s3"]
    bucket: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9.-]{1,62}$")
    prefix: str = ""
    endpoint: str | None = None
    region: Name | None = None
    storage_profile: Name | None = None

    @field_validator("endpoint")
    @classmethod
    def valid_endpoint(cls, value):
        return safe_uri(value, ("https", "http")) if value else None

    @field_validator("prefix")
    @classmethod
    def valid_prefix(cls, value: str) -> str:
        if "?" in value or "#" in value or ".." in PurePosixPath(value).parts:
            raise ValueError("Invalid prefix.")
        return value.strip("/")

    @property
    def location(self) -> str:
        return f"s3://{self.bucket}/{self.prefix}".rstrip("/")


class Hdfs(Settings):
    kind: Literal["hdfs"]
    uri: str

    @field_validator("uri")
    @classmethod
    def valid_uri(cls, value: str) -> str:
        return safe_uri(value, ("hdfs",))

    @property
    def location(self) -> str:
        return self.uri


class Iceberg(Settings):
    kind: Literal["iceberg"]
    catalog: Identifier
    catalog_type: Literal["rest", "hive", "glue"] = "rest"
    uri: str | None = None
    warehouse: str | None = None
    storage_revision: UUID | None = None

    @model_validator(mode="after")
    def check_catalog(self):
        if self.catalog_type != "glue" and not self.uri:
            raise ValueError("Catalog URI is required.")
        if self.uri:
            safe_uri(
                self.uri,
                ("thrift",) if self.catalog_type == "hive" else ("https", "http"),
            )
        if self.warehouse and any(c in self.warehouse for c in ("?", "#", "@")):
            raise ValueError("Invalid warehouse.")
        return self

    @property
    def location(self) -> str:
        return self.uri or self.catalog


Connection = Annotated[
    Database | Local | ObjectStore | Hdfs | Iceberg, Field(discriminator="kind")
]
adapter = TypeAdapter(Connection)


class Selection(PlatformModel):
    revision: UUID
    managed: bool = False
    resource: str = Field(min_length=1, max_length=2048)
    format: Literal["parquet", "csv"] = "parquet"
    snapshot_id: int | None = None


def _read(store: PlatformStore, revision: UUID) -> Connection:
    item = store.read("connection", revision)
    if item.get("removed"):
        raise PlatformError("Connection removed.", 404)
    return adapter.validate_python(item["settings"])


def _storage(store: PlatformStore, spec: Iceberg) -> Local | ObjectStore | Hdfs | None:
    if not spec.storage_revision:
        return None
    storage = _read(store, spec.storage_revision)
    if not isinstance(storage, (Local, ObjectStore, Hdfs)):
        raise PlatformError("Choose a storage connection.", 422)
    return storage


def _catalog_options(
    spec: Iceberg, storage: Local | ObjectStore | Hdfs | None
) -> dict[str, str]:
    options = {"type": spec.catalog_type}
    if spec.uri:
        options["uri"] = spec.uri
    warehouse = spec.warehouse or (storage.location if storage else None)
    if warehouse:
        options["warehouse"] = warehouse
    return options


def resolve_selection(
    store: PlatformStore, deployment: Deployment, choice: Selection
) -> tuple[IngestionRequest, str | None]:
    if choice.managed:
        saved = SourceRevision.model_validate(store.read("source", choice.revision))
        target = source_target(deployment, saved)
        spec: Connection = Database(
            kind=target.dialect,
            host=target.host,
            port=target.port,
            database=target.database,
            http_port=target.http_port,
            credential_ref=target.worker_ref,
        )
    else:
        spec = _read(store, choice.revision)
    resource = choice.resource.strip()
    if not resource:
        raise PlatformError("Enter a table or file path.", 422)
    ref = None
    profile = None
    source: dict[str, Any]
    if isinstance(spec, Database):
        source = {
            "type": "sql",
            "dialect": spec.kind,
            "host": spec.host,
            "port": spec.port or PORTS[spec.kind],
            "table": resource,
            "database": spec.database,
            "database_schema": spec.database_schema,
            "http_port": spec.http_port,
        }
        ref = spec.credential_ref
    else:
        if isinstance(spec, Iceberg):
            storage = _storage(store, spec)
            source = {
                "type": "iceberg",
                "catalog": spec.catalog,
                "table": resource,
                "snapshot_id": choice.snapshot_id,
                "catalog_properties": _catalog_options(spec, storage),
            }
        else:
            storage = spec
            if (
                resource.startswith("/")
                or ".." in PurePosixPath(resource).parts
                or "://" in resource
            ):
                raise PlatformError("Choose a relative file path.", 422)
            source = {
                "type": choice.format,
                "path": storage.location.rstrip("/") + "/" + resource,
            }
        if isinstance(spec, Local):
            root = Path(spec.root).resolve()
            local = (root / resource).resolve()
            if not local.is_relative_to(root):
                raise PlatformError("Choose a file inside the connection root.", 422)
            source["path"] = str(local)
        if isinstance(storage, ObjectStore):
            profile = storage.storage_profile
            options = {
                key: value
                for key, value in {
                    "endpoint": storage.endpoint,
                    "region": storage.region,
                }.items()
                if value
            }
            if options:
                source["s3"] = options
    try:
        result = IngestionRequest(
            source=source, engine="tributo.ray_data", storage_profile=profile
        )
        result.source_json_for_remote_transport()
    except ValueError:
        raise PlatformError(
            "Check the connection and dataset selection.", 422
        ) from None
    return result, ref


def check(spec: Connection, store: PlatformStore) -> None:
    """Explicit checks only. Never send driver errors or credentials to the UI."""
    try:
        if isinstance(spec, Local):
            if not Path(spec.root).is_dir() or not os.access(
                spec.root, os.R_OK | os.X_OK
            ):
                raise OSError
        elif isinstance(spec, ObjectStore):
            from tributo._common.storage import get_boto3_client
            from tributo._common.storage_profiles import StorageProfileResolver

            profile = StorageProfileResolver().resolve(spec.storage_profile)
            client = get_boto3_client(
                endpoint=spec.endpoint or profile.endpoint,
                region=spec.region or profile.region,
                profile_name=profile.profile_name,
                access_key_id=profile.access_key_id,
                secret_access_key=profile.secret_access_key,
                use_ssl=profile.use_ssl,
                path_style=profile.path_style,
            )
            try:
                client.list_objects_v2(
                    Bucket=spec.bucket, Prefix=spec.prefix, MaxKeys=1
                )
            finally:
                client.close()
        elif isinstance(spec, Hdfs):
            from pyarrow.fs import FileSystem, FileType

            fs, path = FileSystem.from_uri(spec.uri)
            if fs.get_file_info(path or "/").type != FileType.Directory:
                raise OSError
        elif isinstance(spec, Iceberg):
            from pyiceberg.catalog import load_catalog

            load_catalog(
                spec.catalog, **_catalog_options(spec, _storage(store, spec))
            ).list_namespaces()
        else:
            from contextlib import closing

            options = {"host": spec.host, "port": spec.port or PORTS[spec.kind]}
            if spec.credential_ref:
                auth = credentials(spec.credential_ref)
                options.update(
                    user=auth.username, password=auth.password.get_secret_value()
                )
            else:
                prefix = "TRIBUTO_" + spec.kind.upper()
                options.update(
                    user=os.getenv(
                        prefix + "_USER",
                        {
                            "clickhouse": "default",
                            "doris": "root",
                            "postgresql": "postgres",
                        }[spec.kind],
                    ),
                    password=os.getenv(prefix + "_PASSWORD", ""),
                )
            if spec.kind == "clickhouse":
                import clickhouse_connect

                with clickhouse_connect.get_client(
                    **options,
                    database=spec.database or "default",
                    connect_timeout=5,
                    send_receive_timeout=5,
                ) as client:
                    client.command("SELECT 1")
            elif spec.kind == "doris":
                import pymysql

                with closing(
                    pymysql.connect(
                        **options,
                        database=spec.database,
                        connect_timeout=5,
                        read_timeout=5,
                    )
                ) as db:
                    db.ping(reconnect=False)
            else:
                import psycopg

                with psycopg.connect(
                    **options, dbname=spec.database, connect_timeout=5
                ) as db:
                    db.execute("SELECT 1")
    except ImportError:
        raise PlatformError(
            "Install the driver for this connection type.", 422
        ) from None
    except Exception:
        raise PlatformError(
            "Connection check failed. Verify the address and credentials.", 502
        ) from None


def _display_location(spec: Connection) -> str | None:
    address = spec.location
    if isinstance(spec, Database) and spec.database:
        address += "/" + spec.database
    return safe_location(address)


def _attach_usage(store: PlatformStore, items: list[dict[str, Any]]) -> None:
    # References pin revisions, but the connection list groups by stable identity.
    by_id = {(item.get("managed", False), item["id"]): item for item in items}
    by_revision = {
        (managed, str(item["revision"])): item for (managed, _), item in by_id.items()
    }
    for item in items:
        item["datasets"] = []
        storage = item["settings"].get("storage_revision")
        if not storage:
            continue
        current = by_revision.get((False, storage))
        if current is None:
            # Never substitute the current bucket or path after a storage edit.
            try:
                pinned = store.read("connection", storage)
                spec = adapter.validate_python(pinned["settings"])
            except (PlatformError, ValueError, KeyError):
                continue
            item["storage"] = {
                "name": pinned["name"],
                "location": _display_location(spec),
                "previous": True,
            }
        else:
            item["storage"] = {
                "name": current["name"],
                "location": current["display_location"],
                "previous": False,
            }

    for dataset in store.list("dataset_plan"):
        if dataset.get("removed"):
            continue
        choice = dataset["definition"]["connection"]
        managed = choice.get("managed", False)
        revision = choice["revision"]
        key = (managed, revision)
        if key not in by_revision:
            try:
                pinned = store.read("source" if managed else "connection", revision)
            except PlatformError:
                continue
            owner = by_id.get((managed, pinned["id"]))
            if owner is None:
                continue
            by_revision[key] = owner
        item = by_revision[key]
        item["datasets"].append(
            {
                "name": dataset["name"],
                "revision": dataset["revision"],
                "version": dataset["version"],
                "previous": revision != str(item["revision"]),
            }
        )


def connection_routes(
    store: PlatformStore, deployment: Deployment, manual: bool
) -> APIRouter:
    router = APIRouter(prefix="/connections")

    def view(row):
        spec = adapter.validate_python(row["settings"])
        return {
            "id": row["id"],
            "revision": row["revision"],
            "name": row["name"],
            "location": spec.location,
            "display_location": _display_location(spec),
            "settings": row["settings"],
        }

    @router.get("")
    def listing(include_datasets: bool = False) -> dict[str, Any]:
        items = [
            view(row) for row in store.list("connection") if not row.get("removed")
        ]
        for row in store.list("source"):
            if row.get("removed"):
                continue
            saved = SourceRevision.model_validate(row)
            target = saved.target_config
            address = Database(
                kind=target.dialect,
                host=target.host,
                port=target.port,
                database=target.database,
                http_port=target.http_port,
            )
            items.append(
                {
                    "id": saved.id,
                    "revision": saved.revision,
                    "name": saved.name,
                    "location": address.location,
                    "display_location": _display_location(address),
                    "managed": True,
                    "settings": {
                        "kind": target.dialect,
                        "name": saved.name,
                        "target": saved.target,
                        "database": target.database,
                        **({"http_port": target.http_port} if target.http_port else {}),
                    },
                }
            )
        targets = [
            {"id": key, "kind": value.dialect, "location": f"{value.host}:{value.port}"}
            for key, value in deployment.sources.items()
        ]
        if include_datasets and items:
            _attach_usage(store, items)
        load_checks(store, items)
        return {"items": items, "manual": manual, "targets": targets}

    def save(spec: Connection, entity: UUID | None = None, ticket: UUID | None = None):
        if not manual:
            raise PlatformError("Use a deployment-owned source target.", 403)
        if isinstance(spec, Iceberg):
            _storage(store, spec)
        values = spec.model_dump(mode="json", exclude_none=True)
        row = store.save(
            "connection",
            {"name": spec.name or spec.location, "settings": values},
            entity=entity,
        )
        attach_check(store, ticket, row["revision"], spec)
        return view(row)

    @router.post("/managed/check")
    def check_managed(body: Managed, ticket: UUID | None = None):
        target = deployment.sources.get(body.target)
        if target is None:
            raise PlatformError("Select an authorized source target.", 422)
        return check_and_record(
            store,
            ticket,
            body,
            lambda: source_metadata.check_connection(target),
            pending=True,
        )

    @router.post("/managed", status_code=201)
    def save_managed(
        body: Managed, entity: UUID | None = None, ticket: UUID | None = None
    ):
        target = deployment.sources.get(body.target)
        if target is None:
            raise PlatformError("Select an authorized source target.", 422)
        row = store.save(
            "source",
            {
                "name": body.name or f"{target.host}:{target.port}",
                "target": body.target,
                "target_config": target.model_dump(mode="json"),
            },
            entity=entity,
        )
        attach_check(store, ticket, row["revision"], body)
        return {"id": row["id"], "revision": row["revision"]}

    @router.post("", status_code=201)
    def create_connection(body: Connection, ticket: UUID | None = None):
        return save(body, ticket=ticket)

    @router.put("/{entity}")
    def update_connection(entity: UUID, body: Connection, ticket: UUID | None = None):
        return save(body, entity, ticket)

    @router.post("/check")
    def check_connection(body: Connection, ticket: UUID | None = None):
        if not manual:
            raise PlatformError("Use a deployment-owned source target.", 403)
        return check_and_record(
            store, ticket, body, lambda: check(body, store), pending=True
        )

    @router.post("/{revision}/check")
    def check_saved(revision: UUID):
        if not manual:
            raise PlatformError("Use a deployment-owned source target.", 403)
        spec = _read(store, revision)
        return check_and_record(store, revision, spec, lambda: check(spec, store))

    @router.delete("/{entity}")
    def remove(entity: UUID, managed: bool = False):
        kind = "source" if managed else "connection"
        if not managed and not manual:
            raise PlatformError("Use a deployment-owned source target.", 403)
        rows = store.list(kind)
        current = next(
            (row for row in rows if row["id"] == entity and not row.get("removed")),
            None,
        )
        if current is None:
            raise PlatformError("Connection not found.", 404)
        for dataset in store.list("dataset_plan"):
            if dataset.get("removed"):
                continue
            choice = dataset["definition"]["connection"]
            if (
                choice.get("managed", False) == managed
                and store.read(kind, choice["revision"])["id"] == entity
            ):
                raise PlatformError("This connection is used by a dataset.", 409)
        if not managed:
            for row in rows:
                revision = row.get("settings", {}).get("storage_revision")
                if revision and store.read(kind, UUID(revision))["id"] == entity:
                    raise PlatformError(
                        "This storage connection is used by an Iceberg catalog."
                    )
        store.save(kind, {"removed": True, "name": current["name"]}, entity=entity)
        return {"removed": True}

    return router
