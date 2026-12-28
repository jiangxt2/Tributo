"""Validate prediction destinations and deliver staged Parquet results."""

import json
import os
import re
from contextlib import closing
from pathlib import Path
from typing import Literal

import numpy as np

from .contracts import DorisOutput, Identifier, PlatformModel, credentials


class DorisDestination(PlatformModel):
    kind: Literal["doris"] = "doris"
    host: str
    port: int
    database: Identifier
    table: Identifier
    credential_ref: Identifier

    @property
    def uri(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"doris://{host}:{self.port}/{self.database}/{self.table}"


class S3Destination(PlatformModel):
    kind: Literal["s3"] = "s3"
    bucket: str
    prefix: str
    region: str | None = None
    endpoint: str | None = None
    storage_profile: str | None = None

    @property
    def uri(self) -> str:
        return f"s3://{self.bucket}/{self.prefix}/"


Destination = DorisDestination | S3Destination


class Delivery(PlatformModel):
    uri: str
    rows: int
    kind: Literal["doris", "s3"]


def _database(target: DorisDestination | DorisOutput):
    import pymysql

    if isinstance(target, DorisOutput):
        user = target.user
        password = os.environ.get(target.password_env)
        if not password:
            raise ValueError("Doris output credentials are unavailable.")
        port = target.mysql_port
    else:
        auth = credentials(target.credential_ref)
        user = auth.username
        password = auth.password.get_secret_value()
        port = target.port
    return pymysql.connect(
        host=target.host,
        port=port,
        database=target.database,
        user=user,
        password=password,
        autocommit=True,
        connect_timeout=5,
        read_timeout=90,
        write_timeout=90,
    )


def _empty_table(cursor, target: DorisDestination | DorisOutput) -> list[str]:
    cursor.execute(f"SELECT * FROM `{target.table}` LIMIT 1")
    if cursor.fetchone() is not None:
        raise ValueError("Choose an empty output table.")
    return [column[0] for column in cursor.description]


def _client(target: S3Destination):
    from tributo._common.storage import get_boto3_client
    from tributo._common.storage_profiles import StorageProfileResolver

    profile = StorageProfileResolver().resolve(target.storage_profile)
    if target.endpoint and target.endpoint != profile.endpoint:
        raise ValueError("The storage profile does not match this endpoint.")
    return get_boto3_client(
        endpoint=profile.endpoint,
        region=target.region or profile.region,
        access_key_id=profile.access_key_id,
        secret_access_key=profile.secret_access_key,
        use_ssl=profile.use_ssl,
        path_style=profile.path_style,
        profile_name=profile.profile_name,
    )


def validate_direct_table(target: DorisOutput, request) -> None:
    # Full-row load requires the SDK output order, including retained inputs.
    inputs = request.input_binding
    columns = list(inputs.passthrough_columns)
    if request.output_binding.preserve_features:
        if request.preprocessing and request.preprocessing.mode == "raw":
            columns.extend(request.preprocessing.raw_columns)
        else:
            columns.extend(name for tensor in inputs.tensors for name in tensor.columns)
    columns = list(dict.fromkeys(columns)) + [
        t.column for t in request.output_binding.tensors
    ]
    with _database(target) as db, db.cursor() as cursor:
        if _empty_table(cursor, target) != columns:
            raise ValueError("Doris output columns must match in order.")


def validate_destination(target: Destination, columns: list[str]) -> None:
    if isinstance(target, DorisDestination):
        with _database(target) as db, db.cursor() as cursor:
            fields = _empty_table(cursor, target)
            if not set(columns).issubset(fields):
                raise ValueError("Output columns are missing from the destination.")
    else:
        with closing(_client(target)) as client:
            client.head_bucket(Bucket=target.bucket)


def _sql_value(value):
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (dict, list)):
        return json.dumps(value, allow_nan=False, separators=(",", ":"))
    return value


def _write_doris(target: DorisDestination, folder: Path, manifest):
    import pyarrow.parquet as pq

    # Use the FE SQL endpoint in local Studio. Stream Load redirects to a BE
    # address that need not be reachable from the host running the driver.
    with _database(target) as db, db.cursor() as cursor:
        available = _empty_table(cursor, target)
        for fragment in manifest.fragments:
            with pq.ParquetFile(folder / fragment.name) as reader:
                columns = reader.schema_arrow.names
                if not columns or any(
                    not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", name)
                    or name not in available
                    for name in columns
                ):
                    raise ValueError("Unexpected prediction column.")
                names = ", ".join(f"`{name}`" for name in columns)
                sql = (
                    f"INSERT INTO `{target.table}` ({names}) VALUES ("
                    + ", ".join(["%s"] * len(columns))
                    + ")"
                )
                for batch in reader.iter_batches(batch_size=5000):
                    cursor.executemany(
                        sql,
                        [
                            tuple(_sql_value(row[name]) for name in columns)
                            for row in batch.to_pylist()
                        ],
                    )
        cursor.execute(f"SELECT COUNT(*) FROM `{target.table}`")
        if cursor.fetchone()[0] != manifest.rows:
            raise ValueError("Doris output row count mismatch.")


def _write_s3(target: S3Destination, folder: Path, manifest):
    with closing(_client(target)) as client:
        for fragment in manifest.fragments:
            path = folder / fragment.name
            key = target.prefix + "/" + fragment.name
            with path.open("rb") as stream:
                client.put_object(
                    Bucket=target.bucket,
                    Key=key,
                    Body=stream,
                    Metadata={"sha256": fragment.sha256},
                    IfNoneMatch="*",
                )
            result = client.head_object(Bucket=target.bucket, Key=key)
            if (
                result["ContentLength"] != path.stat().st_size
                or result["Metadata"].get("sha256") != fragment.sha256
            ):
                raise ValueError("S3 fragment verification failed.")
        # Publish membership last. A failed upload cannot masquerade as a complete result.
        client.put_object(
            Bucket=target.bucket,
            Key=target.prefix + "/_manifest.json",
            IfNoneMatch="*",
            ContentType="application/json",
            Body=manifest.model_dump_json().encode(),
        )


def deliver(target: Destination, folder: Path, manifest) -> Delivery:
    if isinstance(target, DorisDestination):
        _write_doris(target, folder, manifest)
    else:
        _write_s3(target, folder, manifest)
    return Delivery(uri=target.uri, rows=manifest.rows, kind=target.kind)
