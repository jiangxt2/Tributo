"""Bounded, explicit Studio previews. Jobs always read from the SDK request."""

import heapq
import os
import re
from contextlib import closing
from dataclasses import replace
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
from pyarrow import fs

from tributo._common.storage_profiles import StorageProfileResolver
from tributo.data._s3 import merge_iceberg_properties, to_pyarrow_s3_kwargs
from tributo.data.contracts.storage import S3Config
from tributo.data.refs import _credential_paths

from .connections import (
    Connection,
    Database,
    Iceberg,
    Local,
    ObjectStore,
    Selection,
    _read,
    resolve_selection,
)
from .platform_store import PlatformStore
from .tributo_platform_worker.contracts import (
    Deployment,
    PlatformError,
    SourceRevision,
    credentials,
    source_target,
)

MAX_ROWS = 100
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")


def target(
    store: PlatformStore, deployment: Deployment, selection: Selection
) -> Connection:
    if selection.managed:
        revision = SourceRevision.model_validate(
            store.read("source", selection.revision)
        )
        config = source_target(deployment, revision)
        return Database(
            kind=config.dialect,
            name=revision.name,
            host=config.host,
            port=config.port,
            database=config.database,
            credential_ref=config.metadata_ref,
        )
    return _read(store, selection.revision)


def _sql(spec: Database, table: str | None, count: int):
    if table is not None and not IDENT.fullmatch(table):
        raise PlatformError("Choose a single table in the selected database.", 422)
    if spec.credential_ref:
        auth = credentials(spec.credential_ref)
        user, password = auth.username, auth.password.get_secret_value()
    else:
        prefix = "TRIBUTO_" + spec.kind.upper()
        user = os.getenv(
            prefix + "_USER",
            {"doris": "root", "clickhouse": "default", "postgresql": "postgres"}[
                spec.kind
            ],
        )
        password = os.getenv(prefix + "_PASSWORD", "")
    params = {
        "host": spec.host,
        "user": user,
        "password": password,
        "connect_timeout": 5,
    }
    if spec.kind == "clickhouse":
        import clickhouse_connect

        with clickhouse_connect.get_client(
            **params,
            port=spec.port or 8123,
            database=spec.database or "default",
            send_receive_timeout=10,
            query_retries=0,
            show_clickhouse_errors=False,
        ) as client:
            if table is None:
                return [
                    row[0]
                    for row in client.query(
                        "SELECT name FROM system.tables WHERE database=currentDatabase() ORDER BY name LIMIT 256"
                    ).result_rows
                ]
            return client.query_arrow(
                f"SELECT * FROM `{table}` LIMIT {count}",
                settings={"max_execution_time": 8},
            )
    if spec.kind == "doris":
        import pymysql

        conn = pymysql.connect(
            **params,
            port=spec.port or 9030,
            database=spec.database,
            read_timeout=10,
            write_timeout=10,
        )
        listing = "SELECT TABLE_NAME FROM information_schema.tables WHERE TABLE_SCHEMA=DATABASE() ORDER BY TABLE_NAME LIMIT 256"
        query = f"SELECT * FROM `{table}` LIMIT {count}"
    else:
        import psycopg

        schema = spec.database_schema or "public"
        conn = psycopg.connect(
            **params,
            port=spec.port or 5432,
            dbname=spec.database,
            options="-c statement_timeout=8000 -c default_transaction_read_only=on",
        )
        listing = f"SELECT table_name FROM information_schema.tables WHERE table_schema='{schema}' ORDER BY table_name LIMIT 256"
        query = f'SELECT * FROM "{schema}"."{table}" LIMIT {count}'
    with closing(conn), conn.cursor() as cur:
        cur.execute(listing if table is None else query)
        if table is None:
            return [row[0] for row in cur.fetchmany(256)]
        rows = cur.fetchmany(count)
        fields = {}
        for i, desc in enumerate(cur.description):
            values = [row[i] for row in rows]
            # Keep the same schema even when the sample has no non-null values.
            code = desc[1]
            types = (
                {
                    1: pa.int8(),
                    2: pa.int16(),
                    3: pa.int32(),
                    4: pa.float32(),
                    5: pa.float64(),
                    8: pa.int64(),
                    9: pa.int32(),
                    10: pa.date32(),
                    12: pa.timestamp("us"),
                }
                if spec.kind == "doris"
                else {
                    16: pa.bool_(),
                    20: pa.int64(),
                    21: pa.int16(),
                    23: pa.int32(),
                    700: pa.float32(),
                    701: pa.float64(),
                    1082: pa.date32(),
                    1114: pa.timestamp("us"),
                }
            )
            if code in ({0, 246} if spec.kind == "doris" else {1700}):
                precision, scale = desc[4], desc[5]
                if precision and scale is not None and 0 <= scale <= precision <= 76:
                    decimal_type = pa.decimal128 if precision <= 38 else pa.decimal256
                    types[code] = decimal_type(precision, scale)
            column = pa.array(values, type=types.get(code))
            fields[desc[0]] = (
                column
                if not pa.types.is_null(column.type)
                else pa.nulls(len(values), pa.string())
            )
        return pa.table(fields)


def _catalog(request):
    from pyiceberg.catalog import load_catalog

    source = request.source
    profile = StorageProfileResolver().resolve(request.storage_profile)
    options = merge_iceberg_properties(
        source.catalog_properties,
        profile=profile,
        source=S3Config.model_validate(source.s3) if source.s3 else None,
    )
    return load_catalog(source.catalog, **options)


def iceberg_table(request, selection: Selection):
    """Read the table metadata without planning a data scan."""
    handle = _catalog(request).load_table(selection.resource.strip())
    snap = (
        handle.snapshot_by_id(selection.snapshot_id)
        if selection.snapshot_id is not None
        else handle.current_snapshot()
    )
    if selection.snapshot_id is not None and snap is None:
        raise PlatformError("Iceberg snapshot was not found.", 422)
    return handle, str(snap.snapshot_id) if snap else None


def resources(store, deployment, selection: Selection, namespace: str = ""):
    spec = target(store, deployment, selection)
    if isinstance(spec, Database):
        return {"tables": _sql(spec, None, 0)}
    if isinstance(spec, Local):
        root = Path(spec.root).resolve(strict=True)
        folder = (root / namespace).resolve(strict=True)
        if not folder.is_relative_to(root) or not folder.is_dir():
            raise PlatformError("Choose a directory inside the connection root.", 422)
        files = heapq.nsmallest(
            257,
            (
                entry.relative_to(root).as_posix()
                for entry in folder.iterdir()
                if not entry.is_symlink()
                and not entry.name.startswith(".")
                and entry.suffix.lower() in (".csv", ".parquet")
                and entry.is_file()
            ),
        )
        return {"tables": files[:256], "truncated": len(files) > 256}
    if isinstance(spec, Iceberg):
        request, _ = resolve_selection(store, deployment, selection)
        catalog = _catalog(request)
        if not namespace:
            return {
                "namespaces": [".".join(n) for n in catalog.list_namespaces()[:256]]
            }
        if not all(IDENT.fullmatch(part) for part in namespace.split(".")):
            raise PlatformError("Invalid namespace.", 422)
        return {"tables": [".".join(n) for n in catalog.list_tables(namespace)[:256]]}
    return {}


def _file(request, spec):
    source = request.source
    if isinstance(spec, Local):
        root = Path(spec.root).resolve()
        path = Path(source.path).resolve()
        if not path.is_relative_to(root):
            raise PlatformError("Choose a file inside the connection root.", 422)
        return fs.LocalFileSystem(), str(path)
    if isinstance(spec, ObjectStore):
        profile = StorageProfileResolver().resolve(spec.storage_profile)
        resolved = replace(
            profile,
            endpoint=spec.endpoint or profile.endpoint,
            region=spec.region or profile.region,
        )
        return fs.S3FileSystem(
            **to_pyarrow_s3_kwargs(resolved)
        ), source.path.removeprefix("s3://")
    return fs.FileSystem.from_uri(source.path)


def read_sample(
    store: PlatformStore, deployment: Deployment, selection: Selection, count: int = 0
):
    if _credential_paths(selection.resource):
        raise PlatformError("Do not embed credentials in dataset paths.", 422)
    spec = target(store, deployment, selection)
    if selection.snapshot_id is not None and not isinstance(spec, Iceberg):
        raise PlatformError("Snapshots are available only for Iceberg.", 422)
    request, ref = resolve_selection(store, deployment, selection)
    snapshot = None
    if isinstance(spec, Database):
        table = _sql(spec, selection.resource.strip(), count)
    elif isinstance(spec, Iceberg):
        handle, snapshot = iceberg_table(request, selection)
        scan = handle.scan(snapshot_id=selection.snapshot_id, limit=count or 1)
        table = scan.to_arrow() if count else scan.projection().as_arrow().empty_table()
    else:
        filesystem, path = _file(request, spec)
        if filesystem.get_file_info(path).type == fs.FileType.Directory:
            candidates = filesystem.get_file_info(
                fs.FileSelector(path, recursive=False)
            )
            path = next(
                f.path
                for f in candidates
                if f.type == fs.FileType.File
                and f.path.lower().endswith("." + selection.format)
            )
            if isinstance(spec, Local) and not Path(path).resolve().is_relative_to(
                Path(spec.root).resolve()
            ):
                raise PlatformError("Choose a file inside the connection root.", 422)
        with filesystem.open_input_file(path) as stream:
            if selection.format == "parquet":
                import pyarrow.parquet as pq

                reader = pq.ParquetFile(stream)
                batch = (
                    next(reader.iter_batches(batch_size=count), None) if count else None
                )
            else:
                import pyarrow.csv as csv

                reader = csv.open_csv(
                    stream, read_options=csv.ReadOptions(block_size=65536)
                )
                batch = next(iter(reader), None) if count else None
            if batch is not None:
                table = pa.Table.from_batches([batch.slice(0, count)])
            else:
                table = (
                    reader.schema_arrow
                    if selection.format == "parquet"
                    else reader.schema
                ).empty_table()
    if len(table.column_names) != len(set(table.column_names)):
        raise PlatformError("Rename duplicate column headers in the input file.", 422)
    return table, request, ref, spec, snapshot


def scalar(value: str, typ: pa.DataType):
    if pa.types.is_string(typ) or pa.types.is_large_string(typ):
        return value
    if pa.types.is_decimal(typ):
        return Decimal(value)
    if pa.types.is_date(typ):
        return date.fromisoformat(value)
    if pa.types.is_timestamp(typ):
        return datetime.fromisoformat(value)
    if pa.types.is_time(typ):
        return time.fromisoformat(value)
    return pc.cast(pa.scalar(value), typ, safe=True).as_py()


def apply_step(table, step):
    kind = step.type
    if kind == "limit":
        return table.slice(0, step.count)
    if kind == "select_columns":
        return table.select(step.columns)
    if kind == "drop_columns":
        return table.drop_columns(step.columns)
    if kind == "rename_columns":
        names = {pair.source: pair.target for pair in step.renames}
        return table.rename_columns(
            [names.get(name, name) for name in table.column_names]
        )
    column = table[step.column]
    if kind in ("cast_column", "fill_null"):
        updated = (
            pc.cast(column, pa.type_for_alias(step.target_type), safe=True)
            if kind == "cast_column"
            else pc.fill_null(column, step.value)
        )
        return table.set_column(
            table.schema.get_field_index(step.column), step.column, updated
        )
    if kind == "filter_null":
        mask = pc.is_null(column)
    elif kind == "filter_not_null":
        mask = pc.is_valid(column)
    elif kind == "filter_isin":
        mask = pc.and_(
            pc.is_valid(column),
            pc.is_in(column, value_set=pa.array(step.values, type=column.type)),
        )
    elif kind == "filter_range":
        mask = pc.and_(
            pc.greater_equal(column, step.low), pc.less_equal(column, step.high)
        )
    elif kind == "filter_comparison":
        mask = {
            "lt": pc.less,
            "lte": pc.less_equal,
            "gt": pc.greater,
            "gte": pc.greater_equal,
        }[step.operator](column, step.value)
    else:
        mask = (pc.equal if kind == "filter_eq" else pc.not_equal)(column, step.value)
    return table.filter(mask)
