"""Bounded read-only source discovery with deployment credentials."""

from collections.abc import Sequence
from contextlib import closing, suppress
from typing import Any, cast

from pydantic import ValidationError

from .tributo_platform_worker.contracts import (
    Column,
    PlatformError,
    SourceTarget,
    credentials,
)

_TIMEOUT = 5
_MAX_RESULTS = 256


def _query(
    target: SourceTarget,
    doris_sql: str,
    clickhouse_sql: str,
    params: tuple[str | int, ...] = (),
) -> Sequence[Sequence[Any]]:
    auth = credentials(target.metadata_ref)
    try:
        if target.dialect == "doris":
            import pymysql

            with (
                closing(
                    pymysql.connect(
                        host=target.host,
                        port=target.port,
                        database=target.database,
                        user=auth.username,
                        password=auth.password.get_secret_value(),
                        connect_timeout=_TIMEOUT,
                        read_timeout=_TIMEOUT,
                        write_timeout=_TIMEOUT,
                    )
                ) as connection,
                connection.cursor() as cursor,
            ):
                cursor.execute(doris_sql, params)
                return cast(Sequence[Sequence[Any]], cursor.fetchmany(_MAX_RESULTS + 1))
        import clickhouse_connect

        with clickhouse_connect.get_client(
            host=target.host,
            port=target.port,
            database=target.database,
            username=auth.username,
            password=auth.password.get_secret_value(),
            connect_timeout=_TIMEOUT,
            send_receive_timeout=_TIMEOUT,
            query_retries=0,
            show_clickhouse_errors=False,
        ) as client:
            return client.query(
                clickhouse_sql,
                parameters=params,
                settings={"max_execution_time": _TIMEOUT},
            ).result_rows
    except Exception:
        raise PlatformError(
            "The source metadata query failed. Check connectivity and metadata permissions.",
            502,
        ) from None


def check_connection(target: SourceTarget) -> None:
    _query(target, "SELECT 1", "SELECT 1")


def _bounded(rows: Sequence[Sequence[Any]]) -> Sequence[Sequence[Any]]:
    if len(rows) > _MAX_RESULTS:
        raise PlatformError("Too many results. Narrow the search by name.")
    return rows


def list_tables(target: SourceTarget, prefix: str = "") -> list[str]:
    return [
        str(row[0])
        for row in _bounded(
            _query(
                target,
                "SELECT TABLE_NAME FROM information_schema.TABLES WHERE TABLE_SCHEMA = %s "
                "AND LEFT(TABLE_NAME, %s) = %s ORDER BY TABLE_NAME LIMIT 257",
                "SELECT name FROM system.tables WHERE database = %s "
                "AND left(name, %s) = %s ORDER BY name LIMIT 257",
                (target.database, len(prefix), prefix),
            )
        )
    ]


def list_columns(
    target: SourceTarget,
    table: str,
    *,
    prefix: str = "",
    selected: tuple[str, ...] = (),
) -> tuple[Column, ...]:
    if selected:
        placeholders = ", ".join(["%s"] * len(selected))
        doris_filter = f"COLUMN_NAME IN ({placeholders})"
        clickhouse_filter = f"name IN ({placeholders})"
        params: tuple[str | int, ...] = (target.database, table, *selected)
    else:
        doris_filter = "LEFT(COLUMN_NAME, %s) = %s"
        clickhouse_filter = "left(name, %s) = %s"
        params = (target.database, table, len(prefix), prefix)
    rows = _bounded(
        _query(
            target,
            "SELECT COLUMN_NAME, COLUMN_TYPE, IS_NULLABLE FROM information_schema.COLUMNS "
            f"WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s AND {doris_filter} "
            "ORDER BY ORDINAL_POSITION LIMIT 257",
            "SELECT name, type FROM system.columns "
            f"WHERE database = %s AND table = %s AND {clickhouse_filter} "
            "ORDER BY position LIMIT 257",
            params,
        )
    )
    if not rows:
        if prefix or selected:
            return ()
        raise PlatformError("No visible columns for the selected table.", 404)
    columns = []
    for name, kind, *flags in rows:
        nullable = None
        if target.dialect == "doris" and flags:
            nullable = {"YES": True, "NO": False}.get(str(flags[0]).upper())
        elif target.dialect == "clickhouse":
            data_type = str(kind).strip()
            if data_type.startswith("LowCardinality("):
                data_type = data_type[len("LowCardinality(") :].lstrip()
            if data_type.startswith("Nullable("):
                nullable = True
            elif not data_type.startswith("SimpleAggregateFunction("):
                nullable = False
        with suppress(ValidationError):
            columns.append(Column(name=name, type=kind, nullable=nullable))
    if not columns and not (prefix or selected):
        raise PlatformError("The selected table has no supported column names.", 422)
    return tuple(columns)
