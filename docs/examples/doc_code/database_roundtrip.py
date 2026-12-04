"""Create a demo table, append eight rows, and read them through Tributo."""

from __future__ import annotations

import argparse
import os
import re

import pyarrow as pa
import ray
from data_roundtrip import ROWS, read_back

from tributo.data import RayDataHandle, SqlSourceConfig, WriteMode
from tributo.data.writing import WriteRequest, default_write_gateway


def database_roundtrip(args: argparse.Namespace) -> None:
    for value in (args.database, args.table):
        if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", value) is None:
            raise ValueError(
                "Use simple SQL identifiers for the example database and table"
            )
    password_env = f"TRIBUTO_{args.dialect.upper()}_PASSWORD"
    user = os.environ.get(
        f"TRIBUTO_{args.dialect.upper()}_USER",
        "default" if args.dialect == "clickhouse" else "root",
    )
    password = os.environ.get(password_env, "")
    http_port = args.http_port or (8123 if args.dialect == "clickhouse" else 8030)
    mysql_port = args.mysql_port
    options: dict[str, object]
    if args.dialect == "clickhouse":
        import clickhouse_connect

        connection = clickhouse_connect.get_client(
            host=args.host, port=http_port, username=user, password=password
        )
        try:
            connection.command(
                f"CREATE TABLE {args.database}.{args.table} "
                "(id Int64, category String) ENGINE=MergeTree ORDER BY id"
            )
        finally:
            connection.close()
        options = {}
    else:
        import pymysql

        connection = pymysql.connect(
            host=args.host, port=mysql_port, user=user, password=password
        )
        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    f"CREATE TABLE {args.database}.{args.table} "
                    "(id BIGINT NOT NULL, category VARCHAR(16)) DUPLICATE KEY(id) "
                    "DISTRIBUTED BY HASH(id) BUCKETS 1 PROPERTIES('replication_num'='1')"
                )
        finally:
            connection.close()
        options = {"mysql_port": mysql_port, "operation": "load"}
        if args.redirect_host:
            options["redirect_hosts"] = args.redirect_host
        if args.redirect_port:
            options["redirect_ports"] = args.redirect_port
    request = WriteRequest(
        engine="ray",
        target_kind=args.dialect,
        target=f"{args.dialect}://{args.host}:{http_port}/{args.database}/{args.table}",
        mode=WriteMode.APPEND,
        options=options,
        runtime_options={
            "user": user,
            **(
                {"credential_ref": f"env://{password_env}"}
                if password_env in os.environ
                else {}
            ),
        },
    )
    receipt = default_write_gateway().execute(
        request, RayDataHandle(ray.data.from_arrow(pa.Table.from_pylist(ROWS)))
    )
    if not receipt.committed or receipt.rows_written != len(ROWS):
        raise RuntimeError("Expected a confirmed eight-row write")
    print(f"{args.dialect} committed=True; rows_written={receipt.rows_written}.")
    read_back(
        SqlSourceConfig(
            dialect=args.dialect,
            host=args.host,
            port=http_port if args.dialect == "clickhouse" else mysql_port,
            database=args.database,
            sql=f"SELECT id, category FROM {args.database}.{args.table}",
            user=user,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dialect", choices=("clickhouse", "doris"))
    parser.add_argument("--host", required=True)
    parser.add_argument("--database", required=True)
    parser.add_argument("--table", required=True)
    parser.add_argument("--http-port", type=int)
    parser.add_argument("--mysql-port", type=int, default=9030)
    parser.add_argument("--redirect-host", action="append", default=[])
    parser.add_argument("--redirect-port", type=int, action="append", default=[])
    parser.add_argument("--profile", choices=("local", "cluster"), default="local")
    args = parser.parse_args()
    if args.profile == "local":
        ray.init(address="local", num_cpus=2, include_dashboard=False)
    else:
        ray.init(address="auto")
    try:
        database_roundtrip(args)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
