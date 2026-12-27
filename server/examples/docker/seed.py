"""Prepare isolated Covertype fixtures. Never drop tables or overwrite user data."""

import io
import sys
import tempfile
from pathlib import Path

import boto3
import clickhouse_connect
import pyarrow.parquet as pq
import pymysql
from botocore.config import Config
from environment import BUCKET, CATALOG, ENDPOINT, WAREHOUSE, configure
from tributo_server.examples import COVER, SPLITS, prepare

DB = "studio"
NAMES = ["row_id", *COVER, "elevation", "label", "positive"]


def data(root):
    folder = prepare(root, False, False)
    for name, (start, end) in SPLITS.items():
        table = pq.read_table(folder / f"{name}.parquet")
        if name == "inference":
            truth = pq.read_table(folder / "truth.parquet")
            assert table["row_id"].equals(truth["row_id"])
            for key in ("label", "positive"):
                table = table.append_column(key, truth[key])
        table = table.select(NAMES)
        assert table.num_rows == end - start
        yield name, table


def check_counts(name, table, count, unique):
    if count != len(table) or unique != count:
        raise RuntimeError(
            f"{name}: expected {len(table)} distinct rows, found {unique} of {count}"
        )
    print(name, count, "rows, all IDs unique", flush=True)


def doris(values, parts, *, preserve_float32=False):
    # MySQL text output for Doris FLOAT can move values across tree thresholds.
    # The cross-store fixture must round-trip to the exact source float32.
    feature_type = "DOUBLE" if preserve_float32 else "FLOAT"
    with pymysql.connect(
        host="127.0.0.1",
        port=19030,
        user="root",
        connect_timeout=6,
        read_timeout=75,
        autocommit=True,
    ) as admin:
        with admin.cursor() as cur:
            cur.execute("CREATE DATABASE IF NOT EXISTS studio")
            cur.execute(
                "CREATE USER IF NOT EXISTS 'studio'@'%%' IDENTIFIED BY %s",
                (values["DORIS_SECRET"],),
            )
            cur.execute("GRANT SELECT_PRIV ON studio.* TO 'studio'@'%'")
            ddl = ", ".join(
                f"`{c}` {'BIGINT' if c in ('label', 'positive') else 'INT' if c == 'row_id' else feature_type} NOT NULL"
                for c in NAMES
            )
            for name, table in parts:
                target = f"studio.`{name}`"
                cur.execute(
                    f'CREATE TABLE IF NOT EXISTS {target} ({ddl}) UNIQUE KEY(`row_id`) DISTRIBUTED BY HASH(`row_id`) BUCKETS 3 PROPERTIES("replication_num"="1")'
                )
                cur.execute(f"SELECT count(*) FROM {target}")
                if not cur.fetchone()[0]:
                    for batch in table.to_batches(max_chunksize=8000):
                        cur.executemany(
                            f"INSERT INTO {target} VALUES ("
                            + ",".join(["%s"] * len(NAMES))
                            + ")",
                            list(
                                zip(
                                    *(c.to_pylist() for c in batch.columns), strict=True
                                )
                            ),
                        )
    with pymysql.connect(
        host="127.0.0.1",
        port=19030,
        user="studio",
        password=values["DORIS_SECRET"],
        database=DB,
        connect_timeout=6,
        read_timeout=30,
    ) as conn:
        with conn.cursor() as cur:
            for name, table in parts:
                cur.execute(f"SELECT count(*),count(distinct row_id) FROM `{name}`")
                check_counts("Doris " + name, table, *cur.fetchone())


def clickhouse(values, parts):
    with clickhouse_connect.get_client(
        host="127.0.0.1",
        port=18123,
        username="studio",
        password=values["CLICKHOUSE_SECRET"],
        database=DB,
    ) as client:
        for name, table in parts:
            ddl = ", ".join(
                f"`{c}` {'Int64' if c in ('label', 'positive') else 'Int32' if c == 'row_id' else 'Float32'}"
                for c in NAMES
            )
            client.command(
                f"CREATE TABLE IF NOT EXISTS `{name}` ({ddl}) ENGINE = MergeTree ORDER BY row_id"
            )
            if not client.command(f"SELECT count() FROM `{name}`"):
                client.insert_arrow(name, table)
            check_counts(
                "ClickHouse " + name,
                table,
                *client.query(
                    f"SELECT count(),uniqExact(row_id) FROM `{name}`"
                ).first_row,
            )


def s3(values, parts):
    client = boto3.client(
        "s3",
        endpoint_url=ENDPOINT,
        region_name="us-east-1",
        aws_access_key_id=values["S3_USER"],
        aws_secret_access_key=values["S3_SECRET"],
        config=Config(s3={"addressing_style": "path"}),
    )
    if BUCKET not in {b["Name"] for b in client.list_buckets()["Buckets"]}:
        client.create_bucket(Bucket=BUCKET)
    for name, table in parts:
        path = f"parquet/{name}.parquet"
        if not client.list_objects_v2(Bucket=BUCKET, Prefix=path)["KeyCount"]:
            buf = io.BytesIO()
            pq.write_table(table, buf, compression="zstd", row_group_size=10000)
            client.put_object(
                Bucket=BUCKET, Key=path, Body=buf.getvalue(), IfNoneMatch="*"
            )
        actual = pq.read_table(
            io.BytesIO(client.get_object(Bucket=BUCKET, Key=path)["Body"].read())
        )
        assert actual.equals(table)
        check_counts("S3 " + path, table, len(actual), len(actual["row_id"].unique()))
    client.close()


def iceberg(values, parts):
    from pyiceberg.catalog import load_catalog

    catalog = load_catalog(
        "studio",
        type="rest",
        uri=CATALOG,
        warehouse="default_catalog",
        **{
            "s3.endpoint": ENDPOINT,
            "s3.access-key-id": values["S3_USER"],
            "s3.secret-access-key": values["S3_SECRET"],
            "s3.region": "us-east-1",
        },
    )
    catalog.create_namespace_if_not_exists(DB)
    for name, table in parts:
        key = f"{DB}.{name}"
        obj = catalog.create_table_if_not_exists(key, schema=table.schema)
        if not obj.current_snapshot():
            obj.append(table)
        fresh = catalog.load_table(key)
        actual = fresh.scan().to_arrow()
        assert fresh.location().startswith(WAREHOUSE + "/")
        assert actual.sort_by("row_id").equals(
            table.sort_by("row_id"), check_metadata=False
        )
        check_counts(
            "Iceberg " + key, table, len(actual), len(actual["row_id"].unique())
        )


if __name__ == "__main__":
    tasks = {"doris": doris, "clickhouse": clickhouse, "s3": s3, "iceberg": iceberg}
    values = configure()
    with tempfile.TemporaryDirectory() as directory:
        parts = list(data(Path(directory)))
        for task in sys.argv[1:] or tasks:
            tasks[task](values, parts)
