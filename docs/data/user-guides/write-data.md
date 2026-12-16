# Write bounded data

Use `WriteGateway` to validate a write and delegate it to the selected native
engine. This API requires a typed handle produced by ingestion or another
documented engine boundary.

## Run a complete file or table round-trip

Use the [read and write example](read-data.md#run-a-complete-read-and-write-example)
for CSV, Parquet, and Iceberg. It creates the input, writes it through the
gateway, reads the result, and compares all eight rows. The example uses
`WriteMode.OVERWRITE` on fresh file targets and on a table in a new Iceberg
catalog.

Generate the input and run the write locally from the installed source release:

```bash
uv run --locked --no-sync python docs/examples/doc_code/create_quickstart_data.py
uv run --locked --no-sync python docs/examples/doc_code/local_data.py \
  tributo-quickstart/input.parquet tributo-quickstart/write-guide-output
```

Check that the receipt reports `committed=True`. Use a fresh output path for
this example because it selects overwrite. Read the output Parquet files
back to verify all eight rows.

```{literalinclude} ../../examples/doc_code/local_data.py
:language: python
:pyobject: write_local_parquet
```

## Select a verified combination

Ray bindings cover different target and dependency combinations.
Parquet, CSV, and Iceberg also expose different mode and option sets.
Call `WriteGateway.plan()` when you need to inspect the selected descriptor
before execution.

The explicit gateway can support `APPEND` where the native engine contract is
verified. Mode support is defined by the selected native Binding's capability
descriptor; there is no format-specific compatibility facade that changes that
boundary.

## Create an Iceberg table

The built-in Iceberg binding supports `WriteMode.CREATE`, which requires a
new table, and can create a missing table on `APPEND` or `OVERWRITE`. Create
the catalog namespace before writing. For catalogs other than REST, the
binding writes the dataset once with Ray Data, then publishes the new table
and its first data snapshot in one PyIceberg transaction. This path requires
at least one output row.

Iceberg REST catalogs create the table through the server before Ray's
native Iceberg write. The server can choose the table location. Batch
inference uses the known result schema when the model's output shapes,
types, and retained columns determine a complete Iceberg schema. If the
schema is incomplete, Ray may sample the dataset to infer it. A write
failure can leave the newly created table without data.

The binding creates tables without partitioning or a sort order on local or
S3 storage. Set `options["create_kwargs"]` to supply `location` and string
`properties`. For the atomic path, the table location defaults to the table
name under its namespace location, or under the namespace directory in the warehouse.
Ray workers need write access to the table's `data` directory or to the
configured `write.data.path`. PyIceberg reads the Parquet files from the same
directory. Prepare partitioned or sorted tables in the catalog before writing.

If another writer creates the target concurrently, the write fails with a
conflict. If the commit outcome is ambiguous, reconcile the catalog and
snapshot before retrying. The binding retains the output files in that case.

## Append a Ray Dataset to ClickHouse

Start with the [database round-trip](#run-a-database-round-trip) to supply a
Dataset and target table before adapting the request below.

Install the connector selected by the lock with
`uv sync --locked --no-dev --extra clickhouse`, then use the same
`WriteGateway` boundary as other native writers. The target URI must contain no
credentials. Pass the password as an environment-variable reference so it does
not enter plans, digests, receipts, or logs.

```python
from tributo.data import RayDataHandle
from tributo.data.writing import WriteMode, WriteRequest, default_write_gateway

request = WriteRequest(
    engine="ray",
    target_kind="clickhouse",
    target="clickhouse://ch.example:8123/analytics/inference_results",
    binding_id="tributo.ray.clickhouse",
    mode=WriteMode.APPEND,
    runtime_options={
        "user": "writer",
        "credential_ref": "env://CLICKHOUSE_PASSWORD",
    },
)
receipt = default_write_gateway().execute(request, RayDataHandle(dataset))
```

This adapter supports append to an existing table only. ClickHouse writes have
no Tributo exactly-once guarantee; an ambiguous native write fails closed.

## Write a Ray Dataset to Doris

Install `ray-doris` with `uv sync --locked --no-dev --extra mysql`. Use a
credential-free Doris target URI whose port is the FE HTTP port. The password
reference names an environment variable available to the driver and Ray workers.

```python
from tributo.data import RayDataHandle
from tributo.data.writing import WriteMode, WriteRequest, default_write_gateway

request = WriteRequest(
    engine="ray",
    target_kind="doris",
    target="doris://fe.example:8030/analytics/results",
    binding_id="tributo.ray.doris",
    mode=WriteMode.APPEND,
    options={"operation": "upsert", "mysql_port": 9030},
    runtime_options={"user": "writer", "credential_ref": "env://DORIS_PASSWORD"},
)
receipt = default_write_gateway().execute(request, RayDataHandle(dataset))
```

`operation` defaults to `load`; `upsert` requires a Unique Key table and
`partial_update` requires a Merge-on-Write Unique Key table. The connector
validates the table and schema and chooses the required format. Tables must
already exist. The binding forwards its declared batching, connection, TLS,
redirect, and Stream Load options to `ray-doris`; inspect `plan()` for the
supported option names. Redirect hosts and ports must be included in the allowed
lists when the FE redirects to a different endpoint.

For a confirmed success, `rows_written` and `bytes_written` contain Doris
loaded rows and uploaded bytes; receipt metadata includes batch, attempted and
filtered row counts. A publish timeout means Doris completed the load, but
visibility may be delayed. Wait or check visibility; do not resubmit the write.
The same applies when some batches succeeded and others returned publish
timeouts. For an uncertain batch outcome or a Ray worker crash,
`WriteAmbiguousError` requires callers to reconcile what was written before
deciding whether to retry. Known failures raise `WriteBindingError`. Multiple
batches can partially succeed even when a failure is known, so callers must
reconcile the target before retrying the dataset. The connector disables Ray
write-task retries; no whole-dataset atomicity or exactly-once guarantee is
provided.

## Interpret the receipt

`WriteReceipt.committed` reports the binding's terminal result. Row and byte
counts can be absent when the native API does not return them. The receipt does
not promise a fixed fragment count, exclusive create, or an engine-specific
snapshot unless the binding contract states it.

## Run a database round-trip

Save {download}`database_roundtrip.py <../../examples/doc_code/database_roundtrip.py>`
and {download}`data_roundtrip.py <../../examples/doc_code/data_roundtrip.py>` in
the same directory. Use an existing database and a user permitted to create,
write, and read a sample table. Choose a new table name for each execution.
The program leaves the table and data available for inspection.

Install the ClickHouse connector, then supply your server's host and database
when running the example.

```bash
python -m pip install "tributo[clickhouse]==2.3.0" "ray==2.59.0" "ray-clickhouse==1.2"
python database_roundtrip.py clickhouse --host clickhouse.example \
  --database default --table tributo_example
```

The program creates a MergeTree table, appends eight rows, and reads them
back with a read-only query. Supply `TRIBUTO_CLICKHOUSE_USER` and
`TRIBUTO_CLICKHOUSE_PASSWORD` through the environment when required.

Supply reachable Doris FE MySQL and HTTP endpoints when running the example.
Set `DORIS_BE_HOST` to the backend IP or hostname returned by the FE's
redirect. Repeat the redirect options for each backend that may receive a
load.

```bash
python -m pip install "tributo[mysql]==2.3.0" "ray==2.59.0" "ray-doris==2.0"
python database_roundtrip.py doris --host doris-fe.example \
  --database analytics --table tributo_example --mysql-port 9030 --http-port 8030 \
  --redirect-host "$DORIS_BE_HOST" --redirect-port 8040
```

The program creates a single-replica Duplicate Key table for the example,
loads eight rows, and reads them back. Supply `TRIBUTO_DORIS_USER` and
`TRIBUTO_DORIS_PASSWORD` through the environment when required. The Ray workers
must be able to reach both the FE and BE endpoints used for Stream Load.

Both commands must report `committed=True; rows_written=8` and
`Read back 8 rows. IDs and values match.` Use `--profile cluster` when
submitting the program through Ray Jobs. Make the same code and credentials
available to the job and workers.
