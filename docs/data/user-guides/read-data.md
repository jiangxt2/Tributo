# Read bounded data

Use the ingestion gateway when a workflow needs Ray Data input.

## Run a complete read and write example

Use Python 3.12 and the published Tributo 2.1.0 package. Save
{download}`data_roundtrip.py <../../examples/doc_code/data_roundtrip.py>` in an
empty working directory. The program creates eight rows, writes them through
`WriteGateway`, then reads them through `open_ingestion` and checks every
value.

```bash
python -m pip install "tributo[data]==2.1.0" "ray==2.59.0" "pyiceberg[sql-sqlite]"
python data_roundtrip.py files --output ./file-example
python data_roundtrip.py iceberg --output ./iceberg-example
```

The file example creates separate Parquet and CSV directories. The Iceberg
example creates a SQL catalog backed by SQLite and a local warehouse. Each
format must print `Read back 8 rows. IDs and values match.` Use a new output
path for every run.

Choose an unused prefix in an S3 bucket that you can read and write, then run
the same file example.

```bash
python data_roundtrip.py files --output s3://your-bucket/tributo-example
```

Provide AWS credentials through the runtime's IAM identity or its environment.
Set `AWS_REGION` for the bucket. For an S3-compatible service, set
`S3_ENDPOINT` to its HTTP(S) endpoint. A cluster submission uses
`--profile cluster`, and its workers must share the same storage access.

## Read local Parquet with Ray Data

From the installed source release, generate example data and run the local
read and copy:

```bash
uv run --locked --no-sync python docs/examples/doc_code/create_quickstart_data.py
uv run --locked --no-sync python docs/examples/doc_code/local_data.py \
  tributo-quickstart/input.parquet tributo-quickstart/data-guide-output
```

Check the printed schema for `message_count`, `call_duration`, and `label`.
The quickstart includes the [expected write result](../../getting-started/quickstart.md#inspect-the-result).

```{literalinclude} ../../examples/doc_code/local_data.py
:language: python
:pyobject: read_local_parquet
```

The caller owns the open result and closes it. The receipt describes the
selected provider, binding, engine, source identity, and transform decision
without containing credentials.

## Migrate legacy flat source configuration

Replace `load_ray_dataset_from_config()` with
`load_ray_dataset_from_source()` and pass a canonical source dictionary.
Replace `load_dataframe_from_config()` with the same call followed by
`.to_pandas()` when the result fits in driver memory.

The old loader treated `{"type": "csv", "path": "train.parquet"}` without
`format` as Parquet. Use an explicit Parquet source to keep that behavior.
For actual CSV files that used `format: csv`, set `type: csv` and omit
`format`.

```python
from tributo.data import ParquetSourceConfig, resolve_provider
from tributo.training.data_loader import load_ray_dataset_from_source

# Load a Ray Dataset via the ingestion gateway.
dataset = load_ray_dataset_from_source({"type": "parquet", "path": "train.parquet"})

# Select a Provider when replacing resolve_provider(LegacySourceInput(...)).
provider = resolve_provider(ParquetSourceConfig(path="train.parquet"))
```

- For `type: s3`, move the old `uri` to `path` and use `type: parquet` or
  `type: csv` according to the file format. The old default was Parquet.
  Carry over any existing `s3` settings and `columns` on the file source.
- For ClickHouse and Doris queries, use `type: sql` and set `dialect` to
  `clickhouse` or `doris`. For ClickHouse, drop the `ch_` prefix from
  connection fields. Map `ch_sql` to `sql` and `ch_sql_params` to `params`.
  Use `table` for structured PostgreSQL reads.
- For Iceberg, use `type: iceberg` with the existing catalog and table settings.
  For third-party sources, construct `ProviderSourceConfig` with the registered
  provider ID, URI, and provider-specific options.

Use the corresponding typed source model wherever custom code used
`LegacyConfigNormalizer`. The canonical SQL path resolves runtime connection
settings through the selected Provider. Remove `TRIBUTO_DATA_BACKEND` from the
job environment and migrate the source dictionary separately.

## Migrate from Daft

Replace `engine="daft"` with `engine="ray"` and consume the returned
`RayDataHandle`. The `data-daft` extra, Daft bindings, `DaftDataFrameHandle`,
and the `tributo.daft_to_ray` adapter are no longer available. Check the
selected Ray binding's capabilities: for example, the PostgreSQL binding
rejects parallel shard requirements and supports a single read.

## Choose a source and verify the read

Use built-in source models for Parquet, CSV, Iceberg, and structured SQL paths.
Use `ProviderSourceConfig` for a versioned third-party provider. Check the
[support matrix](../../reference/support-matrix.md) because adapter discovery
alone is not verification evidence.

For cloud files, set the path to an existing `s3://` object or prefix and give
the Ray workers access through their runtime identity or a named storage
profile. Use `CsvSourceConfig` to set CSV options and `IcebergSourceConfig` to
select a catalog and table. Inspect the schema and read actual rows inside
the open result's lifetime.

Built-in Hive reads have been removed. Configurations using the `tributo.hive`
provider or `hive` alias and the `hive-ray` installation extra must be replaced
by a separately installed integration. A future Ray Data `read_hive` integration
requires a separate review of the released API and compatibility.

## Read a Doris table with Ray Data

The [database round-trip example](write-data.md#run-a-database-round-trip)
creates a real table, writes sample rows, and verifies the read using the
same gateway. Use it first when setting up the connection.

Install the `mysql` extra for the Ray Doris Binding, then use the Doris-only
typed read options:

```python
from tributo.data import (
    IngestionRequest,
    RayReadTaskOptions,
    SqlSourceConfig,
    open_ingestion,
)

source = SqlSourceConfig(
    dialect="doris",
    host="doris-fe.example",
    database="analytics",
    table="events",
    tablet_size=128,
    on_query_plan_error="error",
    ray_remote_args=RayReadTaskOptions(
        num_cpus=1,
        scheduling_strategy="SPREAD",
        max_retries=3,
    ),
)

with open_ingestion(IngestionRequest(source=source, engine="ray")) as result:
    dataset = result.handle.dataset
```

`tablet_size` and `on_query_plan_error` are delegated to `ray-doris`. Tributo
validates the Doris dialect and forwards only the typed Ray task subset:
`num_cpus`, `scheduling_strategy="SPREAD"`, and non-negative `max_retries`.
Other SQL dialects and arbitrary Ray resource dictionaries are rejected. The
Ray Doris route remains adapter-only until its real-database conformance gate
is satisfied.

## Read a ClickHouse table with Ray Data

Run `uv sync --locked --no-dev --extra clickhouse` in the source checkout,
then select Ray explicitly. The lock selects the stable version
`ray-clickhouse==1.2`; see the installation requirements in the
[installation guide](../../getting-started/installation.md).

```python
from tributo.data import (
    IngestionRequest,
    ReadOptions,
    SqlPartitioning,
    SqlSourceConfig,
    open_ingestion,
)

source = SqlSourceConfig(
    dialect="clickhouse",
    host="clickhouse.example",
    database="analytics",
    table="events",
    columns=["id", "category"],
    partitioning=SqlPartitioning(mode="auto", num_partitions=8),
)

request = IngestionRequest(
    source=source,
    engine="ray",
    read_options=ReadOptions(
        batch_size=32_768,
        target_split_size_bytes=32 * 1024 * 1024,
        concurrency=4,
    ),
)
with open_ingestion(request) as result:
    dataset = result.handle.dataset
```

`single` maps to one streaming ClickHouse query, `auto` requests physical
partition splitting, and `parallel` maps its one declared integer column to
range splitting. When both `partitioning` and `read_options.target_parallelism`
are omitted, regular views and Distributed tables use a single query and
eligible direct MergeTree-family tables use physical partition splitting.
Explicit partition and range splitting require an eligible direct
MergeTree-family table. `batch_size` and `target_split_size_bytes` become the
connector's row and byte block targets.

## Read a ClickHouse query with Ray Data

Set `sql` instead of `table` for a trusted, single read-only query. Named
scalar parameters use the connector's client-side `%(name)s` syntax. List,
tuple, and mapping parameter values are rejected:

```python
source = SqlSourceConfig(
    dialect="clickhouse",
    host="clickhouse.example",
    database="analytics",
    sql="SELECT category, count() AS event_count FROM events WHERE id >= %(min_id)s GROUP BY category",
    params={"min_id": 100},
)
with open_ingestion(IngestionRequest(source=source, engine="ray")) as result:
    dataset = result.handle.dataset
```

The connector accepts its documented SELECT/WITH subset with unique simple
result column aliases and enforces `readonly=1`. It discovers the schema and
uses one data-read task; metadata requests and the data read do not share a
snapshot. Put projection, filtering and ordering in the query: `columns` and
non-single partitioning are not supported for query reads. Tributo applies
subsequent ingestion transforms in Ray, without rewriting the query. SQL text
and parameter values remain in runtime options; plans and receipts use digests.

## Read a Doris query with Ray Data

The Ray Doris route accepts a trusted query through `SqlSourceConfig.sql` with
`ray-doris>=2.0`. Use fully qualified table names: an optional configured database
identifies the source but is not selected as the query's default database. The
caller must provide a single read-only query and an appropriately restricted
database account; the connector does not
classify SQL or check the number of statements.

```python
source = SqlSourceConfig(
    dialect="doris",
    host="doris-fe.example",
    database="analytics",
    sql="SELECT category, COUNT(*) AS total FROM analytics.events GROUP BY category",
)
```

Query reads use one MySQL task. Parameters, source columns, Flight and parallel
partitioning are not supported for this route; put projection in the query.
Subsequent ingestion transforms run in Ray. Schema discovery or retries can
execute the query again. The connector infers result types from MySQL metadata;
types with ambiguous metadata can require an explicit connector schema, which
this Tributo route does not currently expose.

## Filter Doris and ClickHouse reads at the source

Use the existing structured Transform pipeline. The Ray bindings forward a
supported leading filter prefix to `ray-doris` or `ray-clickhouse`; callers do
not provide database-specific SQL.

```python
from tributo.data import FilterComparison, FilterIsIn, TransformPipeline

request = IngestionRequest(
    source=source,
    engine="ray",
    transforms=TransformPipeline(
        steps=(
            FilterComparison(column="id", operator="gte", value=9900),
            FilterIsIn(column="category", values=("east", "west")),
        )
    ),
)
with open_ingestion(request) as result:
    decisions = result.receipt.transform_decisions
    rows = result.handle.dataset.take_all()
```

The complete pipeline is validated against the source-projected schema before
filtered reader creation. Schema discovery uses metadata without fetching a
sample; the final filtered reader must expose the same input schema.

| Input and predicate | Source compilation |
| --- | --- |
| Integer column and integer scalar | Equality, inequality, ordered comparison, inclusive range, and IN |
| Float64 column with finite float scalars or integer scalars within the exact Float64 integer range | Equality, inequality, ordered comparison, inclusive range, and IN |
| Boolean column and Boolean scalar | Equality, inequality, and IN |
| UTF-8 string column and string scalar | Equality, inequality, and IN; compare the textual output while preserving NULL |
| NULL / non-NULL and empty IN | IS NULL / IS NOT NULL; empty IN is always false |
| Other type/operator combinations | Ray residual execution |

The first unsupported filter or non-filter transform ends the pushdown prefix.
Later filters remain in their original position. This includes filters after
projection, rename, cast, null filling, or limit. Float32, Decimal, date/time
comparisons, string ordering, and implicit scalar coercion remain residual.
Existing source column projections are not widened to admit a missing field.

```{warning}
Ray 2.59.0 can fail with `UnicodeEncodeError` when a residual expression
such as `text == "中文"` puts a Unicode literal in an operator's metric
tag. [Ray issue #67230](https://github.com/ray-project/ray/issues/67230) tracks
this limitation. A supported leading filter executed by the database avoids
that particular Ray Filter, while residual filters after projection, cast,
or limit can still fail. Keep the original transform order when planning reads.
```

Each receipt decision retains its original ordinal. `exact` means the source
enforces that step and Ray does not repeat it; `none` means Ray still executes
it. A credential-free diagnostic explains the boundary. Receipts do not contain
generated SQL or parameter values. Query planning, authentication, and read
errors propagate; a failed filtered read is not retried with its filter removed.

The owned `database-filter` CI suite uses one Docker Ray node with a real
ClickHouse instance or Doris FE/BE pair. It observes successful real driver
execution calls and checks the native Dataset output without a Ray residual
filter. SQL drivers, connections, and data responses are not mocked. Evidence
includes the source snapshot, versions, SQL execution trace, exact ordinals,
and results; skips or missing evidence fail validation. Index pruning and
elapsed-time improvements are separate performance observations.

Run the same controlled validation locally:

```bash
./scripts/run_database_filter_it.sh --database clickhouse
./scripts/run_database_filter_it.sh --database doris
```

The lifecycle uses a unique Compose project, locked dependencies and pinned
images. It retains evidence and removes only its own service resources.

```{warning}
Do not place passwords, tokens, signed query strings, or URI user information
in a source that can appear in a receipt or log. Use the source's environment,
IAM, or storage-profile mechanism.
```
