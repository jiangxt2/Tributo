# Data

The preceding runtime baseline in the
[support matrix](../reference/support-matrix.md) passed focused local/S3
read/write gates on Linux arm64. The statuses below
retain the implemented routes' validation boundaries; these focused checks do
not certify every data source or platform on the new runtime combination.

Tributo has one bounded-ingestion control path, an engine-neutral transform
contract, and a native-write control path. Ray Data or an installed
binding owns physical data movement.

The annotated consumer requests, handles, receipts, Gateway APIs, and Transform
IR have stable compatibility guarantees. Individual source routes, modes,
options, and native execution behavior retain the boundaries listed in the
support matrix and user guides. Provider and Binding extension APIs have their
own versioned contracts.

## Start with a task

```{toctree}
:maxdepth: 1

key-concepts
user-guides/read-data
user-guides/write-data
```

See the generated [Data API reference](../reference/api/data.md) for every
annotated public object.

```text
IngestionRequest
    -> ProviderRegistry (built-ins + installed Provider plugins)
    -> LogicalScanPlan
    -> EngineBinding
    -> Ray Data native handle
    -> IngestionPlanReceipt
```

The Gateway never silently selects or falls back to another engine. Existing
Ray-only loaders are compatibility adapters over this same path.

`tributo.data` is the consumer facade: callers use `IngestionRequest`,
`IngestionGateway`, typed handles, receipts, and runtime configuration.
`ScanKind` and `SourceCapability` are stable values in ingestion descriptions.
The remaining `scan_plan` types, `engine_binding`, Provider registries, and
native Binding plans are Developer SPI for ingestion extensions and must not
be imported by Training, Inference, or graph algorithms. Historical Provider
exports remain available for existing callers.

Third-party bounded sources use `ProviderSourceConfig(provider, uri, options)` and may
publish a versioned Provider descriptor through
`tributo.ingestion_providers`. Physical Ray implementations publish
Binding descriptors through `tributo.ingestion_bindings`. Provider metadata
declares projection-option and relative-file-URI semantics, so consumer modules
never add source-name branches. `TableScan.storage_format_id` and declarative
Binding constraints cover catalog tables whose storage resolves to Parquet,
ORC, or Iceberg. Multiple matching Bindings are an error unless the request
selects `binding_id` explicitly.

## Pass native Ray Data options

Set `ray_options` on the individual source. For example, the following
ingestion request asks the Parquet reader to infer a schema across all
eligible files.

```json
{
  "engine": "ray",
  "source": {
    "type": "parquet",
    "path": "/data/train",
    "ray_options": {"merge_schema": true, "override_num_blocks": 8}
  },
  "data_context": {"use_datasource_v2": true}
}
```

`merge_schema` requires Ray 2.61.0 or later and the V2 reader. It reads
all eligible file footers before returning the dataset, which can increase
planning cost. Omit the key on the locked 2.59.0 runtime. An explicit
schema or the CPU I/O isolation policy precludes enabling it.
A nonempty `data_context` builds the dataset in a one-use Ray task so
the driver's context is preserved. The worker must have access to the
source. Do not combine that task with CPU I/O placement.

Use `ray_options` on a transform step for that operator, or on a
`WriteRequest` for its writer. A binding must support native options.
The installed Ray or connector version validates new keywords, sometimes
only when the dataset executes. Paths, file systems, credentials and write
modes remain managed by the existing contracts. Keep credentials in a
storage profile. A conflicting alias such as `read_options.target_parallelism`
and `source.ray_options.override_num_blocks` fails before the read.

Python callers may supply reader objects such as a PyArrow schema in
`IngestionRuntimeContext.ray_objects`. Supply a stable 64-character lowercase
hexadecimal `ray_objects_digest` for the binding and change it whenever
its semantics change. These objects are outside the JSON request. They
must be serializable when the read runs in another process.

For writes, pass `ray_objects` and `ray_objects_digest` to
`WriteGateway.execute` or the `ParquetResultSink` or `DataWriteResultSink`
constructor. For example, use `ray_objects={"filename_provider": provider}`
with a Ray Data filename provider. Pass the configured sink to
`run_inference(..., sink=sink)`. A stable digest identifies the bindings in
receipts. Only trusted Python callers can supply these objects. The writer
rejects conflicts with JSON options or managed fields before writing.
The compression format in `arrow_open_stream_args.compression` must agree
with the configured format. Tributo checks both JSON and Python object
settings before writing. It checks `arrow_parquet_args_fn` when Ray calls
the function. A conflict fails the write without a success receipt.

## Input status

| Input | Ray Data | Status |
| --- | --- | --- |
| Local/S3 Parquet, CSV and Iceberg | Native readers | Verified |
| PostgreSQL structured table | Native SQL reader | Verified |
| HDFS Parquet/CSV | Native reader with PyArrow HDFS | Adapted; cluster gate pending |
| ClickHouse | `ray-clickhouse` | Adapter only; database conformance pending |
| Doris | `ray-doris` | Adapter only |
| HiveServer2 structured table | No built-in route | Unsupported |
| Native ORC file | No built-in route | Unsupported |

See the [support matrix](../reference/support-matrix.md) for exact validation boundaries.

Credentials belong to runtime configuration. They must not appear in dataset
identifiers, logical plans, receipts, logs, or public errors. Bounded input
providers only describe reads; inference output sinks are selected separately.


## Lance migration

Tributo no longer provides built-in Lance providers, write bindings, inference
sinks, or vector-index jobs. Existing Lance configurations and the
`vector-index` extra require migration. This includes the `tributo.lance`
provider, the `tributo.ray.lance` write binding, `lance-v1` result sink,
`tributo vector` commands, and their public Python types.

For Parquet inference, the Python fields `output_mode`,
`output_data_storage_version`, and `output_vector_columns`, and the JSON
`output.mode`, `output.data_storage_version`, and `output.vector_columns`
fields remain accepted but are deprecated and ignored. Remove them from
saved configurations.
Lance output remains unsupported.

User-owned Ray jobs may use Ray Data `read_lance` and `Dataset.write_lance`;
check the installed Ray and PyLance versions for compatibility. The legacy
inference configuration defaulted to overwrite, whereas `Dataset.write_lance`
defaults to `SaveMode.CREATE`; specify `SaveMode.OVERWRITE` when overwrite is
intended. In Ray 2.59.0 through 2.60.1, filtered Lance reads can report an
incorrect row count and split; use `dataset = dataset.materialize()` before
counting or splitting ([Ray #67227](https://github.com/ray-project/ray/issues/67227)).
Vector indexing and search require a separate Lance-compatible library or
service.
