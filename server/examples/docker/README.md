# Studio local data sources

Use this stack for local testing with trusted users on a single host. Docker
Compose binds the service ports to loopback. The dedicated project keeps
Doris FE/BE, ClickHouse, MinIO and the Iceberg REST catalog in named volumes.
Gravitino runs its standalone REST service with an embedded JDBC catalog.
Keep the generated private `.env` alongside the volumes. It is excluded
from Git. The MinIO profile grants access to this isolated demo instance.

## Add connections in Studio

Open **Data → Connections → New connection**. Use **Check** and **Save** for each row,
in order. Keep the S3 prefix empty. Use the names exactly as shown for
credential references and the catalog. The launcher supplies these credentials.

| Type | Address | Basic settings | Advanced settings |
| --- | --- | --- | --- |
| Apache Doris | `127.0.0.1` port `19030` | Database `studio`, credential reference `DORIS` | HTTP port `18030` |
| ClickHouse | `127.0.0.1` port `18123` | Database `studio`, credential reference `CLICKHOUSE` | Defaults |
| S3 compatible | `http://127.0.0.1:19000` | Name `MinIO`, bucket `tributo-studio`, profile `MINIO` | Endpoint as shown, region `us-east-1` |
| Apache Iceberg | `http://127.0.0.1:19001/iceberg` | Catalog `studio`, type `REST`, storage connection `MinIO` | Warehouse `default_catalog` |

The REST client uses `default_catalog` as the warehouse identifier.
The backing object prefix is `s3://tributo-studio/warehouse/`. The supplied
PyIceberg config uses local credentials for this catalog and disables
credential vending. Keep these defaults specific to this test environment.

| Rows | Doris / ClickHouse | Iceberg | S3, format Parquet |
| ---: | --- | --- | --- |
| 100,000 | `train` | `studio.train` | `parquet/train.parquet` |
| 20,000 | `validation` | `studio.validation` | `parquet/validation.parquet` |
| 100,000 | `inference` | `studio.inference` | `parquet/inference.parquet` |

Use the same ordered features on both sides of batch inference.

```text
aspect, slope, water_distance, water_height, road_distance, hillshade, elevation
```

Use `label` for binary classification and optional evaluation, `positive`
for PU, and `row_id` for row identity. The external inference split includes
the two label columns for evaluation. Exclude them from model features.
For linear regression predict `elevation` using only the first six features.
The separate Criteo example remains subject to its own license.
These tables are transformed [Covertype samples](../../src/tributo_server/samples/NOTICE.md).

## Model output

Under **Train → Algorithm → Output → Model storage**, select a saved local
directory (including a mounted NAS or NFS path) or the MinIO connection.
Studio proposes a unique location. For AWS S3 or other compatible storage,
set a bucket prefix and a runtime profile that points to the chosen endpoint.
A saved connection with a custom endpoint needs a matching profile for writes.
The profile must exist in both the job and Server environments.
The JSON equivalent of the output section is shown below.

```json
{
  "output": {
    "bundle_uri": "s3://tributo-studio/models/my-run",
    "storage_profile": "MINIO"
  }
}
```

For a local or mounted output directory omit `storage_profile`.
Keep the Ray checkpoint directory separate. Register the resulting Bundle
in **Models** before using it for inference.

## Prediction output

In **Inference**, select **Output destination** and run **Check parameters**.
Studio keeps a local Parquet copy for previews and evaluation.

- **MinIO** accepts a relative prefix such as `predictions`. Each attempt
  writes to `s3://tributo-studio/predictions/<attempt-id>/` and publishes
  `_manifest.json` last.
- **Doris** requires an empty table with matching output columns. The seeded
  account has read access. For K-Means with `row_id` passthrough, an
  administrator can prepare a dedicated table in the local demo database:

```sql
CREATE TABLE studio.pred_kmeans (
  row_id BIGINT NOT NULL, label BIGINT, distance DOUBLE
) DUPLICATE KEY(row_id)
DISTRIBUTED BY HASH(row_id) BUCKETS 3
PROPERTIES ("replication_num" = "1");

GRANT LOAD_PRIV ON studio.pred_kmeans TO 'studio'@'%';
```

Enter `pred_kmeans` as the table name. Use a fresh table for another run.
Doris commits batches separately, so a failed write may leave partial results.

## Reproduce from the repository root

Use a virtual environment with Server installed and the SDK extras `data`, `mysql`,
`clickhouse`, `s3` and the extras for your algorithms. Preload the five
image versions specified in [compose.yml](compose.yml). No image is pulled
by these commands. Build the Studio assets before launching the Server.

```sh
.venv/bin/python server/examples/docker/environment.py
docker compose -f server/examples/docker/compose.yml up -d --pull never --no-build
docker compose -f server/examples/docker/compose.yml ps
```

Once the Doris backend has registered and the other services are ready, run

```sh
PYTHONPATH=src:server/src .venv/bin/python server/examples/docker/seed.py
PYTHONPATH=src:server/src .venv/bin/python server/examples/docker/environment.py \
  .venv/bin/tributo-server studio --studio-dist studio/dist --no-browser --port 58893
```

The seed command accepts individual targets `doris`, `clickhouse`, `s3`,
`iceberg`. Prepare S3 before Iceberg. Existing nonempty tables are checked
and left intact. Use the same Studio data directory on subsequent launches.
To pause the stack while retaining the data, run
`docker compose -f server/examples/docker/compose.yml stop`.
