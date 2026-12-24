# Tributo Server and Studio

Build Studio from the repository root with Node 22.22.2 or later in the 22.x
series, 24.15.0 or later in the 24.x series, or Node 26.0.0 or newer. Install the
separate Server project alongside the SDK in a Python 3.12 or 3.13 environment.

```sh
npm --prefix studio ci
npm --prefix studio run build
uv build --wheel
uv venv --python 3.12 server/.venv
uv pip install --python server/.venv/bin/python ./dist/tributo-2.4.0.dev0-py3-none-any.whl ./server
```

Set `TRIBUTO_STUDIO_TOKEN` to a private, high-entropy ASCII value. Start Server
and enter the same token in Studio at <http://127.0.0.1:8080>.

```sh
server/.venv/bin/tributo-server --studio-dist studio/dist
```

Studio and the API share the loopback origin. Use this setup for local,
trusted users and install only trusted SDK algorithm packages. The four
catalog and validation endpoints require the local access token. Studio keeps
the token in memory for the connection.

For a trusted preview on your own machine, start Studio on loopback with
`--local-preview`. The page connects automatically at
<http://127.0.0.1:8080>. The preview API accepts loopback clients and
same-origin browser requests. Use this mode for a local workspace you control.

```sh
server/.venv/bin/tributo-server --studio-dist studio/dist --local-preview
```

The SDK and CLI can be installed independently using the SDK wheel. Studio
uses the SDK registry and configuration contracts to browse algorithms and
validate configurations. The XGBoost example's Bundle and Ray storage paths
are for offline validation. The runtime and write permissions stay unchecked.
The catalog and configuration editor also run without PostgreSQL or a Ray
cluster.

## Data and runtime setup

Set `TRIBUTO_PLATFORM_DATABASE_URL` to an application PostgreSQL URL and run
`tributo-server --migrate` before starting the API. Set
`TRIBUTO_PLATFORM_CONFIG` to deployment-managed JSON. Each Server deployment
serves the single project selected by its access token and configuration.

```json
{
  "project": "ml",
  "sources": {
    "events": {
      "dialect": "doris", "host": "doris-fe", "port": 9030, "database": "events",
      "metadata_ref": "events_metadata", "worker_ref": "events_reader"
    }
  },
  "clusters": {
    "cpu": {
      "dashboard": "http://ray-head:8265", "instance": "cpu-cluster",
      "environment": "worker-image-v1"
    }
  }
}
```

Each credential reference resolves through a
`TRIBUTO_PLATFORM_CREDENTIAL_<reference>` environment variable containing a
JSON object with `username` and `password`. Provision read-only metadata
credentials on Server and source-read credentials in the trusted Ray
environment. Server ships the trusted probe entrypoint through Ray Jobs
`py_modules`. The target runtime provides `python` on PATH with the matching SDK
and configured native connectors. Provide the source policy, cluster identity,
and image version with
`TRIBUTO_PLATFORM_CONFIG`, `TRIBUTO_PLATFORM_INSTANCE` and
`TRIBUTO_PLATFORM_ENVIRONMENT` in that environment. Change the instance
identifier after cluster replacement and the environment identifier after an
image change. Store credentials in the deployment's secret mechanism.

Studio exposes only deployment-owned targets. A connection edit creates a new
revision, and old dataset revisions keep their original connection reference.
Both SQL targets are live references. Configure a read-only, scoped account on
each source and select only authorized schemas, tables and columns. The Worker
probe uses the existing ingestion path with bounded parallelism and consumes
at most one row. Reported CPU capacity is the configured capacity observed at
the target, with live admission reserved for the job controller.

For a real PostgreSQL check, set `TRIBUTO_TEST_PLATFORM_POSTGRES` to a disposable
database and run `PYTHONPATH=server/src uv run --no-sync pytest server/integration/test_platform_postgres.py`.
The OLAP integration test uses a disposable source seeded with `row_id` and
`signal` columns plus separate read and denied credentials. Provide the two
deployment target aliases `readable` and `no_read` and set
`TRIBUTO_TEST_PLATFORM_TABLE` before running
`PYTHONPATH=server/src uv run --no-sync pytest server/integration/test_platform_olap.py`.

## Training jobs

Run `tributo-server --migrate` to upgrade the platform database. Start
`tributo-server --controller` separately with the same database and deployment
configuration as the API. The Ray environment uses the matching SDK and
deployment identity. Its installed SDK dependencies and runtime credentials
determine which data sources and storage backends it can use.

For a local demo, create a runtime profile for Ray Jobs on the same machine and
use a local Parquet file. In the training panel select **SDK inputs (JSON)**.
This is the SDK `inputs` object, with an entry for each input role.

```json
{
  "train": {
    "ingestion": {
      "source": {"type": "parquet", "path": "/path/to/train.parquet"},
      "engine": "tributo.ray_data"
    },
    "features": ["signal"],
    "label": "label"
  }
}
```

Set `ray.storage_path` and `output.bundle_uri` in the algorithm configuration
to local paths such as `/path/to/checkpoints` and `/path/to/bundle`. Edit the
paths in JSON and submit. These paths are interpreted in the Ray job's runtime.
The same fields accept paths and URIs supported by the SDK and its configured
plugins. Use runtime credentials or SDK storage profiles for sources that need
credentials. Existing saved dataset bindings remain available for inputs prepared
through Studio.

**Runs** displays state, logs, metrics, and the Bundle URI returned by the SDK.
The Controller copies the SDK execution result from the identified Ray job to
PostgreSQL. If the job finishes and the result is unavailable, **Check result
again** reads the same job. Use **Retry run** to start a new Attempt after a
training failure or cancellation.

On a managed Ray cluster, set `retain_training_jobs` on the cluster entry
only when Ray Job records are kept until the Controller observes the job.
The Controller can then recover a definitively absent, previously unconfirmed
submission once with its original ID. A cancellation requested while a
submission is unconfirmed stays pending while the Controller checks the
original ID. If the job appears later, the Controller verifies ownership and
requests a stop.
Network failures and previously confirmed jobs with missing records remain
available for operator review.

For local acceptance, set `TRIBUTO_TEST_PLATFORM_POSTGRES` to a disposable
local database and `TRIBUTO_TEST_RAY_TMPDIR` to an empty temporary directory.
The following suite starts one Ray node and trains with one Worker. It generates
its own Parquet file and reads back the local Bundle.

```sh
PYTHONPATH=server/src uv run --no-sync pytest \
  server/integration/test_platform_training.py \
  server/integration/test_training_ray.py
```

## Model versions and local batch prediction

Register the verified Bundle from a successful training attempt. Select its
version in **Models** to inspect training lineage or assign an alias.

To enable **Predictions**, set `prediction_output` in the deployment JSON to
an absolute local directory writable by the Ray job. Use a loopback Ray Jobs
profile and an independent local Parquet test set. Select a model version or alias
and supply the SDK input and output bindings. The platform fixes the version
when the run is submitted, and every retry writes to a new attempt directory.
Use the listed Parquet files for the completed result.

## Studio execution targets

Set `kind` to `local` or `ray_cluster` on a deployment-owned entry in
`clusters`. Both use the configured Ray Jobs `dashboard`. An existing Jobs
endpoint hosted on Kubernetes uses `ray_cluster`. Older Jobs configurations
remain usable. Runtime displays the configured target types. The Predictions
page lists profiles with a loopback Jobs endpoint when `prediction_output`
is configured. See [the SDK guide](../docs/how-to/kuberay-submission.md) for
native RayJob submission.

## Studio preferences

Use the fixed language and theme controls in the Studio header. Studio defaults
to English and the system theme. In a platform deployment, preferences are shared by the
project and restored when Studio reconnects. Run `tributo-server --migrate`
before using this feature. Catalog-only deployments store preferences in the
current browser.

## Targeted verification

```sh
uv sync --locked --extra dev
uv pip install -r server/pyproject.toml
PYTHONPATH=server/src uv run --locked --no-sync pytest server/tests tests/training/test_catalog.py tests/test_cli_algo.py
npm --prefix studio run test
```
