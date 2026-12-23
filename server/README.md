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

## Targeted verification

```sh
uv sync --locked --extra dev
uv pip install -r server/pyproject.toml
PYTHONPATH=server/src uv run --locked --no-sync pytest server/tests tests/training/test_catalog.py tests/test_cli_algo.py
npm --prefix studio run test
```
