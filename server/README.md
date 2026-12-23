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
This release includes browsing and configuration editing without a running
Ray cluster, PostgreSQL, or job controller.

## Targeted verification

```sh
uv sync --locked --extra dev
PYTHONPATH=server/src uv run --locked --no-sync pytest server/tests tests/training/test_catalog.py tests/test_cli_algo.py
npm --prefix studio run test
```
