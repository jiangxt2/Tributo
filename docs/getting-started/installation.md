# Install Tributo

Use Python 3.12 or 3.13 and a released Tributo package. The tutorials use
Tributo 2.3.0 with Ray 2.59.0. API references and capability status follow the
version selected in the documentation menu; Development describes current source.

## Install from PyPI

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "tributo==2.3.0" "ray==2.59.0"
tributo --help
```

The core install includes Ray Jobs, Ray Data, Ray Tune, Ray Serve, and ONNX
Runtime. Choose additional dependencies for your task.

| Task | Extra |
| --- | --- |
| CSV, Parquet, and Iceberg workflows | `data` for optional table-format dependencies |
| ClickHouse and Doris via Ray Data | `clickhouse` or `mysql` |
| PostgreSQL reads | `postgresql` |
| XGBoost and X-Learner training | `xgboost-cpu` and `xlearner-cpu` on Linux, or `xgboost` and `xlearner` on macOS |
| DNN and PU training | `dnn` or `pu` |
| Submit to Kubernetes using the Tributo adapter | `kuberay` |
| Optional BayesOpt search | `tune` |

On Linux, for example, install `tributo[xgboost-cpu]==2.3.0`. The CPU-only and
full XGBoost packages share an import namespace. Choose one distribution for
each environment. Install the same release and task extras on the driver and
Ray workers.

## Studio from a development checkout

The SDK installs independently. For Studio, use the Server project in the
development checkout. The 2.3.0 release above predates Studio. Build the web
assets with `npm` and choose the default Server installation for four
algorithms or add `--extra full` for all nine.
See [Start Studio](../studio.md) for the commands.

```{toctree}
:hidden:

../studio
```

## Use a source release

Use the 2.3.0 documentation branch for the verified repository examples and
release lockfile. The software release tag remains `tributo-2.3.0`.

```bash
git clone --branch releases/2.3.0 --depth 1 https://github.com/jiangxt2/Tributo.git
cd Tributo
uv sync --locked --no-dev
uv run --locked --no-sync tributo --help
```

Combine all required `--extra` flags in one `uv sync` command. The 2.3.0 lockfile
selects Ray 2.59.0, `ray-clickhouse==1.2`, and `ray-doris==2.0` for their
respective extras. Check the [support matrix](../reference/support-matrix.md)
for dependencies and execution evidence.

Use JSON for saved Tributo requests. A KubeRay manifest uses Kubernetes YAML to
configure the Ray cluster and launch the JSON-based workload.
