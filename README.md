# Tributo

<p align="center">
  <strong>Ray-native machine learning SDK for distributed data, training, model bundles, and inference.</strong>
</p>

<p align="center">
  <a href="https://github.com/jiangxt2/Tributo/releases/latest"><img src="https://img.shields.io/github/v/release/jiangxt2/Tributo?display_name=tag&amp;sort=semver" alt="GitHub Release"></a>
  <a href="https://github.com/jiangxt2/tributo/actions/workflows/pr-test-suite.yml"><img src="https://github.com/jiangxt2/tributo/actions/workflows/pr-test-suite.yml/badge.svg" alt="CI"></a>
  <a href="https://tributo.readthedocs.io/en/latest/"><img src="https://readthedocs.org/projects/tributo/badge/?version=latest" alt="Documentation"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%20%7C%203.13-blue" alt="Python versions"></a>
  <a href="https://github.com/jiangxt2/tributo/blob/master/LICENSE"><img src="https://img.shields.io/github/license/jiangxt2/tributo" alt="License"></a>
</p>

---

## What Tributo provides

Tributo adds machine learning control-plane contracts on top of Ray. Ray owns
distributed execution. Tributo validates requests, selects registered
implementations, records credential-free provenance, and publishes verified
model bundles.

- Submit and manage workloads through Ray Jobs.
- Read bounded data through explicit Ray Data bindings.
- Run distributed XGBoost, DNN, positive-unlabeled learning, and the formal
  algorithm execution contract through separately installed official algorithm
  Wheels.
- Publish validated, multi-format model bundles to local storage or S3.
- Run bundle-backed batch inference and Ray Serve HTTP or gRPC endpoints.
- Build, search, optimize, or compact Lance vector indexes as separate
  workflows.
- Produce batch explainability reports through registered adapters.

Tributo is an SDK, not a multi-tenant platform or Kubernetes control plane.
See the [documentation](https://tributo.readthedocs.io/en/latest/) and
[support matrix](https://tributo.readthedocs.io/en/latest/reference/support-matrix/)
for verified paths and explicit boundaries.

---

## Quick start

Tributo 1.3.0 is distributed through PyPI and GitHub Releases.
The source checkout below uses its committed lockfile.

Development checkouts on `master` declare `1.4.0.dev0`. This development
version does not determine the next published patch or minor version. Use a
release tag for a fixed source snapshot and that snapshot's documentation.

```bash
git clone --branch tributo-1.3.0 --depth 1 https://github.com/jiangxt2/Tributo.git
cd Tributo
uv sync --locked --no-dev
```

Run Python and CLI commands through `uv run --locked --no-sync` so they use
the release's locked environment.

```python
from tributo import TributoClient

client = TributoClient("http://127.0.0.1:8265")
job_id = client.submit(entrypoint="python my_script.py")
print(client.get_status(job_id))
```

[Read the full quickstart](https://tributo.readthedocs.io/en/latest/getting-started/quickstart/).

For a sealed Ray runtime containing the first-party dependency closure, see
the [runtime image guide](https://tributo.readthedocs.io/en/latest/how-to/runtime-images/).

---

## Architecture

<p align="center">
  <a href="docs/architecture/system-landscape.md">
    <img
      src="docs/images/tributo-system-landscape.svg"
      alt="Tributo system landscape showing the framework boundary, Ray runtime, external systems, and platform non-goals."
      width="736"
    >
  </a>
</p>

For a detailed map of current capabilities, planned work, and API stability
guarantees, see the [System Landscape](docs/architecture/system-landscape.md),
[Architecture Documentation](docs/architecture/), and
[API Stability Inventory](docs/STABILITY.md).

---

## Installation

```bash
git clone --branch tributo-1.3.0 --depth 1 https://github.com/jiangxt2/Tributo.git
cd Tributo

# Each runtime profile below is an alternative. Combine extras in one uv sync.

# Core install
uv sync --locked --no-dev

# With training data, export, and storage dependencies
uv sync --locked --no-dev --extra training

# With BayesOpt search for Ray Tune
uv sync --locked --no-dev --extra tune

# With data formats (Lance / Iceberg)
uv sync --locked --no-dev --extra data

# With structured HiveServer2 table reads through Ray Data
uv sync --locked --no-dev --extra hive-ray

# With Hugging Face sources/exporters
uv sync --locked --no-dev --extra model-export-hf

# With Lance vector-index operations
uv sync --locked --no-dev --extra vector-index

# Development dependencies
uv sync --locked --extra dev

# Files/tables and PostgreSQL
uv sync --locked --no-dev --extra data --extra postgresql
```

---

## Data sources

Data sources are opt-in extras where applicable. Install the extra for the
dialect or backend you use:

The runtime baseline in the [support matrix](docs/reference/support-matrix.md)
has passed focused local/S3,
Hive, exact-row coverage and SDK batch prediction gates, plus the full CPU
runtime image gate on Linux arm64. Other algorithm and platform combinations
retain their separate validation requirements. Connector extras declare the
minimum supported stable versions; the versions below describe the exact locked
test/image environment. Bindings record installed versions and retain
driver/worker consistency checks.

| Source | Physical reader | Extra | Status |
|---|---|---|---|
| Local/S3 Parquet and CSV | Ray Data public readers | core | Alpha; real Ray Conformance |
| Local/S3 Iceberg and Lance | Ray Data public readers | `tributo[data]` | Alpha; real Ray Conformance |
| PostgreSQL structured table | Ray Data SQL reader | `tributo[postgresql]` | Alpha; real PostgreSQL Conformance |
| HDFS Parquet/CSV | Ray Data + PyArrow Hadoop filesystem | Ray runtime with HDFS libraries | Adapter present; cluster gate pending |
| ClickHouse | `ray-clickhouse` | `tributo[clickhouse]` | Adapter only; real-database Tributo Conformance remains the support gate |
| Doris | `ray-doris` | `tributo[mysql]` or `tributo[doris-flight]` | Adapter only; real-database Conformance remains the support gate |
| HiveServer2 structured tables | `ray-hive` through the built-in Ray Binding | `tributo[hive-ray]` or `uv sync --locked --no-dev --extra hive-ray` | Alpha; real Hive 4.2.0 structured-projection Conformance |
| Native ORC files | no built-in reader | — | Unsupported; use an engine or table service that owns ORC decoding |

Provider/binding presence is not a support claim. The canonical full image definition
uses the pinned Ray image and stable connector packages selected by `uv.lock`.
The package requirements in `pyproject.toml` declare supported minimums;
the lock and image checks select the exact validated versions.
See the [installation requirements](docs/getting-started/installation.md).
These paths remain adapter-only until their real-database Conformance gates
pass.
HDFS still requires its own infrastructure gate. Hive is Ray-only, uses binary
HiveServer2 transport, and does not imply native ORC/HDFS access. Tributo never
installs optional providers or bindings at runtime.

---

## Modules

### Formal distributed algorithms

Production implementations, including XGBoost, DNN, and PU learning, are
distributed as independently versioned official algorithm Wheels. Install a
compatible Wheel, confirm it appears in `tributo algo list --json`, and follow
the [formal algorithm guide](docs/algorithms/getting-started.md).

### Positive-unlabeled learning

The formal nnPU/uPU implementation uses the shared Ray Train/PyTorch DDP kernel
with an explicit class prior and PU-specific fail-closed data checks. See the
[PU learning guide](docs/how-to/pu-learning.md) and
[support matrix](docs/reference/support-matrix.md).

### Custom batch inference

Provide an importable Predictor and run it through the same `InferenceRequest`
and Ray Data path as Bundle-backed models. See the
[batch inference guide](docs/how-to/inference.md#user-provided-predictors-and-lance-output).

### ONNX inference serving

Ray Serve deployment for ONNX models with HTTP API.

```bash
uv run tributo serve start --model-path /path/to/model.onnx
uv run tributo serve status
uv run tributo serve stop
```

### Batch inference

Use `InferenceRequest` with explicit model, input, tensor bindings, and result
sink. See the [batch inference example](examples/batch_inference.py).

### Streaming LLM inference

SSE-based streaming inference for LLMs on Ray Serve.

```bash
uv run tributo serve streaming start --model-path /path/to/model --tokenizer-path /path/to/tokenizer
uv run tributo serve streaming status
```

### Hyperparameter tuning with Ray Tune

Random search / BayesOpt with FIFO / ASHA / HyperBand schedulers.
BayesOpt requires the optional `tune` extra
(`uv sync --locked --no-dev --extra tune`); the full runtime image already
contains it.
Tune trials are fit-only and do not publish production Bundles. After choosing
parameters, execute a separate formal training request to publish a Bundle.
Submit Tune through Ray Jobs with a cluster-profile execution envelope; the
configuration and search-space files must be available inside the cluster.

```bash
uv run tributo submit --master http://ray-head:8265 \
  --entrypoint "python -m tributo.cli tune run --config /workspace/execution.json --space /workspace/search_space.json --output /workspace/tune-results"
```

---

## Project structure

```
src/tributo/
├── __init__.py          # Public API (TributoClient, JobConfig, exceptions)
├── job.py               # TributoClient core
├── config.py            # JobConfig (Pydantic models)
├── exceptions.py        # Exception hierarchy
├── cli.py               # CLI entry point (Click)
├── _common/             # Shared utilities (runtime_env, IO, logging, Serve)
├── data/                # Ingestion, transforms, typed handles, and writing
├── algorithms/          # Formal distributed algorithm execution contracts
├── training/            # Algorithm metadata and portable Ray Tune
├── exporting/           # Model bundle planning, validation, and publication
├── inference/           # Bundle-backed distributed batch inference
├── serving/             # Ray Serve HTTP, gRPC, and streaming transports
├── vector_index/        # Lance vector-index jobs and maintenance
├── explainability/      # Batch explanation planning and adapters
├── registry/            # MLflow tracking and registry integration
├── integrations/        # Optional framework, format, sink, and hook adapters
└── util/                # @PublicAPI decorator, stability annotations
```

---

## Development

```bash
# Run tests
uv run pytest

# Format
uv run ruff check --fix src/ tests/
uv run ruff format src/ tests/

# Type checking
uv run mypy src/tributo
```

---

## License

Apache 2.0. See [LICENSE](LICENSE).
