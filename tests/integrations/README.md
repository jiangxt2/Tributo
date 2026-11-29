# Tributo Integration Tests

## KubeRay integration

The manual submission checks cover local Ray, a Ray head with two workers,
and a Ray head with three workers. Each submits a minimal job and checks its
completion and output. The Kind scenarios also verify worker Pod readiness
and remove the run-owned cluster and test image. They do not run training or
inference. Logs and run identity are retained in the chosen log directory.

The local scenario uses Tributo's owned local Ray Jobs provider, Ray's default
local CPU and memory settings, and no Kubernetes cluster:

```shell
uv run --locked --no-sync python tools/kuberay_it.py \
  --scenario local --log-dir /tmp/tributo-ray-local-evidence
```

The Kind scenarios require `kind`, `kubectl`, `helm`, `uv`, Docker, and the
locked `dev` and `kuberay` extras. The `kubectl` client must be within one
minor version of the Kind node's Kubernetes 1.33 baseline.

For a local run, first provide the existing Docker images
`kindest/node:v1.33.7@sha256:d26ef333bdb2cbe9862a0f7c3803ecc7b4303d8cea8e814b481b09949d353040`,
`quay.io/kuberay/operator:v1.7.0`, and a compatible
dependency image prepared with the `kuberay` runtime profile. The runner
checks that each image exists before creating a cluster and blocks Kind's
fallback Docker pulls.
Tag the verified Kind node image as `kindest/node:v1.33.7`; its local
`RepoDigests` must include the pinned digest, including when a mirror was used.
Use verified local caches or the approved official image-download procedure.
Supply the dependency image tag and a new log directory. The default `all`
scenario runs the two- and three-worker cases sequentially on one Kind cluster:

```shell
uv run --locked --no-sync python tools/kuberay_it.py \
  --base-image <existing-dependency-image> \
  --scenario all --log-dir /tmp/tributo-kuberay-evidence
```

Use `--scenario workers-2` or `--scenario workers-3` to run one case. The
head and worker resources can be adjusted independently with `--head-cpus`,
`--head-memory`, `--worker-cpus`, and `--worker-memory`; CPU counts are
positive integers and memory values use Kubernetes quantities such as `4Gi`.
These are Ray Pods on one Kind node, not separate Kubernetes nodes.

The process uses a private kubeconfig and a unique cluster name. It reuses the
standard Docker `kind` bridge when present; otherwise it creates a labeled
bridge for this run. It never removes a pre-existing bridge. Kind's native
containerd registry configuration directs uncached image pulls to an unavailable
node-local endpoint, while test Pods use `imagePullPolicy: Never`. The bridge
allows ordinary application network access; it is not an air-gapped network.
The runner does not modify an existing Kubernetes cluster. It checks the owned
cluster, network, node volumes, and test image after cleanup. An uncatchable termination can
interrupt cleanup; use the retained `identity.txt` to inspect and recover the
specific run before removing anything. Before and after snapshots record
dangling images, the base and test images, and Docker storage summaries; they
do not trigger shared cache cleanup. Keep existing shared dependency images.

If the standard `kind` network does not exist and Docker's default address
pools are exhausted, set
`TRIBUTO_KUBERAY_DOCKER_SUBNET` to a test-only CIDR that does not overlap
existing Docker networks, host routes, or Kind's Pod and Service networks.
This setting applies only when creating the owned bridge; an existing `kind`
network is reused unchanged. It does not change Docker's global configuration.

External integration tests run through lifecycle-owned entry points and, when
required, submit work through the Ray Jobs API in an isolated Docker Compose
project. They never reuse a host Ray runtime, an existing MLflow server, or a
pre-existing container. `ci/test-suites.json` owns their impact rules and
reports required evidence, but no GitHub Actions event executes these suites.

The data-ingestion dependencies are declared through Tributo extras. The
[installation requirements](../../docs/getting-started/installation.md) list
the runtime baseline and connector minimums. All four connectors are stable PyPI packages selected by
`uv.lock`, with their distribution hashes retained by the standard host-export
image entry point. The full CPU image/Ray Jobs gate passed on Linux arm64. Individual
database and algorithm suites retain their separate validation requirements;
the stable package baseline does not imply validation of every platform.

---

## Test List

| Test | File | Tier | Coverage | Prerequisites |
|------|------|------|----------|---------------|
| Model-export golden path | `../integration/test_walking_skeleton.py` | `manual_external` | Ray Data Parquet → XGBoost → ONNX + UBJ S3 Bundle → BundleReader → batch inference → Ray Serve HTTP, plus MLflow provenance | Docker only; the runner creates all infrastructure |
| First-party export conformance | `../training/exporters/test_first_party_conformance.py` | `manual_external` | XGBoost, Torch, Hugging Face, quantizer, validator, and checkpoint-source contracts in the pinned Linux image | Docker only; executed by the model-export runner |
| S3/MinIO contract | `../integration/test_export_s3.py`, `../integration/test_minio_compat.py` | `ci_fast` Moto / `manual_external` MinIO | Manifest-last publication, Lease/CAS, alias, GC, path-style access, and conditional writes | Ephemeral Moto in CI; run-owned MinIO externally |
| Runtime image gate | `../../scripts/run_runtime_image_it.sh`, `jobs/runtime_image_gate_job.py` | `manual_external` | Pinned full image, first-party and Alpha imports on driver/worker, Ray Data, Ray Jobs, and image attestations | Docker Buildx + two-node Ray cluster on a matching native host architecture |
| MLflow Hook | `test_e2e_mlflow.py` | `manual_external` | Committed Bundle upload, replay deduplication, explicit run reuse, and failure semantics | Isolated model-export runner |
| Database filter and writes | `test_database_filter_pushdown.py`, `test_ray_clickhouse_write.py`, `test_ray_doris_write.py` | `ci_database` | ClickHouse and Doris source-side filtering and native writes; ClickHouse SQL query reads | Single-node Docker Ray and owned ClickHouse or Doris |
| Data Ingestion Docker | `test_data_ingestion_dual_engine.py` | `manual_external` | Local/S3 Parquet, Iceberg-on-MinIO Ray reads, native writes, Ray HiveServer2 structured projection, and ClickHouse append/receipt/readback | Docker Ray cluster + MinIO + Hive 4.2.0 + ClickHouse 26.8.1.2041 |
| Lance vector index | `test_lance_vector_index.py` | `manual_external` | Distributed IVF_FLAT/IVF_PQ build, append coverage, global Top-K, fallback, optimization, compaction, Ray Jobs, and S3 result delivery | Docker Ray cluster + Lance-Ray + MinIO |
| File conformance | `../integration/test_data_ingestion_conformance.py` | `manual_external` | Local/MinIO Parquet and CSV through Ray Data | Local Ray runtime + MinIO |
| Table conformance | `../integration/test_table_format_ingestion.py` | `manual_external` | Local/MinIO Iceberg and Lance through Ray Data | Local Ray runtime + MinIO |
| PostgreSQL conformance | `../integration/test_postgresql_ingestion.py` | `manual_external` | Structured table read through Ray Data | Data Ingestion Docker gate + PostgreSQL 16.14 |
| Inference Ray Jobs | `../integration/test_inference_ray_jobs.py`, `../integration/test_lance_result_sink_ray.py` | `manual_external` | Bundle, real post-training inline/detached inference, MLflow import, external artifacts, retry identity, credential domains, empty/NaN behavior, Lance-Ray local/S3 create/append/overwrite, and vector schemas | Isolated version-locked Docker Ray + Lance-Ray + MLflow + MinIO |
| Streaming | `test_e2e_streaming.py` | `quarantine` | Streaming inference service | Model and service lifecycle pending |
| Tune trial correctness | `../integration/test_tune_ray_cluster.py` | `manual_external` | Ray Jobs → two concurrent XGBoost Tune trials, strict target metric, isolated checkpoints, ResultGrid, and zero Bundle publication | Isolated version-locked Docker Ray cluster via `run_tune_it.sh` |
| Explainability Ray Jobs | `../integration/test_explainability_ray_jobs.py` | `manual_external` | Explanation submission, distributed execution, and output evidence | Lifecycle-owned Ray Jobs runner |
| Core algorithm runtimes | `../algorithms/test_distributed_ray_runtime.py`, `../algorithms/test_decomposition_runtimes.py` | `manual_external` | Core-owned local Ray worker, decomposition, and execution receipt contracts | Isolated Linux container with the locked Core environment |
| Distributed algorithms | `../integration/test_distributed_algorithm_local.py` | `manual_external` | Collective and MapReduce execution, sharding, receipts, and Bundle atomicity | Isolated multi-worker Ray environment |
| Core algorithm contract Ray Jobs | `../../scripts/run_algorithm_contract_ray_jobs_it.sh` | `manual_external` | Fixture Bundle installation, portable execution channels, offline dependency delivery, Core graph partition contracts, and Framework Native role coverage | Lifecycle-owned Docker Ray Jobs cluster, MinIO, and two workers |
| Ray runtime environment | `../integration/test_ray_runtime_env.py` | `manual_external` | uv runtime-environment propagation into Ray workers | Host capable of starting the required Ray runtime |

## Core Algorithm Contract Ray Jobs Suite

Run the fixture-only external suite from the repository root:

```bash
./scripts/run_algorithm_contract_ray_jobs_it.sh
```

The runner builds the current Core Wheel and test fixture Wheels, prepares
offline Bundles, starts a unique Docker Compose Ray cluster with MinIO, and runs
the third-party plugin, portable execution, Core graph partition, and
Framework Native role coverage tests inside the owned Ray head. It captures
pytest, Ray Job, image, and service logs under
`/tmp/tributo-algorithm-contract-it-*`, then removes only that Compose
project's containers, network, and volumes. It does not install the official
`tributo-algorithms` distribution or certify its multi-node profiles.

## Inference Ray Jobs Suite

Use only the lifecycle-owned runner:

```bash
./scripts/run_inference_it.sh
```

Do not invoke `test_inference_ray_jobs.py` against a developer Ray cluster.
The test module fails when the Compose ownership marker is absent. The runner
uses `inference-it-versions.conf`, creates a unique Compose project, exposes no
host ports, and runs pytest inside `ray-head`. The locked `lance-ray` and
`pylance` versions are verified before the suite. The head has zero Ray CPUs,
so model actors execute on the independent worker.

An EXIT/INT/TERM trap captures logs and executes project-scoped `down
--volumes --remove-orphans`. The runner verifies that project-labelled
resources are gone; no prune, global deletion, or shared-image cleanup is
permitted. Test and service logs remain under
`/tmp/<compose-project>-*.log` after cleanup.

---

## Tune External Validation Gate

Run the Tune-only Gate from the repository root:

```bash
./scripts/run_tune_it.sh
```

The runner creates a unique `tributo-tune-it-<timestamp>-<pid>` Compose
project, submits the workload through the Ray Jobs API, and stores test,
cluster-readiness, and service logs under `/tmp/<project-name>/`. It removes
only that project's containers, network, and volumes. The Gate scales the Ray
worker service from one to three replicas, adding one worker at a time. After
each step, it requires the Ray State API to report the exact head-plus-worker
node count for three consecutive samples before continuing, avoiding concurrent
worker registration pressure. The final one-CPU head and three two-CPU workers
provide seven logical CPUs. Two outer Tune trial actors and their two inner Ray
Train placement groups require six CPUs in total, leaving one CPU of scheduling
headroom.

The `trials` directory is a Tributo-reserved namespace passed to Ray Tune as
its storage root, so Tune owns recovery state below `output_path/trials` and
Tributo does not delete it. With local storage, the inner Ray Train run starts
under the trial driver staging directory and Ray's final experiment sync
persists it below the corresponding `Result.path`. With remote storage, the
inner run writes to its isolated persistent URI directly. The Docker Gate uses
a run-scoped volume, so its isolated test artifacts are removed with the
Compose project after logs have been captured.

---

## Model-Export External Validation Gate

Run the bounded named subset from the repository root:

```bash
./scripts/run_model_export_it.sh --suite ci
```

It covers the pinned component contract, first-party conformance, real MLflow
Hook contract, and distributed walking skeleton. Run the release-oriented
superset explicitly when the trainer Bundle and full S3/MinIO contracts are
also required:

```bash
./scripts/run_model_export_it.sh --suite full
```

Calling the runner without `--suite` remains equivalent to `--suite full` for
backward compatibility. The historical `ci` suite name describes its bounded
contents and does not authorize execution in GitHub Actions.

The script creates a unique project named
`tributo-model-export-it-<timestamp>-<pid>` (or accepts a unique
`tributo-model-export-*` project from an external operator), prepares the same content-addressed
dependency runtime used by the ingestion gate, starts one Ray head, one
independent Ray worker, MinIO, and MLflow, and stores traceable logs under
`/tmp/<project-name>/`. The checkout is copied into a run-scoped source volume
and mounted read-only; Compose neither builds nor implicitly pulls images.

Compose readiness is transitive: the Ray head becomes healthy only after both
the Ray control plane and MinIO health endpoint respond, while `up --wait`
also waits for MLflow's own health check. Tests therefore never race a merely
started object-storage container.

An `EXIT` trap is installed before startup. On success, test failure, or
interruption it runs project-scoped Compose cleanup with volumes and orphans,
then checks that:

- no container carrying that exact Compose project label remains.
- no network or volume carrying that exact Compose project label remains.

The runner also snapshots pre-existing container IDs, names, projects, and
states. Any drift is reported as concurrent host activity for diagnosis, but
does not override the project-scoped result: another integration-test project
may legitimately restart or remove its own containers while this gate runs.

The runner never calls `docker stop`, `docker restart`, `docker rm`, or a prune
command against an unscoped target. It does not publish host ports or assign
fixed container names.

The CI impact planner reports this suite when relevant paths change. Execution,
log retention, and cleanup remain the responsibility of the external
lifecycle-owned runner.

## Pinned Component Contract

[`component-versions.env`](component-versions.env) declares the shared shell
runner components used by the model-export and ingestion external validations.
[`runtime-profiles.json`](runtime-profiles.json) selects the package checks for
each managed runtime. These profiles resolve package versions from `uv.lock`
and share pinned image inputs from
[`tools/tributo-runtime-full.json`](../../tools/tributo-runtime-full.json).

Ray, Hive, MinIO, and PostgreSQL image references include immutable SHA-256
digests. All Docker IT runtime profiles use host uv with `0.11.23` as the CI
baseline to validate the lock and export hashed requirements. A different
local uv version warns and proceeds only when locked validation and export
succeed. The inference and full-runtime images install the host-built Tributo
wheel and do not pull uv or standalone Python tool images.
`test_it_component_versions.py` ties all Python versions to `uv.lock` and
fails if the Dockerfile or Compose file bypasses the version contract.

## MLflow Hook Suite

The Hook suite validates committed-Bundle provenance against the MLflow server
created by the isolated model-export profile. It verifies Bundle URI, digest,
tags, artifact upload, replay behavior, and required/optional failure semantics.
It also asserts that no Model Version is created.

The supported entry point is the complete runner above so cleanup remains
automatic. Do not invoke the suite against a shared or pre-existing MLflow
service.

---

## Data Ingestion External Validation Gate

Run the complete Data Ingestion Docker gate from the repository root:

```bash
./scripts/run_data_ingestion_it.sh
```

This is the only supported lifecycle entry for
`test_data_ingestion_dual_engine.py`. Host uv first checks `uv.lock` and exports
hashed requirements without the Tributo project. It computes a dependency-only
runtime key from the actual uv version, exported-requirements digest, runtime
profile, Dockerfile, effective Docker ignore file, `pyproject.toml`, `uv.lock`,
version contract, and Docker platform. A matching
`tributo-it-runtime:data-ingestion-<runtime-key>` image is validated and reused;
when missing, exactly one process builds it through a profile/key/platform/
daemon-scoped file lock and a single `docker buildx build --load` output.

Compose never builds or implicitly pulls an image. The runner explicitly
prepares digest-pinned Ray, MinIO, Hive, PostgreSQL, and ClickHouse images. `source-init` and
`workspace-init` reuse the already prepared Tributo Runtime; there is no
standalone Python tool image. The checkout is copied once into a run-scoped
source volume and mounted read-only on the Ray head and worker. The snapshot
also projects deterministic
`importlib.metadata` and entry-point metadata from `pyproject.toml`, so Tributo
remains source-delivered without installing it into the dependency runtime.
Test data, caches, and temporary files use a separate writable volume. The suite
records the long-running container IDs and source digest, reuses that same
cluster for all test groups, and then removes only its unique Compose project's
containers, network, and volumes.

The stable runtime and third-party images remain available for later runs.
Before preparation and after scoped cleanup, the runner compares Docker image
IDs and fails if the run added a dangling or `<none>` image; it never invokes a
global prune or deletes an unattributed image. Runtime retention can be audited
without deletion:

```bash
python3 tools/tributo_it.py runtime-gc-dry-run --profile data-ingestion
```

For a source-only change, the runtime key remains unchanged and the existing
runtime is reused. Set `TRIBUTO_IT_RUNTIME_REGISTRY` to an immutable GHCR
repository to prefer a published runtime before the local Buildx fallback.

The CI impact planner reports the ingestion suite when its source, contracts,
runtime definition, or runner changes. The external runner obtains one
content-addressed runtime, starts one zero-CPU Ray head, one Ray worker, MinIO,
PostgreSQL 16.14, and HiveServer2 4.2.0 with
`docker-compose.data-ingestion.yml`, freezes the checkout in a run-scoped
read-only volume, and requires Driver/Worker version, snapshot, Hive
projection, PostgreSQL Ray conformance, and Iceberg-on-MinIO evidence.
Infrastructure absence cannot be represented as passing evidence.

## Lance Vector Index External Validation Gate

Run the complete distributed Lance vector gate from the repository root:

```bash
./scripts/run_lance_vector_index_it.sh
```

The runner reuses the same content-addressed dependency runtime and isolated
Ray head, worker, and MinIO lifecycle as the ingestion gate. It invokes only
the public Lance-Ray build, search, optimize, and compaction entry points from
production code. The test-only coordinator appends a real Lance fragment after
Lance-Ray freezes its fragment batches, proving that Tributo reports partial
coverage instead of claiming a fixed build snapshot. The suite also verifies
global Top-K against a brute-force baseline, IVF_PQ recall, unindexed fallback,
fast search, S3 Parquet delivery, Ray Jobs receipts, and post-compaction
fail-closed coverage evidence.

Ray Job requests use the Ray control plane as a trusted administrative
boundary. The complete serialized request is limited to 64 KiB; this is
separate from the 65,536-dimension limit for direct in-process search calls.
The query vector is excluded from ordinary Tributo logs and receipts, but Ray
administrators who can inspect Job runtime environments can view the encoded
request and therefore must be treated as trusted operators.

Inline search delivery is bounded by both `inline_max_rows` and
`inline_max_bytes` (1 MiB by default). Larger results must use materialized
Parquet delivery. S3 materialization uses a conditional create and refuses to
replace an existing object, including when two jobs race for the same output
URI.

## Redis Stream Message Format (Protocol v2.0)

**Training Task** (downstream → Tributo):

```
XADD tributo:training:tasks * \
  job_id "train-job-001" \
  payload '{"job_id":"train-job-001","algorithm":{...},...}'
```

**Training Event** (Tributo → downstream):

```
XADD tributo:aimodel:training:events:train-job-001 * \
  job_id "train-job-001" \
  payload '{"protocol_version":"2.0","event_type":"COMPLETED",...}'
```

Each stream entry contains exactly two fields: `{job_id, payload}`.
`payload` is the full JSON string of the business object — field flattening is forbidden.

---

## Troubleshooting

The Data Ingestion runner prints every lifecycle command and preserves the test
and service logs under `/tmp/tributo-it-logs/<compose-project>-*.log`. Do not
start, rebuild, or clean its Compose file manually: rerun the lifecycle-owned
entry after inspecting those logs. A failed run still performs exact-project
cleanup and reports any remaining labelled resource or new dangling image.
