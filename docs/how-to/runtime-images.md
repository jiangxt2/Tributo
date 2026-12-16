# Build the Tributo runtime image

Tributo provides one full runtime image definition targeting CPU
execution with the Ray baseline in the
[installation requirements](../getting-started/installation.md): Linux,
Python 3.12, and the runtime extras listed in
[`tools/tributo-runtime-full.json`](../../tools/tributo-runtime-full.json),
including model explainability. By default the builder selects the host's native
architecture. The image is dependency-closed for the selected extras and does
not install development or test dependencies. The selected extras do not include
the built-in algorithm extras: in particular, the Linux arm64 CPU dependency
export does not contain XGBoost. Workloads using those algorithms must provide
and validate their required dependencies in a suitable image. On Linux, the
locked PyTorch closure may include transitive CUDA/NVIDIA distributions; their
presence does not make this a GPU image or a GPU support claim.

Install `tributo[graph]` for external PyG models and `tributo[causal]` for
DoWhy or EconML workloads. These extras are selected by the application image.
Core graph input and sampling use Ray and PyTorch. The built-in X-Learner
uses its `xlearner` or `xlearner-cpu` extra. The shared Data Ingestion test
image installs PyTorch through `model-export-hf` and reuses the existing CPU
profile on Linux arm64; the dedicated
`causal-dependency-contract` suite installs and validates DoWhy separately.

This development revision uses stable PyPI connector packages with versions
and hashes selected by `uv.lock`. The standard CPU image gate targets Linux
arm64 and covers dependency imports, manifest sealing and the Ray Jobs worker
probe. Native `amd64`, GPU and external algorithm execution require their
own validation. The focused source compatibility gate remains a separate check.

## Prerequisites

Run the commands from the repository root with Docker Buildx, Python 3.12, and
the repository's locked `uv` environment available. The pinned Ray base image
and host `uv` export baseline are declared in
[`tools/tributo-runtime-full.json`](../../tools/tributo-runtime-full.json).

The default target is the native host architecture (`linux/arm64` on Apple
Silicon and `linux/amd64` on an x86_64 host). To build a different target,
specify it explicitly, for example `--platform linux/amd64`. A cross-platform
build is not a native runtime validation; its Ray Jobs gate must run on a
matching native host.

The builder pulls the digest-pinned Ray base from Docker Hub, verifies its
digest and platform, and gives the image a local tag before BuildKit starts.
Dependency export uses the host `uv` executable.
Docker image operations explicitly
remove both upper- and lower-case `HTTP_PROXY`, `HTTPS_PROXY`, and `ALL_PROXY`,
so PandaFan is not used for registry traffic. The locked Python wheels keep
their `uv.lock` URLs and are not rewritten to a different index.

## Build and attest the image

```bash
uv run --locked --no-sync python tools/build_tributo_image.py \
  --config tools/tributo-runtime-full.json \
  --output-dir dist/tributo-runtime-full
```

The builder performs two Buildx builds. The first discovers the installed
distribution closure. The second seals a canonical SHA-256 manifest digest in
the image label `org.tributo.manifest-sha256` and verifies that the closure did
not change. It also runs `pip check`, imports every declared runtime/Alpha
module for the selected architecture, and checks `tributo --help`.

The Python 3.12 `linux/arm64` CPU image uses the official Torch CPU Wheel from
the generated profile in `docker/tributo-runtime/cpu`. Its `test-integration`
extra selects `xgboost-cpu` at the SDK lock's XGBoost version instead of the
standard `xgboost` distribution. Select only one of these two distributions in
an environment: both provide the `xgboost` module. The SDK's normal lock keeps
the standard distribution for the existing installation path. This avoids the
upstream `nvidia-cusparselt-cu13` platform-tag defect in the CUDA dependency
closure. Every `pip check` failure stops the build; no metadata exception is
accepted. Other platforms and the SDK's original lock retain their sources.

The `Dockerfile` accepts optional `PIP_INDEX_URL` and `PIP_DEFAULT_TIMEOUT`
build arguments for download configuration. Defaults remain the public PyPI
index and 15 seconds. Overrides retain hashed installation and do not change
the direct official Torch CPU URL or the dependency lock.

The CPU profile is derived from the SDK metadata and seeded lock. Its manifest
checks both inputs and the generated files before export. Regenerate it with
`python tools/generate_cpu_profile.py` when dependency inputs change; review the
resulting lock and official Torch hash. The CPU XGBoost version must match the
standard XGBoost version in the SDK lock; other non-Torch versions must remain
in the original lock. This does not alter upstream Wheel bytes or repair GPU packages.

For a separate image builder, export the same CPU dependencies with:

```bash
python tools/host_uv_export.py --cpu --platform linux/arm64 \
  --extra graph --extra grpc --group dev \
  --output-file requirements-cpu.txt
```

The output directory contains:

- `manifest.json`: pinned image, base image, runtime extras, dependency
  closure, mirror/local image source records, Alpha capability list, and image
  digest;
- `image-profile.json`: the validated `ImageProfile` consumed by algorithm
  artifact compatibility and preflight checks; it does not change an existing
  Ray cluster's image;
- `installed-distributions.json`: the normalized image dependency inventory;
- `capabilities.json`: the Alpha capability declaration;
- `build.log`: the command/evidence log for this build.

The builder never pushes an image. Publishing a stable GitHub Release triggers
the Docker Hub workflow to build from that release tag. The workflow runs the
selected release's builder dependency/import checks before publishing to
`tosche911/tributo-runtime`. It reuses a tag when it points to the same image
and refuses to overwrite a tag that points to a different image. It writes
`published-image-profile.json` with the registry manifest digest.
The image tag is derived from the package, Python, Ray, and platform versions.
The arm64 Tributo 1.2.0 CPU image tag is
`1.2.0-py312-ray2.59.0-cpu-arm64`; later releases receive tags for their own
package version. Only stable `tributo-X.Y.Z` releases trigger automatic
publication. These are architecture-specific images; native `amd64` execution
and GPU support are not claimed. The release commit's arm64 CPU Ray Jobs gate
is recorded in the
[support matrix](../reference/support-matrix.md).

The workflow reads `DOCKERHUB_USERNAME` from a repository Actions variable and
`DOCKERHUB_TOKEN` from a repository Actions secret. It checks out the published
release tag and verifies its commit and package version. The
workflow verifies the configured Docker Hub username is `tosche911` and that
`tosche911/tributo-runtime` exists and is publicly readable before pushing.
Each release uses its committed lockfile to resolve the exact image inputs.

To retry publishing an image from an existing stable release, run
`Publish Tributo Runtime Image` from `master` with the published tag and its full
commit SHA. The workflow uses the SDK source and lockfile from the release tag
and the image build tooling from the workflow checkout.

The standard host-export builder rejects local dependency paths and exports
PyPI connector versions with SHA-256 hashes from `uv.lock`. Exporting the
closure does not by itself certify the full runtime image.

The `external_wheelhouse` option remains available for packages outside the lock:
it is copied into a named build context and installed with
`pip --no-index --no-deps`; every wheel is recorded by filename,
package/version, size, and SHA-256. Such a variant is an attested,
image-specific extension and does not change the Tributo lockfile.

The connector extras can also be installed from the source checkout outside
Docker. These commands are alternatives; run the single profile you need. To
combine profiles, pass every required `--extra` to one `uv sync` command because
each sync reconciles the environment to its selected extras:

```bash
uv sync --locked --no-dev --extra clickhouse
# The clickhouse extra includes the fixed Ray ClickHouse source.
uv sync --locked --no-dev --extra mysql          # Ray Doris over MySQL
uv sync --locked --no-dev --extra doris-flight   # Ray Doris Flight dependencies
```

Doris requests use `ray-doris`; ClickHouse requests use `ray-clickhouse`.
Requests select Ray explicitly.

## Run the image gate

The gate builds the image for the native host architecture, starts a unique
two-node Docker Ray cluster, and submits
`tests/integrations/jobs/runtime_image_gate_job.py` through the Ray Jobs API:

```bash
bash scripts/run_runtime_image_it.sh
```

An explicit target is available when the test host matches it:

```bash
TRIBUTO_IMAGE_PLATFORM=linux/amd64 bash scripts/run_runtime_image_it.sh
```

The job imports all runtime and Alpha modules on the driver and a Ray worker,
checks Ray Data materialization, and verifies the Ray/Tributo versions. The
runner writes compose logs and attestation files under a unique temporary
directory, then removes only that Compose project and its volumes.

## Runtime boundary

The full image includes the first-party data, model export, training,
Tune, serving, streaming, and explainability dependency closure. It does not include development/test dependencies, GPU
compatibility or a GPU execution gate, HDFS/ORC file readers or a KubeRay control plane. Linux PyTorch dependencies may still contain
CUDA/NVIDIA distributions; GPU drivers, GPU scheduling, and NCCL validation
are outside this image contract.
Kubernetes deployment remains the responsibility of the Ray/KubeRay
environment. Tributo selects and validates an immutable image profile; it does
not change a Ray cluster's image per submitted job.
