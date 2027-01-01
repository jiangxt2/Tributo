# Support matrix

The preceding Ray 2.59.0 source revision passed installation, targeted
contracts, focused local/S3 checks, exact-row coverage, SDK batch
prediction and the full CPU runtime image gate on Linux arm64. Connector
requirements declare minimum stable versions; the lock selects exact PyPI
versions and hashes.
Other algorithm and platform combinations retain their separate validation
requirements; the route statuses below describe existing Ray paths, and the Daft-removal change requires its own validation.

This page distinguishes implemented paths from extension contracts and
prototypes.

Capability status is independent from GitHub Actions placement. A real
environment Gate may provide support evidence while remaining an external
validation; `ci/test-suites.json` is authoritative for execution tier and
automation eligibility.

## Validation evidence

| Area | Implementation and configuration | Bounded CI evidence | External environment evidence |
| --- | --- | --- | --- |
| Bounded ingestion | Data Gateway, Provider/Binding descriptors, and engine options | `unit`, `unit-integration-contracts`, and the ephemeral `s3-contract` suite | `data-ingestion-cluster` |
| Ray ClickHouse/Doris filter pushdown | Leading supported structured filters forwarded through the native connectors | Owned `database-filter` suite and `database-filter-gate`; verified single-node CI on Linux `amd64` with real ClickHouse and Doris | Local single-node Docker Ray proof: ClickHouse single/partition/range; Doris MySQL/Flight |
| Model export and Bundle publication | Export planner, exporters, validators, publisher, and storage profiles | `unit`, `unit-integration-contracts`, and `s3-contract` | `model-export-cluster` |
| Batch and online inference | Inference plans, model flavors, sinks, and serving configuration | `unit` and `unit-integration-contracts` | `inference-cluster` |
| Tune and explainability | Capability declarations and typed job configuration | `unit` contracts | `tune-cluster` and `explainability-cluster` |
| Lifecycle log reporting | Explicit reporting session or switch, managed/external OTLP HTTP logs pipeline and Doris probe readback | `unit` reporting configuration, real SDK protocol, environment and lifecycle contracts | `log-reporting-cluster`; see [ownership and boundaries](../operations/log-reporting.md) |
| Distributed algorithms | Core descriptors, execution profiles, and portable receipts | `unit` and `unit-integration-contracts` | Algorithm-specific Ray Jobs Gates |
| Full runtime image for CPU validation | Pinned Ray base, host uv export, locked first-party extras, declared import closure, and `ImageProfile` attestation | `unit` contracts | `runtime-image` |

External suite names describe required evidence, not GitHub Actions jobs.
Quarantined serving, streaming, and legacy standalone tests do not
count as capability evidence until their lifecycle and reliability conditions
are repaired.

For distributed algorithms, compatible profiles are declared by the static
contract. Official implementations are distributed in the Tributo Wheel;
third-party implementations remain supported through the plugin SPI. Unit and
package tests do not certify a multi-node execution profile. Historical cluster
evidence remains specific to the exact Wheel, Core version, and runtime profile
that produced it.
Kubernetes remains an external substrate managed by KubeRay or another Ray
platform, not a Tributo profile or control plane.

## Data

| Capability | Status | Boundary |
| --- | --- | --- |
| Canonical source configuration and DatasetRef identity | Supported | Existing JSON shapes, fields, defaults, projection, and identity version 1; Provider/Gateway/Binding execution and provider-private options keep their own contracts |
| Local/S3 Parquet and CSV reads | Verified | Native Ray Data handle through one Gateway |
| Local/S3 Iceberg reads | Verified | Built-in bindings use PyIceberg `>=0.11.1,<0.12.0` with `PyArrowFileIO`; Ray may push `row_filter` into the scan, and empty-table schema is preserved from Iceberg metadata; broader Catalog/delete-file matrix remains gated |
| PostgreSQL structured table reads | Verified | Ray uses a single public SQL read and fails closed on parallel shard requirements |
| ClickHouse query reads | Ray adapter | Trusted single read-only SELECT/WITH query via `SqlSourceConfig.sql` and `ray-clickhouse`; query transforms remain in Ray |
| Doris SQL query reads | Ray adapter | Trusted single read-only SQL via `SqlSourceConfig.sql` and `ray-doris>=2.0`; query transforms remain in Ray. JOIN, empty schema, and error cases passed against Doris 4.0.6 with `ray-doris==2.0` |
| HDFS Parquet/CSV reads | Adapter only | Ray binding exists; real HDFS/JVM/worker gate is pending |
| ClickHouse reads | Ray filter path verified on one node | Locked `ray-clickhouse==2.0` owns single, physical-partition, integer-range reads and bounded Arrow blocks. Single-node tests with `ray-clickhouse==1.2` and ClickHouse 26.8.1.2041 verified filtered SQL and native output; broader read and multi-node Conformance remain separate |
| Doris reads | Ray filter path verified on one node | Locked `ray-doris==2.0` MySQL/Flight reads passed Doris 4.0.6 single-node filter tests. Tablet planning remains connector-owned |
| Ray ClickHouse/Doris filter transforms | Restricted exact pushdown verified | Only the supported leading filter prefix is forwarded; original ordinals remain in receipts and unsupported steps retain ordered Ray execution. Integer, boolean, finite Float64 scalar and text equality/IN support is detailed in the [read guide](../data/user-guides/read-data.md); Decimal, Float32, temporal and string ordering comparisons remain residual. Ray 2.59.0 can fail on Unicode residual filters; see the read guide for the known limitation |
| HiveServer2 structured table reads | Unsupported | The built-in Hive Provider and Binding have been removed. Future Ray Data Hive integration requires a separate compatibility assessment. |
| Native ORC file reads | Unsupported | Tributo does not implement an ORC reader. |
| Third-party ingestion Provider/Binding SPI | Implemented | Installed packages use `tributo.ingestion_providers` plus `tributo.ingestion_bindings`; bad plugins are isolated, duplicate routes never replace built-ins, and Binding selection can constrain filesystem, catalog, and storage format |
| Native bounded writes | Basic local/S3 native round-trips are implemented through `WriteGateway` for Ray Parquet, CSV, and Iceberg. The optional Ray ClickHouse binding delegates append-only writes and native row/byte receipts to `ray-clickhouse==2.0`; real-database Tributo Conformance remains required. The Ray Doris binding delegates existing-table `load`, `upsert` and `partial_update` to `ray-doris==2.0`; supported operations depend on the target table model. Mode support comes from the selected native Binding capability. Existing-target `CREATE`, missing-target `APPEND`, schema evolution, and empty writes remain provider-owned, are not general Tributo guarantees | Tributo owns control-plane validation only; Ray Data or a native integration owns data-plane writes |
| Custom Hugging Face Predictor | User-provided Ray Data/Jobs extension point | Tokenization, task semantics, output interpretation, pooling, normalization, and metadata remain user-owned |
| Database inference sinks | Adapter only | `DataWriteResultSink` routes generic targets through `WriteGateway`, including the ClickHouse and Doris bindings when installed. End-to-end inference to Doris remains unverified. Tributo does not implement a database-specific ResultSink, Distributed-table routing, or exactly-once semantics |
| Ray transform contract | Verified | Portable bounded ETL subset with Ray Conformance; execution follows the documented Ray and connector limitations |
| File glob empty-match behavior | Engine-defined | Tributo delegates discovery; exception type and timing follow the selected Ray reader |
| Bounded SQL empty result | Valid | Ingestion returns an empty native handle; Training, Inference, or another consumer decides whether empty input is acceptable |

## Training

### Registered algorithms

<!-- BEGIN GENERATED: TRIBUTO ALGORITHM SUPPORT -->
<!-- Generated by tools/generate_algorithm_support_matrix.py; do not edit. -->
| Algorithm | Lifecycle | Availability | Tested | Supported | Execution | Implementations | Topology | Distribution | Compatible profiles | Validated profiles | Input views | Limitations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <code>dnn</code> | <code>ready</code> | <code>available</code> | <code>yes</code> | <code>yes</code> | <code>fit</code> | <code>tributo.official.tabular_torch.dnn</code>, <code>tributo.official.tabular_torch.dnn.regression</code> | <code>ray_train_torch</code> | <code>ray_train_torch</code> | <code>cluster</code>, <code>local</code> | <code>cluster</code> | <code>ray_data</code> | <code>scoped_stable_profile</code> |
| <code>kmeans</code> | <code>ready</code> | <code>available</code> | <code>no</code> | <code>no</code> | <code>fit</code> | <code>tributo.official.classical.kmeans.iterative</code> | <code>ray_iterative_optimization</code> | <code>ray_iterative_optimization</code> | <code>cluster</code>, <code>local</code> | — | <code>ray_data</code> | — |
| <code>lightgbm</code> | <code>ready</code> | <code>available</code> | <code>no</code> | <code>no</code> | <code>fit</code> | <code>tributo.official.boosting.lightgbm</code> | <code>framework_native</code> | <code>framework_native</code> | <code>cluster</code>, <code>local</code> | — | <code>ray_data</code> | — |
| <code>linear_regression</code> | <code>ready</code> | <code>available</code> | <code>no</code> | <code>no</code> | <code>fit</code> | <code>tributo.official.linear_regression.squared_l2</code> | <code>ray_iterative_optimization</code> | <code>ray_iterative_optimization</code> | <code>cluster</code>, <code>local</code> | — | <code>ray_data</code> | — |
| <code>logistic_regression</code> | <code>ready</code> | <code>available</code> | <code>no</code> | <code>no</code> | <code>fit</code> | <code>tributo.official.logistic_regression.binary_l2</code> | <code>ray_iterative_optimization</code> | <code>ray_iterative_optimization</code> | <code>cluster</code>, <code>local</code> | — | <code>ray_data</code> | — |
| <code>pu</code> | <code>ready</code> | <code>available</code> | <code>yes</code> | <code>yes</code> | <code>fit</code> | <code>tributo.official.tabular_torch.pu</code> | <code>ray_train_torch</code> | <code>ray_train_torch</code> | <code>cluster</code>, <code>local</code> | <code>cluster</code> | <code>ray_data</code> | <code>scoped_stable_profile</code> |
| <code>random_forest</code> | <code>ready</code> | <code>available</code> | <code>no</code> | <code>no</code> | <code>fit</code> | <code>tributo.official.random_forest.joblib</code>, <code>tributo.official.random_forest.native_ensemble</code> | <code>ray_joblib_estimator</code>, <code>ray_parallel_ensemble</code> | <code>ray_joblib_estimator</code>, <code>ray_parallel_ensemble</code> | <code>cluster</code>, <code>local</code> | — | <code>ray_data</code> | — |
| <code>realmlp</code> | <code>ready</code> | <code>available</code> | <code>no</code> | <code>no</code> | <code>fit</code> | <code>tributo.official.realmlp</code> | <code>ray_joblib_estimator</code> | <code>ray_joblib_estimator</code> | <code>cluster</code>, <code>local</code> | — | <code>ray_data</code> | — |
| <code>tabicl</code> | <code>ready</code> | <code>available</code> | <code>no</code> | <code>no</code> | <code>fit</code> | <code>tributo.official.tabicl.joblib</code> | <code>ray_joblib_estimator</code> | <code>ray_joblib_estimator</code> | <code>cluster</code>, <code>local</code> | — | <code>ray_data</code> | — |
| <code>tabm</code> | <code>ready</code> | <code>available</code> | <code>no</code> | <code>no</code> | <code>fit</code> | <code>tributo.official.tabm</code>, <code>tributo.official.tabm.regression</code> | <code>ray_train_torch</code> | <code>ray_train_torch</code> | <code>cluster</code>, <code>local</code> | — | <code>ray_data</code> | — |
| <code>x_learner</code> | <code>ready</code> | <code>available</code> | <code>no</code> | <code>no</code> | <code>fit</code> | <code>tributo.official.causal_xlearner.xgboost</code> | <code>framework_native</code> | <code>framework_native</code> | <code>cluster</code>, <code>local</code> | — | <code>ray_data</code> | — |
| <code>xgboost</code> | <code>ready</code> | <code>available</code> | <code>no</code> | <code>no</code> | <code>fit</code> | <code>tributo.official.boosting.xgboost</code> | <code>framework_native</code> | <code>framework_native</code> | <code>cluster</code>, <code>local</code> | — | <code>ray_data</code> | — |
<!-- END GENERATED: TRIBUTO ALGORITHM SUPPORT -->

Official algorithm descriptors are distributed in the Tributo Wheel. Install
the corresponding extra before execution; see the
[algorithm installation guide](../algorithms/getting-started.md).

### Validated DNN and PU CPU profile

The DNN validation profile covers the default binary classifier only.
The [single-target regression implementation](../how-to/training.md#predict-a-continuous-target-with-dnn)
is available for explicit selection and has separate validation status.

The two-node Ray Jobs run verified `tributo algo run` for DNN and PU on
Linux arm64 with Python 3.12.15 and PyArrow 19.0.1. The
[current test profile](../how-to/training.md#validated-dnn-and-pu-cpu-training)
uses Python 3.13 and PyArrow 23.0.1 and still needs two-node validation.

The run verified the candidate and Tributo 2.0.0 wheel installations, two
workers on distinct nodes, complete input and PU group coverage, synchronized
model digests, both retry settings, and ONNX Bundle batch inference. For the
same Tributo 2.0.0 Bundles and fixed inputs, predictions from both runtimes
agreed within absolute and relative tolerances of `1e-6`.

### Training infrastructure and planned capabilities

| Capability | Status | Boundary |
| --- | --- | --- |
| Ray Tune | Implemented | Fit-only trials for capability-gated algorithms. CLI supports local and attached drivers and JSON parameter handoff to formal training. ASHA requires a supported intermediate objective. |
| Ray Train runtime | V2 | Tributo selects V2 for the Ray Train-backed algorithms it launches |
| Ray Data feature preprocessing | Implemented | Built-in tabular algorithms share the native Ray pipeline. X-Learner fits each fold independently. Model input contracts determine which Ray output types are usable. |
| Portable distributed execution | Implemented | Explicit collective, framework-native, and bounded tree-MapReduce strategies; owned local and attached cluster profiles share one contract |
| Constrained algorithm descriptor SPI | Implemented | Trusted packages from the selected image or a validated Job artifact; no arbitrary dependency resolution, isolation, hot reload, or PluginManager lifecycle |
| Algorithm Wheel distribution | Implemented | Image Profiles plus code-only `py_modules` Wheels by default; opt-in offline Wheelhouse installs use `--no-index`, an attested manifest, and the existing entry-point registry. No online dependency resolution or untrusted-code sandbox is provided |
| Graph training | Core data path | Core provides partitioned Ray graph reads and seed mini-batches for static homogeneous node tasks; no built-in PyG/DGL trainer |
| X-Learner causal estimation | Conformance-tested | Binary treatment/outcome, numeric tabular features, deterministic 5-fold cross-fitting over five native Ray Train XGBoost stages, causal report, and batch CATE inference; the previously recorded priority multi-node result is version-specific, and the built-in Wheel requires its own validation |

The tabular DNN, PU, and XGBoost implementations use formal distributed
registrations included in Tributo, with optional runtime dependencies. Graph neural networks, Transformers, and `RLlib` policies
do not yet have built-in trainers. The CLI algorithm catalog and this matrix are
generated from the same Registry projection.

## Bundle and inference

| Capability | Status | Boundary |
| --- | --- | --- |
| Local and `file://` bundle publication | Supported | Core Publisher/repository contracts, immutable identity, manifest and digest validation. Explainability and Hook behavior follow their extension contracts |
| S3 bundle publication | Supported | Core Publisher/repository contracts, manifest-last, leases, idempotency, and alias compare-and-set |
| Bundle manifest/artifact reading and integrity | Supported | BundleReader, schema-v1 fields, exact committed bytes, digest/identity checks, bounded materialization, and context lifetime; extension payload semantics are independent |
| HDFS bundle publication | Not implemented | Storage backend extension |
| ONNX Bundle model loading and prediction | Supported | BundleModelLoader/Runtime and onnx-runtime-v1 only: named tensors, typed signatures, integrity/security gates, and reader-resource lifetime; transport and orchestration are listed separately |
| Ray Data batch inference | Implemented | Actor-based model reuse |
| Batch output to local/S3 Parquet | Implemented | Database sinks are separate |
| Batch explainability | Implemented | Optional SHAP adapter over a declared Bundle role; batch-only Ray ingestion and bounded Parquet results |

Artifact capabilities are independent. "Readable" means `BundleReader` can
verify and expose the artifact; it does not imply that Tributo can execute it.

| Flavor | Exportable | Bundle readable | Batch inference | Online serving | Native attribution | Boundary |
| --- | --- | --- | --- | --- | --- | --- |
| `onnx-runtime-v1` | Yes | Yes | Yes | Yes | No | Typed signature and safe ONNX Runtime loader; model-agnostic attribution requires an explicit reference |
| `xgboost-native-v1` | Yes | Yes | Yes | Yes | Conditional TreeSHAP | Canonical `ubj` and `xgboost-json` formats share this safe Booster runtime; runtime validation proves prediction parity and eligible tree models prove exact margin reconstruction |
| `x-learner-v1` | Yes | Yes | Yes | No | No | Fixed five-Booster X-Learner composition with named CATE/component outputs and integer quadrant codes |
| `tabicl-native-v1` | Yes | Yes | Yes | No | No | Trusted pickle, pinned local TabICLv2 checkpoint and CPU inference only. See [context limits](../how-to/training.md#prepare-a-tabiclv2-context). |
| `report` | Yes | Yes | No | No | No | JSON causal report role; readable but non-executable |
| `safetensors-v1` | Yes | Yes | No | No | No | Weights-only; no trusted architecture loader |
| `torch-export-v1` | Yes | Yes | No | No | No | PT2 loader and version/device contract are pending |
| `hf-onnx-v1` | Yes | Yes | No | No | No | Dedicated runtime compatibility gate is pending |
| `onnx-int8-v1` | Yes | Yes | No | No | No | Quantized numerical compatibility gate is pending |

Executable decisions come from the plugin-derived capability registry. The
frozen support matrix remains a compatibility/documentation view and is not
used by inference core to branch on model formats.

The `hf-onnx-v1` exporter defaults to ONNX opset 18 and rejects output whose
actual opset differs from the requested value. It retains the Transformers 4.x
export path and uses the experimental Transformers 5 exporter where its API is
available; 5.19.0 is the tested 5.x baseline. For the 5.x exporter, supply
representative named tensor inputs through `ExportSource.sample_inputs` when a
text sample cannot be inferred safely. The 4.x path continues to use the
preprocessor and retains its dependency security risks. External tensor files
are included in the artifact.

The `model-export-hf` extra permits Transformers 4.40+ within 4.x and 5.19
through 5.22; the 5.20–5.22 exporter API was inspected but not exercised in the
real-model tests. Transformers 5.x export requires PyTorch 2.11 or newer, while
the shared PyTorch extra retains its lower minimum for 4.x compatibility. The
general `hf` extra does not impose these exporter-specific bounds.

For artifacts without fitted preprocessing state, bind model-ready columns.
Artifacts with Ray preprocessing state require an explicit `raw` or
`prepared` mode in batch inference and in online deployments supported by
the model flavor. Legacy fitted Bundles support both `raw` and `prepared`
batch inputs.
See [batch inference](../how-to/inference.md#bundle-aware-request) for the input
bindings and digest requirements.

## Serving and streaming

| Capability | Status | Boundary |
| --- | --- | --- |
| ONNX HTTP serving | Implemented | Ray Serve |
| gRPC serving | Optional | Install the `grpc` extra |

## Configuration and compatibility

| Contract | Status |
| --- | --- |
| Python | `>=3.12,<3.14` |
| Configuration files | JSON |
| YAML configuration | Rejected |
| Public API reference | Generated from `@PublicAPI` |
| Versioning | Semantic Versioning |
| Third-party Provider `normalize()+open()` | Independent Provider SPI retained; canonical Gateway requires `plan()` plus `EngineBinding`, and does not fallback or emit the removed adapter warning |
| Third-party bounded source | `ProviderSourceConfig` plus versioned Provider/Binding descriptors; no consumer-module source branches |

## Runtime images

| Capability | Status | Boundary |
| --- | --- | --- |
| Full Tributo runtime image for CPU validation | Linux arm64 CPU verified | Supports explicit Linux `arm64`/`amd64` targets, defaulting to the native host architecture. Python 3.12, Ray 2.59.0, locked connector packages and the runtime extras listed in `tools/tributo-runtime-full.json` are locked. The selected extras do not include the built-in algorithm extras; the Linux arm64 CPU export does not contain XGBoost. The Linux arm64 image passed dependency checks, imports, manifest sealing and the Ray Jobs worker probe. PyG, DoWhy and EconML are selected by application images. Native `amd64` execution remains unverified. Linux PyTorch resolution may include transitive CUDA/NVIDIA distributions, but no GPU support is claimed |
| Custom connector wheelhouse variant | Optional extension | An external wheelhouse remains available for packages outside the locked connector set, for optional image extensions; it does not change the Tributo lockfile |
| Runtime image attestation | Implemented | `manifest.json`, `image-profile.json`, normalized distribution inventory, and sealed `org.tributo.manifest-sha256` label |
| Runtime image Ray Jobs gate | Validation suite | Requires a unique two-node Docker Ray cluster on a native host architecture; verifies driver/worker imports, Ray Data, Jobs API submission, and the source connector package presence. `linux/amd64` requires a matching native host |
| GPU runtime image | Not implemented | The Linux dependency closure may contain transitive CUDA/NVIDIA distributions from PyTorch, but no GPU driver, scheduling, NCCL, or GPU compatibility contract has been validated |

For compatibility policy and migration paths, consult the
[API compatibility and migration guide](../STABILITY.md).
