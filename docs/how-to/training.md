# Training on Ray

Run XGBoost, X-Learner, DNN, and PU through real distributed state coordination.
XGBoost and X-Learner use framework-native coordination; PyTorch algorithms use
the unified `TorchRecipe` or `RayTorchAdapter` contract and one Core-owned Ray
Train Torch Runtime. A one-worker local run is supported
but is not reported as distributed training.

Formal algorithms choose an explicit `local` or `cluster` execution profile.
The local profile owns an in-process Ray runtime. The cluster profile attaches
with `address="auto"`; KubeRay RayJob, Cluster Launcher, or an external manager
owns cluster creation and cleanup. The legacy JSON value `kubernetes` remains
an input alias for `cluster`, but new output is deployment neutral.
`DistributionSpec.supported_execution_profiles` declares implementation
compatibility; the separately reported validated profiles are the environments
that have direct environment evidence. Core's manual Ray Jobs contract suites
use fixture plugins with a fixed Core Wheel to verify generic sharding, state
coordination, receipts, and Bundle semantics; they do not install or certify
the aggregate algorithm Wheel. Algorithm-specific unit and package-conformance
tests run in the algorithm repository. There is currently no real multi-node
Gate for the aggregate algorithm Wheel.

Ordinary third-party PyTorch models should implement `TorchRecipe`; framework-
owned loops should implement `RayTorchAdapter`.
Advanced packages may implement `CollectiveAlgorithm`, `MapReduceAlgorithm`,
or `FrameworkNativeAlgorithm` and publish a
`DistributedAlgorithmDescriptor` through the `tributo.algorithms` entry-point
group. Ray Joblib is available through the declared joblib estimator strategy. Arbitrary
sklearn estimators are not automatically converted to distributed models.

## XGBoost temporary training input

Set `algorithm_config.data.materialization` to `{}` to prepare each Ray Train shard
once in its worker's local temporary directory before fitting. An absolute
`path` selects a local scratch parent on each worker. An `s3://bucket/prefix`
`path` selects temporary S3 storage using the worker's S3 environment.
Training and batch inference share the same temporary-storage implementation.
`prepared_input_rows` and `prepared_input_bytes` report exact per-role totals
before fitting and in the successful execution metrics. The byte count measures
written Parquet files. Fitting reads the prepared shards.

To receive the preparation totals in the calling thread before fitting, use
Ray Train V2 and pass `on_input_prepared` in `InputExecutionContext`:

```python
from tributo.algorithms.spi import InputExecutionContext

input_context = InputExecutionContext(
    inputs,
    on_input_prepared=lambda rows_by_role, bytes_by_role: print(
        dict(rows_by_role), dict(bytes_by_role)
    ),
)
result = dispatcher.execute(request, input_context, resolution_context=resolution)
```

The callback receives read-only mappings. Workers wait for it to return before
creating their training matrices. Raising an exception rejects the prepared
input, ends the attempt and releases its temporary files. The callback stays
in the calling process; it is not part of the serialized algorithm plan.
For Tune, the calling process is each trial's driver.

Use a job-owned ephemeral volume for hard-kill cleanup on KubeRay. Set the
worker scratch path (or `TMPDIR`) to that volume and configure the RayJob to shut
down its job-owned cluster on completion. On a shared cluster, configure
node-local cleanup for terminated jobs. For S3, configure lifecycle expiration
and incomplete multipart-upload cleanup under the dedicated prefix, with
retention longer than the longest allowed job. For versioned buckets, include
noncurrent object versions and expired delete markers. Workers actively delete
their scratch files on exit when able to run cleanup. A worker error can cause
Ray Train to force-stop peers that are still reading or waiting in a collective.
Their remaining files are reclaimed by the same volume or S3 lifecycle policy.
This mode requires `ray.max_failures=0`. If a shard cannot be replayed, submit a
new job to prepare and count the input again. Native controller and preemption
recovery are also disabled for this temporary-input mode.

## Portable Tune Intermediate Metrics

`PortableTuneRunner` accepts Ray's `TuneConfig`, `RunConfig`, and a parameter
space with flat dot-path keys, and returns Ray's `ResultGrid`:

```python
from ray import tune
from ray.tune.schedulers import ASHAScheduler
from tributo.training.portable_tune import PortableTuneRunner

config = tune.TuneConfig(
    metric="train-logloss", mode="min",
    scheduler=ASHAScheduler(time_attr="training_rounds", max_t=100),
)
runner = PortableTuneRunner(
    descriptor, request, config, {"model.learning_rate": tune.grid_search([0.01, 0.1])},
    input_context, resolution_context, progress_attr="training_rounds",
)
results = runner.run(run_config=tune.RunConfig(storage_path="/shared/tune"))
best = results.get_best_result()
```

The cluster must be initialized and the storage path must be accessible to all
trial nodes. For native ASHA, `time_attr` must match `progress_attr`; the
current check reads Ray's internal scheduler field, so compatibility is tested
against the locked Ray version. Portable Tune's former `TuneSearchConfig` and
`output_path` interface is replaced by Ray configuration objects. Arbitrary
pause/resume schedulers and Tune trial recovery are not supported.

For XGBoost running with Ray Train V2, enable
`training.checkpoint_interval_rounds` and set `progress_attr` to the reported
progress field. Configure ASHA's `time_attr` and `max_t` in the same units.
FIFO also receives intermediate reports. Use
`progress_attr="training_rounds"` with an emitted metric such as
`metric="train-logloss"`. Core recognizes the XGBoost recovery report's training
phase; other algorithms and XGBoost runs without periodic reports retain their
final metric report. A periodic XGBoost report missing the configured progress
field fails the trial. Intermediate reports do not create Tune checkpoints.
HyperBand cannot use intermediate reports because portable Tune does not yet
restore a paused trial's training checkpoint; HyperBand without `progress_attr`
retains its final-report behavior.

Portable Tune rejects `resume_from` in its execution envelope. Start a separate
formal run to use a compatible training checkpoint.

## Fitted Tabular Preprocessing

Portable Torch requests may set `AlgorithmRequest.preprocessing` to a
`PreprocessingSpec` serialized as a dictionary. Declare the raw features in
the same order as each input binding. Core fits the specified operations on
the `train` role and applies the fitted state to the other input roles before
training. The published Bundle includes the state and model feature order.
The current supported operations are numeric mean or constant imputation with
optional standard scaling, and categorical mode or constant imputation with
ordinal or one-hot encoding. Choose the unknown-category policy explicitly.
Framework-native and other runtimes reject this option until they support it;
Torch cross-run recovery remains unsupported.
Set `model_input_order` to `"fitted"` only when the selected Torch implementation
packs its model inputs in the fitted feature order. Core rejects a training
request without this explicit declaration. The caller must verify the
implementation's input order; Core cannot inspect arbitrary batch adaptation.

## Bundle publication

Formal training uses `ExecutionRequest` and publishes a Bundle using the
selected algorithm's declared output configuration. Set an explicit destination
in the algorithm configuration and consume the published Bundle URI.

## X-Learner Causal Training

Use the formal `x_learner` algorithm for binary-treatment, binary-outcome
uplift modeling. It composes five native Ray Train XGBoost fits, reports CATE,
four quadrants, Uplift, Qini, AUUC, and ATE, and publishes a batch-inference
Bundle. See [Train an X-Learner uplift model](x-learner.md) for its input roles,
fixed formula, configuration, output semantics, and limitations.

## DNN and PU Training

DNN and PU use the same Core-owned Ray Train Torch Runtime. Their algorithm
packages declare model configuration, input roles, and Bundle artifacts.

The Core MapReduce contract supports external algorithms that map disjoint
shards to bounded state and merge it in a balanced Ray reduction tree. The
runtime cross-checks the Driver's bounded input count against the total rows
consumed by map workers before declaring complete coverage. See
[Custom distributed algorithms](custom-distributed-algorithms.md) for the SPI.

Use `tributo algo run --config execution.json` for the formal path. The JSON
envelope selects `profile: "local"` or `profile: "cluster"`; both profiles
use the same algorithm configuration and implementation. `local` creates an
owned Ray runtime in the calling process. A cluster invocation attaches to the
Ray runtime created by KubeRay, Cluster Launcher, or an external manager; it
does not submit a second job.

Start from `examples/distributed_algorithm_execution.json`, which requires a
compatible X-Learner installation. Replace its example paths with accessible
data and storage locations. For a KubeRay job, set the envelope profile to
`"cluster"`, use storage accessible to the relevant cluster nodes, bake the
JSON and installed Python packages into the image (or mount them), and use
`examples/kuberay/distributed-algorithm-rayjob.yaml` as
the deployment skeleton. The RayJob manifest is Kubernetes YAML; Tributo's
persisted algorithm configuration remains JSON. KubeRay owns deployment and
cluster lifecycle; Tributo owns the algorithm contract already exercised by
the Docker multi-node Ray Jobs Gate. Application users invoke KubeRay directly
or provide the resulting Ray Jobs endpoint to the deployment-neutral submitter.

## Checkpoint compatibility

Checkpoint recovery validates the selected algorithm, runtime, and saved state.
Retain the existing checkpoint reader and use the matching algorithm version.

## S3 Authentication

Three methods, in order of preference:

1. **IAM Role** (recommended for production) — no config needed; workers assume the role.
2. **Environment variables** — set `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`.
3. **Explicit config** — pass `s3` dict in the data config with `access_key_id`, `secret_access_key`, `endpoint`.

## Resource Tuning

| Parameter | Guidance |
|---|---|
| `worker_count` | Formal execution envelope: one for supported single-machine development, two or more for a receipt-verified distributed model. |
| `ray.num_workers` | Compatibility field for DNN/PU/XGBoost; when present it must equal formal `worker_count`. |
| `use_gpu` | Requires GPU workers and a GPU-capable framework build: XGBoost for tree training or PyTorch for DNN/PU. |
| `num_cpus_per_worker` | XGBoost option; default 1. Increase when each worker has spare CPU. |

## See Also

- Example: `examples/distributed_algorithm_execution.json`
