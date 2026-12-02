# Run batch inference

Run Bundle-aware distributed batch inference across a Ray cluster. The current
production flavor matrix contains `onnx-runtime-v1` and the safe native
`xgboost-native-v1` JSON/UBJ flavor.

## Bundle-aware request

Formal requests use strict named bindings. Table columns and model tensor names
are separate, and outputs are selected by name rather than by position.

The compatibility facade resolves data, model, and output configuration through
the top-level composition root. The Ray executor itself receives a format-neutral
PredictionKernelFactory and BoundResultSink; it does not branch on ONNX, UBJ,
XGBoost JSON, Parquet, or database target kinds. Advanced orchestration
can call `run_prepared_inference()` with an already-opened Ray input and already
bound runtime/output ports. Its `PreparedInferencePlan` contains only tensor
bindings, Ray execution policy, output-port identity, and opaque provenance;
the source request, Bundle selection, and result-target request have already
been removed.

```python
from tributo.data import IngestionRequest, ParquetSourceConfig
from tributo.inference import (
    BundleModelReference,
    InferenceRequest,
    InputBindingSpec,
    OutputBindingSpec,
    ParquetResultSinkRequest,
    TensorInputBinding,
    TensorOutputBinding,
    run_inference,
)

request = InferenceRequest(
    model=BundleModelReference(
        uri="s3://models/classifier/bundle",
        expected_manifest_sha256="0" * 64,
        storage_profile="model-store",
    ),
    input=IngestionRequest(
        source=ParquetSourceConfig(path="s3://data/input/*.parquet"),
        engine="ray",
        storage_profile="source-store",
    ),
    input_binding=InputBindingSpec(
        tensors=(
            TensorInputBinding(
                tensor_name="float_input",
                columns=("feature_0", "feature_1"),
                dtype="float32",
            ),
        ),
        passthrough_columns=("entity_id",),
        # Default "error" rejects NaN. Use "allow" only when the model
        # explicitly treats NaN as a missing value, such as XGBoost.
        nan_policy="error",
    ),
    output_binding=OutputBindingSpec(
        tensors=(
            TensorOutputBinding(
                tensor_name="label",
                column="prediction",
                semantic="label",
            ),
            TensorOutputBinding(
                tensor_name="probabilities",
                column="score",
                semantic="probability",
            ),
        )
    ),
    result_sink=ParquetResultSinkRequest(
        uri="s3://results/predictions",
        storage_profile="result-store",
    ),
)

result = run_inference(request)
```

`InferenceRequest` never accepts plaintext credentials. Configure each domain
with a storage-profile reference or the provider's environment/IAM chain.
Source credentials are not copied to model acquisition or result output.
For Ray Data sources and result sinks, a named profile must resolve inside the
cluster through `TRIBUTO_STORAGE_PROFILE_<NAME>`; an unresolved boto3 named
profile is rejected instead of silently falling back to another domain's
default credentials. The default IAM/environment chain remains available when
the request omits the profile name.

The distributed batch path compiles table columns directly into the named
model tensors declared by `input_binding`; it does not execute DNN/PU
`FeatureTransformer` state. Batch requests for DNN/PU Bundles must therefore
bind already-preprocessed columns. Raw-feature preprocessing for these Bundles
is provided by `IdentityPredictor` in the v1.0.0 online-serving path.

For a Bundle containing the newer fitted preprocessing state, set
`InferenceRequest.preprocessing` to `PreprocessingInput(mode="raw",
raw_columns=(...))` for raw records. For already-transformed records, use
`PreprocessingInput(mode="prepared", state_sha256=...)` with the fitted
state file's SHA-256 from the Bundle manifest. Bind the model columns in their fitted
order in both modes. The Bundle and input declaration must agree; a missing
mode or mismatched state is rejected. This fitted-state path is currently for
batch inference; online serving rejects it.

Source profile resolution and source-local S3 precedence are owned by the Data
Gateway. Inference does not merge provider options or copy source credentials
into its model and sink adapters.

Batch inference in v1.0.0 requires the explicit Ray ingestion engine. Input feature projection is appended through the
shared Data Transform IR. The final result includes the Data Gateway's
credential-free ingestion receipt alongside the sink receipt.

## Count and consume temporary input

Set `RayExecutionPolicy(materialization=InputMaterialization())` to prepare
input on each inference worker's local disk before predicting. Import
`InputMaterialization` from `tributo.data`. Its optional `path` selects an
absolute local scratch parent or a dedicated `s3://bucket/prefix`. For S3 scratch,
install `tributo[s3]` on the workers and configure credentials in their environment
or through IAM. The source, model and output resolve their own storage configuration.

Ray supplies disjoint streaming shards. Each owning actor writes its shard,
reports exact rows and written Parquet bytes, then reads that same shard for
prediction. The driver receives only metadata. Reserve CPU capacity for input
reads in addition to the configured predictor actors. Before starting streaming
splits, the executor checks that actors fit and their placement leaves room
on one node for a read task. The built-in Doris binding uses its configured
`ray_remote_args.num_cpus` when it exceeds the default minimum of one CPU.
For a pre-opened Dataset with custom read resources, size the cluster for those
resources.

Prediction is pulled one prepared row group per actor RPC. Pausing the consumer therefore
limits actor output production to the outstanding batch; Ray Data controls
the downstream block buffers. Requests address stable row groups, so a schema
pre-read followed by a full write replays the complete prepared input.
Replay preserves physical Arrow columns and native tensor shapes.

To receive the count before prediction, supply an executor callback:

```python
from tributo.data import InputMaterialization
from tributo.inference import RayExecutionPolicy
from tributo.inference.executor import RayMapBatchesExecutor

request = request.model_copy(update={
    "execution": RayExecutionPolicy(
        concurrency=2,
        materialization=InputMaterialization(),
    ),
})
executor = RayMapBatchesExecutor(
    on_input_prepared=lambda rows, size_bytes: print(rows, size_bytes),
)
result = run_inference(request, executor=executor)
```

Successful results expose `input_rows` and `metrics["prepared_input_bytes"]`.
The executor closes every input owner on completion or failure. A cleanup
failure after the output has committed is logged and counted in
`metrics["input_cleanup_failures"]`; the committed output retains its
successful status. Missing input or an owner failure fails the current attempt.
On preparation failure or Python interruption, pending preparations receive
Ray's cooperative cancellation signal. The writer polls it while waiting for split
batches and can unwind once any Arrow I/O call returns. All owners share one
30-second deadline to acknowledge cleanup. The executor logs and counts any
timeouts, then terminates the remaining actors.

For process termination, use job-owned disk-backed ephemeral volumes and
KubeRay job-cluster shutdown, as with temporary XGBoost input. A shared cluster
requires node-side cleanup of terminated jobs. S3 scratch requires lifecycle
expiration and incomplete multipart-upload cleanup, with retention longer than
the longest job. Include noncurrent versions and expired delete markers for a
versioned bucket. Ray Jobs reaching a terminal status alone does not remove
arbitrary files on surviving nodes.

## User-provided predictors

A `PredictorReference` names an importable factory that returns an object with
`predict(inputs)` and `close()` methods. `inputs` and the return value are
mappings of tensor names to NumPy arrays. Tributo loads the factory inside each
Ray Data actor; model initialization stays in user code.

```python
# example_predictor.py, available to Ray workers
class IncrementPredictor:
    def predict(self, inputs):
        return {"prediction": inputs["value"] + 1}

    def close(self):
        pass
```

Use the same `InferenceRequest` shown above, replacing its model and bindings:

```python
from tributo.inference import (
    InputBindingSpec, OutputBindingSpec, PredictorReference,
    TensorInputBinding, TensorOutputBinding,
)

request = request.model_copy(update={
    "model": PredictorReference(factory="example_predictor:IncrementPredictor"),
    "input_binding": InputBindingSpec(tensors=(
        TensorInputBinding(tensor_name="value", columns=("value",), single_column_mode="scalar"),
    )),
    "output_binding": OutputBindingSpec(tensors=(
        TensorOutputBinding(tensor_name="prediction", column="prediction", semantic="score"),
    )),
})
result = run_inference(request)
```

The callable receives `PredictorReference.options` as keyword arguments. Its
code and dependencies must be available to the Ray workers. References identify
trusted executable code; they do not attest its contents. Bundle signatures are
not available for user Predictors, so the caller owns the tensor bindings.
A Predictor result records its factory reference; Bundle ID and manifest digest
are absent. Tributo does not choose a model class, tokenizer, task, pooling
strategy, normalization, or embedding metadata.

Submit the same request as a detached Ray Job with
`submit_inference_request(request)`. The request is resolved once before
submission, including manifest digest, role, flavor, data identity, run ID,
attempt ID, and deterministic Ray submission ID.

`null_policy="error"` rejects explicit Arrow/object NULL values.
`nan_policy="error"` is separately fail-closed because Ray's NumPy batch
boundary can represent nullable numeric Arrow values as NaN. Set
`nan_policy="allow"` only for a model whose runtime defines that missing-value
behavior. The same policies apply to passthrough and preserved feature columns,
so retained output data cannot bypass the binding contract. A non-finite
floating-point value is never cast to an integer dtype because that conversion
would irreversibly corrupt the value. Binding dtypes use the canonical names
supported by the runtime; invalid aliases fail during request validation
instead of inside a Ray actor.

The shared Bundle runtime also validates every actual output array after model
execution: output names, ndarray type, dtype, rank, fixed dimensions, and the
row-preserving batch dimension must match the loaded model contract.

## Post-training inference

After training has published a Bundle, pass only its immutable `BundleRef` and
the training run ID to `PostTrainingInferenceAction`. `mode="inline"` continues
inside the current Ray Job; `mode="detached"` submits another Ray Job. Both
modes reload and verify the published Bundle through the same request,
resolver, runtime, executor, and sink path as standalone inference.

Trainer objects, checkpoints, Boosters, and PyTorch modules are not accepted at
this boundary.

Detached post-training submission accepts the same `env_vars` and
`project_root` arguments as standalone submission. Use `env_vars` to transport
named storage-profile definitions into the Ray Job; credentials remain outside
`PostTrainingInferenceAction` and the serialized inference request.

## Migration and Ray Jobs

The former `InferenceConfig`, `run_batch_inference`, and JSON job entry points
have been removed. Create an `InferenceRequest`, provide explicit tensor
bindings and a result sink, and call `run_inference` or
`submit_inference_request`. Import a raw ONNX artifact with
`ArtifactModelReference` or supply a `PredictorReference` for user-owned code.

Resolved request submission transports the credential-free plan through
`TRIBUTO_INFERENCE_PLAN_B64`. The encoded value is limited to 65,536 bytes.

## Identity Predictor Output Contract

`IdentityPredictor` distinguishes probabilities from logits by the verified
ONNX output name. Names containing `probab` are consumed as probabilities;
names containing `logit`, and the exact name `output`, are treated as logits
and receive a sigmoid transformation. Any other output name is rejected.

`torch-onnx-v1` in v1.0.0 exports its single output with the name `output`.
Consequently, a Torch model used with `IdentityPredictor` must return one
binary logit per row from `forward()`. A model whose final layer already
applies sigmoid or softmax does not satisfy this contract and would otherwise
be transformed twice. Explicit output-semantics metadata is a future,
triggered capability; until then, do not use probability-returning Torch
models with this predictor.

## S3 Authentication

Use IAM, environment variables, or independent source, model, and result
storage profiles. Configure each domain separately; plaintext credentials
are rejected in the inference request.

For a canonical SQL input with an S3 output, the output sink remains separate
from the SQL connection. Configure output credentials through IAM or the AWS
environment; SQL connection credentials are not reused as S3 credentials.

## External model systems

`RegistryModelReference`, `ArtifactModelReference`, and the explicit
`ModelImporter` protocol are alpha contracts. The first-party importer is:

- `tributo.artifact` acquires an explicit local, `file://`, or `s3://` artifact.
  It supports ONNX and native XGBoost JSON/UBJ when the caller provides the
  exact format, flavor, and typed input/output signature. An optional expected
  digest adds a caller-supplied precondition; the importer always computes and
  records the acquired content digest. The native XGBoost flavor has one
  canonical `float_input` tensor; the importer rejects any other input field
  name before acquiring or publishing the artifact.

  Use `format_id="ubj"` or `format_id="xgboost-json"` with the shared
  `xgboost-native-v1` runtime flavor. The former first-party
  `format_id="xgboost"` plus `options.variant` shape is accepted only as a
  deprecated input and is normalized before import; third-party providers are
  not rewritten.

The first-party importer publishes and verifies a Tributo Bundle before Ray
execution. It does not put a live model or SDK client in the resolved plan.
Safetensors remains fail-closed without a trusted architecture and
ModelFactory; it is not inferred from the file extension.

`import_bundle_uri` is required because Tributo does not yet configure a
default Artifact Repository. It must identify a durable location accessible to
the Ray workers; `import_storage_profile` authenticates only that destination.
External importers require typed signatures and do not expose the legacy
`unsafe` escape hatch. Explicit unsafe compatibility is limited to callers
that already hold a `BundleModelReference` for an old Bundle.

## Reproducible integration gate

Inference integration tests must run through the repository-owned entry point:

```bash
./scripts/run_inference_it.sh
```

The runner builds an isolated Docker Ray cluster and a test-owned MinIO
service. It verifies the Python, Ray, uv, model-runtime, and
data-library versions before pytest starts. Those versions and immutable
infrastructure image digests are recorded in
`tests/integrations/inference-it-versions.conf`.

Each invocation uses a unique Compose project without host ports or fixed
container names. On success, failure, interrupt, or operator cancellation, the
runner captures logs and removes only that project's containers, network, and
volumes. It verifies that no project-labelled resource remains and that every
container which existed before the test still exists in the same state. The
runner never performs a Docker prune or shared-image cleanup.

Ray Data executes the lazy input, model, and distributed write graph from the
terminal sink action. Failures that the public Ray API cannot attribute to one
operator are reported as `materialization`, rather than incorrectly claiming
that the model or Sink alone failed. Sink configuration/profile failures remain
`sink` failures. Executor retry hints remain conservative; detached retries
require an explicit classifier in the Ray Job adapter.

Once a ResultSink returns its receipt, the output commit is the terminal data
fact. A subsequent input-lease `close()` failure is logged with only its error
type and does not retroactively mark the committed result failed or make it
retryable.

```python
from tributo.inference import ArtifactModelReference

xgboost_model = ArtifactModelReference(
    provider_id="tributo.artifact",
    uri="s3://external-models/fraud.ubj",
    storage_profile="external-model-store",
    format_id="ubj",
    flavor_id="xgboost-native-v1",
    architecture_id="xgboost",
    expected_sha256="0" * 64,
    import_bundle_uri="s3://models/tributo-imports",
    import_storage_profile="model-store",
    options={
        "input_fields": [
            {"name": "float_input", "dtype": "float32", "shape": ["batch", 12]}
        ],
        "output_fields": [
            {"name": "label", "dtype": "int64", "shape": ["batch"]},
            {
                "name": "probabilities",
                "dtype": "float32",
                "shape": ["batch", 2],
            },
        ],
    },
)
```

Pass the reference as `InferenceRequest.model`. `resolve_inference()` performs
external acquisition once. Use `submit_resolved_inference()` when the plan
must be frozen before a later Ray Job submission. Bundle publication uses
`import_storage_profile`.

## See Also

- Example: `examples/batch_inference.py`
