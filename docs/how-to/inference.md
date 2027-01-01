# Run batch inference

Use a verified Bundle and a bounded input dataset. A batch request names the
Bundle role, model inputs and outputs, and result sink.

## Bundle-aware request

Prepare, tune, and train the [classification case](../examples/end-to-end.md),
then run:

```bash
python classification_case.py predict --workspace ./classifier --profile local
```

The program binds the ordered columns `usage` and `tenure` to the model tensor
`float_input`. It selects the `label` and `probabilities` outputs and preserves
the input ID for joining predictions back to the source rows. The
Bundle reference uses the SHA-256 digest recorded by training.

```{literalinclude} ../examples/doc_code/classification_case.py
:language: python
:pyobject: predict
```

Read back the `classifier/predictions/` Parquet dataset and check that its IDs
match the test dataset. The program writes `prediction-result.json` with the
holdout accuracy and sink receipt. Row counts in the receipt depend on the
selected sink. For Ray Jobs and KubeRay, use the
[cluster steps](../examples/end-to-end.md#submit-the-case-to-a-ray-cluster)
with worker-visible storage for data, models, and results.

## Configure Ray execution

Set `execution.ray_options.map_batches` for native batch options and
`execution.ray_options.actor_pool` for the ActorPoolStrategy. An elastic
pool with `min_size` or `max_size` cannot specify a fixed `concurrency`.
The Parquet writer reads `result_sink.ray_options`. For example, this
fragment sets batch size and limits concurrent writes.

```json
{
  "execution": {"ray_options": {"map_batches": {"batch_size": 256}}},
  "result_sink": {
    "uri": "/data/predictions",
    "ray_options": {"concurrency": 2}
  }
}
```

For standalone inference on Ray Jobs, pass
`ray_options={"jobs": {"submit_job": {"entrypoint_num_cpus": 1}}}` to
`submit_inference_request` or its retry variant. The CLI equivalent is
`tributo infer --config request.json --master http://localhost:8265 --ray-options '{"jobs":{"submit_job":{"entrypoint_num_cpus":1}}}'`.
Use `jobs.client` for client settings. These options stay with the
submitter across attempts and do not change the inference plan.

For online serving, use the SDK's `ray_options` argument or the HTTP and
gRPC start commands' `--ray-options` JSON option. The scopes are `init`,
`start`, `deployment` and `run`. For example,
`--ray-options '{"deployment":{"max_ongoing_requests":8}}'` applies to
the deployment. Tributo owns the application name, routes and runtime
environment.

## RealMLP predictions

After [training RealMLP](training.md#train-realmlp), use the returned
`outputs.bundle_uri` as `model.uri` and `outputs.manifest_sha256` as
`model.expected_manifest_sha256`. The inference role contains an ONNX graph
that accepts raw numeric features in training order. The graph returns
original integer labels and probability columns in the order of `classes`
in the artifact's `model_config.json`. Inference uses ONNX Runtime and
does not require PyTabKit.

Save the following as `inference.json`, substitute the URI and digest,
and run `tributo infer --master local --config inference.json --json`.
Use distinct output locations when comparing runs.

```json
{
  "model": {
    "kind": "bundle", "uri": "/data/replace-with-returned-manifest-uri",
    "expected_manifest_sha256": "0000000000000000000000000000000000000000000000000000000000000000"
  },
  "input": {"engine": "ray", "source": {"type": "parquet", "path": "/data/eval.parquet"}},
  "input_binding": {
    "tensors": [{"tensor_name": "float_input", "columns": ["usage", "tenure"], "dtype": "float32"}],
    "passthrough_columns": ["row_id"]
  },
  "output_binding": {
    "tensors": [
      {"tensor_name": "label", "column": "prediction", "semantic": "label"},
      {"tensor_name": "probabilities", "column": "probabilities", "semantic": "probability"}
    ]
  },
  "execution": {"batch_size": 128, "concurrency": 1},
  "result_sink": {"sink_id": "parquet-v1", "uri": "/data/predictions"}
}
```

For regression replace both output bindings with one entry,
`{"tensor_name":"variable","column":"score","semantic":"score","squeeze_singleton":true}`.
Predictions use the original target scale. Match results to inputs by
`row_id`. To run the same request with the SDK:

```python
from pathlib import Path

from tributo.algorithms.api import ExecutionProfile
from tributo.algorithms.core import RayRuntimeManager
from tributo.inference import InferenceRequest, run_inference

request = InferenceRequest.model_validate_json(Path("inference.json").read_text())
with RayRuntimeManager().open(ExecutionProfile.LOCAL):
    result = run_inference(request)
print(result.status, result.sink_receipt)
```

## Catch errors from trusted local components

The in-process Python API normally returns a failed `InferenceResult` with a
sanitized diagnostic for execution failures. Use `passthrough_exceptions=True`
with `run_inference`, `run_resolved_inference`, or `run_prepared_inference`
to catch original errors from trusted components supplied directly to the
built-in executor. For example, pass a `RayMapBatchesExecutor` with your own
input resolver to `run_resolved_inference` and catch its `PermissionError`
with a regular Python exception handler.

Treat a propagated exception and its traceback as application data. Errors
from automatically resolved input or output extensions, write gateway errors,
Ray transport errors, and built-in sink materialization failures still use
structured diagnostics. Check the returned result as well as handling
exceptions. If a write may have taken effect, reconcile the target before
retrying. Ray Jobs submissions use the default result behavior.

## Score a TabM Bundle

After [training TabM](training.md#train-tabm-on-numeric-features), load the
Bundle's ONNX `inference` role with the URI and manifest digest from the
training result. The scoring environment does not need TabM or PyTorch.
Bind the ordered numeric columns to `features` as a float32 matrix.
The `output` tensor contains one row per input. Classification returns a
vector of probabilities in class-index order, including both classes for
binary models. Regression returns one value per row.

For the example training columns, use these fields in the inference request.
The input table must also contain `row_id` to join the predictions by ID.

```json
{
  "input_binding": {
    "tensors": [{"tensor_name": "features", "columns": ["x", "y"], "dtype": "float32"}],
    "passthrough_columns": ["row_id"]
  },
  "output_binding": {
    "tensors": [{"tensor_name": "output", "column": "prediction", "semantic": "tensor"}]
  },
  "execution": {"batch_size": 128, "concurrency": 1}
}
```

For regression, add `"squeeze_singleton": true` to the output tensor binding
to write a scalar column. Use `run_inference` or the CLI below. Batches may
be smaller than requested. The CPU float32 tests compare predictions by ID
against the fitted PyTorch model with absolute tolerance 1e-6 and relative
tolerance 1e-5.

## Run a JSON request from the CLI

`tributo infer` accepts an [InferenceRequest](../reference/api/inference-serving.md)
JSON file. Use `--master local` for synchronous execution on a local Ray
runtime. Tributo releases the runtime when execution ends. With `--json`,
the result includes the model identity, available row counts, and sink receipt.

```bash
tributo infer --master local --config inference.json --json
```

Pass an HTTP(S) Ray Jobs endpoint for cluster execution. By default, the command
returns the submission ID immediately. Add `--wait` to report the job's terminal
status. The `--timeout` option sets the status polling timeout in seconds
(default 180). Requests already in progress can extend the elapsed wait.

```bash
tributo infer --master http://ray-head:8265 --config inference.json --wait --timeout 300 --json
```

A wait timeout returns a non-zero exit code and the submission ID. The job
continues independently and can be checked with `tributo status` or stopped
explicitly with `tributo stop`. The remote result reports job status and ID.
Read predictions from the configured sink.

The following request reads a Doris
table, invokes a Bundle whose tensors are named `features` and `output`, and
writes scores to Parquet. Save it as `inference.json` and set the URIs, table,
column names, and tensor names for your workload.

```json
{
  "model": {
    "kind": "bundle",
    "uri": "s3://models/fraud",
    "role": "inference"
  },
  "input": {
    "engine": "ray",
    "source": {
      "type": "sql",
      "dialect": "doris",
      "host": "doris-fe.example",
      "database": "analytics",
      "table": "events"
    }
  },
  "input_binding": {
    "tensors": [
      {"tensor_name": "features", "columns": ["usage", "tenure"], "dtype": "float32"}
    ]
  },
  "output_binding": {
    "tensors": [{"tensor_name": "output", "column": "score", "semantic": "score"}]
  },
  "result_sink": {
    "sink_id": "parquet-v1",
    "uri": "s3://results/predictions"
  }
}
```

Install `tributo[mysql,s3]` on the submission host and in the Ray runtime. The
CLI selects the Doris binding and reads the Bundle manifest from S3 before it
submits the job. Give the submitting process S3 read access to the Bundle.

Give the Ray runtime access to read Doris and the S3 Bundle and to write the
Parquet results to S3. Set `TRIBUTO_DORIS_USER` and `TRIBUTO_DORIS_PASSWORD` in
the Ray job environment when authentication is required. Keep credentials out
of the JSON file.

When submitting from a wheel installation, install the same Tributo version
and required extras in the Ray runtime. Reference files by URI or by absolute
paths visible to the processes that access them.

The command prints the submission ID once Ray accepts the job. Use that ID to
check the job's status and read its logs.

```bash
submission_id=$(tributo infer --config inference.json --master http://ray-head:8265)
tributo status --address http://ray-head:8265 "$submission_id"
tributo logs --address http://ray-head:8265 "$submission_id"
```

## Supply preprocessing when required

Archive the input column order with the model. A Bundle with fitted
preprocessing requires either `PreprocessingInput(mode="raw", raw_columns=...)`
or `PreprocessingInput(mode="prepared", state_sha256=...)`. For raw input,
specify columns in fitted feature order. With already transformed input,
supply the digest of the fitted state from the Bundle manifest.

Set `unsafe=true` on the Bundle reference when scoring raw inputs with a
trusted Bundle containing executable Ray preprocessing state. Prepared
inputs can use the Bundle without loading that state. Bundles using the
legacy Tributo transform format support raw and prepared batch inputs with
their original fitted state.

Choose the input tensor and output semantics for your model. DNN and PU
examples bind `features` and write `output` as a score. X-Learner binds
`float_input` and writes all seven manifest outputs, including `cate`.

## Configure separate storage profiles

For S3, give source, Bundle, and result paths their own storage profiles when
they have different access rights. Each named profile must resolve on the
cluster. Use a profile reference or the runtime identity. Check the
[read guide](../data/user-guides/read-data.md) and
[write guide](../data/user-guides/write-data.md) for connector-specific options.

## Keep storage I/O on CPU nodes

Set `execution.cpu_io.label_selector` in the inference request to a label map
that matches the Ray nodes allowed to access storage. For example, use
`{"pool": "cpu"}` for a CPU pool with that label. Tributo applies placement
to supported source and sink operations and stages the requested Bundle
through CPU nodes. The prediction actors retain the execution policy's
CPU and GPU resource requests.

Use `tributo infer --config inference.json --master <ray-jobs-url>` to submit
from a client that is not connected to Ray. With CPU I/O enabled, the Job
resolves the model on the CPU pool inside the cluster. If you omit both
`run_id` and the Bundle's `expected_manifest_sha256`, each submission starts
a new job and resolves the current Bundle, even if the request is identical.
For multiple detached attempts with `submit_inference_request_with_retry`,
provide the Bundle's `expected_manifest_sha256` so retries use the same
model version.

Detached submission returns a job ID without waiting for the CPU pool.
If no matching node becomes available, Ray Jobs marks the pending job as
failed at its startup deadline. Ray defaults to 900 seconds and reads
`RAY_JOB_START_TIMEOUT_SECONDS` from the Jobs server environment. An SDK
wait timeout (180 seconds by default) ends the local wait only. The
120-second Tributo CPU I/O task startup deadline applies after the job
starts, when it submits an I/O helper task.

You can also use `run_inference` from a connected Ray driver.
