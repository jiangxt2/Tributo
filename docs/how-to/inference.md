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
on one node for a read task. Actor startup has a shared 60-second deadline.
If actors do not start in time, the executor fails the attempt and terminates
the actors it created. Once the actors are ready, Ray has 30 seconds to schedule
a probe with the CPU requirement of one read task. The probe releases its CPU
when it finishes. This deadline applies to read admission only. The built-in
Doris binding uses its configured `ray_remote_args.num_cpus` when it exceeds
the default minimum of one CPU.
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

## Submit a JSON request to Ray Jobs

`tributo infer` accepts an [InferenceRequest](../reference/api/inference-serving.md)
JSON file and submits it to an existing Ray cluster. This example reads a Doris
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

Choose the input tensor and output semantics for your model. DNN and PU
examples bind `features` and write `output` as a score. X-Learner binds
`float_input` and writes all seven manifest outputs, including `cate`.

## Configure separate storage profiles

For S3, give source, Bundle, and result paths their own storage profiles when
they have different access rights. Each named profile must resolve on the
cluster. Use a profile reference or the runtime identity. Check the
[read guide](../data/user-guides/read-data.md) and
[write guide](../data/user-guides/write-data.md) for connector-specific options.
