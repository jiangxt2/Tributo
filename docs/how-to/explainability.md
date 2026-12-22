# Run batch explainability

Tributo provides explainability as an optional batch operation over a published
Bundle. The default is disabled: training, Bundle export, inference, and their
digests remain unchanged until `ExplainabilityConfig(enabled=True)` is set.

## Enable it during Bundle export

The configuration belongs to `BundleOutputConfig` (and to the `output` section
of the DNN/PU/XGBoost trainer configuration). XGBoost uses the native UBJ
companion artifact for exact Tree SHAP. DNN and PU use their ONNX artifact with
model-agnostic SHAP, which is approximate and must be explicitly enabled.

```python
from tributo.explainability import ExplainabilityConfig
from tributo.exporting.models import BundleOutputConfig

bundle_config = BundleOutputConfig(
    bundle_uri="s3://models/fraud-detector",
    explainability=ExplainabilityConfig(
        enabled=True,
        backend="auto",
    ),
)
```

For an XGBoost source, `backend="auto"` adds a required native UBJ companion
when needed. The published manifest contains an explainability descriptor and
an `explainability_model` role. Existing model roles remain ordinary Bundle
roles; the descriptor is a capability promise, not a new universal model
format.

For DNN or PU, select the approximate path explicitly and provide a reference
dataset:

```python
ExplainabilityConfig(
    enabled=True,
    backend="model_agnostic",
    allow_approximate=True,
    reference={"uri": "/shared/reference.npy", "privacy_level": "restricted"},
)
```

The reference can be a local path, `file://` URI, or S3 URI containing a
two-dimensional NPY or Parquet matrix. Credentials, query parameters, and
fragments are rejected. The binding may include a SHA-256 digest, row count,
privacy level, and TTL. NPY loading always uses `allow_pickle=False`.

For XGBoost training through `tributo algo run`, set
`output.explainability` inside the algorithm configuration in the training
JSON. For example, set it to `{"enabled": true, "backend": "auto"}` in the
same output object as `bundle_uri`. Verify the published Bundle with
`tributo inspect <bundle-uri>`. Its text output shows the declared backend,
exactness, feature view, output target, and model roles. Use `inspect --json`
to read the full manifest.

## Run or submit a request

Use the `tributo explain` command with an ExplainabilityRequest JSON file.
The request is batch-only and must use the Ray ingestion engine.
For cluster execution, the SDK equivalent is `submit_explainability_job()`.
With a PyPI installation and Tributo installed on the cluster, submission
uploads the local JSON request on its own. Use paths or URIs that the cluster
can access for the inputs and outputs named in the request.

```json
{
  "bundle_uri": "/shared/bundles/fraud-detector",
  "input": {
    "source": {"type": "parquet", "path": "/shared/input/*.parquet"},
    "engine": "ray"
  },
  "feature_columns": ["feature_a", "feature_b"],
  "input_id_column": "entity_id",
  "backend": "auto",
  "result_uri": "/shared/explanations/fraud-detector",
  "operation_store_uri": "/shared/operations/fraud-detector",
  "request_id": "explain-2026-08-13-001"
}
```

For synchronous execution on a local Ray runtime, make the Bundle, input, and
output paths accessible from the local machine and run:

```bash
tributo explain --config explain.json --master local --json
```

The result includes the operation ID, model digest, backend, exactness, row
counts, and effective output location. A partial result with a persisted
receipt reports its output location and returns a non-zero exit code. If no
receipt is available after execution fails, the result reports the failure
without an output location. A local request can omit `operation_store_uri`
when it does not need a persisted operation record.

To submit the request to an existing Ray Jobs cluster, run:

```bash
tributo explain --config explain.json --address http://ray-head:8265
```

Use either `--address` or `--master` to select the remote endpoint. Remote
submission returns immediately with the job ID. Add `--json` to read it as JSON.
The job ID confirms submission. Read the operation record using the explicit
`operation_id` or the request ID when no operation ID was supplied. The record
points to the execution receipt. A partial explanation makes the Ray Job fail.

`model_role` is optional. When omitted, the executor resolves the role from
the Bundle descriptor, so a tree Bundle selects `explainability_model` instead
of accidentally loading an ONNX inference artifact. An explicit role is
accepted only when it resolves to an artifact declared by the descriptor.

Ray Job execution requires `operation_store_uri`. The first-party local JSON
OperationStore records running, succeeded, partial, and failed snapshots and
persists a lease. Long-running jobs renew that lease automatically. A running
operation whose lease has expired can be reclaimed only with
`force_resume=true`, after confirming that the previous driver is no longer
active.

## Select XGBoost outputs

For an XGBoost native `gbtree` or `dart` model, `model_output`, `raw`, and
`raw_margin` use the Booster contribution API with exact TreeSHAP by default
and the strict output shapes supported by XGBoost 2.1 or newer. Set both
`approximate=true` and `allow_approximate=true` in the request to select
approximate contributions when the native flavor supports them. The result
rows and receipt report the selected mode in `exactness`; unsupported requests
fail. The final contribution column is recorded as the base value, and Tributo
verifies that the base value plus feature contributions reconstructs each raw
model output. Linear boosters
are rejected because their native contributions are not TreeSHAP. Probability,
log-loss, and requests with reference data continue to use SHAP TreeExplainer.

Multi-class requests explain every class by default. The request's
`output_target` must match the value declared by the Bundle descriptor. With the
default export configuration above, set `output_selection` to `predicted` to
retain only the class selected by the raw model margins:

```json
{
  "output_target": "model_output",
  "output_selection": "predicted"
}
```

The output keeps the original class index, such as `output_7`; it is not
renumbered after selection. `limits.top_k` is evaluated against that selected
class. Binary classifiers have one margin contribution group, so `predicted`
and `all` produce the same output space. The `predicted` policy is not accepted
for regression, probability, log-loss, requests with reference data, or
model-agnostic requests.

## Read results

Results are written as sharded Parquet in long format. `result_uri` in the
request is a stable output root; each execution attempt writes to
`result_uri/attempts/<lease-token>/`. The receipt and OperationStore record
the concrete attempt URI, so a replacement driver cannot overwrite or clean up
another attempt's files. Each row identifies an input, output, and feature and
includes the contribution, base value, output semantics, backend, exactness,
model digest, and optional preprocessor/feature map digests. `receipt.json`
records the result digest, row and byte counts, reference provenance,
dependency versions, output selection, and the declared
access/privacy/retention policy.

Consumers should read the `result_uri` and `receipt_uri` from the persisted
operation record, or use the returned receipt, rather than assuming that the
request's result root contains a receipt directly.

Use `limits.top_k` or `limits.max_features` to bound the number of features per
input. `limits.max_explanation_rows` and `limits.max_explanation_bytes` are
enforced before a successful receipt is published; limit violations fail and
clean the materialized result. Other execution failures may leave a
`partial` result with a partial receipt and operation record for diagnosis.

Tree SHAP supports `model_output`/raw, probability, and log-loss semantics
subject to the model objective and reference requirements. Unsupported
objectives, mismatched feature order, missing required sidecars, and ambiguous
ONNX outputs fail closed.

## Extend the adapter

Adapters implement the `ExplainerAdapter` SPI and register through the
`tributo.explainers` entry-point group. They must declare `api_version=1`, a
unique `adapter_id`, an `adapter_version`, and the `supports`, `prepare`,
`explain_batch`, and `summarize` methods. Optional dependencies must be loaded
inside the adapter's runtime methods. Adapter ID conflicts and invalid
conformance fail closed; an optional dependency import failure is reported as
a discovery diagnostic until that adapter is used.

To accept per-job settings, an adapter declares an `options_model` Pydantic
model. Use the `explainer_options` field of the request to supply a JSON object
for the explainer declared by the Bundle. For example, an adapter that
declares `evaluation_budget` can receive
`"explainer_options": {"evaluation_budget": 128}`. The adapter receives
validated options and defaults through `request.explainer_options` in
`supports()`, `prepare()`, and `explain_batch()`. Supplying options to an
adapter without an options model is an error. Keep credentials out of the
options. Core checks the normalized options against the request's finite JSON
and credential policies. Approximate execution still requires
`allow_approximate=true`, and the adapter's prepared mode and rows must agree
with the Bundle binding.

Reference loading is a separate `ReferenceProvider` SPI. The built-in file
provider covers local/file and S3 NPY/Parquet inputs; custom providers can be
injected into the Python execution boundary without changing the framework
contracts.

The v1 `summarize` adapter method is a provenance-preserving exactness filter;
it does not aggregate rows. Pass `exactness="exact"`, `"approximate"`, or
`"conditional"` to select a slice.
