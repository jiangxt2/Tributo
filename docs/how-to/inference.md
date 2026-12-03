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
