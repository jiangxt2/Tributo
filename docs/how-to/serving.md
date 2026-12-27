# Serve an ONNX Bundle

Deploy a validated ONNX Bundle through Ray Serve. Use the Bundle's named
`inference` role. The runtime checks the model's declared tensor names,
types, and shapes before serving it.

## Verify an HTTP prediction

Complete the [training and prediction steps](../examples/end-to-end.md#run-each-step-locally),
then run:

```bash
python classification_case.py serve --workspace ./classifier --profile local
```

The program starts the HTTP deployment at `http://127.0.0.1:8000/tributo-example`,
posts two rows from the independent test input, and compares the probability
vectors against the saved batch result. It saves the response and stops the
deployment. The response identifies the same Bundle as the batch run.

```{literalinclude} ../examples/doc_code/classification_case.py
:language: python
:pyobject: check_serving
```

Run with `--profile cluster` from a Ray Job to attach to an existing cluster.
All serving replicas need read access to the Bundle. Use the
[support matrix](../reference/support-matrix.md#serving-and-streaming) for
transport and model compatibility.

To pin a specific Bundle, pass its recorded manifest SHA-256 as
`expected_manifest_sha256` to `start_serving` or use
`tributo serve start --bundle-uri PATH --expected-manifest-sha256 DIGEST`.
Each replica checks the digest before opening artifacts, including on restart.
The option requires a Bundle and a 64-character lowercase hexadecimal digest.

## Serve a Bundle with fitted preprocessing

Send a preprocessing mode with each prediction request. An HTTP request for
raw inputs can supply column arrays with strings and nulls.

```json
{
  "preprocessing": {"mode": "raw", "raw_columns": ["age", "city"]},
  "raw": {"age": [34, null], "city": ["Boston", "Seattle"]}
}
```

Use the Bundle's raw column order. For prepared inputs, send named `inputs`,
`feature_columns` in model order, and
`preprocessing={"mode":"prepared","state_sha256":"<manifest-file-sha256>"}`.
The server validates the digest and feature binding before predicting.

On gRPC, use `PredictRequest.preprocessing` for both modes. Put the UTF-8
JSON object of raw column arrays in `raw_columns_json` for raw requests.
For prepared requests, supply `feature_columns` and `state_sha256` in the
preprocessing message and send the existing typed tensor fields.

Enable `unsafe` at deployment time when the Bundle comes from a trusted
source and its raw preprocessing requires executable Ray state. Prepared
requests verify the same state identity without loading the Ray object.

## Migrate the legacy LLM service

Use the current Ray Serve deployment path for new workloads. For the legacy
streaming API and supported replacements, see the
[API compatibility and migration guide](../STABILITY.md).
