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

## Migrate the legacy LLM service

Use the current Ray Serve deployment path for new workloads. For the legacy
streaming API and supported replacements, see the
[API stability inventory](../STABILITY.md).
