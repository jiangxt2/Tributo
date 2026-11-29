# Serve ONNX models

Deploy ONNX models as HTTP inference services using Ray Serve.

## Start a service

```bash
uv run tributo serve start \
  --model-path /path/to/model.onnx \
  --app-name my-model \
  --num-replicas 2
```

The service will be available at `http://127.0.0.1:8000/predict`.

## Serve a bundle

Bundles are the stable Serving entry point. A serveable bundle must contain
non-empty, typed `input_signature` and `output_signature` fields in its
manifest. The loader also verifies the declared names, dtypes, and fixed
shape dimensions against the model before serving it.

```bash
uv run tributo serve start \
  --bundle-uri /path/to/published-bundle \
  --role inference \
  --app-name my-model
```

The loader rejects bundles with an empty signature. Legacy export paths can
publish bundles without a typed signature. Re-export the model through a
typed Bundle path before using the safe serving entry point.

`--unsafe` is an explicit compatibility escape hatch for legacy bundles or
non-safe flavors. It skips signature validation and must not be used for a
production Serving deployment:

```bash
uv run tributo serve start \
  --bundle-uri /path/to/legacy-bundle \
  --unsafe
```

Use `--storage-profile` for an S3-compatible bundle configured through a
registered storage profile. The same `--bundle-uri`, `--role`, `--unsafe`, and
`--storage-profile` options are available on `serve grpc start`.

## Send inference requests

```python
import requests

response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={
        "features": [[0.5, 1.2, 3.7, 0.1]],
        "return_probs": True,
    },
)
result = response.json()
print(result["predictions"])
```

## Use the Python API

```python
from tributo.serving import start_serving, stop_serving, get_serving_status

# Start
start_serving(
    model_path="/path/to/model.onnx",
    app_name="my-model",
    route_prefix="/predict",
    num_replicas=2,
)

# Check status
status = get_serving_status("my-model")
print(f"Running: {status['running']}")

# Stop
stop_serving("my-model")
```

## Migrate the legacy LLM service

The Beta `serve streaming` command and `start_streaming_serving` API have
been removed. For LLM serving, use [Ray Serve LLM](https://docs.ray.io/en/latest/serve/llm/index.html)
directly; its configuration and request format differ from the legacy service.
Custom SSE services can continue to use `StreamingInferenceService`.
The `streaming` extra has also been removed; install any dependencies required
by a custom service separately.

## Use gRPC inference

gRPC serving is a Beta API. The deployment provides a protobuf interface for
model inference. Install the `grpc` extra before using it.

The HTTP and gRPC output contracts are not yet identical: HTTP exposes the
`return_probs` selector, while the v1.0.0 gRPC contract returns the model's primary
output (`outputs[0]`). For classification probabilities, use HTTP until the
gRPC response contract adds an explicit output selector. The legacy gRPC
`confidence` field is not a calibrated probability when the primary output is
class labels.

Versioned gRPC `InputTensor` requests must set `schema_version` to `1`.
Proto3's default value `0` is intentionally rejected; clients that do not set
the version must use the legacy `features` field or upgrade their request
builder.

```bash
uv run tributo serve grpc start --model-path /path/to/model.onnx --port 50051
```

```{note}
The HTTP and gRPC transports are both Beta. Their output-selection contracts
are not identical, so select the transport based on the response contract
described above.
```

## Scaling

| Parameter | Guidance |
|---|---|
| `num_replicas` | Number of ONNX model copies. Each replica runs on a separate Ray actor. |
| Route prefix | Each deployment gets a unique HTTP path. Use different `--app-name` values for multiple models. |
| GPU | ONNX Runtime will use CUDA if a GPU is available and `onnxruntime-gpu` is installed. |

## Next steps

- Example: `examples/serve_onnx_model.py`
