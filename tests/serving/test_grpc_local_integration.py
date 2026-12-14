"""Local Ray Serve integration test for Bundle-backed gRPC inference."""

from __future__ import annotations

import grpc
import pytest
import ray

from tributo.serving.grpc_runner import start_grpc_serving, stop_grpc_serving
from tributo.serving.proto import inference_pb2, inference_pb2_grpc

pytestmark = [pytest.mark.slow, pytest.mark.integration]


def test_bundle_grpc_and_http_on_local_serve(tmp_path):
    """Exercise all gRPC modes and HTTP against one real Bundle on Ray Serve."""
    import socket
    import warnings

    import requests
    from ray import serve

    from tests.serving.bundle_fixtures import build_test_bundle, make_dummy_onnx
    from tributo._common.serve_utils import DEFAULT_GRPC_SERVICER_FUNCTION
    from tributo.serving.serve_runner import start_serving, stop_serving

    bundle = build_test_bundle(tmp_path, onnx_path=make_dummy_onnx(tmp_path))
    with socket.socket() as grpc_socket, socket.socket() as http_socket:
        grpc_socket.bind(("127.0.0.1", 0))
        http_socket.bind(("127.0.0.1", 0))
        grpc_port = grpc_socket.getsockname()[1]
        http_port = http_socket.getsockname()[1]

    grpc_app_name = "grpc-simplification-it"
    http_app_name = "http-simplification-it"
    ray.init(address="local", num_cpus=2, include_dashboard=False)
    try:
        serve.start(
            http_options={"host": "127.0.0.1", "port": http_port},
            grpc_options={
                "port": grpc_port,
                "grpc_servicer_functions": [DEFAULT_GRPC_SERVICER_FUNCTION],
            },
        )
        start_grpc_serving(
            bundle_uri=str(bundle), app_name=grpc_app_name, grpc_port=grpc_port
        )
        start_serving(
            bundle_uri=str(bundle),
            app_name=http_app_name,
            route_prefix="/simplification-it",
        )
        metadata = (("application", grpc_app_name), ("x-request-id", "grpc-it"))
        request = inference_pb2.PredictRequest()
        request.inputs.add(
            schema_version=1,
            name="float_input",
            shape=[1, 2],
            datatype="float32",
            data=[0.5, 0.5],
        )
        with grpc.insecure_channel(f"127.0.0.1:{grpc_port}") as channel:
            grpc.channel_ready_future(channel).result(timeout=30)
            stub = inference_pb2_grpc.InferenceServiceStub(channel)
            unary = stub.Predict(request, metadata=metadata, timeout=30)
            stream = list(stub.StreamPredict(request, metadata=metadata, timeout=30))
            batch = stub.BatchPredict(
                iter([request, request]), metadata=metadata, timeout=30
            )
            empty = inference_pb2.PredictRequest()
            with pytest.raises(grpc.RpcError) as exc:
                stub.Predict(empty, metadata=metadata, timeout=30)

            legacy = inference_pb2.PredictRequest(features=[0.5, 0.5])
            with pytest.raises(grpc.RpcError) as unary_error:
                stub.Predict(legacy, metadata=metadata, timeout=30)
            with pytest.raises(grpc.RpcError) as batch_error:
                stub.BatchPredict(iter([legacy]), metadata=metadata, timeout=30)
            for error in (unary_error, batch_error):
                assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
                assert "schema_version=1" in error.value.details()

            bad_version = inference_pb2.PredictRequest()
            bad_version.CopyFrom(request)
            bad_version.inputs[0].schema_version = 99
            for invalid, detail in (
                (legacy, "schema_version=1"),
                (empty, "must contain"),
                (bad_version, "Unsupported input schema_version 99"),
            ):
                with pytest.raises(grpc.RpcError) as stream_error:
                    next(stub.StreamPredict(invalid, metadata=metadata, timeout=30))
                assert stream_error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
                assert detail in stream_error.value.details()

        assert len(unary.predictions) == 1 and unary.request_id == "grpc-it"
        assert unary.bundle_id == "bundle-e3-test"
        assert [item.predictions[0] for item in stream] == list(unary.predictions)
        assert list(batch.predictions) == list(unary.predictions) * 2
        assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT

        response = requests.post(
            f"http://127.0.0.1:{http_port}/simplification-it",
            json={"features": [[0.5, 0.5]], "return_probs": False},
            timeout=30,
        )
        assert response.status_code == 200
        assert response.json()["predictions"] == list(unary.predictions)
    finally:
        try:
            stop_serving(http_app_name)
            stop_grpc_serving(grpc_app_name)
            serve.shutdown()
        finally:
            # Ray's local reaper can emit an unclosed pipe ResourceWarning on macOS.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "default", message="unclosed file.*", category=ResourceWarning
                )
                ray.shutdown()
