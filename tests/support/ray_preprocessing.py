"""Reuse the built-in job inputs when checking preprocessing across runtimes."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import grpc
import httpx
import numpy as np
import pytest
from starlette.applications import Starlette
from starlette.routing import Route

from tests.training.jobs.tune_objectives_gate_job import CASES, configuration
from tributo.algorithms import build_algorithm_dispatcher
from tributo.algorithms.core import RayRuntimeManager
from tributo.cli import _algorithm_execution_inputs
from tributo.exporting.runtime import BundleModelLoader
from tributo.inference.bundle_predictor import BundleBatchPredictor
from tributo.inference.contracts import (
    BundleModelReference,
    InputBindingSpec,
    OutputBindingSpec,
    PreprocessingInput,
    TensorInputBinding,
    TensorOutputBinding,
)
from tributo.integrations.model_runtimes.resolver import BundleModelReferenceResolver
from tributo.serving.model_deployment import ONNXModel
from tributo.serving.schema import PredictRequest


def train_with_ray_preprocessing(
    name: str,
    root: Path,
    input_path: Path,
    *,
    worker_count: int = 1,
    runtime_manager: RayRuntimeManager | None = None,
    resume_from: Path | None = None,
    checkpoint_dir: Path | None = None,
) -> tuple[str, Any]:
    """Exercise JSON configuration through the ordinary production dispatcher."""
    case = next(case for case in CASES if case.name == name)
    config = configuration(case, root, input_path)
    payload = config.model_dump(mode="json")
    payload["worker_count"] = worker_count
    if runtime_manager is not None:
        payload["profile"] = "local"
    if name == "kmeans":
        payload["algorithm_config"]["max_iter"] = 3
    elif name in {"linear_regression", "logistic_regression"}:
        payload["algorithm_config"]["tolerance"] = 1.0
    if checkpoint_dir is not None:
        payload["algorithm_config"]["runtime"] = {"checkpoint_dir": str(checkpoint_dir)}
    if resume_from is not None:
        payload["resume_from"] = str(resume_from)
    payload["preprocessing"] = {
        "kind": "ray_data",
        "steps": [
            {
                "name": "MinMaxScaler",
                "kwargs": {"columns": ["x"], "output_columns": ["scaled_x"]},
            }
        ],
        "output_columns": ["scaled_x", "z"],
        "trusted_checkpoint": resume_from is not None,
    }
    request, execution, resolution = _algorithm_execution_inputs(
        type(config).model_validate(payload)
    )
    dispatcher = build_algorithm_dispatcher(runtime_manager=runtime_manager)
    result = dispatcher.execute(request, execution, resolution_context=resolution)
    assert result.execution.status == "succeeded", result.execution
    assert result.execution_receipt is not None, result
    assert result.execution_receipt.input_complete
    assert result.execution_receipt.distributed is (worker_count > 1)
    if resume_from is not None:
        assert result.execution_receipt.state.details["resumed"] is True
    bundle = str(result.execution.outputs["bundle_uri"])
    with BundleModelLoader().open(
        bundle, use_case="batch", _allow_fitted_preprocessing=True
    ) as runtime:
        fitted = runtime.fitted_preprocessing
        assert fitted is not None
        assert fitted.raw_columns == ("x", "z")
        assert fitted.output_columns == ("scaled_x", "z")
    return bundle, fitted


def check_online_preprocessing(bundle: str, fitted: Any) -> None:
    """Exercise HTTP and protobuf raw requests and prepared feature validation."""
    from tributo.serving.grpc_deployment import gRPCInferenceService
    from tributo.serving.proto import inference_pb2, inference_pb2_grpc

    data = {"x": [-0.1, 0.9], "z": [0.4, 0.7]}
    raw = PredictRequest.model_validate(
        {"preprocessing": {"mode": "raw", "raw_columns": ["x", "z"]}, "raw": data}
    )
    model = ONNXModel(bundle_uri=bundle, unsafe=True)
    try:
        tensors = model.prepare_request_inputs(raw)
        name, values = next(iter(tensors.items()))
        prepared = PredictRequest.model_validate(
            {
                "preprocessing": {"mode": "prepared", "state_sha256": fitted.digest},
                "feature_columns": ["scaled_x", "z"],
                "inputs": [
                    {
                        "name": name,
                        "shape": list(values.shape),
                        "data": values.reshape(-1).tolist(),
                    }
                ],
            }
        )
        expected = model._run_outputs(raw)[0]
        untrusted = ONNXModel(bundle_uri=bundle)
        try:
            np.testing.assert_allclose(expected, untrusted._run_outputs(prepared)[0])
            with pytest.raises(ValueError, match="requires unsafe=True"):
                untrusted._run_outputs(raw)
        finally:
            untrusted.close()
        app = Starlette(routes=[Route("/predict", model.__call__, methods=["POST"])])

        async def http_prediction() -> httpx.Response:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                return await client.post(
                    "/predict",
                    json={**raw.model_dump(mode="json"), "return_probs": False},
                )

        response = asyncio.run(http_prediction())
        assert response.status_code == 200, response.text
        np.testing.assert_allclose(expected, response.json()["predictions"])
        selection = (
            BundleModelReferenceResolver()
            .resolve(BundleModelReference(uri=bundle, unsafe=True))
            .selection
        )
        predictor = BundleBatchPredictor(
            selection,
            InputBindingSpec(
                tensors=(
                    TensorInputBinding(
                        tensor_name=name,
                        columns=fitted.output_columns,
                        dtype="float32",
                    ),
                )
            ),
            OutputBindingSpec(
                tensors=(
                    TensorOutputBinding(
                        tensor_name=model._runtime.model.output_names[0],
                        column="prediction",
                        semantic="tensor",
                        squeeze_singleton=False,
                    ),
                )
            ),
            preprocessing=PreprocessingInput(
                mode="raw", raw_columns=fitted.raw_columns
            ),
        )
        try:
            batch = {key: np.asarray(column) for key, column in data.items()}
            np.testing.assert_allclose(expected, predictor(batch)["prediction"])
        finally:
            predictor.close()
        service = gRPCInferenceService(bundle_uri=bundle, unsafe=True)
        try:
            grpc_raw = inference_pb2.PredictRequest(
                preprocessing=inference_pb2.FeaturePreprocessing(
                    mode="raw",
                    raw_columns=("x", "z"),
                    raw_columns_json=json.dumps(data).encode(),
                )
            )

            async def grpc_predictions():
                server = grpc.aio.server()
                inference_pb2_grpc.add_InferenceServiceServicer_to_server(
                    service, server
                )
                port = server.add_insecure_port("127.0.0.1:0")
                assert port > 0
                await server.start()
                try:
                    async with grpc.aio.insecure_channel(
                        f"127.0.0.1:{port}"
                    ) as channel:
                        response = await inference_pb2_grpc.InferenceServiceStub(
                            channel
                        ).Predict(grpc_raw, timeout=10)
                        return response.predictions
                finally:
                    await server.stop(grace=0)

            np.testing.assert_allclose(
                expected.reshape(-1), asyncio.run(grpc_predictions())
            )
        finally:
            service.close()
    finally:
        model.close()
