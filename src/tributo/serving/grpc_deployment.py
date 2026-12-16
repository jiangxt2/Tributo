"""gRPC inference service Deployment.

Based on Ray Serve's gRPC support, provides Unary, Server streaming,
and Client streaming RPC modes.

The primary loading path is a ``bundle_uri`` plus an explicit ``role``,
routed through the shared ``BundleModelLoader``; a raw ``model_path``
remains as a compatibility adapter.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any

import grpc
import numpy as np

from tributo._common.model_input_contract import (
    is_onnx_invalid_argument,
    validate_named_inputs,
)
from tributo._common.reporting.session import (
    active_session,
    capture_reporting_context,
    reporting_context,
)
from tributo.serving.model_deployment import ONNXModel
from tributo.serving.observability import InferenceContext, log_inference_audit
from tributo.serving.proto import inference_pb2
from tributo.serving.schema import PredictInput, PredictRequest

if TYPE_CHECKING:
    from ray.serve.grpc_util import RayServegRPCContext, gRPCInputStream

from tributo.util.annotations import PublicAPI

logger = logging.getLogger(__name__)


def _validate_features(request: inference_pb2.PredictRequest) -> np.ndarray | None:
    """Validate and convert legacy flat request features.

    Args:
        request: gRPC predict request.

    Returns:
        Converted feature array; returns ``None`` if validation fails.
    """
    if not request.features:
        return None
    return np.array(request.features, dtype=np.float32).reshape(1, -1)


#: Input protocol schema version understood by this service.
_SUPPORTED_SCHEMA_VERSION = 1
_BUNDLE_INPUT_ERROR = (
    "Bundle inference requires named inputs with "
    f"schema_version={_SUPPORTED_SCHEMA_VERSION}"
)


def _prepare_inputs(
    request: inference_pb2.PredictRequest,
    expected_names: tuple[str, ...] | set[str] | None = None,
    expected_dtypes: tuple[str | None, ...] | None = None,
    expected_shapes: tuple[tuple[int | None, ...] | None, ...] | None = None,
) -> dict[str, np.ndarray] | np.ndarray | None:
    """Convert request inputs to named arrays (versioned) or legacy matrix.

    ``int64_data`` is the lossless integer carrier (``repeated double``
    cannot represent int64 above 2**53); when present it takes precedence
    over ``data``, and an ``int64`` input without it fails fast instead
    of silently losing precision.

    *expected_names*, *expected_dtypes*, and *expected_shapes* — the model's
    typed input signature.  Every versioned request is checked before it
    reaches ONNX Runtime; legacy flat features are restricted to a single
    model input and are checked against that same signature.
    """
    if isinstance(expected_names, (set, frozenset)) and (
        expected_dtypes is not None or expected_shapes is not None
    ):
        raise ValueError(
            "expected_names must be an ordered sequence when typed dtypes or "
            "shapes are provided; a set cannot preserve signature alignment"
        )
    expected_names_tuple = (
        tuple(sorted(expected_names))
        if isinstance(expected_names, (set, frozenset))
        else expected_names
    )
    if request.inputs:
        result: dict[str, np.ndarray] = {}
        for t in request.inputs:
            if t.schema_version != _SUPPORTED_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported input schema_version {t.schema_version!r}; "
                    f"expected {_SUPPORTED_SCHEMA_VERSION}"
                )
            if t.name in result:
                raise ValueError(f"Duplicate input name {t.name!r}")
            if t.datatype == "int64" and not t.int64_data:
                raise ValueError(
                    f"Input {t.name!r} declares datatype 'int64' but carries "
                    "no int64_data — the double 'data' field loses precision "
                    "above 2**53, use int64_data"
                )
            if t.int64_data:
                data: list[Any] = list(t.int64_data)
            else:
                data = list(t.data)
            result[t.name] = PredictInput(
                name=t.name,
                shape=list(t.shape),
                datatype=t.datatype,
                data=data,
            ).to_numpy()
        if expected_names_tuple is not None:
            validate_named_inputs(
                result,
                expected_names=expected_names_tuple,
                expected_dtypes=expected_dtypes,
                expected_shapes=expected_shapes,
            )
        return result
    legacy = _validate_features(request)
    if legacy is None or expected_names_tuple is None:
        return legacy
    if len(expected_names_tuple) != 1:
        raise ValueError(
            "Legacy features support exactly one model input; use versioned "
            "inputs for a multi-input model"
        )
    validate_named_inputs(
        {expected_names_tuple[0]: legacy},
        expected_names=expected_names_tuple,
        expected_dtypes=expected_dtypes,
        expected_shapes=expected_shapes,
    )
    return legacy


def _prepare_inputs_or_invalid(
    request: inference_pb2.PredictRequest,
    context: RayServegRPCContext,
    expected_names: tuple[str, ...] | set[str] | None = None,
    expected_dtypes: tuple[str | None, ...] | None = None,
    expected_shapes: tuple[tuple[int | None, ...] | None, ...] | None = None,
) -> dict[str, np.ndarray] | np.ndarray | None:
    """Prepare inputs, converting protocol errors to INVALID_ARGUMENT.

    Without this, a duplicate name, unknown datatype, bad shape, an
    out-of-range integer (``OverflowError``), or a type mismatch would
    bubble up as an UNKNOWN gRPC status — the caller's error is a client
    contract violation, so it must surface as INVALID_ARGUMENT.
    """
    try:
        result = _prepare_inputs(
            request,
            expected_names,
            expected_dtypes,
            expected_shapes,
        )
        if result is None:
            _set_invalid_argument(
                context,
                "request must contain versioned inputs or legacy features",
            )
        return result
    except (ValueError, TypeError, OverflowError) as exc:
        _set_invalid_argument(context, str(exc))
        return None


def _set_invalid_argument(context: RayServegRPCContext, message: str) -> None:
    """Set gRPC INVALID_ARGUMENT status code and details."""
    context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
    context.set_details(message)


def _run_or_invalid(
    run: Any,
    inputs: dict[str, np.ndarray] | np.ndarray,
    context: RayServegRPCContext,
) -> list[np.ndarray] | None:
    """Run inference and map client-shaped runtime errors to gRPC status."""
    try:
        return run(inputs)
    except (ValueError, TypeError, OverflowError) as exc:
        _set_invalid_argument(context, str(exc))
        return None
    except Exception as exc:
        if not is_onnx_invalid_argument(exc):
            raise
        _set_invalid_argument(context, str(exc))
        return None


@PublicAPI(stability="beta")
class gRPCInferenceService:
    """gRPC inference service Deployment.

    Based on Ray Serve's gRPC support, provides Unary, Server streaming,
    and Client streaming RPC modes.

    For a Bundle, send named ``inputs`` with ``schema_version=1``. Legacy
    ``features`` are supported for directly loaded single-input ONNX files.

    Note: Do not apply @serve.deployment decorator directly on this class.
    The decoration is handled by deploy_serve_app() to support parameter
    overrides like num_replicas.
    """

    #: Model input names, populated on load.  Class-level default so
    #: instances built without __init__ (tests, __new__) never hit a
    #: missing attribute in the RPC input-name checks.
    _input_names: tuple[str, ...] = ()
    _input_dtypes: tuple[str | None, ...] = ()
    _input_shapes: tuple[tuple[int | None, ...] | None, ...] = ()
    _bundle_id: str | None = None
    _model_version: str | None = None

    def __init__(
        self,
        model_path: str | None = None,
        *,
        bundle_uri: str | None = None,
        role: str = "inference",
        unsafe: bool = False,
        storage_profile: str | None = None,
    ):
        """Initialize gRPC inference service.

        Args:
            model_path: ONNX model file path (legacy compat adapter).
            bundle_uri: Published bundle URI (stable serving entry point).
            role: Artifact role to serve; defaults to ``inference``.
            unsafe: Permit loading bundles without typed signatures or
                flavors that are not safe.
            storage_profile: Storage profile name for S3 bundles.
        """
        self._model = ONNXModel(
            model_path,
            bundle_uri=bundle_uri,
            role=role,
            unsafe=unsafe,
            storage_profile=storage_profile,
        )
        self._input_names = self._model._input_names
        self._input_dtypes = self._model._input_dtypes
        self._input_shapes = self._model._input_shapes
        self._bundle_id = self._model._bundle_id
        self._model_version = self._model._model_version

    def _prepare_request(
        self,
        request: inference_pb2.PredictRequest,
        grpc_context: RayServegRPCContext,
    ) -> dict[str, np.ndarray] | np.ndarray | None:
        fitted = getattr(
            getattr(getattr(self, "_model", None), "_runtime", None),
            "fitted_preprocessing",
            None,
        )
        if request.HasField("preprocessing") or fitted is not None:
            try:
                spec = request.preprocessing
                if not request.HasField("preprocessing") or request.features:
                    raise ValueError(
                        "Bundle preprocessing requires an explicit input mode"
                    )
                config = {
                    "mode": spec.mode,
                    "raw_columns": list(spec.raw_columns),
                    "state_sha256": spec.state_sha256 or None,
                }
                # Keep gRPC's typed tensor conversion, including int64_data.
                if spec.mode == "prepared":
                    if spec.raw_columns_json or fitted is None:
                        raise ValueError(
                            "prepared preprocessing requires a fitted Bundle and named inputs"
                        )
                    from tributo.inference.contracts import PreprocessingInput

                    fitted.validate_input(
                        PreprocessingInput.model_validate(config),
                        tuple(spec.feature_columns),
                    )
                else:
                    if request.inputs or not spec.raw_columns_json:
                        raise ValueError(
                            "raw preprocessing requires only raw input columns"
                        )
                    raw_request = PredictRequest.model_validate(
                        {
                            "preprocessing": config,
                            "raw": json.loads(spec.raw_columns_json),
                            "feature_columns": list(spec.feature_columns),
                        }
                    )
                    inputs = self._model.prepare_request_inputs(raw_request)
                    validate_named_inputs(
                        inputs,
                        expected_names=self._input_names,
                        expected_dtypes=self._input_dtypes or None,
                        expected_shapes=self._input_shapes or None,
                    )
                    return inputs
            except (ValueError, TypeError, OverflowError) as exc:
                _set_invalid_argument(grpc_context, str(exc))
                return None
        if (
            self._bundle_id is not None
            and len(self._input_names) == 1
            and not request.inputs
            and request.features
        ):
            _set_invalid_argument(grpc_context, _BUNDLE_INPUT_ERROR)
            return None
        return _prepare_inputs_or_invalid(
            request,
            grpc_context,
            self._input_names,
            self._input_dtypes or None,
            self._input_shapes or None,
        )

    def _run(self, inputs: dict[str, np.ndarray] | np.ndarray) -> list[np.ndarray]:
        """Return the primary model output used by the gRPC contract."""
        if isinstance(inputs, np.ndarray):
            inputs = {self._model.input_name: inputs}
        return [self._model.predict_numpy(inputs)]

    def _response(
        self,
        predictions: list[Any] | None = None,
        *,
        context: InferenceContext | None = None,
    ) -> inference_pb2.PredictResponse:
        """Build a response carrying E3 correlation/version metadata."""
        values: dict[str, Any] = {
            "predictions": predictions or [],
            "confidence": max(predictions) if predictions else 0.0,
        }
        if context is not None:
            values.update(
                {
                    key: value
                    for key, value in context.response_fields(
                        bundle_id=self._bundle_id,
                        model_version=self._model_version,
                    ).items()
                    if value is not None
                }
            )
        return inference_pb2.PredictResponse(**values)

    def _audit(self, context: InferenceContext, status: str, started: float) -> None:
        log_inference_audit(
            logger,
            context,
            bundle_id=self._bundle_id,
            model_version=self._model_version,
            status=status,
            duration_ms=(time.perf_counter() - started) * 1000,
        )

    async def Predict(
        self,
        request: inference_pb2.PredictRequest,
        grpc_context: RayServegRPCContext,
    ) -> inference_pb2.PredictResponse:
        """Unary RPC inference.

        Args:
            request: Predict request.
            grpc_context: gRPC context (Ray Serve convention parameter name).

        Returns:
            Predict result.
        """
        context = InferenceContext.from_grpc(grpc_context)
        with reporting_context(
            request_id=context.request_id, trace_id=context.trace_id
        ):
            return await self._predict_request(request, grpc_context, context)

    async def _predict_request(
        self,
        request: inference_pb2.PredictRequest,
        grpc_context: RayServegRPCContext,
        context: InferenceContext,
    ) -> inference_pb2.PredictResponse:
        predictions = self._predict_values(
            request, grpc_context, context, log_unary=True
        )
        return self._response(predictions, context=context)

    async def StreamPredict(
        self,
        request: inference_pb2.PredictRequest,
        grpc_context: RayServegRPCContext,
    ) -> AsyncGenerator[inference_pb2.PredictResponse, None]:
        """Server streaming inference (batched response).

        Args:
            request: Predict request.
            grpc_context: gRPC context (Ray Serve convention parameter name).

        Yields:
            Batched predict results.

        Raises:
            ValueError: Signals an invalid request to Ray Serve before the first
                response. The gRPC context carries the status and error details.
        """
        context = InferenceContext.from_grpc(grpc_context)
        began = time.perf_counter()
        snapshot = capture_reporting_context()
        status = "cancelled"
        try:
            with reporting_context(
                snapshot, request_id=context.request_id, trace_id=context.trace_id
            ):
                predictions = self._predict_values(request, grpc_context, context)
            if predictions is None:
                status = "invalid_argument"
                # Ray Serve needs a response or exception to forward the gRPC
                # context. Keep request-specific details out of the traceback.
                raise ValueError("Invalid gRPC prediction request")
            for pred in predictions:
                with reporting_context(
                    snapshot, request_id=context.request_id, trace_id=context.trace_id
                ):
                    response = self._response([pred], context=context)
                    response.confidence = pred
                yield response
            status = "succeeded"
        except Exception:
            if status != "invalid_argument":
                status = "failed"
            raise
        finally:
            if active_session() is not None:
                with reporting_context(
                    snapshot, request_id=context.request_id, trace_id=context.trace_id
                ):
                    logger.info(
                        "Serving stream finished",
                        extra={
                            "event": "tributo.serving.stream.finished",
                            "phase": "stream",
                            "status": status,
                            "bundle_id": self._bundle_id,
                            "duration_ms": (time.perf_counter() - began) * 1000,
                        },
                    )

    def _predict_values(
        self,
        request: inference_pb2.PredictRequest,
        grpc_context: RayServegRPCContext,
        context: InferenceContext,
        *,
        log_unary: bool = False,
    ) -> list[Any] | None:
        """Return predictions or None after setting INVALID_ARGUMENT on the context."""
        started = time.perf_counter()
        inputs = self._prepare_request(request, grpc_context)
        if inputs is None:
            self._audit(context, "invalid_argument", started)
            return

        start = time.perf_counter()
        try:
            outputs = _run_or_invalid(self._run, inputs, grpc_context)
        except Exception:
            self._audit(context, "error", started)
            raise
        if outputs is None:
            self._audit(context, "invalid_argument", started)
            return
        predictions = outputs[0].flatten().tolist()
        if log_unary:
            logger.debug(
                "gRPC Predict: predictions_len=%d, time=%.2fms",
                len(predictions),
                (time.perf_counter() - start) * 1000,
            )
        self._audit(context, "ok", started)

        return predictions

    async def BatchPredict(
        self,
        request_stream: gRPCInputStream,
        grpc_context: RayServegRPCContext,
    ) -> inference_pb2.PredictResponse:
        """Client streaming batch inference.

        Args:
            request_stream: Request stream.
            grpc_context: gRPC context (Ray Serve convention parameter name).

        Returns:
            Merged predict results.
        """
        context = InferenceContext.from_grpc(grpc_context)
        with reporting_context(
            request_id=context.request_id, trace_id=context.trace_id
        ):
            return await self._batch_predict_request(
                request_stream, grpc_context, context
            )

    async def _batch_predict_request(
        self,
        request_stream: gRPCInputStream,
        grpc_context: RayServegRPCContext,
        context: InferenceContext,
    ) -> inference_pb2.PredictResponse:
        started = time.perf_counter()
        inputs_list = []
        async for request in request_stream:
            inputs = self._prepare_request(request, grpc_context)
            if inputs is None:
                self._audit(context, "invalid_argument", started)
                return self._response(context=context)
            inputs_list.append(inputs)

        if not inputs_list:
            _set_invalid_argument(grpc_context, "request stream cannot be empty")
            self._audit(context, "invalid_argument", started)
            return self._response(context=context)

        if isinstance(inputs_list[0], dict):
            # Versioned inputs: every request must use the same mode, the
            # same input names, and matching per-tensor shapes (non-batch
            # axes) — anything else is a client contract violation.
            for item in inputs_list[1:]:
                if not isinstance(item, dict):
                    _set_invalid_argument(
                        grpc_context,
                        "Mixed input modes across batch requests: versioned "
                        "inputs and legacy features cannot be combined",
                    )
                    self._audit(context, "invalid_argument", started)
                    return self._response(context=context)
            expected_names = set(inputs_list[0])
            for item in inputs_list[1:]:
                assert isinstance(item, dict)
                if set(item) != expected_names:
                    _set_invalid_argument(
                        grpc_context,
                        "Inconsistent input names across batch requests: "
                        f"expected {sorted(expected_names)}, got {sorted(item)}",
                    )
                    self._audit(context, "invalid_argument", started)
                    return self._response(context=context)
            first = inputs_list[0]
            for item in inputs_list[1:]:
                assert isinstance(item, dict)
                for name, arr in item.items():
                    if arr.shape[1:] != first[name].shape[1:]:
                        _set_invalid_argument(
                            grpc_context,
                            f"Input {name!r} has shape {arr.shape} but the "
                            f"first request carries shape {first[name].shape} "
                            "— non-batch dimensions must match across "
                            "batch requests",
                        )
                        self._audit(context, "invalid_argument", started)
                        return self._response(context=context)
            named: dict[str, list[np.ndarray]] = {}
            for item in inputs_list:
                assert isinstance(item, dict)
                for name, arr in item.items():
                    named.setdefault(name, []).append(arr)
            batch = {
                name: np.concatenate(parts, axis=0) for name, parts in named.items()
            }
        else:
            for item in inputs_list[1:]:
                if not isinstance(item, np.ndarray):
                    _set_invalid_argument(
                        grpc_context,
                        "Mixed input modes across batch requests: legacy "
                        "features and versioned inputs cannot be combined",
                    )
                    self._audit(context, "invalid_argument", started)
                    return self._response(context=context)
                if item.shape[1:] != inputs_list[0].shape[1:]:
                    _set_invalid_argument(
                        grpc_context,
                        f"Legacy feature matrix has shape {item.shape} but the "
                        f"first request carries shape {inputs_list[0].shape} "
                        "— non-batch dimensions must match across batch "
                        "requests",
                    )
                    self._audit(context, "invalid_argument", started)
                    return self._response(context=context)
            batch = np.concatenate([np.asarray(i) for i in inputs_list], axis=0)

        try:
            outputs = _run_or_invalid(self._run, batch, grpc_context)
        except Exception:
            self._audit(context, "error", started)
            raise

        if outputs is None:
            self._audit(context, "invalid_argument", started)
            return self._response(context=context)

        all_predictions = outputs[0].flatten().tolist()
        self._audit(context, "ok", started)
        return self._response(all_predictions, context=context)

    def close(self) -> None:
        """Release bundle resources (idempotent).

        Call when the gRPC deployment is torn down; prediction keeps
        working after close (in-memory model contract).  No-op on the
        legacy session path.
        """
        self._model.close()

    async def health(self) -> dict[str, Any]:
        """Health check.

        Returns:
            Health status information.
        """
        return {
            "status": "healthy",
            "model_loaded": self._model._runtime is not None
            or self._model._session is not None,
            "input_names": list(self._input_names),
            "bundle_id": self._bundle_id,
            "model_version": self._model_version,
        }
