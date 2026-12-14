"""Unit tests for the Ray map-batches inference executor."""

from __future__ import annotations

import logging
import traceback
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError
from ray.exceptions import RayError

from tests.support.runtime_versions import RAY_VERSION
from tributo.data import (
    CpuIOConfig,
    IngestionDescriptor,
    IngestionPlanReceipt,
    IngestionRequest,
)
from tributo.data.ingestion import _FailureDiagnostic, _with_failure_diagnostic
from tributo.data.source_config import ParquetSourceConfig
from tributo.data.writing.contracts import WriteAmbiguousError
from tributo.exceptions import (
    DataSourceError,
    ResultMaterializationError,
    ResultWriteError,
)
from tributo.exporting.manifest import ManifestSignature, SignatureField
from tributo.exporting.models import BundleRef
from tributo.inference.contracts import (
    InferenceRequest,
    InputBindingSpec,
    OutputBindingSpec,
    ParquetResultSinkRequest,
    PredictorReference,
    RayExecutionPolicy,
    ResolvedInference,
    ResolvedInputSelection,
    ResolvedModelSelection,
    ResultSinkReceipt,
    TensorInputBinding,
    TensorOutputBinding,
)
from tributo.inference.executor import RayMapBatchesExecutor, prepared_inference_plan
from tributo.inference.resolver import InferenceResolver


def _descriptor() -> IngestionDescriptor:
    return IngestionDescriptor(
        request_digest="3" * 64,
        source_ref="4" * 64,
        dataset_ref="5" * 64,
        logical_plan_digest="6" * 64,
        engine_id="tributo.ray_data",
        provider_id="tributo.parquet",
        connector_id="parquet",
        binding_id="tributo.ray.parquet",
        scan_kind="file",
        handle_kind="ray_data",
        binding_distribution="tributo",
        binding_distribution_version="1.0.0",
        capability_version=1,
    )


def _receipt() -> IngestionPlanReceipt:
    descriptor = _descriptor()
    return IngestionPlanReceipt(
        request_digest=descriptor.request_digest,
        engine_id=descriptor.engine_id,
        engine_version=RAY_VERSION,
        provider_id=descriptor.provider_id,
        connector_id=descriptor.connector_id,
        binding_id=descriptor.binding_id,
        scan_kind=descriptor.scan_kind,
        logical_plan_version=1,
        logical_plan_digest=descriptor.logical_plan_digest,
        source_ref=descriptor.source_ref,
        dataset_ref=descriptor.dataset_ref,
        transform_ir_version=1,
        transform_digest="7" * 64,
        binding_distribution=descriptor.binding_distribution,
        binding_distribution_version=descriptor.binding_distribution_version,
        reader_api="ray.data.read_parquet",
        transport_id="ray-data",
    )


def _plan() -> ResolvedInference:
    descriptor = _descriptor()
    ingestion_request = IngestionRequest(
        source=ParquetSourceConfig(path="/data/input"),
        engine="ray",
        binding_id=descriptor.binding_id,
    )
    return ResolvedInference(
        plan_digest="1" * 64,
        model=ResolvedModelSelection(
            bundle_ref=BundleRef(
                canonical_uri="/models/bundle",
                bundle_id="bundle-1",
                manifest_sha256="2" * 64,
            ),
            role="inference",
            flavor_id="onnx-runtime-v1",
            source_provenance="tributo-bundle",
        ),
        input=ResolvedInputSelection(
            request=ingestion_request,
            descriptor=descriptor,
        ),
        input_signature=ManifestSignature(
            input_fields=(SignatureField(name="x", dtype="float32"),)
        ),
        output_signature=ManifestSignature(
            output_fields=(SignatureField(name="score", dtype="float32"),)
        ),
        input_binding=InputBindingSpec(
            tensors=(TensorInputBinding(tensor_name="x", columns=("feature",)),)
        ),
        output_binding=OutputBindingSpec(
            tensors=(
                TensorOutputBinding(
                    tensor_name="score", column="score", semantic="score"
                ),
            )
        ),
        result_sink=ParquetResultSinkRequest(uri="/data/output"),
        execution=RayExecutionPolicy(),
        run_id="run-1",
        attempt_id="attempt-1",
        submission_id="tributo-infer-1234567890abcdef",
    )


class _Dataset:
    def __init__(self) -> None:
        self.map_kwargs = None
        self.predicted = object()

    def map_batches(self, *args, **kwargs):
        self.map_kwargs = (args, kwargs)
        return self.predicted


class _Opened:
    def __init__(
        self,
        dataset,
        *,
        close_error: Exception | None = None,
        cancel_error: Exception | None = None,
    ) -> None:
        self.dataset = dataset
        self.receipt = _receipt()
        self.close_error = close_error
        self.cancel_error = cancel_error
        self.close_calls = 0
        self.cancel_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error

    def cancel(self) -> None:
        self.cancel_calls += 1
        if self.cancel_error is not None:
            raise self.cancel_error


class _Inputs:
    def __init__(
        self,
        dataset=None,
        error: Exception | None = None,
        *,
        close_error: Exception | None = None,
    ) -> None:
        self.error = error
        self.calls = []
        self.opened = _Opened(dataset, close_error=close_error)

    def open(self, selection):
        self.calls.append(selection)
        if self.error is not None:
            raise self.error
        return self.opened


class _Sink:
    api_version = 1
    sink_id = "parquet-v1"

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls = []

    def write(self, dataset, request, *, run_id, plan_digest):
        self.calls.append((dataset, request, run_id, plan_digest))
        if self.error is not None:
            raise self.error
        return ResultSinkReceipt(
            sink_id=self.sink_id,
            result_id="8" * 64,
            uri=request.uri,
            rows_written=None,
        )


class _BoundSink:
    api_version = 1
    sink_id = "parquet-v1"

    def __init__(self, sink: _Sink, request: ParquetResultSinkRequest) -> None:
        self._sink = sink
        self._request = request

    def write(self, dataset, *, run_id, plan_digest):
        return self._sink.write(
            dataset,
            self._request,
            run_id=run_id,
            plan_digest=plan_digest,
        )


class _Factory:
    factory_id = "test.prediction-v1"

    def create(self):
        raise AssertionError("kernel factories must load only inside Ray actors")


class _UserKernel:
    def __init__(self, increment: int) -> None:
        self.increment = increment

    def predict(self, inputs):
        return {"score": inputs["x"] + self.increment}

    def close(self) -> None:
        pass


def make_user_kernel(increment: int) -> _UserKernel:
    return _UserKernel(increment)


def test_user_predictor_uses_the_same_resolved_ray_execution_path() -> None:
    original = _plan()
    reference = PredictorReference(
        factory="tests.inference.test_executor:make_user_kernel",
        options={"increment": 2},
    )
    request = InferenceRequest(
        model=reference,
        input=original.input.request,
        input_binding=original.input_binding,
        output_binding=original.output_binding,
        result_sink=original.result_sink,
        execution=original.execution,
    )

    class Inputs(_Inputs):
        def describe(self, request):
            return original.input

    dataset = _Dataset()
    inputs = Inputs(dataset)
    resolver = InferenceResolver(input_resolver=inputs)
    resolved = resolver.resolve(request)
    transported = ResolvedInference.model_validate_json(resolved.model_dump_json())
    updated = request.model_copy(
        update={"model": reference.model_copy(update={"options": {"increment": 3}})}
    )
    assert resolver.resolve(updated).plan_digest != resolved.plan_digest

    with patch("ray.data.ActorPoolStrategy", return_value=object()):
        result = RayMapBatchesExecutor(inputs).execute(transported, _Sink())

    assert result.status == "succeeded"
    assert result.bundle_id is None
    assert result.manifest_sha256 is None
    assert result.predictor_ref == reference.factory
    args, kwargs = dataset.map_kwargs
    actor = args[0](*kwargs["fn_constructor_args"], **kwargs["fn_constructor_kwargs"])
    np.testing.assert_array_equal(
        actor({"feature": np.array([1, 2])})["score"], [[3], [4]]
    )
    actor.close()


def _executor(inputs: _Inputs) -> RayMapBatchesExecutor:
    return RayMapBatchesExecutor(inputs, kernel_factory=_Factory())


class TestRayMapBatchesExecutor:
    def test_cpu_io_rejects_undeclared_sink_before_opening_input(self) -> None:
        plan = _plan().model_copy(
            update={
                "execution": RayExecutionPolicy(
                    cpu_io=CpuIOConfig(label_selector={"pool": "cpu"})
                )
            }
        )
        inputs = _Inputs(_Dataset())
        with pytest.raises(ValueError, match="result sink does not support CPU I/O"):
            _executor(inputs).execute(plan, _Sink())

        assert not inputs.calls

    def test_success_builds_one_lazy_graph_and_writes_through_sink(self) -> None:
        plan = _plan()
        dataset = _Dataset()
        inputs = _Inputs(dataset)
        sink = _Sink()
        strategy = object()

        with patch("ray.data.ActorPoolStrategy", return_value=strategy) as actor_pool:
            result = _executor(inputs).execute(plan, sink)

        assert result.status == "succeeded"
        assert result.input_rows is None
        assert result.output_rows is None
        assert result.ingestion_receipt == _receipt()
        assert result.sink_receipt is not None
        assert inputs.calls == [plan.input]
        assert inputs.opened.close_calls == 1
        assert inputs.opened.cancel_calls == 0
        args, kwargs = dataset.map_kwargs
        assert args[0].__name__ == "KernelBatchPredictor"
        assert kwargs["fn_constructor_args"][0].factory_id == "test.prediction-v1"
        assert kwargs["batch_format"] == "numpy"
        assert kwargs["compute"] is strategy
        assert sink.calls[0][0] is dataset.predicted
        actor_pool.assert_called_once_with(size=plan.execution.concurrency)

    def test_prepared_execution_does_not_open_input(self) -> None:
        resolved = _plan()
        plan = prepared_inference_plan(resolved)
        dataset = _Dataset()
        inputs = _Inputs(dataset)
        sink = _Sink()
        bound_sink = _BoundSink(sink, resolved.result_sink)

        with patch("ray.data.ActorPoolStrategy", return_value=object()):
            result = RayMapBatchesExecutor(inputs).execute_prepared(
                plan,
                bound_sink,
                inputs.opened,
                kernel_factory=_Factory(),
            )

        assert result.status == "succeeded"
        assert inputs.calls == []
        assert inputs.opened.close_calls == 1

    def test_prepared_plan_excludes_data_model_and_output_requests(self) -> None:
        plan = prepared_inference_plan(_plan())

        assert not hasattr(plan, "input")
        assert not hasattr(plan, "model")
        assert not hasattr(plan, "result_sink")
        assert plan.output_port_id == "parquet-v1"
        assert plan.model_provenance.runtime_id == "onnx-runtime-v1"

    def test_acquisition_failure_is_structured(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        result = _executor(_Inputs(error=RuntimeError("credential detail"))).execute(
            _plan(), _Sink()
        )

        assert result.status == "failed"
        assert result.failure is not None
        assert result.failure.phase == "acquisition"
        assert result.failure.error_type == "RuntimeError"
        assert result.ingestion_receipt is None
        assert "credential detail" not in result.model_dump_json()
        assert "credential detail" not in caplog.text
        assert "is missing required column" not in caplog.text

    @pytest.mark.parametrize(
        "broken_handler",
        [False, True],
        ids=["working-handler", "broken-handler"],
    )
    def test_acquisition_logs_safe_missing_column(
        self,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
        broken_handler: bool,
    ) -> None:
        class BrokenHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                raise OSError("log sink failed")

        logger = logging.getLogger("tributo.inference.executor")
        caplog.set_level(logging.ERROR, logger=logger.name)
        if broken_handler:
            monkeypatch.setattr(logger, "handlers", [caplog.handler, BrokenHandler()])
            monkeypatch.setattr(logger, "propagate", False)
        error = _with_failure_diagnostic(
            DataSourceError("sensitive source error details"),
            _FailureDiagnostic(
                stage="compile_transforms",
                category="unexpected",
                error_type="ValueError",
                missing_column="feature",
            ),
        )
        result = _executor(_Inputs(error=error)).execute(_plan(), _Sink())

        assert result.status == "failed"
        assert result.failure is not None
        assert result.failure.phase == "acquisition"
        assert "missing required column 'feature'" in caplog.text
        assert "sensitive source error details" not in caplog.text

    @pytest.mark.parametrize(
        ("phase", "origin"),
        [("acquisition", "open"), ("execution", "map_batches"), ("sink", "write")],
    )
    def test_opt_in_preserves_trusted_exception(self, phase: str, origin: str) -> None:
        cause = OSError("underlying I/O error")
        error = PermissionError("operator needs to check access")
        error.__cause__ = cause
        cancel_error = RuntimeError("cleanup detail")

        class BrokenDataset:
            def map_batches(self, *args, **kwargs):
                raise error

        inputs = _Inputs(
            BrokenDataset() if phase == "execution" else _Dataset(),
            error if phase == "acquisition" else None,
        )
        inputs.opened.cancel_error = cancel_error
        sink = _Sink(error if phase == "sink" else None)

        with pytest.raises(PermissionError) as caught:
            _executor(inputs).execute(_plan(), sink, passthrough_exceptions=True)

        assert caught.value is error
        assert caught.value.__cause__ is cause
        assert caught.value.__context__ is None
        frames = [frame.name for frame in traceback.extract_tb(error.__traceback__)]
        assert frames[-1] == origin
        assert (
            frames.count(
                "_execute_bound" if phase == "acquisition" else "_execute_opened"
            )
            == 1
        )
        assert inputs.opened.cancel_calls == (phase != "acquisition")
        assert inputs.opened.close_calls == 0

    @pytest.mark.parametrize(
        ("error", "phase"),
        [
            pytest.param(
                ResultMaterializationError("PermissionError"),
                "materialization",
                id="materialization",
            ),
            pytest.param(
                WriteAmbiguousError("outcome unconfirmed"),
                "sink",
                id="ambiguous-write",
            ),
            pytest.param(
                RayError("worker failure"), "acquisition", id="ray-transport-open"
            ),
            pytest.param(
                RayError("worker failure"), "execution", id="ray-transport-map-batches"
            ),
            pytest.param(RayError("worker failure"), "sink", id="ray-transport"),
        ],
    )
    def test_opt_in_keeps_boundary_failures_structured(
        self, error: Exception, phase: str
    ) -> None:
        error.__context__ = PermissionError("untrusted native detail")
        error.__suppress_context__ = True
        dataset = _Dataset()
        inputs = _Inputs(dataset, error if phase == "acquisition" else None)
        sink = _Sink(error if phase in ("materialization", "sink") else None)

        with patch.object(
            dataset,
            "map_batches",
            wraps=dataset.map_batches,
            side_effect=error if phase == "execution" else None,
        ):
            result = _executor(inputs).execute(
                _plan(), sink, passthrough_exceptions=True
            )

        assert result.status == "failed"
        assert result.failure is not None
        assert result.failure.phase == phase
        assert result.retryable is False
        payload = result.model_dump_json()
        assert str(error) not in payload
        assert "untrusted native detail" not in payload
        assert inputs.opened.cancel_calls == (phase != "acquisition")

    @pytest.mark.parametrize(
        ("error", "phase", "error_type"),
        [
            (ResultWriteError("secret path"), "sink", "ResultWriteError"),
            (RuntimeError("provider detail"), "sink", "RuntimeError"),
            (
                ResultMaterializationError("RayTaskError"),
                "materialization",
                "RayTaskError",
            ),
        ],
    )
    def test_terminal_failure_is_structured_and_cancels_input(
        self, error: Exception, phase: str, error_type: str
    ) -> None:
        inputs = _Inputs(_Dataset())

        result = _executor(inputs).execute(_plan(), _Sink(error))

        assert result.failure is not None
        assert result.failure.phase == phase
        assert result.failure.error_type == error_type
        assert result.ingestion_receipt == _receipt()
        assert inputs.opened.cancel_calls == 1
        assert inputs.opened.close_calls == 0
        assert "secret path" not in result.model_dump_json()
        assert "provider detail" not in result.model_dump_json()

    def test_map_construction_failure_is_execution_failure_and_cancels(self) -> None:
        class BrokenDataset:
            def map_batches(self, *args, **kwargs):
                raise ValueError("bad execution")

        inputs = _Inputs(BrokenDataset())
        result = _executor(inputs).execute(_plan(), _Sink())

        assert result.failure is not None
        assert result.failure.phase == "execution"
        assert inputs.opened.cancel_calls == 1

    @pytest.mark.parametrize("passthrough_exceptions", [False, True])
    def test_close_failure_preserves_committed_success(
        self, caplog: pytest.LogCaptureFixture, passthrough_exceptions: bool
    ) -> None:
        inputs = _Inputs(_Dataset(), close_error=RuntimeError("cleanup detail"))

        with caplog.at_level(logging.WARNING, logger="tributo.inference.executor"):
            result = _executor(inputs).execute(
                _plan(), _Sink(), passthrough_exceptions=passthrough_exceptions
            )

        assert result.status == "succeeded"
        assert result.failure is None
        assert result.retryable is False
        assert result.ingestion_receipt == _receipt()
        assert result.sink_receipt is not None
        assert inputs.opened.close_calls == 1
        assert "RuntimeError" in caplog.text
        assert "cleanup detail" not in caplog.text

    def test_mismatched_sink_id_fails_before_data_access(self) -> None:
        sink = _Sink()
        sink.sink_id = "other-v1"
        inputs = _Inputs(_Dataset())

        with pytest.raises(ValueError, match="cannot write"):
            _executor(inputs).execute(_plan(), sink)

    def test_post_resolution_credential_mutation_fails_before_data_access(
        self,
    ) -> None:
        plan = _plan()
        plan.input.request.source.path = "s3://user:must-not-leak@bucket/input"
        inputs = _Inputs(_Dataset())

        with pytest.raises(ValidationError, match="plaintext credentials") as error:
            _executor(inputs).execute(plan, _Sink())

        assert inputs.calls == []
        assert "must-not-leak" not in str(error.value)

        assert inputs.calls == []
