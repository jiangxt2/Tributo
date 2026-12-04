"""Unit tests for the two-stage fake input contract and ownership."""

from __future__ import annotations

from typing import cast

import pytest

from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    AlgorithmExecutionError,
    AlgorithmExecutionResult,
    AlgorithmInputError,
    AlgorithmOperation,
    AlgorithmRegistration,
    FailureCategory,
    ResolvedAlgorithmPlan,
    WorkerExecutionResult,
)
from tributo.algorithms.api.errors import EmptyTrainingInputError
from tributo.algorithms.core import (
    AlgorithmDispatcher,
    AlgorithmPlanner,
    AlgorithmRegistrationRegistry,
    AlgorithmRunCoordinator,
)
from tributo.algorithms.input import (
    FakeInputInvocation,
    FakeInputResolver,
    FakeInputRuntimeAdapter,
    FakeTabularPayload,
)
from tributo.algorithms.spi import (
    InputExecutionContext,
    InputResolutionContext,
    InputRuntimeAdapter,
    PortableRuntimeAdapter,
    ResolvedInputLease,
    RuntimeExecutionEnvelope,
    RuntimeInputBinding,
    WorkerInputPayload,
)

from .conftest import (
    FakeRuntimeManager,
    formal_registration,
    formal_request,
    map_reduce_evidence,
    request_for,
)


class _SuccessfulRuntime:
    @property
    def runtime_id(self) -> str:
        return "tributo.ray_map_reduce"

    def execute(self, envelope: RuntimeExecutionEnvelope) -> WorkerExecutionResult:
        return WorkerExecutionResult(
            execution=AlgorithmExecutionResult(status="succeeded"),
            actual_versions={},
            worker_metadata=map_reduce_evidence(envelope.plan.runtime.worker_count),
        )


class _RunIdentityRuntime(_SuccessfulRuntime):
    def __init__(self) -> None:
        self.run_id: str | None = None

    def execute(self, envelope: RuntimeExecutionEnvelope) -> WorkerExecutionResult:
        self.run_id = envelope.run_id
        return super().execute(envelope)


class _FailingRuntime(_SuccessfulRuntime):
    def execute(self, envelope: RuntimeExecutionEnvelope) -> WorkerExecutionResult:
        del envelope
        raise AlgorithmExecutionError("primary runtime failure")


class _InvalidResultRuntime(_SuccessfulRuntime):
    def execute(self, envelope: RuntimeExecutionEnvelope) -> WorkerExecutionResult:
        del envelope
        return cast(WorkerExecutionResult, object())


class _FailedResultRuntime(_SuccessfulRuntime):
    def execute(self, envelope: RuntimeExecutionEnvelope) -> WorkerExecutionResult:
        return WorkerExecutionResult(
            execution=AlgorithmExecutionResult(
                status="failed",
                failure_category=FailureCategory.INPUT,
                error_type="DorisReadError",
                error_message="worker did not complete input",
            ),
            actual_versions={},
        )


class _CloseFailingBinding(RuntimeInputBinding):
    def close(self) -> None:
        super().close()
        raise RuntimeError("binding cleanup failure")


class _CloseFailingInputAdapter(FakeInputRuntimeAdapter):
    def bind(
        self,
        lease: ResolvedInputLease,
        plan: ResolvedAlgorithmPlan,
    ) -> RuntimeInputBinding:
        binding = super().bind(lease, plan)
        return _CloseFailingBinding(binding.payload)


def _dispatcher(
    runtime: PortableRuntimeAdapter,
    input_adapter: InputRuntimeAdapter | None = None,
    registration: AlgorithmRegistration | None = None,
    resolver: FakeInputResolver | None = None,
) -> AlgorithmDispatcher:
    registry = AlgorithmRegistrationRegistry()
    registry.register(registration or formal_registration())
    resolved_input_resolver = resolver or FakeInputResolver()
    return AlgorithmDispatcher(
        AlgorithmPlanner(
            registry,
            {resolved_input_resolver.resolver_id: resolved_input_resolver},
        ),
        AlgorithmRunCoordinator(
            resolvers={resolved_input_resolver.resolver_id: resolved_input_resolver},
            input_adapters={
                resolved_input_resolver.resolver_id: input_adapter
                or FakeInputRuntimeAdapter()
            },
            runtimes={runtime.runtime_id: runtime},
        ),
        runtime_manager=FakeRuntimeManager(),
    )


def test_describe_is_payload_free_and_open_detects_drift(
    binary_columns: dict[str, tuple[object, ...]],
) -> None:
    resolver = FakeInputResolver()
    request = request_for("external", AlgorithmOperation.FIT)
    descriptor = resolver.describe(request.input_binding, InputResolutionContext())
    assert descriptor.reference == "binary-fixture"
    assert not hasattr(descriptor, "payload")

    drifted = request_for("external", AlgorithmOperation.FIT).input_binding
    object.__setattr__(drifted, "feature_names", ("x0",))
    with pytest.raises(AlgorithmInputError, match="drifted"):
        resolver.open(
            drifted,
            descriptor,
            InputExecutionContext(
                {
                    "binary-fixture": FakeInputInvocation(
                        FakeTabularPayload(binary_columns)
                    )
                }
            ),
        )


def test_lease_close_and_cancel_delegate_exactly_once(
    binary_columns: dict[str, tuple[object, ...]],
) -> None:
    request = request_for("external", AlgorithmOperation.FIT)
    resolver = FakeInputResolver()
    descriptor = resolver.describe(request.input_binding, InputResolutionContext())
    calls = {"close": 0, "cancel": 0}
    invocation = FakeInputInvocation(
        FakeTabularPayload(binary_columns),
        close_callback=lambda: calls.__setitem__("close", calls["close"] + 1),
        cancel_callback=lambda: calls.__setitem__("cancel", calls["cancel"] + 1),
    )

    lease = resolver.open(
        request.input_binding,
        descriptor,
        InputExecutionContext({"binary-fixture": invocation}),
    )
    lease.cancel()
    lease.close()
    lease.cancel()

    assert calls == {"close": 0, "cancel": 1}
    assert lease.closed


def test_coordinator_closes_lease_once_on_success(
    binary_columns: dict[str, tuple[object, ...]],
) -> None:
    calls: list[str] = []
    result = _dispatcher(_SuccessfulRuntime()).execute(
        formal_request(request_for("external_function", AlgorithmOperation.FIT)),
        InputExecutionContext(
            {
                "binary-fixture": FakeInputInvocation(
                    FakeTabularPayload(binary_columns),
                    close_callback=lambda: calls.append("closed"),
                    cancel_callback=lambda: calls.append("cancelled"),
                )
            }
        ),
    )

    assert result.execution.status == "succeeded"
    assert calls == ["closed"]


def test_preparation_observer_rejects_a_runtime_without_worker_preparation(
    binary_columns: dict[str, tuple[object, ...]],
) -> None:
    observed = []
    context = InputExecutionContext(
        {"binary-fixture": FakeInputInvocation(FakeTabularPayload(binary_columns))},
        on_input_prepared=lambda rows, sizes: observed.append((rows, sizes)),
    )
    with pytest.raises(AlgorithmConfigurationError, match="framework-native"):
        _dispatcher(_SuccessfulRuntime()).execute(
            formal_request(request_for("external_function", AlgorithmOperation.FIT)),
            context,
        )
    assert not observed


@pytest.mark.parametrize(
    ("compiled_result", "suffix"),
    [("pushed", " after source filters"), ("residual", ""), (None, "")],
)
def test_coordinator_only_reports_source_filters_when_supported_by_receipt(
    binary_columns, compiled_result, suffix
) -> None:
    class EmptyRuntime(_SuccessfulRuntime):
        def execute(self, envelope: RuntimeExecutionEnvelope) -> WorkerExecutionResult:
            raise EmptyTrainingInputError("XGBoost train input has 0 rows")

    class Resolver(FakeInputResolver):
        def open(self, binding, descriptor, context) -> ResolvedInputLease:
            lease = super().open(binding, descriptor, context)
            if compiled_result is not None:
                lease.provenance = {
                    "receipt": {
                        "transform_decisions": [
                            {
                                "transform_type": "filter_eq",
                                "compiled_result": compiled_result,
                            }
                        ],
                    },
                }
            return lease

    with pytest.raises(EmptyTrainingInputError) as failure:
        _dispatcher(EmptyRuntime(), resolver=Resolver()).execute(
            formal_request(request_for("external_function", AlgorithmOperation.FIT)),
            InputExecutionContext(
                {
                    "binary-fixture": FakeInputInvocation(
                        FakeTabularPayload(binary_columns)
                    )
                }
            ),
        )
    assert str(failure.value) == f"XGBoost train input has 0 rows{suffix}"


def test_coordinator_uses_one_run_identity_for_runtime_and_result(
    binary_columns: dict[str, tuple[object, ...]],
) -> None:
    runtime = _RunIdentityRuntime()

    result = _dispatcher(runtime).execute(
        formal_request(request_for("external_function", AlgorithmOperation.FIT)),
        InputExecutionContext(
            {"binary-fixture": FakeInputInvocation(FakeTabularPayload(binary_columns))}
        ),
    )

    assert runtime.run_id == result.run_id


def test_coordinator_cancels_lease_and_preserves_primary_failure(
    binary_columns: dict[str, tuple[object, ...]],
) -> None:
    calls: list[str] = []
    with pytest.raises(AlgorithmExecutionError, match="primary runtime failure") as exc:
        _dispatcher(_FailingRuntime(), _CloseFailingInputAdapter()).execute(
            formal_request(request_for("external_function", AlgorithmOperation.FIT)),
            InputExecutionContext(
                {
                    "binary-fixture": FakeInputInvocation(
                        FakeTabularPayload(binary_columns),
                        close_callback=lambda: calls.append("closed"),
                        cancel_callback=lambda: calls.append("cancelled"),
                    )
                }
            ),
        )

    assert calls == ["cancelled"]
    assert "cleanup also failed: RuntimeError" in exc.value.__notes__


def test_coordinator_preserves_worker_failure_without_execution_receipt(
    binary_columns: dict[str, tuple[object, ...]],
) -> None:
    result = _dispatcher(_FailedResultRuntime()).execute(
        formal_request(request_for("external_function", AlgorithmOperation.FIT)),
        InputExecutionContext(
            {"binary-fixture": FakeInputInvocation(FakeTabularPayload(binary_columns))}
        ),
    )

    assert result.execution.failure_category is FailureCategory.INPUT
    assert result.execution.error_type == "DorisReadError"
    assert result.execution.error_message == "worker did not complete input"
    assert result.execution_receipt is None


def test_coordinator_still_closes_lease_when_binding_cleanup_fails(
    binary_columns: dict[str, tuple[object, ...]],
) -> None:
    calls: list[str] = []
    with pytest.raises(AlgorithmExecutionError, match="cleanup failed"):
        _dispatcher(_SuccessfulRuntime(), _CloseFailingInputAdapter()).execute(
            formal_request(request_for("external_function", AlgorithmOperation.FIT)),
            InputExecutionContext(
                {
                    "binary-fixture": FakeInputInvocation(
                        FakeTabularPayload(binary_columns),
                        close_callback=lambda: calls.append("closed"),
                    )
                }
            ),
        )

    assert calls == ["closed"]


def test_coordinator_cancels_lease_for_invalid_runtime_result(
    binary_columns: dict[str, tuple[object, ...]],
) -> None:
    calls: list[str] = []
    with pytest.raises(AlgorithmExecutionError, match="invalid WorkerExecutionResult"):
        _dispatcher(_InvalidResultRuntime()).execute(
            formal_request(request_for("external_function", AlgorithmOperation.FIT)),
            InputExecutionContext(
                {
                    "binary-fixture": FakeInputInvocation(
                        FakeTabularPayload(binary_columns),
                        close_callback=lambda: calls.append("closed"),
                        cancel_callback=lambda: calls.append("cancelled"),
                    )
                }
            ),
        )

    assert calls == ["cancelled"]


def test_fake_data_parallel_binding_partitions_every_row_once(
    binary_columns: dict[str, tuple[object, ...]],
) -> None:
    registration = formal_registration()
    registry = AlgorithmRegistrationRegistry()
    registry.register(registration)
    resolver = FakeInputResolver()
    request = request_for("external_function", AlgorithmOperation.FIT)
    plan = AlgorithmPlanner(registry, {resolver.resolver_id: resolver}).plan(
        formal_request(request, workers=2)
    )
    lease = resolver.open(
        request.input_binding,
        plan.input_descriptor,
        InputExecutionContext(
            {"binary-fixture": FakeInputInvocation(FakeTabularPayload(binary_columns))}
        ),
    )

    binding = FakeInputRuntimeAdapter().bind(lease, plan)
    try:
        assert [payload.partition_index for payload in binding.payloads] == [0, 1]
        assert all(payload.partition_count == 2 for payload in binding.payloads)
        assert all(
            payload.expected_total_rows == len(binary_columns["x0"])
            for payload in binding.payloads
        )
        shards = [
            cast(FakeTabularPayload, payload.value).columns_by_name["x0"]
            for payload in binding.payloads
        ]
        flattened = [value for shard in shards for value in shard]
        assert flattened == list(binary_columns["x0"])
        assert len(flattened) == len(set(flattened))
    finally:
        binding.close()
        lease.close()


def test_runtime_binding_rejects_inconsistent_expected_total_rows() -> None:
    input_binding = request_for(
        "external_function", AlgorithmOperation.FIT
    ).input_binding

    with pytest.raises(AlgorithmInputError, match="expected total rows"):
        RuntimeInputBinding(
            (
                WorkerInputPayload(
                    "train",
                    input_binding,
                    object(),
                    partition_index=0,
                    partition_count=2,
                    expected_total_rows=4,
                ),
                WorkerInputPayload(
                    "train",
                    input_binding,
                    object(),
                    partition_index=1,
                    partition_count=2,
                    expected_total_rows=3,
                ),
            )
        )


@pytest.mark.parametrize("value", (-1, True, 1.5))
def test_worker_payload_rejects_invalid_expected_total_rows(value: object) -> None:
    with pytest.raises(AlgorithmInputError, match="expected_total_rows"):
        WorkerInputPayload(
            "train",
            request_for("external_function", AlgorithmOperation.FIT).input_binding,
            object(),
            expected_total_rows=cast(int, value),
        )
