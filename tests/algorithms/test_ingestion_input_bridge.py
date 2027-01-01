"""Unit tests for the production ingestion-to-algorithm bridge."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Literal, cast

import pytest
from ray.data import Dataset

from tests.support.algorithm_ingestion import (
    StubIngestionGateway,
    StubRayDataset,
    ingestion_invocation,
)
from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    AlgorithmInputError,
    AlgorithmOperation,
    AlgorithmRequest,
    InputBinding,
    InputBindingSet,
    JoblibEstimatorPolicy,
    QualifiedReference,
    ResolvedAlgorithmPlan,
    ResultPolicy,
    RuntimeTopology,
)
from tributo.algorithms.core import AlgorithmPlanner, AlgorithmRegistrationRegistry
from tributo.algorithms.spi import (
    InputExecutionContext,
    InputResolutionContext,
    MaterializedTabularInputView,
    ResolvedInputLease,
    TabularBatchInputView,
    WorkerInputPayload,
)
from tributo.data import (
    IngestionGateway,
    IngestionOpenResult,
    IngestionRequest,
    IngestionRuntimeContext,
    RayDataHandle,
)
from tributo.data.ingestion import (
    _failure_diagnostic,
    _FailureDiagnostic,
    _with_failure_diagnostic,
)
from tributo.exceptions import DataSourceError
from tributo.integrations.algorithm_inputs import (
    INGESTION_RESOLVER_ID,
    IngestionInputResolver,
    IngestionInputRuntimeAdapter,
    IngestionRequestRef,
    prepare_ingestion_input,
)
from tributo.integrations.algorithm_inputs import ingestion as ingestion_bridge

from .conftest import formal_registration, formal_request, request_for

_COLUMNS: dict[str, tuple[object, ...]] = {
    "x0": (-2.0, -1.0, 1.0, 2.0),
    "x1": (-1.0, -0.5, 0.5, 1.0),
    "label": (0, 0, 1, 1),
}


class _ReceiptDriftGateway(StubIngestionGateway):
    def open(
        self,
        request: IngestionRequest,
        runtime_context: object = None,
    ) -> IngestionOpenResult:
        result = super().open(request, runtime_context)
        result.receipt = result.receipt.model_copy(update={"dataset_ref": "f" * 64})
        return result


def _resolver(
    gateway: StubIngestionGateway,
    *,
    accepted: tuple[Literal["ray_data"], ...] = ("ray_data",),
) -> IngestionInputResolver:
    return IngestionInputResolver(
        cast(IngestionGateway, gateway),
        accepted_handle_kinds=accepted,
    )


def _binding() -> InputBinding:
    return InputBinding(
        name="train",
        resolver_id=INGESTION_RESOLVER_ID,
        reference="tests.algorithm-input",
        feature_names=("x0", "x1"),
        label_name="label",
    )


def test_request_ref_rejects_non_identity_values() -> None:
    assert IngestionRequestRef("tests.algorithm-input").resolver_id == (
        INGESTION_RESOLVER_ID
    )
    with pytest.raises(AlgorithmInputError, match="request key"):
        IngestionRequestRef("https://user:secret@example.test/data")


def test_open_preserves_gateway_failure_metadata() -> None:
    diagnostic = _FailureDiagnostic(
        stage="read_source",
        category="unexpected",
        error_type="DorisConnectError",
        diagnostic_code="connection_unavailable",
    )
    gateway_error = _with_failure_diagnostic(
        DataSourceError("password=example-secret"), diagnostic
    )

    class FailingGateway(StubIngestionGateway):
        def open(
            self, request: IngestionRequest, runtime_context: object = None
        ) -> IngestionOpenResult:
            raise gateway_error

    resolver = _resolver(FailingGateway(_COLUMNS))
    binding = _binding()
    values = {binding.reference: ingestion_invocation()}
    descriptor = resolver.describe(binding, InputResolutionContext(values=values))
    with pytest.raises(AlgorithmInputError) as captured:
        resolver.open(binding, descriptor, InputExecutionContext(values=values))

    assert _failure_diagnostic(captured.value) == diagnostic
    assert captured.value.__cause__ is gateway_error
    assert "example-secret" not in str(captured.value)


def test_invocation_keeps_runtime_context_as_second_positional_argument() -> None:
    invocation = ingestion_invocation()
    context = IngestionRuntimeContext()

    restored = type(invocation)(invocation.request, context)

    assert restored.request == invocation.request
    assert restored.runtime_context is context
    assert restored.handle_adapter_id is None


def test_removed_handle_adapter_is_rejected() -> None:
    invocation = ingestion_invocation()
    invocation_type: Any = type(invocation)
    with pytest.raises(
        AlgorithmInputError, match="handle adapters are no longer supported"
    ):
        invocation_type(invocation.request, handle_adapter_id="tributo.daft_to_ray")


def test_planned_descriptor_contains_gateway_facts_but_not_request_body() -> None:
    gateway = StubIngestionGateway(_COLUMNS)
    resolver = _resolver(gateway)
    request = replace(
        request_for("external_sklearn", AlgorithmOperation.FIT),
        input_binding=_binding(),
    )
    registration = formal_registration("external_sklearn")
    registration = replace(
        registration,
        implementation=replace(
            registration.implementation,
            worker_input_adapter_ref=QualifiedReference.parse(
                "tributo.integrations.algorithm_inputs.ingestion:"
                "prepare_ingestion_input"
            ),
        ),
    )
    registry = AlgorithmRegistrationRegistry()
    registry.register(registration)
    invocation = ingestion_invocation(credentials=True)

    plan = AlgorithmPlanner(
        registry,
        {resolver.resolver_id: resolver},
    ).plan(
        formal_request(request),
        InputResolutionContext(values={request.input_binding.reference: invocation}),
    )

    serialized = plan.to_json()
    assert plan.format_version == 2
    assert plan.input_descriptor.engine_id == "tributo.ray_data"
    assert plan.input_descriptor.view_kind == "ray_data"
    assert "materializable" in plan.input_descriptor.input_capabilities
    assert "shardable" in plan.input_descriptor.input_capabilities
    assert plan.input_descriptor.resolver_payload["bridge_descriptor_version"] == 1
    assert plan.input_descriptor.resolver_payload["handle_adapter_id"] is None
    assert "fixture-access-key" not in serialized
    assert "fixture-secret-key" not in serialized
    assert "fixture-bucket" not in serialized
    assert "trace_id" not in serialized
    assert gateway.open_calls == 0


def test_planner_rejects_incompatible_worker_adapter_before_gateway_open() -> None:
    gateway = StubIngestionGateway(_COLUMNS)
    resolver = _resolver(gateway)
    registry = AlgorithmRegistrationRegistry()
    registry.register(formal_registration("external_sklearn"))
    request = replace(
        request_for("external_sklearn", AlgorithmOperation.FIT),
        input_binding=_binding(),
    )

    with pytest.raises(AlgorithmConfigurationError, match="incompatible"):
        AlgorithmPlanner(registry, {resolver.resolver_id: resolver}).plan(
            formal_request(request),
            InputResolutionContext(
                values={
                    request.input_binding.reference: ingestion_invocation(engine="ray")
                }
            ),
        )

    assert gateway.open_calls == 0


def test_request_drift_fails_before_gateway_open() -> None:
    gateway = StubIngestionGateway(_COLUMNS)
    resolver = _resolver(gateway)
    binding = _binding()
    planned = ingestion_invocation(engine="ray")
    descriptor = resolver.describe(
        binding,
        InputResolutionContext(values={binding.reference: planned}),
    )

    with pytest.raises(AlgorithmInputError, match="drifted"):
        resolver.open(
            binding,
            descriptor,
            InputExecutionContext(
                {binding.reference: ingestion_invocation(credentials=True)}
            ),
        )

    assert gateway.open_calls == 0


def test_gateway_owner_close_and_cancel_are_delegated_exactly_once() -> None:
    gateway = StubIngestionGateway(_COLUMNS)
    resolver = _resolver(gateway)
    binding = _binding()
    invocation = ingestion_invocation()
    descriptor = resolver.describe(
        binding,
        InputResolutionContext(values={binding.reference: invocation}),
    )

    lease = resolver.open(
        binding,
        descriptor,
        InputExecutionContext({binding.reference: invocation}),
    )
    lease.cancel()
    lease.close()
    lease.cancel()

    assert gateway.lifecycle_events == ["cancelled"]


def test_opened_receipt_drift_is_rejected_and_owner_is_cancelled() -> None:
    gateway = _ReceiptDriftGateway(_COLUMNS)
    resolver = _resolver(gateway)
    binding = _binding()
    invocation = ingestion_invocation()
    descriptor = resolver.describe(
        binding,
        InputResolutionContext(values={binding.reference: invocation}),
    )

    with pytest.raises(AlgorithmInputError, match="drifted"):
        resolver.open(
            binding,
            descriptor,
            InputExecutionContext({binding.reference: invocation}),
        )

    assert gateway.lifecycle_events == ["cancelled"]


@pytest.mark.parametrize(
    ("role", "expected_limit"),
    [("fit", 4), ("validation", None)],
)
def test_single_worker_joblib_limits_only_the_primary_input(
    role: str, expected_limit: int | None
) -> None:
    primary = replace(_binding(), name="fit")
    validation = replace(_binding(), name="validation", reference="tests.validation")
    roles = InputBindingSet((validation, primary), primary_role=primary.name)

    # Match Ray's chained limits: a later, higher limit cannot restore lost rows.
    class Source(StubRayDataset):
        def limit(self, count: int) -> StubRayDataset:
            return super().limit(
                min(self.row_limit, count) if self.row_limit is not None else count
            )

    values = ("a", "b", "c", "d", "e")
    source = Source({"x0": values, "x1": range(5), "label": range(5)})
    lease = ResolvedInputLease(
        handle=RayDataHandle(cast(Dataset, source)),
        provenance={},
        binding=roles.get(role),
    )
    plan = cast(
        ResolvedAlgorithmPlan,
        SimpleNamespace(
            runtime=SimpleNamespace(topology=RuntimeTopology.RAY_JOBLIB_ESTIMATOR),
            input_bindings=roles,
            primary_input_binding=roles.primary,
            distribution_spec=SimpleNamespace(
                policy=JoblibEstimatorPolicy(max_materialized_rows=3),
                supported_worker_range=SimpleNamespace(maximum=1),
            ),
            algorithm_config={"max_context_rows": 1},
        ),
    )
    binding = IngestionInputRuntimeAdapter().bind(lease, plan)
    try:
        prepared = prepare_ingestion_input(binding.payloads[0])
        try:
            view = prepared.views[role]
            assert isinstance(view, MaterializedTabularInputView)
            assert view.columns()["x0"] == values[:expected_limit]
        finally:
            prepared.close()
    finally:
        binding.close()
        lease.close()


def test_managed_materialization_fails_closed_above_row_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ingestion_bridge, "_MAX_MATERIALIZED_ROWS", 2)
    handle = RayDataHandle(StubRayDataset(_COLUMNS))

    with pytest.raises(AlgorithmInputError, match="row limit"):
        prepare_ingestion_input(WorkerInputPayload("train", _binding(), handle))


def test_managed_materialization_rejects_nested_column_values() -> None:
    handle = RayDataHandle(
        StubRayDataset(
            {
                "x0": ([1.0, 2.0],),
                "x1": (1.0,),
                "label": (1,),
            }
        )
    )

    with pytest.raises(AlgorithmInputError, match="one-dimensional scalar data"):
        prepare_ingestion_input(WorkerInputPayload("train", _binding(), handle))


def _map_reduce_plan(
    gateway: StubIngestionGateway,
    *,
    engine: Literal["ray"],
) -> tuple[
    IngestionInputResolver,
    AlgorithmRequest,
    ResolvedAlgorithmPlan,
    InputExecutionContext,
]:
    resolver = _resolver(gateway)
    registration = formal_registration()
    registration = replace(
        registration,
        implementation=replace(
            registration.implementation,
            worker_input_adapter_ref=QualifiedReference.parse(
                "tributo.integrations.algorithm_inputs.ingestion:"
                "prepare_ingestion_input"
            ),
        ),
    )
    registry = AlgorithmRegistrationRegistry()
    registry.register(registration)
    request = replace(
        request_for("external_function", AlgorithmOperation.FIT),
        input_binding=_binding(),
    )
    invocation = ingestion_invocation(
        engine=engine,
    )
    resolution_context = InputResolutionContext(
        values={request.input_binding.reference: invocation}
    )
    execution_context = InputExecutionContext(
        {request.input_binding.reference: invocation}
    )
    plan = AlgorithmPlanner(registry, {resolver.resolver_id: resolver}).plan(
        formal_request(request, workers=2),
        resolution_context,
    )
    return resolver, request, plan, execution_context


def test_map_reduce_ray_handle_shares_snapshot_with_map_workers() -> None:
    gateway = StubIngestionGateway(_COLUMNS)
    resolver, request, plan, execution_context = _map_reduce_plan(gateway, engine="ray")
    lease = resolver.open(
        request.input_binding,
        plan.input_descriptor,
        execution_context,
    )
    dataset = cast(RayDataHandle, lease.handle).dataset

    binding = IngestionInputRuntimeAdapter().bind(lease, plan)
    prepared_inputs = []
    try:
        assert dataset.split_calls == [(2, False)]
        assert dataset.index_split_calls == []
        assert [payload.partition_index for payload in binding.payloads] == [0, 1]
        assert all(payload.partition_count == 2 for payload in binding.payloads)
        prepared_inputs = [
            prepare_ingestion_input(payload) for payload in binding.payloads
        ]
        values = [
            value
            for prepared in prepared_inputs
            for value in cast(
                MaterializedTabularInputView,
                prepared.views["train"],
            ).columns()["x0"]
        ]
        assert values == list(_COLUMNS["x0"])
        assert len(values) == len(set(values))
    finally:
        for prepared in prepared_inputs:
            prepared.close()
        binding.close()
        lease.close()


def test_map_reduce_binding_counts_one_snapshot_before_dispatch() -> None:
    dataset = StubRayDataset(_COLUMNS)
    lease = ResolvedInputLease(
        handle=RayDataHandle(dataset),
        provenance={},
    )
    plan = cast(
        ResolvedAlgorithmPlan,
        SimpleNamespace(
            runtime=SimpleNamespace(
                topology=RuntimeTopology.RAY_MAP_REDUCE,
                worker_count=2,
            ),
            primary_input_binding=_binding(),
            distribution_spec=SimpleNamespace(distributed_min_workers=2),
        ),
    )

    runtime_binding = IngestionInputRuntimeAdapter().bind(lease, plan)
    try:
        assert dataset.count_calls == 1
        assert dataset.materialize_calls == 1
        assert dataset.split_calls == [(2, False)]
        assert [
            payload.expected_total_rows for payload in runtime_binding.payloads
        ] == [len(_COLUMNS["x0"]), len(_COLUMNS["x0"])]
    finally:
        runtime_binding.close()
        lease.close()


def test_joblib_row_limit_applies_only_to_declared_primary_role() -> None:
    primary = replace(_binding(), name="fit")
    validation = replace(_binding(), name="validation", reference="tests.validation")
    roles = InputBindingSet((validation, primary), primary_role=primary.name)
    plan = cast(
        ResolvedAlgorithmPlan,
        SimpleNamespace(
            runtime=SimpleNamespace(topology=RuntimeTopology.RAY_JOBLIB_ESTIMATOR),
            input_bindings=roles,
            primary_input_binding=roles.primary,
            algorithm_config={},
            distribution_spec=SimpleNamespace(
                policy=JoblibEstimatorPolicy(max_materialized_rows=2)
            ),
        ),
    )
    adapter = IngestionInputRuntimeAdapter()
    for binding, expected_limit in ((validation, None), (primary, 3)):
        dataset = StubRayDataset(_COLUMNS)
        lease = ResolvedInputLease(
            handle=RayDataHandle(cast(Dataset, dataset)), provenance={}, binding=binding
        )
        bound = adapter.bind(lease, plan)
        try:
            assert dataset.row_limit == expected_limit
        finally:
            bound.close()
            lease.close()


@pytest.mark.parametrize(
    "policy", [ResultPolicy.FIT_ONLY, ResultPolicy.BUNDLE_REQUIRED]
)
def test_ensemble_tune_binding_shares_one_bounded_ray_snapshot(
    policy: ResultPolicy,
) -> None:
    snapshot = StubRayDataset(_COLUMNS)

    class Source(StubRayDataset):
        snapshots = 0

        def materialize(self) -> StubRayDataset:
            self.snapshots += 1
            return snapshot

    source = Source(_COLUMNS)
    lease = ResolvedInputLease(handle=RayDataHandle(source), provenance={})
    plan = cast(
        ResolvedAlgorithmPlan,
        SimpleNamespace(
            runtime=SimpleNamespace(topology=RuntimeTopology.RAY_PARALLEL_ENSEMBLE),
            primary_input_binding=_binding(),
            distribution_spec=SimpleNamespace(result_policy=policy),
        ),
    )

    runtime_binding = IngestionInputRuntimeAdapter().bind(lease, plan)
    try:
        payload = runtime_binding.payloads[0]
        assert isinstance(payload, WorkerInputPayload)
        handle = cast(RayDataHandle, payload.value)
        if policy is ResultPolicy.BUNDLE_REQUIRED:
            assert handle.dataset is source
            assert source.snapshots == 0
            return
        assert handle.dataset is snapshot
        assert source.selected == ("x0", "x1", "label")
        assert source.row_limit == ingestion_bridge._MAX_MATERIALIZED_ROWS + 1
        for _ in range(2):
            prepared = prepare_ingestion_input(payload)
            try:
                view = cast(MaterializedTabularInputView, prepared.views["train"])
                assert view.row_count == len(_COLUMNS["label"])
            finally:
                prepared.close()
        assert source.snapshots == 1
    finally:
        runtime_binding.close()
        lease.close()


@pytest.mark.parametrize(
    "topology",
    [RuntimeTopology.RAY_MAP_REDUCE, RuntimeTopology.RAY_ITERATIVE_OPTIMIZATION],
)
@pytest.mark.parametrize("rows", [1, 65], ids=["insufficient", "repartition"])
def test_distributed_binding_checks_rows_before_dispatch(
    topology: RuntimeTopology, rows: int
) -> None:
    columns = {name: list(range(rows)) for name in _COLUMNS}

    class Snapshot(StubRayDataset):
        def split(self, count: int, *, equal: bool) -> tuple[StubRayDataset, ...]:
            assert (count, equal) == (2, False)
            return self._split_at([rows])

    snapshot = Snapshot(columns)

    class LazySource(StubRayDataset):
        def count(self) -> int:
            pytest.fail("shard preparation must count only the snapshot")

        def materialize(self) -> StubRayDataset:
            self.materialize_calls += 1
            return snapshot

    source = LazySource(columns)
    lease = ResolvedInputLease(
        handle=RayDataHandle(source),
        provenance={},
    )
    plan = cast(
        ResolvedAlgorithmPlan,
        SimpleNamespace(
            runtime=SimpleNamespace(
                topology=topology,
                worker_count=2,
            ),
            primary_input_binding=_binding(),
            distribution_spec=SimpleNamespace(distributed_min_workers=2),
        ),
    )

    try:
        adapter = IngestionInputRuntimeAdapter()
        if rows == 1:
            with pytest.raises(
                AlgorithmConfigurationError,
                match="train input has 1 rows for 2 workers",
            ):
                adapter.bind(lease, plan)
            assert snapshot.index_split_calls == []
            return
        binding = adapter.bind(lease, plan)
        try:
            assert source.materialize_calls == 1
            assert snapshot.index_split_calls == [[32]]
            assert [payload.expected_total_rows for payload in binding.payloads] == [
                65,
                65,
            ]
            handles = [
                cast(RayDataHandle, payload.value) for payload in binding.payloads
            ]
            first, second = [handle.dataset.columns["x0"] for handle in handles]
            assert (len(first), len(second)) == (32, 33)
            assert [*first, *second] == list(range(rows))
        finally:
            binding.close()
    finally:
        lease.close()


@pytest.mark.parametrize(
    ("workers", "minimum"),
    [
        pytest.param(1, 2, id="single-worker"),
        pytest.param(2, 3, id="empty-shard-allowed"),
    ],
)
def test_map_reduce_binding_streams_below_distributed_minimum(
    workers: int, minimum: int
) -> None:
    dataset = StubRayDataset({name: [values[0]] for name, values in _COLUMNS.items()})
    lease = ResolvedInputLease(handle=RayDataHandle(dataset), provenance={})
    plan = cast(
        ResolvedAlgorithmPlan,
        SimpleNamespace(
            runtime=SimpleNamespace(
                topology=RuntimeTopology.RAY_MAP_REDUCE,
                worker_count=workers,
            ),
            primary_input_binding=_binding(),
            distribution_spec=SimpleNamespace(distributed_min_workers=minimum),
        ),
    )

    try:
        binding = IngestionInputRuntimeAdapter().bind(lease, plan)
        try:
            assert len(binding.payloads) == workers
            assert dataset.count_calls == 1
            assert dataset.materialize_calls == 0
            assert dataset.streaming_split_calls == [(workers, False)]
            assert dataset.split_calls == []
            assert dataset.index_split_calls == []
            rows_per_worker = []
            for payload in binding.payloads:
                prepared = ingestion_bridge.prepare_ray_batch_input(
                    cast(WorkerInputPayload, payload)
                )
                try:
                    view = cast(TabularBatchInputView, prepared.views["train"])
                    rows_per_worker.append(
                        sum(len(batch["x0"]) for batch in view.iter_batches())
                    )
                finally:
                    prepared.close()
            assert sorted(rows_per_worker) == [0] * (workers - 1) + [1]
        finally:
            binding.close()
    finally:
        lease.close()
