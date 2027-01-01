"""Bridge the public ingestion Gateway to portable algorithm input ports."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    AlgorithmInputError,
    InputBinding,
    JoblibEstimatorPolicy,
    ResolvedAlgorithmPlan,
    ResolvedInputDescriptor,
    ResultPolicy,
    RuntimeTopology,
    canonical_digest,
)
from tributo.algorithms.api.errors import ContextLimitError
from tributo.algorithms.input.tabular import InMemoryTabularInputView
from tributo.algorithms.spi import (
    InputExecutionContext,
    InputResolutionContext,
    PreparedInput,
    ResolvedInputLease,
    RuntimeInputBinding,
    TabularBatchInputView,
    WorkerInputPayload,
    WorkerInputPayloadSet,
)
from tributo.data import (
    IngestionDescriptor,
    IngestionGateway,
    IngestionOpenResult,
    IngestionRequest,
    IngestionRuntimeContext,
    RayDataHandle,
)
from tributo.data.ingestion import (
    _diagnose_failure,
    _with_failure_diagnostic,
)
from tributo.exceptions import EngineNotAvailableError, JobConfigurationError
from tributo.util.annotations import DeveloperAPI, PublicAPI

if TYPE_CHECKING:
    from ray.data import Dataset

    from tributo.training.resource import ResourceBudget

INGESTION_RESOLVER_ID = "tributo.ingestion"
_BRIDGE_DESCRIPTOR_VERSION = 1
_REQUEST_KEY = re.compile(r"^[a-z][a-z0-9_.-]+$")
_SUPPORTED_HANDLE_KINDS = frozenset({"ray_data"})
_MAX_MATERIALIZED_ROWS = 1_000_000
_ADAPTER_MODULE = "tributo.integrations.algorithm_inputs.ingestion"
_GENERIC_ADAPTER_REF = f"{_ADAPTER_MODULE}:prepare_ingestion_input"
_RAY_BATCH_ADAPTER_REF = f"{_ADAPTER_MODULE}:prepare_ray_batch_input"
_RAY_TRAIN_ADAPTER_REF = f"{_ADAPTER_MODULE}:prepare_ray_train_input"
_HANDLE_ADAPTER_REFS = {
    "ray_data": f"{_ADAPTER_MODULE}:prepare_ray_data_input",
}
HandleKind = Literal["ray_data"]


def _input_failure(message: str, stage: str, cause: Exception) -> AlgorithmInputError:
    if isinstance(cause, EngineNotAvailableError):
        category = "engine_not_available"
    elif isinstance(cause, JobConfigurationError):
        category = "invalid_configuration"
    else:
        category = "input"
    return _with_failure_diagnostic(
        AlgorithmInputError(f"{message}: {type(cause).__name__}"),
        _diagnose_failure(cause, stage=stage, category=category),
    )


@PublicAPI(stability="alpha")
@dataclass(frozen=True)
class IngestionRequestRef:
    """Invocation-scoped identity for a trusted immutable ingestion request."""

    request_key: str
    resolver_id: str = INGESTION_RESOLVER_ID

    def __post_init__(self) -> None:
        if self.resolver_id != INGESTION_RESOLVER_ID:
            raise AlgorithmInputError(
                f"ingestion request refs require resolver {INGESTION_RESOLVER_ID!r}"
            )
        if (
            not isinstance(self.request_key, str)
            or _REQUEST_KEY.fullmatch(self.request_key) is None
        ):
            raise AlgorithmInputError(
                "ingestion request key must be a namespaced lower-case identifier"
            )


@PublicAPI(stability="alpha")
@dataclass(frozen=True)
class IngestionInputInvocation:
    """Trusted request body and optional runtime services for one invocation."""

    request: IngestionRequest = field(repr=False)
    runtime_context: IngestionRuntimeContext | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    handle_adapter_id: None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.request, IngestionRequest):
            raise AlgorithmInputError(
                "ingestion input invocation requires an IngestionRequest"
            )
        if self.runtime_context is not None and not isinstance(
            self.runtime_context, IngestionRuntimeContext
        ):
            raise AlgorithmInputError("ingestion runtime context has an invalid type")
        if self.handle_adapter_id is not None:
            raise AlgorithmInputError(
                "ingestion handle adapters are no longer supported"
            )


class _IngestionOpenResultDelegate:
    """Keep the complete Gateway result as the sole native lifecycle owner."""

    def __init__(self, result: IngestionOpenResult) -> None:
        self._result = result

    def close(self) -> None:
        self._result.close()

    def cancel(self) -> None:
        self._result.cancel()


@dataclass(frozen=True)
class _BudgetedInput:
    handle: RayDataHandle
    max_rows: int
    budget: ResourceBudget


@dataclass(frozen=True)
class _RayDataIteratorPayload:
    """One public Ray Data iterator assigned to exactly one Worker rank."""

    iterator: object = field(repr=False)


@PublicAPI(stability="alpha")
class IngestionInputResolver:
    """Resolve bounded algorithm inputs only through one IngestionGateway."""

    def __init__(
        self,
        gateway: IngestionGateway | None = None,
        *,
        accepted_handle_kinds: Sequence[HandleKind] = ("ray_data",),
    ) -> None:
        accepted = frozenset(accepted_handle_kinds)
        if not accepted or not accepted.issubset(_SUPPORTED_HANDLE_KINDS):
            raise AlgorithmInputError(
                "accepted ingestion handle kinds must be ray_data"
            )
        self._gateway = gateway or IngestionGateway()
        self._accepted_handle_kinds = accepted

    @property
    def resolver_id(self) -> str:
        """Return the production resolver identity used by InputBinding."""
        return INGESTION_RESOLVER_ID

    def describe(
        self,
        binding: InputBinding,
        context: InputResolutionContext,
    ) -> ResolvedInputDescriptor:
        """Map one side-effect-free Gateway descriptor into the Core plan."""
        invocation = self._lookup_invocation(binding, context.values)
        source_descriptor = self._describe_request(invocation.request)
        ingestion_descriptor = source_descriptor
        if ingestion_descriptor.handle_kind not in self._accepted_handle_kinds:
            raise AlgorithmInputError(
                "ingestion handle kind is incompatible with this algorithm runtime: "
                f"{ingestion_descriptor.handle_kind}"
            )
        deferred = tuple(
            dict.fromkeys(
                (*ingestion_descriptor.deferred_validations, "algorithm_role_columns")
            )
        )
        input_capabilities = {
            "materializable",
            *(
                capability.value
                for capability in ingestion_descriptor.available_capabilities
            ),
        }
        if ingestion_descriptor.handle_kind == "ray_data":
            input_capabilities.add("shardable")
        return ResolvedInputDescriptor(
            resolver_id=self.resolver_id,
            reference=binding.reference,
            descriptor_version=_BRIDGE_DESCRIPTOR_VERSION,
            binding_digest=canonical_digest(binding.descriptor_payload()),
            engine_id=ingestion_descriptor.engine_id,
            view_kind=ingestion_descriptor.handle_kind,
            input_capabilities=tuple(sorted(input_capabilities)),
            deferred_validations=deferred,
            resolver_payload={
                "bridge_descriptor_version": _BRIDGE_DESCRIPTOR_VERSION,
                "ingestion_descriptor": ingestion_descriptor.model_dump(mode="json"),
                "source_ingestion_descriptor": source_descriptor.model_dump(
                    mode="json"
                ),
                "handle_adapter_id": None,
            },
            compatible_worker_input_adapter_refs=tuple(
                sorted(
                    {
                        _GENERIC_ADAPTER_REF,
                        _HANDLE_ADAPTER_REFS[ingestion_descriptor.handle_kind],
                        *(
                            (_RAY_BATCH_ADAPTER_REF,)
                            if ingestion_descriptor.handle_kind == "ray_data"
                            else ()
                        ),
                        *(
                            (_RAY_TRAIN_ADAPTER_REF,)
                            if ingestion_descriptor.handle_kind == "ray_data"
                            else ()
                        ),
                    }
                )
            ),
        )

    def open(
        self,
        binding: InputBinding,
        descriptor: ResolvedInputDescriptor,
        context: InputExecutionContext,
    ) -> ResolvedInputLease:
        """Validate request drift before opening and retain the Gateway owner."""
        invocation = self._lookup_invocation(binding, context.values)
        expected = self.describe(
            binding,
            InputResolutionContext(values={binding.reference: invocation}),
        )
        if descriptor != expected:
            raise AlgorithmInputError(
                "ingestion request, binding, or descriptor drifted after planning"
            )

        result = self._open_request(invocation)
        try:
            self._validate_open_result(result, expected)
        except AlgorithmInputError as exc:
            try:
                result.cancel()
            except Exception as cleanup_exc:
                exc.add_note(
                    "invalid ingestion result cleanup also failed: "
                    f"{type(cleanup_exc).__name__}"
                )
            raise

        owner = _IngestionOpenResultDelegate(result)
        receipt = result.receipt.model_dump(mode="json")
        provenance: dict[str, object] = {
            "resolver_id": self.resolver_id,
            "reference": binding.reference,
            "binding_digest": expected.binding_digest,
            "engine_id": result.receipt.engine_id,
            "handle_kind": expected.view_kind,
            "request_digest": result.receipt.request_digest,
            "dataset_ref": result.receipt.dataset_ref,
            "receipt": receipt,
        }
        return ResolvedInputLease(
            handle=result.handle,
            binding=binding,
            provenance=provenance,
            close_callback=owner.close,
            cancel_callback=owner.cancel,
        )

    def _lookup_invocation(
        self,
        binding: InputBinding,
        values: Mapping[str, object],
    ) -> IngestionInputInvocation:
        if binding.resolver_id != self.resolver_id:
            raise AlgorithmInputError(
                f"IngestionInputResolver cannot resolve {binding.resolver_id!r}"
            )
        reference = IngestionRequestRef(binding.reference)
        value = values.get(reference.request_key)
        if not isinstance(value, IngestionInputInvocation):
            raise AlgorithmInputError(
                f"missing ingestion invocation for {reference.request_key!r}"
            )
        return value

    def _describe_request(self, request: IngestionRequest) -> IngestionDescriptor:
        try:
            descriptor = self._gateway.describe(request)
        except Exception as exc:
            raise _input_failure(
                "ingestion request description failed", "describe_input", exc
            ) from exc
        if not isinstance(descriptor, IngestionDescriptor):
            raise AlgorithmInputError("IngestionGateway returned an invalid descriptor")
        return descriptor

    def _open_request(
        self,
        invocation: IngestionInputInvocation,
    ) -> IngestionOpenResult:
        try:
            result = self._gateway.open(
                invocation.request,
                invocation.runtime_context,
            )
        except Exception as exc:
            raise _input_failure(
                "ingestion request open failed", "open_input", exc
            ) from exc
        if not isinstance(result, IngestionOpenResult):
            raise AlgorithmInputError(
                "IngestionGateway returned an invalid open result"
            )
        return result

    @staticmethod
    def _validate_open_result(
        result: IngestionOpenResult,
        descriptor: ResolvedInputDescriptor,
    ) -> None:
        ingestion_payload = descriptor.resolver_payload.get(
            "source_ingestion_descriptor",
            descriptor.resolver_payload.get("ingestion_descriptor"),
        )
        try:
            planned = IngestionDescriptor.model_validate(ingestion_payload)
        except Exception as exc:
            raise AlgorithmInputError(
                "planned ingestion descriptor payload is invalid"
            ) from exc
        handle_kind: HandleKind
        if isinstance(result.handle, RayDataHandle):
            handle_kind = "ray_data"
        else:
            raise AlgorithmInputError("Gateway returned an unsupported input handle")
        receipt = result.receipt
        if (
            receipt.request_digest != planned.request_digest
            or receipt.source_ref != planned.source_ref
            or receipt.dataset_ref != planned.dataset_ref
            or receipt.logical_plan_digest != planned.logical_plan_digest
            or receipt.engine_id != planned.engine_id
            or receipt.provider_id != planned.provider_id
            or receipt.connector_id != planned.connector_id
            or receipt.binding_id != planned.binding_id
            or receipt.scan_kind != planned.scan_kind
            or receipt.binding_distribution != planned.binding_distribution
            or receipt.binding_distribution_version
            != planned.binding_distribution_version
            or handle_kind != planned.handle_kind
        ):
            raise AlgorithmInputError(
                "opened ingestion result drifted from its planned descriptor"
            )


@PublicAPI(stability="alpha")
class IngestionInputRuntimeAdapter:
    """Pass a typed Gateway handle to an explicit Worker input adapter."""

    def bind(
        self,
        lease: ResolvedInputLease,
        plan: ResolvedAlgorithmPlan,
    ) -> RuntimeInputBinding:
        """Create a Worker payload without converting between ingestion engines."""
        if not isinstance(lease.handle, RayDataHandle):
            raise AlgorithmInputError(
                "ingestion runtime adapter requires a typed Gateway handle"
            )
        binding = lease.binding or plan.primary_input_binding
        if plan.runtime.topology is RuntimeTopology.RAY_TRAIN_TORCH:
            return RuntimeInputBinding(
                tuple(
                    WorkerInputPayload(
                        input_name=binding.name,
                        binding=binding,
                        value=lease.handle,
                        partition_index=rank,
                        partition_count=plan.runtime.worker_count,
                    )
                    for rank in range(plan.runtime.worker_count)
                )
            )
        if plan.runtime.topology in {
            RuntimeTopology.RAY_MAP_REDUCE,
            RuntimeTopology.RAY_ITERATIVE_OPTIMIZATION,
        }:
            from tributo.integrations.algorithm_runtimes.ray_data_config import (
                require_shard_rows,
                split_dataset_rows,
            )

            try:
                workers = plan.runtime.worker_count
                is_map_reduce = plan.runtime.topology is RuntimeTopology.RAY_MAP_REDUCE
                requires_nonempty_shards = workers > 1
                if is_map_reduce:
                    distribution = plan.distribution_spec
                    requires_nonempty_shards = (
                        distribution is not None
                        and workers >= distribution.distributed_min_workers
                    )
                partitions: tuple[RayDataHandle | _RayDataIteratorPayload, ...]
                source = lease.handle.dataset
                if is_map_reduce and not requires_nonempty_shards:
                    # These requests can consume empty shards using MapReduce's
                    # original streaming input and row-count contract.
                    expected_total_rows = source.count()
                    if expected_total_rows is not None and (
                        type(expected_total_rows) is not int or expected_total_rows < 0
                    ):
                        raise AlgorithmInputError(
                            "Ray Data returned an invalid row count"
                        )
                    partitions = tuple(
                        _RayDataIteratorPayload(iterator)
                        for iterator in source.streaming_split(workers, equal=False)
                    )
                else:
                    # Count the snapshot rather than executing the source twice.
                    snapshot = source.select_columns(
                        list(_required_columns(binding))
                    ).materialize()
                    expected_total_rows = snapshot.count()
                    if type(expected_total_rows) is not int or expected_total_rows < 0:
                        raise AlgorithmInputError(
                            "Ray Data returned an invalid row count"
                        )
                    if requires_nonempty_shards:
                        require_shard_rows(binding.name, expected_total_rows, workers)
                    shards = snapshot.split(workers, equal=False)
                    if requires_nonempty_shards and any(
                        shard.count() == 0 for shard in shards
                    ):
                        shards = split_dataset_rows(
                            snapshot, expected_total_rows, workers
                        )
                    partitions = tuple(RayDataHandle(dataset=shard) for shard in shards)
            except AlgorithmConfigurationError:
                raise
            except Exception as exc:
                raise _input_failure(
                    "Ray Data input sharding failed", "shard_input", exc
                ) from exc
            payloads = tuple(
                WorkerInputPayload(
                    input_name=binding.name,
                    binding=binding,
                    value=partition,
                    partition_index=rank,
                    partition_count=plan.runtime.worker_count,
                    expected_total_rows=expected_total_rows,
                )
                for rank, partition in enumerate(partitions)
            )
            return RuntimeInputBinding(payloads)
        handle = lease.handle
        distribution = plan.distribution_spec
        if (
            plan.runtime.topology is RuntimeTopology.RAY_JOBLIB_ESTIMATOR
            and distribution is not None
            and isinstance(distribution.policy, JoblibEstimatorPolicy)
            and binding.name == plan.primary_input_binding.name
        ):
            limit = min(
                distribution.policy.max_materialized_rows, _MAX_MATERIALIZED_ROWS
            )
            budget_config = plan.algorithm_config.get("materialization_budget")
            if budget_config is not None:
                from tributo.training.resource import ResourceBudget

                budget = ResourceBudget.model_validate(budget_config)
                limit = min(limit, budget.max_input_rows_per_worker or limit)
                return RuntimeInputBinding(
                    WorkerInputPayload(
                        input_name=binding.name,
                        binding=binding,
                        value=_BudgetedInput(handle, limit, budget),
                    )
                )
            # Retain a sentinel row for the runtime's error, before collecting columns.
            if limit < _MAX_MATERIALIZED_ROWS:
                handle = RayDataHandle(dataset=handle.dataset.limit(limit + 1))
        if (
            plan.runtime.topology is RuntimeTopology.RAY_PARALLEL_ENSEMBLE
            and distribution is not None
            and distribution.result_policy is ResultPolicy.FIT_ONLY
        ):
            # Training and scoring both consume this bounded Ray Data snapshot.
            try:
                handle = RayDataHandle(
                    _bounded_ray_dataset(handle, binding).materialize()
                )
            except Exception as exc:
                raise _input_failure(
                    "Ray Data input snapshot failed", "prepare_input", exc
                ) from exc
        return RuntimeInputBinding(
            WorkerInputPayload(
                input_name=binding.name,
                binding=binding,
                value=handle,
            )
        )


def _required_columns(binding: InputBinding) -> tuple[str, ...]:
    return (
        binding.feature_names
        + ((binding.label_name,) if binding.label_name is not None else ())
        + (
            (binding.sample_weight_name,)
            if binding.sample_weight_name is not None
            else ()
        )
    )


def _prepare_role_payloads(
    payload: WorkerInputPayloadSet,
    adapter: Callable[[WorkerInputPayload], PreparedInput],
) -> PreparedInput:
    prepared: list[PreparedInput] = []
    try:
        for role_payload in payload.payloads:
            prepared.append(adapter(role_payload))
    except Exception:
        for item in reversed(prepared):
            item.close()
        raise
    views = {name: view for item in prepared for name, view in item.views.items()}

    def close_all() -> None:
        for item in reversed(prepared):
            item.close()

    return PreparedInput(views, close_callback=close_all)


def _column_values(value: object, *, column: str) -> tuple[object, ...]:
    converted = value.tolist() if hasattr(value, "tolist") else value
    if not isinstance(converted, (list, tuple)):
        raise AlgorithmInputError(
            f"input column {column!r} did not produce a bounded sequence"
        )
    values = tuple(cast(Sequence[object], converted))
    if any(isinstance(item, (Mapping, list, tuple)) for item in values):
        raise AlgorithmInputError(
            f"input column {column!r} must be one-dimensional scalar data"
        )
    return values


def _prepared_view(
    payload: WorkerInputPayload,
    columns: Mapping[str, Sequence[object]],
) -> PreparedInput:
    view = InMemoryTabularInputView(
        _columns={name: tuple(values) for name, values in columns.items()},
        feature_names=payload.binding.feature_names,
        label_name=payload.binding.label_name,
    )
    return PreparedInput({payload.input_name: view})


class _RayTabularBatchInputView:
    """Keep one Ray Data shard streaming for bounded-state algorithms."""

    def __init__(self, payload: WorkerInputPayload, batches: Any) -> None:
        self.feature_names = payload.binding.feature_names
        self.label_name = payload.binding.label_name
        self._required = _required_columns(payload.binding)
        self._batches = batches

    def iter_batches(self) -> Any:
        """Yield validated NumPy-format batches from this Worker shard."""
        try:
            for batch in self._batches.iter_batches(
                batch_format="numpy",
                prefetch_batches=0,
            ):
                if not isinstance(batch, Mapping):
                    raise AlgorithmInputError("Ray Data yielded a non-columnar batch")
                missing = [name for name in self._required if name not in batch]
                if missing:
                    raise AlgorithmInputError(
                        f"Ray Data input is missing required column(s): {missing}"
                    )
                yield {name: batch[name] for name in self._required}
        except AlgorithmInputError:
            raise
        except Exception as exc:
            raise _input_failure(
                "Ray Data batch iteration failed", "iterate_input", exc
            ) from exc


@DeveloperAPI
def prepare_ray_batch_input(
    payload: WorkerInputPayload | WorkerInputPayloadSet,
) -> PreparedInput:
    """Expose one Ray Dataset shard as a streaming batch view."""
    if isinstance(payload, WorkerInputPayloadSet):
        return _prepare_role_payloads(payload, prepare_ray_batch_input)
    batches: Any
    if isinstance(payload.value, RayDataHandle):
        batches = payload.value.dataset.select_columns(
            list(_required_columns(payload.binding))
        )
    elif isinstance(payload.value, _RayDataIteratorPayload):
        batches = payload.value.iterator
    else:
        raise AlgorithmInputError(
            "Ray batch adapter requires RayDataHandle or a planned Ray Data shard"
        )
    view: TabularBatchInputView = _RayTabularBatchInputView(payload, batches)
    return PreparedInput({payload.input_name: view})


@DeveloperAPI
def prepare_ray_train_input(
    payload: WorkerInputPayload | WorkerInputPayloadSet,
) -> PreparedInput:
    """Expose one canonical Ray Dataset for framework-owned worker sharding."""
    if isinstance(payload, WorkerInputPayloadSet):
        return _prepare_role_payloads(payload, prepare_ray_train_input)
    if not isinstance(payload.value, RayDataHandle):
        raise AlgorithmInputError(
            "Ray Train input adapter requires an unsplit RayDataHandle"
        )
    required = list(_required_columns(payload.binding))
    dataset = payload.value.dataset.select_columns(required)
    return PreparedInput({payload.input_name: dataset})


def _enforce_materialized_row_limit(
    columns: Mapping[str, Sequence[object]],
) -> None:
    row_count = len(next(iter(columns.values()), ()))
    if row_count > _MAX_MATERIALIZED_ROWS:
        raise AlgorithmInputError(
            "managed algorithm input exceeds the materialization row limit: "
            f"{_MAX_MATERIALIZED_ROWS}"
        )


def _bounded_ray_dataset(handle: RayDataHandle, binding: InputBinding) -> Dataset:
    return handle.dataset.select_columns(list(_required_columns(binding))).limit(
        _MAX_MATERIALIZED_ROWS + 1
    )


def _prepare_budgeted_input(
    payload: WorkerInputPayload, source: _BudgetedInput
) -> PreparedInput:
    import pyarrow as pa

    from tributo.training.resource import BoundedCollector

    names = _required_columns(payload.binding)
    dataset = source.handle.dataset.select_columns(list(names)).limit(
        source.max_rows + 1
    )
    collector = BoundedCollector(
        source.budget,
        algorithm="joblib",
        split=payload.input_name,
        max_rows=source.max_rows,
    )
    columns: dict[str, list[object]] = {name: [] for name in names}
    for batch in dataset.iter_batches(
        batch_format="pyarrow", batch_size=512, prefetch_batches=0
    ):
        if not isinstance(batch, pa.Table):
            raise AlgorithmInputError("Expected an Arrow table for budgeted input")
        if collector.rows_seen + batch.num_rows > source.max_rows:
            raise ContextLimitError("rows", source.max_rows)
        collector.add(batch)
        for name in names:
            columns[name].extend(_column_values(batch[name].to_pylist(), column=name))
    return _prepared_view(payload, columns)


@DeveloperAPI
def prepare_ray_data_input(
    payload: WorkerInputPayload | WorkerInputPayloadSet,
) -> PreparedInput:
    """Materialize required columns from a Ray Dataset inside the Worker."""
    if isinstance(payload, WorkerInputPayloadSet):
        return _prepare_role_payloads(payload, prepare_ray_data_input)
    if isinstance(payload.value, _BudgetedInput):
        return _prepare_budgeted_input(payload, payload.value)
    batches: Any
    if isinstance(payload.value, RayDataHandle):
        batches = _bounded_ray_dataset(payload.value, payload.binding)
    elif isinstance(payload.value, _RayDataIteratorPayload):
        batches = payload.value.iterator
    else:
        raise AlgorithmInputError(
            "Ray input adapter requires RayDataHandle or a planned Ray Data shard"
        )
    required = _required_columns(payload.binding)
    materialized: dict[str, list[object]] = {name: [] for name in required}
    try:
        for batch in batches.iter_batches(batch_format="numpy"):
            if not isinstance(batch, Mapping):
                raise AlgorithmInputError("Ray Data yielded a non-columnar batch")
            for name in required:
                if name not in batch:
                    raise AlgorithmInputError(
                        f"Ray Data input is missing required column {name!r}"
                    )
                materialized[name].extend(_column_values(batch[name], column=name))
    except AlgorithmInputError:
        raise
    except Exception as exc:
        raise _input_failure(
            "Ray Data input preparation failed", "prepare_input", exc
        ) from exc
    _enforce_materialized_row_limit(materialized)
    return _prepared_view(payload, materialized)


@DeveloperAPI
def prepare_ingestion_input(
    payload: WorkerInputPayload | WorkerInputPayloadSet,
) -> PreparedInput:
    """Dispatch by typed handle without an implicit engine conversion."""
    if isinstance(payload, WorkerInputPayloadSet):
        return _prepare_role_payloads(payload, prepare_ingestion_input)
    if isinstance(
        payload.value, (RayDataHandle, _RayDataIteratorPayload, _BudgetedInput)
    ):
        return prepare_ray_data_input(payload)
    raise AlgorithmInputError("unsupported typed ingestion handle")


__all__ = [
    "IngestionInputInvocation",
    "IngestionInputResolver",
    "IngestionInputRuntimeAdapter",
    "IngestionRequestRef",
    "prepare_ingestion_input",
    "prepare_ray_batch_input",
    "prepare_ray_data_input",
    "prepare_ray_train_input",
]
