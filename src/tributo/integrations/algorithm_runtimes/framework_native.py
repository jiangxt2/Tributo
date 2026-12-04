"""Runtime Adapter for framework-owned distributed training implementations."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, cast

import ray

from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    AlgorithmDependencyError,
    AlgorithmExecutionError,
    AlgorithmExecutionResult,
    DistributionStrategy,
    FrameworkNativePolicy,
    QualifiedReference,
    ResolvedAlgorithmPlan,
    ResultPolicy,
    StateCoordination,
    StateCoordinationEvidence,
    WorkerExecutionEvidence,
    WorkerExecutionResult,
    WorkerResources,
)
from tributo.algorithms.api.models import (
    FORMAL_DISTRIBUTED_STRATEGY_CONTRACTS,
    InputCoverageContract,
)
from tributo.algorithms.core.worker import (
    _actual_environment_versions,
    _load_reference,
    _validate_module_digest,
)
from tributo.algorithms.spi import (
    FrameworkNativeAlgorithm,
    PreparedInput,
    RuntimeExecutionEnvelope,
)
from tributo.exceptions import BundleExportError
from tributo.integrations.algorithm_runtimes.portable_metrics import (
    portable_fit_only_metrics,
)
from tributo.util.annotations import DeveloperAPI

FRAMEWORK_NATIVE_RUNTIME_ID = FORMAL_DISTRIBUTED_STRATEGY_CONTRACTS[
    DistributionStrategy.FRAMEWORK_NATIVE
].runtime_id

if TYPE_CHECKING:
    from tributo.integrations.algorithm_runtimes.input_preparation import (
        PreparedInputReporting,
    )


def _bundle_export_failure_message(error: BundleExportError) -> str:
    """Keep required Bundle node failures visible across a Ray Job boundary."""
    execution = error.execution_result
    if execution is None:
        return "framework-native Bundle export failed without an execution result"
    failures: list[dict[str, object]] = []
    for node in getattr(execution, "node_results", ()):
        status = getattr(node, "status", None)
        if status == "succeeded":
            continue
        failure = getattr(node, "failure", None)
        failures.append(
            {
                "node_id": getattr(node, "node_id", None),
                "status": status,
                "exporter_id": getattr(node, "exporter_id", None),
                "code": getattr(failure, "code", None),
                "category": getattr(failure, "category", None),
                "message": str(getattr(failure, "message", ""))[:4096],
            }
        )
    return "framework-native Bundle export failed: " + json.dumps(
        failures, sort_keys=True, separators=(",", ":")
    )


def _framework_execution_result(
    *,
    algorithm: FrameworkNativeAlgorithm,
    result: object,
    plan: ResolvedAlgorithmPlan,
    run_id: str,
) -> AlgorithmExecutionResult:
    """Apply result delivery only after framework evidence has been validated."""
    distribution = plan.distribution_spec
    if distribution is not None and distribution.result_policy is ResultPolicy.FIT_ONLY:
        raw_metrics = getattr(result, "metrics", {})
        if not isinstance(raw_metrics, Mapping):
            raise AlgorithmExecutionError(
                "framework-native FIT_ONLY result metrics must be a mapping"
            )
        return AlgorithmExecutionResult(
            status="succeeded",
            metrics=portable_fit_only_metrics(raw_metrics),
        )
    checkpoint = algorithm.checkpoint_source(result)
    exporter_ref = plan.implementation.exporter_ref
    if exporter_ref is None:
        raise AlgorithmConfigurationError(
            "framework-native bundle_required fit requires an exporter"
        )
    exporter = _load_reference(exporter_ref)
    if not callable(exporter):
        raise AlgorithmConfigurationError("framework-native exporter is not callable")
    execution = exporter(
        result=result,
        checkpoint=checkpoint,
        plan=plan,
        run_id=run_id,
    )
    if not isinstance(execution, AlgorithmExecutionResult):
        raise AlgorithmExecutionError(
            "framework-native exporter must return AlgorithmExecutionResult"
        )
    if not execution.outputs.get("bundle_uri"):
        raise AlgorithmExecutionError(
            "framework-native fit completed without the required Bundle publication"
        )
    return execution


def _framework_input_coverage_snapshot(
    *,
    plan: ResolvedAlgorithmPlan,
    prepared_views: Mapping[str, object],
    datasets: Mapping[str, object],
    policy: FrameworkNativePolicy,
    count_source: bool = True,
    empty_training_input_error: Callable[[], AlgorithmConfigurationError] = (
        FrameworkNativeAlgorithm._empty_training_input_error
    ),
) -> tuple[int | None, dict[str, str], dict[str, int]]:
    """Validate trainer input roles and count each routed Dataset once."""
    if any(not isinstance(role, str) or not role for role in datasets):
        raise AlgorithmConfigurationError(
            "framework-native trainer Dataset roles must be non-empty strings"
        )
    binding_roles = {binding.name for binding in plan.input_bindings.bindings}
    dataset_roles = set(datasets)
    prepared_roles = set(prepared_views)
    routes = {route.role: route for route in policy.input_routes}

    if not routes:
        if dataset_roles != {"train"}:
            raise AlgorithmConfigurationError(
                "framework-native multi-role trainer inputs require declared input_routes"
            )
        if not count_source:
            return None, {}, {}
        training_dataset = datasets["train"]
        count_training_rows = getattr(training_dataset, "count", None)
        if not callable(count_training_rows):
            raise AlgorithmConfigurationError(
                "framework-native fit requires a named 'train' Ray Dataset"
            )
        expected_training_rows = count_training_rows()
        if (
            not isinstance(expected_training_rows, int)
            or isinstance(expected_training_rows, bool)
            or expected_training_rows < 0
        ):
            raise AlgorithmExecutionError(
                "framework-native train Dataset returned an invalid row count"
            )
        if expected_training_rows < 1:
            raise empty_training_input_error()
        return expected_training_rows, {}, {}

    unbound_required_routes = {
        route.role
        for route in policy.input_routes
        if route.required and route.role not in binding_roles
    }
    if unbound_required_routes:
        raise AlgorithmConfigurationError(
            "framework-native input_routes reference unbound role(s): "
            f"{sorted(unbound_required_routes)}"
        )
    if "train" not in dataset_roles:
        raise AlgorithmConfigurationError(
            "framework-native fit requires a named 'train' Ray Dataset"
        )
    undeclared = dataset_roles - set(routes)
    if undeclared:
        raise AlgorithmConfigurationError(
            "framework-native trainer Dataset role(s) lack input_routes: "
            f"{sorted(undeclared)}"
        )
    unbound = dataset_roles - binding_roles
    if unbound:
        raise AlgorithmConfigurationError(
            "framework-native trainer Dataset role(s) lack input bindings: "
            f"{sorted(unbound)}"
        )
    absent_required = sorted(
        route.role
        for route in policy.input_routes
        if route.required
        and (route.role not in dataset_roles or route.role not in prepared_roles)
    )
    if absent_required:
        raise AlgorithmConfigurationError(
            f"framework-native required input role(s) are missing: {absent_required}"
        )
    missing_prepared = dataset_roles - prepared_roles
    if missing_prepared:
        raise AlgorithmConfigurationError(
            "framework-native trainer Dataset role(s) lack prepared input views: "
            f"{sorted(missing_prepared)}"
        )

    role_modes = {role: routes[role].mode for role in sorted(dataset_roles)}
    if not count_source:
        return None, role_modes, {}
    role_datasets = {role: datasets[role] for role in sorted(dataset_roles)}

    def count_dataset(role: str, dataset: object) -> tuple[str, int]:
        count_method = getattr(dataset, "count", None)
        if not callable(count_method):
            raise AlgorithmConfigurationError(
                f"framework-native input role {role!r} must be a Ray Dataset"
            )
        rows = count_method()
        if not isinstance(rows, int) or isinstance(rows, bool) or rows < 0:
            raise AlgorithmExecutionError(
                f"framework-native input role {role!r} returned an invalid row count"
            )
        return role, rows

    with ThreadPoolExecutor(max_workers=min(4, len(role_datasets))) as executor:
        futures = [
            executor.submit(count_dataset, role, dataset)
            for role, dataset in role_datasets.items()
        ]
        expected_role_rows = dict(future.result() for future in futures)
    expected_training_rows = expected_role_rows["train"]
    if expected_training_rows < 1:
        raise empty_training_input_error()
    return expected_training_rows, role_modes, expected_role_rows


def _prepared_input_counts(
    evidence: Mapping[str, Any], roles: set[str]
) -> dict[str, int]:
    """Check counts from the completed preparation phase, before fit coverage."""
    counts = evidence.get("prepared_input_rows")
    if (
        not isinstance(counts, Mapping)
        or set(counts) != roles
        or any(type(rows) is not int or rows < 1 for rows in counts.values())
    ):
        raise AlgorithmExecutionError(
            "framework-native trainer did not report exact prepared input counts"
        )
    return dict(counts)


def _validated_framework_evidence(
    evidence: Mapping[str, Any],
    *,
    worker_count: int,
    resources_per_worker: WorkerResources,
    expected_training_rows: int,
    input_role_modes: Mapping[str, str] | None = None,
    expected_input_role_rows: Mapping[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate observed framework facts before any Bundle is published."""
    raw_workers = evidence.get("workers")
    raw_state = evidence.get("state")
    if not isinstance(raw_workers, (list, tuple)) or not isinstance(raw_state, Mapping):
        raise AlgorithmExecutionError(
            "framework-native evidence is missing workers or state"
        )
    if len(raw_workers) != worker_count:
        raise AlgorithmExecutionError(
            "framework-native evidence did not report every requested worker"
        )
    workers: list[WorkerExecutionEvidence] = []
    try:
        for value in raw_workers:
            if not isinstance(value, Mapping):
                raise TypeError("worker evidence must be a mapping")
            workers.append(WorkerExecutionEvidence.from_dict(value))
        state = StateCoordinationEvidence.from_dict(raw_state)
    except (AlgorithmConfigurationError, KeyError, TypeError, ValueError) as exc:
        raise AlgorithmExecutionError(
            "framework-native execution evidence is malformed"
        ) from exc
    if (
        {worker.rank for worker in workers} != set(range(worker_count))
        or any(worker.world_size != worker_count for worker in workers)
        or len({worker.worker_id for worker in workers}) != worker_count
    ):
        raise AlgorithmExecutionError(
            "framework-native evidence does not prove unique workers and shards"
        )
    if any(
        worker.resources.num_cpus < resources_per_worker.num_cpus
        or worker.resources.num_gpus < resources_per_worker.num_gpus
        or (
            resources_per_worker.memory_bytes is not None
            and (
                worker.resources.memory_bytes is None
                or worker.resources.memory_bytes < resources_per_worker.memory_bytes
            )
        )
        or any(
            worker.resources.custom.get(name, 0.0) < amount
            for name, amount in resources_per_worker.custom.items()
        )
        or not worker.rows_processed
        for worker in workers
    ):
        raise AlgorithmExecutionError(
            "framework-native evidence does not satisfy requested resources and input"
        )
    InputCoverageContract().validate(
        (worker.to_dict() for worker in workers),
        expected_rows=expected_training_rows,
        role_modes=input_role_modes,
        expected_role_rows=expected_input_role_rows,
    )
    if (
        state.coordination is not StateCoordination.FRAMEWORK_NATIVE
        or not state.synchronized
        or not state.bounded
        or state.global_model_digest is None
        or {worker.model_state_digest for worker in workers}
        != {state.global_model_digest}
    ):
        raise AlgorithmExecutionError(
            "framework-native evidence does not prove one synchronized model state"
        )
    if evidence.get("input_complete") is not True:
        raise AlgorithmExecutionError(
            "framework-native evidence does not prove complete input coverage"
        )
    return (
        [worker.to_dict() for worker in sorted(workers, key=lambda item: item.rank)],
        {
            "coordination": state.coordination.value,
            "synchronized": state.synchronized,
            "bounded": state.bounded,
            "global_model_digest": state.global_model_digest,
            "details": dict(state.details),
        },
    )


def _validated_staged_framework_evidence(
    evidence: Mapping[str, Any],
    *,
    component_stages: tuple[str, ...],
    worker_count: int,
    resources_per_worker: WorkerResources,
    expected_training_rows: int,
    input_role_modes: Mapping[str, str] | None = None,
    expected_input_role_rows: Mapping[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate a bounded, explicitly declared sequence of framework fits."""
    raw_stages = evidence.get("stages")
    if not isinstance(raw_stages, Mapping):
        raise AlgorithmExecutionError(
            "staged framework evidence requires a stages mapping"
        )
    if set(raw_stages) != set(component_stages):
        raise AlgorithmExecutionError(
            "staged framework evidence does not match declared component stages"
        )
    composition_digest = evidence.get("composition_digest")
    if (
        not isinstance(composition_digest, str)
        or len(composition_digest) != 64
        or any(character not in "0123456789abcdef" for character in composition_digest)
    ):
        raise AlgorithmExecutionError(
            "staged framework evidence requires a canonical composition digest"
        )
    validated: dict[str, tuple[list[dict[str, Any]], dict[str, Any], int]] = {}
    for stage in component_stages:
        payload = raw_stages[stage]
        if not isinstance(payload, Mapping):
            raise AlgorithmExecutionError(
                f"framework stage {stage!r} evidence must be a mapping"
            )
        cross_fit_folds = payload.get("cross_fit_folds")
        if isinstance(cross_fit_folds, list):
            if len(cross_fit_folds) < 2:
                raise AlgorithmExecutionError(
                    f"framework stage {stage!r} requires at least two cross-fit folds"
                )
            fold_records: list[
                tuple[list[dict[str, Any]], dict[str, Any], int, int]
            ] = []
            heldout_total = 0
            for fold in cross_fit_folds:
                if not isinstance(fold, Mapping):
                    raise AlgorithmExecutionError(
                        f"framework stage {stage!r} cross-fit fold is malformed"
                    )
                fold_rows = fold.get("expected_training_rows")
                heldout_rows = fold.get("heldout_rows")
                if (
                    not isinstance(fold_rows, int)
                    or isinstance(fold_rows, bool)
                    or fold_rows < 1
                    or not isinstance(heldout_rows, int)
                    or isinstance(heldout_rows, bool)
                    or heldout_rows < 1
                ):
                    raise AlgorithmExecutionError(
                        f"framework stage {stage!r} cross-fit coverage is malformed"
                    )
                fold_workers, fold_state = _validated_framework_evidence(
                    fold,
                    worker_count=worker_count,
                    resources_per_worker=resources_per_worker,
                    expected_training_rows=fold_rows,
                    input_role_modes=input_role_modes,
                    expected_input_role_rows={
                        **(expected_input_role_rows or {}),
                        **(
                            {"train": fold_rows}
                            if "train" in (input_role_modes or {})
                            else {}
                        ),
                    },
                )
                fold_records.append((fold_workers, fold_state, fold_rows, heldout_rows))
                heldout_total += heldout_rows
            if heldout_total != expected_training_rows:
                raise AlgorithmExecutionError(
                    f"framework stage {stage!r} cross-fit heldout coverage does not "
                    "partition the input"
                )
            rank_rows = [0] * worker_count
            rank_input_rows: list[dict[str, int]] = [{} for _ in range(worker_count)]
            for workers, _, _, _ in fold_records:
                for worker in workers:
                    rank = int(worker["rank"])
                    rank_rows[rank] += int(worker["rows_processed"])
                    input_rows = worker.get("input_rows", {})
                    if isinstance(input_rows, Mapping):
                        for role, rows in input_rows.items():
                            rank_input_rows[rank][role] = rank_input_rows[rank].get(
                                role, 0
                            ) + int(rows)
            digest = hashlib.sha256(
                json.dumps(
                    [state["global_model_digest"] for _, state, _, _ in fold_records],
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            workers = [dict(worker) for worker in fold_records[0][0]]
            for worker in workers:
                rank = int(worker["rank"])
                worker["rows_processed"] = rank_rows[rank]
                worker["input_rows"] = rank_input_rows[rank]
                worker["model_state_digest"] = digest
            validated[stage] = (
                workers,
                {
                    "coordination": StateCoordination.FRAMEWORK_NATIVE.value,
                    "synchronized": True,
                    "bounded": True,
                    "global_model_digest": digest,
                    "details": {
                        "framework": "staged_cross_fit",
                        "cross_fit_folds": len(fold_records),
                        "input_rows_scope": "cumulative_across_folds",
                        "heldout_rows": heldout_total,
                        "training_rows_per_fold": json.dumps(
                            [item[2] for item in fold_records], separators=(",", ":")
                        ),
                    },
                },
                expected_training_rows,
            )
            continue
        stage_rows = payload.get("expected_training_rows")
        if (
            not isinstance(stage_rows, int)
            or isinstance(stage_rows, bool)
            or stage_rows < 1
            or stage_rows > expected_training_rows
        ):
            raise AlgorithmExecutionError(
                f"framework stage {stage!r} has invalid expected training rows"
            )
        workers, state = _validated_framework_evidence(
            payload,
            worker_count=worker_count,
            resources_per_worker=resources_per_worker,
            expected_training_rows=stage_rows,
            input_role_modes=input_role_modes,
            expected_input_role_rows={
                **(expected_input_role_rows or {}),
                **(
                    {"train": stage_rows} if "train" in (input_role_modes or {}) else {}
                ),
            },
        )
        validated[stage] = (workers, state, stage_rows)

    full_coverage_stages = [
        stage
        for stage, (_, _, rows) in validated.items()
        if rows == expected_training_rows
    ]
    if not full_coverage_stages:
        raise AlgorithmExecutionError(
            "staged framework evidence has no full-input anchor stage"
        )
    anchor = max(
        full_coverage_stages,
        key=lambda stage: (
            len({item["node_id"] for item in validated[stage][0]}),
            stage,
        ),
    )
    digest_payload = {
        "composition_digest": composition_digest,
        "stages": {
            stage: {
                "digest": validated[stage][1]["global_model_digest"],
                "rows": validated[stage][2],
            }
            for stage in component_stages
        },
    }
    composite_digest = hashlib.sha256(
        json.dumps(
            digest_payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    details: dict[str, str | int | float | bool | None] = {
        "framework": "staged_composite",
        "component_stage_count": len(component_stages),
        "component_stages": ",".join(component_stages),
        "anchor_stage": anchor,
        "composition_digest": composition_digest,
    }
    for stage in component_stages:
        details[f"stage.{stage}.digest"] = str(
            validated[stage][1]["global_model_digest"]
        )
        details[f"stage.{stage}.rows"] = validated[stage][2]
        details[f"stage.{stage}.workers"] = len(validated[stage][0])
        details[f"stage.{stage}.nodes"] = len(
            {item["node_id"] for item in validated[stage][0]}
        )
        stage_details = validated[stage][1].get("details")
        if isinstance(stage_details, Mapping):
            input_rows_scope = stage_details.get("input_rows_scope")
            if isinstance(input_rows_scope, str):
                details[f"stage.{stage}.input_rows_scope"] = input_rows_scope
    return validated[anchor][0], {
        "coordination": StateCoordination.FRAMEWORK_NATIVE.value,
        "synchronized": True,
        "bounded": True,
        "global_model_digest": composite_digest,
        "details": details,
    }


def _algorithm(envelope: RuntimeExecutionEnvelope) -> FrameworkNativeAlgorithm:
    plan = envelope.plan
    spec = plan.distribution_spec
    if spec is None or spec.strategy is not DistributionStrategy.FRAMEWORK_NATIVE:
        raise AlgorithmConfigurationError(
            "framework runtime requires a framework_native DistributionSpec"
        )
    _validate_module_digest(
        plan.implementation.implementation_ref,
        plan.implementation.code_digest,
    )
    implementation = _load_reference(plan.implementation.implementation_ref)
    factory = _load_reference(plan.implementation.executable_factory_ref)
    if not callable(factory):
        raise AlgorithmConfigurationError(
            "framework-native executable factory is not callable"
        )
    value = factory(
        plan=plan,
        implementation=implementation,
        artifacts=envelope.artifacts,
    )
    if not isinstance(value, FrameworkNativeAlgorithm):
        raise AlgorithmConfigurationError(
            "framework-native factory must return FrameworkNativeAlgorithm"
        )
    if not isinstance(spec.policy, FrameworkNativePolicy):
        raise AlgorithmConfigurationError(
            "framework-native DistributionSpec requires FrameworkNativePolicy"
        )
    declared_collector = _load_reference(
        QualifiedReference.parse(spec.policy.evidence_collector_ref)
    )
    if declared_collector is not getattr(type(value), "collect_evidence", None):
        raise AlgorithmConfigurationError(
            "framework-native evidence_collector_ref does not match the "
            "implementation method"
        )
    return value


@DeveloperAPI
class FrameworkNativeRuntime:
    """Run an installed framework trainer and require framework evidence."""

    @property
    def runtime_id(self) -> str:
        """Return the formal runtime identity."""
        return FRAMEWORK_NATIVE_RUNTIME_ID

    def execute(self, envelope: RuntimeExecutionEnvelope) -> WorkerExecutionResult:
        """Execute one framework-owned trainer without materializing Driver data."""
        if not ray.is_initialized():
            raise AlgorithmExecutionError(
                "Ray must be initialized before framework-native execution"
            )
        if envelope.cancelled:
            raise AlgorithmExecutionError("framework-native execution was cancelled")
        environment = envelope.plan.environment
        if environment.dependency_alternatives:
            try:
                _actual_environment_versions(
                    environment.python,
                    environment.dependencies,
                    environment.dependency_alternatives,
                )
            except AlgorithmDependencyError as exc:
                # These built-in distributions have two mutually exclusive extras.
                hints = {
                    "tributo.official.boosting.v1": "xgboost",
                    "tributo.official.causal-xlearner.v1": "xlearner",
                }
                extra = hints.get(environment.environment_id)
                if extra is None:
                    raise
                raise AlgorithmDependencyError(
                    f"{exc}; install either tributo[{extra}] or tributo[{extra}-cpu]"
                ) from exc
        algorithm = _algorithm(envelope)
        algorithm.validate_environment()
        on_input_prepared = getattr(envelope, "on_input_prepared", None)
        if on_input_prepared is not None and not algorithm.prepares_input_in_workers:
            raise AlgorithmConfigurationError(
                "on_input_prepared requires worker input materialization"
            )
        input_adapter = _load_reference(envelope.plan.runtime.worker_input_adapter_ref)
        if not callable(input_adapter):
            raise AlgorithmConfigurationError(
                "framework-native input adapter is not callable"
            )
        prepared = input_adapter(envelope.input_payloads[0])
        if not isinstance(prepared, PreparedInput):
            raise AlgorithmConfigurationError(
                "framework-native input adapter must return PreparedInput"
            )
        reporting: PreparedInputReporting | None = None
        try:
            datasets = algorithm.bind_datasets(prepared.views)
            if not isinstance(datasets, Mapping):
                raise AlgorithmConfigurationError(
                    "framework-native bind_datasets must return a mapping"
                )
            plan = envelope.plan
            distribution = plan.distribution_spec
            if distribution is None:
                raise AlgorithmConfigurationError(
                    "framework-native execution lost its DistributionSpec"
                )
            policy = distribution.policy
            if not isinstance(policy, FrameworkNativePolicy):
                raise AlgorithmConfigurationError(
                    "framework-native DistributionSpec requires FrameworkNativePolicy"
                )
            worker_preparation = algorithm.prepares_input_in_workers
            if worker_preparation and policy.component_stages:
                raise AlgorithmConfigurationError(
                    "worker input preparation requires a single framework fit"
                )
            (
                expected_training_rows,
                input_role_modes,
                expected_input_role_rows,
            ) = _framework_input_coverage_snapshot(
                plan=plan,
                prepared_views=prepared.views,
                datasets=datasets,
                policy=policy,
                count_source=not worker_preparation,
                empty_training_input_error=algorithm._empty_training_input_error,
            )
            build_config = plan.algorithm_config
            if on_input_prepared is not None:
                from tributo.integrations.algorithm_runtimes.input_preparation import (
                    PreparedInputReporting,
                )

                reporting = PreparedInputReporting(
                    on_input_prepared, plan.runtime.worker_count, set(datasets)
                )
                reporting.start()
                build_config = {
                    **build_config,
                    "_tributo_input_preparation_ack": reporting.acknowledgements,
                }
            trainer = algorithm.build_trainer(build_config, datasets)
            if reporting is not None:
                reporting.attach(trainer)
            if distribution.result_policy is ResultPolicy.FIT_ONLY:
                from tributo.training.portable_tune import _trial_reporter

                reporter = _trial_reporter.get()
                if reporter is not None:
                    from ray.train.v2.api.callback import UserCallback
                    from ray.train.v2.api.config import RunConfig as TrainRunConfig
                    from ray.train.v2.api.data_parallel_trainer import (
                        DataParallelTrainer,
                    )

                    if isinstance(trainer, DataParallelTrainer):
                        config = cast(TrainRunConfig, trainer.run_config)
                        # Ray Train V2 initializes callbacks to a list.
                        callbacks = cast(list[UserCallback], config.callbacks)
                        callbacks.append(reporter)
            fit = getattr(trainer, "fit", None)
            if not callable(fit):
                raise AlgorithmConfigurationError(
                    "framework-native build_trainer must return a fit-capable object"
                )
            result = reporting.fit(fit) if reporting is not None else fit()
            evidence = algorithm.collect_evidence(result)
            if not isinstance(evidence, Mapping):
                raise AlgorithmExecutionError(
                    "framework-native collect_evidence must return a mapping"
                )
            if expected_training_rows is None:
                prepared_counts = _prepared_input_counts(evidence, set(datasets))
                expected_training_rows = prepared_counts["train"]
                if input_role_modes:
                    expected_input_role_rows = prepared_counts
            resources = WorkerResources(
                num_cpus=plan.runtime.num_cpus,
                num_gpus=plan.runtime.num_gpus,
                memory_bytes=plan.runtime.memory_bytes,
                custom=plan.runtime.custom_resources,
            )
            if policy.component_stages:
                workers, state = _validated_staged_framework_evidence(
                    evidence,
                    component_stages=policy.component_stages,
                    worker_count=plan.runtime.worker_count,
                    resources_per_worker=resources,
                    expected_training_rows=expected_training_rows,
                    input_role_modes=input_role_modes,
                    expected_input_role_rows=expected_input_role_rows,
                )
            else:
                workers, state = _validated_framework_evidence(
                    evidence,
                    worker_count=plan.runtime.worker_count,
                    resources_per_worker=resources,
                    expected_training_rows=expected_training_rows,
                    input_role_modes=input_role_modes,
                    expected_input_role_rows=expected_input_role_rows,
                )
            try:
                execution = _framework_execution_result(
                    algorithm=algorithm,
                    result=result,
                    plan=envelope.plan,
                    run_id=envelope.run_id,
                )
            except BundleExportError as exc:
                raise AlgorithmExecutionError(
                    _bundle_export_failure_message(exc)
                ) from exc
            versions = _actual_environment_versions(
                envelope.plan.environment.python,
                envelope.plan.environment.dependencies,
                envelope.plan.environment.dependency_alternatives,
            )
            return WorkerExecutionResult(
                execution=execution,
                actual_versions=versions,
                worker_metadata={
                    "topology": "framework_native",
                    "workers": workers,
                    "state": state,
                    "input_complete": True,
                    "driver_materialized_training_rows": 0,
                },
            )
        except ray.exceptions.RayError as exc:
            raise AlgorithmExecutionError(
                f"framework-native execution failed: {type(exc).__name__}"
            ) from exc
        finally:
            if reporting is not None:
                reporting.close()
            prepared.close()


__all__ = ["FrameworkNativeRuntime"]
