"""High-level builders that lower user integrations to one registration model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, cast

from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    AlgorithmOperation,
    AlgorithmRegistration,
    BackendInputCompatibility,
    CollectivePolicy,
    ContractBindingSet,
    DistributedAlgorithmDescriptor,
    DistributionSpec,
    DistributionStrategy,
    EnvironmentSpec,
    ExecutionProfile,
    FrameworkNativePolicy,
    ImplementationDescriptor,
    InputDistribution,
    IterativeOptimizationPolicy,
    JoblibEstimatorPolicy,
    MapReducePolicy,
    MetricReduction,
    ParallelEnsemblePolicy,
    QualifiedReference,
    ResultPolicy,
    RuntimeTopology,
    SingleStageTorchPlan,
    TorchDatasetRoute,
    TorchPolicy,
    TorchStageSpec,
    WorkerRange,
    WorkerResources,
)
from tributo.algorithms.api.models import FORMAL_DISTRIBUTED_STRATEGY_CONTRACTS
from tributo.training.algorithm_spec import AlgorithmSpec
from tributo.util.annotations import PublicAPI


@PublicAPI(stability="alpha")
class AlgorithmBuilder:
    """Construct provisional registrations without exposing provider internals."""

    @staticmethod
    def _formal_input_compatibility(
        topology: RuntimeTopology,
        adapter: QualifiedReference,
        *,
        sharded: bool,
    ) -> BackendInputCompatibility:
        return BackendInputCompatibility(
            accepted_input_views=("ray_data",),
            accepted_ingestion_engines=("tributo.ray_data",),
            required_input_capabilities=(
                ("shardable",) if sharded else ("materializable",)
            ),
            supported_explicit_adapters=(adapter,),
            distribution_policy=(topology,),
        )

    @staticmethod
    def from_distributed_algorithm(
        *,
        spec: AlgorithmSpec,
        implementation_id: str,
        implementation_version: str,
        implementation: str,
        executable_factory: str,
        distribution: str,
        framework: str | None,
        environment: EnvironmentSpec,
        allowed_config_keys: tuple[str, ...] | None,
        strategy: DistributionStrategy,
        supported_worker_range: WorkerRange,
        supported_execution_profiles: tuple[ExecutionProfile, ...],
        resources_per_worker: WorkerResources,
        policy: (
            CollectivePolicy
            | MapReducePolicy
            | FrameworkNativePolicy
            | JoblibEstimatorPolicy
            | ParallelEnsemblePolicy
            | IterativeOptimizationPolicy
            | TorchPolicy
        ),
        package_name: str,
        package_version: str,
        tributo_version_spec: str,
        result_policy: ResultPolicy = ResultPolicy.BUNDLE_REQUIRED,
        input_compatibility: BackendInputCompatibility | None = None,
        exporter: str | None = None,
        flavor_id: str | None = None,
        distributed_min_workers: int = 2,
        stability: Literal["alpha", "beta", "stable"] = "alpha",
        tested: bool = False,
        supported: bool = False,
        validated_execution_profiles: tuple[ExecutionProfile, ...] = (),
        limitations: tuple[str, ...] = (),
        is_default: bool = False,
        code_digest: str | None = None,
        contract_bindings: ContractBindingSet | None = None,
        descriptor_api_version: int = 1,
        tune_config_sections: tuple[str, ...] | None = None,
        allow_single_worker_fit_only: bool = False,
    ) -> DistributedAlgorithmDescriptor:
        """Lower one formal distributed implementation to its public descriptor.

        The current formal distributed Builder supports only the ``fit``
        operation. Implementations that also expose ``evaluate`` or
        ``predict`` must construct an ``AlgorithmRegistration`` directly.
        """
        try:
            resolved_strategy = DistributionStrategy(strategy)
            operations = tuple(
                AlgorithmOperation(operation) for operation in spec.operations
            )
        except (TypeError, ValueError) as exc:
            raise AlgorithmConfigurationError(
                f"formal distributed algorithm has an invalid enum value: {exc}"
            ) from exc
        if operations != (AlgorithmOperation.FIT,):
            raise AlgorithmConfigurationError(
                "formal distributed algorithm Builder supports only operation='fit'"
            )

        contract = FORMAL_DISTRIBUTED_STRATEGY_CONTRACTS[resolved_strategy]
        execution_mode = contract.execution_mode
        runtime_id = contract.runtime_id
        topology = contract.topology
        input_distribution = contract.input_distribution
        coordination = contract.state_coordination
        adapter = QualifiedReference.parse(contract.worker_input_adapter_ref)
        compatibility = input_compatibility or (
            AlgorithmBuilder._formal_input_compatibility(
                topology,
                adapter,
                sharded=input_distribution is not InputDistribution.FULL_DATASET,
            )
        )
        if compatibility.distribution_policy != (topology,):
            raise AlgorithmConfigurationError(
                "input compatibility conflicts with the distributed strategy topology"
            )
        if adapter not in compatibility.supported_explicit_adapters:
            raise AlgorithmConfigurationError(
                "input compatibility must include the strategy's standard Ray Data "
                "Worker adapter"
            )
        required_capability = (
            "shardable"
            if input_distribution is not InputDistribution.FULL_DATASET
            else "materializable"
        )
        if (
            "ray_data" not in compatibility.accepted_input_views
            or "tributo.ray_data" not in compatibility.accepted_ingestion_engines
            or required_capability not in compatibility.required_input_capabilities
        ):
            raise AlgorithmConfigurationError(
                "formal distributed input compatibility must retain the standard "
                f"{required_capability} Ray Data contract"
            )

        registration = AlgorithmRegistration(
            spec=spec,
            implementation=ImplementationDescriptor(
                implementation_id=implementation_id,
                version=implementation_version,
                execution_mode=execution_mode,
                implementation_ref=QualifiedReference.parse(implementation),
                executable_factory_ref=QualifiedReference.parse(executable_factory),
                operations=operations,
                input_compatibility=compatibility,
                distribution=distribution,
                framework=framework,
                code_digest=code_digest,
                artifact_format="none",
                allowed_config_keys=allowed_config_keys,
                tune_config_sections=tune_config_sections,
                runtime_id=runtime_id,
                worker_input_adapter_ref=adapter,
                exporter_ref=(
                    QualifiedReference.parse(exporter) if exporter is not None else None
                ),
                flavor_id=flavor_id,
            ),
            environment=environment,
            distribution_spec=DistributionSpec(
                strategy=resolved_strategy,
                supported_worker_range=supported_worker_range,
                supported_execution_profiles=supported_execution_profiles,
                resources_per_worker=resources_per_worker,
                input_distribution=input_distribution,
                state_coordination=coordination,
                policy=policy,
                distributed_min_workers=distributed_min_workers,
                result_policy=result_policy,
                allow_single_worker_fit_only=allow_single_worker_fit_only,
            ),
            contract_bindings=contract_bindings,
            is_default=is_default,
        )
        return DistributedAlgorithmDescriptor(
            registration=registration,
            package_name=package_name,
            package_version=package_version,
            tributo_version_spec=tributo_version_spec,
            stability=stability,
            tested=tested,
            supported=supported,
            validated_execution_profiles=validated_execution_profiles,
            limitations=limitations,
            api_version=descriptor_api_version,
        )

    @staticmethod
    def from_torch(
        *,
        spec: AlgorithmSpec,
        implementation_id: str,
        implementation_version: str,
        recipe: str,
        environment: EnvironmentSpec,
        metric_reducers: Mapping[str, MetricReduction] | None = None,
        supported_worker_range: WorkerRange,
        supported_execution_profiles: tuple[ExecutionProfile, ...],
        resources_per_worker: WorkerResources,
        package_name: str,
        package_version: str,
        tributo_version_spec: str,
        policy: TorchPolicy | None = None,
        backend: Literal["auto", "gloo", "nccl"] = "auto",
        distributed_min_workers: int = 2,
        stability: Literal["alpha", "beta", "stable"] = "alpha",
        tested: bool = False,
        supported: bool = False,
        validated_execution_profiles: tuple[ExecutionProfile, ...] = (),
        limitations: tuple[str, ...] = (),
        is_default: bool = False,
        code_digest: str | None = None,
        contract_bindings: ContractBindingSet | None = None,
        descriptor_api_version: int = 2,
        delegate_config: bool = False,
        tune_config_sections: tuple[str, ...] | None = None,
        allow_single_worker_fit_only: bool = False,
    ) -> DistributedAlgorithmDescriptor:
        """Build a registration for the unified Core-owned Torch Runtime.

        When omitted, metric reducers come from the supplied policy or default
        to the built-in train loss reducer. Explicit declarations are checked
        against the policy.
        """
        if code_digest is None:
            raise AlgorithmConfigurationError(
                "Torch implementations require an explicit code_digest"
            )
        if metric_reducers is None:
            metric_reducers = policy.metric_reducers if policy is not None else {}
        normalized_reducers = {
            name: MetricReduction(reduction)
            for name, reduction in metric_reducers.items()
        }
        if "train_loss" in normalized_reducers and (
            normalized_reducers["train_loss"] is not MetricReduction.SUM_COUNT
        ):
            raise AlgorithmConfigurationError(
                "Torch train_loss uses the fixed sum_count reducer"
            )
        normalized_reducers["train_loss"] = MetricReduction.SUM_COUNT
        resolved_policy = policy or TorchPolicy(
            torch_runtime_api_version=1,
            loop_owner="core_recipe",
            parallelism_id="torch.ddp.replicated",
            dataset_routing=(
                TorchDatasetRoute(
                    role="train",
                    mode="split_exact",
                    required=True,
                    min_total_rows_if_present=1,
                    min_rows_per_worker=1,
                    empty_rank_policy="reject",
                ),
            ),
            execution_plan=SingleStageTorchPlan(
                stage=TorchStageSpec(
                    stage_id="train",
                    input_roles=("train",),
                )
            ),
            state_layout="replicated",
            metric_reducers=normalized_reducers,
            backend=backend,
            resume_supported=False,
        )
        if resolved_policy.backend != backend and policy is not None:
            raise AlgorithmConfigurationError(
                "Torch Policy backend conflicts with the requested backend"
            )
        if dict(resolved_policy.metric_reducers) != normalized_reducers:
            raise AlgorithmConfigurationError(
                "Torch Policy metric reducers conflict with the Builder declaration"
            )
        return AlgorithmBuilder.from_distributed_algorithm(
            spec=spec,
            implementation_id=implementation_id,
            implementation_version=implementation_version,
            implementation=recipe,
            executable_factory=(
                "tributo.integrations.algorithm_runtimes.ray_train_torch:"
                "create_torch_algorithm"
            ),
            distribution=package_name,
            framework="pytorch",
            environment=environment,
            allowed_config_keys=None
            if delegate_config
            else (
                "data",
                "loss",
                "metrics",
                "model",
                "optimizer",
                "output",
                "ray",
                "training",
            ),
            tune_config_sections=tune_config_sections,
            strategy=DistributionStrategy.RAY_TRAIN_TORCH,
            supported_worker_range=supported_worker_range,
            supported_execution_profiles=supported_execution_profiles,
            resources_per_worker=resources_per_worker,
            policy=resolved_policy,
            package_name=package_name,
            package_version=package_version,
            tributo_version_spec=tributo_version_spec,
            result_policy=ResultPolicy.BUNDLE_REQUIRED,
            exporter=(
                "tributo.integrations.algorithm_runtimes.ray_train_torch:"
                "export_ray_train_torch_result"
            ),
            flavor_id="onnx-runtime-v1",
            distributed_min_workers=distributed_min_workers,
            stability=stability,
            tested=tested,
            supported=supported,
            validated_execution_profiles=validated_execution_profiles,
            limitations=limitations,
            is_default=is_default,
            code_digest=code_digest,
            contract_bindings=contract_bindings,
            descriptor_api_version=descriptor_api_version,
            allow_single_worker_fit_only=allow_single_worker_fit_only,
        )

    @staticmethod
    def from_torch_adapter(
        *,
        spec: AlgorithmSpec,
        implementation_id: str,
        implementation_version: str,
        adapter: str,
        environment: EnvironmentSpec,
        metric_reducers: Mapping[str, MetricReduction] | None = None,
        supported_worker_range: WorkerRange,
        supported_execution_profiles: tuple[ExecutionProfile, ...],
        resources_per_worker: WorkerResources,
        package_name: str,
        package_version: str,
        tributo_version_spec: str,
        policy: TorchPolicy,
        distributed_min_workers: int = 2,
        stability: Literal["alpha", "beta", "stable"] = "alpha",
        tested: bool = False,
        supported: bool = False,
        validated_execution_profiles: tuple[ExecutionProfile, ...] = (),
        limitations: tuple[str, ...] = (),
        is_default: bool = False,
        code_digest: str | None = None,
        contract_bindings: ContractBindingSet | None = None,
        descriptor_api_version: int = 2,
    ) -> DistributedAlgorithmDescriptor:
        """Build a registration for a framework-owned ``RayTorchAdapter``.

        When omitted, metric reducers come from the adapter's Torch policy.
        Explicit reducers must agree with the policy after normalization.
        """
        if policy.loop_owner != "adapter":
            raise AlgorithmConfigurationError(
                "Torch adapter registrations require policy.loop_owner='adapter'"
            )
        backend = cast(Literal["auto", "gloo", "nccl"], policy.backend)
        return AlgorithmBuilder.from_torch(
            spec=spec,
            implementation_id=implementation_id,
            implementation_version=implementation_version,
            recipe=adapter,
            environment=environment,
            metric_reducers=metric_reducers,
            supported_worker_range=supported_worker_range,
            supported_execution_profiles=supported_execution_profiles,
            resources_per_worker=resources_per_worker,
            package_name=package_name,
            package_version=package_version,
            tributo_version_spec=tributo_version_spec,
            policy=policy,
            backend=backend,
            distributed_min_workers=distributed_min_workers,
            stability=stability,
            tested=tested,
            supported=supported,
            validated_execution_profiles=validated_execution_profiles,
            limitations=limitations,
            is_default=is_default,
            code_digest=code_digest,
            contract_bindings=contract_bindings,
            descriptor_api_version=descriptor_api_version,
        )

    @staticmethod
    def from_joblib_estimator_recipe(
        *,
        spec: AlgorithmSpec,
        implementation_id: str,
        implementation_version: str,
        recipe: str,
        environment: EnvironmentSpec,
        allowed_config_keys: tuple[str, ...] | None,
        supported_worker_range: WorkerRange,
        supported_execution_profiles: tuple[ExecutionProfile, ...],
        resources_per_worker: WorkerResources,
        package_name: str,
        package_version: str,
        tributo_version_spec: str,
        policy: JoblibEstimatorPolicy | None = None,
        input_compatibility: BackendInputCompatibility | None = None,
        result_policy: ResultPolicy = ResultPolicy.BUNDLE_REQUIRED,
        exporter: str | None = None,
        flavor_id: str | None = None,
        distributed_min_workers: int = 2,
        contract_bindings: ContractBindingSet | None = None,
        descriptor_api_version: int = 2,
        is_default: bool = False,
    ) -> DistributedAlgorithmDescriptor:
        """Lower estimator mathematics to the Core Ray Joblib Runtime."""
        return AlgorithmBuilder.from_distributed_algorithm(
            spec=spec,
            implementation_id=implementation_id,
            implementation_version=implementation_version,
            implementation=recipe,
            executable_factory=(
                "tributo.integrations.algorithm_runtimes.decomposition:create_algorithm"
            ),
            distribution=package_name,
            framework="sklearn",
            environment=environment,
            allowed_config_keys=allowed_config_keys,
            strategy=DistributionStrategy.RAY_JOBLIB_ESTIMATOR,
            supported_worker_range=supported_worker_range,
            supported_execution_profiles=supported_execution_profiles,
            resources_per_worker=resources_per_worker,
            policy=policy or JoblibEstimatorPolicy(),
            package_name=package_name,
            package_version=package_version,
            tributo_version_spec=tributo_version_spec,
            result_policy=result_policy,
            input_compatibility=input_compatibility,
            exporter=exporter,
            flavor_id=flavor_id,
            distributed_min_workers=distributed_min_workers,
            contract_bindings=contract_bindings,
            descriptor_api_version=descriptor_api_version,
            is_default=is_default,
        )

    @staticmethod
    def from_parallel_ensemble(
        *,
        spec: AlgorithmSpec,
        implementation_id: str,
        implementation_version: str,
        algorithm: str,
        environment: EnvironmentSpec,
        allowed_config_keys: tuple[str, ...] | None,
        supported_worker_range: WorkerRange,
        supported_execution_profiles: tuple[ExecutionProfile, ...],
        resources_per_worker: WorkerResources,
        package_name: str,
        package_version: str,
        tributo_version_spec: str,
        policy: ParallelEnsemblePolicy,
        input_compatibility: BackendInputCompatibility | None = None,
        result_policy: ResultPolicy = ResultPolicy.BUNDLE_REQUIRED,
        exporter: str | None = None,
        flavor_id: str | None = None,
        distributed_min_workers: int = 2,
        contract_bindings: ContractBindingSet | None = None,
        descriptor_api_version: int = 2,
        is_default: bool = False,
    ) -> DistributedAlgorithmDescriptor:
        """Lower independent unit Hook methods to the Core Ensemble Runtime."""
        return AlgorithmBuilder.from_distributed_algorithm(
            spec=spec,
            implementation_id=implementation_id,
            implementation_version=implementation_version,
            implementation=algorithm,
            executable_factory=(
                "tributo.integrations.algorithm_runtimes.decomposition:create_algorithm"
            ),
            distribution=package_name,
            framework=None,
            environment=environment,
            allowed_config_keys=allowed_config_keys,
            strategy=DistributionStrategy.RAY_PARALLEL_ENSEMBLE,
            supported_worker_range=supported_worker_range,
            supported_execution_profiles=supported_execution_profiles,
            resources_per_worker=resources_per_worker,
            policy=policy,
            package_name=package_name,
            package_version=package_version,
            tributo_version_spec=tributo_version_spec,
            result_policy=result_policy,
            input_compatibility=input_compatibility,
            exporter=exporter,
            flavor_id=flavor_id,
            distributed_min_workers=distributed_min_workers,
            contract_bindings=contract_bindings,
            descriptor_api_version=descriptor_api_version,
            is_default=is_default,
        )

    @staticmethod
    def from_iterative_optimization(
        *,
        spec: AlgorithmSpec,
        implementation_id: str,
        implementation_version: str,
        algorithm: str,
        environment: EnvironmentSpec,
        allowed_config_keys: tuple[str, ...] | None,
        supported_worker_range: WorkerRange,
        supported_execution_profiles: tuple[ExecutionProfile, ...],
        resources_per_worker: WorkerResources,
        package_name: str,
        package_version: str,
        tributo_version_spec: str,
        policy: IterativeOptimizationPolicy,
        input_compatibility: BackendInputCompatibility | None = None,
        result_policy: ResultPolicy = ResultPolicy.BUNDLE_REQUIRED,
        exporter: str | None = None,
        flavor_id: str | None = None,
        distributed_min_workers: int = 2,
        contract_bindings: ContractBindingSet | None = None,
        descriptor_api_version: int = 2,
        is_default: bool = False,
    ) -> DistributedAlgorithmDescriptor:
        """Lower shard-update Hook methods to the Core Iterative Runtime."""
        return AlgorithmBuilder.from_distributed_algorithm(
            spec=spec,
            implementation_id=implementation_id,
            implementation_version=implementation_version,
            implementation=algorithm,
            executable_factory=(
                "tributo.integrations.algorithm_runtimes.decomposition:create_algorithm"
            ),
            distribution=package_name,
            framework=None,
            environment=environment,
            allowed_config_keys=allowed_config_keys,
            strategy=DistributionStrategy.RAY_ITERATIVE_OPTIMIZATION,
            supported_worker_range=supported_worker_range,
            supported_execution_profiles=supported_execution_profiles,
            resources_per_worker=resources_per_worker,
            policy=policy,
            package_name=package_name,
            package_version=package_version,
            tributo_version_spec=tributo_version_spec,
            result_policy=result_policy,
            input_compatibility=input_compatibility,
            exporter=exporter,
            flavor_id=flavor_id,
            distributed_min_workers=distributed_min_workers,
            contract_bindings=contract_bindings,
            descriptor_api_version=descriptor_api_version,
            is_default=is_default,
        )


__all__ = ["AlgorithmBuilder"]
