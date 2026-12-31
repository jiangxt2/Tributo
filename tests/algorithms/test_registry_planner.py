"""Unit tests for deterministic registration and side-effect-free planning."""

from __future__ import annotations

import sys
from dataclasses import replace
from typing import Any

import pytest

from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    AlgorithmOperation,
    AlgorithmRegistration,
    AlgorithmResolutionError,
    ExecutionProfile,
    ExecutionRequest,
    InputBinding,
    InputBindingSet,
    QualifiedReference,
    ResolvedInputDescriptor,
    canonical_digest,
)
from tributo.algorithms.core import (
    AlgorithmPlanner,
    AlgorithmRegistrationRegistry,
    AlgorithmRunCoordinator,
)
from tributo.algorithms.input import FakeInputResolver
from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
from tributo.training.algorithm_spec import AlgorithmStatus

from .conftest import map_reduce_registration
from .conftest import request_for as algorithm_request_for


def _primary_registration(implementation: str | None = None) -> AlgorithmRegistration:
    registration = map_reduce_registration()
    return replace(
        registration,
        spec=replace(registration.spec, name="primary_algorithm"),
        implementation=replace(
            registration.implementation,
            implementation_id="tests.primary",
            implementation_ref=(
                QualifiedReference.parse(implementation)
                if implementation is not None
                else registration.implementation.implementation_ref
            ),
        ),
    )


def _secondary_registration() -> AlgorithmRegistration:
    registration = map_reduce_registration()
    return replace(
        registration,
        spec=replace(registration.spec, name="secondary_algorithm"),
        implementation=replace(
            registration.implementation, implementation_id="tests.secondary"
        ),
    )


def request_for(*args, **kwargs) -> ExecutionRequest:
    return ExecutionRequest(
        algorithm_request=algorithm_request_for(*args, **kwargs),
        profile=ExecutionProfile.LOCAL,
        worker_count=1,
    )


def test_planner_is_deterministic_and_does_not_import_implementation() -> None:
    module = "tests.support.portable_algorithms"
    sys.modules.pop(module, None)
    modules_before = frozenset(sys.modules)
    registry = AlgorithmRegistrationRegistry()
    registry.register(_secondary_registration())
    resolver = FakeInputResolver()
    planner = AlgorithmPlanner(registry, {resolver.resolver_id: resolver})
    request = request_for(
        "secondary_algorithm",
        AlgorithmOperation.FIT,
        config={"alpha": 1.0},
    )

    first = planner.plan(request)
    second = planner.plan(request)

    assert first == second
    assert first.plan_id == second.plan_id
    assert len(first.config_digest) == 64
    assert first.to_json() == second.to_json()
    assert module not in sys.modules
    newly_imported = set(sys.modules) - modules_before
    assert not any(
        name == "sklearn" or name.startswith("sklearn.") for name in newly_imported
    )


@pytest.mark.parametrize(
    "scaling", [{"num_workers": 1}, {"resources_per_worker": {"CPU": 2}}]
)
def test_non_train_runtime_rejects_alias_only_train_scope(
    scaling: dict[str, Any],
) -> None:
    registry = AlgorithmRegistrationRegistry()
    registry.register(_secondary_registration())
    resolver = FakeInputResolver()
    planner = AlgorithmPlanner(registry, {resolver.resolver_id: resolver})
    request = request_for(
        "secondary_algorithm", AlgorithmOperation.FIT, config={"alpha": 1.0}
    )
    with pytest.raises(AlgorithmConfigurationError, match="does not use Ray Train"):
        planner.plan(
            replace(request, ray_options={"train": {"scaling_config": scaling}})
        )


def test_plan_integrity_detects_tampering() -> None:
    registry = AlgorithmRegistrationRegistry()
    registry.register(_primary_registration())
    resolver = FakeInputResolver()
    plan = AlgorithmPlanner(registry, {resolver.resolver_id: resolver}).plan(
        request_for("primary_algorithm", AlgorithmOperation.FIT)
    )

    plan.validate_integrity()
    with pytest.raises(AlgorithmConfigurationError, match="digest"):
        replace(plan, plan_id="f" * 64).validate_integrity()


def test_preprocessing_is_pinned_in_the_algorithm_plan() -> None:
    registry = AlgorithmRegistrationRegistry()
    registry.register(_primary_registration())
    resolver = FakeInputResolver()
    planner = AlgorithmPlanner(registry, {resolver.resolver_id: resolver})
    request = request_for("primary_algorithm", AlgorithmOperation.FIT)
    original = planner.plan(request)
    algorithm_request = request.algorithm_request
    with pytest.raises(
        AlgorithmConfigurationError, match="explicit fitted model input order"
    ):
        replace(
            algorithm_request,
            preprocessing={
                "features": [{"kind": "numeric", "name": "x", "impute": "mean"}]
            },
        )
    with pytest.raises(AlgorithmConfigurationError, match="invalid preprocessing"):
        replace(
            algorithm_request,
            preprocessing={
                "model_input_order": "reversed",
                "features": [{"kind": "numeric", "name": "x", "impute": "mean"}],
            },
        )
    configured = planner.plan(
        replace(
            request,
            algorithm_request=replace(
                algorithm_request,
                preprocessing={
                    "model_input_order": "fitted",
                    "features": [{"kind": "numeric", "name": "x", "impute": "mean"}],
                },
            ),
        )
    )
    assert original.plan_id != configured.plan_id
    assert configured.to_dict()["preprocessing"]["features"][0]["name"] == "x"
    configured.validate_integrity()
    coordinator = AlgorithmRunCoordinator(resolvers={}, input_adapters={}, runtimes={})
    with pytest.raises(AlgorithmConfigurationError, match="not yet connected"):
        coordinator.execute(configured, InputExecutionContext(values={}))


@pytest.mark.parametrize(
    ("preprocessing", "error"),
    [
        (
            {
                "steps": [
                    {
                        "name": "MinMaxScaler",
                        "kwargs": {"options": [{"token": "fixture-only"}]},
                    }
                ]
            },
            "credential values",
        ),
        (
            {
                "reference": "https://example.invalid/preprocessor?access_token=fixture-only",
                "reference_sha256": "a" * 64,
            },
            "reference must not contain credentials",
        ),
    ],
    ids=["nested-parameters", "sdk-reference"],
)
def test_preprocessing_config_rejects_credentials_before_planning(
    preprocessing: dict[str, Any], error: str
) -> None:
    request = request_for("primary_algorithm", AlgorithmOperation.FIT)
    with pytest.raises(AlgorithmConfigurationError, match=error) as info:
        replace(
            request.algorithm_request,
            preprocessing={"kind": "ray_data", **preprocessing},
        )
    assert "fixture-only" not in str(info.value)


def test_plan_records_backend_and_resolver_input_compatibility_facts() -> None:
    registry = AlgorithmRegistrationRegistry()
    registry.register(_secondary_registration())
    resolver = FakeInputResolver()

    plan = AlgorithmPlanner(registry, {resolver.resolver_id: resolver}).plan(
        request_for("secondary_algorithm", AlgorithmOperation.FIT)
    )
    payload = plan.to_dict()

    assert payload["implementation"]["input_compatibility"] == {
        "accepted_input_views": [
            "materialized_tabular",
            "ray_data",
        ],
        "accepted_ingestion_engines": [
            "tributo.fake_tabular",
            "tributo.ray_data",
        ],
        "required_input_capabilities": ["materializable"],
        "supported_explicit_adapters": [
            "tributo.algorithms.input.fake:prepare_input",
            "tributo.integrations.algorithm_inputs.ingestion:prepare_ingestion_input",
            "tributo.integrations.algorithm_inputs.ingestion:prepare_ray_data_input",
        ],
        "distribution_policy": ["ray_map_reduce"],
    }
    assert payload["input_descriptor"]["engine_id"] == "tributo.fake_tabular"
    assert payload["input_descriptor"]["input_capabilities"] == [
        "materializable",
        "shardable",
    ]


@pytest.mark.parametrize(
    ("dimension", "message"),
    [
        ("view", "input view"),
        ("engine", "ingestion engine"),
        ("capability", "required capabilities"),
        ("backend_adapter", "not declared"),
        ("resolver_adapter", "incompatible"),
    ],
)
def test_planner_fails_closed_for_each_input_compatibility_dimension(
    dimension: str,
    message: str,
) -> None:
    registration = _secondary_registration()
    compatibility = registration.implementation.input_compatibility
    if dimension == "view":
        compatibility = replace(
            compatibility,
            accepted_input_views=("tensor_batches",),
        )
    elif dimension == "engine":
        compatibility = replace(
            compatibility,
            accepted_ingestion_engines=("tests.other_engine",),
        )
    elif dimension == "capability":
        compatibility = replace(
            compatibility,
            required_input_capabilities=("random_access",),
        )
    elif dimension == "backend_adapter":
        compatibility = replace(
            compatibility,
            supported_explicit_adapters=(
                QualifiedReference.parse("tests.input:prepare"),
            ),
        )
    registration = replace(
        registration,
        implementation=replace(
            registration.implementation,
            input_compatibility=compatibility,
        ),
    )

    class ModifiedResolver(FakeInputResolver):
        def describe(
            self,
            binding: InputBinding,
            context: InputResolutionContext,
        ) -> ResolvedInputDescriptor:
            descriptor = super().describe(binding, context)
            if dimension == "resolver_adapter":
                return replace(
                    descriptor,
                    compatible_worker_input_adapter_refs=("tests.input:prepare",),
                )
            return descriptor

    registry = AlgorithmRegistrationRegistry()
    registry.register(registration)
    resolver = ModifiedResolver()

    with pytest.raises(AlgorithmConfigurationError, match=message):
        AlgorithmPlanner(registry, {resolver.resolver_id: resolver}).plan(
            request_for("secondary_algorithm", AlgorithmOperation.FIT)
        )


def test_new_input_engine_and_view_require_only_declared_contract_facts() -> None:
    registration = _secondary_registration()
    registration = replace(
        registration,
        implementation=replace(
            registration.implementation,
            input_compatibility=replace(
                registration.implementation.input_compatibility,
                accepted_input_views=("vendor_columnar",),
                accepted_ingestion_engines=("vendor.engine",),
            ),
        ),
    )

    class VendorResolver(FakeInputResolver):
        def describe(
            self,
            binding: InputBinding,
            context: InputResolutionContext,
        ) -> ResolvedInputDescriptor:
            return replace(
                super().describe(binding, context),
                engine_id="vendor.engine",
                view_kind="vendor_columnar",
            )

    registry = AlgorithmRegistrationRegistry()
    registry.register(registration)
    resolver = VendorResolver()

    plan = AlgorithmPlanner(registry, {resolver.resolver_id: resolver}).plan(
        request_for("secondary_algorithm", AlgorithmOperation.FIT)
    )

    assert plan.input_descriptor.engine_id == "vendor.engine"
    assert plan.input_descriptor.view_kind == "vendor_columnar"


def test_planner_resolves_multiple_named_input_roles_without_domain_branches() -> None:
    registry = AlgorithmRegistrationRegistry()
    registry.register(_primary_registration())
    resolver = FakeInputResolver()
    train = request_for(
        "primary_algorithm", AlgorithmOperation.FIT
    ).algorithm_request.input_binding
    assert isinstance(train, InputBinding)
    validation = replace(
        train,
        name="validation",
        reference="validation-fixture",
    )
    request = request_for("primary_algorithm", AlgorithmOperation.FIT)
    request = replace(
        request,
        algorithm_request=replace(
            request.algorithm_request,
            input_binding=InputBindingSet(
                bindings=(train, validation), primary_role="train"
            ),
        ),
    )

    plan = AlgorithmPlanner(registry, {resolver.resolver_id: resolver}).plan(request)

    assert plan.format_version == 3
    assert tuple(item.name for item in plan.input_bindings.bindings) == (
        "train",
        "validation",
    )
    assert plan.input_descriptors.roles == ("train", "validation")
    assert plan.to_dict()["input_bindings"]["primary_role"] == "train"
    plan.validate_integrity()


def test_input_binding_set_rejects_duplicate_roles() -> None:
    binding = request_for(
        "primary_algorithm", AlgorithmOperation.FIT
    ).algorithm_request.input_binding
    assert isinstance(binding, InputBinding)

    with pytest.raises(AlgorithmConfigurationError, match="roles must be unique"):
        InputBindingSet(bindings=(binding, binding), primary_role="train")


def test_plan_digest_includes_explicit_worker_count() -> None:
    registry = AlgorithmRegistrationRegistry()
    registry.register(_primary_registration())
    resolver = FakeInputResolver()
    planner = AlgorithmPlanner(registry, {resolver.resolver_id: resolver})
    request = request_for("primary_algorithm", AlgorithmOperation.FIT)
    first = planner.plan(request)
    second = planner.plan(replace(request, worker_count=2))
    assert first.runtime.worker_count == 1
    assert second.runtime.worker_count == 2
    assert first.plan_id != second.plan_id
    assert second.plan_id == canonical_digest(second.to_dict(include_plan_id=False))


def test_unknown_configuration_fails_before_input_description() -> None:
    class ExplodingResolver(FakeInputResolver):
        def describe(
            self,
            binding: InputBinding,
            context: InputResolutionContext,
        ) -> ResolvedInputDescriptor:
            del binding, context
            raise AssertionError("input resolver must not be called")

    registry = AlgorithmRegistrationRegistry()
    registry.register(_secondary_registration())
    resolver = ExplodingResolver()
    planner = AlgorithmPlanner(registry, {resolver.resolver_id: resolver})

    with pytest.raises(
        AlgorithmConfigurationError,
        match="undeclared key",
    ):
        planner.plan(
            request_for(
                "secondary_algorithm",
                AlgorithmOperation.FIT,
                config={"unknown": 1},
            )
        )


def test_ambiguous_implementations_fail_independently_of_order() -> None:
    first = replace(_primary_registration(), is_default=False)
    original_second = _primary_registration(
        "tests.support.portable_algorithms:failing_training_fragment",
    )
    second = replace(
        original_second,
        implementation=replace(
            original_second.implementation,
            implementation_id="tests.second",
        ),
        is_default=False,
    )

    for registrations in ((first, second), (second, first)):
        registry = AlgorithmRegistrationRegistry()
        for registration in registrations:
            registry.register(registration)
        with pytest.raises(AlgorithmResolutionError, match="ambiguous"):
            registry.resolve(
                algorithm="primary_algorithm",
                operation=AlgorithmOperation.FIT,
                implementation_id=None,
            )


def test_registry_rejects_conflicting_algorithm_facts() -> None:
    first = _primary_registration()
    original_second = _primary_registration(
        "tests.support.portable_algorithms:failing_training_fragment"
    )
    second = replace(
        original_second,
        implementation=replace(
            original_second.implementation,
            implementation_id="tests.second",
        ),
        spec=replace(original_second.spec, version="2.0.0"),
    )
    registry = AlgorithmRegistrationRegistry()
    registry.register(first)

    with pytest.raises(AlgorithmResolutionError, match="conflicting specs"):
        registry.register(second)


def test_batch_registration_rolls_back_every_entry_on_conflict() -> None:
    first = _primary_registration()
    conflicting = replace(
        _primary_registration(
            "tests.support.portable_algorithms:failing_training_fragment"
        ),
        implementation=replace(
            _primary_registration().implementation,
            implementation_id="tests.conflicting",
        ),
        spec=replace(first.spec, version="2.0.0"),
    )
    registry = AlgorithmRegistrationRegistry()

    with pytest.raises(AlgorithmResolutionError, match="conflicting specs"):
        registry.register_many((first, conflicting))

    assert registry.snapshot() == ()
    assert registry.spec_snapshot() == {}


def test_batch_registration_rejects_ambiguous_defaults_atomically() -> None:
    first = replace(_primary_registration(), is_default=False)
    second = replace(
        _primary_registration(
            "tests.support.portable_algorithms:failing_training_fragment"
        ),
        implementation=replace(
            _primary_registration().implementation,
            implementation_id="tests.second",
        ),
        is_default=False,
    )
    registry = AlgorithmRegistrationRegistry()

    with pytest.raises(AlgorithmResolutionError, match="ambiguous implementations"):
        registry.register_many((first, second))

    assert registry.snapshot() == ()


def test_batch_registration_publishes_one_deterministic_snapshot() -> None:
    first = _primary_registration()
    second = _secondary_registration()
    registry = AlgorithmRegistrationRegistry()

    registry.register_many((second, first))

    assert [item.spec.name for item in registry.snapshot()] == [
        "primary_algorithm",
        "secondary_algorithm",
    ]
    assert list(registry.spec_snapshot()) == [
        "primary_algorithm",
        "secondary_algorithm",
    ]


def test_deprecated_registration_warns_but_remains_resolvable() -> None:
    registration = _primary_registration()
    deprecated = replace(
        registration,
        spec=replace(
            registration.spec,
            status=AlgorithmStatus.DEPRECATED,
            deprecated_since="1.0.0",
            replacement="primary_algorithm_v2",
        ),
    )
    registry = AlgorithmRegistrationRegistry()
    registry.register(deprecated)

    with pytest.warns(FutureWarning, match="primary_algorithm_v2"):
        selected = registry.resolve(
            algorithm="primary_algorithm",
            operation=AlgorithmOperation.FIT,
            implementation_id=None,
        )

    assert selected is deprecated
