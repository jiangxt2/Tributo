"""Fail-closed tests for explicitly requested Hook plugins."""

from __future__ import annotations

import importlib
import importlib.metadata
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from pydantic import BaseModel, ConfigDict

import tributo.plugin as plugin
from tributo.exceptions import JobConfigurationError
from tributo.exporting.dispatch import InlineHookDispatcher
from tributo.exporting.models import HookBinding


class _Options(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: int


class _Hook:
    api_version: ClassVar[int] = 1
    hook_id: ClassVar[str] = "hook-v1"
    options_model: ClassVar[type[BaseModel]] = _Options

    def deliver(self, *args: Any) -> Any:
        return None

    def idempotency_key(self, *args: Any) -> str:
        return "key"


class _EntryPoint:
    name = "hook-v1"
    value = "tests:_Hook"

    def __init__(self, loaded: Any = _Hook) -> None:
        self.loaded = loaded

    def load(self) -> Any:
        if isinstance(self.loaded, Exception):
            raise self.loaded
        return self.loaded


class _EntryPointStub:
    def __init__(
        self,
        name: str,
        value: str,
        loaded: Any,
        distribution_name: str | None = None,
    ) -> None:
        self.name = name
        self.value = value
        self.loaded = loaded
        self.load_calls = 0
        if distribution_name is not None:
            self.dist = type("Distribution", (), {"name": distribution_name})()

    def load(self) -> Any:
        self.load_calls += 1
        if isinstance(self.loaded, Exception):
            raise self.loaded
        return self.loaded


def _set_entry_points(monkeypatch: pytest.MonkeyPatch, *eps: _EntryPoint) -> None:
    monkeypatch.setattr(plugin, "_iter_entry_points", lambda group: iter(eps))


def test_resolves_only_exact_requested_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_entry_points(monkeypatch, _EntryPoint())
    assert plugin.resolve_hook_plugin("hook-v1") is _Hook


@pytest.mark.parametrize(
    ("discover", "identity_attribute", "extra_attributes", "records_diagnostics"),
    [
        pytest.param(
            plugin.discover_source_provider_plugins,
            "provider_id",
            {"trainer_type": "custom", "priority": 1},
            True,
            id="source",
        ),
        pytest.param(
            plugin.discover_validator_plugins,
            "validator_id",
            {"options_model": _Options},
            True,
            id="validator",
        ),
        pytest.param(
            plugin.discover_flavor_plugins,
            "flavor_id",
            {
                "supported_formats": ("custom",),
                "batch_supported": True,
                "serveable": True,
                "security_mode": "safe",
                "signature_required": True,
                "required_dependencies": (),
                "load": lambda: None,
            },
            False,
            id="flavor",
        ),
        pytest.param(
            plugin.discover_model_factory_plugins,
            "architecture_id",
            {},
            False,
            id="factory",
        ),
    ],
)
def test_class_discovery_preserves_filtering_identity_and_failure_isolation(
    monkeypatch: pytest.MonkeyPatch,
    discover: Any,
    identity_attribute: str,
    extra_attributes: dict[str, Any],
    records_diagnostics: bool,
) -> None:
    valid = type(
        "Valid",
        (),
        {"api_version": 1, identity_attribute: "valid-v1", **extra_attributes},
    )
    wrong_version = type("WrongVersion", (valid,), {"api_version": 2})
    entries = [
        _EntryPointStub("valid-v1", "example:Valid", valid),
        _EntryPointStub("broken-v1", "example:Broken", ImportError("unavailable")),
        _EntryPointStub("mismatch-v1", "example:Valid", valid),
        _EntryPointStub("wrong-version-v1", "example:WrongVersion", wrong_version),
        _EntryPointStub("disabled-v1", "example:Disabled", RuntimeError("disabled")),
    ]
    monkeypatch.setattr(plugin, "_iter_entry_points", lambda group: iter(entries))
    monkeypatch.setenv("TRIBUTO_PLUGINS", ",".join(ep.name for ep in entries[:-1]))
    diagnostics = []
    discovered = (
        discover(diagnostics=diagnostics) if records_diagnostics else discover()
    )
    assert discovered == [valid]
    assert entries[-1].load_calls == 0
    if records_diagnostics:
        assert [item.entry_point_name for item in diagnostics] == [
            "broken-v1",
            "mismatch-v1",
            "wrong-version-v1",
        ]
        assert diagnostics[0].error_type == "ImportError"
        assert (
            diagnostics[1].reason
            == f"Entry-point name 'mismatch-v1' != {identity_attribute} 'valid-v1'"
        )
        assert diagnostics[2].reason == "Unsupported api_version 2"


def test_unknown_disabled_and_load_failure_are_configuration_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_entry_points(monkeypatch)
    with pytest.raises(JobConfigurationError, match="Unknown hook_id"):
        plugin.resolve_hook_plugin("missing")

    _set_entry_points(monkeypatch, _EntryPoint())
    monkeypatch.setenv("TRIBUTO_PLUGINS", "another-hook")
    with pytest.raises(JobConfigurationError, match="disabled"):
        plugin.resolve_hook_plugin("hook-v1")

    monkeypatch.delenv("TRIBUTO_PLUGINS")
    _set_entry_points(monkeypatch, _EntryPoint(ImportError("secret-extra-path")))
    with pytest.raises(JobConfigurationError, match="Failed to load") as exc_info:
        plugin.resolve_hook_plugin("hook-v1")
    assert "secret-extra-path" not in str(exc_info.value)


def test_entry_point_name_and_api_version_are_validated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _WrongName(_Hook):
        hook_id = "different-v1"

    _set_entry_points(monkeypatch, _EntryPoint(_WrongName))
    with pytest.raises(JobConfigurationError, match="does not match"):
        plugin.resolve_hook_plugin("hook-v1")

    class _WrongVersion(_Hook):
        api_version = 2

    _set_entry_points(monkeypatch, _EntryPoint(_WrongVersion))
    with pytest.raises(JobConfigurationError, match="unsupported api_version"):
        plugin.resolve_hook_plugin("hook-v1")

    class _InvalidOptionsModel(_Hook):
        options_model = object

    _set_entry_points(monkeypatch, _EntryPoint(_InvalidOptionsModel))
    with pytest.raises(JobConfigurationError, match="does not implement"):
        plugin.resolve_hook_plugin("hook-v1")


def test_legacy_hook_error_describes_the_v1_migration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _LegacyHook:
        api_version = 1
        hook_id = "hook-v1"
        options_model = _Options

        def execute(self, *args: Any) -> Any:
            return None

    _set_entry_points(monkeypatch, _EntryPoint(_LegacyHook))

    with pytest.raises(JobConfigurationError) as exc_info:
        plugin.resolve_hook_plugin("hook-v1")

    message = str(exc_info.value)
    assert "hook-v1" in message
    assert "deliver(event, artifacts, options)" in message
    assert "idempotency_key(event, options)" in message
    assert "legacy execute(" in message


def test_dispatcher_validates_options_during_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "tributo.exporting.dispatch.resolve_hook_plugin", lambda hook_id: _Hook
    )
    with pytest.raises(JobConfigurationError, match="Invalid options"):
        InlineHookDispatcher().preflight(
            (HookBinding(hook_id="hook-v1", options={"unknown": 1}),)
        )


def test_dispatcher_reports_constructor_failure_as_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ConstructorFailure(_Hook):
        def __init__(self) -> None:
            raise RuntimeError("secret-constructor-value")

    monkeypatch.setattr(
        "tributo.exporting.dispatch.resolve_hook_plugin",
        lambda hook_id: _ConstructorFailure,
    )
    with pytest.raises(JobConfigurationError, match="Failed to initialize") as exc_info:
        InlineHookDispatcher().preflight(
            (HookBinding(hook_id="hook-v1", options={"value": 1}),)
        )
    assert "secret-constructor-value" not in str(exc_info.value)


def test_entry_points_are_sorted_by_distribution_name_and_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = [
        _EntryPointStub("same", "package:z", object()),
        _EntryPointStub("beta", "package:b", object()),
        _EntryPointStub("same", "package:a", object()),
        _EntryPointStub("alpha", "package:c", object()),
    ]
    distribution_names = ("zeta", "alpha", "zeta", "zeta")
    for entry, distribution_name in zip(
        entries,
        distribution_names,
        strict=True,
    ):
        entry.dist = type("Distribution", (), {"name": distribution_name})()
    monkeypatch.setattr(plugin, "entry_points", lambda **_kwargs: entries)

    ordered = list(plugin._iter_entry_points("tributo.algorithms"))

    assert [(item.dist.name, item.name, item.value) for item in ordered] == [
        ("alpha", "beta", "package:b"),
        ("zeta", "alpha", "package:c"),
        ("zeta", "same", "package:a"),
        ("zeta", "same", "package:z"),
    ]


def test_non_trainer_entry_points_keep_name_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = [
        _EntryPointStub("zeta", "package:z", object()),
        _EntryPointStub("alpha", "package:a", object()),
    ]
    monkeypatch.setattr(plugin, "entry_points", lambda **_kwargs: entries)

    ordered = list(plugin._iter_entry_points("tributo.exporters"))

    assert [item.name for item in ordered] == ["alpha", "zeta"]


def test_independent_distributed_algorithm_package_passes_conformance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_src = (
        Path(__file__).parent / "fixtures" / "distributed_algorithm_plugin" / "src"
    )
    monkeypatch.syspath_prepend(str(fixture_src))
    fixture = importlib.import_module("tributo_test_distributed_algorithm")
    entry_point = _EntryPointStub(
        "third_party_mean_regressor",
        "tributo_test_distributed_algorithm:DESCRIPTOR",
        fixture.DESCRIPTOR,
        "tributo-test-distributed-algorithm",
    )
    _set_entry_points(monkeypatch, entry_point)
    real_version = importlib.metadata.version

    def package_version(name: str) -> str:
        if name == "tributo-test-distributed-algorithm":
            return "0.1.0"
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", package_version)
    diagnostics = []

    descriptors = plugin.discover_algorithm_descriptors(diagnostics=diagnostics)
    validated = plugin.validate_distributed_algorithm_descriptor(
        fixture.DESCRIPTOR,
        entry_point_name="third_party_mean_regressor",
    )

    assert descriptors == [fixture.DESCRIPTOR]
    assert validated is fixture.DESCRIPTOR
    assert diagnostics == []
    assert fixture.DESCRIPTOR.registration.is_default is True
    assert fixture.DESCRIPTOR.registration.distribution_spec is not None
    assert (
        fixture.DESCRIPTOR.registration.distribution_spec.strategy.value
        == "ray_map_reduce"
    )
    assert (
        fixture.DESCRIPTOR.registration.distribution_spec.result_policy.value
        == "fit_only"
    )
    assert fixture.DESCRIPTOR.registration.implementation.exporter_ref is None
    assert fixture.DESCRIPTOR.registration.implementation.flavor_id is None


def test_independent_torch_recipe_package_passes_narrow_conformance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_src = (
        Path(__file__).parent / "fixtures" / "torch_recipe_algorithm_plugin" / "src"
    )
    monkeypatch.syspath_prepend(str(fixture_src))
    fixture = importlib.import_module("tributo_test_torch_recipe_algorithm")
    entry_point = _EntryPointStub(
        "third_party_binary_linear",
        "tributo_test_torch_recipe_algorithm:DESCRIPTOR",
        fixture.DESCRIPTOR,
        "tributo-test-torch-recipe-algorithm",
    )
    _set_entry_points(monkeypatch, entry_point)
    real_version = importlib.metadata.version

    def package_version(name: str) -> str:
        if name == "tributo-test-torch-recipe-algorithm":
            return "0.1.0"
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", package_version)
    diagnostics = []

    descriptors = plugin.discover_algorithm_descriptors(diagnostics=diagnostics)
    validated = plugin.validate_distributed_algorithm_descriptor(
        fixture.DESCRIPTOR,
        entry_point_name="third_party_binary_linear",
    )

    assert descriptors == [fixture.DESCRIPTOR]
    assert validated is fixture.DESCRIPTOR
    assert diagnostics == []
    assert (
        str(fixture.DESCRIPTOR.registration.implementation.executable_factory_ref)
        == "tributo.integrations.algorithm_runtimes.ray_train_torch:"
        "create_torch_algorithm"
    )


@pytest.mark.parametrize(
    ("core_version", "version_spec", "accepted"),
    [
        ("1.1.0", ">=1,<2", True),
        ("1.2.0.dev0", ">=1,<2", True),
        ("1.2.0.dev0", ">=1,<1.2", False),
        ("1.2.0.dev0", ">=1.2", False),
        ("1.2.0.dev0", "==1.1.0", False),
        ("1.2.0.dev0", ">=1,<2,!=1.2.*", False),
        ("1.2.0rc1", ">=1,<2", False),
        ("2.0.0.dev0", ">=1,<2", False),
    ],
)
def test_algorithm_descriptor_core_development_version_range(
    monkeypatch: pytest.MonkeyPatch,
    core_version: str,
    version_spec: str,
    accepted: bool,
) -> None:
    fixture_src = (
        Path(__file__).parent / "fixtures" / "distributed_algorithm_plugin" / "src"
    )
    monkeypatch.syspath_prepend(str(fixture_src))
    fixture = importlib.import_module("tributo_test_distributed_algorithm")
    descriptor = replace(fixture.DESCRIPTOR, tributo_version_spec=version_spec)
    real_version = importlib.metadata.version

    def package_version(name: str) -> str:
        if name == "tributo":
            return core_version
        if name == "tributo-test-distributed-algorithm":
            return "0.1.0"
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", package_version)
    if accepted:
        assert (
            plugin.validate_distributed_algorithm_descriptor(
                descriptor,
                entry_point_name=descriptor.name,
                load_implementation=False,
            )
            is descriptor
        )
    else:
        with pytest.raises(ValueError, match="outside descriptor compatibility"):
            plugin.validate_distributed_algorithm_descriptor(
                descriptor,
                entry_point_name=descriptor.name,
                load_implementation=False,
            )


def test_algorithm_artifact_plugin_filter_loads_only_the_selected_entry_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = _EntryPointStub(
        "selected_algorithm",
        "package:SELECTED",
        object(),
    )
    skipped = _EntryPointStub(
        "unselected_algorithm",
        "package:UNSELECTED",
        RuntimeError("must not load"),
    )
    _set_entry_points(monkeypatch, selected, skipped)
    monkeypatch.setenv("TRIBUTO_PLUGINS", "selected_algorithm")
    monkeypatch.setattr(
        plugin,
        "validate_distributed_algorithm_descriptor",
        lambda descriptor, **_kwargs: descriptor,
    )

    assert plugin.discover_algorithm_descriptors() == [selected.loaded]
    assert selected.load_calls == 1
    assert skipped.load_calls == 0


def test_independent_fixture_single_and_multi_partition_results_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from tributo.algorithms.spi import AlgorithmExecutionContext

    fixture_src = (
        Path(__file__).parent / "fixtures" / "distributed_algorithm_plugin" / "src"
    )
    monkeypatch.syspath_prepend(str(fixture_src))
    fixture = importlib.import_module("tributo_test_distributed_algorithm")
    plan = SimpleNamespace(
        input_binding=SimpleNamespace(
            feature_names=("f0", "f1"),
            label_name="label",
        )
    )
    algorithm = fixture.ThirdPartyMeanRegressor(plan)
    batch = {
        "f0": np.asarray([1.0, 2.0, 3.0, 4.0]),
        "f1": np.asarray([2.0, 4.0, 6.0, 8.0]),
        "label": np.asarray([0.0, 1.0, 1.0, 2.0]),
    }
    context = AlgorithmExecutionContext(inputs={})

    single = algorithm.finalize_model(algorithm.map_partition((batch,), context))
    left = algorithm.map_partition(
        ({name: values[:2] for name, values in batch.items()},),
        context,
    )
    right = algorithm.map_partition(
        ({name: values[2:] for name, values in batch.items()},),
        context,
    )
    multi = algorithm.finalize_model(algorithm.merge_states(left, right))

    assert single == multi
    assert single.feature_means == (2.5, 5.0)
    assert single.target_mean == 1.0
    assert single.row_count == 4


def test_distributed_algorithm_discovery_rejects_wrong_recipe_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tributo.algorithms.api import QualifiedReference

    fixture_src = (
        Path(__file__).parent / "fixtures" / "torch_recipe_algorithm_plugin" / "src"
    )
    monkeypatch.syspath_prepend(str(fixture_src))
    fixture = importlib.import_module("tributo_test_torch_recipe_algorithm")
    descriptor = fixture.DESCRIPTOR

    invalid_implementation = replace(
        descriptor.registration.implementation,
        implementation_ref=QualifiedReference.parse("tests.test_plugin:_Hook"),
    )
    invalid_descriptor = replace(
        descriptor,
        registration=replace(
            descriptor.registration,
            implementation=invalid_implementation,
        ),
    )
    _set_entry_points(
        monkeypatch,
        _EntryPointStub(
            descriptor.name,
            "tests.test_plugin:INVALID_DESCRIPTOR",
            invalid_descriptor,
            "tributo-test-torch-recipe-algorithm",
        ),
    )
    real_version = importlib.metadata.version

    def package_version(name: str) -> str:
        if name == "tributo-test-torch-recipe-algorithm":
            return "0.1.0"
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", package_version)
    diagnostics = []

    with pytest.raises(TypeError, match="TorchRecipe"):
        plugin.validate_distributed_algorithm_descriptor(
            invalid_descriptor,
            entry_point_name=descriptor.name,
        )
    assert plugin.discover_algorithm_descriptors(diagnostics=diagnostics) == [
        invalid_descriptor
    ]
    assert diagnostics == []


def test_discovery_rejects_descriptor_claiming_another_distribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_src = (
        Path(__file__).parent / "fixtures" / "distributed_algorithm_plugin" / "src"
    )
    monkeypatch.syspath_prepend(str(fixture_src))
    fixture = importlib.import_module("tributo_test_distributed_algorithm")
    entry_point = _EntryPointStub(
        "third_party_mean_regressor",
        "tributo_test_distributed_algorithm:DESCRIPTOR",
        fixture.DESCRIPTOR,
        "different-owner",
    )
    _set_entry_points(monkeypatch, entry_point)
    real_version = importlib.metadata.version

    def package_version(name: str) -> str:
        if name == "tributo-test-distributed-algorithm":
            return "0.1.0"
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", package_version)
    diagnostics = []

    assert plugin.discover_algorithm_descriptors(diagnostics=diagnostics) == []
    assert diagnostics[0].error_type == "ValueError"
    assert "distribution" in diagnostics[0].reason.lower() or (
        diagnostics[0].reason
        == "Distributed algorithm descriptor failed conformance validation"
    )


def test_plugin_selectors_support_distribution_and_group_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = _EntryPointStub(
        "selected_algorithm",
        "package:SELECTED",
        object(),
        "acme-algorithms",
    )
    other_distribution = _EntryPointStub(
        "selected_algorithm",
        "other:SELECTED",
        RuntimeError("must not load"),
        "other-algorithms",
    )
    _set_entry_points(monkeypatch, selected, other_distribution)
    monkeypatch.setenv(
        "TRIBUTO_PLUGINS",
        "distribution:acme-algorithms:group:tributo.algorithms:selected_algorithm",
    )
    monkeypatch.setattr(
        plugin,
        "validate_distributed_algorithm_descriptor",
        lambda descriptor, **_kwargs: descriptor,
    )

    assert plugin.discover_algorithm_descriptors() == [selected.loaded]
    assert selected.load_calls == 1
    assert other_distribution.load_calls == 0


def test_invalid_plugin_selector_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRIBUTO_PLUGINS", "distribution:")

    with pytest.raises(JobConfigurationError, match="selectors"):
        plugin.discover_algorithm_descriptors()


def test_distributed_algorithm_discovery_rejects_package_version_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_src = (
        Path(__file__).parent / "fixtures" / "distributed_algorithm_plugin" / "src"
    )
    monkeypatch.syspath_prepend(str(fixture_src))
    fixture = importlib.import_module("tributo_test_distributed_algorithm")
    descriptor = fixture.DESCRIPTOR

    _set_entry_points(
        monkeypatch,
        _EntryPointStub(
            descriptor.name,
            "tributo_test_distributed_algorithm:DESCRIPTOR",
            descriptor,
            "tributo-test-distributed-algorithm",
        ),
    )
    real_version = importlib.metadata.version

    def package_version(name: str) -> str:
        if name == "tributo-test-distributed-algorithm":
            return "0.1.1"
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", package_version)
    diagnostics = []

    assert plugin.discover_algorithm_descriptors(diagnostics=diagnostics) == []
    assert diagnostics[0].error_type == "ValueError"
