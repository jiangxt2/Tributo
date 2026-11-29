"""Tests for Catalog integrity and snapshot freshness."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

import pytest

from tributo._common.registry import Registry
from tributo.exceptions import JobConfigurationError
from tributo.training.algorithm_spec import (
    AlgorithmSpec,
    AlgorithmStatus,
    ProblemType,
)
from tributo.training.catalog import AlgorithmCatalog, get_algorithm_catalog


def _spec(name: str = "test_algorithm") -> AlgorithmSpec:
    return AlgorithmSpec(
        name=name,
        trainer_cls=None,
        problem_types=(ProblemType.REGRESSION,),
        data_modality=("tabular",),
    )


@contextmanager
def _registered(spec: AlgorithmSpec) -> Iterator[AlgorithmSpec]:
    registry: Registry[str, AlgorithmSpec] = Registry("test")
    registry.register(spec.name, spec)
    with patch("tributo.training.registry._registry", registry):
        yield spec


class TestIntegrityGate:
    def test_integrity_rejects_missing_replacement(self) -> None:
        registry: Registry[str, AlgorithmSpec] = Registry("test")
        registry.register(
            "old",
            AlgorithmSpec(
                name="old",
                trainer_cls=None,
                status=AlgorithmStatus.DEPRECATED,
                deprecated_since="1.0",
                replacement="nonexistent",
            ),
        )
        catalog = AlgorithmCatalog(registry)
        with pytest.raises(JobConfigurationError, match="not found in registry"):
            catalog.validate_integrity()

    def test_integrity_rejects_cycle(self) -> None:
        registry: Registry[str, AlgorithmSpec] = Registry("test")
        registry.register(
            "a",
            AlgorithmSpec(
                name="a",
                trainer_cls=None,
                status=AlgorithmStatus.DEPRECATED,
                deprecated_since="1.0",
                replacement="b",
            ),
        )
        registry.register(
            "b",
            AlgorithmSpec(
                name="b",
                trainer_cls=None,
                status=AlgorithmStatus.DEPRECATED,
                deprecated_since="1.0",
                replacement="a",
            ),
        )
        catalog = AlgorithmCatalog(registry)
        with pytest.raises(JobConfigurationError, match="cycle"):
            catalog.validate_integrity()

    def test_shared_registry_is_valid_on_import(self) -> None:
        get_algorithm_catalog().validate_integrity()


class TestSnapshotFreshness:
    def test_new_registration_is_immediately_visible(self) -> None:
        registry: Registry[str, AlgorithmSpec] = Registry("test")
        catalog = AlgorithmCatalog(registry)
        registry.register("fresh", _spec("fresh"))

        assert catalog.list(problem_type=ProblemType.REGRESSION) == ["fresh"]

    def test_shared_catalog_observes_programmatic_registration(self) -> None:
        spec = _spec("_test_snapshot")
        with _registered(spec):
            assert spec.name in get_algorithm_catalog().list()
