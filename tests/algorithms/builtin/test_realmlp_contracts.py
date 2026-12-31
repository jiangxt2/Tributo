"""Lightweight RealMLP registration, configuration and input boundaries."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import cast

import numpy as np
import pytest
from click.testing import CliRunner
from ray.data import Dataset

from tests.support.algorithm_ingestion import StubRayDataset
from tributo.algorithms import build_algorithm_dispatcher
from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    AlgorithmInputError,
    DistributionSpec,
    ExecutionProfile,
    WorkerRange,
)
from tributo.algorithms.api.support import (
    DistributedSemantics,
    descriptor_distributed_semantics,
)
from tributo.algorithms.builtin.classical.contracts import RealMLPInputValidator
from tributo.algorithms.builtin.classical.descriptors import REALMLP_DESCRIPTOR
from tributo.algorithms.builtin.classical.realmlp import RealMLPRecipe
from tributo.algorithms.core.contracts import resolve_algorithm_config
from tributo.algorithms.input.tabular import InMemoryTabularInputView
from tributo.algorithms.spi import ResolvedInputLease
from tributo.cli import main
from tributo.config import AlgorithmExecutionConfig
from tributo.data import RayDataHandle
from tributo.integrations.algorithm_inputs import IngestionInputRuntimeAdapter
from tributo.integrations.algorithm_inputs.execution_config import (
    algorithm_execution_inputs,
)
from tributo.training.catalog import get_algorithm_catalog


def test_realmlp_catalog_and_worker_contract() -> None:
    catalog = get_algorithm_catalog()
    assert catalog.supports_regression("realmlp")
    assert catalog.supports_classification("realmlp")
    schema = catalog.get_config_schema("realmlp")
    result = CliRunner().invoke(main, ["algo", "config-schema", "realmlp"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == schema
    spec = REALMLP_DESCRIPTOR.registration.distribution_spec
    assert spec is not None
    assert DistributionSpec.from_dict(spec.to_dict()) == spec
    assert (
        descriptor_distributed_semantics(REALMLP_DESCRIPTOR)
        is DistributedSemantics.SINGLE_WORKER
    )
    for profile in (ExecutionProfile.LOCAL, ExecutionProfile.CLUSTER):
        assert spec.supports(profile, 1)
        assert not spec.supports(profile, 2)
    with pytest.raises(
        AlgorithmConfigurationError, match="inside supported_worker_range"
    ):
        replace(
            spec, supported_worker_range=WorkerRange(1, 2), distributed_min_workers=3
        )


@pytest.mark.parametrize(
    "invalid",
    [
        {"task": "ranking"},
        {"seed": True},
        {"n_epochs": 0},
        {"n_epochs": 257},
        {"device": "cuda"},
        {"n_threads": 2},
        {"output": {}},
    ],
)
def test_invalid_config(invalid: dict[str, object]) -> None:
    with pytest.raises(AlgorithmConfigurationError, match="RealMLP"):
        resolve_algorithm_config(
            REALMLP_DESCRIPTOR.registration,
            {"output": {"bundle_uri": "models"}, **invalid},
        )


def test_planning_rejects_wide_inputs_and_unused_roles() -> None:
    binding = {"name": "train", "label_name": "y", "feature_names": ["x"] * 65}
    value = {"bindings": [binding], "descriptors": {"train": {}}}
    with pytest.raises(AlgorithmConfigurationError, match="got 65"):
        RealMLPInputValidator().validate(value)
    with pytest.raises(AlgorithmConfigurationError, match="unweighted"):
        RealMLPInputValidator().validate(
            {**value, "bindings": [binding, {"name": "validation"}]}
        )


@pytest.mark.parametrize(
    ("task", "x", "y", "error"),
    [
        ("classification", (1,) * 31, (1,) * 31, "32 to 10000"),
        ("classification", (1,) * 10001, (1,) * 10001, "32 to 10000"),
        ("classification", (1,) * 32, (1,) * 32, "2 to 64 classes"),
        ("classification", (1,) * 65, tuple(range(65)), "got 65"),
        ("classification", (1,) * 32, (0.2, 1.5) * 16, "int64"),
        ("regression", (1,) * 32, (1,) * 32, "nonconstant"),
        ("regression", ("text",) * 32, tuple(range(32)), "numeric"),
        ("regression", (1e100,) * 32, tuple(range(32)), "finite"),
    ],
)
def test_invalid_training_data(
    task: str, x: tuple[object, ...], y: tuple[object, ...], error: str
) -> None:
    view = InMemoryTabularInputView({"x": x, "y": y}, ("x",), "y")
    with pytest.raises(AlgorithmInputError, match=error):
        RealMLPRecipe().fit_arguments({"train": view}, {"task": task})


@pytest.mark.parametrize("rows", [32, 10000])
def test_row_boundaries_and_order(rows: int) -> None:
    view = InMemoryTabularInputView(
        {"a": (1,) * rows, "b": (2,) * rows, "y": (10, 12) * (rows // 2)},
        ("b", "a"),
        "y",
    )
    (features, labels), _ = RealMLPRecipe().fit_arguments(
        {"train": view}, {"task": "classification"}
    )
    assert isinstance(features, np.ndarray) and isinstance(labels, np.ndarray)
    assert features.shape == (rows, 2)
    assert features[0].tolist() == [2, 1]
    assert labels[:2].tolist() == [10, 12]


def test_estimator_retains_one_oversize_row_before_materialization() -> None:
    config = AlgorithmExecutionConfig.model_validate(
        {
            "algorithm": "realmlp",
            "profile": "local",
            "worker_count": 1,
            "input": {
                "ingestion": {
                    "engine": "ray",
                    "source": {"type": "parquet", "path": "/train.parquet"},
                },
                "features": ["x"],
                "label": "y",
            },
            "algorithm_config": {"output": {"bundle_uri": "/models"}},
        }
    )
    request, _, resolution = algorithm_execution_inputs(config)
    plan = build_algorithm_dispatcher().plan(request, resolution)
    dataset = StubRayDataset({"x": (0,), "y": (0,)})
    lease = ResolvedInputLease(
        handle=RayDataHandle(cast(Dataset, dataset)), provenance={}
    )
    bound = IngestionInputRuntimeAdapter().bind(lease, plan)
    try:
        assert dataset.row_limit == 10001
        assert dataset.count_calls == dataset.materialize_calls == 0
    finally:
        bound.close()
        lease.close()
