"""Tests for official classical mathematical Hook implementations."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from packaging.specifiers import SpecifierSet
from sklearn.base import is_regressor
from sklearn.ensemble import RandomForestClassifier

from tributo.algorithms.api import AlgorithmConfigurationError
from tributo.algorithms.builtin.classical import (
    KMEANS_DESCRIPTOR,
    LINEAR_REGRESSION_DESCRIPTOR,
    LOGISTIC_REGRESSION_DESCRIPTOR,
    RANDOM_FOREST_JOBLIB_DESCRIPTOR,
    RANDOM_FOREST_NATIVE_DESCRIPTOR,
)
from tributo.algorithms.builtin.classical.contracts import (
    ClassicalConfigValidator,
    TabularInputValidator,
)
from tributo.algorithms.builtin.classical.linear_regression import (
    DistributedLinearRegression,
)
from tributo.algorithms.builtin.classical.logistic_regression import (
    BinaryL2LogisticRegression,
)
from tributo.algorithms.builtin.classical.random_forest import (
    RandomForestEnsemble,
    RandomForestJoblibRecipe,
)
from tributo.algorithms.core.contracts import resolve_algorithm_config
from tributo.algorithms.input.tabular import InMemoryTabularInputView
from tributo.algorithms.spi import AlgorithmExecutionContext


def _view() -> InMemoryTabularInputView:
    return InMemoryTabularInputView(
        _columns={
            "x0": (-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0),
            "x1": (-1.0, -0.5, -0.2, -0.1, 0.1, 0.2, 0.5, 1.0),
            "label": (0, 0, 0, 0, 1, 1, 1, 1),
        },
        feature_names=("x0", "x1"),
        label_name="label",
    )


def test_official_descriptors_use_public_v2_contracts() -> None:
    descriptors = (
        RANDOM_FOREST_JOBLIB_DESCRIPTOR,
        RANDOM_FOREST_NATIVE_DESCRIPTOR,
        LOGISTIC_REGRESSION_DESCRIPTOR,
        LINEAR_REGRESSION_DESCRIPTOR,
    )

    assert {descriptor.name for descriptor in descriptors} == {
        "random_forest",
        "logistic_regression",
        "linear_regression",
    }
    for descriptor in descriptors:
        assert descriptor.api_version == 2
        assert descriptor.registration.contract_bindings is not None
        assert descriptor.package_name == "tributo"
        assert SpecifierSet(descriptor.tributo_version_spec) == SpecifierSet(">=1.1")


@pytest.mark.parametrize(
    ("config_key", "value"),
    [
        (config_key, value)
        for config_key in ("C", "learning_rate", "tolerance")
        for value in (np.nan, np.inf, -np.inf)
    ],
)
def test_classical_config_rejects_non_finite_optimizer_values(
    config_key: str,
    value: float,
) -> None:
    with pytest.raises(ValueError, match=f"{config_key} must be finite"):
        ClassicalConfigValidator().validate({config_key: value})


@pytest.mark.parametrize(
    "descriptor",
    [LINEAR_REGRESSION_DESCRIPTOR, LOGISTIC_REGRESSION_DESCRIPTOR, KMEANS_DESCRIPTOR],
    ids=lambda descriptor: descriptor.name,
)
@pytest.mark.parametrize("value", [None, True, 0, -1, 1.5, "100"])
def test_iteration_limit_requires_a_positive_integer(descriptor, value) -> None:
    with pytest.raises(AlgorithmConfigurationError, match="max_iter must be"):
        resolve_algorithm_config(descriptor.registration, {"max_iter": value})


def test_classical_config_accepts_finite_logistic_optimizer_values() -> None:
    validated = ClassicalConfigValidator().validate(
        {"C": 1.0, "learning_rate": 0.25, "tolerance": 1e-6}
    )

    assert validated["C"] == 1.0
    assert validated["learning_rate"] == 0.25
    assert validated["tolerance"] == 1e-6


def test_classical_input_rejects_missing_label_during_planning() -> None:
    with pytest.raises(ValueError, match="classical training requires a label"):
        TabularInputValidator().validate(
            {
                "bindings": [{"name": "train", "label_name": None}],
                "descriptors": {"train": {}},
            }
        )


def test_random_forest_native_is_conditional_until_parity_gate() -> None:
    policy = RANDOM_FOREST_NATIVE_DESCRIPTOR.registration.distribution_spec.policy
    assert policy.exactness.value == "conditional"


@pytest.mark.parametrize(
    "descriptor",
    [RANDOM_FOREST_JOBLIB_DESCRIPTOR, RANDOM_FOREST_NATIVE_DESCRIPTOR],
    ids=["joblib", "ensemble"],
)
def test_random_forest_passes_leaf_limit_to_sklearn(descriptor) -> None:
    config = resolve_algorithm_config(descriptor.registration, {"min_samples_leaf": 3})
    if descriptor is RANDOM_FOREST_JOBLIB_DESCRIPTOR:
        estimator = RandomForestJoblibRecipe().build_estimator(config)
    else:
        view = _view()
        algorithm = RandomForestEnsemble()
        unit = algorithm.plan_units(config, object(), seed=7)[0]
        context = AlgorithmExecutionContext(inputs={"train": view})
        estimator = algorithm.fit_unit(unit, {"train": view}, context).estimator
    assert cast(Any, estimator).min_samples_leaf == 3


@pytest.mark.parametrize("task_count", [3, None])
def test_random_forest_joblib_accepts_legacy_task_count(task_count: int | None) -> None:
    config = resolve_algorithm_config(
        RANDOM_FOREST_JOBLIB_DESCRIPTOR.registration, {"task_count": task_count}
    )

    assert config["task_count"] == task_count
    estimator = RandomForestJoblibRecipe().build_estimator(config)
    assert isinstance(estimator, RandomForestClassifier)
    assert estimator.n_jobs is None


@pytest.mark.parametrize(
    "descriptor",
    [RANDOM_FOREST_JOBLIB_DESCRIPTOR, RANDOM_FOREST_NATIVE_DESCRIPTOR],
    ids=["joblib", "ensemble"],
)
def test_random_forest_regression_accepts_legacy_class_weight(descriptor) -> None:
    config = resolve_algorithm_config(
        descriptor.registration, {"task": "regression", "class_weight": "balanced"}
    )

    assert config["class_weight"] == "balanced"
    if descriptor is RANDOM_FOREST_JOBLIB_DESCRIPTOR:
        estimator = RandomForestJoblibRecipe().build_estimator(config)
    else:
        inputs = {"train": _view()}
        algorithm = RandomForestEnsemble()
        unit = algorithm.plan_units(config, object(), seed=7)[0]
        context = AlgorithmExecutionContext(inputs=inputs)
        estimator = algorithm.fit_unit(unit, inputs, context).estimator

    assert is_regressor(estimator)


def test_random_forest_bootstrap_requires_joblib() -> None:
    options = {"bootstrap": False}
    normalized = resolve_algorithm_config(
        RANDOM_FOREST_JOBLIB_DESCRIPTOR.registration, options
    )
    estimator = RandomForestJoblibRecipe().build_estimator(normalized)
    assert isinstance(estimator, RandomForestClassifier)
    assert estimator.bootstrap is False
    with pytest.raises(AlgorithmConfigurationError, match="bootstrap"):
        resolve_algorithm_config(RANDOM_FOREST_NATIVE_DESCRIPTOR.registration, options)


def test_native_random_forest_matches_fixed_sklearn_predictions() -> None:
    algorithm = RandomForestEnsemble()
    view = _view()
    config = {"task": "classification", "unit_count": 8}
    units = algorithm.plan_units(config, object(), seed=7)
    context = AlgorithmExecutionContext(inputs={"train": view})
    fitted = tuple(algorithm.fit_unit(unit, {"train": view}, context) for unit in units)
    model = algorithm.finalize_ensemble(algorithm.merge_units(fitted))
    columns = view.columns()
    features = np.column_stack(
        [np.asarray(columns[name], dtype=np.float64) for name in view.feature_names]
    )
    labels = np.asarray(columns["label"])
    baseline = RandomForestClassifier(
        n_estimators=8,
        random_state=7,
        max_features="sqrt",
    ).fit(features, labels)

    np.testing.assert_array_equal(
        model.estimator.predict(features),
        baseline.predict(features),
    )
    assert float(np.mean(model.estimator.predict(features) == labels)) == 1.0


def test_linear_regression_reuses_iterative_optimization_hook() -> None:
    algorithm = DistributedLinearRegression()
    view = InMemoryTabularInputView(
        _columns={
            "x0": (-2.0, -1.0, 0.0, 1.0, 2.0),
            "x1": (1.0, 0.5, 0.0, -0.5, -1.0),
            "label": (-3.0, -1.5, 0.0, 1.5, 3.0),
        },
        feature_names=("x0", "x1"),
        label_name="label",
    )
    state = algorithm.initialize_state(
        {"feature_count": 2, "learning_rate": 0.1}, object()
    )
    context = AlgorithmExecutionContext(inputs={"train": view})
    for round_index in range(100):
        update = algorithm.compute_partition_update(
            (view.columns(),), state, round_index, context
        )
        state = algorithm.apply_update(state, update, round_index)
    model = algorithm.finalize_model(state)
    predictions = model.estimator.predict(
        np.column_stack((view.columns()["x0"], view.columns()["x1"]))
    )
    np.testing.assert_allclose(predictions, view.columns()["label"], atol=0.25)


def test_binary_logistic_hook_converges_without_ray_or_runtime_code() -> None:
    algorithm = BinaryL2LogisticRegression()
    view = _view()
    state = algorithm.initialize_state({"feature_count": 2}, object())
    context = AlgorithmExecutionContext(inputs={"train": view})
    columns = view.columns()
    left = {name: values[:4] for name, values in columns.items()}
    right = {name: values[4:] for name, values in columns.items()}
    for round_index in range(60):
        first = algorithm.compute_partition_update((left,), state, round_index, context)
        second = algorithm.compute_partition_update(
            (right,), state, round_index, context
        )
        update = algorithm.merge_updates(first, second)
        state = algorithm.apply_update(state, update, round_index)
    model = algorithm.finalize_model(state)
    features = np.column_stack(
        [np.asarray(columns[name], dtype=np.float64) for name in view.feature_names]
    )
    labels = np.asarray(columns["label"])

    probabilities = model.estimator.predict_proba(features)[:, 1]
    predictions = (probabilities >= 0.5).astype(np.int64)
    np.testing.assert_array_equal(predictions, labels)
    assert model.estimator.coef_.shape == (1, 2)
    assert int(model.estimator.n_iter_[0]) == 60


@pytest.mark.parametrize("config_key", ("learning_rate", "tolerance"))
@pytest.mark.parametrize("value", (np.nan, np.inf, -np.inf, 0.0, -1.0, True))
def test_binary_logistic_state_rejects_invalid_optimizer_values(
    config_key: str,
    value: float | bool,
) -> None:
    with pytest.raises(
        ValueError, match=f"{config_key} must be a positive finite value"
    ):
        BinaryL2LogisticRegression().initialize_state(
            {"feature_count": 2, config_key: value}, object()
        )


@pytest.mark.parametrize("value", (np.nan, np.inf, -np.inf))
def test_binary_logistic_rejects_non_finite_features_before_update(
    value: float,
) -> None:
    columns = dict(_view().columns())
    x0 = list(columns["x0"])
    x0[0] = value
    columns["x0"] = tuple(x0)
    view = InMemoryTabularInputView(
        _columns=columns,
        feature_names=("x0", "x1"),
        label_name="label",
    )
    algorithm = BinaryL2LogisticRegression()
    state = algorithm.initialize_state({"feature_count": 2}, object())
    context = AlgorithmExecutionContext(inputs={"train": view})

    with pytest.raises(ValueError, match="Logistic Regression features must be finite"):
        algorithm.compute_partition_update((view.columns(),), state, 0, context)


@pytest.mark.parametrize(
    "value", (1.0 + 0.5j, complex(1.0, np.nan), complex(1.0, np.inf))
)
def test_binary_logistic_rejects_complex_features_before_conversion(
    value: complex,
) -> None:
    columns = dict(_view().columns())
    x0 = list(columns["x0"])
    x0[0] = value
    columns["x0"] = tuple(x0)
    view = SimpleNamespace(
        feature_names=("x0", "x1"),
        label_name="label",
        row_count=len(x0),
        columns=lambda: columns,
    )
    algorithm = BinaryL2LogisticRegression()
    state = algorithm.initialize_state({"feature_count": 2}, object())
    context = AlgorithmExecutionContext(inputs={"train": view})

    with pytest.raises(
        ValueError, match="Logistic Regression features must be real-valued"
    ):
        algorithm.compute_partition_update((view.columns(),), state, 0, context)


def test_binary_logistic_matches_sklearn_l2_objective() -> None:
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(17)
    features = rng.normal(size=(120, 3))
    labels = (
        rng.random(120)
        < 1.0 / (1.0 + np.exp(-(features @ np.asarray([0.4, -0.7, 0.2]) + 0.1)))
    ).astype(int)
    view = InMemoryTabularInputView(
        _columns={
            **{
                f"f{index}": tuple(float(value) for value in features[:, index])
                for index in range(3)
            },
            "label": tuple(int(value) for value in labels),
        },
        feature_names=("f0", "f1", "f2"),
        label_name="label",
    )
    algorithm = BinaryL2LogisticRegression()
    state = algorithm.initialize_state(
        {"feature_count": 3, "C": 1.0, "learning_rate": 1.0}, object()
    )
    context = AlgorithmExecutionContext(inputs={"train": view})
    for round_index in range(20):
        update = algorithm.compute_partition_update(
            (view.columns(),), state, round_index, context
        )
        state = algorithm.apply_update(state, update, round_index)
    actual = algorithm.finalize_model(state).estimator
    expected = LogisticRegression(C=1.0, solver="lbfgs", tol=1e-10, max_iter=1000).fit(
        features, labels
    )
    np.testing.assert_allclose(actual.coef_, expected.coef_, atol=1e-5)
    np.testing.assert_allclose(actual.intercept_, expected.intercept_, atol=1e-5)
    np.testing.assert_allclose(
        actual.predict_proba(features), expected.predict_proba(features), atol=1e-6
    )


def test_official_algorithm_source_contains_no_ray_or_private_core_imports() -> None:
    source_root = Path(__file__).parents[3] / "src/tributo/algorithms/builtin/classical"
    source = "\n".join(path.read_text() for path in source_root.glob("*.py"))

    assert source
    assert "import ray" not in source
    assert "from ray" not in source
    assert "tributo.algorithms.core" not in source
    assert "tributo.integrations" not in source
