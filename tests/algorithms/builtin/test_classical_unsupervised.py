"""Tests for the official unsupervised classical algorithms."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    ResolvedAlgorithmPlan,
)
from tributo.algorithms.builtin.classical.kmeans import DistributedKMeans
from tributo.algorithms.builtin.classical.kmeans_descriptor import (
    KMEANS_DESCRIPTOR,
)
from tributo.algorithms.builtin.classical.unsupervised_contracts import (
    UnlabeledDenseInputValidator,
)
from tributo.algorithms.builtin.classical.unsupervised_exporter import (
    _kmeans_onnx,
)
from tributo.algorithms.builtin.classical.unsupervised_models import KMeansModel
from tributo.algorithms.core.contracts import resolve_algorithm_config
from tributo.algorithms.input.tabular import InMemoryTabularInputView
from tributo.algorithms.spi import AlgorithmExecutionContext


def _plan(
    feature_names: tuple[str, ...],
    config: dict[str, object] | None = None,
) -> ResolvedAlgorithmPlan:
    return cast(
        ResolvedAlgorithmPlan,
        SimpleNamespace(
            primary_input_binding=SimpleNamespace(
                feature_names=feature_names,
                label_name=None,
                sample_weight_name=None,
            ),
            algorithm_config=config or {},
            runtime=SimpleNamespace(distribution_digest=""),
            resolution=SimpleNamespace(algorithm="test"),
        ),
    )


def _batch() -> dict[str, np.ndarray]:
    return {
        "x0": np.asarray([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]),
        "x1": np.asarray([0.0, 1.0, 0.0, 2.0, 1.0, 2.0]),
    }


def test_descriptors_use_dotted_entrypoint_implementations() -> None:
    assert KMEANS_DESCRIPTOR.name == "kmeans"
    assert KMEANS_DESCRIPTOR.registration.distribution_spec.policy.exactness.value == (
        "exact"
    )
    assert KMEANS_DESCRIPTOR.registration.spec.output_contract_ref == (
        "tributo.official.unsupervised.kmeans.clustering.v1"
    )


@pytest.mark.parametrize(("key", "value"), [("batch_size", 16), ("learning_rate", 0.1)])
def test_kmeans_config_rejects_unused_options(key: str, value: float) -> None:
    with pytest.raises(AlgorithmConfigurationError, match=key):
        resolve_algorithm_config(KMEANS_DESCRIPTOR.registration, {key: value})


def test_kmeans_round_limit_must_fit_the_checkpoint_state() -> None:
    with pytest.raises(AlgorithmConfigurationError, match="max_iter must fit"):
        resolve_algorithm_config(KMEANS_DESCRIPTOR.registration, {"max_iter": 2**63})


def test_kmeans_converges_with_feature_only_input() -> None:
    values = _batch()
    view = InMemoryTabularInputView(
        _columns={name: tuple(column.tolist()) for name, column in values.items()},
        feature_names=("x0", "x1"),
        label_name=None,
    )
    plan = _plan(("x0", "x1"), {"n_clusters": 2, "seed": 7, "tolerance": 1e-8})
    algorithm = DistributedKMeans(plan, variant="kmeans")
    context = AlgorithmExecutionContext(inputs={"train": view})
    state = algorithm.initialize_state(plan.algorithm_config, object())
    for round_index in range(20):
        update = algorithm.compute_partition_update(
            (view.columns(),), state, round_index, context
        )
        state = algorithm.apply_update(state, update, round_index)
        metrics = algorithm.evaluate_round(state, update, round_index)
        if algorithm.should_stop(state, metrics, round_index):
            break
    model = algorithm.finalize_model(state)
    centers = model.centers[np.argsort(model.centers[:, 0])]
    np.testing.assert_allclose(
        centers,
        np.asarray([[-2.0, 1.0 / 3.0], [2.0, 5.0 / 3.0]]),
        atol=1e-12,
    )


def test_kmeans_honors_max_iter_round_limit() -> None:
    plan = _plan(("x0", "x1"), {"n_clusters": 2, "max_iter": 1, "seed": 2})
    algorithm = DistributedKMeans(plan, variant="kmeans")
    state = algorithm.initialize_state(plan.algorithm_config, object())
    update = algorithm.compute_partition_update(
        (_batch(),), state, 0, AlgorithmExecutionContext(inputs={})
    )
    state = algorithm.apply_update(state, update, 0)
    assert algorithm.should_stop(state, algorithm.evaluate_round(state, update, 0), 0)


def test_kmeans_resumes_with_the_current_round_limit() -> None:
    plan = _plan(("x0", "x1"), {"n_clusters": 2, "max_iter": 101})
    algorithm = DistributedKMeans(plan, variant="kmeans")
    state = algorithm.initialize_state({"n_clusters": 2}, object())
    # Restore the previous budget immediately before the old last round.
    state = {**state, "round": np.asarray(99), "max_iter": np.asarray(100)}
    for index in (99, 100):
        update = algorithm.compute_partition_update(
            (_batch(),), state, index, AlgorithmExecutionContext(inputs={})
        )
        state = algorithm.apply_update(state, update, index)
        assert algorithm.should_stop(state, {"center_shift": 1.0}, index) == (
            index == 100
        )


def test_kmeans_rejects_sample_weights_during_planning() -> None:
    with pytest.raises(ValueError, match="KMeans does not support sample weights"):
        UnlabeledDenseInputValidator().validate(
            {
                "bindings": [
                    {
                        "name": "train",
                        "feature_names": ["x0"],
                        "sample_weight_name": "weight",
                    }
                ],
                "descriptors": {"train": {}},
            }
        )


def test_removed_minibatch_variant_is_rejected() -> None:
    with pytest.raises(AlgorithmConfigurationError, match="unsupported KMeans variant"):
        DistributedKMeans(_plan(("x0", "x1")), variant="minibatch")


def test_unsupervised_onnx_exports_execute_with_typed_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import onnx
    import onnxruntime as ort

    monkeypatch.setattr(onnx, "IR_VERSION", 999)
    plan = _plan(("x0", "x1"))
    kmeans = KMeansModel(
        centers=np.asarray([[0.0, 0.0], [3.0, 3.0]], dtype=np.float64),
        feature_names=("x0", "x1"),
        n_iter=1,
        variant="kmeans",
    )
    kmeans_session = ort.InferenceSession(
        _kmeans_onnx(kmeans, plan),
        providers=["CPUExecutionProvider"],
    )
    labels, distances = kmeans_session.run(
        None,
        {"float_input": np.asarray([[0.5, 0.0], [2.5, 3.0]], dtype=np.float32)},
    )
    assert labels.tolist() == [0, 1]
    np.testing.assert_allclose(distances, np.asarray([0.25, 0.25], dtype=np.float32))
