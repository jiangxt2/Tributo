"""Tests for the official LightGBM descriptor and native model boundary."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import lightgbm
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from click.testing import CliRunner
from ray.train import Checkpoint

from tributo._common.immutable import deep_freeze
from tributo.algorithms.api import AlgorithmConfigurationError, ResolvedAlgorithmPlan
from tributo.algorithms.builtin.lightgbm.lightgbm import (
    _loss_contribution,
    _training_dataset,
    _training_params,
    export_result,
)
from tributo.algorithms.builtin.lightgbm.lightgbm_contracts import (
    LightGBMConfigValidator,
)
from tributo.algorithms.builtin.lightgbm.lightgbm_descriptor import LIGHTGBM_DESCRIPTOR
from tributo.algorithms.core.contracts import resolve_algorithm_config
from tributo.cli import main
from tributo.exporting.bundle_reader import BundleReader


def test_lightgbm_descriptor_uses_ray_train_framework_native() -> None:
    registration = LIGHTGBM_DESCRIPTOR.registration
    assert registration.spec.name == "lightgbm"
    assert registration.implementation.framework == "lightgbm"
    assert registration.distribution_spec is not None
    assert registration.distribution_spec.strategy.value == "framework_native"
    assert registration.implementation.executable_factory_ref is not None
    assert str(registration.implementation.executable_factory_ref).endswith(
        "lightgbm:create_algorithm"
    )


def test_lightgbm_config_requires_bounded_training_namespaces() -> None:
    with pytest.raises(ValueError, match="data.label_col"):
        LightGBMConfigValidator().validate(
            {"output": {"bundle_uri": "file:///tmp/model"}}
        )
    with pytest.raises(ValueError, match="ray.storage_path"):
        LightGBMConfigValidator().validate(
            {
                "data": {"label_col": "label"},
                "model": {},
                "training": {},
                "output": {"bundle_uri": "file:///tmp/model"},
                "ray": {},
            }
        )


@pytest.mark.parametrize(
    "key",
    ["num_iterations", "num_boost_round", "tree", "port", "workers"],
)
def test_lightgbm_model_cannot_override_framework_controls(key: str) -> None:
    with pytest.raises(AlgorithmConfigurationError, match=key):
        LightGBMConfigValidator().validate(
            {
                "data": {"label_col": "label"},
                "model": {key: 1},
                "output": {"bundle_uri": "file:///tmp/model"},
                "ray": {"storage_path": "/tmp/ray"},
            }
        )


@pytest.mark.parametrize(
    ("key", "device"), [("device_type", "cuda"), ("device", "gpu")]
)
def test_lightgbm_planning_rejects_non_cpu_device(key: str, device: str) -> None:
    with pytest.raises(AlgorithmConfigurationError, match=f"model.{key} must be cpu"):
        resolve_algorithm_config(
            LIGHTGBM_DESCRIPTOR.registration,
            {
                "data": {"label_col": "label"},
                "model": {key: device},
                "ray": {"storage_path": "/tmp/ray"},
                "output": {"bundle_uri": "/tmp/bundle"},
            },
        )


def test_lightgbm_training_rejects_unknown_native_option() -> None:
    with pytest.raises(AlgorithmConfigurationError, match="feature_fracton_seed"):
        _training_params({"feature_fracton_seed": 42})


@pytest.mark.parametrize(
    "model",
    [
        pytest.param({"metric": "l2 extra=value"}, id="string"),
        pytest.param({"metric": [["l2", "auc\nextra"]]}, id="nested-list"),
        pytest.param({"metric": "l2\0auc"}, id="null"),
        pytest.param({"metric ": "l2"}, id="option-name"),
    ],
)
def test_lightgbm_planning_rejects_malformed_parameter_without_native_registry(
    monkeypatch: pytest.MonkeyPatch, model: dict[str, object]
) -> None:
    monkeypatch.setattr(
        "tributo.algorithms.builtin.lightgbm.lightgbm_contracts._native_parameter_aliases",
        lambda: None,
    )
    with pytest.raises(AlgorithmConfigurationError, match="one native parameter"):
        resolve_algorithm_config(
            LIGHTGBM_DESCRIPTOR.registration,
            {
                "data": {"label_col": "label"},
                "model": model,
                "ray": {"storage_path": "/tmp/ray"},
                "output": {"bundle_uri": "/tmp/bundle"},
            },
        )


@pytest.mark.parametrize(
    "has_registry", [True, False], ids=["installed", "without-extra"]
)
def test_lightgbm_cli_validate_checks_available_native_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_registry: bool
) -> None:
    if not has_registry:
        monkeypatch.setattr(
            "tributo.algorithms.builtin.lightgbm.lightgbm_contracts._native_parameter_aliases",
            lambda: None,
        )
    config_path = tmp_path / "lightgbm.json"
    config_path.write_text(
        json.dumps(
            {
                "data": {"label_col": "label"},
                "model": {"feature_fracton_seed": 42},
                "ray": {"storage_path": "/tmp/ray"},
                "output": {"bundle_uri": "/tmp/bundle"},
            }
        ),
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        main, ["algo", "validate", "--algo", "lightgbm", "--config", str(config_path)]
    )
    if has_registry:
        assert result.exit_code == 1, result.output
        assert (
            "unsupported LightGBM model keys: ['feature_fracton_seed']" in result.output
        )
    else:
        assert result.exit_code == 0, result.output


def test_lightgbm_training_restores_native_nested_lists() -> None:
    model = {"interaction_constraints": [[0, 1]]}
    assert _training_params(deep_freeze(model))["interaction_constraints"] == [[0, 1]]


def test_lightgbm_default_threads_respect_native_alias() -> None:
    params = _training_params({"n_jobs": 4})
    assert params["n_jobs"] == 4
    assert "num_threads" not in params
    assert _training_params({})["num_threads"] == 1


@pytest.mark.parametrize(
    ("task", "class_count", "labels", "predictions", "expected"),
    [
        ("regression", 1, [1, 0], [0.0, 0.5], 1.25),
        ("classification", 2, [1, 1], [0.9, 0.75], -np.log(0.9 * 0.75)),
        (
            "classification",
            3,
            [2, 0],
            [[0.1, 0.2, 0.7], [0.6, 0.2, 0.2]],
            -np.log(0.7 * 0.6),
        ),
    ],
)
def test_lightgbm_tune_loss_preserves_shard_counts(
    task, class_count, labels, predictions, expected
) -> None:
    from types import SimpleNamespace

    model = SimpleNamespace(predict=lambda _data: predictions)
    shard = SimpleNamespace(get_label=lambda: labels, get_data=lambda: object())
    loss, rows = _loss_contribution(model, shard, task, class_count)

    assert rows == len(labels)
    assert loss == pytest.approx(expected)


def test_lightgbm_config_reaches_native_training() -> None:
    config = resolve_algorithm_config(
        LIGHTGBM_DESCRIPTOR.registration,
        {
            "data": {"label_col": "label"},
            "model": {
                "feature_fraction": 0.5,
                "feature_fraction_seed": 42,
                "device": "cpu",
                "min_data_in_leaf": 1,
                "verbosity": -1,
            },
            "ray": {"storage_path": "/tmp/ray"},
            "output": {"bundle_uri": "/tmp/bundle"},
        },
    )
    data = lightgbm.Dataset(
        np.asarray([[0, 0], [1, 0], [0, 1], [1, 1]]), label=[0, 1, 2, 3]
    )
    booster = lightgbm.train(_training_params(config["model"]), data, num_boost_round=2)
    assert booster.params["feature_fraction_seed"] == 42
    assert booster.params["feature_fraction"] == 0.5


@pytest.mark.parametrize(
    "dtype", [pa.float32(), pa.float16()], ids=["float32", "float16"]
)
def test_lightgbm_worker_uses_arrow_backed_pandas_input(dtype: pa.DataType) -> None:
    values = np.asarray([0.0, 1.25, np.nan, 3.5], dtype=dtype.to_pandas_dtype())
    frame = pa.table(
        {
            "label": pa.array([0, 1, 0, 1], type=pa.int32()),
            "x": pa.array(values, mask=np.isnan(values), type=dtype),
            "flag": pa.array([True, False, None, True]),
        }
    ).to_pandas(types_mapper=pd.ArrowDtype)
    frame["category"] = pd.Categorical(["a", "b", "a", "b"])
    feature_names = ["flag", "x", "category"]
    dataset = _training_dataset(frame, feature_names, "label")
    booster = lightgbm.train(
        {"num_threads": 1, "verbosity": -1, "min_data_in_leaf": 1},
        dataset,
        num_boost_round=2,
    )

    assert booster.feature_name() == feature_names
    features = cast(pd.DataFrame, dataset.get_data())
    pd.testing.assert_series_equal(features["category"], frame["category"])
    np.testing.assert_allclose(
        features["x"].to_numpy(dtype=np.float32, na_value=np.nan), values
    )
    assert features["flag"].isna().tolist() == [False, False, True, False]
    np.testing.assert_array_equal(dataset.get_label(), [0, 1, 0, 1])


@pytest.mark.parametrize(
    ("task", "labels", "model_config", "expected_outputs"),
    (
        (
            "classification",
            np.asarray([0, 0, 1, 1]),
            {"objective": "binary", "num_leaves": 3},
            {"label", "probabilities"},
        ),
        (
            "classification",
            np.asarray([0, 1, 2, 0, 1, 2]),
            {"objective": "multiclass", "num_class": 3, "num_leaves": 3},
            {"label", "probabilities"},
        ),
        (
            "regression",
            np.asarray([0.0, 1.0, 2.0, 3.0]),
            {"objective": "regression", "num_leaves": 3},
            {"variable"},
        ),
    ),
)
def test_lightgbm_export_result_creates_runnable_bundle(
    tmp_path: Path,
    task: str,
    labels: np.ndarray,
    model_config: dict[str, Any],
    expected_outputs: set[str],
) -> None:
    from tributo.exporting.runtime import BundleModelLoader

    features = np.asarray(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float32
    )
    if len(labels) == 6:
        features = np.asarray(
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [2.0, 0.0],
                [2.0, 1.0],
            ],
            dtype=np.float32,
        )
    dataset = lightgbm.Dataset(features, label=labels, free_raw_data=False)
    booster = lightgbm.train(
        {
            **model_config,
            "verbosity": -1,
            "min_data_in_leaf": 1,
            "num_threads": 1,
        },
        dataset,
        num_boost_round=3,
    )
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    booster.save_model(str(checkpoint_dir / "model.txt"))
    (checkpoint_dir / "feature_names.json").write_text(
        json.dumps(["x0", "x1"]), encoding="utf-8"
    )
    (checkpoint_dir / "model_config.json").write_text(
        json.dumps({"task": task, "class_count": 3 if len(labels) == 6 else 2}),
        encoding="utf-8",
    )
    plan = cast(
        ResolvedAlgorithmPlan,
        SimpleNamespace(
            algorithm_config={
                "data": {"label_col": "label"},
                "output": {"bundle_uri": str(tmp_path / "bundle")},
            },
            primary_input_binding=SimpleNamespace(
                feature_names=("x0", "x1"), label_name="label"
            ),
            resolution=SimpleNamespace(algorithm="lightgbm"),
        ),
    )
    execution = export_result(
        result=object(),
        checkpoint=Checkpoint.from_directory(str(checkpoint_dir)),
        plan=plan,
        run_id="lightgbm-export-test",
    )
    with BundleReader().open_artifact(
        cast(str, execution.outputs["bundle_uri"]), role="inference"
    ) as artifact:
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(artifact.entrypoint_path), providers=["CPUExecutionProvider"]
        )
        outputs = session.run(None, {"float_input": features})
        assert {item.name for item in session.get_outputs()} == expected_outputs
        assert len(outputs) == len(expected_outputs)
    runtime = BundleModelLoader().open(
        cast(str, execution.outputs["bundle_uri"]),
        role="inference",
        use_case="batch",
    )
    try:
        runtime_outputs = runtime.predict({"float_input": features})
    finally:
        runtime.close()
    assert set(runtime_outputs) == expected_outputs
    assert all(value.shape[0] == len(features) for value in runtime_outputs.values())
