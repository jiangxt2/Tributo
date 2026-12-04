"""Tests for the official LightGBM descriptor and native model boundary."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import lightgbm
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import ray.train
import ray.train.lightgbm
from ray.train import Checkpoint

from tributo.algorithms.api import ResolvedAlgorithmPlan
from tributo.algorithms.builtin.lightgbm.lightgbm import _train_loop, export_result
from tributo.algorithms.builtin.lightgbm.lightgbm_contracts import (
    LightGBMConfigValidator,
)
from tributo.algorithms.builtin.lightgbm.lightgbm_descriptor import LIGHTGBM_DESCRIPTOR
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
    with pytest.raises(ValueError, match="unknown LightGBM model keys"):
        LightGBMConfigValidator().validate(
            {
                "data": {"label_col": "label"},
                "model": {"unsupported": 1},
                "output": {"bundle_uri": "file:///tmp/model"},
                "ray": {"storage_path": "/tmp/ray"},
            }
        )


def test_lightgbm_worker_accepts_arrow_numeric_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DatasetConstructed(Exception):
        """Stop after the native library consumes the input."""

    def inspect_training_input(
        params: dict[str, Any], dataset: lightgbm.Dataset, **_: Any
    ) -> None:
        dataset.construct()
        assert dataset.num_data() == 4
        np.testing.assert_array_equal(dataset.get_label(), [0, 0, 1, 1])
        raise DatasetConstructed

    shard = Mock()
    shard.materialize.return_value.to_pandas.return_value = pa.table(
        {"x": [-2.0, None, 1.0, 2.0], "label": [0, 0, 1, 1]}
    ).to_pandas(types_mapper=pd.ArrowDtype)
    monkeypatch.setattr("tributo.algorithms.validate_worker_environment", lambda _: {})
    monkeypatch.setattr(ray.train, "get_dataset_shard", lambda _: shard)
    monkeypatch.setattr(ray.train.lightgbm, "get_network_params", dict)
    monkeypatch.setattr(lightgbm, "train", inspect_training_input)

    with pytest.raises(DatasetConstructed):
        _train_loop(
            {
                "expected_environment_spec": None,
                "expected_environment_versions": {},
                "feature_names": ["x"],
                "label_name": "label",
                "params": {},
                "num_boost_round": 1,
            }
        )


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
