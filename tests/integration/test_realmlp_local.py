"""CPU RealMLP delivery through the public dispatcher, CLI and batch executor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner

from scripts.probe_realmlp import regression_atol
from tributo.algorithms import build_algorithm_dispatcher
from tributo.algorithms.api import AlgorithmConfigurationError, ExecutionProfile
from tributo.algorithms.builtin.classical.realmlp import RealMLPRecipe, export_realmlp
from tributo.algorithms.core import RayRuntimeManager
from tributo.algorithms.input.tabular import InMemoryTabularInputView
from tributo.cli import main
from tributo.config import AlgorithmExecutionConfig
from tributo.exceptions import ModelLoadError
from tributo.exporting.runtime import BundleModelLoader
from tributo.inference import InferenceRequest, run_inference
from tributo.integrations.algorithm_inputs.execution_config import (
    algorithm_execution_inputs,
)

pytestmark = [
    pytest.mark.manual_it,
    pytest.mark.timeout(300),
    # Keep Ray 2.59's cgroup v2 probe warning visible without raising in FileIO.__del__.
    pytest.mark.filterwarnings(
        r"default:unclosed file .*'/sys/fs/cgroup/cpu\.max':ResourceWarning:ray\._private\.utils"
    ),
]
FEATURES = [f"x{i}" for i in range(8)]


def _ingestion(path: Path) -> dict[str, Any]:
    return {"engine": "ray", "source": {"type": "parquet", "path": str(path)}}


def _config(root: Path, task: str, name: str) -> dict[str, Any]:
    return {
        "algorithm": "realmlp",
        "profile": "local",
        "worker_count": 1,
        "input": {
            "ingestion": _ingestion(root / "train.parquet"),
            "features": FEATURES,
            "label": "y",
        },
        "algorithm_config": {
            "task": task,
            "n_epochs": 2,
            "seed": 42,
            "output": {"bundle_uri": str(root / name)},
        },
    }


def _batch(
    root: Path, name: str, outputs: dict[str, Any], classification: bool
) -> dict[str, Any]:
    tensors = (
        [
            {"tensor_name": "label", "column": "label", "semantic": "label"},
            {
                "tensor_name": "probabilities",
                "column": "probabilities",
                "semantic": "probability",
            },
        ]
        if classification
        else [
            {
                "tensor_name": "variable",
                "column": "score",
                "semantic": "score",
                "squeeze_singleton": True,
            }
        ]
    )
    return {
        "model": {
            "kind": "bundle",
            "uri": outputs["bundle_uri"],
            "expected_manifest_sha256": outputs["manifest_sha256"],
        },
        "input": _ingestion(root / "holdout.parquet"),
        "input_binding": {
            "tensors": [
                {"tensor_name": "float_input", "columns": FEATURES, "dtype": "float32"}
            ],
            "passthrough_columns": ["row_id"],
        },
        "output_binding": {"tensors": tensors},
        "execution": {"batch_size": 16, "concurrency": 1},
        "result_sink": {
            "sink_id": "parquet-v1",
            "uri": str(root / f"{name}-predictions"),
        },
    }


def _cli(root: Path, args: list[str], config: dict[str, Any]) -> dict[str, Any]:
    path = root / "config.json"
    path.write_text(json.dumps(config))
    result = CliRunner().invoke(main, [*args, "--config", str(path)])
    assert result.exit_code == 0, result.output
    response = json.loads(result.stdout)
    assert response["status"] == "succeeded"
    return cast(dict[str, Any], response)


def _check_receipt(receipt: dict[str, Any]) -> None:
    assert receipt["execution_capability"] == "single_worker"
    assert receipt["input_complete"] is True
    assert receipt["driver_materialized_training_rows"] == 0
    (worker,) = receipt["workers"]
    assert worker["input_rows"] == {"train": 512}


@pytest.mark.parametrize(
    "classes",
    [
        pytest.param(2, id="binary"),
        pytest.param(3, id="multiclass"),
        pytest.param(0, id="regression"),
    ],
)
@pytest.mark.filterwarnings(
    r"default:`isinstance\(treespec, LeafSpec\)` is deprecated:FutureWarning:pytorch_lightning\.utilities\._pytree"
)
def test_realmlp_delivery(tmp_path: Path, classes: int) -> None:
    task = "classification" if classes else "regression"
    x = np.random.default_rng(42).standard_normal((549, 8), dtype=np.float32)
    train, holdout = x[:512], x[512:]
    signal = train[:, 0] + 0.5 * train[:, 1]
    y = (
        10 + 2 * (signal.argsort().argsort() * classes // 512)
        if classes
        else 7 + 3 * signal
    )
    data = {name: train[:, i] for i, name in enumerate(FEATURES)}
    data["y"] = y
    pq.write_table(pa.table(data), tmp_path / "train.parquet")
    ids = np.random.default_rng(7).permutation(len(holdout))
    pq.write_table(
        pa.table(
            {
                "row_id": ids,
                **{name: holdout[ids, i] for i, name in enumerate(FEATURES)},
            }
        ),
        tmp_path / "holdout.parquet",
    )
    dispatcher = build_algorithm_dispatcher()
    config = AlgorithmExecutionConfig.model_validate(
        _config(tmp_path, task, "reference")
    )
    request, _, resolution = algorithm_execution_inputs(config)
    plan = dispatcher.plan(request, resolution)
    recipe = RealMLPRecipe()
    estimator = cast(Any, recipe.build_estimator(plan.algorithm_config))
    view = InMemoryTabularInputView(
        {key: tuple(v.tolist()) for key, v in data.items()}, tuple(FEATURES), "y"
    )
    args, kwargs = recipe.fit_arguments({"train": view}, plan.algorithm_config)
    estimator.fit(*args, **kwargs)
    expected = estimator.predict(holdout)
    probabilities = estimator.predict_proba(holdout) if classes else np.empty(0)
    atol = 1e-6 if classes else regression_atol(estimator.alg_interface_.model.model)
    result = export_realmlp(model=recipe.extract_model(estimator), plan=plan)
    uri = str(result.outputs["bundle_uri"])
    loader = BundleModelLoader()
    with loader.open(
        uri,
        use_case="batch",
        expected_manifest_sha256=result.outputs["manifest_sha256"],
    ) as loaded:
        assert loaded.artifact.flavor_id == "onnx-runtime-v1"
        actual = loaded.predict({"float_input": holdout})
        if classes:
            np.testing.assert_array_equal(actual["label"], expected)
            np.testing.assert_allclose(
                actual["probabilities"], probabilities, rtol=1e-5, atol=atol
            )
        else:
            np.testing.assert_allclose(
                actual["variable"].ravel(), expected, rtol=1e-5, atol=atol
            )

    with pytest.raises(ModelLoadError, match="manifest digest mismatch"):
        loader.open(uri, use_case="batch", expected_manifest_sha256="0" * 64)
    if classes == 2:
        (path,) = (tmp_path / "reference").rglob("model.onnx")
        content = path.read_bytes()
        path.write_bytes(bytes([content[0] ^ 1]) + content[1:])
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            loader.open(uri, use_case="batch")

    sdk_config = AlgorithmExecutionConfig.model_validate(_config(tmp_path, task, "sdk"))
    request, inputs, resolution = algorithm_execution_inputs(sdk_config)
    sdk = dispatcher.execute(request, inputs, resolution_context=resolution)
    assert sdk.execution_receipt is not None
    _check_receipt(sdk.execution_receipt.to_dict())
    sdk_batch = InferenceRequest.model_validate(
        _batch(tmp_path, "sdk", dict(sdk.execution.outputs), bool(classes))
    )
    with RayRuntimeManager().open(ExecutionProfile.LOCAL):
        inference = run_inference(sdk_batch)
    assert inference.status == "succeeded", inference.failure
    cli = _cli(
        tmp_path, ["algo", "run", "--master", "local"], _config(tmp_path, task, "cli")
    )
    _check_receipt(cli["execution_receipt"])
    _cli(
        tmp_path,
        ["infer", "--master", "local", "--json"],
        _batch(tmp_path, "cli", cli["outputs"], bool(classes)),
    )
    for name in ("sdk", "cli"):
        written = pq.read_table(tmp_path / f"{name}-predictions").sort_by("row_id")
        np.testing.assert_array_equal(
            written["row_id"].to_numpy(), np.arange(len(holdout))
        )
        if classes:
            np.testing.assert_array_equal(written["label"].to_numpy(), expected)
            np.testing.assert_allclose(
                np.asarray(written["probabilities"].to_pylist()),
                probabilities,
                rtol=1e-5,
                atol=atol,
            )
        else:
            np.testing.assert_allclose(
                written["score"].to_numpy(), expected, rtol=1e-5, atol=atol
            )


def test_realmlp_rejects_unsupported_workers_and_oversize(tmp_path: Path) -> None:
    config = _config(tmp_path, "classification", "invalid")
    config["worker_count"] = 2
    request, _, context = algorithm_execution_inputs(
        AlgorithmExecutionConfig.model_validate(config)
    )
    with pytest.raises(AlgorithmConfigurationError, match="2 worker"):
        build_algorithm_dispatcher().plan(request, context)
    config["worker_count"] = 1
    pq.write_table(
        pa.table({name: np.arange(10001) for name in [*FEATURES, "y"]}),
        tmp_path / "train.parquet",
    )
    path = tmp_path / "oversize.json"
    path.write_text(json.dumps(config))
    result = CliRunner().invoke(main, ["algo", "run", "--config", str(path)])
    assert result.exit_code != 0
    assert "limit=10000" in result.output, result.output
    assert not (tmp_path / "invalid").exists()
