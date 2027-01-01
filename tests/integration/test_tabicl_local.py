"""Local Ray CPU round trips using pre-provisioned TabICLv2 checkpoints."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tributo.algorithms.builtin.tabicl.recipe import checkpoint
from tributo.algorithms.composition import build_algorithm_dispatcher
from tributo.algorithms.core import LocalRuntimeOptions, RayRuntimeManager
from tributo.config import AlgorithmExecutionConfig
from tributo.exceptions import ModelLoadError, UnsupportedArtifactFormat
from tributo.exporting.runtime import BundleModelLoader
from tributo.inference import InferenceRequest, run_inference
from tributo.integrations.algorithm_inputs.execution_config import (
    algorithm_execution_inputs,
)

pytestmark = pytest.mark.integration


def _cli(path: Path, config: dict[str, Any], *args: str) -> dict[str, Any]:
    path.write_text(json.dumps(config), encoding="utf-8")
    result = subprocess.run(
        ["tributo", *args, "--config", str(path)],
        capture_output=True,
        text=True,
        timeout=140,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    return dict(json.loads(result.stdout))


@pytest.mark.parametrize(
    ("classes", "cache"),
    [(2, False), (3, True), (0, False)],
    ids=["binary", "multiclass-kv", "regression"],
)
def test_offline_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, classes: int, cache: bool
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty-hub"))
    import ray
    from tabicl import TabICLClassifier, TabICLRegressor

    task = "classification" if classes else "regression"
    rng = np.random.default_rng(42)
    x = rng.standard_normal((96, 4)).astype(np.float32)
    y = np.arange(64) % classes + 3 if classes else x[:64, 0] * 2 - x[:64, 1]
    columns = {f"x{i}": x[:, i] for i in range(4)}
    train = tmp_path / "train.parquet"
    query = tmp_path / "query.parquet"
    pq.write_table(pa.table({**{k: v[:64] for k, v in columns.items()}, "y": y}), train)
    pq.write_table(
        pa.table({**{k: v[64:] for k, v in columns.items()}, "id": np.arange(32)}),
        query,
    )
    fit = {
        "algorithm": "tabicl",
        "profile": "local",
        "worker_count": 1,
        "input": {
            "ingestion": {
                "engine": "ray",
                "source": {"type": "parquet", "path": str(train)},
            },
            "features": list(columns),
            "label": "y",
        },
        "algorithm_config": {
            "task": task,
            "kv_cache": cache,
            "max_context_rows": 64,
            "output": {"bundle_uri": str(tmp_path / "bundle")},
        },
    }
    if classes:
        report = _cli(tmp_path / "fit.json", fit, "algo", "run")
        assert report["execution_receipt"]["workers"][0]["input_rows"] == {"train": 64}
        outputs = report["outputs"]
    else:
        request, inputs, resolution = algorithm_execution_inputs(
            AlgorithmExecutionConfig.model_validate(fit)
        )
        manager = RayRuntimeManager(
            default_local_options=LocalRuntimeOptions(num_cpus=2)
        )
        result = build_algorithm_dispatcher(runtime_manager=manager).execute(
            request, inputs, resolution_context=resolution
        )
        outputs = dict(result.execution.outputs)
    uri = outputs["bundle_uri"]
    digest = outputs["manifest_sha256"]
    loader = BundleModelLoader()
    with pytest.raises(UnsupportedArtifactFormat, match="unsafe=True"):
        loader.open(uri, use_case="batch", expected_manifest_sha256=digest)
    with pytest.raises(UnsupportedArtifactFormat, match="trusted manifest"):
        loader.open(uri, use_case="batch", unsafe=True)
    with pytest.raises(ModelLoadError, match="digest mismatch"):
        loader.open(
            uri, use_case="batch", unsafe=True, expected_manifest_sha256="0" * 64
        )
    with pytest.raises(UnsupportedArtifactFormat, match="online serving"):
        loader.open(
            uri, use_case="serving", unsafe=True, expected_manifest_sha256=digest
        )
    tensors = (
        [
            {"tensor_name": "label", "column": "label", "semantic": "label"},
            {
                "tensor_name": "probabilities",
                "column": "prob",
                "semantic": "probability",
            },
        ]
        if classes
        else [{"tensor_name": "prediction", "column": "score", "semantic": "score"}]
    )
    output = tmp_path / "predictions"
    infer = {
        "model": {
            "kind": "bundle",
            "uri": uri,
            "expected_manifest_sha256": digest,
            "unsafe": True,
        },
        "input": {"engine": "ray", "source": {"type": "parquet", "path": str(query)}},
        "input_binding": {
            "tensors": [
                {
                    "tensor_name": "float_input",
                    "columns": list(columns),
                    "dtype": "float32",
                }
            ],
            "passthrough_columns": ["id"],
        },
        "output_binding": {"tensors": tensors},
        "result_sink": {"sink_id": "parquet-v1", "uri": str(output)},
        "execution": {"batch_size": 8, "concurrency": 1},
    }
    if classes:
        ray.init(num_cpus=2, include_dashboard=False)
        try:
            prediction = run_inference(
                InferenceRequest.model_validate(infer), passthrough_exceptions=True
            )
            assert prediction.status == "succeeded"
        finally:
            ray.shutdown()
    else:
        assert (
            _cli(
                tmp_path / "infer.json", infer, "infer", "--master", "local", "--json"
            )["status"]
            == "succeeded"
        )
    actual = pq.read_table(output).sort_by("id")
    np.testing.assert_array_equal(actual["id"].to_numpy(), np.arange(32))
    estimator_cls = TabICLClassifier if classes else TabICLRegressor
    reference = estimator_cls(
        model_path=str(checkpoint(task)),
        allow_auto_download=False,
        device="cpu",
        n_jobs=1,
        n_estimators=2,
        random_state=42,
        kv_cache=cache,
    )
    reference.fit(x[:64], y)
    if classes:
        np.testing.assert_array_equal(
            actual["label"].to_numpy(), reference.predict(x[64:])
        )
        probs = np.stack(actual["prob"].to_numpy())
        np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-6)
        np.testing.assert_allclose(
            probs, reference.predict_proba(x[64:]), rtol=1e-5, atol=1e-6
        )
    else:
        np.testing.assert_allclose(
            actual["score"].to_numpy(), reference.predict(x[64:]), rtol=1e-5, atol=1e-6
        )


@pytest.mark.parametrize("interface", ["sdk", "cli"])
def test_context_overflow_is_actionable(tmp_path: Path, interface: str) -> None:
    from tributo.algorithms.api import AlgorithmInputError

    source = tmp_path / "private-sample.parquet"
    pq.write_table(pa.table({"x": [1, 2, 3], "y": [0, 1, 0]}), source)
    output = tmp_path / "bundle"
    fit = {
        "algorithm": "tabicl",
        "profile": "local",
        "local_runtime": {"num_cpus": 2},
        "worker_count": 1,
        "input": {
            "ingestion": {
                "engine": "ray",
                "source": {"type": "parquet", "path": str(source)},
            },
            "features": ["x"],
            "label": "y",
        },
        "algorithm_config": {
            "max_context_rows": 2,
            "output": {"bundle_uri": str(output)},
        },
    }
    if interface == "sdk":
        request, inputs, resolution = algorithm_execution_inputs(
            AlgorithmExecutionConfig.model_validate(fit)
        )
        manager = RayRuntimeManager(
            default_local_options=LocalRuntimeOptions(num_cpus=2)
        )
        with pytest.raises(AlgorithmInputError) as error:
            build_algorithm_dispatcher(runtime_manager=manager).execute(
                request, inputs, resolution_context=resolution
            )
        message = str(error.value)
    else:
        path = tmp_path / "fit.json"
        path.write_text(json.dumps(fit), encoding="utf-8")
        result = subprocess.run(
            ["tributo", "algo", "run", "--config", str(path)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode != 0
        message = result.stderr
    assert "Context exceeds 2 rows. Supply a smaller labeled sample." in message
    assert source.name not in message
    assert not output.exists()


def test_fit_worker_rejects_different_checkpoint_at_same_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate two node-local mounts by changing only the worker's file view."""
    import shutil

    import ray

    from tributo.algorithms.api import AlgorithmConfigurationError
    from tributo.algorithms.builtin.tabicl.recipe import TabICLRecipe

    original = checkpoint("classification")
    local = tmp_path / original.name
    shutil.copyfile(original, local)
    monkeypatch.setenv("TRIBUTO_TABICL_DIR", str(tmp_path))

    @ray.remote(num_cpus=1, max_retries=0)
    def fit_on_worker(fit: Any) -> None:
        fit(np.arange(32, dtype=np.float32).reshape(16, 2), np.arange(16) % 2)

    with ray.init(num_cpus=2, include_dashboard=False):
        # The coordinator sees the correct bytes when it hands off the fit callable.
        assert checkpoint("classification") == local
        estimator = TabICLRecipe().build_estimator({"kv_cache": True})
        fit = ray.put(estimator.fit)
        # Keep the path and length unchanged. Only the worker-side digest differs.
        with local.open("r+b") as stream:
            first = stream.read(1)
            stream.seek(0)
            stream.write(bytes([first[0] ^ 1]))
        with pytest.raises(AlgorithmConfigurationError, match="SHA-256 mismatch"):
            ray.get(fit_on_worker.remote(fit))
