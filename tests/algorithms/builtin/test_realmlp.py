"""Opt-in CPU checks requiring PyTabKit and the Torch ONNX export stack."""

from __future__ import annotations

import json

import pytest

from scripts.probe_realmlp import HOLDOUT, probe, regression_scale_probe


@pytest.mark.manual_it
@pytest.mark.parametrize("ray_local_runtime", [2], indirect=True)
@pytest.mark.parametrize(
    ("task", "labels"),
    [
        pytest.param("binary", [10, 12], id="binary"),
        pytest.param("multiclass", [10, 12, 14], id="multiclass"),
        pytest.param("regression", [], id="regression"),
    ],
)
def test_realmlp_worker_round_trip(
    ray_local_runtime: None, task: str, labels: list[int]
) -> None:
    report = probe(task)
    print(json.dumps(report, sort_keys=True), flush=True)
    assert report["threads"] == 1
    assert report["fit_pid"] != report["actor_pid"]
    assert report["predicted"] == HOLDOUT
    assert set(report["errors"]) == {"prediction", *(f"class_{c}" for c in labels)}
    assert 0 < report["codec_bytes"] <= 64 * 1024 * 1024
    assert report["ray_pickle_bytes"] > 0
    assert report["labels"] == labels
    assert report["variant"] in ("dynamo", "legacy")
    assert report["onnx_bytes"] > 0
    assert report["batch_sizes"] == [5, 16]
    for key in ("eager_errors", "onnx_errors"):
        assert report[key].keys() == report["errors"].keys()
        if labels:
            assert report[key]["prediction"] == 0


@pytest.mark.manual_it
@pytest.mark.parametrize("ray_local_runtime", [2], indirect=True)
@pytest.mark.parametrize(
    ("scale", "offset", "seed"),
    [
        pytest.param(0.001, 7.0, 42, id="small"),
        pytest.param(1.0, 7.0, 42, id="unit"),
        pytest.param(1000.0, 7.0, 42, id="large"),
        pytest.param(1.0, 0.0, 73, id="centered"),
    ],
)
def test_regression_scale_candidate(
    ray_local_runtime: None, scale: float, offset: float, seed: int
) -> None:
    import ray

    fit = ray.remote(num_cpus=1, max_calls=1, max_retries=0)(regression_scale_probe)
    report = ray.get(fit.remote(scale, offset, seed))
    print(json.dumps(report, sort_keys=True), flush=True)
    assert report["rows"] == 2048
    assert report["near_zero"] > 0
    assert report["wrong_mean_rejected"] > 0
    assert report["wrong_gain_rejected"] > 0
    assert report["candidate_failures"] == 0
