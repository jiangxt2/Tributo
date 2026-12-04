"""Behavior tests for the shared bounded XGBoost Worker loop."""

from __future__ import annotations

import hashlib
import json
import queue
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import ray
import xgboost
from ray import train

from tests.support.xgboost_quality import (
    FEATURE_NAMES,
    MODEL_PARAMS,
    TRAINING_OPTIONS,
    assert_quality,
    quality_data,
    quality_metrics,
)
from tributo.algorithms.api import AlgorithmExecutionError
from tributo.algorithms.builtin.xgboost import algorithm, stages
from tributo.algorithms.builtin.xgboost.checkpointing import (
    REPORT_KEY,
    read_checkpoint,
    recovery_identity,
)
from tributo.algorithms.builtin.xgboost.contracts import XGBoostConfigValidator


class _Shard:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame
        self.calls: list[dict[str, Any]] = []
        self.batch_sizes: list[int] = []

    def iter_batches(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if kwargs["batch_format"] == "pyarrow":
            for start in range(0, len(self.frame), kwargs["batch_size"]):
                yield pa.Table.from_pandas(
                    self.frame.iloc[start : start + kwargs["batch_size"]],
                    preserve_index=False,
                )
            return
        yield self.frame.iloc[:0]
        for start in range(0, len(self.frame), kwargs["batch_size"]):
            batch = self.frame.iloc[start : start + kwargs["batch_size"]]
            self.batch_sizes.append(len(batch))
            yield batch


def _worker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    frame: pd.DataFrame | None,
    *,
    rank: int = 0,
    validation: _Shard | None = None,
) -> tuple[_Shard | None, list[dict[str, Any]], list[dict[str, Any]]]:
    shard = _Shard(frame) if frame is not None else None
    evidence: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    monkeypatch.setattr(algorithm, "_XGBOOST_BATCH_ROWS", 2)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(
        train,
        "get_dataset_shard",
        lambda name: shard if name == "train" else validation,
    )
    monkeypatch.setattr(
        train,
        "get_context",
        lambda: SimpleNamespace(get_world_rank=lambda: rank, get_world_size=lambda: 2),
    )
    monkeypatch.setattr(
        ray,
        "get_runtime_context",
        lambda: SimpleNamespace(
            get_worker_id=lambda: f"worker-{rank}",
            get_node_id=lambda: f"node-{rank}",
            get_assigned_resources=lambda: {"CPU": 1.0},
        ),
    )
    monkeypatch.setattr(ray, "get", lambda value: value)

    def report(metrics: dict[str, Any], *, checkpoint: Any = None) -> None:
        item = {"metrics": metrics, "checkpoint": None}
        if checkpoint is not None:
            with checkpoint.as_directory() as directory:
                root = Path(directory)
                item["checkpoint"] = {
                    "model": (root / "model.ubj").read_bytes(),
                    "features": json.loads(
                        (root / "feature_names.json").read_text(encoding="utf-8")
                    ),
                    "training": json.loads(
                        (root / "training_metadata.json").read_text(encoding="utf-8")
                    ),
                }
        reports.append(item)

    monkeypatch.setattr(train, "report", report)
    return shard, evidence, reports


def _config(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    from tributo.algorithms import validate_worker_environment
    from tributo.algorithms.builtin.xgboost.dependency import validate_xgboost
    from tributo.algorithms.builtin.xgboost.descriptor import XGBOOST_DESCRIPTOR

    return {
        "expected_environment": validate_xgboost(),
        "expected_environment_spec": XGBOOST_DESCRIPTOR.registration.environment,
        "expected_environment_versions": validate_worker_environment(
            XGBOOST_DESCRIPTOR.registration.environment
        ),
        "feature_names": ["b", "a"],
        "label_name": "label",
        "params": {"objective": "binary:logistic", "seed": 7, "nthread": 1},
        "num_boost_round": 3,
        "evidence_actor": SimpleNamespace(
            record=SimpleNamespace(remote=evidence.append)
        ),
        "binding_digest": "binding",
    }


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "a": [0, 1, 2, 3, 4, 5, 6],
            "b": [6, 5, 4, 3, 2, 1, 0],
            "label": [0, 0, 0, 1, 1, 1, 1],
        }
    )


@pytest.mark.parametrize(
    "failure", [None, "fit", "missing"], ids=["success", "fit-error", "missing-shard"]
)
def test_worker_prepares_once_and_cleans_its_shard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str | None
) -> None:
    frame = _frame()
    shard, evidence, reports = _worker(monkeypatch, tmp_path, frame)
    config = {
        **_config(evidence),
        "invocation": "test-attempt",
        "materialization_path": str(tmp_path),
    }
    monkeypatch.setattr(xgboost.collective, "allreduce", lambda values, _op: values * 2)
    original_report = train.report

    def report(metrics: dict[str, Any], *, checkpoint: Any = None) -> None:
        original_report(metrics, checkpoint=checkpoint)
        if failure == "missing" and len(reports) == 1:
            next(tmp_path.glob("tributo-input-*/train.parquet")).unlink()

    monkeypatch.setattr(train, "report", report)
    real_train = xgboost.train

    def fit(*args: Any, **kwargs: Any) -> Any:
        assert reports[0]["metrics"]["prepared_input_rows"] == {"train": 14}
        paths = list(tmp_path.glob("tributo-input-*/train.parquet"))
        assert len(paths) == 1
        assert reports[0]["metrics"]["prepared_input_bytes"] == {
            "train": 2 * paths[0].stat().st_size
        }
        if failure == "fit":
            raise RuntimeError("injected fit failure")
        return real_train(*args, **kwargs)

    monkeypatch.setattr(xgboost, "train", fit)
    if failure == "fit":
        with pytest.raises(RuntimeError, match="injected fit failure"):
            algorithm._train_loop(config)
    elif failure == "missing":
        with pytest.raises(FileNotFoundError, match="train.parquet"):
            algorithm._train_loop(config)
        assert not evidence
    else:
        algorithm._train_loop(config)
        assert evidence[0]["input_rows"] == {"train": 7}
    assert shard is not None
    assert shard.calls == [
        {"batch_format": "pyarrow", "batch_size": 2, "prefetch_batches": 1}
    ]
    assert not list(tmp_path.iterdir())


def test_worker_preparation_disallows_checkpoint_retry_with_new_shards() -> None:
    config = {
        "data": {"label_col": "label", "materialization": {}},
        "output": {"bundle_uri": "/shared/bundle"},
        "ray": {"storage_path": "/shared", "max_failures": 1},
        "training": {"num_rounds": 3, "checkpoint_interval_rounds": 1},
    }
    with pytest.raises(ValueError, match="requires ray.max_failures=0"):
        XGBoostConfigValidator().validate(config)


def test_prepared_input_disables_controller_and_preemption_retries() -> None:
    plan = SimpleNamespace(
        runtime=SimpleNamespace(resume_from=None),
        algorithm_config={"data": {"materialization": {}}},
    )
    instance = algorithm.DistributedXGBoost(plan)
    failure = instance._recovery_run_options(0, 0)["failure_config"]
    assert failure.max_failures == 0
    assert failure.controller_failure_limit == 0
    assert failure.max_preemption_failures == 0


def test_worker_rejects_prepared_input_before_creating_training_matrix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shard, evidence, reports = _worker(monkeypatch, tmp_path, _frame())
    acknowledgements: queue.Queue = queue.Queue()
    acknowledgements.put(False)
    config = {
        **_config(evidence),
        "invocation": "test-attempt",
        "materialization_path": str(tmp_path),
        "_tributo_input_preparation_ack": acknowledgements,
    }
    monkeypatch.setattr(xgboost.collective, "allreduce", lambda values, _op: values * 2)

    def must_not_fit(*args, **kwargs):
        raise AssertionError("rejected preparation must not fit a model")

    monkeypatch.setattr(xgboost, "DMatrix", must_not_fit)
    with pytest.raises(AlgorithmExecutionError, match="rejected before"):
        algorithm._train_loop(config)
    assert shard is not None and len(shard.calls) == 1
    assert len(reports) == 1 and not evidence
    assert not list(tmp_path.iterdir())


def test_worker_batches_preserve_rows_order_checkpoint_and_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    frame = _frame()
    shard, evidence, reports = _worker(monkeypatch, tmp_path, frame)
    config = _config(evidence)
    config["params"]["min_child_weight"] = 0
    algorithm._train_loop(config)

    assert shard is not None
    assert shard.calls
    assert all(
        call == {"batch_format": "pandas", "batch_size": 2, "prefetch_batches": 1}
        for call in shard.calls
    )
    assert max(shard.batch_sizes) == 2
    assert 1 in shard.batch_sizes
    assert len(evidence) == len(reports) == 1
    worker = evidence[0]
    assert worker["input_rows"] == {"train": 7}
    assert worker["rows_processed"] == 7
    assert worker["batch_count"] == worker["collective_steps"] == 3
    assert worker["rank"] == 0 and worker["world_size"] == 2
    assert worker["shard_id"] == hashlib.sha256(b"binding:0/2").hexdigest()
    checkpoint = reports[0]["checkpoint"]
    assert checkpoint["features"] == ["b", "a"]
    assert (
        hashlib.sha256(checkpoint["model"]).hexdigest() == worker["model_state_digest"]
    )
    assert reports[0]["metrics"]["training_rounds"] == 3
    restored = xgboost.Booster()
    restored.load_model(bytearray(checkpoint["model"]))
    matrix = xgboost.DMatrix(frame[["b", "a"]].to_numpy(), label=frame["label"])
    baseline = xgboost.train(config["params"], matrix, num_boost_round=3)
    predictions = restored.predict(matrix)
    assert np.ptp(predictions) > 0
    np.testing.assert_allclose(predictions, baseline.predict(matrix))
    swapped = xgboost.DMatrix(frame[["a", "b"]].to_numpy())
    assert not np.allclose(predictions, restored.predict(swapped))
    assert list(tmp_path.iterdir()) == []


def test_selected_checkpoint_meets_held_out_quality_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    splits = quality_data()
    training, validation, held_out = (
        splits[role] for role in ("train", "validation", "test")
    )
    ids = [set(frame["id"]) for frame in splits.values()]
    assert sum(map(len, ids)) == len(set.union(*ids))
    assert all(set(frame["label"]) == {0, 1} for frame in splits.values())
    assert all(
        frame[name].dtype == np.float32
        for frame in splits.values()
        for name in FEATURE_NAMES
    )
    _, evidence, reports = _worker(
        monkeypatch, tmp_path, training, validation=_Shard(validation)
    )
    monkeypatch.setattr(algorithm, "_XGBOOST_BATCH_ROWS", 128)
    config = _config(evidence)
    config.update(
        feature_names=list(FEATURE_NAMES),
        input_roles=["train", "validation"],
        params=dict(MODEL_PARAMS),
        num_boost_round=TRAINING_OPTIONS["num_rounds"],
        early_stopping_rounds=TRAINING_OPTIONS["early_stopping_rounds"],
        maximize=TRAINING_OPTIONS["maximize"],
    )
    algorithm._train_loop(config)

    report = reports[0]
    checkpoint = report["checkpoint"]
    selected = xgboost.Booster(model_file=bytearray(checkpoint["model"]))
    metadata = checkpoint["training"]
    assert selected.num_boosted_rounds() == metadata["best_iteration"] + 1
    assert evidence[0]["input_rows"] == {
        "train": len(training),
        "validation": len(validation),
    }
    matrices = {
        role: xgboost.DMatrix(
            frame[list(FEATURE_NAMES)].to_numpy(), label=frame["label"]
        )
        for role, frame in splits.items()
    }
    reference = xgboost.train(
        dict(MODEL_PARAMS),
        matrices["train"],
        num_boost_round=TRAINING_OPTIONS["num_rounds"],
        evals=[(matrices["validation"], "validation")],
        callbacks=[
            xgboost.callback.EarlyStopping(
                rounds=TRAINING_OPTIONS["early_stopping_rounds"],
                data_name="validation",
                maximize=TRAINING_OPTIONS["maximize"],
                save_best=True,
            )
        ],
        verbose_eval=False,
    )
    probabilities = selected.predict(matrices["test"])
    expected = reference.predict(matrices["test"])
    metrics = quality_metrics(held_out["label"], probabilities)
    assert_quality(metrics)
    assert metrics == pytest.approx(
        quality_metrics(held_out["label"], expected), abs=1e-6
    )
    np.testing.assert_allclose(probabilities, expected, rtol=1e-6, atol=1e-7)


def test_quality_gate_rejects_constant_predictions() -> None:
    held_out = quality_data()["test"]
    metrics = quality_metrics(held_out["label"], np.full(len(held_out), 0.5))
    with pytest.raises(AssertionError, match="held-out log_loss"):
        assert_quality(metrics)


def test_quality_gate_rejects_low_auc_when_log_loss_passes() -> None:
    metrics = quality_metrics([0] * 99 + [1], np.full(100, 0.01))
    with pytest.raises(AssertionError, match="held-out roc_auc"):
        assert_quality(metrics)


@pytest.mark.parametrize("corruption", ["inverted_labels", "exchanged_features"])
def test_quality_gate_rejects_label_and_feature_corruption(corruption: str) -> None:
    splits = quality_data()
    training, held_out = splits["train"], splits["test"]
    labels = training["label"]
    columns = list(FEATURE_NAMES)
    if corruption == "inverted_labels":
        labels = 1 - labels
    else:
        columns.reverse()
    model = xgboost.train(
        dict(MODEL_PARAMS),
        xgboost.DMatrix(training[list(FEATURE_NAMES)].to_numpy(), label=labels),
        num_boost_round=TRAINING_OPTIONS["num_rounds"],
    )
    probabilities = model.predict(xgboost.DMatrix(held_out[columns].to_numpy()))
    with pytest.raises(AssertionError, match="held-out log_loss"):
        assert_quality(quality_metrics(held_out["label"], probabilities))


@pytest.mark.parametrize("prepared", [False, True], ids=["streamed", "prepared"])
def test_worker_preserves_arrow_nulls_as_missing_features(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, prepared: bool
) -> None:
    frame = pd.DataFrame(
        {
            "a": pd.Series([0.0, 1.0, 0.0, 1.0], dtype="float64[pyarrow]"),
            "b": pd.Series([None, None, 0.0, 0.0], dtype="float64[pyarrow]"),
            "label": [1, 1, 0, 0],
        }
    )
    _, evidence, reports = _worker(
        monkeypatch, tmp_path, frame, validation=_Shard(frame)
    )
    config = _config(evidence)
    config["input_roles"] = ["train", "validation"]
    config["params"].update(tree_method="hist", min_child_weight=0)
    if prepared:
        config.update(materialization_path=str(tmp_path), invocation="nullable-input")
        monkeypatch.setattr(
            xgboost.collective, "allreduce", lambda values, _op: values * 2
        )
    algorithm._train_loop(config)

    assert evidence[0]["input_rows"] == {"train": len(frame), "validation": len(frame)}
    restored = xgboost.Booster()
    restored.load_model(bytearray(reports[-1]["checkpoint"]["model"]))
    # Feature b is missing for the first batch and is zero for the second.
    # Both probes have the same feature a, so their scores depend on feature b.
    probes = xgboost.DMatrix(np.array([[np.nan, 0.0], [0.0, 0.0]], dtype=np.float32))
    missing_score, zero_score = restored.predict(probes)
    assert missing_score > zero_score
    assert not list(tmp_path.iterdir())


def test_nonzero_rank_reports_without_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, evidence, reports = _worker(monkeypatch, tmp_path, _frame(), rank=1)
    algorithm._train_loop(_config(evidence))
    assert evidence[0]["rank"] == 1
    assert evidence[0]["input_rows"] == {"train": 7}
    assert reports[0]["checkpoint"] is None
    assert (
        reports[0]["metrics"]["model_state_digest"] == evidence[0]["model_state_digest"]
    )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("rounds", [0, -1, True, 1.5, "3"])
def test_worker_rejects_invalid_rounds_before_reading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rounds: object
) -> None:
    shard, evidence, reports = _worker(monkeypatch, tmp_path, _frame())
    config = {**_config(evidence), "num_boost_round": rounds}
    with pytest.raises(AlgorithmExecutionError, match="num_boost_round"):
        algorithm._train_loop(config)
    assert shard is not None and not shard.calls
    assert not evidence and not reports


@pytest.mark.parametrize("missing", [True, False])
def test_worker_rejects_missing_or_empty_shard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, missing: bool
) -> None:
    frame = None if missing else _frame().iloc[:0]
    _, evidence, reports = _worker(monkeypatch, tmp_path, frame)
    with pytest.raises(AlgorithmExecutionError, match="shard is (missing|empty)"):
        algorithm._train_loop(_config(evidence))
    assert not evidence and not reports
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("column", ["a", "label"])
def test_worker_rejects_missing_columns_without_reporting_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, column: str
) -> None:
    _, evidence, reports = _worker(monkeypatch, tmp_path, _frame().drop(columns=column))
    with pytest.raises(KeyError):
        algorithm._train_loop(_config(evidence))
    assert not evidence and not reports
    assert list(tmp_path.iterdir()) == []


def test_stage_runner_uses_the_same_worker_loop() -> None:
    assert stages._train_loop is algorithm._train_loop


@pytest.mark.parametrize("rounds,patience", [(20, 2), (3, 50)])
def test_validation_selects_a_physical_best_prefix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rounds: int, patience: int
) -> None:
    validation_frame = _frame().iloc[:5].copy()
    validation_frame["label"] = 1 - validation_frame["label"]
    validation = _Shard(validation_frame)
    shard, evidence, reports = _worker(
        monkeypatch, tmp_path, _frame(), validation=validation
    )
    config = _config(evidence)
    config.update(
        input_roles=["train", "validation"],
        num_boost_round=rounds,
        early_stopping_rounds=patience,
        maximize=False,
    )
    config["params"].update(eval_metric="logloss", min_child_weight=0, max_depth=1)
    algorithm._train_loop(config)

    assert shard is not None and shard.calls and validation.calls
    assert max(validation.batch_sizes) == 2 and 1 in validation.batch_sizes
    assert len(evidence) == len(reports) == 1
    assert evidence[0]["input_rows"] == {"train": 7, "validation": 5}
    metadata = reports[0]["checkpoint"]["training"]
    assert metadata["model_rounds"] == metadata["best_iteration"] + 1
    assert metadata["model_rounds"] < metadata["training_rounds"] <= rounds
    assert evidence[0]["collective_steps"] == metadata["training_rounds"]
    assert metadata["selection_metric"] == "validation-logloss"
    assert metadata["maximize"] is False
    assert (
        reports[0]["metrics"]["best_score"]
        < reports[0]["metrics"]["validation-logloss"]
    )
    if patience > rounds:
        assert metadata["training_rounds"] == rounds

    restored = xgboost.Booster()
    restored.load_model(bytearray(reports[0]["checkpoint"]["model"]))
    assert restored.num_boosted_rounds() == metadata["model_rounds"]
    matrix = xgboost.DMatrix(_frame()[["b", "a"]].to_numpy(), label=_frame()["label"])
    last = xgboost.train(
        config["params"], matrix, num_boost_round=metadata["training_rounds"]
    )
    np.testing.assert_allclose(
        restored.predict(matrix),
        last.predict(matrix, iteration_range=(0, metadata["model_rounds"])),
    )
    assert not np.allclose(restored.predict(matrix), last.predict(matrix))
    assert list(tmp_path.iterdir()) == []


def test_validation_is_evaluated_without_entering_training_gradients(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    validation_frame = _frame().copy()
    validation_frame["label"] = 1 - validation_frame["label"]
    _, evidence, reports = _worker(
        monkeypatch, tmp_path, _frame(), validation=_Shard(validation_frame)
    )
    config = _config(evidence)
    config["input_roles"] = ["train", "validation"]
    config["params"]["min_child_weight"] = 0
    algorithm._train_loop(config)
    restored = xgboost.Booster()
    restored.load_model(bytearray(reports[0]["checkpoint"]["model"]))
    matrix = xgboost.DMatrix(_frame()[["b", "a"]].to_numpy(), label=_frame()["label"])
    baseline = xgboost.train(config["params"], matrix, num_boost_round=3)
    np.testing.assert_allclose(restored.predict(matrix), baseline.predict(matrix))
    assert (
        reports[0]["metrics"]["validation-logloss"]
        > reports[0]["metrics"]["train-logloss"]
    )
    assert "best_iteration" not in reports[0]["metrics"]


def test_fixed_round_training_accepts_frozen_multiple_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, evidence, reports = _worker(monkeypatch, tmp_path, _frame())
    config = _config(evidence)
    config["params"]["eval_metric"] = ("logloss", "auc")

    algorithm._train_loop(config)

    assert config["params"]["eval_metric"] == ("logloss", "auc")
    assert reports[0]["metrics"]["training_rounds"] == 3
    assert np.isfinite(reports[0]["metrics"]["train-logloss"])
    assert np.isfinite(reports[0]["metrics"]["train-auc"])


def test_single_parameterized_metric_uses_reported_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    validation = _frame().copy()
    validation["label"] = 1 - validation["label"]
    _, evidence, reports = _worker(
        monkeypatch, tmp_path, _frame(), validation=_Shard(validation)
    )
    config = _config(evidence)
    config.update(
        input_roles=["train", "validation"],
        num_boost_round=5,
        early_stopping_rounds=2,
        maximize=False,
    )
    config["params"].update(eval_metric="error@0.5", min_child_weight=0)
    algorithm._train_loop(config)

    metrics = reports[0]["metrics"]
    metadata = reports[0]["checkpoint"]["training"]
    assert metadata["selection_metric"] == "validation-error"
    assert "validation-error" in metrics
    assert metadata["model_rounds"] == metadata["best_iteration"] + 1


@pytest.mark.parametrize(
    "interval", [pytest.param(0, id="ordinary"), pytest.param(10, id="checkpoint")]
)
@pytest.mark.parametrize(
    "metrics,selection",
    [
        pytest.param(("error", "error@0.5"), "error", id="selected-name"),
        pytest.param(("error", "error@0.5", "auc"), "auc", id="other-name"),
    ],
)
def test_early_stopping_rejects_duplicate_reported_metrics(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    interval: int,
    metrics: tuple[str, ...],
    selection: str,
) -> None:
    validation = _frame().copy()
    validation["label"] = 1 - validation["label"]
    _, evidence, reports = _worker(
        monkeypatch, tmp_path, _frame(), validation=_Shard(validation)
    )
    config = _config(evidence)
    config.update(
        input_roles=["train", "validation"],
        num_boost_round=8,
        early_stopping_rounds=2,
        maximize=False,
        selection_metric=selection,
        checkpoint_interval_rounds=interval,
        invocation="fit",
        plan_id="plan",
    )
    config["params"]["eval_metric"] = metrics
    monkeypatch.setattr(train, "get_checkpoint", lambda: None)

    with pytest.raises(
        AlgorithmExecutionError, match="duplicate reported name 'error'"
    ):
        algorithm._train_loop(config)
    assert not evidence and not reports


@pytest.mark.parametrize(
    "interval", [pytest.param(0, id="ordinary"), pytest.param(10, id="checkpoint")]
)
def test_early_stopping_allows_distinct_parameterized_metric(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, interval: int
) -> None:
    validation = _frame().copy()
    validation["label"] = 1 - validation["label"]
    _, evidence, reports = _worker(
        monkeypatch, tmp_path, _frame(), validation=_Shard(validation)
    )
    config = _config(evidence)
    config.update(
        input_roles=["train", "validation"],
        num_boost_round=3,
        early_stopping_rounds=2,
        maximize=True,
        selection_metric="auc",
        checkpoint_interval_rounds=interval,
        invocation="fit",
        plan_id="plan",
    )
    config["params"]["eval_metric"] = ("error@0.5", "auc")
    monkeypatch.setattr(train, "get_checkpoint", lambda: None)

    algorithm._train_loop(config)
    assert reports[0]["metrics"]["selection_metric"] == "validation-auc"
    assert np.isfinite(reports[0]["metrics"]["validation-error"])


@pytest.mark.parametrize("metrics", [("logloss", "auc"), ("auc", "logloss")])
def test_multiple_metrics_select_logloss_best_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, metrics: tuple[str, str]
) -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(size=(200, 4))
    labels = (values[:, 0] + rng.normal(size=200) * 1.1 > 0).astype(int)
    frame = pd.DataFrame(values, columns=["b", "a", "c", "d"])
    frame["label"] = labels
    training, validation = frame.iloc[:130], frame.iloc[130:]
    _, evidence, reports = _worker(
        monkeypatch, tmp_path, training, validation=_Shard(validation)
    )
    monkeypatch.setattr(algorithm, "_XGBOOST_BATCH_ROWS", 512)
    config = _config(evidence)
    config.update(
        feature_names=["b", "a", "c", "d"],
        input_roles=["train", "validation"],
        num_boost_round=30,
        early_stopping_rounds=5,
        maximize=False,
        selection_metric="logloss",
    )
    config["params"].update(eval_metric=metrics, max_depth=2, eta=0.2)
    algorithm._train_loop(config)

    dtrain = xgboost.DMatrix(training[config["feature_names"]], label=training.label)
    dvalid = xgboost.DMatrix(
        validation[config["feature_names"]], label=validation.label
    )
    history: dict[str, Any] = {}
    native = xgboost.train(
        {**config["params"], "eval_metric": list(metrics)},
        dtrain,
        num_boost_round=30,
        evals=[(dvalid, "validation")],
        evals_result=history,
        callbacks=[
            xgboost.callback.EarlyStopping(
                rounds=5,
                data_name="validation",
                metric_name="logloss",
                maximize=False,
                save_best=True,
            )
        ],
        verbose_eval=False,
    )
    assert np.argmin(history["validation"]["logloss"]) != np.argmax(
        history["validation"]["auc"]
    )
    report = reports[0]
    metadata = report["checkpoint"]["training"]
    assert metadata["selection_metric"] == "validation-logloss"
    assert metadata["training_rounds"] == len(history["validation"]["logloss"]) < 30
    assert metadata["best_iteration"] == native.best_iteration
    assert metadata["best_score"] == native.best_score
    assert np.isfinite(report["metrics"]["validation-logloss"])
    assert np.isfinite(report["metrics"]["validation-auc"])
    model = xgboost.Booster(model_file=bytearray(report["checkpoint"]["model"]))
    np.testing.assert_allclose(model.predict(dvalid), native.predict(dvalid))


def test_worker_uses_explicit_metric_direction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    validation_frame = _frame().copy()
    validation_frame["label"] = 1 - validation_frame["label"]
    _, evidence, reports = _worker(
        monkeypatch, tmp_path, _frame(), validation=_Shard(validation_frame)
    )
    config = _config(evidence)
    config.update(
        input_roles=["train", "validation"],
        num_boost_round=4,
        early_stopping_rounds=1,
        maximize=True,
    )
    config["params"].update(eval_metric="logloss", min_child_weight=0)
    algorithm._train_loop(config)
    metadata = reports[0]["checkpoint"]["training"]
    assert metadata["maximize"] is True
    assert metadata["best_iteration"] == 3
    assert metadata["model_rounds"] == metadata["training_rounds"] == 4
    assert metadata["best_score"] == reports[0]["metrics"]["validation-logloss"]


def test_worker_rejects_early_stopping_without_validation_before_reading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shard, evidence, reports = _worker(monkeypatch, tmp_path, _frame())
    config = _config(evidence)
    config.update(early_stopping_rounds=2, maximize=False)
    config["params"]["eval_metric"] = "logloss"
    with pytest.raises(AlgorithmExecutionError, match="requires validation"):
        algorithm._train_loop(config)
    assert shard is not None and not shard.calls
    assert not evidence and not reports


@pytest.mark.parametrize("validation", [None, _frame().iloc[:0]])
def test_worker_rejects_missing_or_empty_validation_without_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, validation: pd.DataFrame | None
) -> None:
    _, evidence, reports = _worker(
        monkeypatch,
        tmp_path,
        _frame(),
        validation=_Shard(validation) if validation is not None else None,
    )
    config = _config(evidence)
    config["input_roles"] = ["train", "validation"]
    with pytest.raises(
        AlgorithmExecutionError, match="validation.*shard is (missing|empty)"
    ):
        algorithm._train_loop(config)
    assert not evidence and not reports
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "early,no_metrics,selection",
    [
        pytest.param(False, False, None, id="fixed-round"),
        pytest.param(True, False, "multi", id="multi-metric"),
        pytest.param(False, True, None, id="without-metric"),
        pytest.param(True, False, "error@0.5", id="parameterized-single-metric"),
    ],
)
def test_worker_resumes_saved_progress_and_native_patience(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    early: bool,
    no_metrics: bool,
    selection: str | None,
) -> None:
    import shutil

    from ray.train import Checkpoint

    frame = _frame()
    validation_frame = frame.copy()
    validation_frame["label"] = 1 - validation_frame["label"]
    _, evidence, _ = _worker(
        monkeypatch, tmp_path, frame, validation=_Shard(validation_frame)
    )
    config = _config(evidence)
    config.update(
        input_roles=["train", "validation"],
        num_boost_round=20,
        checkpoint_interval_rounds=3 if early else 10,
        invocation="same-fit",
        plan_id="frozen-plan",
    )
    config["params"].update(
        min_child_weight=0,
        max_depth=1,
        **(
            {"disable_default_eval_metric": True}
            if no_metrics
            else {
                "eval_metric": ["logloss", "auc"]
                if selection == "multi"
                else selection or "logloss"
            }
        ),
    )
    if early:
        config.update(early_stopping_rounds=4, maximize=False)
        if selection == "multi":
            config["selection_metric"] = "logloss"
    monkeypatch.setattr(train, "get_checkpoint", lambda: None)
    saved = tmp_path / "committed"

    class Failure(RuntimeError):
        pass

    def fail_after_commit(metrics: Any, *, checkpoint: Any = None) -> None:
        assert metrics[REPORT_KEY]["phase"] == "training"
        with checkpoint.as_directory() as directory:
            shutil.copytree(directory, saved)
        raise Failure("committed Worker failure")

    monkeypatch.setattr(train, "report", fail_after_commit)
    with pytest.raises(Failure):
        algorithm._train_loop(config)
    assert not evidence
    if selection == "multi":
        with pytest.raises(AlgorithmExecutionError, match="checkpoint is invalid"):
            read_checkpoint(
                saved,
                identity=recovery_identity(config, 2),
                rounds=20,
                patience=4,
                maximize=False,
                selection_metric="auc",
            )
    if no_metrics:
        assert (
            json.loads((saved / "recovery_state.json").read_text())["last_metrics"]
            == {}
        )
    reports: list[dict[str, Any]] = []

    def capture(metrics: Any, *, checkpoint: Any = None) -> None:
        if metrics[REPORT_KEY]["phase"] == "final":
            with checkpoint.as_directory() as directory:
                raw = (Path(directory) / "model.ubj").read_bytes()
                full = (Path(directory) / "training.ubj").read_bytes()
                if selection == "error@0.5":
                    shutil.copytree(directory, tmp_path / "final-checkpoint")
            reports.append({"metrics": metrics, "raw": raw, "full": full})

    monkeypatch.setattr(
        train, "get_checkpoint", lambda: Checkpoint.from_directory(saved)
    )
    monkeypatch.setattr(train, "report", capture)
    algorithm._train_loop(config)
    assert len(reports) == 1 and not evidence
    metrics = reports[0]["metrics"]
    if no_metrics:
        assert not any(key.startswith(("train-", "validation-")) for key in metrics)
    start = 3 if early else 10
    assert metrics["resumed_from_round"] == start
    expected_rounds = 5 if early else 20
    assert metrics["training_rounds"] == expected_rounds
    assert metrics["attempt_training_rounds"] == expected_rounds - start
    worker = metrics[REPORT_KEY]["worker"]
    assert worker["input_rows"] == {"train": 7, "validation": 7}
    assert (
        worker["batch_count"] == worker["collective_steps"] == expected_rounds - start
    )
    full = xgboost.Booster(model_file=bytearray(reports[0]["full"]))
    assert full.num_boosted_rounds() == expected_rounds
    matrix = xgboost.DMatrix(frame[["b", "a"]].to_numpy(), label=frame["label"])
    validation = xgboost.DMatrix(
        validation_frame[["b", "a"]].to_numpy(), label=validation_frame["label"]
    )
    native = xgboost.train(
        config["params"],
        matrix,
        num_boost_round=20,
        evals=[(matrix, "train"), (validation, "validation")],
        callbacks=[
            xgboost.callback.EarlyStopping(
                rounds=4,
                data_name="validation",
                metric_name="logloss" if selection == "multi" else None,
                maximize=False,
                save_best=True,
            )
        ]
        if early
        else [],
        verbose_eval=False,
    )
    restored = xgboost.Booster(model_file=bytearray(reports[0]["raw"]))
    assert restored.num_boosted_rounds() == native.num_boosted_rounds()
    np.testing.assert_allclose(restored.predict(matrix), native.predict(matrix))
    if early:
        assert metrics["best_iteration"] == native.best_iteration == 0
        assert metrics["best_score"] == native.best_score
        if selection == "error@0.5":
            assert metrics["selection_metric"] == "validation-error"
            plan = SimpleNamespace(
                plan_id=config["plan_id"],
                runtime=SimpleNamespace(worker_count=2),
                primary_input_binding=SimpleNamespace(
                    feature_names=("b", "a"), label_name="label"
                ),
                input_bindings=SimpleNamespace(
                    bindings=[
                        SimpleNamespace(name=role) for role in config["input_roles"]
                    ]
                ),
                algorithm_config={
                    "model": config["params"],
                    "training": {
                        "num_rounds": 20,
                        "checkpoint_interval_rounds": 3,
                        "early_stopping_rounds": 4,
                        "maximize": False,
                    },
                    "output": {"bundle_uri": str(tmp_path / "bundle")},
                },
            )
            result = algorithm.export_result(
                result=SimpleNamespace(metrics=metrics),
                checkpoint=Checkpoint.from_directory(tmp_path / "final-checkpoint"),
                plan=plan,
                run_id="single-parameterized-metric",
            )
            assert result.metrics["selection_metric"] == "validation-error"


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("phase", ["training", "final"])
def test_worker_restores_final_checkpoint_without_training_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, early: bool, phase: str
) -> None:
    import shutil

    from ray.train import Checkpoint

    frame = _frame()
    validation = frame.copy()
    validation["label"] = 1 - validation["label"]
    _, evidence, _ = _worker(
        monkeypatch, tmp_path, frame, validation=_Shard(validation)
    )
    config = _config(evidence)
    config.update(
        input_roles=["train", "validation"],
        checkpoint_interval_rounds=3,
        invocation="same-fit",
        plan_id="frozen-plan",
        num_boost_round=20 if early else 3,
    )
    config["params"].update(min_child_weight=0, max_depth=1, eval_metric="logloss")
    if early:
        config.update(early_stopping_rounds=2, maximize=False)
    monkeypatch.setattr(train, "get_checkpoint", lambda: None)
    saved = tmp_path / "final"
    initial: list[dict[str, Any]] = []

    def capture_final(metrics: Any, *, checkpoint: Any = None) -> None:
        if metrics[REPORT_KEY]["phase"] == phase:
            with checkpoint.as_directory() as directory:
                shutil.copytree(directory, saved)
        if metrics[REPORT_KEY]["phase"] == "final":
            initial.append(metrics)

    monkeypatch.setattr(train, "report", capture_final)
    algorithm._train_loop(config)
    actual: list[dict[str, Any]] = []
    monkeypatch.setattr(
        train, "get_checkpoint", lambda: Checkpoint.from_directory(saved)
    )
    monkeypatch.setattr(
        train, "report", lambda metrics, **kwargs: actual.append(metrics)
    )
    native_train = xgboost.train
    calls: list[int] = []

    def train_zero(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["num_boost_round"])
        return native_train(*args, **kwargs)

    monkeypatch.setattr(xgboost, "train", train_zero)
    algorithm._train_loop(config)
    assert calls == [0] and len(actual) == 1 and not evidence
    assert actual[0]["attempt_training_rounds"] == 0
    assert actual[0]["resumed_from_round"] == initial[0]["training_rounds"]
    for key in (
        "model_state_digest",
        "training_rounds",
        "model_rounds",
        "validation-logloss",
    ):
        assert actual[0][key] == initial[0][key]
