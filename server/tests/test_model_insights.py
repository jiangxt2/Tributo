"""Validate semantics with known cohorts and bounded explanation data."""

from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tributo_server.insights import summarize
from tributo_server.tributo_platform_worker.evaluation import cohorts, uplift
from tributo_server.tributo_platform_worker.evaluation import summarize as evaluate


def test_effect_groups_and_gain_keep_tied_predictions():
    values = np.array([0.5, 0.5, -0.25, -0.25])
    response = np.array([1, 0, 0, 1])
    treated = np.array([1, 0, 1, 0])
    groups = cohorts(values)
    assert [g["count"] for g in groups] == [2, 2]
    report = uplift(response, values, treated)
    assert report["uplift"] == [[0, 0], [0.5, 0.5], [1, 0]]
    assert report["metrics"]["Qini"] == pytest.approx(0.25)
    assert not uplift(response, values, np.ones(4))


def run_evaluation(tmp_path, table, algorithm, **extra):
    name = "part.parquet"
    pq.write_table(table, tmp_path / name)
    manifest = SimpleNamespace(rows=len(table), fragments=[SimpleNamespace(name=name)])
    tensor = SimpleNamespace(
        tensor_name="cate" if algorithm == "x_learner" else "output", column="score"
    )
    job = SimpleNamespace(
        algorithm=algorithm,
        example=False,
        task_type=None,
        output=tmp_path,
        request=SimpleNamespace(output_binding=SimpleNamespace(tensors=[tensor])),
        label_column="target",
        **extra,
    )
    return evaluate(job, manifest, 1.0)


def test_uplift_needs_unique_ids(tmp_path):
    table = pa.table(
        {
            "score": [0.3, 0.55, 0.8, 0.1],
            "target": [0, 1, 1, 0],
            "treatment": [0, 1, 0, 1],
            "uid": [1, 1, 2, 3],
        }
    )
    report = run_evaluation(
        tmp_path, table, "x_learner", evaluation_id="uid", treatment_column="treatment"
    )
    assert report["unavailable"] and "uplift" not in report


def test_unlabeled_rows_never_count_as_confirmed_negative(tmp_path):
    table = pa.table({"score": [-1.0, 1.0, 0.8, 0.2], "target": [0, 1, 0, 0]})
    result = run_evaluation(tmp_path, table, "pu", class_prior=0.4)
    assert result["pu"]["observed"] == 0.25 and not result["pu"]["independent_truth"]
    assert "pu_auc" in result["metrics"] and "AUC" not in result["metrics"]


def test_explanation_limits_only_after_replaying_stable_transforms():
    from tributo_server.insights import _explanation_input
    from tributo_server.tributo_platform_worker.contracts import PlatformError

    from tributo.data.ingestion import IngestionRequest
    from tributo.data.transform_ir import FilterNotNull, Limit, TransformPipeline

    keep = FilterNotNull(column="signal")
    prediction = IngestionRequest(
        engine="tributo.ray_data",
        source={"type": "parquet", "path": "/demo/test.parquet"},
        transforms=TransformPipeline(steps=(keep,)),
    )
    sample = _explanation_input(prediction, 10)
    assert sample.transforms.steps == (keep, Limit(count=10))
    assert prediction.transforms.steps == (keep,)
    limited = prediction.model_copy(
        update={"transforms": TransformPipeline(steps=(Limit(count=50), keep))}
    )
    with pytest.raises(PlatformError, match="Limit") as error:
        _explanation_input(limited, 10)
    assert error.value.status == 422


def test_explanation_does_not_disclose_values_or_mix_outputs(tmp_path):
    receipt = SimpleNamespace(
        model_digest="a" * 64,
        feature_view="raw",
        output_target="model_output",
        input_rows=1,
        explanation_rows=2,
    )
    rows = [
        {
            "feature_name": "hours",
            "input_id": "user",
            "output_id": str(index),
            "feature_view": "raw",
            "model_digest": receipt.model_digest,
            "output_target": "model_output",
            "feature_value": 11,
            "contribution": float(index - 1),
            "base_value": 0.5,
            "model_output": float(index) - 0.5,
        }
        for index in range(2)
    ]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "part.parquet")
    report = summarize(tmp_path, receipt, False)
    assert report["0"]["importance"] == {"hours": 1.0}
    assert report["1"]["importance"] == {"hours": 0.0}
    assert report["0"]["samples"]["user"]["features"][0]["value"] is None
    pq.write_table(pa.Table.from_pylist(rows[:1]), tmp_path / "extra.parquet")
    with pytest.raises(ValueError, match="membership"):
        summarize(tmp_path, receipt, False)


def test_reject_duplicate_explanation_ids_across_files(tmp_path):
    from tributo_server.insights import _validate_ids
    from tributo_server.tributo_platform_worker.contracts import PlatformError

    parts = [SimpleNamespace(name=f"part{i}.parquet") for i in range(2)]
    for part in parts:
        pq.write_table(pa.table({"id": [1, 2]}), tmp_path / part.name)
    with pytest.raises(PlatformError, match="Duplicate"):
        _validate_ids(tmp_path, SimpleNamespace(fragments=parts), "id")


def test_invalid_role_data_has_a_reason(tmp_path):
    base = {"score": [0.2, 0.3, 0.4], "target": [1, 0, 0], "id": [1, 2, 3]}
    report = run_evaluation(
        tmp_path,
        pa.table({**base, "tr": [1, 1, 1]}),
        "x_learner",
        treatment_column="tr",
        evaluation_id="id",
    )
    assert (
        "both treatment groups" in report["evaluation_reason"]
        and "uplift" not in report
    )
    result = run_evaluation(
        tmp_path,
        pa.table({**base, "truth": [0, 1, 2]}),
        "pu",
        truth_column="truth",
        evaluation_id="id",
        class_prior=0.4,
    )
    assert not result["pu"]["independent_truth"] and "AUC" not in result["metrics"]
    assert "binary" in result["evaluation_reason"]


def test_unknown_submission_keeps_the_original_identity(tmp_path, monkeypatch):
    from tributo_server import insights

    from tributo.explainability.job_runner import explainability_submission_id

    path = tmp_path / "request.json"
    record = {"job": explainability_submission_id(str(path)), "revision": "r"}

    def timeout(*args, **kwargs):
        raise TimeoutError()

    monkeypatch.setattr(insights, "submit_explainability_job", timeout)
    saved = insights._submit(record, path, SimpleNamespace(dashboard="unused"))
    assert (
        saved["revision"] == "r" and saved["job"] == record["job"] and saved["notice"]
    )
