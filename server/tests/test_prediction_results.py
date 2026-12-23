"""Pin result membership to the completed Ray write tasks."""

import hashlib
from types import SimpleNamespace
from uuid import uuid4

import pyarrow as pa
import pytest
from tributo_server.tributo_platform_worker.prediction import (
    LocalParquetDatasink,
    PredictionManifest,
    PredictionReceipt,
    _commit,
    read_fragments,
)


def test_failed_write_paths_are_excluded_and_manifest_cannot_be_replaced(tmp_path):
    writer = LocalParquetDatasink(tmp_path, "zstd")
    data = [pa.table({"row_id": [1, 2], "prediction": [0.2, 0.5]})]
    abandoned = writer.write(data, None)
    accepted = writer.write(data, None)
    writer.on_write_complete(SimpleNamespace(write_returns=[accepted], num_rows=2))

    assert writer.manifest.fragments == tuple(accepted)
    assert abandoned[0].name != accepted[0].name
    assert (tmp_path / abandoned[0].name).is_file()
    receipt = tmp_path / "receipt.json"
    _commit(receipt, writer.manifest.model_dump_json())
    with pytest.raises(FileExistsError):
        _commit(receipt, "replacement")
    assert receipt.read_text() == writer.manifest.model_dump_json()


@pytest.mark.parametrize(
    ("wrong_id", "rows_written", "failure"),
    [
        (False, 0, None),
        (False, None, None),
        (True, 0, "result ID"),
        (False, 1, "row count"),
    ],
)
def test_prediction_manifest_matches_sink_receipt(
    tmp_path, wrong_id, rows_written, failure
):
    manifest = PredictionManifest(fragments=(), rows=0)
    body = manifest.model_dump_json()
    (tmp_path / "fragments.json").write_text(body)
    digest = hashlib.sha256(body.encode()).hexdigest()
    receipt = PredictionReceipt(
        run_id=uuid4(),
        attempt_id=uuid4(),
        submission_id="submission",
        request_digest="a" * 64,
        model_version=uuid4(),
        status="succeeded",
        fragments_sha256=digest,
        sink={
            "sink_id": "parquet-v1",
            "result_id": "0" * 64 if wrong_id else digest,
            "uri": str(tmp_path),
            "rows_written": rows_written,
        },
    )
    if failure:
        with pytest.raises(ValueError, match=failure):
            read_fragments(tmp_path, receipt)
    else:
        assert read_fragments(tmp_path, receipt) == manifest
