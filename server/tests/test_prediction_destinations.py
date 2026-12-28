"""External delivery uses only the files accepted by the per-attempt manifest."""

import hashlib
import json
from unittest.mock import MagicMock, Mock
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from ray.data.extensions import ArrowTensorArray
from tributo_server.tributo_platform_worker import destinations as dest
from tributo_server.tributo_platform_worker.prediction import (
    Fragment,
    PredictionManifest,
)


@pytest.fixture
def manifest(tmp_path):
    file = tmp_path / (uuid4().hex + ".parquet")
    probabilities = np.array([[0.2487542, 0.7512458], [0.875, 0.125]], dtype=np.float32)
    pq.write_table(
        pa.table(
            {
                "row_id": [1, 2],
                "label": [1, 0],
                "probabilities": ArrowTensorArray.from_numpy(probabilities),
            }
        ),
        file,
    )
    return PredictionManifest(
        rows=2,
        fragments=(
            Fragment(
                name=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest()
            ),
        ),
    )


def test_sql_no_clobber_and_counts(tmp_path, manifest, monkeypatch):
    db = MagicMock()
    cursor = db.__enter__.return_value.cursor.return_value.__enter__.return_value
    cursor.description = [("row_id",), ("label",), ("probabilities",)]
    cursor.fetchone.side_effect = [(1,), None, (2,)]
    monkeypatch.setattr(dest, "_database", lambda target: db)
    target = dest.DorisDestination(
        host="localhost",
        port=19030,
        database="studio",
        table="predicted",
        credential_ref="DORIS",
    )
    with pytest.raises(ValueError, match="empty"):
        dest.deliver(target, tmp_path, manifest)
    cursor.executemany.assert_not_called()
    receipt = dest.deliver(target, tmp_path, manifest)
    assert (
        receipt.rows == 2 and receipt.uri == "doris://localhost:19030/studio/predicted"
    )
    rows = cursor.executemany.call_args.args[1]
    assert [(row_id, label) for row_id, label, _ in rows] == [(1, 1), (2, 0)]
    assert json.loads(rows[0][2]) == pytest.approx([0.2487542, 0.7512458])
    assert json.loads(rows[1][2]) == [0.875, 0.125]


def test_s3_verified_manifest_last(tmp_path, manifest, monkeypatch):
    s3 = Mock()
    part = manifest.fragments[0]
    s3.head_object.return_value = {
        "ContentLength": (tmp_path / part.name).stat().st_size,
        "Metadata": {"sha256": part.sha256},
    }
    monkeypatch.setattr(dest, "_client", lambda target: s3)
    target = dest.S3Destination(bucket="forest", prefix="output/attempt")
    dest.validate_destination(target, ["row_id", "label"])
    s3.head_bucket.assert_called_once_with(Bucket="forest")
    s3.close.assert_called_once()
    receipt = dest.deliver(target, tmp_path, manifest)
    assert receipt.rows == 2 and receipt.uri == "s3://forest/output/attempt/"
    assert [call.kwargs["Key"] for call in s3.put_object.call_args_list] == [
        target.prefix + "/" + part.name,
        target.prefix + "/_manifest.json",
    ]
    assert all(
        call.kwargs["IfNoneMatch"] == "*" for call in s3.put_object.call_args_list
    )
    s3.reset_mock()
    s3.head_object.return_value = {}
    with pytest.raises((ValueError, KeyError)):
        dest.deliver(target, tmp_path, manifest)
    assert s3.put_object.call_count == 1
