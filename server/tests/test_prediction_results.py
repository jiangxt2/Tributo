"""Pin result membership to the completed Ray write tasks."""

from types import SimpleNamespace

import pyarrow as pa
import pytest
from tributo_server.tributo_platform_worker.prediction import (
    LocalParquetDatasink,
    _commit,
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
