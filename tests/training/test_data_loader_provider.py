"""Read canonical training sources through a Ray Dataset handle."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pytest
from pydantic import TypeAdapter, ValidationError

from tributo.data.provider_registry import resolve_provider
from tributo.data.source_config import CanonicalSourceInput
from tributo.training.data_loader import load_ray_dataset_from_source

pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:Tip.*future versions of Ray.*:FutureWarning",
        "ignore::pytest.PytestUnraisableExceptionWarning",
    ),
    pytest.mark.usefixtures("ray_local_runtime"),
]


@pytest.fixture
def parquet_file(tmp_path: Path) -> str:
    table = pa.table({"id": [1, 2], "kind": ["p", "p"]})
    path = tmp_path / "data.parquet"
    pa.parquet.write_table(table, path)
    return str(path)


@pytest.fixture
def csv_file(tmp_path: Path) -> str:
    path = tmp_path / "data.csv"
    path.write_text("id,kind\n3,c\n4,c\n")
    return str(path)


class TestCanonicalLoading:
    def test_source_type_csv_is_real_csv(self, csv_file: str) -> None:
        ds = load_ray_dataset_from_source({"type": "csv", "path": csv_file})
        df = ds.to_pandas()
        assert list(df["kind"]) == ["c", "c"]

    def test_provider_shape_csv_is_real_csv(self, csv_file: str) -> None:
        ds = load_ray_dataset_from_source({"provider": "tributo.csv", "uri": csv_file})
        df = ds.to_pandas()
        assert list(df["kind"]) == ["c", "c"]

    def test_provider_shape_parquet(self, parquet_file: str) -> None:
        ds = load_ray_dataset_from_source(
            {"provider": "tributo.parquet", "uri": parquet_file}
        )
        df = ds.to_pandas()
        assert list(df["id"]) == [1, 2]

    def test_canonical_sql_route_to_clickhouse(self) -> None:
        # Resolution only — no connection is made by normalize/open.
        cfg = TypeAdapter(CanonicalSourceInput).validate_python(
            {"type": "sql", "dialect": "clickhouse", "sql": "SELECT 1"}
        )
        assert resolve_provider(cfg).provider_id == "tributo.clickhouse"

    def test_type_shape_reads_parquet(self, parquet_file: str) -> None:
        ds = load_ray_dataset_from_source({"type": "parquet", "path": parquet_file})
        df = ds.to_pandas()
        assert list(df["id"]) == [1, 2]

    def test_relative_path_resolution(self, tmp_path: Path) -> None:
        table = pa.table({"a": [1]})
        pa.parquet.write_table(table, tmp_path / "rel.parquet")
        ds = load_ray_dataset_from_source(
            {"type": "parquet", "path": "rel.parquet"},
            project_root_path=tmp_path,
        )
        assert ds.count() == 1

    def test_unknown_type_rejected(self) -> None:
        with pytest.raises(ValidationError):
            load_ray_dataset_from_source(
                {"type": "unknown-source", "location": "example"}
            )
