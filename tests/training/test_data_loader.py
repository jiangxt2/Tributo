"""Unit tests for training/data_loader.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from tributo.data import CsvSourceConfig, ParquetSourceConfig, SqlSourceConfig
from tributo.data.ingestion import RayDataHandle
from tributo.exceptions import EngineNotAvailableError, JobConfigurationError
from tributo.training.data_loader import load_ray_dataset_from_source


def test_s3_parquet_uses_ray_ingestion_binding() -> None:
    dataset = MagicMock()
    result = MagicMock(handle=RayDataHandle(dataset))
    with patch(
        "tributo.training.data_loader.open_ingestion", return_value=result
    ) as open_:
        actual = load_ray_dataset_from_source(
            {"type": "parquet", "path": "s3://bucket/data.parquet"}
        )
    request = open_.call_args.args[0]
    source = request.source
    assert isinstance(source, ParquetSourceConfig)
    assert request.engine == "tributo.ray_data"
    assert actual is dataset
    result.close.assert_called_once_with()


def test_s3_csv_uses_ray_ingestion_binding() -> None:
    dataset = MagicMock()
    result = MagicMock(handle=RayDataHandle(dataset))
    with patch(
        "tributo.training.data_loader.open_ingestion", return_value=result
    ) as open_:
        actual = load_ray_dataset_from_source(
            {
                "type": "csv",
                "path": "s3://bucket/data.csv",
                "s3": {"region": "us-east-1"},
            }
        )
    request = open_.call_args.args[0]
    source = request.source
    assert isinstance(source, CsvSourceConfig)
    assert request.engine == "tributo.ray_data"
    assert actual is dataset
    result.close.assert_called_once_with()


def test_relative_project_root_is_anchored_before_file_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = tmp_path / "project"
    source_path = project_dir / "inputs" / "train.parquet"
    source_path.parent.mkdir(parents=True)
    source_path.touch()
    monkeypatch.chdir(tmp_path)
    result = MagicMock(handle=RayDataHandle(MagicMock()))

    with (
        patch("tributo.data._source_paths.find_project_root", return_value=project_dir),
        patch(
            "tributo.training.data_loader.open_ingestion", return_value=result
        ) as open_,
    ):
        load_ray_dataset_from_source(
            {"type": "parquet", "path": "train.parquet"},
            project_root_path=Path("inputs"),
        )

    assert open_.call_args.args[0].source == ParquetSourceConfig(path=str(source_path))


def test_training_loader_rejects_non_ray_handle_and_closes_result() -> None:
    result = MagicMock(handle=MagicMock())
    with (
        patch("tributo.training.data_loader.open_ingestion", return_value=result),
        pytest.raises(
            JobConfigurationError,
            match="requires a RayDataHandle",
        ),
    ):
        load_ray_dataset_from_source(
            {"type": "parquet", "path": "s3://bucket/data.parquet"}
        )

    result.close.assert_called_once_with()


def test_s3_unsupported_format_raises():
    """Unknown source type is rejected by TypeAdapter discriminator."""
    try:
        load_ray_dataset_from_source({"type": "bogus", "path": "s3://bucket/data.orc"})
        raise AssertionError("expected ValidationError")
    except ValidationError:
        pass


def test_doris_requires_independent_ray_doris_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tributo never falls back to its former in-process MySQL reader."""
    import tributo.data.bindings as builtin_bindings

    installed_version = builtin_bindings._distribution_version
    monkeypatch.setattr(builtin_bindings, "_DEFAULT_BINDINGS", None)
    monkeypatch.setattr(
        builtin_bindings,
        "_distribution_version",
        lambda name: None if name == "ray-doris" else installed_version(name),
    )
    with pytest.raises(
        EngineNotAvailableError,
        match=r"ray-doris.*uv sync --locked --extra mysql",
    ):
        load_ray_dataset_from_source(
            {
                "type": "sql",
                "dialect": "doris",
                "table": "events",
                "host": "localhost",
                "port": 9030,
                "database": "db",
                "user": "user",
                "password": "pass",
            }
        )


@pytest.mark.parametrize(
    ("dialect", "query", "params"),
    [
        pytest.param(
            "clickhouse",
            "SELECT id FROM events WHERE id >= %(minimum)s",
            {"minimum": 7},
            id="clickhouse",
        ),
        pytest.param("doris", "SELECT id FROM analytics.events", None, id="doris"),
    ],
)
def test_sql_query_uses_ray_ingestion_gateway(
    dialect: str, query: str, params: dict[str, int] | None
) -> None:
    dataset = MagicMock()
    result = MagicMock(handle=RayDataHandle(dataset))
    with patch(
        "tributo.training.data_loader.open_ingestion", return_value=result
    ) as open_:
        actual = load_ray_dataset_from_source(
            {
                "type": "sql",
                "dialect": dialect,
                "database": "analytics",
                "sql": query,
                "params": params,
            }
        )

    request = open_.call_args.args[0]
    assert isinstance(request.source, SqlSourceConfig)
    assert request.source.dialect == dialect
    assert request.source.sql == query
    assert request.source.params == params
    assert request.engine == "tributo.ray_data"
    assert actual is dataset
    result.close.assert_called_once_with()


def test_postgresql_raw_sql_has_structured_source_migration_error() -> None:
    with pytest.raises(JobConfigurationError, match="structured 'table' source"):
        load_ray_dataset_from_source(
            {
                "type": "sql",
                "dialect": "postgresql",
                "sql": "SELECT * FROM events",
            }
        )


def test_mysql_has_explicit_migration_error() -> None:
    with pytest.raises(JobConfigurationError, match="MySQL is unsupported"):
        load_ray_dataset_from_source(
            {
                "type": "sql",
                "dialect": "mysql",
                "sql": "SELECT * FROM events",
            }
        )
