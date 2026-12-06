"""Tests for canonical source configuration and projection."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tributo.data.provider import DataSourceProvider, ResolvedSource
from tributo.data.provider_registry import register_provider, unregister_provider
from tributo.data.source_config import (
    CanonicalSourceInput,
    CsvSourceConfig,
    IcebergSourceConfig,
    ParquetSourceConfig,
    ProviderSourceConfig,
    RayReadTaskOptions,
    SqlPartitioning,
    SqlSourceConfig,
    apply_source_projection,
    source_projection,
)


class _ProjectionPluginProvider(DataSourceProvider):
    provider_id = "example.hive"
    projection_option_name = "projected_columns"

    def normalize(self, source: CanonicalSourceInput) -> ResolvedSource:
        return ResolvedSource(
            provider_id=self.provider_id,
            canonical_uri="hive://catalog/analytics/events",
        )


def test_source_configuration_reprs_hide_runtime_payloads() -> None:
    sources = (
        SqlSourceConfig(
            dialect="clickhouse",
            user="sensitive-user",
            password="top-secret",
            sql="SELECT 'business-secret'",
        ),
        IcebergSourceConfig(
            catalog="catalog",
            table="analytics.events",
            catalog_properties={"rest.token": "catalog-secret"},
            s3={"secret_access_key": "iceberg-secret"},
        ),
        ProviderSourceConfig(
            provider="third.party",
            uri="custom://source",
            options={"password": "provider-secret"},
        ),
    )

    rendered = " ".join(repr(source) for source in sources)
    for secret in (
        "sensitive-user",
        "top-secret",
        "business-secret",
        "catalog-secret",
        "iceberg-secret",
        "provider-secret",
    ):
        assert secret not in rendered


class TestSqlPartitioning:
    def test_existing_column_shape_defaults_to_parallel(self) -> None:
        partitioning = SqlPartitioning(column="id", num_partitions=4)

        assert partitioning.mode == "parallel"

    @pytest.mark.parametrize(
        "value",
        [
            {"mode": "parallel"},
            {"mode": "auto", "column": "id"},
            {"mode": "single", "num_partitions": 2},
        ],
    )
    def test_inconsistent_partitioning_mode_fails_closed(
        self, value: dict[str, object]
    ) -> None:
        with pytest.raises(ValidationError):
            SqlPartitioning.model_validate(value)


class TestRayReadTaskOptions:
    def test_doris_options_accept_the_supported_strict_subset(self) -> None:
        options = RayReadTaskOptions(
            num_cpus=1.5,
            scheduling_strategy="SPREAD",
            max_retries=3,
        )

        assert options.model_dump() == {
            "num_cpus": 1.5,
            "scheduling_strategy": "SPREAD",
            "max_retries": 3,
        }

    @pytest.mark.parametrize(
        "value",
        [
            {"num_cpus": True},
            {"num_cpus": 0},
            {"num_cpus": "1"},
            {"num_cpus": float("inf")},
            {"num_cpus": float("-inf")},
            {"num_cpus": float("nan")},
            {"scheduling_strategy": "DEFAULT"},
            {"max_retries": -1},
            {"max_retries": "3"},
            {"resources": {"olap_worker": 1}},
        ],
    )
    def test_unsupported_values_fail_closed(self, value: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            RayReadTaskOptions.model_validate(value)

    def test_doris_only_fields_are_rejected_for_other_sql_dialects(self) -> None:
        with pytest.raises(ValidationError, match="only valid for Doris"):
            SqlSourceConfig(
                dialect="clickhouse",
                table="events",
                tablet_size=100,
            )

    def test_doris_source_config_serializes_task_options_without_credentials(
        self,
    ) -> None:
        source = SqlSourceConfig(
            dialect="doris",
            table="events",
            tablet_size=100,
            on_query_plan_error="error",
            ray_remote_args=RayReadTaskOptions(
                num_cpus=1,
                scheduling_strategy="SPREAD",
                max_retries=0,
            ),
        )

        assert source.ray_remote_args is not None
        assert source.ray_remote_args.scheduling_strategy == "SPREAD"
        assert "password" not in repr(source)

    def test_doris_task_options_are_immutable_after_validation(self) -> None:
        options = RayReadTaskOptions(max_retries=0)

        with pytest.raises(ValidationError):
            options.max_retries = 1


class TestPydanticValidation:
    """Pydantic model validation for SourceConfig types."""

    def test_parquet_requires_path(self) -> None:
        with pytest.raises(ValidationError):
            ParquetSourceConfig(path="")  # type: ignore[arg-type]

    def test_sql_requires_dialect(self) -> None:
        with pytest.raises(ValidationError):
            SqlSourceConfig(dialect="unknown")  # type: ignore[arg-type]

    def test_csv_requires_path(self) -> None:
        with pytest.raises(ValidationError):
            CsvSourceConfig(path="")  # type: ignore[arg-type]


class TestSourceProjection:
    """Provider-native projection helpers."""

    def test_sql_projection_is_preserved(self) -> None:
        source = SqlSourceConfig(
            dialect="clickhouse",
            sql="SELECT * FROM events",
            columns=["id", "score"],
        )
        assert source_projection(source) == ["id", "score"]
        narrowed = apply_source_projection(source, ["score"])
        assert isinstance(narrowed, SqlSourceConfig)
        assert narrowed.columns == ["score"]

    def test_projection_outside_existing_columns_fails(self) -> None:
        source = ParquetSourceConfig(path="data.parquet", columns=["id"])
        with pytest.raises(ValueError, match="outside the configured"):
            apply_source_projection(source, ["missing"])

    def test_provider_projection_uses_native_option(self) -> None:
        source = ProviderSourceConfig(
            provider="tributo.parquet",
            uri="data.parquet",
        )
        projected = apply_source_projection(source, ["text"])
        assert isinstance(projected, ProviderSourceConfig)
        assert projected.options == {"columns": ["text"]}

    def test_third_party_projection_metadata_avoids_consumer_changes(self) -> None:
        register_provider(_ProjectionPluginProvider)
        try:
            source = ProviderSourceConfig(
                provider="example.hive",
                uri="hive://catalog/analytics/events",
            )

            projected = apply_source_projection(source, ["id", "score"])

            assert source_projection(projected) == ["id", "score"]
            assert projected.options == {"projected_columns": ["id", "score"]}
        finally:
            unregister_provider("example.hive")

    @pytest.mark.parametrize(
        "provider",
        ["tributo.postgresql", "postgresql"],
    )
    def test_provider_projection_covers_sql_and_table_bindings(
        self, provider: str
    ) -> None:
        source = ProviderSourceConfig(provider=provider, uri="source://target")

        projected = apply_source_projection(source, ["id"])

        assert isinstance(projected, ProviderSourceConfig)
        assert projected.options == {"columns": ["id"]}
