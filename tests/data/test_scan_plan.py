"""Versioned engine-neutral scan plan contract tests."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, MutableMapping, cast

import pytest

from tributo.data.scan_plan import (
    AsOfVersionRef,
    CatalogTableRef,
    ConsistencyRequirement,
    FileDiscoveryMode,
    FileDiscoveryStrategy,
    FileScan,
    NumericVersionRef,
    ParameterizedQuery,
    PartitioningKind,
    PartitioningRule,
    ScanKind,
    SnapshotVersionRef,
    SourceCapability,
    SqlPredicate,
    SqlPredicateOperator,
    SqlScan,
    SqlShardMode,
    SqlShardRequirement,
    SqlTableRead,
    TableScan,
    TagVersionRef,
    UriTableRef,
    logical_scan_plan_to_dict,
)


def test_file_scan_is_deeply_immutable() -> None:
    plan = FileScan(
        provider_id="tributo.parquet",
        connector_id="parquet",
        uri="s3://bucket/input.parquet",
        filesystem_id="s3",
        options={"columns": ["id"], "partition": {"year": 2026}},
    )

    assert plan.scan_kind is ScanKind.FILE
    assert plan.options["columns"] == ("id",)
    nested = cast(MutableMapping[str, Any], plan.options["partition"])
    with pytest.raises(TypeError):
        nested["year"] = 2027
    with pytest.raises(FrozenInstanceError):
        plan.__setattr__("uri", "s3://other/input.parquet")


def test_file_scan_encoding_preserves_discovery_partitioning_and_capabilities() -> None:
    plan = FileScan(
        provider_id="tributo.parquet",
        connector_id="parquet",
        uri="s3://bucket/year=*/input.parquet",
        filesystem_id="s3",
        discovery=FileDiscoveryStrategy(
            mode=FileDiscoveryMode.GLOB,
            recursive=True,
            extensions=(".parquet",),
        ),
        partitioning=PartitioningRule(
            kind=PartitioningKind.HIVE, field_names=("year",)
        ),
        options={"columns": ["id"]},
    )

    encoded = logical_scan_plan_to_dict(plan)

    assert encoded["discovery"] == {
        "mode": "glob",
        "recursive": True,
        "extensions": [".parquet"],
    }
    assert encoded["partitioning"] == {"kind": "hive", "field_names": ["year"]}
    assert encoded["options"] == {"columns": ["id"]}
    assert encoded["required_capabilities"] == ["partition_pruning", "projection"]
    assert plan.required_capabilities == frozenset(
        {SourceCapability.PROJECTION, SourceCapability.PARTITION_PRUNING}
    )


def test_scan_encoding_preserves_typed_options_and_v1_field_order() -> None:
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    plan = FileScan(
        provider_id="tributo.parquet",
        connector_id="parquet",
        uri="/tmp/input.parquet",
        filesystem_id="local",
        options={"timestamp": timestamp, "amount": Decimal("1.20")},
    )

    encoded = logical_scan_plan_to_dict(plan)

    assert list(encoded) == [
        "scan_kind",
        "version",
        "provider_id",
        "connector_id",
        "required_capabilities",
        "options",
        "input_schema_fingerprint",
        "uri",
        "filesystem_id",
        "discovery",
        "partitioning",
    ]
    assert encoded["options"] == {"timestamp": timestamp, "amount": Decimal("1.20")}


def test_structured_sql_scan_encoding_and_capabilities() -> None:
    plan = SqlScan(
        provider_id="tributo.postgresql",
        connector_id="postgresql",
        target=SqlTableRead(
            catalog="warehouse",
            schema="public",
            table="events",
            projection=("id", "score"),
            predicates=(
                SqlPredicate("score", SqlPredicateOperator.GTE, (0.5,)),
                SqlPredicate("deleted_at", SqlPredicateOperator.IS_NULL),
            ),
        ),
        sharding=SqlShardRequirement(
            mode=SqlShardMode.PARALLEL,
            columns=("id",),
            target_partitions=8,
        ),
        consistency=ConsistencyRequirement.STATEMENT,
    )

    encoded = logical_scan_plan_to_dict(plan)

    assert encoded["target"] == {
        "type": "table",
        "catalog": "warehouse",
        "schema": "public",
        "table": "events",
        "projection": ["id", "score"],
        "predicates": [
            {"column": "score", "operator": "gte", "values": [0.5]},
            {"column": "deleted_at", "operator": "is_null", "values": []},
        ],
    }
    assert encoded["sharding"] == {
        "mode": "parallel",
        "columns": ["id"],
        "target_partitions": 8,
    }
    assert encoded["consistency"] == "statement_consistent"
    assert plan.required_capabilities == frozenset(
        {SourceCapability.PROJECTION, SourceCapability.PREDICATE_PUSHDOWN}
    )


def test_automatic_sql_sharding_encoding() -> None:
    plan = SqlScan(
        provider_id="tributo.clickhouse",
        connector_id="clickhouse",
        target=SqlTableRead(schema="analytics", table="events"),
        sharding=SqlShardRequirement(
            mode=SqlShardMode.AUTO,
            target_partitions=8,
        ),
    )

    encoded = logical_scan_plan_to_dict(plan)

    assert encoded["sharding"] == {
        "mode": "auto",
        "columns": [],
        "target_partitions": 8,
    }


@pytest.mark.parametrize(
    ("version_ref", "expected"),
    [
        pytest.param(
            SnapshotVersionRef(123),
            {"type": "snapshot", "snapshot_id": 123},
            id="snapshot",
        ),
        pytest.param(
            NumericVersionRef(7), {"type": "version", "version": 7}, id="version"
        ),
        pytest.param(
            TagVersionRef("production"), {"type": "tag", "tag": "production"}, id="tag"
        ),
        pytest.param(
            AsOfVersionRef(datetime(2026, 8, 5, tzinfo=UTC)),
            {"type": "as_of", "timestamp": "2026-08-05T00:00:00+00:00"},
            id="as-of",
        ),
    ],
)
def test_uri_table_scan_encoding(version_ref: Any, expected: dict[str, Any]) -> None:
    plan = TableScan(
        provider_id="example.table",
        connector_id="example-table",
        table=UriTableRef("s3://bucket/features.data"),
        version_ref=version_ref,
    )

    encoded = logical_scan_plan_to_dict(plan)

    assert encoded["table"] == {"type": "uri", "uri": "s3://bucket/features.data"}
    assert encoded["version_ref"] == expected
    assert plan.required_capabilities == frozenset({SourceCapability.SNAPSHOT})


def test_catalog_table_reference_is_not_reduced_to_a_file_path() -> None:
    plan = TableScan(
        provider_id="tributo.iceberg",
        connector_id="iceberg",
        table=CatalogTableRef("hive", ("analytics",), "events"),
    )

    encoded = logical_scan_plan_to_dict(plan)

    assert encoded["table"] == {
        "type": "catalog",
        "catalog_id": "hive",
        "namespace": ["analytics"],
        "table": "events",
    }


@pytest.mark.parametrize("storage_format_id", ["parquet", "orc", "iceberg"])
def test_hive_catalog_storage_format_hint_encoding(
    storage_format_id: str,
) -> None:
    plan = TableScan(
        provider_id="example.hive",
        connector_id="hive",
        table=CatalogTableRef("hive", ("analytics",), "events"),
        storage_format_id=storage_format_id,
        required_capabilities=frozenset({SourceCapability.PARTITION_PRUNING}),
    )

    encoded = logical_scan_plan_to_dict(plan)

    assert encoded["storage_format_id"] == storage_format_id


def test_table_scan_omits_absent_storage_format_for_v1_compatibility() -> None:
    plan = TableScan(
        provider_id="tributo.iceberg",
        connector_id="iceberg",
        table=CatalogTableRef("hive", ("analytics",), "events"),
    )

    assert "storage_format_id" not in logical_scan_plan_to_dict(plan)


def test_parameterized_query_encoding_uses_digest_only() -> None:
    plan = SqlScan(
        provider_id="tributo.doris",
        connector_id="doris",
        target=ParameterizedQuery("a" * 64),
        required_capabilities=frozenset({SourceCapability.SQL_QUERY}),
    )

    encoded = logical_scan_plan_to_dict(plan)

    assert encoded["target"] == {
        "type": "parameterized_query",
        "query_digest": "a" * 64,
    }
    assert encoded["required_capabilities"] == ["sql_query"]


def test_unknown_file_scan_version_fails_closed() -> None:
    with pytest.raises(ValueError, match="Unsupported FileScan version"):
        FileScan(
            provider_id="tributo.parquet",
            connector_id="parquet",
            uri="/tmp/input.parquet",
            filesystem_id="local",
            version=2,
        )


def test_file_discovery_requires_boolean_recursive_flag() -> None:
    with pytest.raises(ValueError, match="recursive must be a bool"):
        FileDiscoveryStrategy(recursive="false")


def test_scan_plan_rejects_credentials_and_engine_objects() -> None:
    with pytest.raises(ValueError, match="credential field"):
        FileScan(
            provider_id="tributo.parquet",
            connector_id="parquet",
            uri="s3://bucket/input.parquet",
            filesystem_id="s3",
            options={"secret_access_key": "hidden"},
        )
    with pytest.raises(ValueError, match="engine-neutral"):
        FileScan(
            provider_id="tributo.parquet",
            connector_id="parquet",
            uri="/tmp/input.parquet",
            filesystem_id="local",
            options={"filesystem": object()},
        )


def test_sql_predicate_rejects_non_finite_float() -> None:
    with pytest.raises(ValueError, match="finite"):
        SqlPredicate("score", SqlPredicateOperator.EQ, (float("nan"),))


def test_sql_contract_rejects_runtime_type_coercion() -> None:
    with pytest.raises(ValueError, match="scalar"):
        SqlPredicate("score", SqlPredicateOperator.EQ, ([1],))
    with pytest.raises(ValueError, match="projection"):
        SqlTableRead(table="events", projection=(1,))
    with pytest.raises(ValueError, match="positive integer"):
        SqlShardRequirement(
            mode=SqlShardMode.PARALLEL,
            columns=("id",),
            target_partitions=True,
        )
    with pytest.raises(ValueError, match="shard columns.*duplicates"):
        SqlShardRequirement(
            mode=SqlShardMode.PARALLEL,
            columns=("id", "id"),
            target_partitions=2,
        )
    with pytest.raises(ValueError, match="at least one shard column"):
        SqlShardRequirement(
            mode=SqlShardMode.PARALLEL,
            target_partitions=2,
        )
    with pytest.raises(ValueError, match="cannot declare shard columns"):
        SqlShardRequirement(
            mode=SqlShardMode.AUTO,
            columns=("id",),
        )


def test_catalog_namespace_may_repeat_segments() -> None:
    reference = CatalogTableRef("hive", ("analytics", "analytics"), "events")

    assert reference.namespace == ("analytics", "analytics")


def test_sequence_contracts_do_not_split_strings_into_characters() -> None:
    with pytest.raises(ValueError, match="sequence"):
        SqlPredicate("kind", SqlPredicateOperator.EQ, "x")
    with pytest.raises(ValueError, match="sequence"):
        SqlTableRead(table="events", projection="id")
    with pytest.raises(ValueError, match="sequence"):
        CatalogTableRef("hive", "analytics", "events")


@pytest.mark.parametrize("value", ["A" * 64, "0" * 63, "z" * 64])
def test_parameterized_query_requires_canonical_digest(value: str) -> None:
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        ParameterizedQuery(value)
