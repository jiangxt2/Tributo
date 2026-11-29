"""Compatibility sink selection for the legacy batch inference facade."""

from __future__ import annotations

from tributo._common.storage_profiles import StorageProfile
from tributo.inference.contracts import (
    ParquetResultSinkRequest,
    ResultSink,
    ResultSinkRequest,
)
from tributo.integrations.sinks import ParquetResultSink


class LegacyStorageProfileResolver:
    """Bind deprecated flat S3 settings only inside the compatibility adapter."""

    def __init__(self, raw: dict[str, str]) -> None:
        self._raw = dict(raw)

    def resolve(self, profile: str | None) -> StorageProfile:
        del profile
        return StorageProfile(
            endpoint=self._raw.get("endpoint"),
            region=self._raw.get("region"),
            access_key_id=self._raw.get("access_key_id"),
            secret_access_key=self._raw.get("secret_access_key"),
        )


def build_legacy_result_sink(
    *,
    output_format: str,
    output_uri: str,
    output_storage_profile: str | None,
    legacy_s3_config: dict[str, str],
    output_compression: str,
    min_rows_per_file: int | None,
) -> tuple[ResultSink, ResultSinkRequest]:
    """Build the historical Parquet sink without inference dispatch."""
    if output_format != "parquet":
        raise ValueError(f"Unsupported result format: {output_format!r}")
    sink_profile = output_storage_profile
    legacy_resolver = None
    if sink_profile is None and legacy_s3_config:
        sink_profile = "legacy-flat-s3-config"
        legacy_resolver = LegacyStorageProfileResolver(legacy_s3_config)

    parquet_sink: ResultSink = ParquetResultSink(storage_resolver=legacy_resolver)
    request = ParquetResultSinkRequest(
        uri=output_uri,
        storage_profile=sink_profile,
        compression=output_compression,
        min_rows_per_file=min_rows_per_file,
    )
    return parquet_sink, request
