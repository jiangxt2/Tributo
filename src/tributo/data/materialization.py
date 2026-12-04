"""Prepare and replay job-scoped input inside its owning worker."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, field_validator

from tributo._common.storage_profiles import StorageProfile
from tributo.data._s3 import resolve_endpoint, resolve_region, to_pyarrow_s3_kwargs
from tributo.util.annotations import PublicAPI

if TYPE_CHECKING:
    import numpy as np
    from pandas import DataFrame
    from pyarrow.fs import FileSystem

logger = logging.getLogger(__name__)


@PublicAPI(stability="alpha")
class InputMaterialization(BaseModel):
    """Temporary storage for one worker's input during a single job."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, hide_input_in_errors=True, strict=True
    )

    path: str = ""

    @field_validator("path")
    @classmethod
    def _scratch_parent(cls, value: str) -> str:
        if value == "" or Path(value).is_absolute():
            return value
        try:
            uri = urlsplit(value)
        except ValueError:
            raise ValueError("Invalid materialization S3 URI") from None
        if (
            uri.scheme != "s3"
            or not uri.netloc
            or uri.username is not None
            or ":" in uri.netloc
            or not uri.path.strip("/")
            or any(part in {".", ".."} for part in uri.path.split("/"))
            or uri.query
            or uri.fragment
        ):
            raise ValueError(
                "materialization path must be an absolute local path "
                "or an S3 URI with a dedicated prefix"
            )
        return f"s3://{uri.netloc}{uri.path.rstrip('/')}"


def materialization_path(config: Mapping[str, Any]) -> str | None:
    """Return the optional scratch parent; an empty path uses worker TMPDIR."""
    if "materialization" not in config:
        return None
    return InputMaterialization.model_validate(config["materialization"]).path


@dataclass(frozen=True)
class PreparedShard:
    """Read-only handle to one completed, worker-owned Parquet shard."""

    path: str
    filesystem: FileSystem
    rows: int
    size_bytes: int

    @cached_property
    def parquet_metadata(self) -> Any:
        from pyarrow.parquet import ParquetFile

        with ParquetFile(self.path, filesystem=self.filesystem) as parquet:
            return parquet.metadata

    def row_group_count(self) -> int:
        return self.parquet_metadata.num_row_groups if self.rows else 0

    def read_numpy_row_group(self, index: int) -> dict[str, np.ndarray]:
        from pyarrow.parquet import ParquetFile

        with ParquetFile(
            self.path, filesystem=self.filesystem, metadata=self.parquet_metadata
        ) as parquet:
            return _numpy_columns(parquet.read_row_group(index))

    def iter_frames(self, batch_size: int) -> Iterator[DataFrame]:
        if not self.rows:
            return
        from pyarrow.parquet import ParquetFile

        with ParquetFile(self.path, filesystem=self.filesystem) as parquet:
            for batch in parquet.iter_batches(batch_size=batch_size):
                yield batch.to_pandas(ignore_metadata=True)


def _numpy_columns(batch: Any) -> dict[str, np.ndarray]:
    import numpy as np
    import pyarrow as pa

    result = {}
    for name, column in zip(batch.schema.names, batch.columns, strict=True):
        if isinstance(column, pa.ChunkedArray):
            column = column.combine_chunks()
        if isinstance(column, pa.FixedShapeTensorArray):
            values = column.to_numpy_ndarray()
        elif pa.types.is_null(column.type):
            values = np.full(len(column), np.nan, dtype=np.float32)
        else:
            values = column.to_numpy(zero_copy_only=False)
        result[name] = values
    return result


@contextmanager
def _scratch_files(
    parent: str, invocation: str, rank: int
) -> Iterator[tuple[FileSystem, str, list[str]]]:
    from pyarrow import fs

    files: list[str] = []
    if not parent.startswith("s3://"):
        with TemporaryDirectory(
            dir=parent or None, prefix=f"tributo-input-{invocation}-{rank}-"
        ) as directory:
            yield fs.LocalFileSystem(), directory, files
        return

    import boto3

    options = to_pyarrow_s3_kwargs()
    filesystem = fs.S3FileSystem(**options, background_writes=False)
    client = boto3.client(
        "s3",
        **StorageProfile(
            endpoint=resolve_endpoint(), region=resolve_region(), path_style=True
        ).to_boto3_kwargs(),
    )
    root = f"{parent[5:]}/tributo-input/{invocation}/{rank}-{uuid4().hex}"
    failed = False
    try:
        yield filesystem, root, files
    except BaseException:
        failed = True
        raise
    finally:
        failures = 0
        for path in files:
            try:
                bucket, key = path.split("/", 1)
                # Arrow's DeleteFile recreates the parent with a directory marker.
                client.delete_object(Bucket=bucket, Key=key)
            except Exception as exc:
                failures += 1
                logger.warning(
                    "Temporary input cleanup failed for invocation %s rank %s: %s",
                    invocation,
                    rank,
                    type(exc).__name__,
                )
        if failures and not failed:
            raise OSError("Temporary S3 input cleanup failed")


@contextmanager
def prepare_shards(
    parent: str,
    invocation: str,
    rank: int,
    shards: Mapping[str, Any],
    batch_size: int,
) -> Iterator[dict[str, PreparedShard]]:
    """Consume each Ray shard once and remove scratch when this scope exits."""
    from pyarrow.parquet import ParquetWriter

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", invocation):
        raise ValueError("Invalid materialization invocation")
    if type(rank) is not int or rank < 0:
        raise ValueError("Invalid materialization worker rank")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", role) for role in shards):
        raise ValueError("Invalid materialization input role")
    with _scratch_files(parent, invocation, rank) as (filesystem, root, files):
        prepared = {}
        for role, shard in shards.items():
            path = f"{root}/{role}.parquet"
            rows = 0
            with ExitStack() as stack:
                writer = None
                for batch in shard.iter_batches(
                    batch_format="pyarrow", batch_size=batch_size, prefetch_batches=1
                ):
                    if not batch.num_rows:
                        continue
                    if writer is None:
                        files.append(path)
                        writer = stack.enter_context(
                            ParquetWriter(path, batch.schema, filesystem=filesystem)
                        )
                    writer.write_table(batch)
                    rows += batch.num_rows
            size_bytes = filesystem.get_file_info(path).size if rows else 0
            if size_bytes is None or (rows > 0 and size_bytes <= 0):
                raise FileNotFoundError("Prepared input shard is missing")
            prepared[role] = PreparedShard(path, filesystem, rows, size_bytes)
        yield prepared
