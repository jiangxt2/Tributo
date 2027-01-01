"""Shared helpers for thin Ray native write bindings.

File writes and table commits are delegated to Ray Data and PyIceberg.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from tributo._common.ray_options import native_options
from tributo.data._s3 import (
    merge_iceberg_properties,
    to_pyarrow_s3_kwargs,
)
from tributo.data.contracts.modes import WriteMode
from tributo.data.runtime_credentials import coerce_s3_runtime
from tributo.data.writing.contracts import (
    WriteAmbiguousError,
    WriteCapabilityError,
    WriteDescriptor,
    WriteReceipt,
)

if TYPE_CHECKING:
    import pyarrow.fs
    import ray.data
    from pyiceberg.catalog import Catalog

_logger = logging.getLogger(__name__)


def descriptor(
    *,
    engine_id: str,
    target_kind: str,
    binding_id: str,
    engine_version_spec: str,
    dependency_distributions: tuple[str, ...] = (),
    capabilities: Any,
    installation_hint: str | None = None,
) -> WriteDescriptor:
    """Build the stable descriptor shared by ``describe`` and registration."""
    from tributo import __version__

    return WriteDescriptor(
        engine_id=engine_id,
        target_kind=target_kind,
        binding_id=binding_id,
        engine_version_spec=engine_version_spec,
        binding_distribution="tributo",
        binding_distribution_version=__version__,
        dependency_distributions=dependency_distributions,
        capabilities=capabilities,
        installation_hint=installation_hint,
    )


def runtime_s3(runtime_options: Mapping[str, Any]) -> Any | None:
    """Return the approved native S3 runtime object, if one was supplied."""
    value = runtime_options.get("s3")
    if value is None:
        return None
    try:
        return coerce_s3_runtime(value)
    except ValueError:
        raise WriteCapabilityError("runtime s3 configuration is invalid") from None


def is_s3_target(target: str) -> bool:
    """Return whether a target is an S3 URI."""
    return urlsplit(target).scheme.lower() == "s3"


def native_path(target: str) -> str:
    """Convert a URI target to the path form expected by Ray file writers."""
    parsed = urlsplit(target)
    if parsed.scheme.lower() == "s3":
        return f"{parsed.netloc}{parsed.path}".lstrip("/")
    if parsed.scheme.lower() == "file":
        return unquote(parsed.path)
    return target


def ray_filesystem(
    runtime_options: Mapping[str, Any], *, required: bool = False
) -> Any | None:
    """Build Ray's accepted PyArrow filesystem for an S3 target."""
    if runtime_s3(runtime_options) is None and not required:
        return None
    import pyarrow.fs as pafs

    return pafs.S3FileSystem(**to_pyarrow_s3_kwargs(runtime_s3(runtime_options)))


def iceberg_context(
    runtime_options: Mapping[str, Any], target: str
) -> tuple[str, str, dict[str, str]]:
    """Resolve the catalog control-plane inputs without writing data."""
    raw_properties = runtime_options.get("catalog_properties", {})
    if not isinstance(raw_properties, Mapping):
        raise WriteCapabilityError("catalog_properties must be a mapping")
    properties = {str(key): str(value) for key, value in raw_properties.items()}
    catalog_name = str(runtime_options.get("catalog_name") or "default")
    table_identifier = str(runtime_options.get("table_identifier") or target)
    merged = merge_iceberg_properties(properties, source=runtime_s3(runtime_options))
    return catalog_name, table_identifier, merged


def iceberg_create_options(
    options: Mapping[str, Any], runtime_options: Mapping[str, Any]
) -> tuple[str | None, dict[str, str]]:
    """Validate the supported unpartitioned, unsorted table creation options."""
    create_kwargs = options.get("create_kwargs", {})
    if not isinstance(create_kwargs, Mapping) or set(create_kwargs) - {
        "location",
        "properties",
    }:
        raise WriteCapabilityError(
            "Iceberg create_kwargs supports only location and properties"
        )
    location = create_kwargs.get("location", runtime_options.get("location"))
    if location is not None and (not isinstance(location, str) or not location.strip()):
        raise WriteCapabilityError("Iceberg table location must be a non-empty string")
    properties = create_kwargs.get("properties", {})
    if not isinstance(properties, Mapping) or any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in properties.items()
    ):
        raise WriteCapabilityError(
            "Iceberg table properties must map strings to strings"
        )
    return location, dict(properties)


def create_iceberg_table(
    dataset: ray.data.Dataset,
    catalog: Catalog,
    identifier: str,
    *,
    location: str | None,
    table_properties: dict[str, str],
    snapshot_properties: dict[str, str],
    ray_remote_args: dict[str, Any] | None = None,
) -> None:
    """Write one Ray graph and publish the new table with its first snapshot."""
    import pyarrow as pa
    import pyarrow.fs as pafs
    import pyarrow.parquet as pq
    from pyiceberg.exceptions import CommitFailedException, TableAlreadyExistsError
    from pyiceberg.io.pyarrow import PyArrowFileIO
    from pyiceberg.table import DOWNCAST_NS_TIMESTAMP_TO_US_ON_WRITE
    from pyiceberg.utils.config import Config

    parquet_options: dict[str, Any] = {}
    if Config().get_bool(DOWNCAST_NS_TIMESTAMP_TO_US_ON_WRITE):
        parquet_options.update(coerce_timestamps="us", allow_truncated_timestamps=True)

    data_location = table_properties.get("write.data.path")
    if not data_location:
        if location is None:
            namespace = catalog.namespace_from(identifier)
            namespace_location = catalog.load_namespace_properties(namespace).get(
                "location"
            )
            if not namespace_location:
                warehouse = catalog.properties.get("warehouse")
                if not warehouse:
                    raise WriteCapabilityError(
                        "Iceberg creation requires a table location, namespace location, or warehouse"
                    )
                namespace_location = f"{warehouse.rstrip('/')}/{'.'.join(namespace)}"
            location = f"{namespace_location.rstrip('/')}/{catalog.table_name_from(identifier)}"
        data_location = f"{location.rstrip('/')}/data"
    staging_uri = f"{data_location.rstrip('/')}/tributo-data/{uuid4().hex}"
    file_io = PyArrowFileIO(catalog.properties)
    scheme, authority, path = file_io.parse_location(staging_uri, catalog.properties)
    if scheme not in {"file", "s3", "s3a", "s3n"}:
        raise WriteCapabilityError("Iceberg creation requires a local or S3 data path")
    filesystem = file_io.fs_by_scheme(scheme, authority)
    try:
        dataset.write_parquet(
            path,
            **native_options(
                "write_parquet",
                {},
                {
                    "filesystem": filesystem,
                    "ray_remote_args": ray_remote_args or {},
                    **parquet_options,
                },
                io="connector",
            ),
        )
        files = filesystem.get_file_info(pafs.FileSelector(path, allow_not_found=True))
        file_paths: list[str] = []
        schemas: list[pa.Schema] = []
        rows = 0
        for info in files:
            if info.type != pafs.FileType.File or not info.path.endswith(".parquet"):
                continue
            with filesystem.open_input_file(info.path) as source:
                footer = pq.read_metadata(source)
            rows += footer.num_rows
            schemas.append(footer.schema.to_arrow_schema())
            file_paths.append(f"{scheme}://{info.path}")
        if rows == 0:
            raise WriteCapabilityError(
                "Iceberg creation requires at least one output row"
            )
        schema = pa.unify_schemas(schemas, promote_options="permissive")
        transaction = catalog.create_table_transaction(
            identifier,
            schema=schema,
            location=location,
            properties=table_properties,
        )
        transaction.add_files(
            file_paths,
            snapshot_properties=snapshot_properties,
            check_duplicate_files=False,
        )
    except Exception:
        _discard_iceberg_write(filesystem, path)
        raise

    try:
        transaction.commit_transaction()
    except (CommitFailedException, TableAlreadyExistsError):
        _discard_iceberg_write(filesystem, path)
        raise
    except Exception as exc:
        # The catalog might have committed before the response was lost. The
        # files can already belong to the table, so leave them in place.
        raise WriteAmbiguousError(
            "Iceberg create commit outcome could not be confirmed",
            source_error_type=type(exc).__name__,
        ) from None


def _discard_iceberg_write(filesystem: pyarrow.fs.FileSystem, path: str) -> None:
    """Discard the unique output directory after a confirmed failed write."""
    try:
        filesystem.delete_dir(path)
    except FileNotFoundError:
        pass
    except Exception as exc:
        _logger.warning("Iceberg output cleanup failed (%s)", type(exc).__name__)


def write_receipt(
    *,
    plan: Any,
    binding_id: str,
    native_api: str,
) -> WriteReceipt:
    """Create the minimum reliable receipt after a blocking native call."""
    return WriteReceipt(
        request_digest=plan.request_digest,
        engine_id=plan.engine_id,
        binding_id=binding_id,
        target_kind=plan.target_kind,
        target_ref=plan.target,
        mode=plan.mode,
        committed=True,
        diagnostics=(native_api,),
    )


def ray_mode(mode: WriteMode) -> Any:
    """Map the public mode to Ray's public SaveMode enum."""
    from ray.data import SaveMode

    return SaveMode(mode.value)
