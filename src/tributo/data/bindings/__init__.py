"""Built-in thin bindings for public Ray Data reader APIs."""

from __future__ import annotations

import importlib
import importlib.metadata
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

from tributo._common.runtime_versions import RAY_VERSION_SPEC
from tributo.data.engine_binding import (
    BindingDescriptor,
    BindingKey,
    BindingPlanConstraints,
    EngineBindings,
)
from tributo.data.ingestion import ReadHint
from tributo.data.scan_plan import ScanKind, SourceCapability
from tributo.exceptions import EngineNotAvailableError

_DEFAULT_BINDINGS: EngineBindings | None = None
_DEFAULT_BINDINGS_LOCK = threading.Lock()
_RAY_VERSION_SPEC = RAY_VERSION_SPEC
_RAY_INSTALL_HINT = f"pip install 'ray[default,serve,tune]{RAY_VERSION_SPEC}'"
_DATA_INSTALL_HINT = "pip install 'tributo[data]'"
_RAY_CLICKHOUSE_INSTALL_HINT = (
    "Install ray-clickhouse: uv sync --locked --extra clickhouse"
)
_RAY_DORIS_INSTALL_HINT = (
    "Install ray-doris: "
    "uv sync --locked --extra mysql; use --extra doris-flight for Flight"
)
_RAY_HIVE_INSTALL_HINT = "Install ray-hive: uv sync --locked --extra hive-ray"
_POSTGRESQL_INSTALL_HINT = "pip install 'tributo[postgresql]'"


@dataclass(frozen=True)
class _BuiltinBinding:
    key: BindingKey
    module: str
    class_name: str
    capabilities: frozenset[SourceCapability]
    install_hint: str
    distribution: str = "tributo"
    dependencies: tuple[str | tuple[str, str], ...] = ()
    constraints: BindingPlanConstraints = BindingPlanConstraints()
    hints: frozenset[ReadHint] = frozenset()


_PROJECTION = frozenset({SourceCapability.PROJECTION})
_FILTER = frozenset({SourceCapability.PROJECTION, SourceCapability.PREDICATE_PUSHDOWN})
_FILE_CONSTRAINTS = BindingPlanConstraints(
    filesystem_ids=frozenset({"local", "file", "s3"})
)
_HDFS_CONSTRAINTS = BindingPlanConstraints(filesystem_ids=frozenset({"hdfs"}))
_PARALLEL = ReadHint.TARGET_PARALLELISM
_CONCURRENCY = ReadHint.CONCURRENCY
_BATCH = ReadHint.BATCH_SIZE

_PARQUET = _BuiltinBinding(
    BindingKey("tributo.ray_data", ScanKind.FILE, "parquet", "tributo.ray.parquet"),
    "ray_parquet",
    "RayParquetBinding",
    _PROJECTION,
    _RAY_INSTALL_HINT,
    constraints=_FILE_CONSTRAINTS,
    hints=frozenset({_PARALLEL, _BATCH, _CONCURRENCY}),
)
_CSV = _BuiltinBinding(
    BindingKey("tributo.ray_data", ScanKind.FILE, "csv", "tributo.ray.csv"),
    "ray_csv",
    "RayCsvBinding",
    _PROJECTION,
    _RAY_INSTALL_HINT,
    constraints=_FILE_CONSTRAINTS,
    hints=frozenset({_PARALLEL, _CONCURRENCY}),
)
_HDFS_PARQUET = _BuiltinBinding(
    BindingKey(
        "tributo.ray_data", ScanKind.FILE, "parquet", "tributo.ray.parquet.hdfs"
    ),
    "ray_hdfs",
    "RayHdfsParquetBinding",
    _PROJECTION,
    _RAY_INSTALL_HINT,
    dependencies=("pyarrow",),
    constraints=_HDFS_CONSTRAINTS,
    hints=frozenset({_PARALLEL, _BATCH, _CONCURRENCY}),
)
_HDFS_CSV = _BuiltinBinding(
    BindingKey("tributo.ray_data", ScanKind.FILE, "csv", "tributo.ray.csv.hdfs"),
    "ray_hdfs",
    "RayHdfsCsvBinding",
    _PROJECTION,
    _RAY_INSTALL_HINT,
    dependencies=("pyarrow",),
    constraints=_HDFS_CONSTRAINTS,
    hints=frozenset({_PARALLEL, _CONCURRENCY}),
)
_ICEBERG = _BuiltinBinding(
    BindingKey("tributo.ray_data", ScanKind.TABLE, "iceberg", "tributo.ray.iceberg"),
    "ray_iceberg",
    "RayIcebergBinding",
    frozenset(
        {
            SourceCapability.PROJECTION,
            SourceCapability.PREDICATE_PUSHDOWN,
            SourceCapability.SNAPSHOT,
            SourceCapability.SCHEMA_EVOLUTION,
            SourceCapability.PARTITION_PRUNING,
        }
    ),
    _DATA_INSTALL_HINT,
    dependencies=("pyiceberg",),
    hints=frozenset({_PARALLEL}),
)
_LANCE = _BuiltinBinding(
    BindingKey("tributo.ray_data", ScanKind.TABLE, "lance", "tributo.ray.lance"),
    "ray_lance",
    "RayLanceBinding",
    frozenset(
        {
            SourceCapability.PROJECTION,
            SourceCapability.PREDICATE_PUSHDOWN,
            SourceCapability.SNAPSHOT,
        }
    ),
    _DATA_INSTALL_HINT,
    dependencies=("pylance",),
    hints=frozenset({_PARALLEL, _CONCURRENCY}),
)
_CLICKHOUSE = _BuiltinBinding(
    BindingKey(
        "tributo.ray_data", ScanKind.SQL, "clickhouse", "ray_clickhouse.ray.clickhouse"
    ),
    "ray_clickhouse",
    "RayClickHouseBinding",
    _FILTER,
    _RAY_CLICKHOUSE_INSTALL_HINT,
    distribution="ray-clickhouse",
    dependencies=(
        "ray-clickhouse",
        ("clickhouse-connect", ">=1.5,<1.6"),
        ("pyarrow", ">=19,<20"),
    ),
    hints=frozenset(
        {_PARALLEL, ReadHint.TARGET_SPLIT_SIZE_BYTES, _BATCH, _CONCURRENCY}
    ),
)
_DORIS = _BuiltinBinding(
    BindingKey("tributo.ray_data", ScanKind.SQL, "doris", "ray_doris.ray.doris"),
    "ray_doris",
    "RayDorisBinding",
    _FILTER | {SourceCapability.SQL_QUERY},
    _RAY_DORIS_INSTALL_HINT,
    distribution="ray-doris",
    dependencies=("ray-doris", "PyMySQL"),
    hints=frozenset({_PARALLEL, _BATCH, _CONCURRENCY}),
)
_HIVE = _BuiltinBinding(
    BindingKey("tributo.ray_data", ScanKind.SQL, "hive", "tributo.ray.hive"),
    "ray_hive",
    "RayHiveBinding",
    _PROJECTION,
    _RAY_HIVE_INSTALL_HINT,
    distribution="ray-hive",
    dependencies=("ray-hive", "thrift"),
)
_POSTGRESQL = _BuiltinBinding(
    BindingKey(
        "tributo.ray_data", ScanKind.SQL, "postgresql", "tributo.ray.postgresql"
    ),
    "ray_postgresql",
    "RayPostgreSqlBinding",
    _PROJECTION,
    _POSTGRESQL_INSTALL_HINT,
    dependencies=("psycopg", "psycopg-binary"),
    hints=frozenset({_CONCURRENCY}),
)


def _distribution_version(name: str) -> str | None:
    if name == "tributo":
        from tributo import __version__

        return __version__
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _require_distribution_version(name: str) -> str:
    version = _distribution_version(name)
    if version is None:
        raise EngineNotAvailableError(
            f"Connector distribution {name!r} is not installed"
        )
    return version


def _descriptor(spec: _BuiltinBinding) -> BindingDescriptor:
    module = importlib.import_module(f"tributo.data.bindings.{spec.module}")
    factory = getattr(module, spec.class_name)
    if spec.distribution == "tributo":
        version = _distribution_version("tributo") or "1.4.0.dev0"
    else:
        version = _require_distribution_version(spec.distribution)
    required_names = (
        dependency if isinstance(dependency, str) else dependency[0]
        for dependency in spec.dependencies
    )
    dependencies = tuple(name for name in required_names if name != spec.distribution)
    return BindingDescriptor(
        key=spec.key,
        factory=factory,
        capabilities=spec.capabilities,
        distribution_name=spec.distribution,
        distribution_version=version,
        engine_version_spec=_RAY_VERSION_SPEC,
        dependency_distributions=dependencies,
        constraints=spec.constraints,
        supported_read_hints=spec.hints,
        install_hint=spec.install_hint,
    )


def _ray_parquet_descriptor() -> BindingDescriptor:
    return _descriptor(_PARQUET)


def _ray_csv_descriptor() -> BindingDescriptor:
    return _descriptor(_CSV)


def _ray_hdfs_descriptor(connector_id: str) -> BindingDescriptor:
    spec = _HDFS_PARQUET if connector_id == "parquet" else _HDFS_CSV
    if connector_id not in ("parquet", "csv"):
        spec = replace(
            spec,
            key=BindingKey(
                "tributo.ray_data",
                ScanKind.FILE,
                connector_id,
                f"tributo.ray.{connector_id}.hdfs",
            ),
        )
    return _descriptor(spec)


def _ray_iceberg_descriptor() -> BindingDescriptor:
    return _descriptor(_ICEBERG)


def _ray_lance_descriptor() -> BindingDescriptor:
    return _descriptor(_LANCE)


def _ray_clickhouse_descriptor() -> BindingDescriptor:
    return _descriptor(_CLICKHOUSE)


def _ray_doris_descriptor() -> BindingDescriptor:
    return _descriptor(_DORIS)


def _ray_hive_descriptor() -> BindingDescriptor:
    return _descriptor(_HIVE)


def _ray_postgresql_descriptor() -> BindingDescriptor:
    return _descriptor(_POSTGRESQL)


def _is_compatible_distribution(name: str, version_spec: str) -> bool:
    version = _distribution_version(name)
    if version is None:
        return False
    try:
        return Version(version) in SpecifierSet(version_spec)
    except InvalidVersion:
        return False


def _register_optional(
    bindings: EngineBindings,
    *,
    descriptor_factory: Callable[[], BindingDescriptor],
    key: BindingKey,
    engine_distribution: str,
    engine_version_spec: str,
    install_hint: str,
    constraints: BindingPlanConstraints | None = None,
    dependencies: tuple[str | tuple[str, str], ...] = (),
) -> None:
    installed_engine = _distribution_version(engine_distribution)
    engine_compatible = _is_compatible_distribution(
        engine_distribution, engine_version_spec
    )
    normalized_dependencies = tuple(
        (dependency, None) if isinstance(dependency, str) else dependency
        for dependency in dependencies
    )
    missing_dependencies = tuple(
        name
        for name, _version_spec in normalized_dependencies
        if _distribution_version(name) is None
    )
    incompatible_dependencies = tuple(
        (name, str(installed), version_spec)
        for name, version_spec in normalized_dependencies
        if version_spec is not None
        and (installed := _distribution_version(name)) is not None
        and not _is_compatible_distribution(name, version_spec)
    )
    available = (
        engine_compatible and not missing_dependencies and not incompatible_dependencies
    )
    if available:
        bindings.register(descriptor_factory())
    else:
        details: list[str] = []
        if installed_engine is not None and not engine_compatible:
            details.append(
                f"installed {engine_distribution} {installed_engine}; "
                f"required {engine_version_spec}"
            )
        if missing_dependencies:
            details.append("missing " + ", ".join(sorted(missing_dependencies)))
        details.extend(
            f"installed {name} {installed}; required {version_spec}"
            for name, installed, version_spec in incompatible_dependencies
        )
        diagnostic_hint = (
            f"{install_hint} ({'; '.join(details)})" if details else install_hint
        )
        bindings.register_requirement(
            key,
            diagnostic_hint,
            constraints=constraints,
        )


def default_engine_bindings() -> EngineBindings:
    """Return the process-wide registry without importing optional engines."""
    global _DEFAULT_BINDINGS
    if _DEFAULT_BINDINGS is not None:
        return _DEFAULT_BINDINGS
    with _DEFAULT_BINDINGS_LOCK:
        if _DEFAULT_BINDINGS is not None:
            return _DEFAULT_BINDINGS
        bindings = EngineBindings()
        for spec, factory in (
            (_PARQUET, _ray_parquet_descriptor),
            (_CSV, _ray_csv_descriptor),
            (_HDFS_PARQUET, lambda: _ray_hdfs_descriptor("parquet")),
            (_HDFS_CSV, lambda: _ray_hdfs_descriptor("csv")),
            (_ICEBERG, _ray_iceberg_descriptor),
            (_LANCE, _ray_lance_descriptor),
            (_CLICKHOUSE, _ray_clickhouse_descriptor),
            (_DORIS, _ray_doris_descriptor),
            (_HIVE, _ray_hive_descriptor),
            (_POSTGRESQL, _ray_postgresql_descriptor),
        ):
            _register_optional(
                bindings,
                descriptor_factory=factory,
                key=spec.key,
                engine_distribution="ray",
                engine_version_spec=_RAY_VERSION_SPEC,
                install_hint=spec.install_hint,
                constraints=spec.constraints,
                dependencies=spec.dependencies,
            )
        from tributo.data.binding_plugins import register_discovered_bindings

        register_discovered_bindings(bindings)
        _DEFAULT_BINDINGS = bindings
        return bindings
