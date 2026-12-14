"""Real local Iceberg conformance for Ray Data."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

import pytest

# The CI unit-test matrix installs only the ``dev`` extra; skip collection
# when the optional engine/connector dependencies are absent. The dedicated
# integration jobs install them via their extras.
try:
    import pyarrow as pa
    import pyarrow.fs as pafs
    from pyiceberg.catalog.sql import SqlCatalog
    from pyiceberg.exceptions import (
        CommitFailedException,
        CommitStateUnknownException,
        NoSuchTableError,
    )
except ModuleNotFoundError:
    pytest.skip("requires the data extra", allow_module_level=True)

from tests.data.ingestion_conformance import assert_ray_conformance
from tributo.data import (
    IcebergSourceConfig,
    IngestionRequest,
    IngestionRuntimeContext,
    RayDataHandle,
    open_ingestion,
)
from tributo.data.writing import (
    WriteAmbiguousError,
    WriteBindingError,
    WriteMode,
    WriteRequest,
    default_write_gateway,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.ingestion_conformance,
    pytest.mark.usefixtures("ray_local_runtime"),
    pytest.mark.filterwarnings(
        "ignore:Tip.*future versions of Ray.*:FutureWarning",
        "ignore::pytest.PytestUnraisableExceptionWarning",
    ),
]


def _input_table() -> pa.Table:
    return pa.table(
        {
            "id": [1, 2, 3],
            "category": ["drop", "keep", "keep"],
        }
    )


def _iceberg_write_request(
    properties: dict[str, str],
    *,
    mode: WriteMode,
    catalog_name: str = "integration-write",
    target: str = "default.events",
    **options: Any,
) -> WriteRequest:
    return WriteRequest(
        engine="ray",
        target_kind="iceberg",
        target=target,
        mode=mode,
        options=options,
        runtime_options={
            "catalog_name": catalog_name,
            "catalog_properties": properties,
        },
    )


@pytest.fixture
def iceberg_write_catalog(tmp_path: Path) -> tuple[SqlCatalog, dict[str, str]]:
    properties = {
        "type": "sql",
        "uri": f"sqlite:///{tmp_path / 'iceberg-write.db'}",
        "warehouse": (tmp_path / "warehouse").as_uri(),
    }
    catalog = SqlCatalog("integration-write", **properties)
    catalog.create_namespace("default")
    return catalog, properties


def test_iceberg_create_downcasts_nanoseconds(
    iceberg_write_catalog: tuple[SqlCatalog, dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ray

    catalog, properties = iceberg_write_catalog
    monkeypatch.setenv("PYICEBERG_DOWNCAST_NS_TIMESTAMP_TO_US_ON_WRITE", "true")
    source = pa.table({"event_time": pa.array([1234567891], type=pa.timestamp("ns"))})
    receipt = default_write_gateway().execute(
        _iceberg_write_request(properties, mode=WriteMode.CREATE),
        RayDataHandle(ray.data.from_arrow(source)),
    )
    assert receipt.committed is True
    result = catalog.load_table("default.events").scan().to_arrow()
    assert result.schema.field("event_time").type == pa.timestamp("us")
    assert result["event_time"].cast(pa.int64()).to_pylist() == [1234567]


@pytest.mark.skipif(
    not os.environ.get("TRIBUTO_TEST_ICEBERG_REST_URI"),
    reason="requires a disposable Iceberg REST server with a shared warehouse",
)
@pytest.mark.parametrize(
    ("case", "shape", "squeeze", "expected_calls"),
    [
        ("known", ("batch", 1), True, 1),
        ("unknown", (), False, 2),
        ("invalid", ("batch",), False, 1),
    ],
)
def test_iceberg_rest_catalog_assigns_location(
    tmp_path: Path,
    case: str,
    shape: tuple[str | int, ...],
    squeeze: bool,
    expected_calls: int,
) -> None:
    import numpy as np
    import pyarrow.parquet as pq
    from pyiceberg.catalog import load_catalog

    from tributo.data import DataWriteTargetRequest, ParquetSourceConfig
    from tributo.exporting.manifest import ManifestSignature, SignatureField
    from tributo.exporting.models import BundleRef
    from tributo.inference import (
        BundleModelReference,
        InferenceRequest,
        InputBindingSpec,
        OutputBindingSpec,
        RayExecutionPolicy,
        TensorInputBinding,
        TensorOutputBinding,
        run_inference,
    )
    from tributo.inference.contracts import ResolvedModelBinding, ResolvedModelSelection
    from tributo.inference.resolver import InferenceResolver

    properties = {
        "type": "rest",
        "uri": os.environ["TRIBUTO_TEST_ICEBERG_REST_URI"],
    }
    # This test server uses a shared filesystem and does not vend credentials.
    properties["header.X-Iceberg-Access-Delegation"] = ""
    catalog = load_catalog("integration-rest", **properties)
    namespace = f"tributo_{uuid.uuid4().hex}"
    target = f"{namespace}.events"
    source = tmp_path / "input.parquet"
    calls = tmp_path / "prediction-calls"
    pq.write_table(pa.table({"id": [1, 2, 3]}), source)

    class Resolver:
        def resolve(self, reference: object) -> ResolvedModelBinding:
            return ResolvedModelBinding(
                selection=ResolvedModelSelection(
                    bundle_ref=BundleRef(
                        canonical_uri=str(tmp_path / "bundle"),
                        bundle_id="rest-schema-test",
                        manifest_sha256="a" * 64,
                    ),
                    role="inference",
                    flavor_id="test",
                    source_provenance="tributo-bundle",
                ),
                input_signature=ManifestSignature(
                    input_fields=(
                        SignatureField(name="feature", dtype="int64", shape=("batch",)),
                    )
                ),
                output_signature=ManifestSignature(
                    output_fields=(
                        SignatureField(name="score", dtype="float32", shape=shape),
                    )
                ),
            )

    class Kernel:
        def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            with calls.open("a", encoding="utf-8") as output:
                output.write("predict\n")
            values = inputs["feature"]
            if case == "invalid":
                return {"score": np.full(values.shape, "invalid")}
            scores = values.astype(np.float32)
            return {"score": scores.reshape(-1, 1) if squeeze else scores}

        def close(self) -> None:
            pass

    class Factory:
        factory_id = "rest-schema-test"

        def create(self) -> Kernel:
            return Kernel()

    class Provider:
        def prediction_factory(self, model: object) -> Factory:
            return Factory()

    catalog.create_namespace(namespace)
    try:
        assert "location" not in catalog.load_namespace_properties(namespace)
        assert not catalog.properties.get("warehouse")
        result = run_inference(
            InferenceRequest(
                model=BundleModelReference(uri=str(tmp_path / "bundle")),
                input=IngestionRequest(
                    source=ParquetSourceConfig(path=str(source)), engine="ray"
                ),
                input_binding=InputBindingSpec(
                    tensors=(
                        TensorInputBinding(
                            tensor_name="feature",
                            columns=("id",),
                            single_column_mode="scalar",
                        ),
                    ),
                    passthrough_columns=("id",),
                ),
                output_binding=OutputBindingSpec(
                    tensors=(
                        TensorOutputBinding(
                            tensor_name="score",
                            column="prediction",
                            semantic="score",
                            squeeze_singleton=squeeze,
                        ),
                    )
                ),
                result_sink=DataWriteTargetRequest(
                    target_kind="iceberg",
                    target=target,
                    runtime_options={
                        "catalog_name": "integration-rest",
                        "catalog_properties": properties,
                    },
                ),
                execution=RayExecutionPolicy(
                    batch_size=16, concurrency=1, num_cpus_per_actor=0.0
                ),
            ),
            resolver=InferenceResolver(model_resolver=Resolver()),
            kernel_provider=Provider(),
        )
        assert (
            calls.read_text(encoding="utf-8").splitlines()
            == ["predict"] * expected_calls
        )
        table = catalog.load_table(target)
        if case == "invalid":
            assert result.status == "failed"
            assert (
                result.failure is not None and result.failure.phase == "materialization"
            )
            assert table.current_snapshot() is None
            return
        assert result.status == "succeeded", result.failure
        file_paths = table.inspect.data_files()["file_path"].to_pylist()
        assert file_paths and all(
            path.startswith(f"{table.location()}/data/") for path in file_paths
        )
        actual = table.scan().to_arrow().sort_by("id")
        assert actual.schema.types == [pa.int64(), pa.float32()]
        assert actual.to_pydict() == {"id": [1, 2, 3], "prediction": [1.0, 2.0, 3.0]}
    finally:
        if catalog.table_exists(target):
            # The test harness owns and removes the disposable warehouse.
            catalog.drop_table(target)
        catalog.drop_namespace(namespace)


def test_iceberg_create_executes_lazy_prediction_once(
    tmp_path: Path, iceberg_write_catalog: tuple[SqlCatalog, dict[str, str]]
) -> None:
    import ray

    catalog, properties = iceberg_write_catalog
    trace = tmp_path / "predictions"
    location = (tmp_path / "custom-table").as_uri()

    def predict(batch: pa.Table) -> pa.Table:
        worker_catalog = SqlCatalog("integration-write", **properties)
        assert not worker_catalog.table_exists("default.events")
        with trace.open("a") as output:
            output.write(f"{batch.num_rows}\n")
        scores = pa.array([0.25] * batch.num_rows, type=pa.float32())
        return pa.table({"id": batch["id"], "score": scores})

    dataset = ray.data.from_arrow(_input_table()).map_batches(
        predict, batch_format="pyarrow", batch_size=None
    )
    receipt = default_write_gateway().execute(
        _iceberg_write_request(
            properties,
            mode=WriteMode.CREATE,
            create_kwargs={"location": location, "properties": {"owner": "example"}},
            snapshot_properties={"run": "initial"},
        ),
        RayDataHandle(dataset),
    )
    assert receipt.committed is True
    assert trace.read_text().splitlines() == ["3"]
    table = catalog.load_table("default.events")
    assert table.location() == location
    assert table.properties["owner"] == "example"
    snapshot = table.current_snapshot()
    assert snapshot is not None
    assert snapshot.summary["run"] == "initial"
    assert len(table.snapshots()) == 1
    paths = table.inspect.data_files()["file_path"].to_pylist()
    assert paths and all(path.startswith(f"{location}/data/") for path in paths)
    result = table.scan().to_arrow().sort_by("id")
    assert result.schema.types == [pa.int64(), pa.float32()]
    assert result.to_pydict() == {"id": [1, 2, 3], "score": [0.25, 0.25, 0.25]}


@pytest.mark.parametrize("mode", [WriteMode.APPEND, WriteMode.OVERWRITE])
def test_iceberg_existing_table_and_automatic_creation(
    iceberg_write_catalog: tuple[SqlCatalog, dict[str, str]], mode: WriteMode
) -> None:
    import ray

    catalog, properties = iceberg_write_catalog
    gateway = default_write_gateway()
    request = _iceberg_write_request(properties, mode=mode)
    first = RayDataHandle(ray.data.from_arrow(_input_table()))
    assert gateway.execute(request, first).committed
    table = catalog.load_table("default.events")
    assert table.location() == f"{properties['warehouse']}/default/events"
    paths = table.inspect.data_files()["file_path"].to_pylist()
    assert paths and all(path.startswith(f"{table.location()}/data/") for path in paths)
    assert table.scan().count() == 3
    with pytest.raises(WriteBindingError, match="TableAlreadyExistsError"):
        gateway.execute(
            _iceberg_write_request(properties, mode=WriteMode.CREATE), first
        )
    assert catalog.load_table("default.events").scan().count() == 3
    next_batch = RayDataHandle(ray.data.from_arrow(_input_table().slice(0, 1)))
    assert gateway.execute(request, next_batch).committed
    assert catalog.load_table("default.events").scan().count() == (
        4 if mode is WriteMode.APPEND else 1
    )


def test_empty_iceberg_create_does_not_publish(
    iceberg_write_catalog: tuple[SqlCatalog, dict[str, str]],
) -> None:
    import ray

    catalog, properties = iceberg_write_catalog
    empty = ray.data.from_arrow(_input_table().slice(0, 0))
    with pytest.raises(WriteBindingError, match="at least one output row"):
        default_write_gateway().execute(
            _iceberg_write_request(properties, mode=WriteMode.CREATE),
            RayDataHandle(empty),
        )
    assert not catalog.table_exists("default.events")


def test_failed_iceberg_create_does_not_publish(
    tmp_path: Path,
    iceberg_write_catalog: tuple[SqlCatalog, dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ray

    catalog, properties = iceberg_write_catalog

    def reject_commit(self: SqlCatalog, *args: Any, **kwargs: Any) -> None:
        assert not list(self.list_tables("default"))
        raise CommitFailedException("intentional create rejection")

    monkeypatch.setattr(SqlCatalog, "commit_table", reject_commit)
    with pytest.raises(WriteBindingError, match="intentional create rejection"):
        default_write_gateway().execute(
            _iceberg_write_request(properties, mode=WriteMode.CREATE),
            RayDataHandle(ray.data.from_arrow(_input_table())),
        )
    with pytest.raises(NoSuchTableError):
        catalog.load_table("default.events")
    staging = tmp_path / "warehouse" / "default" / "events" / "data" / "tributo-data"
    assert not list(staging.glob("**/*.parquet"))


def test_iceberg_create_conflict_preserves_concurrent_table(
    tmp_path: Path,
    iceberg_write_catalog: tuple[SqlCatalog, dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ray

    catalog, properties = iceberg_write_catalog
    commit = SqlCatalog.commit_table
    winning_batch = _input_table().slice(1, 1)

    def commit_after_concurrent_create(
        self: SqlCatalog, *args: Any, **kwargs: Any
    ) -> Any:
        monkeypatch.undo()
        winner = catalog.create_table("default.events", winning_batch.schema)
        winner.append(winning_batch)
        return commit(self, *args, **kwargs)

    monkeypatch.setattr(SqlCatalog, "commit_table", commit_after_concurrent_create)
    with pytest.raises(WriteBindingError, match="CommitFailed|TableAlreadyExists"):
        default_write_gateway().execute(
            _iceberg_write_request(properties, mode=WriteMode.OVERWRITE),
            RayDataHandle(ray.data.from_arrow(_input_table())),
        )
    table = catalog.load_table("default.events")
    assert table.scan().to_arrow().to_pylist() == winning_batch.to_pylist()
    staging = tmp_path / "warehouse" / "default" / "events" / "data" / "tributo-data"
    assert not list(staging.glob("**/*.parquet"))


def test_iceberg_unknown_commit_preserves_referenced_files(
    iceberg_write_catalog: tuple[SqlCatalog, dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ray

    catalog, properties = iceberg_write_catalog
    commit = SqlCatalog.commit_table

    def lose_commit_response(self: SqlCatalog, *args: Any, **kwargs: Any) -> None:
        commit(self, *args, **kwargs)
        raise CommitStateUnknownException("intentional lost commit response")

    monkeypatch.setattr(SqlCatalog, "commit_table", lose_commit_response)
    with pytest.raises(WriteAmbiguousError, match="outcome could not be confirmed"):
        default_write_gateway().execute(
            _iceberg_write_request(properties, mode=WriteMode.CREATE),
            RayDataHandle(ray.data.from_arrow(_input_table())),
        )
    assert catalog.load_table("default.events").scan().to_arrow().num_rows == 3


def _assert_table_conformance(
    source: Any,
    *,
    expected_rows: list[dict[str, Any]] | None = None,
    storage_profile: str | None = None,
) -> None:
    context = IngestionRuntimeContext()
    ray_result = open_ingestion(
        IngestionRequest(
            source=source,
            engine="ray",
            storage_profile=storage_profile,
        ),
        context,
    )
    try:
        assert isinstance(ray_result.handle, RayDataHandle)
        assert ray_result.handle.dataset.schema().names == ["id", "category"]
        assert_ray_conformance(
            ray_result,
            ray_result.handle.dataset.take_all(),
            expected_rows=(
                _input_table().to_pylist() if expected_rows is None else expected_rows
            ),
            require_worker_validation=False,
        )
    finally:
        ray_result.close()


def test_local_iceberg_ray_conformance(tmp_path: Path) -> None:
    warehouse = tmp_path / "iceberg-warehouse"
    catalog_uri = f"sqlite:///{tmp_path / 'iceberg.db'}"
    catalog = SqlCatalog(
        "integration",
        uri=catalog_uri,
        warehouse=warehouse.as_uri(),
    )
    catalog.create_namespace("default")
    table = catalog.create_table("default.events", _input_table().schema)
    table.append(_input_table())

    _assert_table_conformance(
        IcebergSourceConfig(
            catalog="integration",
            table="default.events",
            catalog_properties={
                "type": "sql",
                "uri": catalog_uri,
                "warehouse": warehouse.as_uri(),
            },
            selected_fields=["id", "category"],
        )
    )


def test_empty_local_iceberg_preserves_schema_for_ray(tmp_path: Path) -> None:
    warehouse = tmp_path / "empty-iceberg-warehouse"
    catalog_uri = f"sqlite:///{tmp_path / 'empty-iceberg.db'}"
    catalog = SqlCatalog(
        "empty-integration",
        uri=catalog_uri,
        warehouse=warehouse.as_uri(),
    )
    catalog.create_namespace("default")
    catalog.create_table("default.events", _input_table().schema)

    _assert_table_conformance(
        IcebergSourceConfig(
            catalog="empty-integration",
            table="default.events",
            catalog_properties={
                "type": "sql",
                "uri": catalog_uri,
                "warehouse": warehouse.as_uri(),
            },
            selected_fields=["id", "category"],
        ),
        expected_rows=[],
    )


def test_local_iceberg_row_filter_matches_ray(tmp_path: Path) -> None:
    warehouse = tmp_path / "filtered-iceberg-warehouse"
    catalog_uri = f"sqlite:///{tmp_path / 'filtered-iceberg.db'}"
    catalog = SqlCatalog(
        "filtered-integration",
        uri=catalog_uri,
        warehouse=warehouse.as_uri(),
    )
    catalog.create_namespace("default")
    table = catalog.create_table("default.events", _input_table().schema)
    table.append(_input_table())

    _assert_table_conformance(
        IcebergSourceConfig(
            catalog="filtered-integration",
            table="default.events",
            catalog_properties={
                "type": "sql",
                "uri": catalog_uri,
                "warehouse": warehouse.as_uri(),
            },
            selected_fields=["id", "category"],
            row_filter="category = 'keep'",
        ),
        expected_rows=[
            {"id": 2, "category": "keep"},
            {"id": 3, "category": "keep"},
        ],
    )


@pytest.mark.minio_compat
@pytest.mark.usefixtures("s3_environment")
def test_s3_iceberg_ray_conformance(tmp_path: Path) -> None:
    import ray

    endpoint = os.environ["S3_ENDPOINT"]
    access_key = os.environ["AWS_ACCESS_KEY_ID"]
    secret_key = os.environ["AWS_SECRET_ACCESS_KEY"]
    bucket = f"tributo-iceberg-{uuid.uuid4().hex}"
    filesystem = pafs.S3FileSystem(
        access_key=access_key,
        secret_key=secret_key,
        allow_bucket_creation=True,
        allow_bucket_deletion=True,
        endpoint_override=endpoint.removeprefix("http://").removeprefix("https://"),
        scheme="http" if endpoint.startswith("http://") else "https",
        region="us-east-1",
    )
    filesystem.create_dir(bucket)
    catalog_uri = f"sqlite:///{tmp_path / 'iceberg-s3.db'}"
    catalog_properties = {
        "type": "sql",
        "uri": catalog_uri,
        "warehouse": f"s3://{bucket}/warehouse",
        "s3.endpoint": endpoint,
        "s3.access-key-id": access_key,
        "s3.secret-access-key": secret_key,
        "s3.region": "us-east-1",
        "s3.force-virtual-addressing": "false",
    }
    catalog = SqlCatalog("integration-s3", **catalog_properties)
    catalog.create_namespace("default")
    try:
        receipt = default_write_gateway().execute(
            _iceberg_write_request(
                {
                    key: value
                    for key, value in catalog_properties.items()
                    if key not in {"s3.access-key-id", "s3.secret-access-key"}
                },
                mode=WriteMode.APPEND,
                catalog_name="integration-s3",
            ),
            RayDataHandle(ray.data.from_arrow(_input_table())),
        )
        assert receipt.committed
        table_location = f"s3://{bucket}/warehouse/default/events"
        table = catalog.load_table("default.events")
        assert table.location() == table_location
        paths = table.inspect.data_files()["file_path"].to_pylist()
        assert paths and all(
            path.startswith(f"{table_location}/data/") for path in paths
        )
        _assert_table_conformance(
            IcebergSourceConfig(
                catalog="integration-s3",
                table="default.events",
                catalog_properties=catalog_properties,
                s3={
                    "endpoint": endpoint,
                    "access_key_id": access_key,
                    "secret_access_key": secret_key,
                    "region": "us-east-1",
                },
                selected_fields=["id", "category"],
            )
        )
    finally:
        filesystem.delete_dir(bucket)


@pytest.mark.minio_compat
@pytest.mark.usefixtures("s3_environment")
def test_s3_iceberg_named_profile_and_path_style_conformance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = os.environ["S3_ENDPOINT"]
    access_key = os.environ["AWS_ACCESS_KEY_ID"]
    secret_key = os.environ["AWS_SECRET_ACCESS_KEY"]
    bucket = f"tributo-iceberg-profile-{uuid.uuid4().hex}"
    filesystem = pafs.S3FileSystem(
        access_key=access_key,
        secret_key=secret_key,
        allow_bucket_creation=True,
        allow_bucket_deletion=True,
        endpoint_override=endpoint.removeprefix("http://").removeprefix("https://"),
        scheme="http" if endpoint.startswith("http://") else "https",
        region="us-east-1",
    )
    filesystem.create_dir(bucket)
    catalog_uri = f"sqlite:///{tmp_path / 'iceberg-s3-profile.db'}"
    writer_properties = {
        "type": "sql",
        "uri": catalog_uri,
        "warehouse": f"s3://{bucket}/warehouse",
        "s3.endpoint": endpoint,
        "s3.access-key-id": access_key,
        "s3.secret-access-key": secret_key,
        "s3.region": "us-east-1",
        "s3.force-virtual-addressing": "false",
    }
    catalog = SqlCatalog("integration-s3-profile", **writer_properties)
    catalog.create_namespace("default")
    table = catalog.create_table("default.events", _input_table().schema)
    table.append(_input_table())
    credentials_file = tmp_path / "aws-credentials"
    credentials_file.write_text(
        "[minio-iceberg]\n"
        f"aws_access_key_id={access_key}\n"
        f"aws_secret_access_key={secret_key}\n"
    )
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(credentials_file))
    monkeypatch.setenv(
        "TRIBUTO_STORAGE_PROFILE_ICEBERG_MINIO",
        json.dumps(
            {
                "endpoint": endpoint,
                "region": "us-east-1",
                "use_ssl": not endpoint.startswith("http://"),
                "path_style": True,
                "profile_name": "minio-iceberg",
            }
        ),
    )

    try:
        _assert_table_conformance(
            IcebergSourceConfig(
                catalog="integration-s3-profile",
                table="default.events",
                catalog_properties={
                    "type": "sql",
                    "uri": catalog_uri,
                    "warehouse": f"s3://{bucket}/warehouse",
                },
                selected_fields=["id", "category"],
            ),
            storage_profile="iceberg_minio",
        )
    finally:
        filesystem.delete_dir(bucket)
