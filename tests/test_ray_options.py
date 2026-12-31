"""Compatibility and real native Ray option delivery."""

import inspect
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tributo._common.ray_options import native_options
from tributo.data import (
    IngestionGateway,
    IngestionRequest,
    ParquetSourceConfig,
    ReadOptions,
)
from tributo.inference import ParquetResultSinkRequest
from tributo.integrations.sinks.parquet import ParquetResultSink


def _request(path: Path, **options: Any) -> IngestionRequest:
    return IngestionRequest(
        engine="ray",
        source=ParquetSourceConfig(path=str(path), ray_options=options),
    )


def test_future_keyword_and_legacy_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ray.data

    values = {"a": [False, 0, None, {}, []]}
    captured = []

    class Dataset:
        def schema(self) -> pa.Schema:
            return pa.schema([("id", pa.int64())])

    def reader(path: str, *, future_option: dict[str, Any], **kwargs: Any) -> Dataset:
        captured.append((path, future_option, kwargs))
        return Dataset()

    monkeypatch.setattr(ray.data, "read_parquet", reader)
    gateway = IngestionGateway()
    original = _request(tmp_path, future_option=values, override_num_blocks=3)
    legacy = IngestionRequest(
        engine="ray",
        source=ParquetSourceConfig(
            path=str(tmp_path), ray_options={"future_option": values}
        ),
        read_options=ReadOptions(target_parallelism=3),
    )
    decoded = IngestionRequest.model_validate_json(
        original.model_dump_json(exclude_none=True)
    )
    for request in (decoded, legacy):
        gateway.open(request).close()
    assert captured == [(str(tmp_path), values, {"override_num_blocks": 3})] * 2
    assert (
        gateway.describe(decoded).request_digest
        == gateway.describe(legacy).request_digest
    )
    assert (
        gateway.describe(decoded).dataset_ref
        != gateway.describe(_request(tmp_path)).dataset_ref
    )
    with pytest.raises(ValueError, match="target_parallelism"):
        IngestionRequest(
            engine="ray",
            source=ParquetSourceConfig(
                path=str(tmp_path), ray_options={"override_num_blocks": 3}
            ),
            read_options=ReadOptions(target_parallelism=2),
        )


def test_native_conflict_and_sensitive_data(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="managed"):
        native_options("write", {"mode": "overwrite"}, owned=("mode",))
    with pytest.raises(ValueError, match="conflicts"):
        native_options("read", {"flag": False}, {"flag": 0})
    with pytest.raises(ValueError, match="credentials"):
        _request(tmp_path, future={"password": "unsafe"})
    assert "ray_options" not in _request(tmp_path).source.model_dump()


@pytest.mark.ci_safe
@pytest.mark.parametrize("ray_local_runtime", [2], indirect=True)
def test_real_parquet_schema_and_writer(
    tmp_path: Path, ray_local_runtime: None
) -> None:
    import ray.data

    source = tmp_path / "source"
    source.mkdir()
    for i in range(17):
        pq.write_table(
            pa.table({"id": [i], f"feature_{i}": [i]}), source / f"{i:02d}.parquet"
        )
    gateway = IngestionGateway()
    req = _request(source, merge_schema=True)
    if "merge_schema" not in inspect.signature(ray.data.read_parquet).parameters:
        from tributo.exceptions import JobConfigurationError

        with pytest.raises(JobConfigurationError, match="merge_schema"):
            gateway.open(req)
        return
    ctx = ray.data.DataContext.get_current()
    previous = ctx.use_datasource_v2
    try:
        ctx.use_datasource_v2 = False
        from tributo.exceptions import JobConfigurationError

        with pytest.raises(JobConfigurationError, match="V2"):
            gateway.open(req)
        req = IngestionRequest(
            engine="ray", source=req.source, data_context={"use_datasource_v2": True}
        )
        opened = gateway.open(req)
        assert not ctx.use_datasource_v2
        try:
            rows = opened.handle.dataset.take_all()
            expected = [
                {"id": i, **{f"feature_{j}": i if i == j else None for j in range(17)}}
                for i in range(17)
            ]
            assert sorted(rows, key=lambda r: r["id"]) == expected
            out = tmp_path / "predicted"
            ParquetResultSink().write(
                opened.handle.dataset,
                ParquetResultSinkRequest(
                    uri=str(out), ray_options={"min_bytes_per_file": 1024}
                ),
                run_id="native",
                plan_digest="a" * 64,
            )
            assert (
                sorted(pq.read_table(out).to_pylist(), key=lambda r: r["id"])
                == expected
            )
        finally:
            opened.close()
    finally:
        ctx.use_datasource_v2 = previous


def test_batch_round_trip_resolves_aliases_once() -> None:
    from tributo._common.ray_options import batch_options
    from tributo.inference import RayExecutionPolicy

    policy = RayExecutionPolicy(
        ray_options={
            "map_batches": {"batch_size": 64, "zero_copy_batch": False},
            "actor_pool": {"size": 3},
        }
    )
    replay = RayExecutionPolicy.model_validate_json(policy.model_dump_json())
    assert replay == policy
    options = batch_options(replay, dict)
    assert options["compute"] == {"size": 3}
    assert options["batch_size"] == 64
    assert options["zero_copy_batch"] is False
    with pytest.raises(ValueError, match="batch_size"):
        RayExecutionPolicy(
            batch_size=32, ray_options={"map_batches": {"batch_size": 64}}
        )


def test_native_training_aliases_and_worker_budget() -> None:
    from tributo._common.ray_options import train_options
    from tributo.algorithms.api import (
        AlgorithmOperation,
        AlgorithmRequest,
        ExecutionProfile,
        ExecutionRequest,
        InputBinding,
    )

    request = ExecutionRequest(
        algorithm_request=AlgorithmRequest(
            algorithm="xgboost",
            operation=AlgorithmOperation.FIT,
            input_binding=InputBinding(
                name="train",
                resolver_id="test.resolver",
                reference="train",
                feature_names=("x",),
            ),
        ),
        profile=ExecutionProfile.LOCAL,
        worker_count=2,
        ray_options={
            "train": {
                "scaling_config": {
                    "resources_per_worker": {"CPU": 2, "memory": 67108864},
                    "placement_strategy": "PACK",
                },
                "run_config": {
                    "failure_config": {"max_failures": 2},
                    "storage_path": "/tmp/models",
                },
            }
        },
    )
    assert request.resources_per_worker and request.resources_per_worker.num_cpus == 2
    assert request.resources_per_worker.memory_bytes == 67108864
    assert request.algorithm_request.algorithm_config["ray"] == {
        "max_failures": 2,
        "storage_path": "/tmp/models",
    }
    assert train_options(
        request.ray_options,
        "scaling_config",
        num_workers=2,
        placement_strategy="SPREAD",
    ) == {"num_workers": 2, "placement_strategy": "PACK"}


def test_per_read_objects_are_not_serialized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ray.data

    from tributo.data.ingestion import IngestionRuntimeContext

    schema = pa.schema([("id", pa.int64())])

    class Dataset:
        def schema(self) -> pa.Schema:
            return schema

    def reader(path: str, **params: Any) -> Dataset:
        assert params["schema"] is schema
        return Dataset()

    monkeypatch.setattr(ray.data, "read_parquet", reader)
    context = IngestionRuntimeContext(
        ray_objects={"schema": schema}, ray_objects_digest="1" * 64
    )
    request = _request(tmp_path)
    gateway = IngestionGateway()
    opened = gateway.open(request, context)
    try:
        assert opened.receipt.source_ref != gateway.describe(request).source_ref
        assert "ray_objects" not in request.model_dump_json()
    finally:
        opened.close()


def test_job_resource_aliases_accept_equivalent_cpu_and_gpu_counts() -> None:
    from tributo._common.ray_options import submission_options

    configured = {"entrypoint_num_cpus": 1.0, "entrypoint_num_gpus": 0.0}
    native = {"entrypoint_num_cpus": 1, "entrypoint_num_gpus": 0}
    merged = submission_options(native, **configured)
    assert merged == configured
    assert all(type(value) is float for value in merged.values())
    for key, value in (
        ("entrypoint_num_cpus", True),
        ("entrypoint_num_gpus", False),
        ("entrypoint_num_cpus", 2),
    ):
        with pytest.raises(ValueError, match=key):
            submission_options({key: value}, **configured)
    with pytest.raises(ValueError, match="entrypoint_memory"):
        submission_options({"entrypoint_memory": 1024.0}, entrypoint_memory=1024)


def test_job_options_reach_submit_once_without_reconciliation_on_conflict() -> None:
    from unittest.mock import MagicMock

    from tributo.ray_jobs import _submit_ray_job_with_client

    client = MagicMock()
    args: dict[str, Any] = {
        "entrypoint": "python task.py",
        "run_id": "run",
        "attempt_id": "one",
        "submission_id": "job",
        "runtime_env": None,
    }
    _submit_ray_job_with_client(
        client, **args, ray_options={"entrypoint_resources": {"slot": 1}}
    )
    assert client.submit_job.call_args.kwargs["entrypoint_resources"] == {"slot": 1}
    with pytest.raises(ValueError, match="managed"):
        _submit_ray_job_with_client(client, **args, ray_options={"entrypoint": "other"})
    assert client.submit_job.call_count == 1
    client.get_job_status.assert_not_called()


def test_elastic_pool_survives_transport_without_a_fixed_size() -> None:
    from tributo._common.ray_options import batch_options
    from tributo.inference import RayExecutionPolicy

    pool = {"min_size": 1, "max_size": 3}
    policy = RayExecutionPolicy(ray_options={"actor_pool": pool})
    replay = RayExecutionPolicy.model_validate_json(policy.model_dump_json())
    assert batch_options(replay, dict)["compute"] == pool
    with pytest.raises(ValueError, match="elastic"):
        RayExecutionPolicy(concurrency=2, ray_options={"actor_pool": pool})


def test_cpu_selector_cannot_be_relaxed_by_nested_options() -> None:
    from tributo._common.cpu_io import CpuIOConfig, cpu_io_scope

    with cpu_io_scope(CpuIOConfig(label_selector={"pool": "cpu"})):
        raw = {
            "ray_remote_args": {"max_retries": 0, "label_selector": {"disk": "fast"}}
        }
        merged = native_options("write", raw, io="connector")
        assert merged["ray_remote_args"] == {
            "max_retries": 0,
            "label_selector": {"disk": "fast", "pool": "cpu"},
        }
        assert raw["ray_remote_args"]["label_selector"] == {"disk": "fast"}
        with pytest.raises(ValueError, match="conflicts"):
            native_options("read", {"label_selector": {"pool": "gpu"}}, io="reader")


def test_serve_isolates_deployment_and_run_options() -> None:
    from unittest.mock import patch

    from tributo._common.serve_utils import deploy_serve_app

    with (
        patch("tributo._common.serve_utils.ray") as ray,
        patch("tributo._common.serve_utils.serve") as serve,
    ):
        ray.is_initialized.return_value = True
        deploy_serve_app(
            type("Predict", (), {}),
            app_name="example",
            route_prefix="/test",
            ray_options={
                "deployment": {
                    "max_ongoing_requests": 7,
                    "ray_actor_options": {"num_cpus": 0.25},
                },
                "run": {"future_run_option": False},
            },
        )
        bound = serve.deployment.call_args.kwargs
        assert bound["max_ongoing_requests"] == 7
        assert bound["ray_actor_options"]["num_cpus"] == 0.25
        assert "future_run_option" not in bound
        assert serve.run.call_args.kwargs["future_run_option"] is False


def test_writer_preserves_unknown_keys_and_rejects_conflicts_before_io(
    tmp_path: Path,
) -> None:
    from unittest.mock import MagicMock

    from tributo.data.base import WriteMode
    from tributo.data.ingestion import RayDataHandle
    from tributo.data.writing.builtins import default_write_gateway
    from tributo.data.writing.contracts import WriteBindingError, WriteRequest

    ds = MagicMock()
    target = str(tmp_path / "out")
    gateway = default_write_gateway()
    request = WriteRequest(
        engine="ray",
        target_kind="parquet",
        mode=WriteMode.APPEND,
        target=target,
        ray_options={"future_nested": {"enabled": False}, "compression": "snappy"},
    )
    gateway.execute(request, RayDataHandle(ds))
    assert ds.write_parquet.call_args.kwargs["future_nested"] == {"enabled": False}
    assert ds.write_parquet.call_args.kwargs["compression"] == "snappy"
    conflict = request.model_copy(update={"options": {"compression": "gzip"}})
    with pytest.raises(WriteBindingError):
        gateway.execute(conflict, RayDataHandle(ds))
    ds.write_parquet.assert_called_once()


@pytest.mark.ci_safe
@pytest.mark.parametrize("ray_local_runtime", [2], indirect=True)
def test_parquet_callback_matches_receipt(
    tmp_path: Path, ray_local_runtime: None
) -> None:
    import ray.data

    target = tmp_path / "results"
    sink = ParquetResultSink(
        ray_objects={
            "arrow_parquet_args_fn": lambda: {
                "compression": "zstd",
                "use_dictionary": False,
            }
        },
        ray_objects_digest="c" * 64,
    )
    receipt = sink.write(
        ray.data.from_items([{"x": 1}]),
        ParquetResultSinkRequest(
            uri=str(target),
            compression="zstd",
            ray_options={"arrow_open_stream_args": {"compression": "zstd"}},
        ),
        run_id="run",
        plan_digest="a" * 64,
    )
    codec = (
        pq.read_metadata(next(target.rglob("*.parquet")))
        .row_group(0)
        .column(0)
        .compression
    )
    assert codec.lower() == receipt.metadata["compression"] == "zstd"


def test_native_write_objects_are_runtime_only(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    from tributo.data.base import WriteMode
    from tributo.data.ingestion import RayDataHandle
    from tributo.data.writing.builtins import default_write_gateway
    from tributo.data.writing.contracts import WriteBindingError, WriteRequest

    writer = MagicMock()
    handle = RayDataHandle(writer)
    gateway = default_write_gateway()
    request = WriteRequest(
        engine="ray",
        target_kind="parquet",
        target=str(tmp_path / "out"),
        mode=WriteMode.APPEND,
    )

    def compression() -> dict[str, str]:
        return {"compression": "snappy"}

    objects = {"arrow_parquet_args_fn": compression}
    with pytest.raises(ValueError, match="ray_objects_digest"):
        gateway.execute(request, handle, ray_objects=objects)
    with pytest.raises(WriteBindingError):
        gateway.execute(
            request,
            handle,
            ray_objects={"filesystem": object()},
            ray_objects_digest="a" * 64,
        )
    writer.write_parquet.assert_not_called()
    receipt = gateway.execute(
        request, handle, ray_objects=objects, ray_objects_digest="a" * 64
    )
    assert writer.write_parquet.call_args.kwargs["arrow_parquet_args_fn"] is compression
    assert receipt.request_digest != request.request_digest
    assert (
        "arrow_parquet_args_fn"
        not in request.model_dump_json() + receipt.model_dump_json()
    )

    stream = {"arrow_open_stream_args": {"compression": "snappy"}}
    explicit = request.model_copy(update={"options": {"compression": "zstd"}})
    writer.reset_mock()
    with pytest.raises(WriteBindingError, match="compression"):
        gateway.execute(explicit.model_copy(update={"ray_options": stream}), handle)
    with pytest.raises(WriteBindingError, match="compression"):
        gateway.execute(
            explicit, handle, ray_objects=stream, ray_objects_digest="d" * 64
        )
    writer.write_parquet.assert_not_called()
    callback = MagicMock(return_value={"compression": "snappy"})
    gateway.execute(
        request.model_copy(update={"options": {"compression": "zstd"}}),
        handle,
        ray_objects={"arrow_parquet_args_fn": callback},
        ray_objects_digest="b" * 64,
    )
    callback.assert_not_called()
    with pytest.raises(ValueError, match="compression"):
        writer.write_parquet.call_args.kwargs["arrow_parquet_args_fn"]()
    callback.assert_called_once_with()


@pytest.mark.parametrize("generic", [False, True], ids=["parquet", "data-write"])
def test_sink_delivers_python_filename_provider(tmp_path: Path, generic: bool) -> None:
    from unittest.mock import MagicMock

    from tributo.data import DataWriteTargetRequest
    from tributo.integrations.sinks.data_write import DataWriteResultSink

    writer = MagicMock()
    provider = object()
    target = str(tmp_path / "result")
    sink_type = DataWriteResultSink if generic else ParquetResultSink
    request = (
        DataWriteTargetRequest(target=target, target_kind="parquet")
        if generic
        else ParquetResultSinkRequest(uri=target)
    )

    def deliver(identity: str) -> str:
        sink = sink_type(
            ray_objects={"filename_provider": provider}, ray_objects_digest=identity
        )
        return sink.write(writer, request, run_id="run", plan_digest="a" * 64).result_id

    assert deliver("b" * 64) != deliver("c" * 64)
    assert writer.write_parquet.call_args.kwargs["filename_provider"] is provider


@pytest.mark.ci_safe
@pytest.mark.parametrize("ray_local_runtime", [2], indirect=True)
def test_local_actor_and_serve_options(ray_local_runtime: None) -> None:
    import ray.data
    from ray import serve

    from tributo._common.ray_options import batch_options
    from tributo._common.serve_utils import deploy_serve_app
    from tributo.inference import RayExecutionPolicy

    class Echo:
        def __call__(self, value: Any) -> Any:
            return value

    policy = RayExecutionPolicy(
        ray_options={
            "map_batches": {"batch_size": 1, "zero_copy_batch": False},
            "actor_pool": {"size": 1},
        }
    )
    ds = ray.data.from_items([{"id": 1}]).map_batches(
        Echo, **batch_options(policy, ray.data.ActorPoolStrategy, batch_format="numpy")
    )
    assert ds.take_all() == [{"id": 1}]
    app = "tributo-native-options-test"
    assert not serve.status().applications
    try:
        deploy_serve_app(
            Echo,
            app_name=app,
            route_prefix=None,
            enable_http=False,
            ray_options={
                "deployment": {
                    "max_ongoing_requests": 3,
                    "ray_actor_options": {"num_cpus": 0.5},
                }
            },
        )
        assert serve.get_app_handle(app).remote(42).result(timeout_s=20) == 42
    finally:
        serve.delete(app)
