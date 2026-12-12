"""Exercise DNN training and inference on a CPU node isolated like a GPU node."""

from __future__ import annotations

import io
import os
import socket
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import boto3
import numpy as np
import pyarrow as pa
import pyarrow.fs as fs
import pyarrow.parquet as pq
import ray
from botocore.config import Config
from ray.train import RunConfig
from ray.train.v2.api.config import ScalingConfig
from ray.train.v2.api.data_parallel_trainer import DataParallelTrainer
from ray.util.state import list_actors

from tributo._common.cpu_io import cpu_io_task
from tributo.algorithms import (
    AlgorithmOperation,
    AlgorithmRequest,
    ExecutionProfile,
    ExecutionRequest,
    InputBinding,
    WorkerResources,
    build_algorithm_dispatcher,
)
from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
from tributo.data import (
    CpuIOConfig,
    IngestionGateway,
    IngestionRequest,
    ParquetSourceConfig,
    ReadOptions,
    cpu_io_scope,
)
from tributo.exporting.models import BundleRef
from tributo.inference import (
    BundleModelReference,
    InferenceRequest,
    InputBindingSpec,
    OutputBindingSpec,
    ParquetResultSinkRequest,
    RayExecutionPolicy,
    TensorInputBinding,
    TensorOutputBinding,
    run_inference,
)
from tributo.inference.contracts import ResolvedModelSelection
from tributo.integrations.algorithm_inputs import (
    INGESTION_RESOLVER_ID,
    IngestionInputInvocation,
)
from tributo.integrations.model_runtimes.bundle import BundlePredictionKernelFactory
from tributo.integrations.sinks.parquet import ParquetResultSink
from tributo.training.checkpoint_io import (
    fit_on_cpu,
    open_checkpoint,
    report_checkpoint,
)

CPU = CpuIOConfig(label_selector={"tributo-pool": "cpu"})
COMPUTE = {"tributo-pool": "simulate-gpu"}
BUCKET = "cpu-io"
FEATURES = ("usage", "tenure")
TRAIN_ROWS = 64


def _assert_storage_blocked(address: str) -> None:
    assert (
        ray.get_runtime_context().get_node_labels().get("tributo-pool")
        == "simulate-gpu"
    )
    try:
        connection = socket.create_connection((address, 9000), timeout=1)
    except (TimeoutError, OSError):
        return
    with connection:
        raise AssertionError("The simulated GPU can connect to storage")


def _transform(batch: Any) -> dict[str, Any]:
    assert (
        ray.get_runtime_context().get_node_labels().get("tributo-pool")
        == "simulate-gpu"
    )
    return {"row": batch["row"], "value": batch["value"] + 1}


@ray.remote(num_cpus=1, label_selector=COMPUTE)
def _read_transform_write(address: str) -> str:
    _assert_storage_blocked(address)
    with cpu_io_scope(CPU):
        opened = IngestionGateway().open(
            IngestionRequest(
                source=ParquetSourceConfig(path=f"s3://{BUCKET}/input.parquet"),
                engine="ray",
            )
        )
        try:
            output = opened.handle.dataset.map_batches(
                _transform, batch_format="numpy", label_selector=COMPUTE
            )
            ParquetResultSink().write(
                output,
                ParquetResultSinkRequest(
                    uri=f"s3://{BUCKET}/result",
                    max_bytes=1024 * 1024,
                ),
                run_id="cpu-io-test",
                plan_digest="0" * 64,
            )
        finally:
            opened.close()
    return ray.get_runtime_context().get_node_id()


def _checkpoint_worker(config: dict[str, str]) -> None:
    _assert_storage_blocked(config["address"])
    with cpu_io_scope(CPU), TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "model.txt").write_text("saved on CPU", encoding="utf-8")
        report_checkpoint({"saved": 1}, root)


@ray.remote(num_cpus=1, label_selector=COMPUTE)
def _check_checkpoint(checkpoint: Any, address: str) -> None:
    _assert_storage_blocked(address)
    with cpu_io_scope(CPU), open_checkpoint(checkpoint) as directory:
        assert (Path(directory) / "model.txt").read_text() == "saved on CPU"


def _write_parquet(client: Any, key: str, table: pa.Table) -> None:
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    client.put_object(Bucket=BUCKET, Key=key, Body=buffer.getvalue())


def _read_parquet_rows(client: Any, prefix: str) -> list[dict[str, Any]]:
    rows = []
    for item in client.list_objects_v2(Bucket=BUCKET, Prefix=prefix)["Contents"]:
        if item["Key"].endswith(".parquet"):
            payload = client.get_object(Bucket=BUCKET, Key=item["Key"])["Body"].read()
            rows.extend(pq.read_table(io.BytesIO(payload)).to_pylist())
    return sorted(rows, key=lambda row: row["row"])


def _train_dnn(compute_node: str) -> BundleRef:
    training = IngestionRequest(
        source=ParquetSourceConfig(path=f"s3://{BUCKET}/dnn/input/"),
        engine="ray",
        read_options=ReadOptions(target_parallelism=2),
    )
    inputs = {"training": IngestionInputInvocation(request=training)}
    request = ExecutionRequest(
        profile=ExecutionProfile.CLUSTER,
        worker_count=2,
        resources_per_worker=WorkerResources(custom={"dnn_worker": 1}),
        cpu_io=CPU,
        algorithm_request=AlgorithmRequest(
            algorithm="dnn",
            operation=AlgorithmOperation.FIT,
            input_binding=InputBinding(
                name="train",
                resolver_id=INGESTION_RESOLVER_ID,
                reference="training",
                feature_names=FEATURES,
                label_name="label",
            ),
            algorithm_config={
                "model": {"input_features": len(FEATURES), "hidden_units": [8, 4]},
                "training": {"epochs": 1, "batch_size": 8, "seed": 7},
                "ray": {
                    "storage_path": (
                        f"s3://{BUCKET}/dnn/checkpoints"
                        "?scheme=http&endpoint_override=storage:9000&region=us-east-1"
                    )
                },
                "output": {"bundle_uri": f"s3://{BUCKET}/dnn/bundles"},
            },
        ),
    )
    result = build_algorithm_dispatcher().execute(
        request,
        InputExecutionContext(inputs),
        resolution_context=InputResolutionContext(values=inputs),
    )
    assert result.execution.status == "succeeded"
    receipt = result.execution_receipt
    assert receipt is not None and receipt.distributed
    assert {worker.node_id for worker in receipt.workers} == {compute_node}
    assert sum(worker.input_rows["train"] for worker in receipt.workers) == TRAIN_ROWS
    assert np.isfinite(result.execution.metrics["train_loss"])
    outputs = result.execution.outputs
    assert outputs["bundle_uri"].startswith(f"s3://{BUCKET}/dnn/bundles/")
    return BundleRef(
        canonical_uri=outputs["bundle_uri"],
        bundle_id=outputs["bundle_id"],
        manifest_sha256=outputs["manifest_sha256"],
    )


@ray.remote(num_cpus=1, label_selector=COMPUTE)
def _local_scores(bundle: BundleRef, features: np.ndarray, address: str) -> np.ndarray:
    """Load the same ONNX Bundle from local staging on the isolated node."""
    _assert_storage_blocked(address)
    factory = BundlePredictionKernelFactory(
        ResolvedModelSelection(
            bundle_ref=bundle,
            role="inference",
            flavor_id="onnx-runtime-v1",
            source_provenance="cpu-io-test",
        )
    ).prepare_cpu_io(CPU)
    kernel = factory.create()
    try:
        assert hasattr(kernel, "staging")
        staging = Path(kernel.staging.name)
        assert (staging / "manifest.json").is_file()
        scores = kernel.predict({"features": features})["output"].reshape(-1)
    finally:
        kernel.close()
    assert not staging.exists()
    return scores


def _check_dnn(client: Any, compute_node: str, address: str) -> None:
    rng = np.random.default_rng(7)
    features = rng.normal(size=(TRAIN_ROWS + 16, len(FEATURES))).astype(np.float32)
    table = pa.table(
        {
            "row": np.arange(len(features)),
            "usage": features[:, 0],
            "tenure": features[:, 1],
            "label": (features.sum(axis=1) > 0).astype(np.int64),
        }
    )
    for part in range(2):
        block = table.slice(part * (TRAIN_ROWS // 2), TRAIN_ROWS // 2)
        _write_parquet(client, f"dnn/input/part-{part}.parquet", block)
    held_out = table.slice(TRAIN_ROWS)
    _write_parquet(client, "dnn/test.parquet", held_out)

    bundle = _train_dnn(compute_node)
    objects = client.list_objects_v2(Bucket=BUCKET, Prefix="dnn/checkpoints/")
    assert any(obj["Key"].endswith("/model.pt") for obj in objects["Contents"])
    print(
        "DNN trained on isolated workers and published a checkpoint and Bundle",
        flush=True,
    )

    request = InferenceRequest(
        model=BundleModelReference.from_bundle_ref(bundle),
        input=IngestionRequest(
            source=ParquetSourceConfig(path=f"s3://{BUCKET}/dnn/test.parquet"),
            engine="ray",
        ),
        input_binding=InputBindingSpec(
            tensors=(
                TensorInputBinding(
                    tensor_name="features", columns=FEATURES, dtype="float32"
                ),
            ),
            passthrough_columns=("row",),
        ),
        output_binding=OutputBindingSpec(
            tensors=(
                TensorOutputBinding(
                    tensor_name="output",
                    column="score",
                    semantic="score",
                    squeeze_singleton=True,
                ),
            )
        ),
        # Only the isolated CPU node advertises a logical GPU. ONNX runs on CPU.
        execution=RayExecutionPolicy(
            cpu_io=CPU, concurrency=1, batch_size=8, num_gpus_per_actor=1
        ),
        result_sink=ParquetResultSinkRequest(uri=f"s3://{BUCKET}/dnn/predictions"),
    )
    result = run_inference(request)
    assert result.status == "succeeded", result.failure
    assert result.manifest_sha256 == bundle.manifest_sha256
    actors = list_actors(
        filters=[("job_id", "=", ray.get_runtime_context().get_job_id())]
    )
    assert {
        actor.node_id for actor in actors if "KernelBatchPredictor" in actor.class_name
    } == {compute_node}
    rows = _read_parquet_rows(client, "dnn/predictions/")
    assert [row["row"] for row in rows] == held_out["row"].to_pylist()
    scores = np.asarray([row["score"] for row in rows])
    assert np.isfinite(scores).all()
    expected = ray.get(
        _local_scores.remote(bundle, features[TRAIN_ROWS:], address), timeout=30
    )
    np.testing.assert_allclose(scores, expected, rtol=1e-5, atol=1e-6)
    print(
        "Isolated DNN batch scores matched the ONNX Bundle and Parquet row IDs",
        flush=True,
    )


def _cpu_pool_after_delay(seconds: int) -> str:
    time.sleep(seconds)
    return str(ray.get_runtime_context().get_node_labels()["tributo-pool"])


@ray.remote(num_cpus=0, label_selector=COMPUTE)
def _check_cpu_task_start_timeout() -> None:
    missing_pool = CpuIOConfig(label_selector={"tributo-pool": "missing-cpu-pool"})
    with patch("tributo._common.cpu_io._CPU_IO_START_TIMEOUT_SECONDS", 1):
        try:
            cpu_io_task(missing_pool, _cpu_pool_after_delay, 0)
        except TimeoutError as exc:
            assert "missing-cpu-pool" in str(exc)
        else:
            raise AssertionError("I/O started with no matching CPU pool")

    with patch("tributo._common.cpu_io._CPU_IO_START_TIMEOUT_SECONDS", 6):
        assert cpu_io_task(CPU, _cpu_pool_after_delay, 7) == "cpu"


def main() -> None:
    ray.init(address="auto")
    endpoint = os.environ["S3_ENDPOINT"]
    address = socket.gethostbyname("storage")
    with socket.create_connection((address, 9000), timeout=3):
        pass
    for _ in range(40):
        if sum(node["Alive"] for node in ray.nodes()) >= 2:
            break
        time.sleep(0.5)
    else:
        raise AssertionError("The simulated GPU did not join Ray")
    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name="us-east-1",
        config=Config(s3={"addressing_style": "path"}),
    )
    client.create_bucket(Bucket=BUCKET)
    _write_parquet(
        client, "input.parquet", pa.table({"row": [1, 2], "value": [10, 20]})
    )
    compute_node = ray.get(_read_transform_write.remote(address), timeout=45)
    assert _read_parquet_rows(client, "result/") == [
        {"row": 1, "value": 11},
        {"row": 2, "value": 21},
    ]
    print("CPU Parquet read and write passed with compute isolated", flush=True)

    filesystem = fs.S3FileSystem(
        access_key=os.environ["AWS_ACCESS_KEY_ID"],
        secret_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        endpoint_override=f"{address}:9000",
        scheme="http",
        region="us-east-1",
    )
    checkpoint = ray.get(_fit_from_compute.remote(address, filesystem), timeout=55)
    ray.get(_check_checkpoint.remote(checkpoint, address), timeout=25)
    print(
        "CPU Train Controller and checkpoint persistence and readback passed",
        flush=True,
    )
    _check_dnn(client, compute_node, address)
    ray.get(_check_cpu_task_start_timeout.remote(), timeout=30)
    print("CPU I/O placement deadline and long operation checks passed", flush=True)


@ray.remote(num_cpus=0, label_selector=COMPUTE)
def _fit_from_compute(address: str, filesystem: fs.S3FileSystem) -> Any:
    _assert_storage_blocked(address)
    trainer = DataParallelTrainer(
        _checkpoint_worker,
        train_loop_config={"address": address},
        scaling_config=ScalingConfig(num_workers=1, label_selector=COMPUTE),
        run_config=RunConfig(
            storage_path=f"{BUCKET}/train", storage_filesystem=filesystem
        ),
    )
    result = fit_on_cpu(trainer.fit, CPU)
    assert result.checkpoint is not None
    return result.checkpoint


if __name__ == "__main__":
    main()
