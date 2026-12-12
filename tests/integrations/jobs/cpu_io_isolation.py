"""One Ray Jobs test with a CPU worker isolated like a GPU node."""

from __future__ import annotations

import hashlib
import io
import os
import socket
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock, patch

import boto3
import pyarrow as pa
import pyarrow.fs as fs
import pyarrow.parquet as pq
import ray
from botocore.config import Config
from ray.train import RunConfig, ScalingConfig
from ray.train.v2.api.data_parallel_trainer import DataParallelTrainer

from tributo._common.cpu_io import cpu_io_task
from tributo.data import (
    CpuIOConfig,
    IngestionGateway,
    IngestionRequest,
    ParquetSourceConfig,
    cpu_io_scope,
)
from tributo.exporting.bundle_reader import BundleReader
from tributo.exporting.manifest import ManifestSourceInfo
from tributo.exporting.models import (
    ArtifactFile,
    ArtifactRef,
    BundleRef,
    ExportExecutionResult,
    LogicalArtifact,
    NodeResult,
    ProducerInfo,
)
from tributo.exporting.publisher import Publisher
from tributo.inference.contracts import ParquetResultSinkRequest, ResolvedModelSelection
from tributo.inference.kernel import PredictionKernel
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


def _transform(batch: dict[str, Any]) -> dict[str, Any]:
    assert (
        ray.get_runtime_context().get_node_labels().get("tributo-pool")
        == "simulate-gpu"
    )
    return {"row": batch["row"], "value": batch["value"] + 1}


@ray.remote(num_cpus=1, label_selector=COMPUTE)
def _read_transform_write(address: str) -> None:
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


def _publish_bundle() -> BundleRef:
    payload = b"test-model-for-bundle-transfer"
    files = (
        ArtifactFile(
            relative_path="model.onnx",
            sha256=hashlib.sha256(payload).hexdigest(),
            size_bytes=len(payload),
            role="model",
        ),
    )
    artifact = LogicalArtifact(
        name="model",
        format="onnx",
        flavor_id="onnx-runtime-v1",
        files=files,
        entrypoint="model.onnx",
        tree_digest=LogicalArtifact.compute_tree_digest(files),
        producer=ProducerInfo(exporter_id="test-v1"),
    )
    with TemporaryDirectory() as directory:
        staging = Path(directory)
        output = staging / "nodes/model/artifact/model.onnx"
        output.parent.mkdir(parents=True)
        output.write_bytes(payload)
        result = Publisher().publish(
            execution=ExportExecutionResult(
                execution_id="cpu-io-test",
                status="succeeded",
                node_results=(
                    NodeResult(
                        node_id="model",
                        target_name="model",
                        status="succeeded",
                        required=True,
                        publish=True,
                        exporter_id="test-v1",
                        artifact_ref=ArtifactRef(
                            node_id="model",
                            artifact_name="model",
                            tree_digest=artifact.tree_digest,
                        ),
                    ),
                ),
                roles={"inference": "model"},
                staged_artifacts={"model": artifact},
            ),
            staging_root=staging,
            bundle_uri=f"s3://{BUCKET}/bundles",
            bundle_id="cpu-io-model",
            execution_id="cpu-io-test",
            tributo_version="2.2.0.dev0",
            source_info=ManifestSourceInfo(
                source_kind="pytorch_result",
                framework="pytorch",
                framework_version="2.5.0",
                task_type="classification",
            ),
        )
    return BundleRef(
        canonical_uri=result.result.canonical_uri,
        bundle_id=result.result.bundle_id,
        manifest_sha256=result.result.manifest_sha256,
    )


@ray.remote(num_cpus=1, label_selector=COMPUTE)
def _check_bundle(bundle: BundleRef, address: str) -> None:
    _assert_storage_blocked(address)
    factory = BundlePredictionKernelFactory(
        ResolvedModelSelection(
            bundle_ref=bundle,
            role="inference",
            flavor_id="onnx-runtime-v1",
            source_provenance="cpu-io-test",
        )
    ).prepare_cpu_io(CPU)
    loaded: list[str] = []

    def load_local(uri: str) -> Any:
        reader = BundleReader()
        with reader.open_artifact(uri, role="inference") as artifact:
            assert (
                artifact.entrypoint_path.read_bytes()
                == b"test-model-for-bundle-transfer"
            )
        loaded.append(uri)
        return Mock(spec=PredictionKernel)

    with patch.object(BundlePredictionKernelFactory, "_load", side_effect=load_local):
        kernel = factory.create()
    assert loaded[0].startswith("file://")
    kernel.close()
    assert not Path(loaded[0].removeprefix("file://")).exists()


def _cpu_pool_after_delay(seconds: int) -> str:
    time.sleep(seconds)
    return ray.get_runtime_context().get_node_labels()["tributo-pool"]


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
    buffer = io.BytesIO()
    pq.write_table(pa.table({"row": [1, 2], "value": [10, 20]}), buffer)
    client.put_object(Bucket=BUCKET, Key="input.parquet", Body=buffer.getvalue())
    ray.get(_read_transform_write.remote(address), timeout=45)
    keys = client.list_objects_v2(Bucket=BUCKET, Prefix="result/").get("Contents", [])
    rows = []
    for item in keys:
        if not item["Key"].endswith(".parquet"):
            continue
        payload = client.get_object(Bucket=BUCKET, Key=item["Key"])["Body"].read()
        rows.extend(pq.read_table(io.BytesIO(payload)).to_pylist())
    assert sorted(rows, key=lambda row: row["row"]) == [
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
    ray.get(_check_bundle.remote(_publish_bundle(), address), timeout=25)
    print("CPU Bundle prefetch and local materialization passed", flush=True)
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
