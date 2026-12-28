"""Execute a pinned inference request and publish its attempt receipt."""

import hashlib
import io
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile
from time import monotonic
from typing import Literal
from uuid import UUID, uuid4

import pyarrow.parquet as pq
import ray
from pydantic import Field
from ray.data.block import BlockAccessor
from ray.data.datasource import Datasink

from tributo.data import DataWriteTargetRequest
from tributo.inference import resolve_inference, run_resolved_inference
from tributo.inference.contracts import (
    BundleModelReference,
    InferenceRequest,
    ParquetResultSinkRequest,
    ResultSinkReceipt,
)

from . import result_storage as storage
from .contracts import PlatformModel, RuntimeProfile, credentials, read_deployment
from .destinations import (
    Delivery,
    Destination,
    S3Destination,
    deliver,
    validate_direct_table,
)
from .events import Level, event, trace
from .training import Digest, verify_worker_target

REQUEST_ENV = "TRIBUTO_PLATFORM_PREDICTION_REQUEST"
DIRECT_WRITE_WARNING = "Doris write not confirmed. Some rows may have been written. Check the table before submitting again."


class PredictionExecution(PlatformModel):
    doris_output: str | None = None
    receipt_uri: str | None = None
    receipt_profile: str | None = None
    destination: Destination | None = None
    kind: Literal["prediction"] = "prediction"
    log_level: Level = "INFO"
    algorithm: str | None = None
    task_type: str | None = None
    label_column: str | None = None
    treatment_column: str | None = None
    truth_column: str | None = None
    evaluation_id: str | None = None
    explanation_id: str | None = None
    example: bool = False
    example_dataset: Literal["Covertype", "Criteo Uplift"] | None = None
    class_prior: float | None = None
    version: Literal[1] = 1
    project: str
    run_id: UUID
    attempt_id: UUID
    submission_id: str
    request_digest: Digest
    cluster_id: str
    profile: RuntimeProfile
    model_version: UUID
    bundle_id: str
    request: InferenceRequest
    credential_ref: str | None = None
    dataset_revision: UUID | None = None

    @property
    def model_digest(self) -> str | None:
        model = self.request.model
        if not isinstance(model, BundleModelReference):
            raise ValueError("A registered Bundle is required.")
        return model.expected_manifest_sha256

    @property
    def output(self) -> storage.Directory:
        sink = self.request.result_sink
        if self.doris_output:
            if not self.receipt_uri:
                raise ValueError("Missing attempt receipt location.")
            return storage.location(self.receipt_uri, self.receipt_profile)
        if not isinstance(sink, ParquetResultSinkRequest):
            raise ValueError("Expected a Parquet result.")
        return storage.location(sink.uri, sink.storage_profile)

    def direct_result(self, receipt) -> ResultSinkReceipt:
        _check_attempt(self, receipt)
        request = self.request.result_sink
        sink = receipt.sink
        if (
            not isinstance(request, DataWriteTargetRequest)
            or not self.doris_output
            or receipt.bundle_id != self.bundle_id
            or receipt.manifest_sha256 != self.model_digest
            or receipt.delivery is not None
            or receipt.fragments_sha256 is not None
            or sink is None
            or sink.sink_id != request.sink_id
            or sink.uri != request.target
            or sink.metadata.get("binding_id") != "tributo.ray.doris"
            or sink.metadata.get("target_kind") != "doris"
            or sink.metadata.get("committed") != "true"
        ):
            raise ValueError("Doris write was not confirmed.")
        return sink

    def result_manifest(self, receipt):
        _check_attempt(self, receipt)
        return _manifest(self.output, receipt)

    def result_reader(self, deployment):
        """Return access to approved members of this attempt only."""
        from functools import partial

        self.check_storage(deployment)
        return partial(storage.reader, self.output)

    def check_storage(self, deployment, *, scan_inputs: bool = False) -> None:
        target = deployment.clusters.get(self.profile.target)
        if target is None or (target.instance, target.environment) != (
            self.profile.instance,
            self.profile.environment,
        ):
            raise ValueError("The registered cluster has changed.")
        policy = target.prediction
        sink = self.request.result_sink
        if self.doris_output:
            output = target.doris_outputs.get(self.doris_output)
            if output is None or self.destination or sink != output.request():
                raise ValueError("The Doris output is no longer authorized.")
            uri, profile = self.receipt_uri, self.receipt_profile
        elif isinstance(sink, ParquetResultSinkRequest):
            uri, profile = sink.uri, sink.storage_profile
        else:
            raise ValueError("Unexpected prediction output.")
        if (
            self.project != deployment.project
            or uri != deployment.result_uri(target, self.attempt_id)
            or profile != (policy.storage_profile if policy else None)
        ):
            raise ValueError("The prediction result location changed.")
        if policy:
            source = self.request.input.source
            if source.type == "sql" and not any(
                s.host == source.host
                and s.database == source.database
                and s.port == source.port
                and s.http_port == source.http_port
                and s.dialect == source.dialect
                and self.credential_ref == s.worker_ref
                for s in deployment.sources.values()
            ):
                raise ValueError("The prediction source is no longer authorized.")
            check_remote_input(self.request, policy, scan=scan_inputs)
            if self.destination or self.example:
                raise ValueError(
                    "Secondary destinations and local examples require a local runtime."
                )


def _check_attempt(execution, receipt):
    if (
        receipt.run_id,
        receipt.attempt_id,
        receipt.request_digest,
        receipt.submission_id,
        receipt.model_version,
        receipt.status,
    ) != (
        execution.run_id,
        execution.attempt_id,
        execution.request_digest,
        execution.submission_id,
        execution.model_version,
        "succeeded",
    ):
        raise ValueError("Prediction attempt mismatch.")


def check_remote_input(request, policy, *, scan: bool = True) -> None:
    model = request.model
    if (
        not isinstance(model, BundleModelReference)
        or model.unsafe
        or not policy.permits(model.uri, scan=scan)
    ):
        raise ValueError("Use a safe model under an authorized storage root.")
    source = request.input.source
    if source.type == "sql":
        return
    path = getattr(source, "path", None)
    if not isinstance(path, str) or not policy.permits(path, scan=scan):
        raise ValueError("Choose a managed database or an authorized shared file.")


class Fragment(PlatformModel):
    name: str = Field(pattern=r"^[0-9a-f]{32}\.parquet$")
    sha256: Digest


class PredictionManifest(PlatformModel):
    fragments: tuple[Fragment, ...]
    rows: int = Field(ge=0)


def source_fingerprint(source) -> str | None:
    """Pin eligible local inputs. A missing fingerprint only disables explanations."""
    if source.type not in {"parquet", "csv"} or not Path(source.path).is_absolute():
        return None
    root = Path(source.path)
    try:
        if root.is_symlink():
            return None
        if root.is_file():
            return _digest(root)
        digest = hashlib.sha256()
        for path in sorted(root.iterdir()):
            if (
                path.is_symlink()
                or not path.is_file()
                or path.suffix.lower() != "." + source.type
            ):
                return None
            digest.update(path.name.encode() + b"\0" + bytes.fromhex(_digest(path)))
        return digest.hexdigest()
    except OSError:
        return None


class PredictionReceipt(PlatformModel):
    delivery: Delivery | None = None
    version: Literal[1] = 1
    run_id: UUID
    attempt_id: UUID
    submission_id: str
    request_digest: Digest
    model_version: UUID
    bundle_id: str | None = None
    manifest_sha256: Digest | None = None
    sdk_plan_digest: Digest | None = None
    input_sha256: Digest | None = None
    status: Literal["succeeded", "failed", "cancelled"]
    sink: ResultSinkReceipt | None = None
    fragments_sha256: Digest | None = None
    evaluation: dict | None = None
    diagnostic: str | None = None


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def commit_member(directory: storage.Directory, name: str, payload: str) -> None:
    if isinstance(directory, S3Destination):
        storage.put(directory, name, io.BytesIO(payload.encode()))
    else:
        _commit(directory / name, payload)


def _commit(path: Path, payload: str) -> None:
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)


def read_prediction(execution: PredictionExecution) -> PredictionReceipt | None:
    try:
        raw = storage.metadata(execution.output, "receipt.json", 1 << 20)
    except FileNotFoundError:
        return None
    if len(raw) > 1 << 20:
        raise ValueError("The prediction receipt is too large.")
    receipt = PredictionReceipt.model_validate_json(raw)
    if (
        receipt.run_id != execution.run_id
        or receipt.attempt_id != execution.attempt_id
        or receipt.submission_id != execution.submission_id
        or receipt.request_digest != execution.request_digest
        or receipt.model_version != execution.model_version
    ):
        raise ValueError("The prediction receipt does not match its Attempt.")
    return receipt


def _manifest(
    output: storage.Directory, receipt: PredictionReceipt
) -> PredictionManifest:
    if (
        receipt.sink is None
        or receipt.sink.uri != storage.uri(output)
        or receipt.fragments_sha256 is None
    ):
        raise ValueError("The prediction receipt is missing its result reference.")
    raw = storage.metadata(output, "fragments.json")
    if hashlib.sha256(raw).hexdigest() != receipt.fragments_sha256:
        raise ValueError("The prediction manifest changed.")
    if receipt.sink.result_id != receipt.fragments_sha256:
        raise ValueError(
            "The prediction result ID does not match the fragment manifest."
        )
    manifest = PredictionManifest.model_validate_json(raw)
    if (
        receipt.sink.rows_written is not None
        and receipt.sink.rows_written != manifest.rows
    ):
        raise ValueError(
            "The prediction row count does not match the fragment manifest."
        )
    if len({fragment.name for fragment in manifest.fragments}) != len(
        manifest.fragments
    ):
        raise ValueError("The prediction manifest repeats a fragment.")
    return manifest


def read_fragments(
    output: storage.Directory, receipt: PredictionReceipt, *, progress=None
) -> PredictionManifest:
    manifest = _manifest(output, receipt)
    for fragment in manifest.fragments:
        storage.verify(output, fragment, progress)
    return manifest


class LocalParquetDatasink(Datasink):
    supports_distributed_writes = False

    def __init__(self, directory: storage.Directory, compression: str) -> None:
        self.directory = directory
        self.compression = compression
        self.manifest = PredictionManifest(fragments=(), rows=0)

    def write(self, blocks, ctx) -> list[Fragment]:
        if not isinstance(self.directory, Path):
            raise ValueError("Local output requires a file path.")
        fragments = []
        for block in blocks:
            path = self.directory / f"{uuid4().hex}.parquet"
            with path.open("xb") as stream:
                pq.write_table(
                    BlockAccessor.for_block(block).to_arrow(),
                    stream,
                    compression=self.compression,
                )
            fragments.append(Fragment(name=path.name, sha256=_digest(path)))
        return fragments

    def on_write_complete(self, write_result) -> None:
        self.manifest = PredictionManifest(
            fragments=tuple(
                sorted(
                    (
                        item
                        for written in write_result.write_returns
                        for item in written
                    ),
                    key=lambda item: item.name,
                )
            ),
            rows=write_result.num_rows,
        )


class ClusterParquetDatasink(LocalParquetDatasink):
    supports_distributed_writes = True

    def write(self, blocks, ctx) -> list[Fragment]:
        if isinstance(self.directory, Path):
            return super().write(blocks, ctx)
        fragments = []
        for block in blocks:
            name = f"{uuid4().hex}.parquet"
            with TemporaryFile() as stream:
                pq.write_table(
                    BlockAccessor.for_block(block).to_arrow(),
                    stream,
                    compression=self.compression,
                )
                stream.seek(0)
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                storage.put(self.directory, name, stream)
            fragments.append(Fragment(name=name, sha256=digest))
        return fragments


class LocalParquetResultSink:
    api_version = 1
    sink_id = "parquet-v1"

    def __init__(self, destination: Destination | None = None, *, distributed=False):
        self.distributed = distributed
        self.destination = destination
        self.delivery: Delivery | None = None

    def write(
        self, dataset, request, *, run_id: str, plan_digest: str
    ) -> ResultSinkReceipt:
        if not isinstance(request, ParquetResultSinkRequest):
            raise ValueError("Expected the built-in Parquet result configuration.")
        directory = storage.location(request.uri, request.storage_profile)
        event("write")
        writer_type = (
            ClusterParquetDatasink if self.distributed else LocalParquetDatasink
        )
        writer = writer_type(directory, request.compression)
        dataset.write_datasink(writer)
        manifest = writer.manifest.model_dump_json()
        commit_member(directory, "fragments.json", manifest)
        if self.destination:
            if not isinstance(directory, Path):
                raise ValueError("External delivery needs a local file.")
            event("external")
            self.delivery = deliver(self.destination, directory, writer.manifest)
            event("delivered", self.delivery.rows)
        return ResultSinkReceipt(
            sink_id=self.sink_id,
            result_id=hashlib.sha256(manifest.encode()).hexdigest(),
            uri=request.uri,
            rows_written=writer.manifest.rows,
        )


def main() -> int:
    execution = PredictionExecution.model_validate_json(os.environ[REQUEST_ENV])
    from tributo._common.logging import configure_logging

    configure_logging(level=execution.log_level)
    event("predict")
    event("actors", execution.request.execution.concurrency, "DEBUG")
    deployment = read_deployment(os.environ["TRIBUTO_PLATFORM_CONFIG"])
    verify_worker_target(execution, deployment)
    directory = execution.output
    execution.check_storage(deployment, scan_inputs=True)
    if isinstance(directory, Path):
        directory.mkdir(parents=True, exist_ok=False)
    ray.init(address="auto")
    fields = {}
    write_started = False
    try:
        if execution.credential_ref:
            # This Ray job owns the process. Resolve only here, after transport.
            auth = credentials(execution.credential_ref)
            dialect = execution.request.input.source.dialect
            prefix = f"TRIBUTO_{dialect.upper()}"
            os.environ[prefix + "_USER"] = auth.username
            os.environ[prefix + "_PASSWORD"] = auth.password.get_secret_value()
        plan = resolve_inference(execution.request)
        if (plan.run_id, plan.attempt_id, plan.submission_id) != (
            str(execution.run_id),
            str(execution.attempt_id),
            execution.submission_id,
        ):
            raise ValueError("The SDK resolved a different prediction identity.")
        event("loaded")
        if execution.request.preprocessing:
            event("preprocess")
        event("batch")
        fingerprint = (
            source_fingerprint(execution.request.input.source)
            if execution.explanation_id
            else None
        )
        started = monotonic()
        target = deployment.clusters[execution.profile.target]
        if execution.doris_output:
            # The SDK binds data-write-v1 through its registered result sink.
            validate_direct_table(
                target.doris_outputs[execution.doris_output], execution.request
            )
            write_started = True
            result = run_resolved_inference(plan)
            delivery = None
        else:
            sink = LocalParquetResultSink(
                execution.destination, distributed=target.prediction is not None
            )
            result = run_resolved_inference(plan, sink=sink)
            delivery = sink.delivery
        status = result.status
        fields = {
            "bundle_id": result.bundle_id,
            "manifest_sha256": result.manifest_sha256,
            "sdk_plan_digest": result.plan_digest,
            "sink": result.sink_receipt,
            "delivery": delivery,
        }
        if status == "succeeded" and execution.doris_output:
            if result.sink_receipt and result.sink_receipt.rows_written is not None:
                event("rows", result.sink_receipt.rows_written)
        elif status == "succeeded":
            seconds = monotonic() - started
            raw = storage.metadata(directory, "fragments.json")
            fields["fragments_sha256"] = hashlib.sha256(raw).hexdigest()
            manifest = PredictionManifest.model_validate_json(raw)
            event("rows", manifest.rows)
            event("fragments", len(manifest.fragments), "DEBUG")
            if fingerprint and fingerprint == source_fingerprint(
                execution.request.input.source
            ):
                fields["input_sha256"] = fingerprint
            try:
                from .evaluation import summarize

                event("evaluation")
                fields["evaluation"] = summarize(execution, manifest, seconds)
            except Exception:
                # A metrics failure must not invalidate a committed result.
                event("skipped", level="WARNING")
                fields["evaluation"] = {
                    "seconds": seconds,
                    "throughput": manifest.rows / max(seconds, 1e-6),
                    "unavailable": True,
                }
        elif result.failure is not None:
            fields["diagnostic"] = f"Prediction failed during {result.failure.phase}."
            write_started = write_started and result.failure.phase in (
                "materialization",
                "sink",
            )
    except Exception as error:
        trace(error)
        status = "failed"
        fields = {
            "diagnostic": f"Prediction could not complete ({type(error).__name__})."
        }
    if write_started and status != "succeeded":
        fields["diagnostic"] = DIRECT_WRITE_WARNING
    receipt = PredictionReceipt(
        run_id=execution.run_id,
        attempt_id=execution.attempt_id,
        submission_id=execution.submission_id,
        request_digest=execution.request_digest,
        model_version=execution.model_version,
        status=status,
        **fields,
    )
    if status == "failed":
        event("failure", level="ERROR")
    event("published")
    commit_member(directory, "receipt.json", receipt.model_dump_json())
    return 0 if status == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
