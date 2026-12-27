"""Execute a pinned inference request and commit its local Parquet results."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import Literal
from uuid import UUID, uuid4

import pyarrow.parquet as pq
import ray
from pydantic import Field
from ray.data.block import BlockAccessor
from ray.data.datasource import Datasink

from tributo.inference import resolve_inference, run_resolved_inference
from tributo.inference.contracts import (
    BundleModelReference,
    InferenceRequest,
    ParquetResultSinkRequest,
    ResultSinkReceipt,
)

from .contracts import PlatformModel, RuntimeProfile, credentials, read_deployment
from .destinations import Delivery, Destination, deliver
from .events import Level, event, trace
from .training import Digest, verify_worker_target

REQUEST_ENV = "TRIBUTO_PLATFORM_PREDICTION_REQUEST"


class PredictionExecution(PlatformModel):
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
    def output(self) -> Path:
        return Path(self.request.result_sink.uri)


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


def _commit(path: Path, payload: str) -> None:
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)


def read_prediction(execution: PredictionExecution) -> PredictionReceipt | None:
    path = execution.output / "receipt.json"
    try:
        with path.open("rb") as stream:
            raw = stream.read((1 << 20) + 1)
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


def read_fragments(output: Path, receipt: PredictionReceipt) -> PredictionManifest:
    if (
        receipt.sink is None
        or receipt.sink.uri != str(output)
        or receipt.fragments_sha256 is None
    ):
        raise ValueError("The prediction receipt is missing its result reference.")
    raw = (output / "fragments.json").read_bytes()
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
    for fragment in manifest.fragments:
        path = output / fragment.name
        if path.is_symlink() or _digest(path) != fragment.sha256:
            raise ValueError("A prediction fragment changed.")
    return manifest


class LocalParquetDatasink(Datasink):
    supports_distributed_writes = False

    def __init__(self, directory: Path, compression: str) -> None:
        self.directory = directory
        self.compression = compression
        self.manifest = PredictionManifest(fragments=(), rows=0)

    def write(self, blocks, ctx) -> list[Fragment]:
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


class LocalParquetResultSink:
    api_version = 1
    sink_id = "parquet-v1"

    def __init__(self, destination: Destination | None = None):
        self.destination = destination
        self.delivery: Delivery | None = None

    def write(
        self, dataset, request, *, run_id: str, plan_digest: str
    ) -> ResultSinkReceipt:
        if not isinstance(request, ParquetResultSinkRequest):
            raise ValueError("Expected the built-in Parquet result configuration.")
        directory = Path(request.uri)
        event("write")
        writer = LocalParquetDatasink(directory, request.compression)
        dataset.write_datasink(writer)
        manifest = writer.manifest.model_dump_json()
        _commit(directory / "fragments.json", manifest)
        if self.destination:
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
    if (
        deployment.prediction_output is None
        or directory != deployment.prediction_output / str(execution.attempt_id)
    ):
        raise ValueError("The prediction output is outside the configured directory.")
    directory.mkdir(parents=True, exist_ok=False)
    ray.init(address="auto")
    fields = {}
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
        sink = LocalParquetResultSink(execution.destination)
        result = run_resolved_inference(plan, sink=sink)
        status = result.status
        fields = {
            "bundle_id": result.bundle_id,
            "manifest_sha256": result.manifest_sha256,
            "sdk_plan_digest": result.plan_digest,
            "sink": result.sink_receipt,
            "delivery": sink.delivery,
        }
        if status == "succeeded":
            seconds = monotonic() - started
            fields["fragments_sha256"] = _digest(directory / "fragments.json")
            manifest = PredictionManifest.model_validate_json(
                (directory / "fragments.json").read_bytes()
            )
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
    except Exception as error:
        trace(error)
        status = "failed"
        fields = {
            "diagnostic": f"Prediction could not complete ({type(error).__name__})."
        }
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
    _commit(directory / "receipt.json", receipt.model_dump_json())
    return 0 if status == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
