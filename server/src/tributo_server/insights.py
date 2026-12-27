"""Batch explanations for a pinned Studio prediction, backed by the SDK operation store."""

import hashlib
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from uuid import UUID

import pyarrow.parquet as pq
from fastapi import APIRouter
from filelock import FileLock
from pydantic import Field

from tributo.data.ingestion import IngestionRequest
from tributo.data.persistence import inspect_parquet_output
from tributo.data.transform_ir import Limit, TransformPipeline
from tributo.explainability import (
    ExplainabilityLimits,
    ExplainabilityRequest,
    ResultPolicy,
)
from tributo.explainability.job_runner import (
    explainability_submission_id,
    submit_explainability_job,
)
from tributo.integrations.model_runtimes.explainability import (
    BundleExplainabilityModelProvider,
)
from tributo.integrations.sinks.explainability import ParquetExplainabilityResultStore
from tributo.integrations.storage.json_operation_store import JsonFileOperationStore

from .platform_probe import ProbeClient, RayJobNotFound
from .run_store import RunStore
from .tributo_platform_worker.contracts import PlatformError, PlatformModel
from .tributo_platform_worker.prediction import (
    PredictionExecution,
    PredictionReceipt,
    read_fragments,
    source_fingerprint,
)

_KIND = "shap_operation"


class Explain(PlatformModel):
    request_key: UUID | None = None
    model_version: UUID
    run_id: UUID
    attempt_id: UUID
    rows: int = Field(default=100, ge=1, le=1000, strict=True)
    feature_values: bool = Field(default=False, strict=True)


def summarize(directory: Path, receipt, values: bool):
    """Keep output spaces separate. Never expose raw values without consent."""
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    for path in sorted(directory.rglob("*.parquet")):
        if path.is_symlink() or not path.resolve().is_relative_to(directory):
            raise ValueError("Invalid result member")
        with pq.ParquetFile(path) as data:
            for batch in data.iter_batches(batch_size=2048):
                for row in batch.to_pylist():
                    output = row["output_id"]
                    sample = row["input_id"]
                    feature = row["feature_name"]
                    key = (output, sample, feature)
                    contribution = float(row["contribution"])
                    if (
                        not math.isfinite(contribution)
                        or key in seen
                        or row["model_digest"] != receipt.model_digest
                        or row["feature_view"] != receipt.feature_view
                        or row["output_target"] != receipt.output_target
                    ):
                        raise ValueError("Invalid explanation membership")
                    seen.add(key)
                    groups[output][feature].append(abs(contribution))
    if len(seen) != receipt.explanation_rows:
        raise ValueError("Explanation count changed")
    displays = {}
    for output, features in groups.items():
        if any(len(vals) != receipt.input_rows for vals in features.values()):
            raise ValueError("Missing feature contributions")
        displays[output] = {
            "importance": {
                name: math.fsum(vals) / len(vals) for name, vals in features.items()
            },
            "samples": {},
        }
    # Return complete feature sets for a bounded number of rows per output.
    for path in sorted(directory.rglob("*.parquet")):
        with pq.ParquetFile(path) as data:
            for batch in data.iter_batches(batch_size=2048):
                for row in batch.to_pylist():
                    report = displays[row["output_id"]]
                    samples = report["samples"]
                    key = row["input_id"]
                    if key not in samples and len(samples) >= min(
                        100, 4096 // max(1, len(report["importance"]))
                    ):
                        continue
                    sample = samples.setdefault(
                        key,
                        {
                            "base": row["base_value"],
                            "prediction": row["model_output"],
                            "features": [],
                        },
                    )
                    sample["features"].append(
                        {
                            "name": row["feature_name"],
                            "contribution": row["contribution"],
                            "value": row.get("feature_value") if values else None,
                        }
                    )
    return displays


def report(folder: Path, info: dict):
    record = JsonFileOperationStore(folder / "operations").get_explainability(
        info["operation"]
    )
    if not record or record.status != "succeeded":
        return {"state": record.status if record else "pending"}
    directory = Path(record.result_uri).resolve()
    if (
        not directory.is_relative_to((folder / "result" / "attempts").resolve())
        or record.bundle_digest != info["digest"]
        or not record.receipt_uri
        or Path(record.receipt_uri).resolve() != directory / "receipt.json"
        or (directory / "receipt.json").is_symlink()
    ):
        raise ValueError("Invalid explanation location")
    receipt = ParquetExplainabilityResultStore().read_receipt(
        record.receipt_uri, storage_profile=None
    )
    if (
        not receipt
        or receipt.operation_id != info["operation"]
        or receipt.request_id != info["operation"]
        or receipt.status != "succeeded"
        or receipt.bundle_digest != record.bundle_digest
        or receipt.bundle_id != info["bundle_id"]
        or receipt.result_uri != record.result_uri
        or receipt.model_digest != info["model_digest"]
    ):
        raise ValueError("Invalid explanation receipt")
    checked = inspect_parquet_output(record.result_uri)
    if (checked.digest, checked.rows, checked.total_bytes) != (
        receipt.result_digest,
        receipt.explanation_rows,
        receipt.result_bytes,
    ):
        raise ValueError("Explanation failed verification")
    return {
        "state": "succeeded",
        "rows": receipt.input_rows,
        "target": receipt.output_target,
        "exactness": receipt.exactness,
        "backend": receipt.backend,
        "feature_view": receipt.feature_view,
        "outputs": summarize(directory, receipt, info["feature_values"]),
    }


def _validate_ids(directory, manifest, column):
    """Enforce uniqueness across fragments without collecting IDs in the server heap."""
    with closing(sqlite3.connect("")) as db:
        db.execute("CREATE TABLE ids (value TEXT PRIMARY KEY NOT NULL)")
        for part in manifest.fragments:
            with pq.ParquetFile(directory / part.name) as data:
                if column not in data.schema_arrow.names:
                    raise PlatformError("Predict with a unique row ID for SHAP.", 422)
                for batch in data.iter_batches(batch_size=4096, columns=[column]):
                    ids = batch.column(0).to_pylist()
                    if any(
                        type(key) not in (str, int) or not str(key).strip()
                        for key in ids
                    ):
                        raise PlatformError("Use nonempty string or integer IDs.", 422)
                    try:
                        db.executemany(
                            "INSERT INTO ids VALUES (?)", ((str(key),) for key in ids)
                        )
                    except sqlite3.IntegrityError:
                        raise PlatformError(
                            "Duplicate row ID in the prediction.", 422
                        ) from None


def _submit(info, path, target):
    try:
        submitted = submit_explainability_job(str(path), dashboard_url=target.dashboard)
        if submitted != info["job"]:
            raise ValueError("Unexpected Jobs identity")
    except Exception:
        return {**info, "notice": "Submission unconfirmed. Refresh to reconcile."}
    return info


def _check_input(info, folder):
    raw = (folder / "request.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != info["config_sha256"]:
        raise PlatformError("SHAP request changed.", 409)
    request = ExplainabilityRequest.model_validate_json(raw)
    if source_fingerprint(request.input.source) != info["input_sha256"]:
        raise PlatformError("SHAP source changed. Run prediction again.", 409)


def _explanation_input(original: IngestionRequest, rows: int) -> IngestionRequest:
    steps = original.transforms.steps
    if any(isinstance(step, Limit) for step in steps):
        raise PlatformError(
            "Run prediction without a Limit transform. Replaying it may select different rows.",
            422,
        )
    return original.model_copy(
        update={"transforms": TransformPipeline(steps=(*steps, Limit(count=rows)))}
    )


def insight_routes(store, deployment, start_runtime):
    router = APIRouter(prefix="/explanations")
    root = deployment.prediction_output / "explanations" / store.project

    @router.post("", status_code=202)
    def create(body: Explain):
        digest = hashlib.sha256(body.model_dump_json().encode()).hexdigest()
        operation = body.request_key.hex if body.request_key else digest[:32]
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with FileLock(root / (operation + ".lock")):
            prior = next(
                (x for x in store.list(_KIND) if x["operation"] == operation), None
            )
            if prior:
                if prior.get("request_digest") != digest:
                    raise PlatformError("Request key conflict.", 409)
                return prior
            return prepare(body, operation, digest)

    def prepare(body, operation, digest):
        _, attempts = RunStore(store, kind="prediction").read(body.run_id)
        row = next((a for a in attempts if a["id"] == body.attempt_id), None)
        if not row or row["state"] != "succeeded":
            raise PlatformError("Select a confirmed prediction.", 422)
        job = PredictionExecution.model_validate(row["execution"])
        receipt = PredictionReceipt.model_validate(row["receipt"])
        model = job.request.model
        if (
            job.model_version != body.model_version
            or job.project != store.project
            or job.algorithm != "xgboost"
            or job.credential_ref
            or job.request.preprocessing
            or job.request.input.source.type not in {"csv", "parquet"}
            or getattr(model, "unsafe", False)
            or job.output != deployment.prediction_output / str(body.attempt_id)
            or receipt.status != "succeeded"
            or receipt.attempt_id != body.attempt_id
            or receipt.run_id != body.run_id
            or receipt.bundle_id != job.bundle_id
            or receipt.manifest_sha256 != job.model_digest
        ):
            raise PlatformError(
                "Select an eligible XGBoost file prediction for this model.", 422
            )
        source = _explanation_input(job.request.input, body.rows)
        target = deployment.clusters.get(job.profile.target)
        if not target or not target.supports_local_prediction:
            raise PlatformError("Select a loopback Jobs profile.", 422)
        if start_runtime:
            start_runtime()
        try:
            from tributo.exporting.bundle_reader import BundleReader
            from tributo.exporting.models import BundleRef

            if not job.explanation_id or job.explanation_id == job.label_column:
                raise PlatformError("Predict with a unique row ID for SHAP.", 422)
            if (
                not receipt.input_sha256
                or source_fingerprint(job.request.input.source) != receipt.input_sha256
            ):
                raise PlatformError("SHAP source changed. Run prediction again.", 409)
            fragments = read_fragments(job.output, receipt)
            _validate_ids(job.output, fragments, job.explanation_id)
            ref = BundleRef(
                canonical_uri=model.uri,
                bundle_id=job.bundle_id,
                manifest_sha256=job.model_digest,
            )
            manifest, _ = BundleReader().read_manifest_with_bytes(
                ref, storage_profile=model.storage_profile
            )
            descriptor = getattr(manifest, "explainability", None)
            if (
                not descriptor
                or descriptor.backend != "tree"
                or descriptor.reference_policy == "required"
            ):
                raise PlatformError(
                    "Train with a supported tree explanation artifact.", 422
                )
            columns = tuple(
                c
                for tensor in job.request.input_binding.tensors
                for c in tensor.columns
            )
            if not columns or not job.request.input_binding.passthrough_columns:
                raise PlatformError("Predict with a unique row ID for SHAP.", 422)
            folder = root / operation
            request = ExplainabilityRequest(
                bundle_uri=model.uri,
                bundle_id=job.bundle_id,
                expected_manifest_sha256=job.model_digest,
                storage_profile=model.storage_profile,
                input=source,
                input_id_column=job.explanation_id,
                feature_columns=columns,
                feature_view=descriptor.feature_view,
                output_target=descriptor.output_target,
                limits=ExplainabilityLimits(
                    max_rows=body.rows,
                    max_explanation_rows=100000,
                    max_explanation_bytes=64 << 20,
                ),
                result_policy=ResultPolicy(
                    allow_sensitive_features=body.feature_values
                ),
                request_id=operation,
                operation_id=operation,
                result_uri=str(folder / "result"),
                operation_store_uri=str(folder / "operations"),
            )
            binding = BundleExplainabilityModelProvider().resolve(request)
            cluster = ProbeClient(target.dashboard).cluster_id()
            folder.mkdir(parents=True, mode=0o700, exist_ok=True)
            if folder.is_symlink():
                raise ValueError("Invalid operation folder")
            path = folder / "request.json"
            raw = request.model_dump_json(exclude_none=True).encode()
            if path.is_symlink() or (path.exists() and path.read_bytes() != raw):
                raise ValueError("Unexpected operation request")
            if not path.exists():
                with path.open("xb") as stream:
                    stream.write(raw)
            job_id = explainability_submission_id(str(path))
        except PlatformError:
            raise
        except Exception as exc:
            raise PlatformError(
                "Check the pinned model, SHAP input and Jobs runtime.", 422
            ) from exc
        info = store.save(
            _KIND,
            {
                "name": operation,
                "operation": operation,
                "profile": job.profile.target,
                "cluster": cluster,
                "job": job_id,
                "request_digest": digest,
                "config_sha256": hashlib.sha256(raw).hexdigest(),
                "input_sha256": receipt.input_sha256,
                "model": str(body.model_version),
                "digest": binding.bundle_digest,
                "model_digest": binding.model_digest,
                "run": str(body.run_id),
                "attempt": str(body.attempt_id),
                "bundle_id": job.bundle_id,
                "feature_values": body.feature_values,
            },
        )

        return _submit(info, path, target)

    @router.get("")
    def history(model: UUID):
        return [x for x in store.list(_KIND) if x["model"] == str(model)]

    def runtime(info):
        target = deployment.clusters.get(info["profile"])
        if not target or not target.supports_local_prediction:
            raise PlatformError("The original target is unavailable.", 409)
        client = ProbeClient(target.dashboard)
        if client.cluster_id() != info["cluster"]:
            raise PlatformError("The original Ray runtime changed.", 409)
        job = client.get_job_info(info["job"])
        if job.submission_id != info["job"]:
            raise PlatformError("Job ownership changed.", 409)
        return client, job.status.value

    @router.post("/{revision}/retry", status_code=202)
    def retry(revision: UUID):
        info = store.read(_KIND, revision)
        folder = root / info["operation"]
        with FileLock(root / (info["operation"] + ".lock")):
            try:
                runtime(info)
            except RayJobNotFound:
                if not info.get("input_sha256") or JsonFileOperationStore(
                    folder / "operations"
                ).get_explainability(info["operation"]):
                    raise PlatformError(
                        "Check the original SHAP operation.", 409
                    ) from None
                _check_input(info, folder)
                return _submit(
                    info, folder / "request.json", deployment.clusters[info["profile"]]
                )
            except PlatformError:
                raise
            except Exception:
                raise PlatformError(
                    "Cannot verify the original SHAP job.", 503
                ) from None
            return info

    @router.get("/{revision}")
    def get(revision: UUID):
        info = store.read(_KIND, revision)
        try:
            folder = root / info["operation"]
            value = report(folder, info)
            if value["state"] == "succeeded" and info.get("input_sha256"):
                marker = folder / "confirmed"
                if not marker.exists():
                    _check_input(info, folder)
                    marker.touch()
        except PlatformError:
            raise
        except Exception as exc:
            raise PlatformError(
                "Explanation integrity verification failed.", 422
            ) from exc
        if value["state"] in {"pending", "running"}:
            try:
                _, state = runtime(info)
                if state in {"FAILED", "STOPPED", "SUCCEEDED"}:
                    value["state"] = {
                        "FAILED": "failed",
                        "STOPPED": "cancelled",
                        "SUCCEEDED": "unconfirmed",
                    }[state]
            except RayJobNotFound:
                value["state"] = "missing" if value["state"] == "pending" else "unknown"
            except Exception:
                value["state"] = "unknown"
        return value

    @router.post("/{revision}/cancel", status_code=202)
    def cancel(revision: UUID):
        info = store.read(_KIND, revision)
        try:
            client, state = runtime(info)
            if state in {"PENDING", "RUNNING"}:
                client.stop_job(info["job"])
        except Exception as exc:
            raise PlatformError("Cannot confirm the original SHAP job.", 409) from exc
        return {"id": revision}

    return router
