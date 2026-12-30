"""Project-scoped configuration and confirmed prediction downloads."""

import csv
import hashlib
import io
import json
from collections.abc import Iterator
from tempfile import TemporaryFile
from typing import Literal
from uuid import UUID, uuid4

import pyarrow.parquet as pq
from fastapi import APIRouter, Query
from fastapi.responses import Response, StreamingResponse

from tributo.data.refs import _credential_paths

from .analytics import effective_parameters
from .platform_store import PlatformStore
from .run_store import RunStore
from .tributo_platform_worker.contracts import Deployment, PlatformError
from .tributo_platform_worker.prediction import (
    PredictionExecution,
    PredictionReceipt,
    read_fragments,
)
from .tributo_platform_worker.training import TrainingExecution, formal_ray_options


def _config(row, kind: str) -> dict:
    """Export only executable SDK fields, never the platform envelope."""
    suffix = uuid4().hex
    if kind == "runs":
        train = TrainingExecution.model_validate(row["execution"])
        if train.inputs or train.credential_refs:
            raise PlatformError(
                "Rebind managed inputs in your SDK environment before export.", 422
            )
        tuning = (row.get("receipt") or {}).get("tuning")
        if (train.tune or getattr(train, "search", None)) and not tuning:
            raise PlatformError("Wait for parameter selection before exporting.", 409)
        sdk_config = train.sdk_config()
        if tuning:
            sdk_config = sdk_config.model_copy(
                update={"ray_options": formal_ray_options(sdk_config.ray_options)}
            )
        config = sdk_config.model_dump(mode="json", exclude_none=True)
        config["profile"] = "local"
        params = effective_parameters(config["algorithm_config"], tuning)
        for group, field in (
            ("output", "bundle_uri"),
            ("ray", "storage_path"),
            ("runtime", "checkpoint_dir"),
        ):
            options = params.get(group)
            path = options.get(field) if isinstance(options, dict) else None
            if isinstance(path, str) and path:
                options[field] = path.rstrip("/") + "-copy-" + suffix
        config["algorithm_config"] = params
    else:
        predict = PredictionExecution.model_validate(row["execution"])
        if predict.doris_output:
            raise PlatformError(
                "Choose a new Doris target in your SDK environment.", 422
            )
        if predict.credential_ref or getattr(predict.request.model, "unsafe", False):
            raise PlatformError(
                "Supply credentials or model trust explicitly in your SDK environment.",
                422,
            )
        config = predict.request.model_dump(mode="json", exclude_none=True)
        config.pop("run_id", None)
        config["result_sink"]["uri"] += "-copy-" + suffix
    if _credential_paths(config):
        raise PlatformError("Remove embedded credentials before exporting.", 422)
    return config


def _cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return value


def _download(parts, columns, expected, format):
    """Finish verification before sending headers, using the same open streams."""
    import pyarrow as pa

    target = TemporaryFile()
    writer = None
    total = 0
    try:
        buf = io.StringIO(newline="")
        csv_writer = csv.writer(buf)
        if format == "csv":
            csv_writer.writerow([_cell(name) for name in columns])
            target.write(buf.getvalue().encode())
        try:
            for read, fragment in parts:
                with read(fragment.name) as stream:
                    if (
                        hashlib.file_digest(stream, "sha256").hexdigest()
                        != fragment.sha256
                    ):
                        raise ValueError("Changed prediction fragment")
                    stream.seek(0)
                    with pq.ParquetFile(stream) as reader:
                        if not set(columns) <= set(reader.schema_arrow.names):
                            raise ValueError("Missing prediction column")
                        if format == "parquet" and writer is None:
                            writer = pq.ParquetWriter(
                                target,
                                pa.schema(
                                    [reader.schema_arrow.field(c) for c in columns]
                                ),
                            )
                        for batch in reader.iter_batches(
                            batch_size=1024, columns=columns
                        ):
                            total += len(batch)
                            if writer is not None:
                                writer.write_table(
                                    pa.Table.from_batches([batch]).select(columns)
                                )
                            else:
                                buf.seek(0)
                                buf.truncate()
                                for item in batch.to_pylist():
                                    csv_writer.writerow(
                                        [_cell(item[name]) for name in columns]
                                    )
                                target.write(buf.getvalue().encode())
            if total != expected:
                raise ValueError("Wrong prediction row count")
        finally:
            if writer is not None:
                writer.close()
        target.seek(0)
        return target
    except BaseException:
        target.close()
        raise


def _chunks(target) -> Iterator[bytes]:
    with target:
        while chunk := target.read(1024 * 1024):
            yield chunk


def _confirmed(deployment, run_id, attempt_id, row):
    if row["state"] != "succeeded" or not row["receipt"]:
        raise PlatformError("No confirmed result for this attempt.", 404)
    try:
        job = PredictionExecution.model_validate(row["execution"])
        receipt = PredictionReceipt.model_validate(row["receipt"])
        if job.doris_output:
            raise PlatformError(
                "Doris Stream Load results have no Parquet download.", 422
            )
        folder = job.output
        if (
            receipt.status != "succeeded"
            or receipt.run_id != run_id
            or job.run_id != run_id
            or receipt.attempt_id != attempt_id
            or job.attempt_id != attempt_id
            or receipt.request_digest != job.request_digest
            or receipt.submission_id != job.submission_id
            or receipt.model_version != job.model_version
            or receipt.bundle_id != job.bundle_id
            or receipt.manifest_sha256 != job.model_digest
        ):
            raise ValueError
        # Cluster-aware workers supply a project-checked member reader.
        if hasattr(job, "result_reader"):
            read_member = job.result_reader(deployment)
        else:
            root = deployment.prediction_output
            if (
                root is None
                or folder != root / str(attempt_id)
                or folder.is_symlink()
                or (folder / "fragments.json").is_symlink()
            ):
                raise ValueError

            def read_member(name):
                return (folder / name).open("rb")

        manifest = (
            job.result_manifest(receipt)
            if hasattr(job, "result_manifest")
            else read_fragments(folder, receipt)
        )
        paths = [(read_member, f) for f in manifest.fragments]
        if not paths:
            raise ValueError
        outputs = [t.column for t in job.request.output_binding.tensors]
        extras = list(job.request.input_binding.passthrough_columns)
        return paths, outputs, extras, manifest.rows
    except (ValueError, TypeError, OSError, KeyError):
        raise PlatformError(
            "The published prediction result is unavailable.", 422
        ) from None


def export_routes(store: PlatformStore, deployment: Deployment) -> APIRouter:
    router = APIRouter()

    def attempt(kind, run_id, attempt_id):
        _, history = RunStore(store, kind=kind).read(run_id)
        for item in history:
            if item["id"] == attempt_id:
                return item
        raise PlatformError("Attempt not found.", 404)

    @router.get("/{kind}/{run_id}/attempts/{attempt_id}/configuration.json")
    def configuration(
        kind: Literal["runs", "predictions"], run_id: UUID, attempt_id: UUID
    ):
        row = attempt(
            "training" if kind == "runs" else "prediction", run_id, attempt_id
        )
        body = json.dumps(
            _config(row, kind), ensure_ascii=False, indent=2, allow_nan=False
        )
        return Response(
            body,
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="{kind}-{attempt_id}.json"',
                "Cache-Control": "no-store",
            },
        )

    @router.get("/predictions/{run_id}/attempts/{attempt_id}/export")
    def download(
        run_id: UUID,
        attempt_id: UUID,
        format: Literal["csv", "parquet"],
        column: list[str] | None = Query(None),
    ):
        row = attempt("prediction", run_id, attempt_id)
        paths, outputs, extras, expected = _confirmed(
            deployment, run_id, attempt_id, row
        )
        chosen = column or outputs
        if (
            not chosen
            or len(set(chosen)) != len(chosen)
            or not set(chosen) <= set(outputs + extras)
        ):
            raise PlatformError("Choose distinct result columns.", 422)
        try:
            target = _download(paths, chosen, expected, format)
        except (OSError, ValueError) as error:
            raise PlatformError(
                "Check prediction columns and fragment counts.", 422
            ) from error
        return StreamingResponse(
            _chunks(target),
            media_type="text/csv"
            if format == "csv"
            else "application/vnd.apache.parquet",
            headers={
                "Content-Disposition": f'attachment; filename="predictions-{attempt_id}.{format}"',
                "Cache-Control": "no-store",
            },
        )

    return router
