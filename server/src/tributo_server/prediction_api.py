"""Submit and retrieve local predictions through the platform run lifecycle."""

import hashlib
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import sqlalchemy as sa
from fastapi import APIRouter, Query
from pydantic import Field, model_serializer, model_validator

from tributo._common.ray_options import RayOptions, scopes, serialize_ray_options
from tributo._common.submission_id import generate_submission_id
from tributo.data import IngestionRequest, ParquetSourceConfig
from tributo.exceptions import TributoError
from tributo.exporting.capabilities import get_default_capability_registry
from tributo.exporting.manifest import ManifestSignature
from tributo.exporting.models import BundleRef
from tributo.exporting.runtime import _check_dependencies
from tributo.inference.contracts import (
    BundleModelReference,
    InferenceRequest,
    InputBindingSpec,
    OutputBindingSpec,
    ParquetResultSinkRequest,
    PreprocessingInput,
    RayExecutionPolicy,
)
from tributo.inference.resolver import _validate_bindings

from .analytics import dataset_names, prediction_summaries
from .connections import Database, ObjectStore, Selection, _read, resolve_selection
from .dataset_library import check_types, resolve_dataset
from .model_api import aliases, versions
from .monitoring import attempt_logs
from .platform_probe import ProbeClient, local_result_cluster
from .platform_store import PlatformStore
from .run_store import AttemptSpec, RunStore
from .tributo_platform_worker.contracts import (
    Deployment,
    Identifier,
    PlatformError,
    PlatformModel,
    RuntimeProfile,
)
from .tributo_platform_worker.destinations import (
    Destination,
    DorisDestination,
    S3Destination,
    validate_destination,
    validate_direct_table,
)
from .tributo_platform_worker.events import Level
from .tributo_platform_worker.prediction import (
    DIRECT_WRITE_WARNING,
    PredictionExecution,
    PredictionReceipt,
    check_remote_input,
)
from .tributo_platform_worker.result_storage import check_content


class PredictionResources(PlatformModel):
    _serialize_ray_options = model_serializer(mode="wrap")(serialize_ray_options)
    ray_options: RayOptions = Field(default_factory=dict, repr=False)

    @model_validator(mode="after")
    def _validate_native(self) -> "PredictionResources":
        if self.ray_options:
            # Keep Studio's resource limits at the existing entry point.
            sections = scopes(self.ray_options, "actor_pool", "map_batches")
            if sections["actor_pool"] or set(sections["map_batches"]) & {
                "num_cpus",
                "num_gpus",
                "resources",
                "concurrency",
                "compute",
                "ray_remote_args_fn",
            }:
                raise ValueError("Use the managed prediction resources")
            self.policy()
        return self

    concurrency: int = Field(default=1, ge=1, le=1024)
    num_cpus_per_actor: float = Field(default=1, ge=0, le=1024)
    num_gpus_per_actor: float = Field(default=0, ge=0, le=1024)

    def policy(self) -> RayExecutionPolicy:
        return RayExecutionPolicy(**self.model_dump())


class OutputSelection(PlatformModel):
    revision: UUID
    resource: str = Field(min_length=1, max_length=512)


def validate_direct_outputs(binding: OutputBindingSpec, signature: dict) -> None:
    shapes = {field["name"]: field["shape"] for field in signature["output_fields"]}
    for output in binding.tensors:
        shape = shapes.get(output.tensor_name) or ()
        if len(shape) == 1 or (
            output.squeeze_singleton and len(shape) == 2 and shape[1] == 1
        ):
            continue
        raise PlatformError(
            "Doris Stream Load requires scalar outputs. For vectors, choose Parquet or local SQL.",
            422,
        )


class PredictionRequest(PlatformModel):
    doris_output: Identifier | None = None
    destination: OutputSelection | None = None
    request_key: str = Field(min_length=1, max_length=112)
    profile_revision: UUID
    log_level: Level = "INFO"
    label_column: Identifier | None = None
    treatment_column: Identifier | None = None
    evaluation_id: Identifier | None = None
    truth_column: Identifier | None = None
    model_version: UUID | None = None
    alias: Identifier | None = None
    input_path: Path | None = None
    connection: Selection | None = None
    dataset_revision: UUID | None = None
    trust_preprocessing: bool = Field(default=False, strict=True)
    input_binding: InputBindingSpec
    output_binding: OutputBindingSpec
    preprocessing: PreprocessingInput | None = None
    resources: PredictionResources | None = None

    @model_validator(mode="after")
    def validate_selection(self):
        if self.doris_output and self.destination:
            raise ValueError("Select only one prediction output.")
        if (self.model_version is None) == (self.alias is None):
            raise ValueError("Choose a model version or alias.")
        if (
            sum(
                value is not None
                for value in (self.input_path, self.connection, self.dataset_revision)
            )
            != 1
        ):
            raise ValueError("Choose one dataset, file or connection.")
        if self.input_path is not None and not self.input_path.is_absolute():
            raise ValueError("Use an absolute local Parquet input path.")
        return self


def _check_local_dependencies(flavor: str) -> None:
    try:
        capability = get_default_capability_registry().for_flavor(flavor)
        _check_dependencies(flavor, capability.required_dependencies)
    except (KeyError, TributoError):
        raise PlatformError(
            "Check the model runtime and its local inference dependencies.", 422
        ) from None


def dataset_binding(body, details, row, binding, *, local):
    # The input table is still raw. The pinned model owns all fitted parameters.
    fitted = details.get("fitted")
    training = details.get("dataset") or {}
    columns = {col["name"] for col in row["schema"]}
    features = tuple(name for tensor in binding.tensors for name in tensor.columns)
    if not columns.issuperset(binding.passthrough_columns):
        raise PlatformError("Missing passthrough or evaluation column.", 422)
    if body.preprocessing is not None:
        raise PlatformError("Dataset mode resolves preprocessing from the model.", 422)
    if row["preprocessing"] and (
        not fitted or row["preprocessing"] != training.get("preprocessing")
    ):
        raise PlatformError(
            "Dataset preprocessing does not match the registered model.", 422
        )
    raw = fitted["raw"] if fitted else features
    if row["definition"].get("label") in raw or body.label_column in raw:
        raise PlatformError("Keep the dataset label separate from features.", 422)
    for tensor in binding.tensors:
        field = next(
            (
                item
                for item in details["input_signature"]["input_fields"]
                if item["name"] == tensor.tensor_name
            ),
            None,
        )
        shape = field.get("shape", []) if field else []
        if (
            len(shape) == 2
            and isinstance(shape[1], int)
            and shape[1] != len(tensor.columns)
        ):
            raise PlatformError("The number of features does not match the model.", 422)
    if not fitted:
        if not columns.issuperset(features):
            raise PlatformError("Missing model features in the dataset.", 422)
        check_types(row, features)
        expected = training.get("features") or details.get("example", {}).get(
            "features"
        )
        if expected and list(features) != expected:
            raise PlatformError("Match the ordered training features.", 422)
        if body.trust_preprocessing:
            raise PlatformError("The model has no executable preprocessing.", 422)
        return binding, None, False
    if not columns.issuperset(fitted["raw"]) or list(features) != fitted["output"]:
        raise PlatformError("Check raw columns and the fitted feature order.", 422)
    check_types(row, raw, training.get("preprocessing"))
    trusted = fitted["requires_trust"]
    if body.trust_preprocessing and not trusted:
        raise PlatformError("The model has no executable preprocessing.", 422)
    if trusted and not (
        local
        and body.trust_preprocessing
        and body.model_version
        and training.get("preprocessing")
        and training.get("features") == fitted["raw"]
        and details.get("flavor")
        in ("onnx-runtime-v1", "x-learner-v1", "xgboost-native-v1")
    ):
        raise PlatformError(
            "Select and explicitly trust a verified local project model to replay preprocessing.",
            422,
        )
    return (
        binding,
        PreprocessingInput(
            mode="raw", raw_columns=tuple(fitted["raw"]), state_sha256=fitted["digest"]
        ),
        trusted,
    )


def prediction_routes(
    platform: PlatformStore,
    deployment: Deployment,
    resolve_profile: Callable[[UUID], RuntimeProfile],
    start_runtime: Callable[[], None] | None = None,
    manual_connections: bool = False,
) -> APIRouter:
    router = APIRouter(prefix="/predictions")
    store = RunStore(platform, kind="prediction")

    def select_model(body: PredictionRequest) -> tuple[UUID, dict[str, Any]]:
        with platform.engine.connect() as connection:
            version_id = body.model_version
            if body.alias is not None:
                version_id = connection.scalar(
                    sa.select(aliases.c.version_id).where(
                        aliases.c.project == platform.project,
                        aliases.c.name == body.alias,
                    )
                )
            details = connection.scalar(
                sa.select(versions.c.details).where(
                    versions.c.project == platform.project,
                    versions.c.id == version_id,
                )
            )
        if version_id is None or details is None:
            raise PlatformError("The selected model version was not found.", 404)
        if not details["batch_supported"]:
            raise PlatformError("The Bundle has no declared batch capability.", 422)
        return version_id, details

    def output_target(
        body: PredictionRequest, attempt_id: UUID, binding: InputBindingSpec
    ) -> Destination | None:
        selected = body.destination
        if not selected:
            return None
        if not manual_connections:
            raise PlatformError("Choose a local Studio output connection.", 403)
        spec = _read(platform, selected.revision)
        name = selected.resource.strip()
        destination: Destination
        if isinstance(spec, Database) and spec.kind == "doris":
            if not (
                spec.database
                and spec.credential_ref
                and re.fullmatch("[A-Za-z_][A-Za-z0-9_]{0,127}", name)
            ):
                raise PlatformError(
                    "Choose a Doris database, credential reference and simple table name.",
                    422,
                )
            destination = DorisDestination(
                host=spec.host,
                port=spec.port or 9030,
                database=spec.database,
                credential_ref=spec.credential_ref,
                table=name,
            )
        elif isinstance(spec, ObjectStore):
            if not all(
                re.fullmatch("[a-zA-Z0-9_][a-zA-Z0-9_.-]*", part)
                for part in name.strip("/").split("/")
            ) or name.startswith("/"):
                raise PlatformError("Choose a relative S3 prefix.", 422)
            prefix = "/".join(
                p for p in (spec.prefix, name.rstrip("/"), str(attempt_id)) if p
            )
            destination = S3Destination(
                bucket=spec.bucket,
                prefix=prefix,
                endpoint=spec.endpoint,
                region=spec.region,
                storage_profile=spec.storage_profile,
            )
        else:
            raise PlatformError("Choose a Doris or S3 connection.", 422)
        columns = list(binding.passthrough_columns) + [
            item.column for item in body.output_binding.tensors
        ]
        try:
            validate_destination(destination, columns)
        except Exception:
            raise PlatformError(
                "Check the S3 profile and bucket or choose an empty Doris table matching the output columns.",
                422,
            ) from None
        return destination

    def validate_request(
        body: PredictionRequest, run_id: UUID, attempt_id: UUID
    ) -> tuple[
        UUID,
        RuntimeProfile,
        BundleRef,
        InferenceRequest,
        str | None,
        dict[str, Any],
        Destination | None,
    ]:
        model_id, details = select_model(body)
        bundle = BundleRef.model_validate(details["bundle"])
        profile = resolve_profile(body.profile_revision)
        target = deployment.clusters[profile.target]
        policy = target.prediction
        if not deployment.can_predict(target):
            raise PlatformError(
                "Local predictions require a loopback Ray Jobs target.", 422
            )
        if policy and (
            body.destination
            or body.trust_preprocessing
            or (body.connection and not body.connection.managed)
        ):
            raise PlatformError(
                "Use the cluster result storage and approved inputs.", 422
            )
        direct = None
        if body.doris_output:
            direct = target.doris_outputs.get(body.doris_output)
            if direct is None:
                raise PlatformError("Choose an authorized Doris output.", 403)
            validate_direct_outputs(body.output_binding, details["output_signature"])
        if start_runtime:
            _check_local_dependencies(details["flavor"])
        ref = None
        row = None
        if body.dataset_revision:
            row, ingestion, ref = resolve_dataset(
                platform, deployment, body.dataset_revision, manual=manual_connections
            )
        elif body.connection:
            ingestion, ref = resolve_selection(platform, deployment, body.connection)
        else:
            ingestion = IngestionRequest(
                source=ParquetSourceConfig(path=str(body.input_path)),
                engine="tributo.ray_data",
            )
        binding = body.input_binding
        roles = [
            name
            for name in (
                body.label_column,
                body.evaluation_id,
                body.treatment_column,
                body.truth_column,
            )
            if name
        ]
        if body.treatment_column and (
            details.get("algorithm") != "x_learner"
            or not body.label_column
            or not body.evaluation_id
        ):
            raise PlatformError(
                "Select a unique row ID, treatment and outcome together.", 422
            )
        if body.truth_column and (
            details.get("algorithm") != "pu"
            or not body.label_column
            or not body.evaluation_id
        ):
            raise PlatformError(
                "PU truth requires an observed label and unique row ID.", 422
            )
        if body.evaluation_id and not (body.truth_column or body.treatment_column):
            raise PlatformError("Choose an evaluation role for this ID.", 422)
        if (
            details.get("algorithm") == "x_learner"
            and body.label_column
            and not body.treatment_column
        ):
            raise PlatformError(
                "Uplift evaluation also needs a treatment and row ID.", 422
            )
        if len(set(roles)) != len(roles):
            raise PlatformError("Use distinct evaluation roles.", 422)
        for column in roles:
            if any(column in tensor.columns for tensor in binding.tensors) or any(
                column == tensor.column for tensor in body.output_binding.tensors
            ):
                raise PlatformError(
                    "Keep the evaluation label separate from features and outputs.", 422
                )
            binding = binding.model_copy(
                update={
                    "passthrough_columns": tuple(
                        dict.fromkeys((*binding.passthrough_columns, column))
                    )
                }
            )
        preprocessing = body.preprocessing
        trusted = False
        if row:
            binding, preprocessing, trusted = dataset_binding(
                body, details, row, binding, local=bool(start_runtime)
            )
        elif body.trust_preprocessing:
            raise PlatformError(
                "Trust applies only to a pinned project dataset model.", 422
            )
        try:
            request = InferenceRequest(
                model=BundleModelReference.from_bundle_ref(
                    bundle,
                    storage_profile=details.get("storage_profile"),
                    unsafe=trusted,
                ),
                input=ingestion,
                input_binding=binding,
                output_binding=body.output_binding,
                preprocessing=preprocessing,
                result_sink=direct.request()
                if direct
                else ParquetResultSinkRequest(
                    uri=deployment.result_uri(target, attempt_id),
                    storage_profile=policy.storage_profile if policy else None,
                ),
                execution=(body.resources or PredictionResources()).policy(),
                run_id=str(run_id),
            )
            if policy:
                check_remote_input(request, policy)
            _validate_bindings(
                request,
                input_signature=ManifestSignature.model_validate(
                    details["input_signature"]
                ),
                output_signature=ManifestSignature.model_validate(
                    details["output_signature"]
                ),
                unsafe=False,
            )
        except (KeyError, ValueError, TributoError):
            raise PlatformError(
                "Check the input and output bindings against the model signature.", 422
            ) from None
        if direct:
            try:
                validate_direct_table(direct, request)
            except Exception:
                raise PlatformError(
                    "Check Doris credentials and choose an empty table matching the output columns in order.",
                    422,
                ) from None
        return (
            model_id,
            profile,
            bundle,
            request,
            ref,
            details,
            output_target(body, attempt_id, binding),
        )

    @router.post("/validate")
    def preflight(body: PredictionRequest) -> dict[str, bool]:
        validate_request(body, uuid4(), uuid4())
        return {"valid": True}

    def prepare(
        run_id: UUID,
        body: PredictionRequest,
        digest: str,
        *,
        cluster_id: str | None = None,
    ) -> AttemptSpec:
        attempt_id = uuid4()
        model_id, profile, bundle, request, ref, details, destination = (
            validate_request(body, run_id, attempt_id)
        )
        if start_runtime:
            start_runtime()
        target = deployment.clusters[profile.target]
        try:
            observed_cluster = ProbeClient(target.dashboard).cluster_id()
        except Exception:
            raise PlatformError(
                "The selected Ray cluster is unavailable.", 503
            ) from None
        if cluster_id is not None and observed_cluster != cluster_id:
            raise PlatformError("The pinned Ray cluster instance changed.")
        submission_id = generate_submission_id("infer", str(run_id), str(attempt_id))
        passthrough = body.input_binding.passthrough_columns
        identity = passthrough[0] if passthrough else None
        if (
            not details.get("tree_shap")
            or request.preprocessing
            or identity == body.label_column
            or any(
                identity in tensor.columns for tensor in request.input_binding.tensors
            )
        ):
            identity = None
        execution = PredictionExecution(
            doris_output=body.doris_output,
            receipt_uri=deployment.result_uri(target, attempt_id)
            if body.doris_output
            else None,
            receipt_profile=target.prediction.storage_profile
            if body.doris_output and target.prediction
            else None,
            explanation_id=None if body.doris_output else identity,
            destination=destination,
            project=platform.project,
            run_id=run_id,
            attempt_id=attempt_id,
            submission_id=submission_id,
            request_digest=digest,
            cluster_id=observed_cluster,
            profile=profile,
            model_version=model_id,
            bundle_id=bundle.bundle_id,
            request=request,
            credential_ref=ref,
            dataset_revision=body.dataset_revision,
            log_level=body.log_level,
            algorithm=details.get("algorithm"),
            task_type=details.get("task_type"),
            class_prior=details.get("class_prior"),
            label_column=body.label_column,
            treatment_column=body.treatment_column,
            evaluation_id=body.evaluation_id,
            truth_column=body.truth_column,
            example_dataset=details.get("example", {}).get("dataset"),
            example=bool(
                start_runtime
                and not body.label_column
                and body.input_path
                and str(body.input_path) == details.get("example", {}).get("path")
                and "row_id" in body.input_binding.passthrough_columns
            ),
        )
        return AttemptSpec(attempt_id, submission_id, execution.model_dump(mode="json"))

    @router.post("", status_code=202)
    def submit(body: PredictionRequest) -> dict[str, UUID]:
        digest = hashlib.sha256(
            body.model_dump_json(
                exclude={
                    name
                    for name in (
                        "connection",
                        "destination",
                        "doris_output",
                        "resources",
                        "label_column",
                        "treatment_column",
                        "evaluation_id",
                        "truth_column",
                        "dataset_revision",
                    )
                    if getattr(body, name) is None
                }
                | ({"log_level"} if body.log_level == "INFO" else set())
                | ({"trust_preprocessing"} if not body.trust_preprocessing else set())
            ).encode()
        ).hexdigest()
        key = f"prediction:{body.request_key}"
        existing = store.find_request(key, digest)
        if existing is not None:
            return {"id": existing}
        run_id = uuid4()
        attempt = prepare(run_id, body, digest)
        configuration = body.model_dump(mode="json")
        configuration.update(
            model_version=attempt.execution["model_version"], alias=None
        )
        payload = {"kind": "prediction", "configuration": configuration}
        return {"id": store.create(run_id, key, digest, payload, attempt)}

    @router.get("")
    def list_runs(offset: int = Query(0, ge=0)) -> list[dict[str, Any]]:
        return prediction_summaries(platform, offset)

    @router.get("/active")
    def active():
        return store.active()

    @router.get("/{run_id}/attempts/{attempt_id}/logs")
    def logs(
        run_id: UUID,
        attempt_id: UUID,
        after: int = Query(0, ge=0),
        limit: int = Query(500, ge=1, le=2000),
    ):
        return attempt_logs(store, run_id, attempt_id, after, limit)

    @router.get("/{run_id}/attempts/{attempt_id}/preview")
    def result_preview(run_id: UUID, attempt_id: UUID):
        import pyarrow.parquet as pq

        from .dataset_pipeline import _display

        _, history = store.read(run_id)
        row = next((item for item in history if item["id"] == attempt_id), None)
        if not row or row["state"] != "succeeded":
            raise PlatformError("No confirmed result for this attempt.", 404)
        try:
            execution = PredictionExecution.model_validate(row["execution"])
            receipt = PredictionReceipt.model_validate(row["receipt"])
            if execution.doris_output:
                raise PlatformError(
                    "Doris Stream Load results have no Parquet preview.", 422
                )
            read_member = execution.result_reader(deployment)
            manifest = execution.result_manifest(receipt)
            # Show only explicitly mapped prediction outputs, never arbitrary input columns.
            columns = [
                item.column for item in execution.request.output_binding.tensors
            ][:32]
            rows = []
            for fragment in manifest.fragments:
                with read_member(fragment.name) as stream:
                    check_content(stream, fragment)
                    with pq.ParquetFile(stream) as reader:
                        for batch in reader.iter_batches(
                            batch_size=20, columns=columns
                        ):
                            for record in batch.slice(0, 20 - len(rows)).to_pylist():
                                rows.append(
                                    [_display(record.get(name)) for name in columns]
                                )
                            if len(rows) >= 20:
                                break
                if len(rows) >= 20:
                    break
            return {"columns": columns, "rows": rows}
        except (OSError, ValueError, KeyError, TypeError):
            raise PlatformError(
                "The published prediction result is unavailable.", 422
            ) from None

    @router.get("/{run_id}")
    def detail(run_id: UUID) -> dict[str, Any]:
        run, history = store.read(run_id)
        result = []
        for row in history:
            execution = PredictionExecution.model_validate(row["execution"])
            attempt = {
                key: row[key]
                for key in ("id", "number", "state", "submission_id", "diagnostic")
            }
            monitor = row.get("monitor") or {}
            attempt.update(
                profile=execution.profile.name,
                algorithm=execution.algorithm,
                example=execution.example,
                example_dataset=execution.example_dataset,
                dataset_revision=execution.dataset_revision,
                started_ms=monitor.get("started_ms"),
                ended_ms=monitor.get("ended_ms"),
                stages=row["stages"],
                source_type=execution.request.input.source.type,
                cancel_requested=row["cancel_requested_at"] is not None,
                log_level=execution.log_level,
            )
            if execution.doris_output and row["state"] == "result_unconfirmed":
                attempt["diagnostic"] = DIRECT_WRITE_WARNING
            if row["state"] == "succeeded":
                try:
                    receipt = PredictionReceipt.model_validate(row["receipt"])
                    execution.check_storage(deployment)
                    if execution.doris_output:
                        sink = execution.direct_result(receipt)
                        attempt["result"] = {
                            "doris_output": execution.doris_output,
                            "rows": sink.rows_written,
                        }
                        result.append(attempt)
                        continue
                    manifest = execution.result_manifest(receipt)
                except (ValueError, OSError, KeyError):
                    attempt["diagnostic"] = (
                        "The published prediction result is unavailable."
                    )
                else:
                    attempt["result"] = {
                        "directory": execution.request.result_sink.uri,
                        "delivery": receipt.delivery,
                        "fragments": [item.name for item in manifest.fragments],
                        "columns": [
                            t.column for t in execution.request.output_binding.tensors
                        ],
                        "extra_columns": list(
                            execution.request.input_binding.passthrough_columns
                        ),
                        "rows": manifest.rows,
                        "evaluation": receipt.evaluation,
                    }
            result.append(attempt)
        dataset_names(platform, result)
        configuration = {
            k: v
            for k, v in run["request"]["configuration"].items()
            if k not in ("request_key", "trust_preprocessing", "alias")
            and v is not None
        }
        return {
            "id": run_id,
            "created_at": run["created_at"],
            "configuration": configuration,
            "model_version": run["request"]["configuration"]["model_version"],
            "attempts": result,
        }

    @router.post("/{run_id}/cancel", status_code=202)
    def cancel(run_id: UUID, attempt_id: UUID | None = None) -> dict[str, UUID]:
        store.cancel(run_id, attempt_id)
        return {"id": run_id}

    @router.post("/{run_id}/retry", status_code=202)
    def retry(run_id: UUID) -> dict[str, UUID]:
        run, history = store.read(run_id)
        if history[0]["state"] not in ("failed", "cancelled"):
            raise PlatformError("Only a failed or cancelled run can be retried.")
        body = PredictionRequest.model_validate(run["request"]["configuration"])
        if body.doris_output:
            raise PlatformError(
                "Check the Doris table and submit a new prediction.", 409
            )
        attempt = prepare(
            run_id,
            body,
            run["request_digest"],
            # Only the embedded launcher replaces its Ray cluster on restart.
            cluster_id=None if start_runtime else history[0]["execution"]["cluster_id"],
        )
        store.retry(run_id, attempt)
        return {"id": run_id}

    @router.post("/{run_id}/recheck-result", status_code=202)
    def recheck_result(run_id: UUID) -> dict[str, UUID]:
        store.recheck_result(
            run_id,
            local_cluster_id=local_result_cluster(deployment)
            if start_runtime
            else None,
        )
        return {"id": run_id}

    return router
