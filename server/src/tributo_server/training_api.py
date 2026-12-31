"""Resolve and authorize Studio requests before persisting a Ray attempt."""

import hashlib
import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from itertools import product
from typing import Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Query
from pydantic import Field, model_serializer
from ray.dashboard.modules.job.pydantic_models import JobDetails

from tributo._common.ray_options import RayOptions, scopes, serialize_ray_options
from tributo._common.submission_id import generate_submission_id
from tributo.algorithms import validate_worker_environment
from tributo.algorithms.api.models import (
    _credential_paths as _algorithm_credential_paths,
)
from tributo.config import AlgorithmExecutionConfig, AlgorithmInputConfig
from tributo.data.refs import _credential_paths as _data_credential_paths
from tributo.exceptions import TributoError
from tributo.training.config import apply_dot_overrides

from . import catalog
from .analytics import (
    dataset_names,
    effective_parameters,
    training_summaries,
    tuning_view,
)
from .bindings import validate_binding, validate_sdk_inputs
from .connections import Selection, resolve_selection
from .dataset_library import (
    DatasetRole,
    check_fields,
    check_types,
    require_split_revision,
    resolve_dataset,
)
from .model_api import validate_model_destination
from .monitoring import attempt_logs, metric_history, recorded_points, recorded_series
from .platform_probe import ProbeClient, local_result_cluster
from .platform_store import PlatformStore
from .run_store import AttemptSpec, RunStore
from .training_controller import owns_job
from .tributo_platform_worker.contracts import (
    AlgorithmName,
    BindingInput,
    DatasetInput,
    DatasetRevision,
    Deployment,
    Name,
    PlatformError,
    PlatformModel,
    RuntimeProfile,
    SourceRevision,
    TrainingRole,
)
from .tributo_platform_worker.events import Level
from .tributo_platform_worker.training import (
    GRIDS,
    Search,
    TrainingExecution,
    TrainingInput,
    check_studio_budget,
    formal_ray_options,
    tuning_plan,
)

_MANAGED_RESOURCES = frozenset(
    {
        "num_cpus",
        "num_gpus",
        "resources",
        "memory",
        "object_store_memory",
        "accelerator_type",
    }
)


class Experiment(PlatformModel):
    name: Name
    tags: list[Name] = Field(default_factory=list, max_length=32)
    runs: list[UUID] = Field(default_factory=list, max_length=500)
    base: UUID | None = None


class ConnectedInput(PlatformModel):
    connection: Selection
    features: list[str] = Field(min_length=1)
    label: str | None = None
    sample_weight: str | None = None


class TrainingRequest(PlatformModel):
    _serialize_ray_options = model_serializer(mode="wrap")(serialize_ray_options)
    ray_options: RayOptions = Field(default_factory=dict, repr=False)
    search: Search | None = None
    version: Literal[1] = 1
    request_key: Name
    log_level: Level = "INFO"
    example: bool = Field(default=False, strict=True)
    tune: bool = Field(default=False, strict=True)
    binding_revision: UUID | None = None
    algorithm: AlgorithmName | None = None
    sdk_inputs: (
        dict[TrainingRole, AlgorithmInputConfig | ConnectedInput | DatasetRole] | None
    ) = None
    profile_revision: UUID
    config: dict[str, Any]
    workers: int = Field(gt=0, le=1024)
    cpus_per_worker: float = Field(gt=0, le=1024)


def _check_client_config(config: dict[str, Any]) -> None:
    try:
        leaked = _algorithm_credential_paths(config) or _data_credential_paths(config)
    except ValueError:
        raise PlatformError(
            "The SDK configuration contains an invalid URI.", 422
        ) from None
    if leaked:
        raise PlatformError(
            "Configure credentials in the runtime or a storage profile.", 422
        )
    output = config.get("output")
    if isinstance(output, dict) and "checkpoint_evaluation" in output:
        raise PlatformError(
            "output.checkpoint_evaluation: unavailable in Studio submission.", 422
        )


def _digest(request: TrainingRequest) -> str:
    try:
        payload = json.dumps(
            request.model_dump(
                mode="json",
                exclude={"request_key"}
                | ({"search"} if request.search is None else set())
                | ({"log_level"} if request.log_level == "INFO" else set())
                | {key for key in ("example", "tune") if not getattr(request, key)},
            ),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    except ValueError:
        raise PlatformError(
            "Training parameters must be finite JSON values.", 422
        ) from None
    if len(payload) > 64 * 1024:
        raise PlatformError("Training configuration exceeds the supported size.", 422)
    return hashlib.sha256(payload).hexdigest()


def _attempt_view(row: Mapping[str, Any], platform: PlatformStore) -> dict[str, Any]:
    history = metric_history(platform, row["id"], row.get("monitor"))
    execution = TrainingExecution.model_validate(row["execution"])
    output = execution.config.get("output", {})
    ray = execution.config.get("ray", {})
    receipt = row["receipt"]
    tuning = (receipt or {}).get("tuning")
    effective = effective_parameters(execution.config, tuning)
    if tuning:
        receipt = {**receipt, "tuning": tuning_view(tuning)}
    model = effective.get("model", {})
    training = effective.get("training", {})
    return {
        "id": row["id"],
        "number": row["number"],
        "submission_id": row["submission_id"],
        "state": row["state"],
        "cancel_requested": row["cancel_requested_at"] is not None,
        "log_level": execution.log_level,
        "diagnostic": row["diagnostic"],
        "first_error": row["first_error"],
        "stages": row["stages"],
        "bundle_root": output.get("bundle_uri"),
        "storage_path": ray.get("storage_path") if isinstance(ray, dict) else None,
        "receipt": receipt,
        "series": recorded_series(history),
        "metric_points": recorded_points(history),
        "example": execution.example,
        "example_dataset": execution.example_dataset,
        "algorithm": execution.algorithm,
        "dataset_revision": execution.dataset_revisions.get("train")
        or (
            execution.inputs["train"].mapping.revision
            if "train" in execution.inputs
            else None
        ),
        "configuration_json": json.dumps(
            execution.config, ensure_ascii=False, indent=2
        ),
        "profile": execution.profile.model_dump(
            mode="json", include={"name", "revision", "kind"}
        ),
        "comparison": {
            "algorithm": execution.algorithm,
            "objective": model.get("objective") if isinstance(model, dict) else None,
            "rounds": training.get("num_rounds")
            if isinstance(training, dict)
            else None,
            "workers": execution.workers,
            "cpus_per_worker": execution.cpus_per_worker,
            "input_revisions": {
                **execution.dataset_revisions,
                **{
                    role: bound.mapping.revision
                    for role, bound in execution.inputs.items()
                },
            },
        },
    }


def _run_draft(row: Mapping[str, Any], request: Mapping[str, Any]) -> dict[str, Any]:
    execution = TrainingExecution.model_validate(row["execution"])
    configuration = deepcopy(execution.config)
    for section, field in (("output", "bundle_uri"), ("ray", "storage_path")):
        occurrence = configuration.get(section)
        if isinstance(occurrence, dict):
            occurrence.pop(field, None)
    search = execution.search
    options = execution.ray_options
    tuning = (row.get("receipt") or {}).get("tuning")
    if search and tuning:
        configuration = effective_parameters(configuration, tuning)
        options = formal_ray_options(options)
        search = None
    return {
        "algorithm": execution.algorithm,
        "example": execution.example,
        "log_level": execution.log_level,
        "tune": execution.tune,
        "search": {
            **search.model_dump(mode="json"),
            "grid_json": json.dumps(search.grid, allow_nan=False),
        }
        if search
        else None,
        "grid": GRIDS.get(execution.algorithm) if execution.example else None,
        "configuration_json": json.dumps(
            configuration, ensure_ascii=False, indent=2, allow_nan=False
        ),
        **(
            {"ray_options_json": json.dumps(options, ensure_ascii=False, indent=2)}
            if options
            else {}
        ),
        "binding_revision": request.get("binding_revision"),
        "profile_revision": execution.profile.revision,
        "workers": execution.workers,
        "cpus_per_worker": execution.cpus_per_worker,
        "roles": {
            role: bound.mapping.model_dump(mode="json")
            for role, bound in execution.inputs.items()
        },
        "sdk_inputs_json": json.dumps(
            request.get("sdk_inputs")
            or execution.model_dump(mode="json", include={"sdk_inputs"})["sdk_inputs"],
            ensure_ascii=False,
            indent=2,
        )
        if execution.sdk_inputs is not None
        else None,
    }


def training_routes(
    platform: PlatformStore,
    deployment: Deployment,
    source: Callable[[UUID], SourceRevision],
    dataset: Callable[[UUID], DatasetRevision],
    resolve_profile: Callable[[UUID], RuntimeProfile],
    start_runtime: Callable[[], None] | None = None,
    manual_connections: bool = False,
) -> APIRouter:
    router = APIRouter(prefix="/runs")
    store = RunStore(platform)

    def validate_request(
        body: TrainingRequest,
    ) -> tuple[
        str,
        dict[str, TrainingInput],
        RuntimeProfile,
        dict[str, AlgorithmInputConfig],
        dict[str, str],
        dict[str, Any] | None,
        Search | None,
    ]:
        _check_client_config(body.config)
        inputs: dict[TrainingRole, TrainingInput] = {}
        sdk_inputs: dict[str, AlgorithmInputConfig] = {}
        credential_refs: dict[str, str] = {}
        preprocessing = None
        algorithm = body.algorithm
        if body.binding_revision is not None:
            if body.sdk_inputs is not None:
                raise PlatformError("Choose a saved binding or SDK inputs.", 422)
            saved = platform.read("binding", body.binding_revision)
            binding = BindingInput.model_validate(
                {
                    "workflow": saved["workflow"],
                    "roles": saved["roles"],
                    "configuration": body.config,
                }
            )
            if binding.workflow == "prediction" or (
                algorithm is not None and algorithm != binding.workflow
            ):
                raise PlatformError(
                    "Select a binding for the chosen training algorithm.", 422
                )
            algorithm = binding.workflow
            revisions = {
                role: dataset(mapping.revision)
                for role, mapping in binding.roles.items()
            }
            validate_binding(binding, revisions)
            inputs = {
                role: TrainingInput(
                    dataset=DatasetInput.model_validate(
                        item.model_dump(include=set(DatasetInput.model_fields))
                    ),
                    source=source(item.source_revision),
                    mapping=binding.roles[role],
                )
                for role, item in revisions.items()
            }
        elif algorithm is None or not body.sdk_inputs or "train" not in body.sdk_inputs:
            raise PlatformError(
                "Choose a training algorithm and provide SDK train inputs.", 422
            )
        else:
            revisions_in_use = {
                str(item.dataset_revision)
                for item in body.sdk_inputs.values()
                if isinstance(item, DatasetRole)
            }
            split_family = None
            for role, item in sorted(
                body.sdk_inputs.items(), key=lambda pair: pair[0] != "train"
            ):
                split = None
                if isinstance(item, (ConnectedInput, DatasetRole)):
                    if isinstance(item, DatasetRole):
                        row, ingestion, ref = resolve_dataset(
                            platform,
                            deployment,
                            item.dataset_revision,
                            manual=manual_connections,
                        )
                        if split := row.get("split"):
                            if split.get("source") in revisions_in_use:
                                raise PlatformError(
                                    "Do not combine a split with its source revision.",
                                    422,
                                )
                            if split_family and split_family != split["id"]:
                                raise PlatformError(
                                    "Use training and validation from the same split.",
                                    422,
                                )
                            split_family = split["id"]
                            expected = {"val": "validation"}.get(role, role)
                            if split["role"] != expected or expected == "test":
                                raise PlatformError(
                                    "Use training and validation splits in their assigned roles.",
                                    422,
                                )
                        data = body.config.get("data", {})
                        extra = (
                            [data.get("identity_col"), data.get("treatment_col")]
                            if algorithm == "x_learner" and isinstance(data, dict)
                            else []
                        )
                        features = [col for col in item.features if col not in extra]
                        check_fields(
                            row,
                            features,
                            [item.label, item.sample_weight, *extra],
                            preprocessing,
                        )
                        check_types(row, [item.label, item.sample_weight, *extra[1:]])
                        if role == "train":
                            preprocessing = row["preprocessing"]
                        elif (
                            row["preprocessing"]
                            and row["preprocessing"] != preprocessing
                        ):
                            raise PlatformError(
                                "Validation must use the training feature pipeline.",
                                422,
                            )
                    else:
                        ingestion, ref = resolve_selection(
                            platform, deployment, item.connection
                        )
                    try:
                        sdk_inputs[role] = AlgorithmInputConfig(
                            ingestion=ingestion,
                            features=item.features,
                            label=item.label,
                            sample_weight=item.sample_weight,
                        )
                    except ValueError:
                        raise PlatformError(
                            "Check feature and label columns.", 422
                        ) from None
                    if ref:
                        credential_refs[role] = ref
                else:
                    sdk_inputs[role] = item
                if not split:
                    require_split_revision(
                        deployment, sdk_inputs[role].ingestion.source
                    )
            if preprocessing and any(
                x.features != sdk_inputs["train"].features for x in sdk_inputs.values()
            ):
                raise PlatformError(
                    "Use the same ordered features for every role.", 422
                )
            validate_sdk_inputs(algorithm, sdk_inputs, body.config)
        if "x_learner" in body.ray_options and algorithm != "x_learner":
            raise PlatformError("x_learner options require X-Learner.", 422)
        registration = catalog.default_fit(algorithm)
        spec = catalog.training_spec(registration) if registration else None
        if registration is None or spec is None:
            raise PlatformError(
                "The selected algorithm cannot train on this platform.", 422
            )
        if (
            preprocessing
            and (
                spec.column_mapping == "input_features"
                or (
                    spec.column_mapping == "feature_count"
                    and (algorithm != "kmeans" or "feature_count" in body.config)
                )
            )
            and any(step["name"] == "OneHotEncoder" for step in preprocessing["steps"])
        ):
            raise PlatformError(
                "One-hot changes the model width. Use ordinal encoding for fixed-width models.",
                422,
            )
        if (
            not spec.min_workers <= body.workers <= spec.max_workers
            or body.cpus_per_worker < spec.min_cpus
        ):
            raise PlatformError(
                "The requested resources do not match the algorithm requirements.", 422
            )
        output = body.config.get("output")
        if (
            not isinstance(output, dict)
            or not isinstance(output.get("bundle_uri"), str)
            or not output["bundle_uri"].strip()
        ):
            raise PlatformError("Set output.bundle_uri for the training Bundle.", 422)
        validate_model_destination(output["bundle_uri"], output.get("storage_profile"))
        profile = resolve_profile(body.profile_revision)
        search = body.search
        if body.search:
            if body.example or body.tune or not sdk_inputs or "test" in sdk_inputs:
                raise PlatformError(
                    "Use custom training inputs without a test role for search.", 422
                )
            target = deployment.clusters[profile.target]
            if target.tuning_output is None and not (
                target.supports_local_prediction and deployment.prediction_output
            ):
                raise PlatformError(
                    "Configure a shared Tune directory on this target.", 422
                )
            if "train" in sdk_inputs and any(
                (item.ingestion.source, item.ingestion.transforms)
                == (
                    sdk_inputs["train"].ingestion.source,
                    sdk_inputs["train"].ingestion.transforms,
                )
                for role, item in sdk_inputs.items()
                if role != "train"
            ):
                raise PlatformError("Use separate training and validation inputs.", 422)
            _check_client_config(body.search.model_dump(mode="json"))
            try:
                config = AlgorithmExecutionConfig(
                    algorithm=algorithm,
                    profile="cluster",
                    worker_count=body.workers,
                    resources_per_worker={"num_cpus": body.cpus_per_worker},
                    inputs=sdk_inputs,
                    algorithm_config=body.config,
                    ray_options=body.ray_options,
                    preprocessing=preprocessing,
                )
                _, _, metric, mode = tuning_plan(config, body.search)
                search = body.search.model_copy(update={"metric": metric, "mode": mode})
                for values in product(*search.grid.values()):
                    candidate = apply_dot_overrides(
                        body.config, dict(zip(search.grid, values, strict=True))
                    )
                    validate_sdk_inputs(algorithm, sdk_inputs, candidate)
            except (TributoError, ValueError, KeyError, TypeError) as exc:
                raise PlatformError(
                    "Check tuning paths, values, objective and validation inputs.", 422
                ) from exc
        if body.example or body.tune:
            from .examples import validate_example

            if (
                not body.example
                or not start_runtime
                or not deployment.prediction_output
                or profile.kind != "local"
            ):
                raise PlatformError("Choose a local Studio example.", 422)
            validate_example(
                deployment.prediction_output.parent,
                algorithm,
                sdk_inputs,
                body.config,
                body.tune,
            )
        if start_runtime:
            try:
                validate_worker_environment(registration.environment)
            except TributoError:
                raise PlatformError(
                    f"Check local Python and package requirements for {algorithm}.", 422
                ) from None
        return (
            algorithm,
            inputs,
            profile,
            sdk_inputs,
            credential_refs,
            preprocessing,
            search,
        )

    def prepare(run_id: UUID, body: TrainingRequest, digest: str) -> AttemptSpec:
        (
            algorithm,
            inputs,
            profile,
            sdk_inputs,
            credential_refs,
            preprocessing,
            search,
        ) = validate_request(body)
        if start_runtime:
            start_runtime()
        target = deployment.clusters[profile.target]
        attempt_id = uuid4()
        submission_id = generate_submission_id(
            "platform-train", str(run_id), str(attempt_id)
        )
        try:
            cluster_id = ProbeClient(target.dashboard).cluster_id()
        except Exception:
            raise PlatformError(
                "The selected Ray cluster identity is unavailable.", 503
            ) from None
        execution = TrainingExecution(
            example=body.example,
            example_dataset=(
                "Criteo Uplift"
                if algorithm == "x_learner"
                and body.config["data"]["outcome_col"] == "label"
                else "Covertype"
            )
            if body.example
            else None,
            log_level=body.log_level,
            tune=body.tune,
            search=search,
            project=deployment.project,
            run_id=run_id,
            attempt_id=attempt_id,
            submission_id=submission_id,
            request_digest=digest,
            cluster_id=cluster_id,
            profile=profile,
            algorithm=algorithm,
            config=body.config,
            ray_options=body.ray_options,
            inputs=inputs,
            sdk_inputs=sdk_inputs or None,
            credential_refs=credential_refs,
            preprocessing=preprocessing,
            dataset_revisions={
                role: ref.dataset_revision
                for role, ref in (body.sdk_inputs or {}).items()
                if isinstance(ref, DatasetRole)
            },
            workers=body.workers,
            cpus_per_worker=body.cpus_per_worker,
        )
        return AttemptSpec(attempt_id, submission_id, execution.model_dump(mode="json"))

    def check_transport(body: TrainingRequest) -> None:
        _check_client_config(body.config)
        if body.ray_options:
            _check_client_config(dict(body.ray_options))
            if body.ray_options.get("tune") and not (body.tune or body.search):
                raise PlatformError("Tune options require a search.", 422)
            try:
                sections = scopes(
                    body.ray_options, "train", "tune", "tasks", "actors", "x_learner"
                )
                coordinator = scopes(sections["actors"], "coordinator")["coordinator"]
                if not _MANAGED_RESOURCES.isdisjoint(coordinator):
                    raise ValueError("Coordinator resources are managed by Studio.")
                for scope, label in (("tasks", "Task"), ("x_learner", "X-Learner")):
                    for options in sections[scope].values():
                        if not isinstance(options, Mapping):
                            raise ValueError(f"{label} options must be objects.")
                        if not _MANAGED_RESOURCES.isdisjoint(options):
                            raise ValueError(
                                f"{label} resources are managed by Studio."
                            )
                check_studio_budget(body.ray_options, body.search)
            except ValueError as exc:
                raise PlatformError(str(exc), 422) from None
        try:
            for item in (body.sdk_inputs or {}).values():
                if isinstance(item, AlgorithmInputConfig):
                    item.ingestion.source_json_for_remote_transport()
        except ValueError:
            raise PlatformError(
                "Configure ingestion credentials in the runtime or a storage profile.",
                422,
            ) from None

    @router.post("/validate")
    def preflight(body: TrainingRequest) -> dict[str, bool]:
        check_transport(body)
        _digest(body)
        validate_request(body)
        return {"valid": True}

    @router.post("", status_code=202)
    def submit(body: TrainingRequest) -> dict[str, UUID]:
        check_transport(body)
        digest = _digest(body)
        existing = store.find_request(body.request_key, digest)
        if existing is not None:
            return {"id": existing}
        run_id = uuid4()
        attempt = prepare(run_id, body, digest)
        saved = store.create(
            run_id, body.request_key, digest, body.model_dump(mode="json"), attempt
        )
        return {"id": saved}

    @router.get("")
    def history(
        dataset_revision: UUID | None = None, offset: int = Query(0, ge=0)
    ) -> list[dict[str, Any]]:
        return training_summaries(
            platform, store.list(dataset_revision=dataset_revision, offset=offset)
        )

    @router.get("/active")
    def active():
        return store.active()

    @router.get("/experiments")
    def experiments():
        return platform.list("experiment")

    @router.post("/experiments", status_code=201)
    def save_experiment(body: Experiment):
        if len(set(body.runs)) != len(body.runs):
            raise PlatformError("Choose unique runs.", 422)
        for key in body.runs:
            store.read(key)
        previous = platform.read("experiment", body.base) if body.base else None
        value = body.model_dump(mode="json", exclude={"base"})
        _check_client_config(value)
        return platform.save(
            "experiment",
            value,
            entity=previous["id"] if previous else None,
            expected=body.base,
        )

    @router.get("/{run_id}")
    def detail(run_id: UUID) -> dict[str, Any]:
        run, attempts = store.read(run_id)
        views = [_attempt_view(row, platform) for row in attempts]
        dataset_names(platform, views)
        return {
            "id": run_id,
            "created_at": run["created_at"],
            "attempts": views,
        }

    @router.get("/{run_id}/draft")
    def copy_as_draft(run_id: UUID, attempt_id: UUID | None = None) -> dict[str, Any]:
        run, attempts = store.read(run_id)
        attempt = next(
            (row for row in attempts if attempt_id is None or row["id"] == attempt_id),
            None,
        )
        if attempt is None:
            raise PlatformError("The selected Attempt was not found.", 404)
        return _run_draft(attempt, run["request"])

    def attempt_record(run_id: UUID, attempt_id: UUID) -> Mapping[str, Any]:
        _, attempts = store.read(run_id)
        matched = next(
            (attempt for attempt in attempts if attempt["id"] == attempt_id), None
        )
        if matched is None:
            raise PlatformError("The selected Attempt was not found.", 404)
        return matched

    def owned_job(row: Mapping[str, Any]) -> tuple[ProbeClient, JobDetails] | None:
        execution = TrainingExecution.model_validate(row["execution"])
        target = deployment.clusters.get(execution.profile.target)
        if target is None or (target.instance, target.environment) != (
            execution.profile.instance,
            execution.profile.environment,
        ):
            return None
        try:
            client = ProbeClient(target.dashboard)
            info = client.get_job_info(execution.submission_id)
            if owns_job(client, execution, info):
                return client, info
        except Exception:
            pass
        return None

    @router.get("/{run_id}/attempts/{attempt_id}/timing")
    def timing(run_id: UUID, attempt_id: UUID) -> dict[str, Any]:
        matched = attempt_record(run_id, attempt_id)
        job = owned_job(matched)
        info = job[1] if job else None
        return {
            "started_ms": info.start_time
            if info
            else (matched.get("monitor") or {}).get("started_ms"),
            "ended_ms": info.end_time
            if info
            else (matched.get("monitor") or {}).get("ended_ms"),
            "cancel_requested_at": matched["cancel_requested_at"],
            "confirmed_at": matched["check_after"]
            if matched["state"] == "succeeded"
            else None,
        }

    @router.get("/{run_id}/attempts/{attempt_id}/logs")
    def logs(
        run_id: UUID,
        attempt_id: UUID,
        after: int = Query(0, ge=0),
        limit: int = Query(500, ge=1, le=2000),
    ) -> dict[str, Any]:
        return attempt_logs(store, run_id, attempt_id, after, limit)

    @router.post("/{run_id}/cancel", status_code=202)
    def cancel(run_id: UUID, attempt_id: UUID | None = None) -> dict[str, UUID]:
        store.cancel(run_id, attempt_id)
        return {"id": run_id}

    @router.post("/{run_id}/retry", status_code=202)
    def retry(run_id: UUID) -> dict[str, UUID]:
        run, attempts = store.read(run_id)
        if attempts[0]["state"] not in ("failed", "cancelled"):
            raise PlatformError("Only a failed or cancelled run can be retried.")
        request = TrainingRequest.model_validate(run["request"])
        store.retry(run_id, prepare(run_id, request, run["request_digest"]))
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
