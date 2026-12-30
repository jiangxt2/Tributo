"""Versioned, project-scoped Serve operations. Never write a cluster-wide manifest."""

import hashlib
import json
from datetime import UTC, datetime
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import numpy as np
import requests
import sqlalchemy as sa
from fastapi import APIRouter
from pydantic import Field, model_serializer

from tributo._common.ray_options import RayOptions, serialize_ray_options
from tributo.exporting.models import BundleRef
from tributo.serving.schema import PredictRequest, PredictResponse, request_to_inputs

from .model_api import _bundle_details, versions
from .platform_probe import _WORKER_PACKAGE, ProbeClient, RayJobNotFound
from .platform_store import PlatformStore, entities, revisions
from .tributo_platform_worker.contracts import Identifier, PlatformError, PlatformModel
from .tributo_platform_worker.online import Command, inspect_app, verify_owner

KIND = "studio_service"


class Change(PlatformModel):
    _serialize_ray_options = model_serializer(mode="wrap")(serialize_ray_options)
    ray_options: RayOptions = Field(default_factory=dict, repr=False)

    target: Identifier
    name: Identifier
    request_key: UUID
    base: UUID | None = None
    model_version: UUID | None = None
    restore: UUID | None = None
    replicas: int = Field(default=1, ge=1, le=32, strict=True)
    stop: bool = Field(default=False, strict=True)


def _record(store, key, previous, payload):
    if previous:
        return store.save(KIND, payload, entity=key, expected=previous["revision"])
    revision = uuid4()
    shared = {"project": store.project, "kind": KIND}
    try:
        with store.engine.begin() as db:
            db.execute(entities.insert().values(**shared, id=key, head=revision))
            db.execute(
                revisions.insert().values(
                    **shared, entity=key, revision=revision, payload=payload
                )
            )
    except sa.exc.IntegrityError as exc:
        raise PlatformError(
            "This deployment already exists. Refresh and retry.", 409
        ) from exc
    return {**payload, "id": key, "revision": revision}


def _snapshot(store, row, **changes):
    data = {k: v for k, v in row.items() if k not in ("id", "revision")}
    data.update(changes, updated=datetime.now(UTC).isoformat())
    return _record(store, row["id"], row, data)


def _latest(store: PlatformStore, key: UUID):
    ids = store.revision_ids(KIND, key)
    if not ids:
        raise PlatformError("Service not found.", 404)
    return store.read(KIND, ids[0])


def _target(deployment, name, previous=None):
    target = deployment.clusters.get(name)
    if not target or not target.serving or not target.supports_local_prediction:
        raise PlatformError("Choose a configured loopback Serve target.", 403)
    client = ProbeClient(target.dashboard)
    identity = client.cluster_id()
    if previous and (
        previous["cluster"] != identity
        or previous["instance"] != target.instance
        or previous["environment"] != target.environment
        or previous["port"] != target.serving.port
        or previous["route"] != f"/{target.serving.prefix}/{previous['name']}"
    ):
        raise PlatformError("The pinned cluster or policy changed.", 409)
    return client, target, identity


def _inspect(client, cmd, port):
    response = client._do_request("GET", "/api/serve/applications/")
    response.raise_for_status()
    return inspect_app(response.json(), cmd, port)


def _details(store, version):
    with store.engine.connect() as db:
        details = db.scalar(
            sa.select(versions.c.details).where(
                versions.c.project == store.project, versions.c.id == version
            )
        )
    return details


def _model(store, version, target):
    details = _details(store, version)
    if (
        not details
        or details["flavor"] != "onnx-runtime-v1"
        or (details.get("fitted") or {}).get("requires_trust")
    ):
        raise PlatformError(
            "Select a verified ONNX version with safe preprocessing.", 422
        )
    ref = BundleRef.model_validate(details["bundle"])
    if not target.serving.allows(ref.canonical_uri):
        raise PlatformError("The model is outside the serving storage roots.", 403)
    verified = _bundle_details(ref, details.get("storage_profile"))
    if verified["flavor"] != "onnx-runtime-v1" or (verified.get("fitted") or {}).get(
        "requires_trust"
    ):
        raise PlatformError("This Bundle cannot be served safely.", 422)
    if not verified["output_signature"].get("output_fields") or not verified[
        "input_signature"
    ].get("input_fields"):
        raise PlatformError("Use a model with typed input and output signatures.", 422)
    return ref, details.get("storage_profile")


def _response(row):
    return {
        k: v for k, v in row.items() if k not in ("command", "cluster", "job", "digest")
    }


def _check_predictions(sample, predictions, outputs):
    try:
        if sample.raw is not None:
            count = len(next(iter(sample.raw.values())))
        else:
            arrays = request_to_inputs(sample, "features")
            sizes = {len(v) for v in arrays.values()}
            if len(sizes) != 1:
                raise ValueError
            count = sizes.pop()
    except (ValueError, TypeError, OverflowError) as exc:
        raise PlatformError(
            "Check the input names, shape and preprocessing mode.", 422
        ) from exc
    if not outputs or not count or len(predictions) != count:
        raise PlatformError("Wrong prediction count or missing output signature.", 409)
    field = outputs[1 if sample.return_probs and len(outputs) > 1 else 0]
    shape = field.get("shape")
    try:
        values = np.asarray(predictions)
        if (
            values.size == 0
            or values.dtype.kind not in "iufb"
            or not np.isfinite(values).all()
            or (
                shape
                and (
                    len(shape) != values.ndim
                    or any(
                        isinstance(dim, int) and dim != actual
                        for dim, actual in zip(shape, values.shape, strict=True)
                    )
                )
            )
        ):
            raise ValueError
        dtype = np.dtype(field["dtype"])
        if dtype.kind in "iu":
            bounds = np.iinfo(dtype)
            if (
                values.dtype.kind not in "iu"
                or values.min() < bounds.min
                or values.max() > bounds.max
            ):
                raise ValueError
        elif dtype.kind == "b":
            if values.dtype.kind != "b":
                raise ValueError
        elif (
            dtype.kind != "f"
            or values.dtype.kind == "b"
            or np.max(np.abs(values.astype(float))) > np.finfo(dtype).max
        ):
            raise ValueError
    except (ValueError, TypeError, OverflowError) as exc:
        raise PlatformError(
            "The prediction does not match the registered output signature.", 409
        ) from exc


def _probe(row, sample: PredictRequest, store):
    raw = sample.model_dump_json(exclude_none=True)
    if len(raw.encode()) > 65536:
        raise PlatformError("Test input exceeds 64 KiB.", 413)
    with requests.Session() as session:
        session.trust_env = False
        with session.post(
            f"http://127.0.0.1:{row['port']}" + row["route"],
            data=raw.encode(),
            headers={"Content-Type": "application/json"},
            timeout=(3, 10),
            allow_redirects=False,
            stream=True,
        ) as response:
            if response.status_code != 200:
                raise PlatformError(
                    "Check the input names, shape and preprocessing mode.", 422
                )
            body = response.raw.read((1 << 20) + 1, decode_content=True)
            if len(body) > 1 << 20:
                raise PlatformError("Test response exceeds 1 MiB.", 413)
            result = PredictResponse.model_validate_json(body)
    if result.bundle_id != row["bundle_id"] or not result.predictions:
        raise PlatformError("The response did not confirm the requested model.", 409)
    details = _details(store, UUID(row["model_version"]))
    if not details or details["bundle"] != row["command"]["bundle"]:
        raise PlatformError("The registered model changed.", 409)
    _check_predictions(
        sample, result.predictions, details["output_signature"]["output_fields"]
    )
    return {
        "predictions": result.predictions,
        "bundle_id": result.bundle_id,
        "inference_time_ms": result.inference_time_ms,
    }


def serving_routes(store: PlatformStore, deployment):
    router = APIRouter(prefix="/services")

    @router.get("")
    def listing():
        return {
            "targets": [
                name
                for name, target in deployment.clusters.items()
                if target.serving and target.supports_local_prediction
            ],
            "services": [_response(item) for item in store.list(KIND)],
        }

    @router.get("/{key}/history")
    def history(key: UUID):
        _latest(store, key)
        return sorted(
            [
                _response(store.read(KIND, item))
                for item in store.revision_ids(KIND, key)
            ],
            key=lambda r: r["updated"],
            reverse=True,
        )

    def dispatch(client, row, cmd):
        try:
            client.submit_job(
                submission_id=row["job"],
                entrypoint="python -m tributo_platform_worker.online",
                metadata={
                    "studio.service": str(row["id"]),
                    "studio.digest": row["digest"],
                },
                runtime_env={
                    "py_modules": [str(_WORKER_PACKAGE)],
                    "excludes": ["__pycache__"],
                    "env_vars": {"TRIBUTO_STUDIO_SERVICE": cmd.model_dump_json()},
                },
            )
        except Exception:
            return {
                **_response(row),
                "notice": "Submission unconfirmed. Refresh to reconcile.",
            }
        return _response(row)

    @router.post("", status_code=202)
    def change(body: Change):
        if (
            sum((body.stop, body.restore is not None, body.model_version is not None))
            != 1
        ):
            raise PlatformError("Choose one version, restoration or stop.", 422)
        key = uuid5(NAMESPACE_URL, f"studio/{store.project}/{body.target}/{body.name}")
        digest = hashlib.sha256(body.model_dump_json().encode()).hexdigest()
        ids = store.revision_ids(KIND, key)
        old = store.read(KIND, ids[0]) if ids else None
        if old:
            for revision in ids:
                prior = store.read(KIND, revision)
                if prior["request_key"] == str(body.request_key):
                    if prior["digest"] != digest:
                        raise PlatformError("Request key conflict.", 409)
                    return _response(prior)
        if (
            old
            and (
                old["revision"] != body.base
                or old["state"] in {"submitted", "missing", "unknown"}
            )
        ) or (not old and (body.base or body.restore or body.stop)):
            raise PlatformError("Refresh the deployment before changing it.", 409)
        if old and old["state"] == "stopped" and body.stop:
            return _response(old)
        try:
            client, target, cluster = _target(deployment, body.target, old)
            policy = target.serving
            version = body.model_version
            replicas = body.replicas
            native = body.ray_options
            if native and (body.restore or body.stop):
                raise PlatformError("Ray options apply only to a new deployment.", 422)
            if body.restore:
                restored = store.read(KIND, body.restore)
                if restored["id"] != key or restored["state"] != "verified":
                    raise PlatformError(
                        "Choose a verified revision of this service.", 422
                    )
                version = UUID(restored["model_version"])
                replicas = restored["replicas"]
                native = Command.model_validate(restored["command"]).ray_options
            if body.stop:
                version = UUID(old["model_version"])
                pinned = Command.model_validate(old["command"])
                ref, profile = pinned.bundle, pinned.storage_profile
            else:
                ref, profile = _model(store, version, target)
            app = old["app"] if old else policy.prefix + "-" + uuid4().hex
            route = f"/{policy.prefix}/{body.name}"
            cmd = Command(
                project=store.project,
                target=body.target,
                instance=target.instance,
                environment=target.environment,
                app=app,
                name=body.name,
                route=route,
                stop=body.stop,
                replicas=replicas,
                ray_options=native,
                bundle=ref,
                storage_profile=profile,
                previous=old["generation"] if old else None,
            )
            verify_owner(_inspect(client, cmd, policy.port), cmd.previous)
        except PlatformError:
            raise
        except ValueError as exc:
            raise PlatformError(
                "Unsafe target, changed owner or conflicting application.", 409
            ) from exc
        except Exception as exc:
            raise PlatformError(
                "Cannot verify the selected Serve cluster.", 503
            ) from exc
        job = "studio-serve-" + uuid4().hex
        row = _record(
            store,
            key,
            old,
            {
                "name": body.name,
                "target": body.target,
                "instance": target.instance,
                "environment": target.environment,
                "app": app,
                "route": route,
                "port": policy.port,
                "cluster": cluster,
                "generation": cmd.previous,
                "job": job,
                "state": "submitted",
                "model_version": str(version),
                "bundle_id": ref.bundle_id,
                "command": cmd.model_dump(mode="json"),
                "request_key": str(body.request_key),
                "digest": digest,
                "replicas": replicas,
                "action": "stop"
                if body.stop
                else "restore"
                if body.restore
                else "deploy",
                "restore": str(body.restore) if body.restore else None,
                "updated": datetime.now(UTC).isoformat(),
            },
        )
        return dispatch(client, row, cmd)

    def transition(row, state, **updates):
        if row["state"] == state and not updates:
            return _response(row)
        return _response(_snapshot(store, row, state=state, **updates))

    @router.post("/{key}/recover")
    def recover(key: UUID, base: UUID):
        row = _latest(store, key)
        if row["revision"] != base or row["state"] != "missing" or row.get("recovered"):
            raise PlatformError("Refresh the deployment before changing it.", 409)
        cmd = Command.model_validate(row["command"])
        try:
            client, target, _ = _target(deployment, row["target"], row)
            try:
                client.get_job_info(row["job"])
            except RayJobNotFound:
                verify_owner(_inspect(client, cmd, target.serving.port), cmd.previous)
                if not cmd.stop:
                    ref, profile = _model(store, UUID(row["model_version"]), target)
                    if ref != cmd.bundle or profile != cmd.storage_profile:
                        raise PlatformError(
                            "The registered model changed.", 409
                        ) from None
                saved = _snapshot(store, row, state="submitted", recovered=True)
                return dispatch(client, saved, cmd)
            return refresh(key)
        except PlatformError:
            raise
        except Exception as exc:
            raise PlatformError("Cannot confirm the original submission.", 409) from exc

    @router.post("/{key}/refresh")
    def refresh(key: UUID):
        row = _latest(store, key)
        cmd = Command.model_validate(row["command"])
        try:
            client, target, _ = _target(deployment, row["target"], row)
            if row["state"] in {"ready", "verified", "stopped", "failed"}:
                # Once confirmed, the application outlives its management job.
                app = _inspect(client, cmd, target.serving.port)
                verify_owner(app, row["generation"])
                if row["state"] in {"ready", "verified"} and (
                    not app or app.get("status") != "RUNNING"
                ):
                    raise PlatformError("The application is not running.", 409)
                return _response(row)
            try:
                info = client.get_job_info(row["job"])
            except RayJobNotFound:
                # Recovery records the intent before dispatch. A concurrent refresh
                # can see no job even while the original ID is being submitted.
                if row.get("recovered"):
                    return transition(row, "unknown")
                app = _inspect(client, cmd, target.serving.port)
                if cmd.stop and app is None:
                    return transition(row, "stopped", generation=None)
                try:
                    verify_owner(app, cmd.previous)
                except ValueError:
                    return transition(row, "unknown")
                return transition(row, "missing")
            meta = info.metadata or {}
            if (
                info.submission_id != row["job"]
                or meta.get("studio.service") != str(key)
                or meta.get("studio.digest") != row["digest"]
            ):
                raise PlatformError("Cannot verify the management job.", 409)
            if info.status.value in ("PENDING", "RUNNING"):
                return transition(row, "submitted")
            app = _inspect(client, cmd, target.serving.port)
            if cmd.stop and app is None:
                return transition(row, "stopped", generation=None)
            if info.status.value != "SUCCEEDED":
                try:
                    verify_owner(app, cmd.previous)
                except ValueError:
                    return transition(row, "unknown")
                return transition(row, "failed")
            try:
                logs = client.get_job_logs(row["job"])
                marker = "STUDIO_SERVE_RESULT "
                evidence = json.loads(
                    next(
                        s[len(marker) :]
                        for s in reversed(logs.splitlines())
                        if s.startswith(marker)
                    )
                )
                if evidence["app"] != row["app"] or cmd.stop:
                    raise ValueError
                verify_owner(app, evidence["revision"])
            except Exception:
                return transition(row, "unknown")
            if not app or app.get("status") != "RUNNING":
                raise PlatformError(
                    "Application is not ready. Refresh to check again.", 409
                )
            return transition(row, "ready", generation=evidence["revision"])
        except PlatformError:
            raise
        except Exception as exc:
            raise PlatformError(
                "Service state unknown. Check the cluster and refresh.", 503
            ) from exc

    @router.post("/{key}/test")
    def test_http(key: UUID, sample: PredictRequest):
        row = _latest(store, key)
        if row["state"] not in {"ready", "verified"}:
            raise PlatformError("Check service readiness before testing.", 409)
        try:
            client, target, _ = _target(deployment, row["target"], row)
            cmd = Command.model_validate(row["command"])
            app = _inspect(client, cmd, target.serving.port)
            verify_owner(app, row["generation"])
            if not app or app.get("status") != "RUNNING":
                raise PlatformError("The application is not running.", 409)
            result = _probe(row, sample, store)
            if row["state"] != "verified":
                _snapshot(store, row, state="verified")
            return result
        except PlatformError:
            raise
        except Exception as exc:
            raise PlatformError(
                "Could not verify service response. Refresh before retrying.", 503
            ) from exc

    return router
