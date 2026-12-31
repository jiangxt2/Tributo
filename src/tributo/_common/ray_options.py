"""Compose native options once at each Ray call boundary."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    Field,
    PlainSerializer,
    SerializerFunctionWrapHandler,
)

from tributo._common.immutable import FrozenDict, deep_thaw


def _check(value: Any) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str) or not key:
                raise ValueError("ray_options keys must be non-empty strings")
            if key in {
                "runtime_env",
                "worker_runtime_env",
                "env_vars",
                "setup_commands",
            }:
                raise ValueError(
                    "configure runtime environments through the runtime provider"
                )
            _check(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _check(child)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("ray_options requires finite numbers")
    elif value is not None and not isinstance(value, (str, int, bool)):
        raise ValueError("ray_options requires JSON values")


def freeze_options(value: Mapping[str, Any]) -> FrozenDict:
    """Keep the portable request immutable and free of inline credentials."""
    from tributo.data.refs import _credential_paths

    if not isinstance(value, Mapping):
        raise ValueError("ray_options must be an object")
    _check(value)
    if _credential_paths(value):
        raise ValueError("ray_options must not contain credentials")
    return FrozenDict(value)


def bind_ray_objects(
    objects: Mapping[str, Any] | None, identity: str | None
) -> Mapping[str, Any]:
    """Keep Python bindings out of portable options and require a stable identity."""
    from tributo.data.refs import _credential_paths

    if not objects:
        if identity is not None:
            raise ValueError("ray_objects_digest requires object bindings")
        return {}
    if not re.fullmatch(r"[0-9a-f]{64}", identity or ""):
        raise ValueError("ray_objects requires a stable ray_objects_digest")
    if _credential_paths(objects):
        raise ValueError("ray_objects must not contain credentials")
    return MappingProxyType(dict(objects))


RayOptions = Annotated[
    Mapping[str, Any],
    Field(repr=False),
    AfterValidator(freeze_options),
    PlainSerializer(deep_thaw, return_type=dict[str, Any]),
]


def scopes(value: Mapping[str, Any], *names: str) -> dict[str, Any]:
    """Validate routing names only. Leaf options belong to the installed API."""
    for name, options in value.items():
        if name not in names or not isinstance(options, Mapping):
            raise ValueError(f"Invalid ray_options scope: {name}")
    return {name: value.get(name, {}) for name in names}


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    return type(a) is type(b) and bool(a == b)


def native_options(
    target: str,
    options: Mapping[str, Any],
    configured: Mapping[str, Any] | None = None,
    *,
    owned: tuple[str, ...] = (),
    objects: Mapping[str, Any] | None = None,
    defaults: Mapping[str, Any] | None = None,
    io: Literal["reader", "connector"] | None = None,
) -> dict[str, Any]:
    """Resolve explicit aliases, framework-owned arguments and overridable defaults."""
    if not isinstance(options, Mapping):
        raise ValueError(f"{target}: ray_options must be an object")
    explicit = configured or {}
    result = {**(defaults or {}), **explicit}
    for name, value in options.items():
        if name.startswith("_") or name in owned:
            raise ValueError(f"{target}: ray_options.{name} is managed by Tributo")
        if name not in explicit:
            result[name] = deep_thaw(value)
        elif not _equal(explicit[name], value):
            raise ValueError(
                f"{target}: ray_options.{name} conflicts with explicit configuration"
            )
    for name, obj in (objects or {}).items():
        if (
            not isinstance(name, str)
            or name.startswith("_")
            or name in owned
            or name in result
            or name
            in {"runtime_env", "ray_remote_args", "label_selector", "fallback_strategy"}
        ):
            raise ValueError(f"{target}: conflicting or managed Python object")
        result[name] = obj
    if io is None:
        return result

    from tributo._common.cpu_io import current_cpu_io, io_remote_args

    policy = current_cpu_io()
    if policy is None:
        return result
    remote = result.get("ray_remote_args")
    if remote is not None and not isinstance(remote, Mapping):
        raise ValueError(f"{target}: expected a ray_remote_args mapping")
    if io == "connector":
        result["ray_remote_args"] = io_remote_args(policy, remote)
        return result
    if remote and {"label_selector", "fallback_strategy"} & remote.keys():
        raise ValueError("CPU I/O requires top-level placement options")
    return io_remote_args(policy, result)


_BATCH_ALIASES = {
    "batch_size": "batch_size",
    "num_cpus": "num_cpus_per_actor",
    "num_gpus": "num_gpus_per_actor",
}
_ELASTIC_SIZE_KEYS = {"min_size", "max_size"}


def serialize_ray_options(
    self: Any, handler: SerializerFunctionWrapHandler
) -> dict[str, Any]:
    """Omit new empty fields from legacy payloads on every supported Pydantic 2."""
    payload: dict[str, Any] = handler(self)
    for name in ("ray_options", "data_context"):
        if not getattr(self, name, None):
            payload.pop(name, None)
    # A serialized fixed size would conflict with an elastic pool on reload.
    if "concurrency" in payload and not _ELASTIC_SIZE_KEYS.isdisjoint(
        self.ray_options.get("actor_pool", {})
    ):
        payload.pop("concurrency", None)
    return payload


def batch_options(policy: Any, pool: Any, **configured: Any) -> dict[str, Any]:
    """Resolve a batch executor's actor resources and constructor separately."""
    sections = scopes(policy.ray_options, "map_batches", "actor_pool")
    # The model already resolved aliases, including conflicts with legacy fields.
    for name, field in _BATCH_ALIASES.items():
        configured[name] = getattr(policy, field)
    actor = sections["actor_pool"]
    elastic = not _ELASTIC_SIZE_KEYS.isdisjoint(actor)
    configured["compute"] = pool(
        **native_options(
            "actor_pool", actor, {} if elastic else {"size": policy.concurrency}
        )
    )
    return native_options(
        "map_batches",
        sections["map_batches"],
        configured,
        owned=(
            "fn",
            "fn_args",
            "fn_kwargs",
            "fn_constructor_args",
            "fn_constructor_kwargs",
            "compute",
            "batch_format",
            "concurrency",
        ),
    )


def worker_resources(
    cpus: float, gpus: float, custom: Mapping[str, float], memory_bytes: int | None
) -> dict[str, float]:
    """Translate a planned worker allocation to Ray scheduling units."""
    resources = {"CPU": cpus, "GPU": gpus, **custom}
    if memory_bytes is not None:
        resources["memory"] = memory_bytes
    return resources


def train_options(
    options: Mapping[str, Any], section: str, **configured: Any
) -> dict[str, Any]:
    """Compose Train V2 objects at their leaves, retaining mandatory worker inputs."""
    native = dict(options.get("train", {}).get(section, {}))
    defaults: dict[str, Any] = {}
    owned: tuple[str, ...] = ()
    if section == "scaling_config":
        defaults["placement_strategy"] = configured.pop("placement_strategy")
    elif section == "trainer":
        owned = (
            "datasets",
            "dataset_config",
            "train_loop_per_worker",
            "train_loop_config",
            "run_config",
            "scaling_config",
            "torch_config",
            "xgboost_config",
        )
    elif section == "run_config":
        owned = ("name", "callbacks", "storage_filesystem")
        for key in ("failure_config", "checkpoint_config"):
            if key not in native:
                continue
            from dataclasses import fields

            from ray.train.v2.api.config import CheckpointConfig, FailureConfig

            cls = FailureConfig if key == "failure_config" else CheckpointConfig
            current = configured.get(key)
            old = (
                {f.name: getattr(current, f.name) for f in fields(current) if f.init}
                if current is not None
                else {}
            )
            child = native.pop(key)
            if not isinstance(child, Mapping):
                raise ValueError(f"train.run_config.{key} requires an object")
            protected: dict[str, Any] = {
                k: old.pop(k) for k in ("max_failures", "num_to_keep") if k in old
            }
            configured[key] = cls(**native_options(key, child, protected, defaults=old))
    return native_options(
        "train." + section, native, configured, defaults=defaults, owned=owned
    )


def job_options(
    options: Mapping[str, Any] | None,
    *,
    legacy_submit: bool = False,
    client_only: bool = False,
) -> dict[str, Any]:
    """Split connection and submission settings before opening a Jobs client."""
    native = freeze_options({} if options is None else options)
    if legacy_submit and "jobs" not in native:
        return {"client": {}, "submit_job": native}
    jobs = scopes(native, "jobs")["jobs"]
    return (
        scopes(jobs, "client") if client_only else scopes(jobs, "client", "submit_job")
    )


def job_client_options(options: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep connection identity and authentication outside portable options."""
    return native_options(
        "jobs.client",
        freeze_options({} if options is None else options),
        owned=("address", "headers", "cookies", "metadata"),
    )


def submission_options(
    options: Mapping[str, Any] | None, **configured: Any
) -> dict[str, Any]:
    """Validate before submission, outside the ambiguous-response retry path."""
    native = dict(freeze_options(options or {}))
    # Click parses CPU and GPU counts as floats, while JSON also accepts integers.
    for key in ("entrypoint_num_cpus", "entrypoint_num_gpus"):
        value, explicit = native.get(key), configured.get(key)
        if (
            type(value) in (int, float)
            and type(explicit) in (int, float)
            and value == explicit
        ):
            native[key] = explicit
    return native_options(
        "jobs.submit_job",
        native,
        {k: v for k, v in configured.items() if v is not None},
        defaults=configured,
        owned=("entrypoint", "runtime_env", "submission_id", "job_id", "metadata"),
    )


def normalize_batch(value: Any) -> Any:
    """Resolve legacy aliases before serialization fills in model defaults."""
    if not isinstance(value, Mapping) or not value.get("ray_options"):
        return value
    result = dict(value)
    sections = scopes(freeze_options(value["ray_options"]), "map_batches", "actor_pool")
    actor = sections["actor_pool"]
    if not _ELASTIC_SIZE_KEYS.isdisjoint(actor) and (
        "size" in actor or "concurrency" in value
    ):
        raise ValueError("An elastic actor pool cannot specify size or concurrency")
    normalized = {}
    for key, fields in (
        ("map_batches", _BATCH_ALIASES),
        ("actor_pool", {"size": "concurrency"}),
    ):
        kwargs = dict(sections[key])
        for name, old in fields.items():
            if name in kwargs:
                if old in value and not _equal(value[old], kwargs[name]):
                    raise ValueError(f"ray_options.{key}.{name} conflicts with {old}")
                result[old] = kwargs.pop(name)
        if kwargs:
            normalized[key] = kwargs
    result["ray_options"] = normalized
    return result


def task_options(plan: Any, role: str, **configured: Any) -> dict[str, Any]:
    """Apply per-role resources without sharing policies across operators."""
    options = plan.ray_options.get("tasks", {}).get(role, {})
    defaults = {}
    if "scheduling_strategy" in configured:
        defaults["scheduling_strategy"] = configured.pop("scheduling_strategy")
    return native_options(
        "tasks." + role,
        options,
        configured,
        defaults=defaults,
        owned=("num_returns", "retry_exceptions", "max_retries"),
    )


def check_tune_budget(options: Mapping[str, Any], explicit: Mapping[str, Any]) -> None:
    """Apply the same bounds to native budgets and reject conflicting aliases."""
    tune = options.get("tune", {})
    if not isinstance(tune, Mapping):
        raise ValueError("ray_options.tune must be an object")
    native = tune.get("tune_config", {})
    if not isinstance(native, Mapping):
        raise ValueError("ray_options.tune.tune_config must be an object")
    for key in ("num_samples", "max_concurrent_trials", "time_budget_s"):
        if key not in native:
            continue
        value = native[key]
        if key == "num_samples" or value is not None:
            if key == "time_budget_s":
                if type(value) not in (int, float) or value <= 0:
                    raise ValueError(
                        "ray_options.tune.tune_config.time_budget_s must be positive"
                    )
            elif type(value) is not int or value < 1:
                raise ValueError(
                    f"ray_options.tune.tune_config.{key} must be a positive integer"
                )
        if key not in explicit:
            continue
        if (
            key == "time_budget_s"
            and type(value) in (int, float)
            and value == explicit[key]
        ):
            continue
        if not _equal(value, explicit[key]):
            raise ValueError(
                f"ray_options.tune.tune_config.{key} conflicts with the trial budget"
            )


def tune_options(
    options: Mapping[str, Any], section: str, **configured: Any
) -> dict[str, Any]:
    """Keep controller settings out of the training run configuration."""
    native = options.get("tune", {}).get(section, {})
    return native_options(
        "tune." + section,
        native,
        configured,
        owned=(
            "trainable",
            "param_space",
            "tune_config",
            "run_config",
            "name",
            "storage_path",
            "metric",
            "mode",
        ),
    )
