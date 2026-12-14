"""Per-request placement for external data and artifact I/O."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator

from tributo._common.immutable import FrozenDict
from tributo.util.annotations import PublicAPI

_T = TypeVar("_T")
_CPU_IO_START_TIMEOUT_SECONDS = 120


@PublicAPI(stability="alpha")
class CpuIOConfig(BaseModel):
    """Select the CPU node pool that can access external storage."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    label_selector: dict[str, str] = Field(min_length=1)

    @field_validator("label_selector")
    @classmethod
    def validate_selector(cls, value: dict[str, str]) -> dict[str, str]:
        """Require exact, nonempty node labels so local checks match Ray."""
        if any(
            not key.strip() or not label.strip() or label.startswith(("!", "in("))
            for key, label in value.items()
        ):
            raise ValueError("CPU I/O requires nonempty, exact node label matches")
        return FrozenDict(value)


_ACTIVE: ContextVar[CpuIOConfig | None] = ContextVar("tributo_cpu_io", default=None)


def current_cpu_io() -> CpuIOConfig | None:
    """Return the policy active in this request."""
    return _ACTIVE.get()


@contextmanager
@PublicAPI(stability="alpha")
def cpu_io_scope(policy: CpuIOConfig | None) -> Iterator[None]:
    """Apply the I/O policy to this request, including nested gateway calls."""
    token = _ACTIVE.set(policy)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def _matches_node(policy: CpuIOConfig) -> bool:
    import ray

    if not ray.is_initialized():
        raise ValueError("CPU I/O requires an initialized Ray cluster")
    labels = ray.get_runtime_context().get_node_labels()
    return all(labels.get(key) == value for key, value in policy.label_selector.items())


def _run_io_on_cpu(
    policy: CpuIOConfig,
    operation: Callable[..., _T],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Iterator[_T | None]:
    if not _matches_node(policy):
        raise ValueError("Ray scheduled the I/O operation outside the CPU node pool")
    with cpu_io_scope(policy):
        yield None  # Signal that the task started on a matching node.
        yield operation(*args, **kwargs)


def cpu_io_call(
    policy: CpuIOConfig | None,
    operation: Callable[..., _T],
    *args: Any,
    **kwargs: Any,
) -> _T:
    """Run synchronous external I/O on a matching node using a Ray task."""
    if policy is None or _matches_node(policy):
        return operation(*args, **kwargs)
    return cpu_io_task(policy, operation, *args, **kwargs)


def cpu_io_task(
    policy: CpuIOConfig,
    operation: Callable[..., _T],
    *args: Any,
    **kwargs: Any,
) -> _T:
    """Run an operation in a CPU task with a deadline for placement."""

    import ray

    task: Any = ray.remote(num_cpus=0, max_retries=0)(_run_io_on_cpu)
    results = task.options(label_selector=dict(policy.label_selector)).remote(
        policy, operation, args, kwargs
    )
    ready, _ = ray.wait([results], timeout=_CPU_IO_START_TIMEOUT_SECONDS)
    if not ready:
        ray.cancel(results)
        raise TimeoutError(
            f"CPU I/O task did not start within {_CPU_IO_START_TIMEOUT_SECONDS}s "
            f"on nodes matching {policy.label_selector!r}"
        )
    ray.get(next(results))
    return cast(_T, ray.get(next(results)))


def io_read_options() -> dict[str, Any]:
    """Return named Ray Data options for one read operator."""
    policy = current_cpu_io()
    return {"label_selector": dict(policy.label_selector)} if policy else {}


def io_connector_options(existing: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return connector options for one operation accepting ray_remote_args."""
    policy = current_cpu_io()
    return {"ray_remote_args": io_remote_args(policy, existing)} if policy else {}


def io_remote_args(
    policy: CpuIOConfig, existing: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Add a non-relaxable CPU label selector to one I/O operator."""
    args = dict(existing or {})
    labels = dict(args.get("label_selector") or {})
    for name, value in policy.label_selector.items():
        if name in labels and labels[name] != value:
            raise ValueError("I/O task placement conflicts with the CPU node selector")
        labels[name] = value
    if args.get("fallback_strategy"):
        raise ValueError("CPU I/O tasks cannot fall back to other node selectors")
    args["label_selector"] = labels
    return args
