"""Small shared primitives for data extension discovery."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from typing import Any, TypeVar

_T = TypeVar("_T")


def descriptor_values(
    value: Any, descriptor_type: type[_T], label: str, *, call_instances: bool = False
) -> tuple[_T, ...]:
    """Normalize the existing single-or-iterable descriptor entry-point shape."""
    loaded = (
        value()
        if callable(value)
        and (call_instances or not isinstance(value, descriptor_type))
        else value
    )
    if isinstance(loaded, descriptor_type):
        return (loaded,)
    if isinstance(loaded, (str, bytes)) or not isinstance(loaded, Iterable):
        raise TypeError(f"{label} entry point must export descriptors")
    descriptors = tuple(loaded)
    if not descriptors or any(
        not isinstance(item, descriptor_type) for item in descriptors
    ):
        raise TypeError(
            f"{label} entry point must export {descriptor_type.__name__} values"
        )
    return descriptors


def discover_values(
    entries: Iterable[Any],
    parse: Callable[[Any], Iterable[_T]],
    logger: logging.Logger,
    warning: str,
) -> tuple[_T, ...]:
    """Load entry points in name order without exposing native error text."""
    discovered: list[_T] = []
    for entry in sorted(entries, key=lambda item: item.name):
        failure_type: str | None = None
        try:
            discovered.extend(parse(entry.load()))
        except Exception as exc:
            failure_type = type(exc).__name__
        if failure_type is not None:
            logger.warning(warning, entry.name, failure_type)
    return tuple(discovered)
