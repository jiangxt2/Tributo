"""Lazy discovery for third-party ingestion Binding descriptors."""

from __future__ import annotations

import importlib.metadata
import logging
from typing import Any

from tributo.data._entrypoints import descriptor_values, discover_values
from tributo.data.engine_binding import BindingDescriptor, EngineBindings
from tributo.util.annotations import DeveloperAPI

_ENTRY_POINT_GROUP = "tributo.ingestion_bindings"

logger = logging.getLogger(__name__)


def _as_descriptors(value: Any) -> tuple[BindingDescriptor, ...]:
    return descriptor_values(value, BindingDescriptor, "Binding", call_instances=True)


@DeveloperAPI
def discover_binding_descriptors() -> tuple[BindingDescriptor, ...]:
    """Load valid descriptors deterministically without exposing native errors."""
    return discover_values(
        importlib.metadata.entry_points(group=_ENTRY_POINT_GROUP),
        _as_descriptors,
        logger,
        "Skipping ingestion Binding entry point %r after %s",
    )


@DeveloperAPI
def register_discovered_bindings(bindings: EngineBindings) -> None:
    """Register discovered descriptors without replacing an existing Binding."""
    for descriptor in discover_binding_descriptors():
        failure_type: str | None = None
        try:
            bindings.register(descriptor)
        except Exception as exc:
            failure_type = type(exc).__name__
        if failure_type is not None:
            logger.warning(
                "Skipping ingestion Binding %r after %s",
                descriptor.key.binding_id,
                failure_type,
            )


__all__ = ["discover_binding_descriptors", "register_discovered_bindings"]
