"""Algorithm Catalog projection over the portable execution Registry."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass

from packaging.utils import canonicalize_name

from tributo.algorithms.api import (
    AlgorithmOperation,
    AlgorithmRegistration,
    AlgorithmResolutionError,
    AlgorithmSupportEvidence,
    AlgorithmSupportEvidenceRegistry,
    DistributedAlgorithmDescriptor,
)
from tributo.algorithms.core import AlgorithmRegistrationRegistry
from tributo.exceptions import JobConfigurationError
from tributo.exporting.models import PluginLoadDiagnostic
from tributo.training.algorithm_spec import AlgorithmSpec
from tributo.util.annotations import DeveloperAPI


@DeveloperAPI
@dataclass(frozen=True)
class AlgorithmRegistryEntry:
    """One immutable Catalog projection from the execution Registry."""

    name: str
    spec: AlgorithmSpec | None
    registrations: tuple[AlgorithmRegistration, ...]
    stability: str
    available: bool
    compatibility_only: bool
    tested: bool
    supported: bool
    validated_execution_profiles: tuple[str, ...]
    native_migration_complete: bool
    limitations: tuple[str, ...]


class TrainingAlgorithmRegistry:
    """Discover portable descriptors and project them to the Catalog."""

    def __init__(
        self,
        *,
        support_evidence: AlgorithmSupportEvidenceRegistry | None = None,
        installed_wheel_digests: Mapping[str, str] | None = None,
    ) -> None:
        self._execution_registry = AlgorithmRegistrationRegistry()
        self._distributed_descriptors: dict[str, DistributedAlgorithmDescriptor] = {}
        self._diagnostics: tuple[PluginLoadDiagnostic, ...] = ()
        self._support_evidence = (
            support_evidence
            if support_evidence is not None
            else AlgorithmSupportEvidenceRegistry()
        )
        self._installed_wheel_digests = {
            canonicalize_name(name): digest
            for name, digest in (installed_wheel_digests or {}).items()
        }
        self._bootstrapped = False
        self._lock = threading.Lock()

    def _ensure_bootstrapped(self) -> None:
        if self._bootstrapped:
            return
        with self._lock:
            if self._bootstrapped:
                return
            from tributo.plugin import discover_algorithm_descriptors

            diagnostics: list[PluginLoadDiagnostic] = []
            discovered = discover_algorithm_descriptors(diagnostics=diagnostics)
            descriptors: dict[str, DistributedAlgorithmDescriptor] = {}
            for descriptor in discovered:
                key = descriptor.registration.implementation.implementation_id
                existing = descriptors.get(key)
                if existing is not None and existing != descriptor:
                    raise AlgorithmResolutionError(
                        f"distributed implementation {key!r} has conflicting descriptors"
                    )
                descriptors[key] = descriptor
            self._execution_registry.register_many(
                tuple(
                    descriptor.registration
                    for descriptor in sorted(
                        descriptors.values(),
                        key=lambda item: (
                            item.name,
                            item.registration.implementation.implementation_id,
                        ),
                    )
                )
            )
            self._distributed_descriptors = descriptors
            self._diagnostics = tuple(diagnostics)
            self._bootstrapped = True

    def get(self, key: str) -> AlgorithmSpec:
        """Return the registered portable algorithm fact."""
        snapshot = self.snapshot()
        try:
            return snapshot[key]
        except KeyError as exc:
            raise JobConfigurationError(
                f"Unknown algorithm: {key!r}. Available: {sorted(snapshot)}"
            ) from exc

    def list(self) -> list[str]:
        """Return portable algorithm names."""
        return list(self.snapshot())

    def contains(self, key: str) -> bool:
        return key in self.snapshot()

    def snapshot(self) -> dict[str, AlgorithmSpec]:
        self._ensure_bootstrapped()
        return self._execution_registry.spec_snapshot()

    def record_snapshot(self) -> tuple[AlgorithmRegistryEntry, ...]:
        """Return support-aware records without loading algorithm code."""
        self._ensure_bootstrapped()
        registrations_by_name: dict[str, list[AlgorithmRegistration]] = {}
        for registration in self._execution_registry.snapshot():
            registrations_by_name.setdefault(registration.spec.name, []).append(
                registration
            )
        with self._lock:
            distributed = tuple(self._distributed_descriptors.values())
        grouped: dict[str, list[DistributedAlgorithmDescriptor]] = {}
        for descriptor in distributed:
            grouped.setdefault(descriptor.name, []).append(descriptor)
        entries: list[AlgorithmRegistryEntry] = []
        for name, descriptors in sorted(grouped.items()):
            first = descriptors[0]
            evidence: tuple[AlgorithmSupportEvidence, ...] = tuple(
                item
                for descriptor in descriptors
                for item in self._support_evidence.resolve(
                    descriptor,
                    wheel_sha256=self._installed_wheel_digests.get(
                        canonicalize_name(descriptor.package_name)
                    ),
                )
            )
            core_supported = tuple(
                descriptor
                for descriptor in descriptors
                if descriptor.package_name == "tributo"
                and descriptor.registration.implementation.implementation_id.startswith(
                    "tributo.official."
                )
                and descriptor.tested
                and descriptor.supported
            )
            validated_profiles = {item.execution_profile.value for item in evidence} | {
                profile.value
                for descriptor in core_supported
                for profile in descriptor.validated_execution_profiles
            }
            entries.append(
                AlgorithmRegistryEntry(
                    name=name,
                    spec=first.registration.spec,
                    registrations=tuple(registrations_by_name.get(name, ())),
                    stability=first.stability,
                    available=True,
                    compatibility_only=False,
                    tested=bool(evidence) or bool(core_supported),
                    supported=bool(evidence) or bool(core_supported),
                    validated_execution_profiles=tuple(sorted(validated_profiles)),
                    native_migration_complete=True,
                    limitations=first.limitations,
                )
            )
        return tuple(entries)

    def execution_registry(self) -> AlgorithmRegistrationRegistry:
        self._ensure_bootstrapped()
        return self._execution_registry

    def distributed_descriptor(
        self,
        algorithm: str,
        operation: AlgorithmOperation,
        implementation_id: str | None,
    ) -> DistributedAlgorithmDescriptor:
        """Resolve the descriptor for an executable portable registration."""
        self._ensure_bootstrapped()
        registration = self._execution_registry.resolve(
            algorithm=algorithm,
            operation=operation,
            implementation_id=implementation_id,
        )
        descriptor = self._distributed_descriptors.get(
            registration.implementation.implementation_id
        )
        if descriptor is None or descriptor.registration != registration:
            raise JobConfigurationError(
                f"Algorithm {algorithm!r} has no portable descriptor"
            )
        return descriptor

    def diagnostics(self) -> tuple[PluginLoadDiagnostic, ...]:
        self._ensure_bootstrapped()
        return self._diagnostics


_registry = TrainingAlgorithmRegistry()


@DeveloperAPI
def get_execution_registry() -> AlgorithmRegistrationRegistry:
    """Return the portable execution Registry."""
    return _registry.execution_registry()


__all__ = ["get_execution_registry"]
