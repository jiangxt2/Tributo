"""Shared Worker dependency and reference loading utilities."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name

from tributo._common.version_compatibility import tributo_version_matches
from tributo.algorithms.api import (
    AlgorithmDependencyError,
    EnvironmentSpec,
    QualifiedReference,
)
from tributo.algorithms.spi import (
    PreparedInput,
)
from tributo.util.annotations import PublicAPI

ExecutableFactory = Callable[..., object]
WorkerInputFactory = Callable[[object], PreparedInput]


@PublicAPI(stability="alpha")
def validate_worker_environment(environment: EnvironmentSpec) -> dict[str, str]:
    """Validate the current worker and return its installed distribution versions.

    Call this inside each framework-owned training worker, before accessing
    training data. The returned mapping identifies the actual distributions;
    calling it on the driver does not validate remote workers.
    """
    if not isinstance(environment, EnvironmentSpec):
        raise TypeError("environment must be an EnvironmentSpec")
    return _actual_environment_versions(
        environment.python,
        environment.dependencies,
        environment.dependency_alternatives,
    )


def _load_reference(reference: QualifiedReference) -> object:
    """Load one qualified reference. This function is called only on a Worker."""
    try:
        value: object = importlib.import_module(reference.module)
        for segment in reference.qualname.split("."):
            value = getattr(value, segment)
        return value
    except Exception as exc:
        raise AlgorithmDependencyError(
            f"cannot load Worker reference {reference}"
        ) from exc


def _actual_environment_versions(
    python_constraint: str,
    dependencies: tuple[str, ...],
    dependency_alternatives: tuple[tuple[str, ...], ...] = (),
) -> dict[str, str]:
    """Validate Worker dependencies and return their actual versions."""
    python_version = ".".join(str(part) for part in sys.version_info[:3])
    if python_version not in SpecifierSet(python_constraint):
        raise AlgorithmDependencyError(
            f"Worker Python {python_version} does not satisfy {python_constraint}"
        )
    versions = {"python": python_version}

    def validate(requirement: Requirement, actual: str) -> None:
        compatible = (
            tributo_version_matches(actual, str(requirement.specifier))
            if canonicalize_name(requirement.name) == "tributo"
            else requirement.specifier.contains(
                actual, prereleases=bool(requirement.specifier.prereleases)
            )
        )
        if requirement.specifier and not compatible:
            raise AlgorithmDependencyError(
                f"Worker dependency {requirement.name}=={actual} does not satisfy "
                f"{requirement.specifier}"
            )
        versions[requirement.name] = actual

    for raw_requirement in dependencies:
        requirement = Requirement(raw_requirement)
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        try:
            actual = importlib.metadata.version(requirement.name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise AlgorithmDependencyError(
                f"Worker dependency is not installed: {requirement.name}"
            ) from exc
        validate(requirement, actual)

    for group in dependency_alternatives:
        requirements = [Requirement(raw) for raw in group]
        active = [r for r in requirements if r.marker is None or r.marker.evaluate()]
        if not active:
            continue
        installed: list[tuple[Requirement, str]] = []
        for requirement in requirements:
            try:
                installed.append(
                    (requirement, importlib.metadata.version(requirement.name))
                )
            except importlib.metadata.PackageNotFoundError:
                continue
        names = ", ".join(r.name for r in active)
        if len(installed) > 1:
            raise AlgorithmDependencyError(
                "Worker dependency alternatives conflict: "
                + ", ".join(r.name for r, _ in installed)
            )
        if not installed or installed[0][0] not in active:
            raise AlgorithmDependencyError(
                f"Worker dependency alternative is not installed: {names}"
            )
        validate(*installed[0])
    return versions


def _validate_module_digest(
    reference: QualifiedReference,
    expected_digest: str | None,
) -> None:
    """Validate an optional source-file digest before importing user code."""
    if expected_digest is None:
        return
    try:
        spec = importlib.util.find_spec(reference.module)
    except (AttributeError, ImportError, ModuleNotFoundError, ValueError) as exc:
        raise AlgorithmDependencyError(
            f"cannot locate module for code digest: {reference.module!r}"
        ) from exc
    module_file = spec.origin if spec is not None else None
    if not isinstance(module_file, str) or module_file in {"built-in", "frozen"}:
        raise AlgorithmDependencyError(
            f"cannot verify code digest for module {reference.module!r}"
        )
    try:
        actual_digest = hashlib.sha256(Path(module_file).read_bytes()).hexdigest()
    except OSError as exc:
        raise AlgorithmDependencyError(
            f"cannot read module for code digest: {reference.module!r}"
        ) from exc
    if actual_digest != expected_digest:
        raise AlgorithmDependencyError(
            f"code digest mismatch for module {reference.module!r}"
        )
