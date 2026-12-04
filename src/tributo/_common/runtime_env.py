"""Ray runtime environment builder.

Ships application code through Ray-managed ``working_dir`` and ``py_modules``.
Python package dependencies remain owned by the cluster image, trusted runtime
configuration, or an explicit algorithm artifact instead of being merged from
unrelated environments.
"""

from __future__ import annotations

import logging
import os
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tributo._common.logging_policy import forward_logging_env
from tributo._common.reporting.config import KNOWN_ENV
from tributo.util.annotations import DeveloperAPI

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from tributo.algorithms.api.artifacts import (
        AlgorithmArtifact,
        ImageProfile,
    )


# Directories and files excluded by default from working_dir archive
DEFAULT_EXCLUDES = [
    "**/.git",
    "**/.venv",
    "**/.idea",
    "**/__pycache__",
    "**/*.pyc",
    "**/uv.lock",
    "**/.pytest_cache",
    "**/.ruff_cache",
    "docs/**",
    "**/*.md",
    "!README.md",
    ".gitignore",
]


@DeveloperAPI
def find_project_root(start: Path | None = None) -> Path:
    """Walk up the directory tree to find the project root (anchored by pyproject.toml).

    Args:
        start: Starting path, defaults to the current file's directory.

    Returns:
        The directory containing ``pyproject.toml``.

    Raises:
        FileNotFoundError: No ``pyproject.toml`` found in any parent directory.
    """
    if start is None:
        start = Path(__file__).resolve()
    for parent in start.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise FileNotFoundError("pyproject.toml not found in any parent directory")


def _source_checkout_root() -> Path | None:
    package_dir = Path(__file__).resolve().parents[1]
    parent = package_dir.parent
    root = parent.parent if parent.name == "src" else parent
    try:
        with (root / "pyproject.toml").open("rb") as project_file:
            project = tomllib.load(project_file).get("project", {})
    except (FileNotFoundError, tomllib.TOMLDecodeError):
        return None
    if isinstance(project, dict) and project.get("name") == "tributo":
        return root
    return None


@DeveloperAPI
def build_runtime_env(
    *,
    project_root: Path | None = None,
    working_dir: str | Path | None = None,
    package_name: str = "tributo",
    extra_excludes: list[str] | None = None,
    extra_py_modules: list[str | Path] | None = None,
    runtime_pip_packages: list[str] | None = None,
    env_vars: dict[str, str] | None = None,
    pythonpath: str | None = None,
    algorithm_artifact: AlgorithmArtifact | None = None,
    image_profile: ImageProfile | None = None,
    declared_dependencies: tuple[str, ...] = (),
    dependency_alternatives: tuple[tuple[str, ...], ...] = (),
) -> dict[str, Any]:
    """Build a runtime_env dict suitable for the Ray Jobs API.

    Use the Tributo installation already on the cluster unless the submitter
    runs from a Tributo source checkout or explicitly selects a source root.
    A source checkout adds the package to ``py_modules`` and supplies the
    default ``working_dir`` for repository entrypoints.

    Package dependencies must be installed in the cluster image, supplied by
    trusted deployment configuration, or distributed through an explicit,
    preflighted algorithm artifact. Extension inputs must not be derived from
    an untrusted task payload. Core copies them without scanning the submitting
    process or resolving dependencies. When ``algorithm_artifact`` is present,
    the builder validates the Wheel or Bundle against ``image_profile`` and
    owns the artifact-related ``working_dir``, ``py_modules``, ``pip``, and
    ``excludes`` fields.

    Args:
        project_root: Optional Tributo source root to upload. When omitted,
            uses a source checkout only if Tributo was imported directly from it.
        working_dir: Optional Ray working directory for application files. Accepts
            a local path or archive URI. An offline Bundle owns this field.
        package_name: Package name to upload for priority override, defaults to
            ``tributo``.
        extra_excludes: Additional directories/files to exclude (glob patterns).
        extra_py_modules: Trusted extension modules appended after the Tributo
            Core package in caller-provided order. Paths are converted to
            strings. Do not populate this from a broker task payload.
        runtime_pip_packages: Trusted extension requirements copied to Ray's
            ``pip`` runtime environment. Core does not resolve them. This must
            not be combined with ``algorithm_artifact``.
        env_vars: Additional environment variables.
        pythonpath: Optional cluster-visible ``PYTHONPATH`` to append to an
            explicitly supplied value. ``None`` leaves ``PYTHONPATH`` untouched.
            Do not pass paths derived from the submitting host.
        algorithm_artifact: Optional user Wheel or offline Wheelhouse Bundle.
            Image mode requires a code-only Wheel; offline mode requires a
            complete local or attested remote Bundle.
        image_profile: Immutable image compatibility record required when an
            algorithm artifact is supplied.
        declared_dependencies: Additional PEP 508 constraints checked against
            the selected image or offline Wheelhouse.
        dependency_alternatives: Groups of alternative distribution constraints
            checked against the selected image or offline requirements.

    Returns:
        A dict that can be passed directly to
        ``JobSubmissionClient.submit_job(runtime_env=...)``.

    Raises:
        ValueError: The caller and an algorithm artifact both configure the same
            runtime field.
        FileNotFoundError: A selected source root lacks the requested package.

    Example:
        >>> from tributo._common.runtime_env import build_runtime_env
        >>> runtime_env = build_runtime_env()
        >>> client.submit_job(
        ...     entrypoint="python train.py",
        ...     runtime_env=runtime_env,
        ... )
    """
    if runtime_pip_packages and algorithm_artifact is not None:
        raise ValueError(
            "runtime_pip_packages cannot be combined with algorithm_artifact"
        )

    root = project_root if project_root is not None else _source_checkout_root()
    py_modules: list[str] = []
    if root is not None:
        src_pkg = root / "src" / package_name
        if not src_pkg.is_dir():
            src_pkg = root / package_name
        if not src_pkg.is_dir():
            raise FileNotFoundError(
                f"Package directory not found: tried {root / 'src' / package_name} "
                f"and {root / package_name}"
            )
        py_modules.append(str(src_pkg))
    py_modules.extend(str(module) for module in extra_py_modules or ())

    merged_env_vars: dict[str, str] = {}
    if env_vars:
        merged_env_vars.update(env_vars)

    if pythonpath is not None:
        existing_paths = merged_env_vars.get("PYTHONPATH", "").split(":")
        requested_paths = pythonpath.split(":")
        paths = list(
            dict.fromkeys(path for path in (*existing_paths, *requested_paths) if path)
        )
        if paths:
            merged_env_vars["PYTHONPATH"] = ":".join(paths)

    runtime_env: dict[str, Any] = {}
    if working_dir is not None:
        runtime_env["working_dir"] = str(working_dir)
    elif root is not None:
        runtime_env["working_dir"] = str(root)
        runtime_env["excludes"] = list(DEFAULT_EXCLUDES)
    if extra_excludes:
        runtime_env.setdefault("excludes", []).extend(extra_excludes)
    if py_modules:
        runtime_env["py_modules"] = py_modules
    if merged_env_vars:
        runtime_env["env_vars"] = merged_env_vars
    if runtime_pip_packages:
        runtime_env["pip"] = list(runtime_pip_packages)

    if algorithm_artifact is None and (
        image_profile is not None or declared_dependencies or dependency_alternatives
    ):
        raise ValueError(
            "image_profile and dependency constraints require algorithm_artifact"
        )

    if algorithm_artifact is not None:
        if image_profile is None:
            raise ValueError(
                "image_profile is required when algorithm_artifact is configured"
            )
        from tributo._common.algorithm_distribution import (
            algorithm_runtime_env_patch,
            prepare_algorithm_distribution,
        )

        prepared = prepare_algorithm_distribution(
            algorithm_artifact,
            image_profile,
            declared_dependencies=declared_dependencies,
            dependency_alternatives=dependency_alternatives,
        )
        artifact_patch = algorithm_runtime_env_patch(
            prepared,
            existing_env_vars=merged_env_vars,
        )
        if "working_dir" in artifact_patch:
            if working_dir is not None:
                raise ValueError(
                    "working_dir cannot be combined with an offline Bundle"
                )
            runtime_env["working_dir"] = artifact_patch["working_dir"]
        if "excludes" in artifact_patch:
            runtime_env["excludes"] = artifact_patch["excludes"]
        if "py_modules" in artifact_patch:
            runtime_env["py_modules"] = [
                *runtime_env.get("py_modules", []),
                *artifact_patch["py_modules"],
            ]
        if "pip" in artifact_patch:
            runtime_env["pip"] = artifact_patch["pip"]
        merged_env_vars = artifact_patch["env_vars"]
        runtime_env["env_vars"] = merged_env_vars

    merged_env_vars = forward_logging_env(merged_env_vars)
    # Forward configuration for direct SDK submitters too; install setup hooks
    # only after logging composition, at the submission/driver boundary.
    for key in KNOWN_ENV:
        if key not in merged_env_vars and key in os.environ:
            merged_env_vars[key] = os.environ[key]
    if merged_env_vars:
        runtime_env["env_vars"] = merged_env_vars
    logger.debug(
        "Built runtime_env: py_module_count=%d, has_pip=%s, env_var_count=%d",
        len(runtime_env.get("py_modules", [])),
        "pip" in runtime_env,
        len(merged_env_vars),
    )
    return runtime_env
