"""Worker dependency checks share Core's development-version policy."""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from tributo.algorithms.api import AlgorithmDependencyError
from tributo.algorithms.core.worker import _actual_environment_versions


@pytest.mark.parametrize(
    ("name", "version", "constraint", "accepted"),
    [
        ("tributo", "1.3.0.dev0", ">=1.1", True),
        ("TrIbUtO", "1.3.0.dev0", ">=1.1", True),
        ("tributo", "1.2.0", ">=1.1", True),
        ("tributo", "1.3.0rc1", ">=1.1", False),
        ("tributo", "1.3.0rc1", ">=1.3.0rc1", True),
        ("tributo", "1.0.0", ">=1.1", False),
        ("tributo", "1.3.0.dev0", ">=1.3", False),
        ("tributo", "1.3.0.dev0", "<1.2", False),
        ("tributo", "1.3.0.dev0", "==1.3.0.dev0", True),
        ("tributo", "1.3.0.dev0", ">=1.1,!=1.3.0.dev0", False),
        ("other-library", "1.3.0.dev0", ">=1.1", False),
        ("other-library", "1.3.0.dev0", "==1.3.0.dev0", True),
        ("other-library", "1.3.0rc1", ">=1.1", False),
        ("other-library", "1.3.0rc1", ">=1.3.0rc1", True),
    ],
)
def test_dependency_version_policy(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    version: str,
    constraint: str,
    accepted: bool,
) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda _: version)
    dependencies = (f"{name}{constraint}",)
    if accepted:
        assert (
            _actual_environment_versions(">=3.12,<3.14", dependencies)[name] == version
        )
    else:
        with pytest.raises(AlgorithmDependencyError, match="does not satisfy"):
            _actual_environment_versions(">=3.12,<3.14", dependencies)


def test_missing_dependency_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    with pytest.raises(AlgorithmDependencyError, match="not installed: absent"):
        _actual_environment_versions(">=3.12,<3.14", ("absent>=1",))


def test_inactive_marker_does_not_resolve_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(name: str) -> str:
        raise AssertionError(f"inactive marker resolved {name}")

    monkeypatch.setattr(importlib.metadata, "version", unexpected)
    versions = _actual_environment_versions(
        ">=3.12,<3.14", ('absent>=1; python_version < "0"',)
    )
    assert set(versions) == {"python"}


def test_python_version_constraint_is_not_relaxed() -> None:
    with pytest.raises(AlgorithmDependencyError, match="Worker Python"):
        _actual_environment_versions("<3", ())


def test_public_worker_validation_returns_actual_distribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tributo.algorithms import EnvironmentSpec, validate_worker_environment
    from tributo.util.annotations import get_stability

    def version(name: str) -> str:
        if name == "xgboost-cpu":
            return "3.3.0"
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    environment = EnvironmentSpec(
        environment_id="tests.cpu",
        dependency_alternatives=(("xgboost>=3", "xgboost-cpu>=3"),),
    )
    actual = validate_worker_environment(environment)
    assert actual["xgboost-cpu"] == "3.3.0"
    assert "xgboost" not in actual
    assert get_stability(validate_worker_environment) == "alpha"
    with pytest.raises(TypeError, match="EnvironmentSpec"):
        validate_worker_environment(cast(EnvironmentSpec, None))


def test_public_worker_validation_in_separate_python_process(tmp_path: Path) -> None:
    dist = tmp_path / "tributo_test_cpu-1.2.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: tributo-test-cpu\nVersion: 1.2.0\n"
    )
    program = """
import json
from tributo.algorithms import EnvironmentSpec, validate_worker_environment
env = EnvironmentSpec(
    environment_id='tests.cpu',
    dependency_alternatives=(('tributo-test-cpu>=1', 'tributo-test-gpu>=1'),),
)
print(json.dumps(validate_worker_environment(env)))
"""
    process_env = os.environ.copy()
    process_env["PYTHONPATH"] = os.pathsep.join(
        (str(tmp_path), process_env.get("PYTHONPATH", ""))
    )
    result = subprocess.run(
        [sys.executable, "-c", program],
        env=process_env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout)["tributo-test-cpu"] == "1.2.0"


@pytest.mark.parametrize(
    ("installed", "expected", "error"),
    [
        ({"xgboost": "3.3.0"}, {"xgboost": "3.3.0"}, None),
        ({"xgboost-cpu": "3.3.0"}, {"xgboost-cpu": "3.3.0"}, None),
        ({}, None, "alternative is not installed"),
        ({"xgboost-cpu": "1.0"}, None, "does not satisfy"),
        ({"xgboost": "3.3.0", "xgboost-cpu": "3.3.0"}, None, "conflict"),
    ],
)
def test_dependency_alternatives(
    monkeypatch: pytest.MonkeyPatch,
    installed: dict[str, str],
    expected: dict[str, str] | None,
    error: str | None,
) -> None:
    def version(name: str) -> str:
        if name not in installed:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(importlib.metadata, "version", version)
    alternatives = (("xgboost>=3,<4", "xgboost-cpu>=3,<4"),)
    if error:
        with pytest.raises(AlgorithmDependencyError, match=error):
            _actual_environment_versions(">=3.12,<3.14", (), alternatives)
    else:
        versions = _actual_environment_versions(">=3.12,<3.14", (), alternatives)
        versions.pop("python")
        assert versions == expected


def test_inactive_alternative_group_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(name: str) -> str:
        raise AssertionError(f"inactive alternative resolved {name}")

    monkeypatch.setattr(importlib.metadata, "version", unexpected)
    versions = _actual_environment_versions(
        ">=3.12,<3.14", (), (("a; python_version < '0'", "b; python_version < '0'"),)
    )
    assert set(versions) == {"python"}


def test_inactive_variant_still_conflicts_with_installed_active_variant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "3.3.0")
    with pytest.raises(AlgorithmDependencyError, match="conflict"):
        _actual_environment_versions(
            ">=3.12,<3.14",
            (),
            (("xgboost>=3", "xgboost-cpu>=3; python_version < '0'"),),
        )


@pytest.mark.parametrize(
    ("module_name", "worker_name", "args"),
    [
        ("iterative_optimization", "_compute_update", (None, None, "digest", 0, 0, ())),
        ("parallel_ensemble", "_fit_units", (None, (), 0, ())),
        ("joblib_estimator", "_fit_estimator", ()),
    ],
)
def test_decomposition_workers_check_alternatives_before_loading_algorithm(
    monkeypatch: pytest.MonkeyPatch, module_name: str, worker_name: str, args: tuple
) -> None:
    from importlib import import_module

    module = import_module(f"tributo.integrations.algorithm_runtimes.{module_name}")
    plan = SimpleNamespace(
        environment=SimpleNamespace(dependency_alternatives=(("a", "b"),))
    )

    def fail(_plan: object) -> None:
        raise AlgorithmDependencyError("dependency preflight failed")

    monkeypatch.setattr(module, "actual_versions", fail)
    worker = getattr(module, worker_name)
    with pytest.raises(AlgorithmDependencyError, match="preflight failed"):
        if module_name == "joblib_estimator":
            worker._function(SimpleNamespace(plan=plan))
        else:
            worker._function(plan, *args)


@pytest.mark.parametrize(
    ("module_name", "runtime_name"),
    [
        ("collective", "RayTrainCollectiveRuntime"),
        ("framework_native", "FrameworkNativeRuntime"),
        ("ray_train_torch", "RayTrainTorchRuntime"),
    ],
)
def test_runtime_checks_alternatives_before_loading_or_training(
    monkeypatch: pytest.MonkeyPatch, module_name: str, runtime_name: str
) -> None:
    from importlib import import_module

    module = import_module(f"tributo.integrations.algorithm_runtimes.{module_name}")
    if hasattr(module, "ray"):
        monkeypatch.setattr(module.ray, "is_initialized", lambda: True)

    def fail(*args: object) -> None:
        raise AlgorithmDependencyError("dependency preflight failed")

    monkeypatch.setattr(module, "_actual_environment_versions", fail)
    environment = SimpleNamespace(
        environment_id="test.worker.v1",
        python=">=3.12",
        dependencies=(),
        dependency_alternatives=(("a", "b"),),
    )
    envelope = SimpleNamespace(
        cancelled=False, plan=SimpleNamespace(environment=environment)
    )
    with pytest.raises(AlgorithmDependencyError, match="preflight failed"):
        getattr(module, runtime_name)().execute(envelope)
