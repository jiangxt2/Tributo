"""Tests for Ray runtime environment construction."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from tributo._common import runtime_env as runtime_env_module
from tributo._common.runtime_env import DEFAULT_EXCLUDES, build_runtime_env
from tributo.algorithms.api.artifacts import AlgorithmArtifact


def test_runtime_env_does_not_inject_python_package_paths_by_default() -> None:
    runtime_env = build_runtime_env()

    assert "env_vars" not in runtime_env


def test_installed_tributo_does_not_upload_the_submitters_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "application"\n', encoding="utf-8"
    )
    installed = tmp_path / ".venv/lib/python3.12/site-packages/tributo"
    monkeypatch.setattr(
        runtime_env_module, "__file__", str(installed / "_common/runtime_env.py")
    )
    monkeypatch.chdir(tmp_path)

    runtime_env = build_runtime_env(env_vars={"APP_MODE": "production"})

    assert "working_dir" not in runtime_env
    assert "py_modules" not in runtime_env
    assert runtime_env["env_vars"]["APP_MODE"] == "production"


def test_working_dir_can_be_supplied_without_tributo_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runtime_env_module, "_source_checkout_root", lambda: None)
    app_dir = tmp_path / "application"
    app_dir.mkdir()

    runtime_env = build_runtime_env(working_dir=app_dir, extra_excludes=["private/"])

    assert runtime_env["working_dir"] == str(app_dir)
    assert runtime_env["excludes"] == ["private/"]
    assert "py_modules" not in runtime_env


def test_working_dir_and_tributo_source_can_be_selected_independently(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    package = source / "src" / "tributo"
    package.mkdir(parents=True)
    app_dir = tmp_path / "application"
    app_dir.mkdir()

    runtime_env = build_runtime_env(project_root=source, working_dir=app_dir)

    assert runtime_env["working_dir"] == str(app_dir)
    assert runtime_env["py_modules"] == [str(package)]


def test_invalid_explicit_project_root_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "tributo").touch()

    with pytest.raises(FileNotFoundError, match="Package directory not found"):
        build_runtime_env(project_root=tmp_path)


def test_runtime_env_preserves_explicit_cluster_pythonpath() -> None:
    runtime_env = build_runtime_env(
        env_vars={"PYTHONPATH": "/opt/cluster/packages"},
    )

    assert runtime_env["env_vars"]["PYTHONPATH"] == "/opt/cluster/packages"


def test_runtime_env_appends_only_explicit_cluster_pythonpath_once() -> None:
    runtime_env = build_runtime_env(
        env_vars={"PYTHONPATH": "/opt/cluster/packages:/opt/shared"},
        pythonpath="/opt/shared:/opt/application",
    )

    assert runtime_env["env_vars"]["PYTHONPATH"] == (
        "/opt/cluster/packages:/opt/shared:/opt/application"
    )


def test_runtime_env_debug_log_never_exposes_environment_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    profile_payload = "opaque-profile-payload"
    extension_module = "/deployment/private-extension-module"
    runtime_package = "private-extension-package==9.9.9"

    with caplog.at_level(logging.DEBUG, logger="tributo._common.runtime_env"):
        runtime_env = build_runtime_env(
            env_vars={"TRIBUTO_STORAGE_PROFILE_MODEL": profile_payload},
            extra_py_modules=[extension_module],
            runtime_pip_packages=[runtime_package],
        )

    assert runtime_env["env_vars"]["TRIBUTO_STORAGE_PROFILE_MODEL"] == profile_payload
    assert runtime_env["py_modules"][-1] == extension_module
    assert runtime_env["pip"] == [runtime_package]
    assert "PYTHONPATH" not in runtime_env["env_vars"]
    assert profile_payload not in caplog.text
    assert extension_module not in caplog.text
    assert runtime_package not in caplog.text
    assert "TRIBUTO_STORAGE_PROFILE_MODEL" not in caplog.text
    assert "env_var_count=1" in caplog.text


def test_default_runtime_env_does_not_add_extension_dependencies(tmp_path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname='test'\n", encoding="utf-8"
    )
    (tmp_path / "tributo").mkdir()
    runtime_env = build_runtime_env(project_root=tmp_path)
    assert runtime_env == {
        "working_dir": str(tmp_path),
        "excludes": DEFAULT_EXCLUDES,
        "py_modules": [str(tmp_path / "tributo")],
    }


def test_runtime_env_appends_explicit_extension_modules_in_order(tmp_path) -> None:
    (tmp_path / "tributo").mkdir()
    first_extension = tmp_path / "extensions" / "driver.whl"
    second_extension = "s3://deployment-artifacts/shared-runtime.zip"

    runtime_env = build_runtime_env(
        project_root=tmp_path,
        extra_py_modules=[first_extension, second_extension],
    )

    assert runtime_env["py_modules"] == [
        str(tmp_path / "tributo"),
        str(first_extension),
        second_extension,
    ]


def test_runtime_env_adds_only_explicit_nonempty_pip_packages(tmp_path) -> None:
    (tmp_path / "tributo").mkdir()
    packages = ["driver-runtime==1.2.3", "/artifacts/support.whl"]

    runtime_env = build_runtime_env(
        project_root=tmp_path,
        runtime_pip_packages=packages,
    )

    assert runtime_env["pip"] == packages
    assert runtime_env["pip"] is not packages


@pytest.mark.parametrize("runtime_pip_packages", [None, []])
def test_runtime_env_omits_empty_pip_configuration(
    tmp_path: Path,
    runtime_pip_packages: list[str] | None,
) -> None:
    (tmp_path / "tributo").mkdir()

    runtime_env = build_runtime_env(
        project_root=tmp_path,
        runtime_pip_packages=runtime_pip_packages,
    )

    assert "pip" not in runtime_env


def test_runtime_env_rejects_competing_pip_owners(tmp_path) -> None:
    artifact = AlgorithmArtifact(source=str(tmp_path / "algorithm.whl"))

    with pytest.raises(
        ValueError,
        match="runtime_pip_packages cannot be combined with algorithm_artifact",
    ):
        build_runtime_env(
            project_root=tmp_path,
            runtime_pip_packages=["driver-runtime==1.2.3"],
            algorithm_artifact=artifact,
        )


def test_runtime_env_does_not_discover_host_python_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "tributo").mkdir()
    host_site_packages = tmp_path / "host" / "site-packages"
    monkeypatch.syspath_prepend(str(host_site_packages))

    runtime_env = build_runtime_env(project_root=tmp_path)

    assert str(host_site_packages) not in runtime_env["py_modules"]
    assert "pip" not in runtime_env
