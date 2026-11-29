"""Tests for the Ray Serve LLM entry point."""

from __future__ import annotations

import sys
import traceback
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from click.testing import CliRunner
from ray.serve.schema import ApplicationStatus

from tributo import serving
from tributo.cli import main
from tributo.serving import llm_runner


@pytest.fixture
def linux_platform(monkeypatch):
    monkeypatch.setattr(llm_runner, "_platform", "linux")


def test_legacy_llm_entry_points_are_removed():
    for name in (
        "LLMStreamingService",
        "start_streaming_serving",
        "stop_streaming_serving",
        "get_streaming_serving_status",
    ):
        assert not hasattr(serving, name)
    result = CliRunner().invoke(main, ["serve", "streaming", "--help"])
    assert result.exit_code != 0
    assert "No such command 'streaming'" in result.output


@pytest.fixture
def llm_deployment(monkeypatch, linux_platform):
    module = ModuleType("ray.serve.llm")
    module.build_openai_app = Mock(return_value=object())
    monkeypatch.setitem(sys.modules, "ray.serve.llm", module)
    monkeypatch.setattr(llm_runner, "ray", SimpleNamespace(is_initialized=lambda: True))
    serve = SimpleNamespace(
        start=Mock(),
        run=Mock(),
        status=Mock(return_value=SimpleNamespace(applications={})),
        delete=Mock(),
    )
    monkeypatch.setattr(llm_runner, "serve", serve)
    return module.build_openai_app, serve


def test_start_passes_config_and_route_to_ray(llm_deployment):
    build, serve = llm_deployment
    config = {"llm_configs": [{"model_loading_config": {"model_id": "model"}}]}

    assert (
        llm_runner.start_llm_serving(config, app_name="test", route_prefix="/llm")
        == "test"
    )
    build.assert_called_once_with(config)
    serve.run.assert_called_once_with(
        build.return_value, name="test", route_prefix="/llm"
    )


def test_existing_application_is_not_replaced(llm_deployment):
    _, serve = llm_deployment
    serve.status.return_value.applications["test"] = object()

    with pytest.raises(ValueError, match="already exists"):
        llm_runner.start_llm_serving({"llm_configs": [{}]}, app_name="test")
    serve.run.assert_not_called()


@pytest.mark.parametrize("models", [None, ["model.yaml"], ["model.json"]])
def test_rejects_external_model_config_paths(models):
    with pytest.raises(ValueError, match="inline configuration objects"):
        llm_runner.start_llm_serving({"llm_configs": models})


def test_missing_llm_dependencies_have_install_hint(monkeypatch, linux_platform):
    monkeypatch.setitem(sys.modules, "ray.serve.llm", None)
    with pytest.raises(ImportError, match=r"tributo\[llm\]"):
        llm_runner.start_llm_serving({"llm_configs": [{}]})


def test_non_linux_has_clear_platform_error(monkeypatch):
    monkeypatch.setattr(llm_runner, "_platform", "darwin")
    with pytest.raises(RuntimeError, match="requires a Linux environment"):
        llm_runner.start_llm_serving({"llm_configs": [{}]})


@pytest.mark.parametrize(
    ("ray_status", "expected"),
    [
        pytest.param(ApplicationStatus.RUNNING, True, id="running"),
        pytest.param(ApplicationStatus.DEPLOY_FAILED, False, id="failed"),
        pytest.param(None, False, id="missing"),
    ],
)
def test_status_running_reflects_ray_state(monkeypatch, ray_status, expected):
    apps = (
        {"test": SimpleNamespace(status=ray_status, deployments={})}
        if ray_status is not None
        else {}
    )
    monkeypatch.setattr(
        "tributo._common.serve_utils.ray", SimpleNamespace(is_initialized=lambda: True)
    )
    monkeypatch.setattr(
        "tributo._common.serve_utils.serve",
        SimpleNamespace(status=lambda: SimpleNamespace(applications=apps)),
    )
    assert llm_runner.get_llm_serving_status("test")["running"] is expected


def test_invalid_ray_config_does_not_expose_values(llm_deployment, tmp_path):
    build, _ = llm_deployment
    secret = "example-secret-value"
    build.side_effect = ValueError(secret)
    config = {"llm_configs": [{"model_loading_config": {"model_id": secret}}]}

    with pytest.raises(ValueError, match="check the configuration") as error:
        llm_runner.start_llm_serving(config)
    assert secret not in "".join(traceback.format_exception(error.value))

    path = tmp_path / "config.json"
    path.write_text('{"llm_configs": [{}]}', encoding="utf-8")
    result = CliRunner().invoke(main, ["serve", "llm", "start", "--config", str(path)])
    assert result.exit_code != 0
    assert "check the configuration" in result.output
    assert secret not in result.output


def test_deploy_failure_guides_manual_cleanup_without_exposing_error(llm_deployment):
    _, serve = llm_deployment
    serve.run.side_effect = RuntimeError("example-secret-value")

    with pytest.raises(RuntimeError, match="if it is yours before retrying") as error:
        llm_runner.start_llm_serving({"llm_configs": [{}]})
    assert "example-secret-value" not in "".join(
        traceback.format_exception(error.value)
    )
    serve.delete.assert_not_called()
