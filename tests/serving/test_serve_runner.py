"""serving.serve_runner 单元测试（mock Ray Serve）。"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from tributo.serving.serve_runner import (
    DEFAULT_APP_NAME,
    get_serving_status,
    start_serving,
    stop_serving,
)


@patch("tributo._common.serve_utils.ray")
@patch("tributo._common.serve_utils.serve")
def test_start_serving(mock_serve, mock_ray):
    """start_serving 正确调用 serve.run。"""
    mock_ray.is_initialized.return_value = True
    mock_deployment = MagicMock()
    mock_serve.deployment.return_value = lambda cls: mock_deployment
    mock_serve.run.return_value = MagicMock()

    app_name = start_serving("/workspace/onnx/model.onnx", app_name="test-app")

    assert app_name == "test-app"
    mock_serve.start.assert_called_once()
    mock_serve.run.assert_called_once()


@patch("tributo._common.serve_utils.ray")
@patch("tributo._common.serve_utils.serve")
def test_stop_serving(mock_serve, mock_ray):
    """stop_serving 正确调用 serve.delete。"""
    mock_ray.is_initialized.return_value = True

    result = stop_serving("test-app")

    assert result is True
    mock_serve.delete.assert_called_once_with("test-app")


@patch("tributo._common.serve_utils.ray")
@patch("tributo._common.serve_utils.serve")
def test_get_serving_status_running(mock_serve, mock_ray):
    """get_serving_status 返回运行中状态。"""
    mock_ray.is_initialized.return_value = True

    mock_app = {
        "route_prefix": "/predict",
        "status": "RUNNING",
        "deployments": {"ONNXModel": {}},
    }
    mock_status = MagicMock()
    mock_status.applications = {DEFAULT_APP_NAME: mock_app}
    mock_serve.status.return_value = mock_status

    status = get_serving_status(DEFAULT_APP_NAME)

    assert status["running"] is True
    assert status["app_name"] == DEFAULT_APP_NAME


@patch("tributo._common.serve_utils.ray")
@patch("tributo._common.serve_utils.serve")
def test_get_serving_status_not_found(mock_serve, mock_ray):
    """应用不存在时返回 NOT_FOUND。"""
    mock_ray.is_initialized.return_value = True

    mock_status = MagicMock()
    mock_status.applications = {}
    mock_serve.status.return_value = mock_status

    status = get_serving_status("nonexistent")

    assert status["running"] is False
    assert status["status"] == "NOT_FOUND"


def test_cli_and_sdk_pin_the_same_replica_digest():
    from click.testing import CliRunner

    from tributo.cli import main

    digest = "a" * 64
    with patch("tributo.serving.serve_runner.deploy_serve_app") as deploy:
        start_serving(bundle_uri="/bundle", expected_manifest_sha256=digest)
        expected = deploy.call_args
        assert expected.kwargs["expected_manifest_sha256"] == digest
        deploy.reset_mock()
        result = CliRunner().invoke(
            main,
            [
                "serve",
                "start",
                "--bundle-uri",
                "/bundle",
                "--expected-manifest-sha256",
                digest,
            ],
        )
        assert result.exit_code == 0, result.output
        assert deploy.call_args == expected
        with pytest.raises(ValueError, match="manifest digest"):
            start_serving("/model.onnx", expected_manifest_sha256=digest)
        assert deploy.call_count == 1


def test_replica_rejects_changed_manifest(tmp_path):
    from tests.serving.bundle_fixtures import build_test_bundle
    from tributo.exceptions import ModelLoadError
    from tributo.serving.model_deployment import ONNXModel

    bundle = build_test_bundle(tmp_path)
    with pytest.raises(ModelLoadError, match="digest mismatch"):
        ONNXModel(bundle_uri=str(bundle), expected_manifest_sha256="0" * 64)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-sv", __file__]))
