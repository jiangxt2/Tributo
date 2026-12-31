"""CLI surface tests for the thin Ray Jobs explainability entry point."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from tributo.cli import main
from tributo.explainability import ExplainabilityReceipt, ExplainabilityRequest
from tributo.explainability.executor import ExplainabilityExecutionError


@pytest.mark.parametrize("address", ["http://ray:8265", "auto"])
def test_explain_submits_json_config(tmp_path: Path, address: str) -> None:
    config = tmp_path / "explain.json"
    config.write_text("{}", encoding="utf-8")
    with patch(
        "tributo.explainability.job_runner.submit_explainability_job",
        return_value="job-explain-1",
    ) as submit:
        result = CliRunner().invoke(
            main,
            ["explain", "--config", str(config), "--address", address],
        )
    assert result.exit_code == 0
    assert "job-explain-1" in result.output
    submit.assert_called_once_with(str(config), dashboard_url=address)


def test_explain_rejects_missing_config() -> None:
    result = CliRunner().invoke(main, ["explain", "--config", "/missing.json"])
    assert result.exit_code != 0


@pytest.mark.parametrize(
    ("status", "first_attempt", "exit_code"),
    [
        pytest.param("succeeded", True, 0, id="success"),
        pytest.param("partial", True, 1, id="initial-partial"),
        pytest.param("partial", False, 1, id="cached-partial"),
    ],
)
def test_explain_locally_reports_receipt(
    tmp_path: Path, status, first_attempt: bool, exit_code: int
) -> None:
    request = ExplainabilityRequest.model_validate(
        {
            "bundle_uri": "bundle",
            "input": {
                "source": {"type": "parquet", "path": "input.parquet"},
                "engine": "ray",
            },
            "result_uri": "output",
            "request_id": "request",
        }
    )
    config = tmp_path / "request.json"
    config.write_text(request.model_dump_json(), encoding="utf-8")
    receipt = ExplainabilityReceipt(
        request_id="request",
        operation_id="request",
        bundle_digest="a" * 64,
        model_digest="b" * 64,
        adapter_id="shap",
        adapter_version="1",
        backend="tree",
        exactness="exact",
        feature_view="raw",
        output_target="model_output",
        input_rows=2,
        failed_rows=int(status == "partial"),
        result_uri="s3://results/attempts/first?X-Amz-Signature=synthetic-secret",
        result_digest="c" * 64,
        schema_signature="test",
        status=status,
    )
    with (
        patch("tributo.cli._open_local_batch_runtime") as runtime,
        patch(
            "tributo.explainability.executor.run_batch_explainability",
            return_value=receipt,
            side_effect=(
                ExplainabilityExecutionError("request", "ResultWriteError", receipt)
                if status == "partial" and first_attempt
                else None
            ),
        ) as execute,
        patch("tributo.explainability.job_runner.submit_explainability_job") as submit,
    ):
        result = CliRunner().invoke(
            main, ["explain", "--config", str(config), "--master", "local", "--json"]
        )
    assert result.exit_code == exit_code, result.output
    body = json.loads(result.stdout)
    assert body["status"] == status
    assert body["failed_rows"] == receipt.failed_rows
    assert body["result_uri"] == "s3://results/attempts/first"
    assert "synthetic-secret" not in result.output
    assert body["model_digest"] == receipt.model_digest
    assert body["backend"] == "tree"
    assert body["exactness"] == "exact"
    assert body["operation_id"] == "request"
    execute.assert_called_once_with(request)
    submit.assert_not_called()
    runtime.return_value.__exit__.assert_called_once()


def test_explain_rejects_conflicting_targets(tmp_path: Path) -> None:
    config = tmp_path / "explain.json"
    config.write_text("{}", encoding="utf-8")
    result = CliRunner().invoke(
        main,
        [
            "explain",
            "--config",
            str(config),
            "--master",
            "local",
            "--address",
            "http://ray:8265",
        ],
    )
    assert result.exit_code == 2
    assert "mutually exclusive" in result.stderr


def test_explain_with_installed_tributo_uploads_only_request(tmp_path: Path) -> None:
    config = tmp_path / "customer request.json"
    config.write_text("{}", encoding="utf-8")
    (tmp_path / "unrelated.txt").touch()
    staging_dir: Path | None = None

    def submit_job(*, entrypoint, runtime_env, submission_id):
        nonlocal staging_dir
        staging_dir = Path(runtime_env["working_dir"])
        assert staging_dir != tmp_path
        assert [path.name for path in staging_dir.iterdir()] == ["request.json"]
        assert (staging_dir / "request.json").read_text(encoding="utf-8") == "{}"
        assert entrypoint.endswith("--config request.json")
        assert "py_modules" not in runtime_env
        return "job-explain-1"

    with (
        patch("tributo._common.runtime_env._source_checkout_root", return_value=None),
        patch("tributo.explainability.job_runner.JobSubmissionClient") as client,
    ):
        client.return_value.submit_job.side_effect = submit_job
        result = CliRunner().invoke(
            main,
            [
                "explain",
                "--config",
                str(config),
                "--ray-options",
                '{"jobs":{"client":{"verify":true}}}',
            ],
        )
        assert client.call_args.kwargs == {"verify": True}

    assert result.exit_code == 0, result.output
    assert "job-explain-1" in result.output
    assert staging_dir is not None
    assert not staging_dir.exists()
