"""CLI surface tests for the thin Ray Jobs explainability entry point."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner

from tributo.cli import main


def test_explain_submits_json_config(tmp_path) -> None:
    config = tmp_path / "explain.json"
    config.write_text("{}", encoding="utf-8")
    with patch(
        "tributo.explainability.job_runner.submit_explainability_job",
        return_value="job-explain-1",
    ) as submit:
        result = CliRunner().invoke(
            main,
            ["explain", "--config", str(config), "--address", "http://ray:8265"],
        )
    assert result.exit_code == 0
    assert "job-explain-1" in result.output
    submit.assert_called_once_with(str(config), dashboard_url="http://ray:8265")


def test_explain_rejects_missing_config() -> None:
    result = CliRunner().invoke(main, ["explain", "--config", "/missing.json"])
    assert result.exit_code != 0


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
        result = CliRunner().invoke(main, ["explain", "--config", str(config)])

    assert result.exit_code == 0, result.output
    assert "job-explain-1" in result.output
    assert staging_dir is not None
    assert not staging_dir.exists()
