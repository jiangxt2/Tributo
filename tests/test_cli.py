"""Tests for CLI commands using Click's CliRunner."""

from __future__ import annotations

import base64
import json
from importlib.metadata import version as package_version
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from tributo.cli import main
from tributo.exceptions import PostPublishCallbackError


@pytest.fixture
def runner():
    """Provide a Click CliRunner."""
    return CliRunner()


@pytest.mark.parametrize("command", ["llm", "streaming"])
def test_removed_llm_commands_are_not_available(runner, command):
    result = runner.invoke(main, ["serve", command, "--help"])
    assert result.exit_code != 0
    assert "No such command" in result.output


def test_removed_vector_command_is_not_available(runner):
    result = runner.invoke(main, ["vector", "--help"])
    assert result.exit_code != 0
    assert "No such command" in result.output


def test_removed_model_registry_command_is_not_available(runner):
    result = runner.invoke(main, ["registry", "--help"])
    assert result.exit_code != 0
    assert "No such command" in result.output


# --- submit ---


class TestSubmitCommand:
    """Tests for the 'submit' CLI command."""

    def test_submit_success(self, runner):
        """submit should print the job ID on success."""
        with patch("tributo.cli.TributoClient") as mock_cls:
            mock_client = MagicMock()
            mock_client.submit.return_value = "job-abc123"
            mock_cls.return_value = mock_client
            result = runner.invoke(
                main,
                [
                    "submit",
                    "--address",
                    "http://127.0.0.1:8265",
                    "--entrypoint",
                    "python script.py",
                ],
            )
            assert result.exit_code == 0
            assert "job-abc123" in result.output

    def test_submit_accepts_master_as_deployment_neutral_alias(self, runner):
        """submit should accept a Ray Jobs endpoint through --master."""
        with patch("tributo.cli.TributoClient") as mock_cls:
            mock_client = MagicMock()
            mock_client.submit.return_value = "job-master"
            mock_cls.return_value = mock_client
            result = runner.invoke(
                main,
                [
                    "submit",
                    "--master",
                    "http://127.0.0.1:8265",
                    "--entrypoint",
                    "python script.py",
                ],
            )
            assert result.exit_code == 0
            assert "job-master" in result.output

    def test_submit_rejects_conflicting_master_and_address(self, runner):
        """submit should fail closed when target selectors conflict."""
        result = runner.invoke(
            main,
            [
                "submit",
                "--master",
                "http://ray-head:8265",
                "--address",
                "http://other-ray-head:8265",
                "--entrypoint",
                "python script.py",
            ],
        )
        assert result.exit_code == 1
        assert "only one of --master and --address" in result.output

    def test_submit_rejects_local_master(self, runner):
        """local submit requires synchronous ownership of the local runtime."""
        result = runner.invoke(
            main,
            [
                "submit",
                "--master",
                "local",
                "--entrypoint",
                "python script.py",
            ],
        )
        assert result.exit_code == 1
        assert "require --wait" in result.output

    def test_submit_runs_local_entrypoint_with_wait(self, runner):
        """local submit should delegate to the owned local Ray provider."""
        submission_client = MagicMock()
        submission_client.get_address.return_value = "http://127.0.0.1:8265"
        submission_client.submit_job.return_value = "local-job"
        open_client = MagicMock()
        open_client.__enter__.return_value = submission_client
        with (
            patch("tributo.cli.open_job_submission_client", return_value=open_client),
            patch("tributo.cli._wait_for_job") as wait_for_job,
        ):
            result = runner.invoke(
                main,
                [
                    "submit",
                    "--master",
                    "local",
                    "--wait",
                    "--entrypoint",
                    "python script.py",
                ],
            )
        assert result.exit_code == 0
        open_client.__enter__.assert_called_once_with()
        wait_for_job.assert_called_once()
        assert "Job submitted successfully: local-job" in result.output

    def test_submit_rejects_managed_master_without_wait(self, runner):
        """Owned runtimes must not be torn down immediately after submit."""
        result = runner.invoke(
            main,
            [
                "submit",
                "--master",
                "managed://ray_cluster_launcher/cluster.json",
                "--entrypoint",
                "python script.py",
            ],
        )
        assert result.exit_code == 1
        assert "require --wait" in result.output

    def test_submit_with_config_file(self, runner, tmp_path):
        """submit should load config from JSON file."""
        config_file = tmp_path / "config.json"
        config_file.write_text('{"num_cpus": 4.0, "num_gpus": 1.0}')
        with patch("tributo.cli.TributoClient") as mock_cls:
            mock_client = MagicMock()
            mock_client.submit.return_value = "job-1"
            mock_cls.return_value = mock_client
            result = runner.invoke(
                main,
                [
                    "submit",
                    "--address",
                    "http://127.0.0.1:8265",
                    "--entrypoint",
                    "python train.py",
                    "--config",
                    str(config_file),
                ],
            )
            assert result.exit_code == 0

    def test_submit_forwards_source_and_algorithm_distribution(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        project_root = tmp_path / "tributo-src"
        config_file = tmp_path / "job.json"
        config_file.write_text(
            json.dumps(
                {
                    "project_root": str(project_root),
                    "algorithm_artifact": {"source": "algorithm.whl"},
                    "image_profile": {
                        "profile_id": "cpu.test",
                        "image_uri": "tributo:test",
                        "image_digest": "a" * 64,
                    },
                    "declared_dependencies": ["numpy>=2"],
                }
            ),
            encoding="utf-8",
        )
        with patch("tributo.cli.TributoClient") as client:
            client.return_value.submit.return_value = "job-distribution"
            result = runner.invoke(
                main,
                [
                    "submit",
                    "--config",
                    str(config_file),
                    "--entrypoint",
                    "python train.py",
                ],
            )

        assert result.exit_code == 0, result.output
        kwargs = client.return_value.submit.call_args.kwargs
        assert kwargs["project_root"] == project_root
        assert kwargs["algorithm_artifact"].source == "algorithm.whl"
        assert kwargs["image_profile"].profile_id == "cpu.test"
        assert kwargs["declared_dependencies"] == ("numpy>=2",)

    def test_submit_failure(self, runner):
        """submit should print error and exit 1 on failure."""
        with patch("tributo.cli.TributoClient") as mock_cls:
            mock_client = MagicMock()
            mock_client.submit.side_effect = RuntimeError("connection refused")
            mock_cls.return_value = mock_client
            result = runner.invoke(
                main,
                [
                    "submit",
                    "--address",
                    "http://127.0.0.1:8265",
                    "--entrypoint",
                    "python script.py",
                ],
            )
            assert result.exit_code == 1
            assert "connection refused" in result.output

    def test_submit_missing_entrypoint(self, runner):
        """submit should fail when --entrypoint is missing."""
        result = runner.invoke(
            main,
            [
                "submit",
                "--address",
                "http://127.0.0.1:8265",
            ],
        )
        assert result.exit_code != 0


class TestInferCommand:
    """Tests for submitting JSON batch inference requests."""

    @pytest.fixture
    def config_file(self, tmp_path):
        path = tmp_path / "inference.json"
        path.write_text(
            json.dumps(
                {
                    "model": {
                        "kind": "bundle",
                        "uri": "s3://models/fraud",
                        "role": "inference",
                    },
                    "input": {
                        "source": {
                            "type": "sql",
                            "dialect": "doris",
                            "host": "doris-fe",
                            "database": "analytics",
                            "table": "events",
                        },
                        "engine": "ray",
                    },
                    "input_binding": {
                        "tensors": [
                            {"tensor_name": "features", "columns": ["usage", "tenure"]}
                        ]
                    },
                    "output_binding": {
                        "tensors": [
                            {
                                "tensor_name": "output",
                                "column": "score",
                                "semantic": "score",
                            }
                        ]
                    },
                    "result_sink": {
                        "sink_id": "parquet-v1",
                        "uri": "s3://results/predictions",
                    },
                }
            ),
            encoding="utf-8",
        )
        return path

    def test_infer_job_options(self, runner, config_file):
        options = {
            "jobs": {
                "client": {"verify": True},
                "submit_job": {"entrypoint_num_cpus": 2},
            }
        }
        with patch(
            "tributo.inference.submit_inference_request", return_value="job"
        ) as submit:
            result = runner.invoke(
                main,
                [
                    "infer",
                    "--config",
                    str(config_file),
                    "--master",
                    "https://ray-head:8265",
                    "--ray-options",
                    json.dumps(options),
                ],
            )
        assert result.exit_code == 0, result.output
        assert submit.call_args.kwargs["ray_options"] == options

    def test_submits_typed_request_and_prints_id(self, runner, config_file):
        from tributo.inference import InferenceRequest

        with patch(
            "tributo.inference.submit_inference_request", return_value="infer-123"
        ) as submit:
            result = runner.invoke(
                main,
                [
                    "infer",
                    "--config",
                    str(config_file),
                    "--master",
                    "https://ray-head:8265/",
                ],
            )

        assert result.exit_code == 0, result.output
        assert result.stdout == "infer-123\n"
        submit.assert_called_once()
        (inference_request,) = submit.call_args.args
        assert isinstance(inference_request, InferenceRequest)
        assert inference_request.model.uri == "s3://models/fraud"
        assert inference_request.input.source.dialect == "doris"
        assert inference_request.input.source.table == "events"
        assert inference_request.input_binding.projected_columns() == (
            "usage",
            "tenure",
        )
        assert inference_request.result_sink.uri == "s3://results/predictions"
        assert submit.call_args.kwargs == {
            "dashboard_url": "https://ray-head:8265",
            "ray_options": {},
        }

    @pytest.mark.parametrize(
        ("module_dir", "has_project", "ships_source"),
        [
            pytest.param("site-packages", False, False, id="wheel"),
            pytest.param(".venv/site-packages", True, False, id="wheel-in-project"),
            pytest.param("src", True, True, id="source-checkout"),
        ],
    )
    def test_submits_with_runtime_for_installation_layout(
        self,
        runner,
        config_file,
        tmp_path,
        monkeypatch,
        module_dir,
        has_project,
        ships_source,
    ):
        from tributo._common import runtime_env

        if has_project:
            (tmp_path / "pyproject.toml").write_text(
                '[project]\nname = "tributo"\n', encoding="utf-8"
            )
            (tmp_path / "src" / "tributo").mkdir(parents=True)
        module_file = tmp_path / module_dir / "tributo" / "_common" / "runtime_env.py"
        module_file.parent.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(runtime_env, "__file__", str(module_file))

        config = json.loads(config_file.read_text(encoding="utf-8"))
        config["model"] = {"kind": "predictor", "factory": "example:predict"}
        config["input"]["source"] = {
            "type": "parquet",
            "path": "s3://input/events.parquet",
        }
        config_file.write_text(json.dumps(config), encoding="utf-8")

        with patch("tributo.inference.job_runner._get_submission_client") as client:
            result = runner.invoke(
                main,
                ["infer", "--config", str(config_file), "--master", "http://ray:8265"],
            )

        assert result.exit_code == 0, result.output
        client.return_value.submit_job.assert_called_once()
        submission = client.return_value.submit_job.call_args.kwargs
        assert result.stdout.strip() == submission["submission_id"]
        job_runtime = submission["runtime_env"]
        plan = json.loads(
            base64.urlsafe_b64decode(
                job_runtime["env_vars"]["TRIBUTO_INFERENCE_PLAN_B64"]
            )
        )
        assert plan["submission_id"] == submission["submission_id"]
        assert plan["model"]["factory"] == "example:predict"
        if ships_source:
            assert job_runtime["working_dir"] == str(tmp_path)
            assert job_runtime["py_modules"] == [str(tmp_path / "src" / "tributo")]
        else:
            assert "working_dir" not in job_runtime
            assert "py_modules" not in job_runtime

    @pytest.mark.parametrize(
        ("content", "diagnostic"),
        [
            pytest.param("{", "request (json_invalid)", id="malformed-json"),
            pytest.param("{}", "input (missing)", id="missing-field"),
            pytest.param(
                '{"model":{"kind":"synthetic-secret"}}',
                "model (union_tag_invalid)",
                id="invalid-discriminator",
            ),
        ],
    )
    def test_invalid_json_request_does_not_submit(
        self, runner, config_file, content, diagnostic
    ):
        config_file.write_text(content, encoding="utf-8")
        with patch("tributo.inference.submit_inference_request") as submit:
            result = runner.invoke(
                main,
                ["infer", "--config", str(config_file), "--master", "http://ray:8265"],
            )

        assert result.exit_code == 1, result.output
        assert diagnostic in result.stderr
        assert "synthetic-secret" not in result.output
        submit.assert_not_called()

    def test_rejects_plaintext_doris_credentials(self, runner, config_file):
        config = json.loads(config_file.read_text(encoding="utf-8"))
        config["input"]["source"]["password"] = "synthetic-secret"
        config_file.write_text(json.dumps(config), encoding="utf-8")
        with patch("tributo.inference.submit_inference_request") as submit:
            result = runner.invoke(
                main,
                ["infer", "--config", str(config_file), "--master", "http://ray:8265"],
            )

        assert result.exit_code == 1, result.output
        assert "request (value_error)" in result.stderr
        assert "synthetic-secret" not in result.output
        submit.assert_not_called()

    @pytest.mark.parametrize(
        "master", ["ray://ray-head:10001", "managed://provider/cluster.json"]
    )
    def test_rejects_targets_without_an_existing_jobs_endpoint(
        self, runner, config_file, master
    ):
        with patch("tributo.inference.submit_inference_request") as submit:
            result = runner.invoke(
                main, ["infer", "--config", str(config_file), "--master", master]
            )

        assert result.exit_code == 2, result.output
        assert "expected an HTTP(S) endpoint" in result.stderr
        submit.assert_not_called()

    def test_local_runs_sdk_and_reports_receipt(self, runner, config_file):
        from tributo.data.ingestion import IngestionPlanReceipt
        from tributo.inference import InferenceResult
        from tributo.inference.contracts import ResultSinkReceipt

        expected = InferenceResult(
            run_id="run",
            attempt_id="attempt",
            submission_id="local",
            plan_digest="a" * 64,
            bundle_id="bundle",
            manifest_sha256="b" * 64,
            role="inference",
            flavor_id="onnx",
            source_ref_id="source",
            status="succeeded",
            input_rows=2,
            output_rows=2,
            ingestion_receipt=IngestionPlanReceipt(
                request_digest="d" * 64,
                engine_id="tributo.ray_data",
                engine_version="2.59.0",
                provider_id="tributo.parquet",
                connector_id="parquet",
                binding_id="tributo.ray.parquet",
                scan_kind="file",
                logical_plan_version=1,
                logical_plan_digest="e" * 64,
                source_ref="f" * 64,
                dataset_ref="a" * 64,
                transform_ir_version=1,
                transform_digest="b" * 64,
                binding_distribution="tributo",
                binding_distribution_version="2.4.0",
                reader_api="ray.data.read_parquet",
                transport_id="ray-data",
            ),
            sink_receipt=ResultSinkReceipt(
                sink_id="parquet-v1",
                result_id="c" * 64,
                uri="s3://results/predictions",
                rows_written=2,
            ),
        )
        with (
            patch("tributo.cli._open_local_batch_runtime") as runtime,
            patch("tributo.inference.submit_inference_request") as submit,
            patch("tributo.inference.run_inference", return_value=expected) as execute,
        ):
            result = runner.invoke(
                main,
                ["infer", "--config", str(config_file), "--master", "local", "--json"],
            )
        assert result.exit_code == 0, result.output
        body = json.loads(result.stdout)
        assert body["manifest_sha256"] == expected.manifest_sha256
        assert body["input_rows"] == body["output_rows"] == 2
        assert body["sink_receipt"]["uri"] == "s3://results/predictions"
        execute.assert_called_once()
        submit.assert_not_called()
        runtime.return_value.__exit__.assert_called_once_with(None, None, None)

    @pytest.mark.parametrize(
        ("target", "options"),
        [
            ("local", ["--no-wait"]),
            ("local", ["--wait", "--timeout", "2"]),
            ("http://ray:8265", ["--timeout", "2"]),
            ("http://ray:8265", ["--wait", "--timeout", "0"]),
        ],
    )
    def test_rejects_invalid_wait_options(self, runner, config_file, target, options):
        with (
            patch("tributo.cli._open_local_batch_runtime") as runtime,
            patch("tributo.inference.submit_inference_request") as submit,
        ):
            result = runner.invoke(
                main,
                ["infer", "--config", str(config_file), "--master", target, *options],
            )
        assert result.exit_code == 2, result.output
        runtime.assert_not_called()
        submit.assert_not_called()

    @pytest.mark.parametrize(
        ("ray_status", "expected", "exit_code"),
        [
            ("SUCCEEDED", "succeeded", 0),
            ("FAILED", "failed", 1),
            ("STOPPED", "cancelled", 1),
            (None, "wait_timeout", 1),
        ],
    )
    def test_wait_reports_attempt_without_resubmission(
        self, runner, config_file, ray_status, expected, exit_code
    ):
        from tributo.inference.job_runner import _InferenceWaitTimeoutError

        with (
            patch(
                "tributo.inference.submit_inference_request", return_value="job-1"
            ) as submit,
            patch("tributo.cli.open_job_submission_client") as open_client,
            patch("tributo.inference.job_runner.wait_for_job") as wait,
        ):
            client = open_client.return_value.__enter__.return_value
            if ray_status is None:
                wait.side_effect = _InferenceWaitTimeoutError("untrusted logs")
            else:
                wait.return_value = {"status": ray_status, "logs": "untrusted logs"}
            result = runner.invoke(
                main,
                [
                    "infer",
                    "--config",
                    str(config_file),
                    "--master",
                    "http://ray:8265",
                    "--wait",
                    "--timeout",
                    "9",
                    "--json",
                ],
            )
        assert result.exit_code == exit_code, result.output
        assert json.loads(result.stdout) == {
            "status": expected,
            "submission_id": "job-1",
        }
        assert "untrusted logs" not in result.output
        submit.assert_called_once()
        wait.assert_called_once_with(client, "job-1", timeout=9)
        client.stop_job.assert_not_called()

    def test_wait_reports_transport_timeout_as_failure(self, runner, config_file):
        with (
            patch(
                "tributo.inference.submit_inference_request", return_value="job-1"
            ) as submit,
            patch("tributo.cli.open_job_submission_client") as open_client,
        ):
            client = open_client.return_value.__enter__.return_value
            client.get_job_status.side_effect = TimeoutError("untrusted diagnostic")
            result = runner.invoke(
                main,
                [
                    "infer",
                    "--config",
                    str(config_file),
                    "--master",
                    "http://ray:8265",
                    "--wait",
                    "--json",
                ],
            )
        assert result.exit_code == 1, result.output
        assert json.loads(result.stdout) == {
            "status": "wait_failed",
            "submission_id": "job-1",
            "failure": {"category": "execution", "error_type": "TimeoutError"},
        }
        assert "untrusted diagnostic" not in result.output
        submit.assert_called_once()
        client.stop_job.assert_not_called()

    def test_submission_failure_redacts_credentials(self, runner, config_file):
        with patch(
            "tributo.inference.submit_inference_request",
            side_effect=RuntimeError(
                "Ray Jobs rejected the request token=synthetic-secret"
            ),
        ):
            result = runner.invoke(
                main,
                ["infer", "--config", str(config_file), "--master", "http://ray:8265"],
            )

        assert result.exit_code == 1, result.output
        assert "Ray Jobs rejected the request token=<redacted>" in result.stderr
        assert "synthetic-secret" not in result.output


# --- status ---


class TestStatusCommand:
    """Tests for the 'status' CLI command."""

    def test_status_success(self, runner):
        """status should print the job status."""
        with patch("tributo.cli.TributoClient") as mock_cls:
            mock_client = MagicMock()
            mock_client.get_status.return_value = "RUNNING"
            mock_cls.return_value = mock_client
            result = runner.invoke(
                main,
                [
                    "status",
                    "--address",
                    "http://127.0.0.1:8265",
                    "job-1",
                ],
            )
            assert result.exit_code == 0
            assert "RUNNING" in result.output

    def test_status_failure(self, runner):
        """status should print error and exit 1 on failure."""
        with patch("tributo.cli.TributoClient") as mock_cls:
            mock_client = MagicMock()
            mock_client.get_status.side_effect = RuntimeError("not found")
            mock_cls.return_value = mock_client
            result = runner.invoke(
                main,
                [
                    "status",
                    "--address",
                    "http://127.0.0.1:8265",
                    "job-1",
                ],
            )
            assert result.exit_code == 1
            assert "not found" in result.output


# --- logs ---


class TestLogsCommand:
    """Tests for the 'logs' CLI command."""

    def test_logs_success(self, runner):
        """logs should print the job logs."""
        with patch("tributo.cli.TributoClient") as mock_cls:
            mock_client = MagicMock()
            mock_client.get_logs.return_value = "hello\nworld\n"
            mock_cls.return_value = mock_client
            result = runner.invoke(
                main,
                [
                    "logs",
                    "--address",
                    "http://127.0.0.1:8265",
                    "job-1",
                ],
            )
            assert result.exit_code == 0
            assert "hello" in result.output

    def test_logs_failure(self, runner):
        """logs should print error and exit 1 on failure."""
        with patch("tributo.cli.TributoClient") as mock_cls:
            mock_client = MagicMock()
            mock_client.get_logs.side_effect = RuntimeError("timeout")
            mock_cls.return_value = mock_client
            result = runner.invoke(
                main,
                [
                    "logs",
                    "--address",
                    "http://127.0.0.1:8265",
                    "job-1",
                ],
            )
            assert result.exit_code == 1
            assert "timeout" in result.output


# --- stop ---


class TestStopCommand:
    """Tests for the 'stop' CLI command."""

    def test_stop_success(self, runner):
        """stop should print success message."""
        with patch("tributo.cli.TributoClient") as mock_cls:
            mock_client = MagicMock()
            mock_client.stop_job.return_value = True
            mock_cls.return_value = mock_client
            result = runner.invoke(
                main,
                [
                    "stop",
                    "--address",
                    "http://127.0.0.1:8265",
                    "job-1",
                ],
            )
            assert result.exit_code == 0
            assert "stopped successfully" in result.output

    def test_stop_failure(self, runner):
        """stop should print error and exit 1 on failure."""
        with patch("tributo.cli.TributoClient") as mock_cls:
            mock_client = MagicMock()
            mock_client.stop_job.side_effect = RuntimeError("forbidden")
            mock_cls.return_value = mock_client
            result = runner.invoke(
                main,
                [
                    "stop",
                    "--address",
                    "http://127.0.0.1:8265",
                    "job-1",
                ],
            )
            assert result.exit_code == 1
            assert "forbidden" in result.output


@pytest.mark.parametrize(
    "schema", ["v1", "v2-without-explainability", "v2-with-explainability"]
)
def test_inspect_explainability_summary_preserves_manifest_json(runner, schema):
    from tributo.explainability.contracts import ExplainabilityDescriptor
    from tributo.exporting.manifest import (
        ExportManifest,
        ExportManifestV2,
        ManifestExecution,
        ManifestSourceInfo,
    )

    args = {
        "bundle_id": "test-bundle",
        "status": "succeeded",
        "canonical_uri": "/models/test-bundle",
        "tributo_version": "test",
        "source_info": ManifestSourceInfo(source_kind="test"),
        "execution": ManifestExecution(execution_id="inspect-test"),
    }
    if schema == "v1":
        manifest = ExportManifest(**args)
    else:
        descriptor = (
            ExplainabilityDescriptor(
                adapter_id="shap-v1",
                backend="tree",
                exactness="exact",
                model_roles=("explainability_model",),
                feature_view="model_input",
                output_target="raw_margin",
                reference_policy="optional",
            )
            if schema == "v2-with-explainability"
            else None
        )
        manifest = ExportManifestV2(**args, explainability=descriptor)
    with patch(
        "tributo.exporting.bundle_reader.BundleReader.read_manifest",
        return_value=manifest,
    ):
        human = runner.invoke(main, ["inspect", manifest.canonical_uri])
        machine = runner.invoke(main, ["inspect", manifest.canonical_uri, "--json"])

    assert human.exit_code == machine.exit_code == 0
    assert json.loads(machine.stdout) == manifest.model_dump(mode="json")
    if schema == "v2-with-explainability":
        assert "Explainability: tree (exact)" in human.stdout
        assert "Feature view: model_input" in human.stdout
        assert "Output target: raw_margin" in human.stdout
        assert "Model roles: explainability_model" in human.stdout
    else:
        assert "Explainability:" not in human.stdout


class TestExportCommand:
    @staticmethod
    def _provider(source: object):
        class TestSourceProvider:
            api_version = 1
            provider_id = "test-source-v1"
            trainer_type = "test"
            priority = 100

            def open_source(self, value):
                del value
                return source

        return TestSourceProvider

    def test_parses_explicit_hook_binding(self, runner, tmp_path):
        bundle_result = MagicMock()
        bundle_result.canonical_uri = str(tmp_path / "bundle")
        bundle_result.bundle_id = "bundle-1"
        bundle_result.manifest_uri = str(tmp_path / "bundle" / "manifest.json")
        bundle_result.status = "succeeded"
        bundle_result.alias_uri = None
        bundle_result.hook_receipts = ()

        source = MagicMock()
        source.__enter__.return_value = MagicMock()
        with (
            patch("tributo.exporting.service.BundleExportService") as service_cls,
            patch(
                "tributo.plugin.discover_source_provider_plugins",
                return_value=[self._provider(source)],
            ),
        ):
            service_cls.return_value.export_bundle.return_value = bundle_result
            result = runner.invoke(
                main,
                [
                    "export",
                    "--source",
                    str(tmp_path / "checkpoint"),
                    "--source-provider",
                    "test-source-v1",
                    "--targets",
                    "onnx",
                    "--output",
                    str(tmp_path / "bundle"),
                    "--hook",
                    '{"hook_id":"example-hook-v1",'
                    '"required":true,"options":{"experiment_name":"demo"}}',
                ],
            )

        assert result.exit_code == 0
        config = service_cls.return_value.export_bundle.call_args.kwargs["config"]
        assert config.hooks[0].hook_id == "example-hook-v1"
        assert config.hooks[0].required is True
        assert config.hooks[0].options == {"experiment_name": "demo"}

    def test_rejects_invalid_hook_json(self, runner, tmp_path):
        result = runner.invoke(
            main,
            [
                "export",
                "--source",
                str(tmp_path / "checkpoint"),
                "--targets",
                "onnx",
                "--output",
                str(tmp_path / "bundle"),
                "--hook",
                "not-json",
            ],
        )
        assert result.exit_code == 1
        assert "Hook must be a valid HookBinding JSON object" in result.output

    def test_required_hook_failure_reports_committed_bundle(self, runner, tmp_path):
        bundle_result = MagicMock()
        bundle_result.canonical_uri = str(tmp_path / "committed-bundle")
        bundle_result.manifest_uri = str(
            tmp_path / "committed-bundle" / "manifest.json"
        )
        receipt = MagicMock()
        receipt.hook_id = "example-hook-v1"
        receipt.status.value = "retryable_failed"

        source = MagicMock()
        source.__enter__.return_value = MagicMock()
        with (
            patch("tributo.exporting.service.BundleExportService") as service_cls,
            patch(
                "tributo.plugin.discover_source_provider_plugins",
                return_value=[self._provider(source)],
            ),
        ):
            service_cls.return_value.export_bundle.side_effect = (
                PostPublishCallbackError(
                    "required Hook failed",
                    bundle_result=bundle_result,
                    receipts=(receipt,),
                )
            )
            result = runner.invoke(
                main,
                [
                    "export",
                    "--source",
                    str(tmp_path / "checkpoint"),
                    "--source-provider",
                    "test-source-v1",
                    "--targets",
                    "onnx",
                    "--output",
                    str(tmp_path / "bundle"),
                ],
            )

        assert result.exit_code == 1
        assert "Bundle committed" in result.output
        assert bundle_result.canonical_uri in result.output
        assert "retryable_failed" in result.output


# --- version ---


def test_version(runner):
    """--version should print the version."""
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"{main.name}, version {package_version('tributo')}"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-sv", __file__]))
