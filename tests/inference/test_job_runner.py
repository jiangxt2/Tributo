"""Tests for inference/job_runner.py."""

from __future__ import annotations

import base64
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from ray.job_submission import JobStatus

from tests.inference.test_executor import _plan
from tests.inference.test_resolver import _request
from tributo import RuntimeTarget
from tributo.exceptions import JobConfigurationError
from tributo.inference.contracts import (
    InferenceRequest,
    PredictorReference,
    RayExecutionPolicy,
    ResolvedInference,
)
from tributo.inference.job_runner import (
    _InferenceWaitTimeoutError,
    map_ray_job_status,
    submit_inference_request,
    submit_inference_request_with_retry,
    submit_resolved_inference,
    wait_for_job,
)


def _runtime_env(*args, **kwargs):
    del args
    return {"env_vars": kwargs.get("env_vars", {})}


class TestResolvedRequestSubmission:
    @pytest.mark.parametrize(
        ("submit", "master"),
        [
            pytest.param(submit_inference_request, None, id="single"),
            pytest.param(submit_inference_request_with_retry, None, id="retry"),
            pytest.param(
                submit_inference_request_with_retry, "local", id="local-retry"
            ),
        ],
    )
    def test_detached_cpu_io_rejects_a_custom_resolver(
        self, submit: Callable[..., object], master: str | None
    ) -> None:
        request = _request(Path("/bundle")).model_copy(
            update={
                "execution": RayExecutionPolicy.model_validate(
                    {"cpu_io": {"label_selector": {"pool": "cpu"}}}
                )
            }
        )
        resolver = MagicMock()
        resolver.resolve.side_effect = AssertionError("The resolver ran on the client")
        target = RuntimeTarget.from_master(master) if master is not None else None
        with (
            patch(
                "tributo.inference.job_runner.ray.is_initialized", return_value=False
            ),
            patch("tributo.inference.job_runner._get_submission_client") as client,
            patch(
                "tributo.inference.job_runner.open_job_submission_client"
            ) as provider,
            pytest.raises(JobConfigurationError, match="custom inference resolver"),
        ):
            submit(request, resolver=resolver, runtime_target=target)
        resolver.resolve.assert_not_called()
        client.assert_not_called()
        provider.assert_not_called()

    def test_detached_cpu_io_retry_rejects_unpinned_bundle(self) -> None:
        request = _request(Path("/bundle")).model_copy(
            update={
                "execution": RayExecutionPolicy.model_validate(
                    {"cpu_io": {"label_selector": {"pool": "cpu"}}}
                )
            }
        )
        with (
            patch(
                "tributo.inference.job_runner.ray.is_initialized", return_value=False
            ),
            patch("tributo.inference.job_runner._get_submission_client") as client,
            pytest.raises(JobConfigurationError, match="pinned Bundle manifest digest"),
        ):
            submit_inference_request_with_retry(request, max_attempts=2)
        client.assert_not_called()

    @pytest.mark.parametrize(
        ("expected_digest", "run_id", "expect_new_job"),
        [
            pytest.param(None, None, True, id="unpinned-alias"),
            pytest.param("a" * 64, None, False, id="pinned-manifest"),
            pytest.param(None, "explicit-run", False, id="explicit-run-id"),
        ],
    )
    def test_detached_cpu_io_defers_resolution_to_a_cpu_job(
        self,
        expected_digest: str | None,
        run_id: str | None,
        expect_new_job: bool,
    ) -> None:
        request = _request(
            Path("/bundle/aliases/latest.json"), expected_digest=expected_digest
        ).model_copy(
            update={
                "run_id": run_id,
                "execution": RayExecutionPolicy.model_validate(
                    {
                        "cpu_io": {"label_selector": {"pool": "cpu"}},
                        "num_gpus_per_actor": 1,
                    }
                ),
            }
        )
        client = MagicMock()
        with (
            patch(
                "tributo.inference.job_runner.ray.is_initialized", return_value=False
            ),
            patch("tributo.inference.job_runner.InferenceResolver") as resolver,
            patch(
                "tributo.inference.job_runner._get_submission_client",
                return_value=client,
            ),
            patch(
                "tributo.inference.job_runner.build_runtime_env",
                side_effect=_runtime_env,
            ),
        ):
            submission_id = submit_inference_request(request)
            repeated_submission_id = submit_inference_request(request)

        resolver.assert_not_called()
        assert (repeated_submission_id != submission_id) is expect_new_job
        options = client.submit_job.call_args.kwargs
        env = options["runtime_env"]["env_vars"]
        assert options["entrypoint_label_selector"] == {"pool": "cpu"}
        assert (
            options["submission_id"]
            == env["TRIBUTO_SUBMISSION_ID"]
            == repeated_submission_id
        )
        if run_id is not None:
            assert env["TRIBUTO_RUN_ID"] == run_id
        assert "--request-env TRIBUTO_INFERENCE_REQUEST_B64" in options["entrypoint"]
        assert (
            InferenceRequest.model_validate_json(
                base64.urlsafe_b64decode(env["TRIBUTO_INFERENCE_REQUEST_B64"])
            )
            == request
        )

    def test_detached_cpu_io_retry_reuses_pinned_request(self) -> None:
        request = _request(Path("/bundle"), expected_digest="a" * 64).model_copy(
            update={
                "execution": RayExecutionPolicy.model_validate(
                    {"cpu_io": {"label_selector": {"pool": "cpu"}}}
                )
            }
        )
        client = MagicMock()
        client.get_job_status.side_effect = [JobStatus.FAILED, JobStatus.SUCCEEDED]
        client.get_job_logs.side_effect = ["transient", "ok"]
        with (
            patch(
                "tributo.inference.job_runner.ray.is_initialized", return_value=False
            ),
            patch(
                "tributo.inference.job_runner._get_submission_client",
                return_value=client,
            ),
            patch(
                "tributo.inference.job_runner.build_runtime_env",
                side_effect=_runtime_env,
            ),
        ):
            result = submit_inference_request_with_retry(
                request,
                ray_options={"jobs": {"submit_job": {"entrypoint_num_cpus": 0.5}}},
                max_attempts=2,
                retry_classifier=lambda _, logs: logs == "transient",
            )
        envs = [
            call.kwargs["runtime_env"]["env_vars"]
            for call in client.submit_job.call_args_list
        ]
        assert result.status == "succeeded"
        assert [
            c.kwargs["entrypoint_num_cpus"] for c in client.submit_job.call_args_list
        ] == [0.5, 0.5]
        assert envs[0]["TRIBUTO_RUN_ID"] == envs[1]["TRIBUTO_RUN_ID"] == result.run_id
        assert (
            envs[0]["TRIBUTO_INFERENCE_REQUEST_B64"]
            == envs[1]["TRIBUTO_INFERENCE_REQUEST_B64"]
        )
        assert envs[0]["TRIBUTO_SUBMISSION_ID"] != envs[1]["TRIBUTO_SUBMISSION_ID"]

    def test_already_resolved_plan_is_submitted_without_a_resolver(self) -> None:
        plan = _plan()
        client = MagicMock()
        client.submit_job.return_value = "job-frozen"

        with (
            patch(
                "tributo.inference.job_runner._get_submission_client",
                return_value=client,
            ),
            patch(
                "tributo.inference.job_runner.build_runtime_env",
                side_effect=_runtime_env,
            ),
        ):
            job_id = submit_resolved_inference(
                plan, ray_options={"jobs": {"submit_job": {"entrypoint_num_cpus": 2}}}
            )
        assert client.submit_job.call_args.kwargs["entrypoint_num_cpus"] == 2

        assert job_id == plan.submission_id
        assert client.submit_job.call_args.kwargs["submission_id"] == plan.submission_id

    @pytest.mark.parametrize("user_predictor", [False, True])
    def test_frozen_plan_is_transported_without_re_resolution_in_job(
        self, user_predictor: bool
    ) -> None:
        plan = _plan()
        if user_predictor:
            plan = plan.model_copy(
                update={
                    "model": PredictorReference(
                        factory="example:predictor", options={"size": 2}
                    )
                }
            )
        resolver = MagicMock()
        resolver.resolve.return_value = plan
        client = MagicMock()
        client.submit_job.return_value = "job-1"

        with (
            patch(
                "tributo.inference.job_runner.JobSubmissionClient",
                return_value=client,
            ) as constructor,
            patch(
                "tributo.inference.job_runner.build_runtime_env",
                side_effect=_runtime_env,
            ),
        ):
            job_id = submit_inference_request(
                _request(Path("/bundle")),
                resolver=resolver,
                ray_options={
                    "jobs": {
                        "client": {"verify": True},
                        "submit_job": {"entrypoint_num_cpus": 1},
                    }
                },
            )

        assert job_id == plan.submission_id
        assert constructor.call_args.kwargs == {"verify": True}
        assert client.submit_job.call_args.kwargs["entrypoint_num_cpus"] == 1
        resolver.resolve.assert_called_once()
        call = client.submit_job.call_args.kwargs
        assert call["submission_id"] == plan.submission_id
        assert (
            call["runtime_env"]["env_vars"]["TRIBUTO_SUBMISSION_ID"]
            == plan.submission_id
        )
        assert "--resolved-plan-env TRIBUTO_INFERENCE_PLAN_B64" in call["entrypoint"]
        encoded = call["runtime_env"]["env_vars"]["TRIBUTO_INFERENCE_PLAN_B64"]
        decoded = base64.urlsafe_b64decode(encoded).decode("utf-8")
        transported = ResolvedInference.model_validate_json(decoded)
        assert transported == plan
        assert "secret_access_key" not in decoded

    def test_ambiguous_submission_is_reconciled_by_deterministic_id(self) -> None:
        plan = _plan()
        resolver = MagicMock()
        resolver.resolve.return_value = plan
        client = MagicMock()
        client.submit_job.side_effect = TimeoutError("ambiguous")
        client.get_job_status.return_value = JobStatus.RUNNING

        with (
            patch(
                "tributo.inference.job_runner._get_submission_client",
                return_value=client,
            ),
            patch(
                "tributo.inference.job_runner.build_runtime_env",
                side_effect=_runtime_env,
            ),
        ):
            job_id = submit_inference_request(
                _request(Path("/bundle")), resolver=resolver
            )

        assert job_id == plan.submission_id
        client.get_job_status.assert_called_once_with(plan.submission_id)

    def test_reserved_identity_environment_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="reserved inference keys"):
            submit_inference_request(
                _request(Path("/bundle")),
                env_vars={"TRIBUTO_SUBMISSION_ID": "override"},
            )

    def test_oversized_frozen_plan_fails_before_ray_job_submission(self) -> None:
        plan = _plan()
        plan = plan.model_copy(
            update={
                "model": plan.model.model_copy(
                    update={"source_provenance": "p" * 70_000}
                )
            }
        )
        client = MagicMock()

        with patch(
            "tributo.inference.job_runner._get_submission_client",
            return_value=client,
        ):
            with pytest.raises(ValueError, match="65536-byte"):
                submit_resolved_inference(plan)

        client.submit_job.assert_not_called()


class TestJobStatusAndRetry:
    def test_local_target_is_released_after_retry_result(self) -> None:
        plan = _plan()
        resolver = MagicMock()
        resolver.resolve.return_value = plan
        provider_client = MagicMock()
        provider_client.get_address.return_value = "http://local-ray:8265"
        provider_context = MagicMock()
        provider_context.__enter__.return_value = provider_client
        client = MagicMock()
        client.submit_job.return_value = "job-local"
        client.get_job_status.return_value = JobStatus.SUCCEEDED
        client.get_job_logs.return_value = "ok"

        with (
            patch(
                "tributo.inference.job_runner.open_job_submission_client",
                return_value=provider_context,
            ),
            patch(
                "tributo.inference.job_runner._get_submission_client",
                return_value=client,
            ),
            patch(
                "tributo.inference.job_runner.build_runtime_env",
                side_effect=lambda *args, **kwargs: {
                    "env_vars": kwargs.get("env_vars", {})
                },
            ),
        ):
            result = submit_inference_request_with_retry(
                _request(Path("/bundle")),
                runtime_target=RuntimeTarget.from_master("local"),
                resolver=resolver,
                timeout=1,
                poll_interval=0,
            )

        assert result.status == "succeeded"
        provider_context.__enter__.assert_called_once_with()
        provider_context.__exit__.assert_called_once()

    def test_timeout_boundary_rechecks_terminal_status(self) -> None:
        client = MagicMock()
        client.get_job_status.return_value = JobStatus.SUCCEEDED
        client.get_job_logs.return_value = "completed"

        result = wait_for_job(client, "job-1", timeout=0, poll_interval=0)

        assert result == {"status": JobStatus.SUCCEEDED, "logs": "completed"}
        client.get_job_status.assert_called_once_with("job-1")

    def test_terminal_status_survives_log_retrieval_failure(self, caplog) -> None:
        client = MagicMock()
        client.get_job_status.return_value = JobStatus.FAILED
        client.get_job_logs.side_effect = ConnectionError("head restarted")

        with caplog.at_level("WARNING", logger="tributo.inference.job_runner"):
            result = wait_for_job(client, "job-1", timeout=0, poll_interval=0)

        assert result == {"status": JobStatus.FAILED, "logs": ""}
        assert "ConnectionError" in caplog.text
        assert "head restarted" not in caplog.text

    def test_timeout_after_final_nonterminal_probe(self) -> None:
        client = MagicMock()
        client.get_job_status.return_value = JobStatus.RUNNING

        with pytest.raises(_InferenceWaitTimeoutError, match="did not complete"):
            wait_for_job(client, "job-1", timeout=0, poll_interval=0)

        client.get_job_logs.assert_not_called()

    @pytest.mark.parametrize(
        "ray_status, domain_status",
        [
            (JobStatus.PENDING, "pending"),
            (JobStatus.RUNNING, "running"),
            (JobStatus.SUCCEEDED, "succeeded"),
            (JobStatus.FAILED, "failed"),
            (JobStatus.STOPPED, "cancelled"),
        ],
    )
    def test_ray_status_mapping(self, ray_status, domain_status: str) -> None:
        assert map_ray_job_status(ray_status) == domain_status

    def test_stopped_is_cancelled_and_never_retried(self) -> None:
        resolver = MagicMock()
        resolver.resolve.return_value = _plan()
        client = MagicMock()
        client.submit_job.return_value = "job-1"
        client.get_job_status.return_value = JobStatus.STOPPED
        client.get_job_logs.return_value = "cancelled"
        classifier = MagicMock(return_value=True)

        with (
            patch(
                "tributo.inference.job_runner._get_submission_client",
                return_value=client,
            ),
            patch(
                "tributo.inference.job_runner.build_runtime_env",
                side_effect=_runtime_env,
            ),
        ):
            result = submit_inference_request_with_retry(
                _request(Path("/bundle")),
                resolver=resolver,
                max_attempts=3,
                timeout=1,
                poll_interval=0,
                retry_classifier=classifier,
            )

        assert result.status == "cancelled"
        assert len(result.attempts) == 1
        assert client.submit_job.call_count == 1
        classifier.assert_not_called()

    def test_explicit_classifier_can_retry_failed_attempt(self) -> None:
        resolver = MagicMock()
        resolver.resolve.return_value = _plan()
        client = MagicMock()
        client.submit_job.side_effect = ["job-1", "job-2"]
        client.get_job_status.side_effect = [JobStatus.FAILED, JobStatus.SUCCEEDED]
        client.get_job_logs.side_effect = ["transient", "ok"]

        with (
            patch(
                "tributo.inference.job_runner._get_submission_client",
                return_value=client,
            ),
            patch(
                "tributo.inference.job_runner.build_runtime_env",
                side_effect=_runtime_env,
            ),
        ):
            result = submit_inference_request_with_retry(
                _request(Path("/bundle")),
                resolver=resolver,
                max_attempts=2,
                timeout=1,
                poll_interval=0,
                retry_classifier=lambda status, logs: logs == "transient",
            )

        assert result.status == "succeeded"
        assert [attempt.attempt_id for attempt in result.attempts] == [
            "attempt-1",
            "attempt-2",
        ]
        assert result.attempts[0].submission_id != result.attempts[1].submission_id
