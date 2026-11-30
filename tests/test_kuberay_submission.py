"""Unit tests for KubeRay resource compilation and submission identity."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from tributo.algorithms.api import WorkerResources
from tributo.exceptions import (
    JobConfigurationError,
    JobExecutionError,
    JobSubmissionError,
    JobTimeoutError,
)
from tributo.kuberay_submission import (
    KubeRayDeploymentConfig,
    KubeRayJobRequest,
    KubeRayJobStatus,
    KubeRayJobSubmitter,
    KubeRayResourceProfile,
    KubeRayWorkerResources,
    build_kuberay_rayjob_manifest,
)


def _request(
    *,
    worker_count: int = 2,
    num_cpus: float = 2,
    memory_bytes: int = 2 * 1024**3,
    num_gpus: float = 0,
) -> KubeRayJobRequest:
    return KubeRayJobRequest(
        entrypoint="python -m tributo.cli algo run --config execution.json",
        run_id="run-1",
        resource_profile=KubeRayResourceProfile(
            worker_count=worker_count,
            resources_per_worker=KubeRayWorkerResources(
                num_cpus=num_cpus,
                memory_bytes=memory_bytes,
                num_gpus=num_gpus,
                custom={"accelerator": 1},
            ),
            entrypoint_num_cpus=1,
            entrypoint_custom_resources={"submitter": 1},
        ),
        deployment=KubeRayDeploymentConfig(
            namespace="tributo-it",
            image="registry.example/tributo-ray:it-1",
            service_account_name="tributo-runner",
        ),
        metadata={"tributo.test": "resource-profile"},
    )


def test_manifest_separates_worker_and_entrypoint_resources() -> None:
    manifest = build_kuberay_rayjob_manifest(_request())

    assert manifest["apiVersion"] == "ray.io/v1"
    assert manifest["kind"] == "RayJob"
    assert manifest["metadata"]["namespace"] == "tributo-it"
    assert manifest["metadata"]["labels"]["app.kubernetes.io/managed-by"] == ("tributo")

    spec = manifest["spec"]
    assert spec["submissionMode"] == "K8sJobMode"
    assert spec["jobId"] == manifest["metadata"]["name"]
    assert spec["entrypointNumCpus"] == 1.0
    assert spec["entrypointResources"] == '{"submitter":1.0}'
    assert "entrypointMemory" not in spec

    cluster = spec["rayClusterSpec"]
    worker_group = cluster["workerGroupSpecs"][0]
    assert worker_group["replicas"] == 2
    assert worker_group["minReplicas"] == 2
    assert worker_group["maxReplicas"] == 2
    assert worker_group["rayStartParams"] == {
        "num-cpus": "2",
        "resources": '{"accelerator":1.0}',
    }
    worker_container = worker_group["template"]["spec"]["containers"][0]
    assert worker_container["resources"] == {
        "requests": {"cpu": "2", "memory": "2Gi"},
        "limits": {"cpu": "2", "memory": "2Gi"},
    }
    assert worker_group["template"]["spec"]["serviceAccountName"] == ("tributo-runner")
    assert (
        spec["submitterPodTemplate"]["spec"]["serviceAccountName"] == "tributo-runner"
    )
    assert cluster["headGroupSpec"]["rayStartParams"] == {"num-cpus": "1"}


def test_profile_digest_changes_when_worker_resources_change() -> None:
    first = _request(worker_count=1).resource_profile.digest()
    second = _request(worker_count=2).resource_profile.digest()
    third = _request(memory_bytes=4 * 1024**3).resource_profile.digest()

    assert len(first) == 64
    assert first != second
    assert first != third


def test_submission_identity_changes_when_executable_request_changes() -> None:
    first = build_kuberay_rayjob_manifest(_request())
    second = build_kuberay_rayjob_manifest(
        _request().model_copy(update={"entrypoint": "python another_job.py"})
    )

    assert first["metadata"]["name"] != second["metadata"]["name"]
    assert (
        first["spec"]["metadata"]["tributo.request_digest"]
        != second["spec"]["metadata"]["tributo.request_digest"]
    )


def test_manifest_carries_shared_pod_storage_and_environment() -> None:
    request = _request()
    deployment = request.deployment.model_copy(
        update={
            "pod_env": {"OMP_NUM_THREADS": "1"},
            "volumes": (
                {
                    "name": "shared",
                    "emptyDir": {},
                },
            ),
            "volume_mounts": (
                {
                    "name": "shared",
                    "mountPath": "/tmp/shared",
                },
            ),
        }
    )
    manifest = build_kuberay_rayjob_manifest(
        request.model_copy(update={"deployment": deployment})
    )

    head_container = manifest["spec"]["rayClusterSpec"]["headGroupSpec"]["template"][
        "spec"
    ]["containers"][0]
    assert head_container["env"] == [{"name": "OMP_NUM_THREADS", "value": "1"}]
    assert head_container["volumeMounts"] == [
        {"name": "shared", "mountPath": "/tmp/shared"}
    ]
    assert manifest["spec"]["rayClusterSpec"]["headGroupSpec"]["template"]["spec"][
        "volumes"
    ] == [{"name": "shared", "emptyDir": {}}]


def test_profile_rejects_reserved_custom_resource_names() -> None:
    with pytest.raises(ValueError, match="reserved Ray resource"):
        KubeRayWorkerResources(
            num_cpus=1,
            memory_bytes=1024,
            custom={"CPU": 1},
        )


def test_manifest_renders_whole_gpu_resources() -> None:
    manifest = build_kuberay_rayjob_manifest(_request(num_gpus=1))
    worker_group = manifest["spec"]["rayClusterSpec"]["workerGroupSpecs"][0]

    assert worker_group["rayStartParams"]["num-gpus"] == "1"
    assert worker_group["template"]["spec"]["containers"][0]["resources"] == {
        "requests": {"cpu": "2", "memory": "2Gi", "nvidia.com/gpu": "1"},
        "limits": {"cpu": "2", "memory": "2Gi", "nvidia.com/gpu": "1"},
    }


@pytest.mark.parametrize(
    "metadata", [{"tributo.request_digest": "secret"}, {"api_key": "secret"}]
)
def test_request_rejects_reserved_or_sensitive_metadata(
    metadata: dict[str, str],
) -> None:
    payload = _request().model_dump(mode="python")
    payload["metadata"] = metadata

    with pytest.raises(ValueError, match="metadata"):
        KubeRayJobRequest.model_validate(payload)


def test_existing_worker_resource_contract_preserves_optional_memory() -> None:
    resources = WorkerResources(num_cpus=2, memory_bytes=1024)

    assert resources.to_dict() == {
        "num_cpus": 2.0,
        "num_gpus": 0.0,
        "custom": {},
        "memory_bytes": 1024,
    }
    assert resources.scaled(2).memory_bytes == 2048
    assert WorkerResources().to_dict() == {
        "num_cpus": 1.0,
        "num_gpus": 0.0,
        "custom": {},
    }


def test_manifest_rejects_fractional_kubernetes_gpu() -> None:
    with pytest.raises(JobConfigurationError, match="whole numbers"):
        build_kuberay_rayjob_manifest(_request(num_gpus=0.5))


def test_submit_create_and_status_are_associated_with_ray_identities() -> None:
    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {
        "metadata": {"name": "created-name", "uid": "uid-1"},
        "status": {
            "jobId": "ray-job-1",
            "rayClusterName": "ray-cluster-1",
        },
    }
    api.get_namespaced_custom_object.return_value = {
        "metadata": {"uid": "uid-1"},
        "status": {
            "jobStatus": "SUCCEEDED",
            "jobDeploymentStatus": "Complete",
            "jobId": "ray-job-1",
            "rayClusterName": "ray-cluster-1",
        },
    }

    request = _request()
    submitter = KubeRayJobSubmitter(custom_objects_api=api)
    submission = submitter.submit(request)
    status = submitter.wait(submission, timeout=1, poll_interval=0.01)

    assert submission.name == "created-name"
    assert submission.uid == "uid-1"
    assert submission.ray_job_id == "ray-job-1"
    assert submission.ray_cluster_name == "ray-cluster-1"
    assert isinstance(status, KubeRayJobStatus)
    assert status.terminal
    assert status.ray_job_id == "ray-job-1"
    api.create_namespaced_custom_object.assert_called_once()


def test_wait_raises_typed_timeout_for_non_terminal_status() -> None:
    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {"metadata": {}}
    api.get_namespaced_custom_object.return_value = {"status": {}}
    submission = KubeRayJobSubmitter(custom_objects_api=api).submit(_request())

    with pytest.raises(JobTimeoutError, match="did not complete"):
        KubeRayJobSubmitter(custom_objects_api=api).wait(
            submission,
            timeout=0.01,
            poll_interval=0.01,
        )


def test_validation_failure_is_observable_without_waiting_for_timeout() -> None:
    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {"metadata": {}}
    api.get_namespaced_custom_object.return_value = {
        "status": {"jobDeploymentStatus": "ValidationFailed", "message": "invalid job"}
    }
    submitter = KubeRayJobSubmitter(custom_objects_api=api)
    status = submitter.wait(submitter.submit(_request()), timeout=1, poll_interval=0.01)
    assert status.terminal
    assert status.message == "invalid job"


@pytest.mark.parametrize("deployment_status", ["Running", "Retrying"])
def test_ray_failure_is_not_terminal_while_kuberay_can_retry(
    deployment_status: str,
) -> None:
    status = KubeRayJobStatus(
        namespace="ns",
        name="job",
        job_status="FAILED",
        job_deployment_status=deployment_status,
    )
    assert not status.terminal


def test_wait_continues_through_kuberay_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {"metadata": {}}
    api.get_namespaced_custom_object.side_effect = [
        {"status": {"jobStatus": "FAILED", "jobDeploymentStatus": "Retrying"}},
        {"status": {"jobStatus": "SUCCEEDED", "jobDeploymentStatus": "Complete"}},
    ]
    monkeypatch.setattr("tributo.kuberay_submission.time.sleep", lambda _: None)
    submitter = KubeRayJobSubmitter(custom_objects_api=api)
    status = submitter.wait(submitter.submit(_request()), timeout=1, poll_interval=0.01)
    assert status.job_status == "SUCCEEDED"


def test_submit_reconciles_same_profile_after_conflict() -> None:
    class ConflictError(Exception):
        status = 409

    api = MagicMock()
    api.create_namespaced_custom_object.side_effect = ConflictError()
    request = _request()
    manifest = build_kuberay_rayjob_manifest(request)
    api.get_namespaced_custom_object.return_value = {
        "metadata": {
            "name": manifest["metadata"]["name"],
            "labels": manifest["metadata"]["labels"],
            "annotations": manifest["metadata"]["annotations"],
        }
    }

    submission = KubeRayJobSubmitter(custom_objects_api=api).submit(request)

    assert submission.submission_id == manifest["spec"]["jobId"]
    api.get_namespaced_custom_object.assert_called_once()


def test_submit_rejects_existing_rayjob_being_deleted() -> None:
    class ConflictError(Exception):
        status = 409

    api = MagicMock()
    api.create_namespaced_custom_object.side_effect = ConflictError()
    existing = build_kuberay_rayjob_manifest(_request())
    existing["metadata"]["deletionTimestamp"] = "2026-01-01T00:00:00Z"
    api.get_namespaced_custom_object.return_value = existing

    with pytest.raises(JobSubmissionError, match="being deleted"):
        KubeRayJobSubmitter(custom_objects_api=api).submit(_request())


@pytest.mark.parametrize("first_explicit", [False, True])
def test_submit_reconciles_auto_and_matching_explicit_digest(
    first_explicit: bool,
) -> None:
    class ConflictError(Exception):
        status = 409

    automatic = _request()
    digest = build_kuberay_rayjob_manifest(automatic)["spec"]["metadata"][
        "tributo.request_digest"
    ]
    explicit = automatic.model_copy(update={"request_digest": digest})
    first, retry = (explicit, automatic) if first_explicit else (automatic, explicit)
    existing = build_kuberay_rayjob_manifest(first)
    assert (
        build_kuberay_rayjob_manifest(retry)["metadata"]["name"]
        == existing["metadata"]["name"]
    )
    api = MagicMock()
    api.create_namespaced_custom_object.side_effect = ConflictError()
    api.get_namespaced_custom_object.return_value = existing

    result = KubeRayJobSubmitter(custom_objects_api=api).submit(retry)

    assert result.name == existing["metadata"]["name"]


def test_submit_reconciles_legacy_rayjob_without_content_annotation() -> None:
    class ConflictError(Exception):
        status = 409

    request = _request()
    existing = build_kuberay_rayjob_manifest(request)
    existing["metadata"].pop("annotations")
    api = MagicMock()
    api.create_namespaced_custom_object.side_effect = ConflictError()
    api.get_namespaced_custom_object.return_value = existing

    result = KubeRayJobSubmitter(custom_objects_api=api).submit(request)

    assert result.name == existing["metadata"]["name"]


def test_submit_rejects_legacy_rayjob_with_different_request_digest() -> None:
    class ConflictError(Exception):
        status = 409

    existing = build_kuberay_rayjob_manifest(_request())
    existing["metadata"].pop("annotations")
    existing["spec"]["metadata"]["tributo.request_digest"] = "different"
    api = MagicMock()
    api.create_namespaced_custom_object.side_effect = ConflictError()
    api.get_namespaced_custom_object.return_value = existing

    with pytest.raises(JobSubmissionError, match="different request"):
        KubeRayJobSubmitter(custom_objects_api=api).submit(_request())


def test_submit_rejects_conflict_with_different_resource_profile() -> None:
    class ConflictError(Exception):
        status = 409

    api = MagicMock()
    api.create_namespaced_custom_object.side_effect = ConflictError()
    api.get_namespaced_custom_object.return_value = {
        "metadata": {"labels": {"tributo.io/resource-profile": "different"}}
    }

    with pytest.raises(JobSubmissionError, match="different resource profile"):
        KubeRayJobSubmitter(custom_objects_api=api).submit(_request())


def test_validate_submission_resources_checks_observed_raycluster() -> None:
    api = MagicMock()
    request = _request()
    manifest = build_kuberay_rayjob_manifest(request)
    api.create_namespaced_custom_object.return_value = {
        "metadata": {"name": manifest["metadata"]["name"]},
        "status": {"rayClusterName": "ray-cluster-1"},
    }
    api.get_namespaced_custom_object.return_value = {
        "spec": manifest["spec"]["rayClusterSpec"]
    }
    submitter = KubeRayJobSubmitter(custom_objects_api=api)
    submission = submitter.submit(request)

    submitter.validate_submission_resources(request, submission)
    assert api.get_namespaced_custom_object.call_args.args[3] == "rayclusters"


def test_validate_submission_resources_rejects_observed_worker_drift() -> None:
    api = MagicMock()
    request = _request()
    manifest = build_kuberay_rayjob_manifest(request)
    observed_spec = json.loads(json.dumps(manifest["spec"]["rayClusterSpec"]))
    observed_spec["workerGroupSpecs"][0]["replicas"] = 1
    api.create_namespaced_custom_object.return_value = {
        "metadata": {"name": manifest["metadata"]["name"]},
        "status": {"rayClusterName": "ray-cluster-1"},
    }
    api.get_namespaced_custom_object.return_value = {"spec": observed_spec}
    submitter = KubeRayJobSubmitter(custom_objects_api=api)
    submission = submitter.submit(request)

    with pytest.raises(JobExecutionError, match="do not match"):
        submitter.validate_submission_resources(request, submission)


def test_cleanup_is_scoped_to_the_submitted_rayjob() -> None:
    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {"metadata": {}}
    request = _request()
    submitter = KubeRayJobSubmitter(custom_objects_api=api)
    submission = submitter.submit(request)

    assert submitter.cleanup(submission) is True
    delete_args = api.delete_namespaced_custom_object.call_args.args
    delete_kwargs = api.delete_namespaced_custom_object.call_args.kwargs
    assert delete_kwargs["body"] == {"propagationPolicy": "Foreground"}
    assert delete_args[2] == "tributo-it"
    assert delete_args[4] == submission.name


def test_wait_deleted_confirms_rayjob_disappearance() -> None:
    class NotFoundError(Exception):
        status = 404

    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {"metadata": {}}
    api.get_namespaced_custom_object.side_effect = NotFoundError()
    request = _request()
    submitter = KubeRayJobSubmitter(custom_objects_api=api)
    submission = submitter.submit(request)

    submitter.wait_deleted(submission, timeout=1, poll_interval=0.01)


def test_old_submission_cannot_observe_replacement_rayjob() -> None:
    api = MagicMock()
    core = MagicMock()
    api.create_namespaced_custom_object.return_value = {"metadata": {"uid": "old"}}
    api.get_namespaced_custom_object.return_value = {
        "metadata": {"uid": "new"},
        "status": {"jobStatus": "SUCCEEDED"},
    }
    submitter = KubeRayJobSubmitter(custom_objects_api=api, core_api=core)
    submission = submitter.submit(_request()).model_copy(
        update={"ray_cluster_name": "old-cluster"}
    )

    with pytest.raises(JobExecutionError, match="no longer exists"):
        submitter.wait(submission, timeout=1, poll_interval=0.01)
    with pytest.raises(JobExecutionError, match="no longer exists"):
        submitter.get_logs(submission)
    core.list_namespaced_pod.assert_not_called()
    with pytest.raises(JobExecutionError, match="no longer exists"):
        submitter.get_ray_cluster(submission)
    assert all(
        call.args[3] == "rayjobs"
        for call in api.get_namespaced_custom_object.call_args_list
    )
    submitter.wait_deleted(submission, timeout=1, poll_interval=0.01)


@pytest.mark.parametrize("observed_uid", ["old", None])
def test_submission_uid_status_and_deletion_observation(
    observed_uid: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class NotFoundError(Exception):
        status = 404

    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {"metadata": {"uid": "old"}}
    obj = {"metadata": {"uid": observed_uid}, "status": {"jobStatus": "SUCCEEDED"}}
    api.get_namespaced_custom_object.return_value = obj
    submitter = KubeRayJobSubmitter(custom_objects_api=api)
    submission = submitter.submit(_request())
    if observed_uid is None:
        with pytest.raises(JobExecutionError, match="no observed UID"):
            submitter.get_status(submission)
        with pytest.raises(JobExecutionError, match="no observed UID"):
            submitter.wait_deleted(submission, timeout=1, poll_interval=0.01)
    else:
        assert submitter.get_status(submission).job_status == "SUCCEEDED"
        api.get_namespaced_custom_object.side_effect = [obj, NotFoundError()]
        monkeypatch.setattr("tributo.kuberay_submission.time.sleep", lambda _: None)
        submitter.wait_deleted(submission, timeout=1, poll_interval=0.01)
        assert api.get_namespaced_custom_object.call_count == 3


def test_submission_without_uid_preserves_name_based_observation() -> None:
    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {"metadata": {}}
    api.get_namespaced_custom_object.return_value = {
        "metadata": {"uid": "new"},
        "status": {"jobStatus": "SUCCEEDED"},
    }
    submitter = KubeRayJobSubmitter(custom_objects_api=api)
    submission = submitter.submit(_request())
    assert submitter.get_status(submission).job_status == "SUCCEEDED"
    with pytest.raises(JobTimeoutError):
        submitter.wait_deleted(submission, timeout=0.001, poll_interval=0.001)


@pytest.mark.parametrize("uid", [None, "uid-1"])
@pytest.mark.parametrize("has_pod", [False, True])
def test_get_logs_reads_only_submitter_pods_for_the_rayjob(
    uid: str | None, has_pod: bool
) -> None:
    custom_api = MagicMock()
    custom_api.create_namespaced_custom_object.return_value = {"metadata": {"uid": uid}}
    custom_api.get_namespaced_custom_object.return_value = {"metadata": {"uid": uid}}
    core_api = MagicMock()
    core_api.list_namespaced_pod.return_value.items = (
        [
            type(
                "Pod",
                (),
                {"metadata": type("Metadata", (), {"name": "submitter-pod"})()},
            )()
        ]
        if has_pod
        else []
    )
    core_api.read_namespaced_pod_log.return_value = 'RESULT: {"status": "succeeded"}'
    request = _request()
    submitter = KubeRayJobSubmitter(
        custom_objects_api=custom_api,
        core_api=core_api,
    )
    submission = submitter.submit(request)

    assert submitter.get_logs(submission) == (
        'RESULT: {"status": "succeeded"}' if has_pod else ""
    )
    assert custom_api.get_namespaced_custom_object.call_count == (2 if uid else 0)
    core_api.list_namespaced_pod.assert_called_once_with(
        "tributo-it",
        label_selector=f"job-name={submission.name}",
    )


@pytest.mark.parametrize("has_pod", [False, True])
def test_get_logs_rejects_replacement_during_read(has_pod: bool) -> None:
    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {"metadata": {"uid": "old"}}
    api.get_namespaced_custom_object.side_effect = [
        {"metadata": {"uid": "old"}},
        {"metadata": {"uid": "new"}},
    ]
    core = MagicMock()
    core.list_namespaced_pod.return_value.items = (
        [{"metadata": {"name": "replacement-pod"}}] if has_pod else []
    )
    core.read_namespaced_pod_log.return_value = "replacement output"
    submitter = KubeRayJobSubmitter(custom_objects_api=api, core_api=core)
    submission = submitter.submit(_request())

    with pytest.raises(JobExecutionError, match="no longer exists"):
        submitter.get_logs(submission)
    assert api.get_namespaced_custom_object.call_count == 2
    core.list_namespaced_pod.assert_called_once()
    assert core.read_namespaced_pod_log.call_count == (1 if has_pod else 0)


def test_get_logs_rejects_deletion_during_read() -> None:
    class NotFoundError(Exception):
        status = 404

    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {"metadata": {"uid": "old"}}
    api.get_namespaced_custom_object.side_effect = [
        {"metadata": {"uid": "old"}},
        NotFoundError(),
    ]
    core = MagicMock()
    core.list_namespaced_pod.return_value.items = [{"metadata": {"name": "pod"}}]
    core.read_namespaced_pod_log.return_value = "job output"
    submitter = KubeRayJobSubmitter(custom_objects_api=api, core_api=core)
    submission = submitter.submit(_request())

    with pytest.raises(JobExecutionError, match="failed to read KubeRay object"):
        submitter.get_logs(submission)


@pytest.mark.parametrize("cached", [False, True])
def test_get_ray_cluster_checks_submission_uid(cached: bool) -> None:
    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {"metadata": {"uid": "uid-1"}}
    api.get_namespaced_custom_object.side_effect = [
        {"metadata": {"uid": "uid-1"}, "status": {"rayClusterName": "cluster-1"}},
        {"metadata": {"name": "cluster-1"}},
    ]
    submitter = KubeRayJobSubmitter(custom_objects_api=api)
    submission = submitter.submit(_request())
    if cached:
        submission = submission.model_copy(update={"ray_cluster_name": "old-cluster"})

    assert submitter.get_ray_cluster(submission)["metadata"]["name"] == "cluster-1"
    assert [
        call.args[3] for call in api.get_namespaced_custom_object.call_args_list
    ] == [
        "rayjobs",
        "rayclusters",
    ]
    assert api.get_namespaced_custom_object.call_args.args[4] == "cluster-1"


def test_get_ray_cluster_does_not_reuse_stale_name_when_status_is_empty() -> None:
    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {
        "metadata": {"uid": "uid-1"},
        "status": {"rayClusterName": "old-cluster"},
    }
    api.get_namespaced_custom_object.return_value = {"metadata": {"uid": "uid-1"}}
    submitter = KubeRayJobSubmitter(custom_objects_api=api)
    submission = submitter.submit(_request())

    with pytest.raises(JobExecutionError, match="no RayCluster identity"):
        submitter.get_ray_cluster(submission)
    assert api.get_namespaced_custom_object.call_count == 1
    assert api.get_namespaced_custom_object.call_args.args[3] == "rayjobs"


def test_native_manifest_preserves_kuberay_fields_and_input() -> None:
    manifest = {
        "apiVersion": "ray.io/v1",
        "kind": "RayJob",
        "metadata": {"name": "native-job", "namespace": "tributo-it"},
        "spec": {
            "entrypoint": "python train.py",
            "rayClusterSpec": {
                "enableInTreeAutoscaling": True,
                "workerGroupSpecs": [
                    {"groupName": "cpu", "minReplicas": 0, "maxReplicas": 4},
                    {"groupName": "gpu", "minReplicas": 0, "maxReplicas": 2},
                ],
            },
        },
    }
    original = json.loads(json.dumps(manifest))
    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {"metadata": {"uid": "uid-1"}}
    submitter = KubeRayJobSubmitter(custom_objects_api=api)

    submission = submitter.submit_manifest(manifest, run_id="run-1")

    submitted = api.create_namespaced_custom_object.call_args.args[4]
    assert manifest == original
    assert submitted["spec"] == original["spec"]
    assert submitted["metadata"]["annotations"]["tributo.io/native-request-sha256"]
    assert submission.uid == "uid-1"
    assert submission.submission_id is None
    assert submission.resource_profile_digest is None
    assert submission.request_digest


def test_native_manifest_conflict_requires_same_request() -> None:
    class ConflictError(Exception):
        status = 409

    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {"metadata": {}}
    request = {
        "apiVersion": "ray.io/v1",
        "kind": "RayJob",
        "metadata": {"name": "native-job", "namespace": "tributo-it"},
        "spec": {"entrypoint": "python train.py"},
    }
    submitter = KubeRayJobSubmitter(custom_objects_api=api)
    submitter.submit_manifest(request, run_id="run-1")
    created = api.create_namespaced_custom_object.call_args.args[4]
    api.create_namespaced_custom_object.side_effect = ConflictError()
    api.get_namespaced_custom_object.return_value = created
    submitter.submit_manifest(request, run_id="run-1")
    changed = json.loads(json.dumps(request))
    changed["spec"]["entrypoint"] = "python other.py"
    with pytest.raises(JobSubmissionError, match="different request"):
        submitter.submit_manifest(changed, run_id="run-1")


def test_native_manifest_rejects_existing_rayjob_being_deleted() -> None:
    class ConflictError(Exception):
        status = 409

    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {"metadata": {}}
    manifest = {
        "apiVersion": "ray.io/v1",
        "kind": "RayJob",
        "metadata": {"name": "native-job", "namespace": "tributo-it"},
        "spec": {"entrypoint": "python train.py"},
    }
    submitter = KubeRayJobSubmitter(custom_objects_api=api)
    submitter.submit_manifest(manifest, run_id="run-1")
    existing = api.create_namespaced_custom_object.call_args.args[4]
    existing["metadata"]["deletionTimestamp"] = "2026-01-01T00:00:00Z"
    api.create_namespaced_custom_object.side_effect = ConflictError()
    api.get_namespaced_custom_object.return_value = existing

    with pytest.raises(JobSubmissionError, match="being deleted"):
        submitter.submit_manifest(manifest, run_id="run-1")


def test_native_submission_preserves_explicit_job_id() -> None:
    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {"metadata": {}}
    manifest = {
        "apiVersion": "ray.io/v1",
        "kind": "RayJob",
        "metadata": {"name": "native-job", "namespace": "tributo-it"},
        "spec": {"entrypoint": "python train.py", "jobId": "ray-job-id"},
    }
    submission = KubeRayJobSubmitter(custom_objects_api=api).submit_manifest(
        manifest, run_id="run-1"
    )
    assert submission.submission_id == "ray-job-id"
    assert (
        api.create_namespaced_custom_object.call_args.args[4]["spec"]
        == manifest["spec"]
    )


def test_cleanup_uses_object_uid_when_available() -> None:
    api = MagicMock()
    api.create_namespaced_custom_object.return_value = {"metadata": {"uid": "uid-1"}}
    submitter = KubeRayJobSubmitter(custom_objects_api=api)
    submission = submitter.submit(_request())
    submitter.cleanup(submission)
    assert api.delete_namespaced_custom_object.call_args.kwargs["body"][
        "preconditions"
    ] == {"uid": "uid-1"}


def test_conflict_rejects_changed_request_with_explicit_digest() -> None:
    class ConflictError(Exception):
        status = 409

    first = _request().model_copy(update={"request_digest": "a" * 64})
    changed = first.model_copy(update={"entrypoint": "python other.py"})
    api = MagicMock()
    api.create_namespaced_custom_object.side_effect = ConflictError()
    api.get_namespaced_custom_object.return_value = build_kuberay_rayjob_manifest(first)
    with pytest.raises(JobSubmissionError, match="different request"):
        KubeRayJobSubmitter(custom_objects_api=api).submit(changed)


@pytest.mark.parametrize(
    "manifest",
    [
        {"apiVersion": "ray.io/v1", "kind": "RayCluster", "metadata": {}, "spec": {}},
        {"apiVersion": "ray.io/v1", "kind": "RayJob", "metadata": {}, "spec": {}},
        {
            "apiVersion": "ray.io/v1",
            "kind": "RayJob",
            "metadata": {
                "name": "job",
                "namespace": "ns",
                "annotations": {"tributo.io/native-request-sha256": "pretend"},
            },
            "spec": {},
        },
    ],
)
def test_native_manifest_rejects_invalid_identity(manifest: dict) -> None:
    api = MagicMock()
    with pytest.raises(JobConfigurationError):
        KubeRayJobSubmitter(custom_objects_api=api).submit_manifest(
            manifest, run_id="run"
        )
    api.create_namespaced_custom_object.assert_not_called()
