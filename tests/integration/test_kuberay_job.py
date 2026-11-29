"""Exercise Tributo with an owned Kind and KubeRay test cluster."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pytest

from tributo._common.runtime_versions import SUPPORTED_RAY_VERSION
from tributo.kuberay_submission import KubeRayJobSubmitter

pytestmark = pytest.mark.integration


def _capture_pod_logs(core: Any, namespace: str, prefix: str) -> None:
    """Capture owned Pod logs before RayJob deletion removes the Pods."""
    evidence = Path(os.environ["TRIBUTO_KUBERAY_EVIDENCE_DIR"])
    try:
        for pod in core.list_namespaced_pod(namespace).items:
            name = pod.metadata.name
            try:
                logs = core.read_namespaced_pod_log(name, namespace)
                (evidence / f"{prefix}-{name}.log").write_text(logs, encoding="utf-8")
            except Exception as exc:
                print(f"Could not capture {name} logs: {type(exc).__name__}")
    except Exception as exc:
        print(f"Could not list test Pods: {type(exc).__name__}")


def _pod(image: str, name: str, cpus: int, memory: str) -> dict[str, Any]:
    resources = {"cpu": str(cpus), "memory": memory}
    return {
        "spec": {
            "containers": [
                {
                    "name": name,
                    "image": image,
                    "imagePullPolicy": "Never",
                    "resources": {"requests": resources, "limits": dict(resources)},
                }
            ]
        }
    }


def _rayjob_manifest(
    image: str,
    namespace: str,
    worker_count: int,
    *,
    head_cpus: int = 1,
    head_memory: str = "4Gi",
    worker_cpus: int = 1,
    worker_memory: str = "2Gi",
) -> dict[str, Any]:
    return {
        "apiVersion": "ray.io/v1",
        "kind": "RayJob",
        "metadata": {
            "name": f"tributo-integration-{worker_count}",
            "namespace": namespace,
        },
        "spec": {
            "entrypoint": (
                "python /workspace/tributo-src/tests/integrations/jobs/"
                f"kuberay_workload.py {worker_count}"
            ),
            "shutdownAfterJobFinishes": False,
            "preRunningDeadlineSeconds": 300,
            "submissionMode": "K8sJobMode",
            "submitterPodTemplate": {
                "spec": {
                    "restartPolicy": "Never",
                    "containers": [
                        {
                            "name": "rayjob-submitter",
                            "image": image,
                            "imagePullPolicy": "Never",
                        }
                    ],
                }
            },
            "entrypointNumCpus": 0,
            "rayClusterSpec": {
                "rayVersion": SUPPORTED_RAY_VERSION,
                "headGroupSpec": {
                    "rayStartParams": {"num-cpus": str(head_cpus)},
                    "template": _pod(image, "ray-head", head_cpus, head_memory),
                },
                "workerGroupSpecs": [
                    {
                        "groupName": "workers",
                        "replicas": worker_count,
                        "minReplicas": worker_count,
                        "maxReplicas": worker_count,
                        "rayStartParams": {"num-cpus": str(worker_cpus)},
                        "template": _pod(
                            image, "ray-worker", worker_cpus, worker_memory
                        ),
                    }
                ],
            },
        },
    }


@pytest.mark.parametrize(
    "worker_count", [pytest.param(2, id="workers-2"), pytest.param(3, id="workers-3")]
)
def test_native_rayjob_submission(worker_count: int) -> None:
    from kubernetes import client, config
    from kubernetes.client.exceptions import ApiException
    from kubernetes.utils.quantity import parse_quantity

    image = os.environ["TRIBUTO_KUBERAY_TEST_IMAGE"]
    namespace = os.environ["TRIBUTO_KUBERAY_NAMESPACE"]
    config.load_kube_config()
    api = client.CustomObjectsApi()
    core = client.CoreV1Api()
    submitter = KubeRayJobSubmitter(custom_objects_api=api, core_api=core)
    head_cpus = int(os.environ.get("TRIBUTO_KUBERAY_HEAD_CPUS", "1"))
    head_memory = os.environ.get("TRIBUTO_KUBERAY_HEAD_MEMORY", "4Gi")
    worker_cpus = int(os.environ.get("TRIBUTO_KUBERAY_WORKER_CPUS", "1"))
    worker_memory = os.environ.get("TRIBUTO_KUBERAY_WORKER_MEMORY", "2Gi")
    manifest = _rayjob_manifest(
        image,
        namespace,
        worker_count,
        head_cpus=head_cpus,
        head_memory=head_memory,
        worker_cpus=worker_cpus,
        worker_memory=worker_memory,
    )
    submission = submitter.submit_manifest(manifest, run_id=namespace)
    cluster_name = None
    try:
        status = submitter.wait(submission, timeout=1200, poll_interval=5)
        deadline = time.monotonic() + 60
        logs = ""
        while time.monotonic() < deadline:
            logs = submitter.get_logs(submission)
            if (
                "TRIBUTO_KUBERAY_SUBMISSION_OK" in logs
                or status.job_status != "SUCCEEDED"
            ):
                break
            time.sleep(2)
        assert status.job_status == "SUCCEEDED", f"{status}: {logs}"
        assert "TRIBUTO_KUBERAY_SUBMISSION_OK" in logs
        cluster_name = status.ray_cluster_name
        assert cluster_name
        cluster = submitter.get_ray_cluster(submission)
        head = cluster["spec"]["headGroupSpec"]
        assert parse_quantity(
            head["template"]["spec"]["containers"][0]["resources"]["requests"]["cpu"]
        ) == parse_quantity(str(head_cpus))
        assert parse_quantity(
            head["template"]["spec"]["containers"][0]["resources"]["requests"]["memory"]
        ) == parse_quantity(head_memory)
        group = cluster["spec"]["workerGroupSpecs"][0]
        assert group["replicas"] == worker_count
        resources = group["template"]["spec"]["containers"][0]["resources"]["requests"]
        assert parse_quantity(resources["cpu"]) == parse_quantity(str(worker_cpus))
        assert parse_quantity(resources["memory"]) == parse_quantity(worker_memory)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            pods = core.list_namespaced_pod(
                namespace,
                label_selector=f"ray.io/cluster={cluster_name},ray.io/node-type=worker",
            ).items
            ready = [
                pod
                for pod in pods
                if any(
                    condition.type == "Ready" and condition.status == "True"
                    for condition in (pod.status.conditions or [])
                )
            ]
            if len(ready) == worker_count and len(pods) == worker_count:
                break
            time.sleep(2)
        else:
            pytest.fail(f"expected {worker_count} ready Ray worker Pods")
    finally:
        _capture_pod_logs(core, namespace, "workload")
        submitter.cleanup(submission)
        submitter.wait_deleted(submission, timeout=180)
        if cluster_name:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                try:
                    api.get_namespaced_custom_object(
                        "ray.io", "v1", namespace, "rayclusters", cluster_name
                    )
                except ApiException as exc:
                    if exc.status == 404:
                        break
                    raise
                time.sleep(2)
            else:
                pytest.fail("RayCluster remained after RayJob deletion")
