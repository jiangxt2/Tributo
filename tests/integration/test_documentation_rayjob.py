"""Run the released documentation case on the owned Kind cluster."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from tributo.kuberay_submission import KubeRayJobSubmitter

pytestmark = pytest.mark.integration

EXAMPLES = Path(__file__).resolve().parents[2] / "docs" / "examples" / "doc_code"


@pytest.mark.timeout(600)
def test_documented_classification_rayjob() -> None:
    from kubernetes import client, config

    namespace = os.environ["TRIBUTO_KUBERAY_NAMESPACE"]
    image = os.environ["TRIBUTO_KUBERAY_TEST_IMAGE"]
    evidence = Path(os.environ["TRIBUTO_KUBERAY_EVIDENCE_DIR"])
    config.load_kube_config()
    core = client.CoreV1Api()
    submitter = KubeRayJobSubmitter(
        custom_objects_api=client.CustomObjectsApi(), core_api=core
    )
    core.create_namespaced_config_map(
        namespace,
        {
            "metadata": {"name": "tributo-classification-code"},
            "data": {
                "classification_case.py": (
                    EXAMPLES / "classification_case.py"
                ).read_text(encoding="utf-8")
            },
        },
    )
    # The single-node Kind environment provides a local shared volume. The
    # documented RayJob uses an ordinary PVC on any Kubernetes deployment.
    core.create_persistent_volume(
        {
            "metadata": {"name": namespace},
            "spec": {
                "accessModes": ["ReadWriteMany"],
                "capacity": {"storage": "1Gi"},
                "persistentVolumeReclaimPolicy": "Retain",
                "storageClassName": "",
                "hostPath": {"path": f"/tmp/{namespace}", "type": "DirectoryOrCreate"},
            },
        }
    )
    core.create_namespaced_persistent_volume_claim(
        namespace,
        {
            "metadata": {"name": "tributo-classification"},
            "spec": {
                "accessModes": ["ReadWriteMany"],
                "resources": {"requests": {"storage": "1Gi"}},
                "storageClassName": "",
                "volumeName": namespace,
            },
        },
    )
    core.create_namespaced_pod(
        namespace,
        {
            "metadata": {"name": "classification-results"},
            "spec": {
                "containers": [
                    {
                        "name": "reader",
                        "image": image,
                        "imagePullPolicy": "Never",
                        "command": ["sh", "-ec", "chown 1000:100 /shared; sleep 1800"],
                        "securityContext": {"runAsUser": 0},
                        "volumeMounts": [{"name": "results", "mountPath": "/shared"}],
                    }
                ],
                "volumes": [
                    {
                        "name": "results",
                        "persistentVolumeClaim": {
                            "claimName": "tributo-classification"
                        },
                    }
                ],
            },
        },
    )
    kube = ["kubectl", "-n", namespace]
    subprocess.run(
        [
            *kube,
            "wait",
            "--for=condition=Ready",
            "pod/classification-results",
            "--timeout=120s",
        ],
        check=True,
        timeout=130,
    )

    manifest = yaml.safe_load(
        (EXAMPLES / "classification_rayjob.yaml").read_text(encoding="utf-8")
    )
    manifest["metadata"]["namespace"] = namespace
    spec = manifest["spec"]
    cluster = spec["rayClusterSpec"]
    for group in (cluster["headGroupSpec"], *cluster["workerGroupSpecs"]):
        container = group["template"]["spec"]["containers"][0]
        container.update(image=image, imagePullPolicy="Never")
    spec["submitterPodTemplate"] = {
        "spec": {
            "restartPolicy": "Never",
            "containers": [
                {"name": "rayjob-submitter", "image": image, "imagePullPolicy": "Never"}
            ],
        }
    }
    submission = submitter.submit_manifest(manifest, run_id=namespace)
    status = submitter.wait(submission, timeout=540, poll_interval=5)
    logs = submitter.get_logs(submission)
    (evidence / "classification-rayjob.log").write_text(logs, encoding="utf-8")
    assert status.job_status == "SUCCEEDED", f"{status}: {logs}"

    summaries = {}
    for name in (
        "best-parameters",
        "training-result",
        "prediction-result",
        "serving-result",
    ):
        result = subprocess.run(
            [
                *kube,
                "exec",
                "classification-results",
                "--",
                "cat",
                f"/shared/tributo-classifier/{name}.json",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        ).stdout
        (evidence / f"{name}.json").write_text(result, encoding="utf-8")
        summaries[name] = json.loads(result)
    training = summaries["training-result"]
    assert training["tributo"] == "2.0.0"
    assert training["execution_receipt"]["cross_node"] is True
    assert summaries["best-parameters"]["model.max_depth"] in (2, 3)
    assert summaries["prediction-result"]["rows"] == 128
    assert summaries["serving-result"]["bundle_id"] == training["bundle_id"]

    reader = yaml.safe_load(
        (EXAMPLES / "classification_results.yaml").read_text(encoding="utf-8")
    )
    reader["spec"]["containers"][0].update(image=image, imagePullPolicy="Never")
    core.create_namespaced_pod(namespace, reader)
    subprocess.run(
        [
            *kube,
            "wait",
            "--for=jsonpath={.status.phase}=Succeeded",
            "pod/tributo-classification-results",
            "--timeout=60s",
        ],
        check=True,
        timeout=70,
    )
    reader_logs = core.read_namespaced_pod_log(
        "tributo-classification-results", namespace
    )
    assert training["bundle_id"] in reader_logs
    (evidence / "classification-results.log").write_text(reader_logs, encoding="utf-8")
