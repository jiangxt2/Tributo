"""Black-box CPU workflow for scripts/run_studio_image_it.sh."""

import json
import os
import re
import secrets
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

pytestmark = [pytest.mark.manual_it, pytest.mark.timeout(1080)]


def docker(*args: str) -> str:
    return subprocess.check_output(["docker", *args], timeout=90, text=True).strip()


def raylet_running(container: str) -> bool:
    # Docker uses the PID column to filter the host process list by container.
    return "raylet" in docker("top", container, "-eo", "pid,comm").split()


@contextmanager
def studio(name: str) -> Iterator[tuple[httpx.Client, str]]:
    directory = Path(os.environ["TRIBUTO_STUDIO_IT_DIR"])
    token = secrets.token_urlsafe()
    with pytest.MonkeyPatch.context() as env:
        env.setenv("TRIBUTO_STUDIO_TOKEN", token)
        container = docker(
            "run",
            "--detach",
            "--pull=never",
            "--init",
            "--shm-size=2g",
            "--cidfile",
            str(directory / f"{name}.cid"),
            "--network",
            os.environ["TRIBUTO_STUDIO_IT_NETWORK"],
            "--volume",
            os.environ["TRIBUTO_STUDIO_IT_VOLUME"] + ":/data",
            "--publish",
            "127.0.0.1::8080",
            "--env",
            "TRIBUTO_STUDIO_TOKEN",
            os.environ["TRIBUTO_STUDIO_IT_IMAGE"],
        )
    ports = json.loads(
        docker("inspect", "-f", "{{json .NetworkSettings.Ports}}", container)
    )
    assert set(ports) == {"8080/tcp"}
    (binding,) = ports["8080/tcp"]
    assert binding["HostIp"] == "127.0.0.1"
    assert docker("exec", container, "id", "-u") != "0"
    origin = "http://127.0.0.1:" + binding["HostPort"]
    with httpx.Client(base_url=origin, timeout=90, trust_env=False) as client:
        deadline = time.monotonic() + 90
        while True:
            try:
                response = client.get("/api/session", timeout=2)
                break
            except httpx.TransportError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)
        assert response.raise_for_status().json() == {"local_preview": False}
        index = client.get("/").raise_for_status().text
        asset = re.search(r'src="(/assets/[^"]+\.js)"', index)
        assert asset and client.get(asset[1]).raise_for_status().content
        assert client.get("/api/capabilities").status_code == 401
        client.headers.update({"Authorization": f"Bearer {token}", "Origin": origin})
        assert (
            client.get("/api/capabilities").raise_for_status().json()["local_examples"]
        )
        yield client, container
    docker("stop", "--time", "45", container)
    assert docker("inspect", "-f", "{{.State.ExitCode}}", container) in {"0", "143"}


def run_job(client, path, request):
    endpoint = f"/api/platform/{path}"
    submitted = client.post(endpoint, json=request).raise_for_status().json()
    url = f"{endpoint}/{submitted['id']}"
    deadline = time.monotonic() + 360
    while True:
        attempt = client.get(url).raise_for_status().json()["attempts"][0]
        state = attempt["state"]
        if state == "succeeded":
            print(f"{path} {submitted['id']} succeeded: {attempt['submission_id']}")
            return url, attempt
        if (
            state in {"failed", "cancelled", "result_unconfirmed"}
            or time.monotonic() >= deadline
        ):
            pytest.fail(f"{url}: {state} ({attempt['diagnostic']})")
        time.sleep(2)


def registered_model(client, attempt_id):
    deadline = time.monotonic() + 30
    while True:
        versions = (
            client.get("/api/platform/models").raise_for_status().json()["versions"]
        )
        for version in versions:
            if version["attempt_id"] == attempt_id:
                return version
        if time.monotonic() >= deadline:
            pytest.fail("Studio did not register the example Bundle")
        time.sleep(1)


def prediction_request(model, revision):
    (features,) = model["input_signature"]["input_fields"]
    outputs = model["output_signature"]["output_fields"]
    return {
        "request_key": uuid4().hex,
        "profile_revision": revision,
        "model_version": model["id"],
        "input_path": model["example"]["path"],
        "input_binding": {
            "tensors": [
                {
                    "tensor_name": features["name"],
                    "columns": model["example"]["features"],
                    "dtype": features["dtype"],
                    "single_column_mode": "vector",
                }
            ],
            "passthrough_columns": ["row_id"],
        },
        "output_binding": {
            "tensors": [
                {
                    "tensor_name": field["name"],
                    "column": field["name"],
                    "semantic": "tensor",
                }
                for field in outputs
            ],
        },
    }


def test_studio_image():
    with studio("initial") as (client, container):
        profiles = client.get("/api/platform/profiles").raise_for_status().json()
        revision = profiles[0]["revision"]
        example = (
            client.post("/api/examples/logistic_regression").raise_for_status().json()
        )
        request = {
            "profile_revision": revision,
            "algorithm": "logistic_regression",
            "example": True,
            "config": example["config"],
            "sdk_inputs": example["inputs"],
            "workers": 1,
            "cpus_per_worker": 1,
            "request_key": uuid4().hex,
        }
        checked = client.post("/api/platform/runs/validate", json=request)
        assert checked.raise_for_status().json()["valid"]
        assert not raylet_running(container)
        train_url, train = run_job(client, "runs", request)
        assert raylet_running(container)
        assert train["receipt"]["submission_id"] == train["submission_id"]
        assert len(train["receipt"]["execution_receipt"]["workers"]) == 1
        model = registered_model(client, train["id"])
        assert model["bundle"] == train["receipt"]["bundle"]
        logs_url = f"{train_url}/attempts/{train['id']}/logs"
        logs = client.get(logs_url).raise_for_status().json()["entries"]
        assert logs
        pred_url, pred = run_job(
            client, "predictions", prediction_request(model, revision)
        )
        assert pred["result"]["rows"] == 100_000
        preview_url = f"{pred_url}/attempts/{pred['id']}/preview"
        preview = client.get(preview_url).raise_for_status().json()
        assert preview["rows"] and preview["columns"]
        # Check the actual Ray Jobs endpoint from inside the container.
        dashboard = docker(
            "exec",
            container,
            "sh",
            "-c",
            "grep -m1 'Dashboard head http address:' /tmp/ts-*/session_latest/logs/dashboard.log",
        )
        address = re.search(
            r"Dashboard head http address: (127\.0\.0\.1:\d+)", dashboard
        )
        assert address, "Ray Dashboard must listen on loopback"
        # A separate exec process must opt in to the local Ray cluster's auth.
        # Let the SDK load its own token without copying it to the host.
        statuses = docker(
            "exec",
            "--env",
            "RAY_AUTH_MODE=token",
            container,
            "python",
            "-c",
            "import json, sys\n"
            "from ray.job_submission import JobSubmissionClient\n"
            "client = JobSubmissionClient(sys.argv[1])\n"
            "print(json.dumps([client.get_job_status(job).value for job in sys.argv[2:]]))",
            f"http://{address[1]}",
            train["submission_id"],
            pred["submission_id"],
        )
        assert json.loads(statuses) == ["SUCCEEDED", "SUCCEEDED"]

    with studio("reopened") as (client, container):
        assert registered_model(client, train["id"])["id"] == model["id"]
        assert client.get(logs_url).raise_for_status().json()["entries"] == logs
        assert client.get(preview_url).raise_for_status().json() == preview
        assert (
            client.get(pred_url).raise_for_status().json()["model_version"]
            == model["id"]
        )
        docker("exec", container, "test", "-s", model["example"]["path"])
        # A retained database entry alone does not prove that the artifact survived.
        docker(
            "exec",
            container,
            "python",
            "-c",
            "import sys\n"
            "from tributo.exporting.bundle_reader import BundleReader\n"
            "from tributo.exporting.models import BundleRef\n"
            "ref = BundleRef.model_validate_json(sys.argv[1])\n"
            "with BundleReader().open_artifact(ref, role='inference'):\n"
            "    pass",
            json.dumps(model["bundle"]),
        )
        assert not raylet_running(container)
