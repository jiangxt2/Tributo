"""Scoped lifecycle behavior for the KubeRay integration runner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tools import kuberay_it


def _mock_quantity_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    def parse_quantity(value: str) -> Decimal:
        if value == "invalid":
            raise ValueError("invalid quantity")
        return Decimal(1)

    monkeypatch.setitem(
        sys.modules,
        "kubernetes.utils.quantity",
        SimpleNamespace(parse_quantity=parse_quantity),
    )


@pytest.mark.parametrize("succeeds", [True, False])
def test_local_scenario_uses_owned_runtime_and_cleans_temp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, succeeds: bool
) -> None:
    from tributo import job, runtime_providers

    observed: dict[str, str] = {}

    class Lease:
        def __enter__(self) -> SimpleNamespace:
            observed["scratch"] = os.environ["RAY_TMPDIR"]
            assert os.environ["RAY_AUTH_MODE"] == "token"
            assert os.environ["RAY_AUTH_TOKEN"] != "original-token"
            assert "RAY_AUTH_TOKEN_PATH" not in os.environ
            return SimpleNamespace(address="http://127.0.0.1:8265")

        def __exit__(self, *args: Any) -> None:
            observed["closed"] = "yes"

    class Client:
        def __init__(self, address: str) -> None:
            assert address == "http://127.0.0.1:8265"

        def submit(self, **kwargs: Any) -> str:
            assert kwargs["entrypoint_num_cpus"] == 1
            return "local-job"

        def get_status(self, job_id: str) -> str:
            assert job_id == "local-job"
            return "SUCCEEDED" if succeeds else "FAILED"

        def get_logs(self, job_id: str) -> str:
            assert job_id == "local-job"
            return "TRIBUTO_LOCAL_SUBMISSION_OK"

    monkeypatch.setenv("RAY_TMPDIR", "original")
    monkeypatch.setenv("RAY_AUTH_MODE", "disabled")
    monkeypatch.setenv("RAY_AUTH_TOKEN", "original-token")
    monkeypatch.setenv("RAY_AUTH_TOKEN_PATH", "original-path")
    monkeypatch.setattr(
        runtime_providers.LocalRayJobsProvider, "provision", lambda *_: Lease()
    )
    monkeypatch.setattr(job, "TributoClient", Client)

    if succeeds:
        kuberay_it.run_local(tmp_path / "evidence")
    else:
        with pytest.raises(RuntimeError, match="local Ray job failed"):
            kuberay_it.run_local(tmp_path / "evidence")

    assert observed["closed"] == "yes"
    assert not Path(observed["scratch"]).exists()
    assert os.environ["RAY_TMPDIR"] == "original"
    assert os.environ["RAY_AUTH_MODE"] == "disabled"
    assert os.environ["RAY_AUTH_TOKEN"] == "original-token"
    assert os.environ["RAY_AUTH_TOKEN_PATH"] == "original-path"
    assert (
        tmp_path / "evidence" / "ray-job.log"
    ).read_text() == "TRIBUTO_LOCAL_SUBMISSION_OK"


def test_main_dispatches_selected_worker_scenario(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, Any] = {}
    _mock_quantity_parser(monkeypatch)
    monkeypatch.setattr(
        kuberay_it.sys,
        "argv",
        [
            "kuberay_it.py",
            "--scenario",
            "workers-3",
            "--base-image",
            "base:local",
            "--log-dir",
            str(tmp_path / "logs"),
            "--worker-cpus",
            "2",
        ],
    )
    monkeypatch.setattr(kuberay_it.signal, "signal", lambda *args: None)
    monkeypatch.setattr(
        kuberay_it, "run", lambda *args, **kwargs: captured.update(kwargs)
    )

    kuberay_it.main()

    assert captured["scenario"] == "workers-3"
    assert captured["worker_cpus"] == 2


def test_main_rejects_invalid_memory_before_starting_kind(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _mock_quantity_parser(monkeypatch)
    monkeypatch.setattr(
        kuberay_it.sys,
        "argv",
        [
            "kuberay_it.py",
            "--base-image",
            "base:local",
            "--log-dir",
            str(tmp_path),
            "--head-memory",
            "invalid",
        ],
    )
    monkeypatch.setattr(
        kuberay_it, "run", lambda *args, **kwargs: pytest.fail("started Kind")
    )
    with pytest.raises(SystemExit):
        kuberay_it.main()


def test_kind_configuration_blocks_uncached_registry_access(tmp_path: Path) -> None:
    config = json.loads(kuberay_it._write_kind_config(tmp_path).read_text())
    mount = config["nodes"][0]["extraMounts"][0]
    assert mount["containerPath"] == "/etc/containerd/certs.d"
    assert mount["readOnly"] is True
    assert (Path(mount["hostPath"]) / "_default" / "hosts.toml").read_text() == (
        'server = "http://127.0.0.1:1"\n'
    )
    assert (
        'config_path = "/etc/containerd/certs.d"'
        in config["containerdConfigPatches"][0]
    )


@pytest.mark.parametrize(
    "network",
    [
        {
            "Id": "network-id",
            "Name": "kind",
            "Internal": True,
            "IPAM": {"Config": [{"Gateway": "172.28.0.1"}]},
        },
        {"Id": "network-id", "Name": "kind", "Internal": False, "IPAM": {"Config": []}},
    ],
)
def test_kind_network_rejects_missing_gateway(
    monkeypatch: pytest.MonkeyPatch, network: dict[str, Any]
) -> None:
    def fake_run(command: list[str], **kwargs: Any) -> str:
        del kwargs
        return "network-id" if command[2] == "ls" else json.dumps([network])

    monkeypatch.setattr(kuberay_it, "_run", fake_run)
    with pytest.raises(RuntimeError, match="gateway"):
        kuberay_it._kind_network({})


def test_kind_network_rejects_ambiguous_names(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command: list[str], **kwargs: Any) -> str:
        del kwargs
        if command[2] == "ls":
            return "first\nsecond"
        return json.dumps([{"Name": "kind"}, {"Name": "kind"}])

    monkeypatch.setattr(kuberay_it, "_run", fake_run)
    with pytest.raises(RuntimeError, match="ambiguous"):
        kuberay_it._kind_network({})


@pytest.mark.parametrize(
    ("minor", "supported"), [("32", True), ("34", True), ("35", False)]
)
def test_kubectl_minor_version_skew(
    monkeypatch: pytest.MonkeyPatch, minor: str, supported: bool
) -> None:
    monkeypatch.setattr(
        kuberay_it,
        "_run",
        lambda *args, **kwargs: json.dumps(
            {"clientVersion": {"major": "1", "minor": minor}}
        ),
    )
    if supported:
        kuberay_it._check_kubectl({})
    else:
        with pytest.raises(RuntimeError, match="one minor version"):
            kuberay_it._check_kubectl({})


@pytest.mark.parametrize("worker_count", [2, 3])
def test_rayjob_containers_never_pull_test_images(worker_count: int) -> None:
    from tests.integration.test_kuberay_job import _rayjob_manifest

    spec = _rayjob_manifest(
        "example:local",
        "test",
        worker_count,
        head_cpus=2,
        head_memory="5Gi",
        worker_cpus=3,
        worker_memory="6Gi",
    )["spec"]
    templates = [
        spec["submitterPodTemplate"],
        spec["rayClusterSpec"]["headGroupSpec"]["template"],
        spec["rayClusterSpec"]["workerGroupSpecs"][0]["template"],
    ]
    assert all(
        template["spec"]["containers"][0]["imagePullPolicy"] == "Never"
        for template in templates
    )
    assert spec["rayClusterSpec"]["workerGroupSpecs"][0]["replicas"] == worker_count
    head = spec["rayClusterSpec"]["headGroupSpec"]
    worker = spec["rayClusterSpec"]["workerGroupSpecs"][0]
    assert head["rayStartParams"]["num-cpus"] == "2"
    assert (
        head["template"]["spec"]["containers"][0]["resources"]["requests"]["memory"]
        == "5Gi"
    )
    assert worker["rayStartParams"]["num-cpus"] == "3"
    assert (
        worker["template"]["spec"]["containers"][0]["resources"]["requests"]["memory"]
        == "6Gi"
    )


@pytest.mark.parametrize(
    "arguments", [["pull", "example:tag"], ["image", "pull", "example:tag"]]
)
def test_kind_docker_guard_blocks_implicit_image_pulls(
    tmp_path: Path, arguments: list[str]
) -> None:
    kuberay_it._write_docker_guard(tmp_path, "/usr/bin/true")
    completed = subprocess.run(
        [str(tmp_path / "docker"), *arguments], capture_output=True, check=False
    )
    assert completed.returncode != 0


def test_kind_node_log_is_collected_before_deletion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> SimpleNamespace:
        commands.append(command)
        kwargs["stdout"].write("node boot error\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(kuberay_it.subprocess, "run", fake_run)
    kuberay_it._collect_kind_node_logs("abc123", tmp_path, {})
    assert commands == [["docker", "logs", "abc123"]]
    assert (tmp_path / "kind-node-abc123.log").read_text() == "node boot error\n"


def test_kind_node_log_rejects_non_container_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="invalid Kind node"):
        kuberay_it._collect_kind_node_logs("../other", tmp_path, {})


def test_diagnostics_collect_previous_pod_logs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(kuberay_it, "_run", lambda *args, **kwargs: "pod/ray-head")

    def fake_run(command: list[str], **kwargs: Any) -> SimpleNamespace:
        commands.append(command)
        kwargs["stdout"].write("diagnostic output\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(kuberay_it.subprocess, "run", fake_run)
    kuberay_it._collect_diagnostics("test-namespace", tmp_path, {})
    assert ["kubectl", "describe", "pods", "-n", "test-namespace"] in commands
    log_commands = [command for command in commands if command[1] == "logs"]
    assert len(log_commands) == 2
    assert "--previous=true" not in log_commands[0]
    assert "--previous=true" in log_commands[1]
    assert "diagnostic output" in (tmp_path / "kubernetes.log").read_text()


@pytest.mark.parametrize(
    ("contents", "passes"),
    [
        ('<testsuites><testsuite tests="1" skipped="0"/></testsuites>', True),
        ('<testsuites><testsuite tests="1" skipped="1"/></testsuites>', False),
        ('<testsuites><testsuite tests="0" skipped="0"/></testsuites>', False),
        ("invalid", False),
    ],
)
def test_kuberay_report_requires_executed_tests(
    tmp_path: Path, contents: str, passes: bool
) -> None:
    report = tmp_path / "pytest.xml"
    report.write_text(contents)
    if passes:
        kuberay_it._require_executed_tests(report)
    else:
        with pytest.raises(RuntimeError):
            kuberay_it._require_executed_tests(report)


def test_all_scenarios_reject_report_with_only_one_test(tmp_path: Path) -> None:
    report = tmp_path / "pytest.xml"
    report.write_text('<testsuite tests="1" skipped="0"/>')
    with pytest.raises(RuntimeError, match="expected 2 KubeRay tests"):
        kuberay_it._require_executed_tests(report, expected=2)


def test_missing_local_image_stops_before_cluster_creation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(kuberay_it.shutil, "which", lambda _: "/usr/bin/true")

    def fake_run(command: list[str], *, env: dict[str, str], **kwargs: Any) -> str:
        del env, kwargs
        commands.append(command)
        if command[0] == "uv":
            return ""
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(kuberay_it, "_run", fake_run)
    with pytest.raises(subprocess.CalledProcessError):
        kuberay_it.run("base:local", tmp_path / "evidence")
    assert commands[0][:2] == ["uv", "run"]
    assert commands[1:] == [["docker", "image", "inspect", kuberay_it.NODE_IMAGE]]


def test_wrong_node_digest_stops_before_cluster_creation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(kuberay_it.shutil, "which", lambda _: "/usr/bin/true")

    def fake_run(command: list[str], *, env: dict[str, str], **kwargs: Any) -> str:
        del env, kwargs
        commands.append(command)
        return (
            '["mirror/node@sha256:wrong"]' if "{{json .RepoDigests}}" in command else ""
        )

    monkeypatch.setattr(kuberay_it, "_run", fake_run)
    with pytest.raises(RuntimeError, match="pinned digest"):
        kuberay_it.run("base:local", tmp_path / "evidence")
    assert not any(command[0] == "kind" for command in commands)


def test_network_create_failure_reports_docker_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise subprocess.CalledProcessError(
            1, "docker", stderr="address pool exhausted"
        )

    monkeypatch.setattr(kuberay_it.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        kuberay_it._run(["docker", "network", "create"], env={}, capture=True)
    assert "address pool exhausted" in capsys.readouterr().err


@pytest.mark.parametrize(
    "failure",
    [
        "cluster",
        "build",
        "interrupt",
        "pytest-interrupt",
        "success",
        "selected",
        "inspect",
        "source-changed",
        "node-log-failure",
        "new-network",
    ],
)
def test_run_cleans_only_owned_cluster_and_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str
) -> None:
    run_id = "a" * 16
    name = f"tributo-it-{run_id}"
    image = f"tributo-kuberay-it:{run_id}"
    alias = f"localhost:1/tributo-kuberay-cache:{run_id}"
    state = {
        "cluster": False,
        "image": False,
        "network": failure != "new-network",
        "alias": False,
        "volumes": {"shared-volume"},
    }
    network = "kind"
    commands: list[list[str]] = []
    base_inspections = 0
    monkeypatch.delenv("TRIBUTO_KUBERAY_DOCKER_SUBNET", raising=False)
    if failure == "new-network":
        monkeypatch.setenv("TRIBUTO_KUBERAY_DOCKER_SUBNET", "10.250.240.0/24")
    monkeypatch.setattr(kuberay_it.shutil, "which", lambda _: "/usr/bin/true")
    monkeypatch.setattr(kuberay_it.uuid, "uuid4", lambda: SimpleNamespace(hex=run_id))
    monkeypatch.setattr(kuberay_it, "_collect_diagnostics", lambda *args: None)
    node_logs: list[str] = []

    def network_state(env: dict[str, str]) -> dict[str, Any] | None:
        del env
        if not state["network"]:
            return None
        return {
            "Id": "network-id" if failure == "new-network" else "existing-network-id",
            "Labels": {"io.tributo.kuberay-it": run_id}
            if failure == "new-network"
            else {},
        }

    monkeypatch.setattr(kuberay_it, "_kind_network", network_state)

    def capture_node(node: str, *args: Any) -> None:
        del args
        node_logs.append(node)
        commands.append(["capture-node-log", node])
        if failure == "node-log-failure":
            raise subprocess.CalledProcessError(1, "docker logs")

    monkeypatch.setattr(kuberay_it, "_collect_kind_node_logs", capture_node)

    def fake_run(command: list[str], *, env: dict[str, str], **kwargs: Any) -> str:
        nonlocal base_inspections
        del kwargs
        commands.append(command)
        if command[:4] == ["uv", "run", "--locked", "--no-sync"]:
            return "/test/venv/bin/python"
        if command[:2] == ["kubectl", "version"]:
            return json.dumps({"clientVersion": {"major": "1", "minor": "33"}})
        if command[0] in {"docker", "kind"}:
            assert not set(kuberay_it.PROXY_KEYS).intersection(env)
        if command[:3] == ["kind", "get", "clusters"]:
            return name if state["cluster"] else ""
        if command[:3] == ["kind", "create", "cluster"]:
            assert "KIND_EXPERIMENTAL_DOCKER_NETWORK" not in env
            assert env["KIND_EXPERIMENTAL_PROVIDER"] == "docker"
            assert Path(command[command.index("--config") + 1]).is_file()
            assert "--retain" in command
            state["cluster"] = True
            state["volumes"].add("owned-volume")
            if failure == "cluster":
                raise subprocess.CalledProcessError(1, command)
            if failure == "interrupt":
                raise KeyboardInterrupt
        if command[:3] == ["kind", "delete", "cluster"]:
            assert command[command.index("--name") + 1] == name
            assert command[command.index("--kubeconfig") + 1].endswith("/kubeconfig")
            state["cluster"] = False
            if failure == "inspect":
                state["volumes"].discard("owned-volume")
        if command[:3] == ["docker", "network", "create"]:
            assert "--internal" not in command
            if failure == "new-network":
                assert command[command.index("--subnet") + 1] == "10.250.240.0/24"
            else:
                assert "--subnet" not in command
            state["network"] = True
            return "network-id"
        if command[:3] == ["docker", "network", "ls"]:
            if "--format" in command:
                return network if state["network"] else ""
            return ""
        if command[:3] == ["docker", "network", "inspect"]:
            return f"network-id {run_id} 0"
        if command[:3] == ["docker", "network", "rm"]:
            assert failure == "new-network"
            assert command[-1] == "network-id"
            state["network"] = False
        if command[:3] == ["docker", "container", "ls"]:
            if any(arg.startswith("volume=") for arg in command):
                return ""
            return "owned-node" if state["cluster"] else ""
        if command[:2] == ["docker", "inspect"]:
            if failure == "inspect":
                raise subprocess.CalledProcessError(1, command)
            return '[{"Type":"volume","Name":"shared-volume"},{"Type":"volume","Name":"owned-volume"}]'
        if command[:3] == ["docker", "volume", "ls"]:
            if "--filter" in command:
                return ""
            return "\n".join(state["volumes"])
        if command[:3] == ["docker", "volume", "rm"]:
            assert command[-1] == "owned-volume"
            state["volumes"].remove("owned-volume")
        if command[:2] == ["docker", "build"]:
            assert "--network=none" in command
            assert f"cached-base=docker-image://{alias}" in command
            state["image"] = True
            if failure == "build":
                raise subprocess.CalledProcessError(1, command)
        if command[:4] == ["docker", "image", "inspect", "--format"]:
            if command[4] == "{{json .RepoDigests}}":
                return f'["mirror/node@{kuberay_it.NODE_DIGEST}"]'
            if command[-1] == "base:local":
                if command[4] == "{{.Id}}":
                    base_inspections += 1
                    if failure == "source-changed" and base_inspections > 1:
                        return "sha256:changed"
                return "sha256:base"
            if command[-1] == alias:
                return "sha256:base"
            if len(command) > 4 and "Config.Labels" in command[4]:
                return f"sha256:owned {run_id}"
            return "sha256:owned"
        if command[:3] == ["docker", "image", "ls"]:
            if f"reference={alias}" in command:
                return alias if state["alias"] else ""
            return image if state["image"] else ""
        if command[:2] == ["docker", "tag"]:
            assert command[2:] == ["sha256:base", alias]
            state["alias"] = True
        if command[:3] == ["docker", "image", "rm"]:
            if command[-1] == alias:
                state["alias"] = False
            else:
                assert command[-1] == image
                state["image"] = False
        return ""

    monkeypatch.setattr(kuberay_it, "_run", fake_run)
    if failure in {
        "success",
        "selected",
        "inspect",
        "source-changed",
        "node-log-failure",
        "new-network",
        "pytest-interrupt",
    }:

        def fake_test_run(*args: Any, **kwargs: Any) -> SimpleNamespace:
            assert args[0][:3] == ["/test/venv/bin/python", "-m", "pytest"]
            if failure == "pytest-interrupt":
                raise KeyboardInterrupt
            if failure == "selected":
                assert args[0][-2:] == ["-k", "workers-3"]
                assert kwargs["env"]["TRIBUTO_KUBERAY_WORKER_CPUS"] == "2"
            report = next(
                arg.removeprefix("--junitxml=")
                for arg in args[0]
                if arg.startswith("--junitxml=")
            )
            count = 1 if failure == "selected" else 2
            Path(report).write_text(f'<testsuite tests="{count}" skipped="0"/>')
            kwargs["stdout"].write("integration passed\n")
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(kuberay_it.subprocess, "run", fake_test_run)
        if failure == "pytest-interrupt":
            with pytest.raises(KeyboardInterrupt):
                kuberay_it.run("base:local", tmp_path / "evidence")
        elif failure == "inspect":
            with pytest.raises(
                RuntimeError, match="could not inspect Kind node volumes"
            ):
                kuberay_it.run("base:local", tmp_path / "evidence")
        elif failure == "source-changed":
            with pytest.raises(
                RuntimeError,
                match="refusing to remove changed or sole cached image alias",
            ):
                kuberay_it.run("base:local", tmp_path / "evidence")
        elif failure == "node-log-failure":
            with pytest.raises(RuntimeError, match="could not collect Kind node logs"):
                kuberay_it.run("base:local", tmp_path / "evidence")
        elif failure == "selected":
            kuberay_it.run(
                "base:local",
                tmp_path / "evidence",
                scenario="workers-3",
                worker_cpus=2,
            )
        else:
            kuberay_it.run("base:local", tmp_path / "evidence")
        if failure != "pytest-interrupt":
            assert (
                tmp_path / "evidence" / "pytest.log"
            ).read_text() == "integration passed\n"
    else:
        expected_exception = (
            KeyboardInterrupt
            if failure == "interrupt"
            else subprocess.CalledProcessError
        )
        with pytest.raises(expected_exception):
            kuberay_it.run("base:local", tmp_path / "evidence")
    assert state == {
        "cluster": False,
        "image": False,
        "network": failure != "new-network",
        "alias": failure == "source-changed",
        "volumes": {"shared-volume"},
    }
    if failure in {
        "cluster",
        "interrupt",
        "pytest-interrupt",
        "success",
        "selected",
        "inspect",
        "source-changed",
        "node-log-failure",
        "new-network",
    }:
        assert node_logs == ["owned-node"]
        assert any(command[:3] == ["kind", "delete", "cluster"] for command in commands)
        assert commands.index(["capture-node-log", "owned-node"]) < next(
            index
            for index, command in enumerate(commands)
            if command[:3] == ["kind", "delete", "cluster"]
        )
        assert any(
            command[:4] == ["docker", "container", "ls", "-q"] and "--all" in command
            for command in commands
        )
    else:
        assert not any(
            command[:3] == ["kind", "delete", "cluster"] for command in commands
        )
    assert (
        (tmp_path / "evidence" / "identity.txt")
        .read_text()
        .startswith(f"cluster={name}")
    )
    assert (tmp_path / "evidence" / "before-dangling.txt").is_file()
    assert (tmp_path / "evidence" / "after-docker-df.txt").is_file()
