"""Run the KubeRay integration test in a uniquely owned Kind cluster."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODE_IMAGE = "kindest/node:v1.33.7"
NODE_DIGEST = "sha256:d26ef333bdb2cbe9862a0f7c3803ecc7b4303d8cea8e814b481b09949d353040"
NODE_KUBERNETES_MINOR = 33
OPERATOR_IMAGE = "quay.io/kuberay/operator:v1.7.0"
CHART_VERSION = "1.7.0"
KIND_NETWORK = "kind"
REGISTRY_GUARD = 'server = "http://127.0.0.1:1"\n'
PROXY_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


def _run(
    command: list[str],
    *,
    env: dict[str, str],
    timeout: int = 900,
    capture: bool = False,
) -> str:
    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            timeout=timeout,
            check=True,
            text=True,
            capture_output=capture,
        )
    except subprocess.CalledProcessError as exc:
        if command[:3] == ["docker", "network", "create"] and exc.stderr:
            print(
                f"Docker network creation failed: {exc.stderr.strip()}", file=sys.stderr
            )
        raise
    return result.stdout.strip() if capture else ""


def _collect_diagnostics(namespace: str, log_dir: Path, env: dict[str, str]) -> None:
    """Capture only this run's Kubernetes resources and Pod logs."""
    with (log_dir / "kubernetes.log").open("w", encoding="utf-8") as output:
        commands = [
            [
                "kubectl",
                "get",
                "pods,rayjobs,rayclusters",
                "-n",
                namespace,
                "-o",
                "wide",
            ],
            ["kubectl", "get", "events", "-n", namespace],
            ["kubectl", "describe", "pods", "-n", namespace],
        ]
        for command in commands:
            print("$ " + " ".join(command), file=output, flush=True)
            try:
                subprocess.run(
                    command,
                    cwd=ROOT,
                    env=env,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=30,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                print(f"diagnostic command failed: {exc}", file=output)
        try:
            pods = _run(
                ["kubectl", "get", "pods", "-n", namespace, "-o", "name"],
                env=env,
                capture=True,
                timeout=30,
            )
            for pod in pods.splitlines():
                for previous in (False, True):
                    command = [
                        "kubectl",
                        "logs",
                        "-n",
                        namespace,
                        pod,
                        "--all-containers=true",
                        "--prefix=true",
                    ]
                    if previous:
                        command.append("--previous=true")
                    print("$ " + " ".join(command), file=output, flush=True)
                    subprocess.run(
                        command,
                        cwd=ROOT,
                        env=env,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        timeout=30,
                        check=False,
                    )
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"Pod log collection failed: {exc}", file=output)


def _collect_kind_node_logs(node: str, log_dir: Path, env: dict[str, str]) -> None:
    """Capture a retained test node's boot log before deleting it."""
    if not node or any(character not in "0123456789abcdef" for character in node):
        raise ValueError("invalid Kind node container ID")
    with (log_dir / f"kind-node-{node}.log").open("w", encoding="utf-8") as output:
        subprocess.run(
            ["docker", "logs", node],
            cwd=ROOT,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=30,
            check=True,
        )


def _require_executed_tests(report: Path, *, expected: int = 1) -> None:
    """Reject missing, empty, or skipped integration test reports."""
    try:
        root = ET.parse(report).getroot()
        suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
        total = sum(int(suite.attrib["tests"]) for suite in suites)
        skipped = sum(int(suite.attrib.get("skipped", "0")) for suite in suites)
    except (ET.ParseError, OSError, KeyError, ValueError) as exc:
        raise RuntimeError("invalid KubeRay pytest report") from exc
    if total != expected:
        raise RuntimeError(f"expected {expected} KubeRay tests, found {total}")
    if skipped:
        raise RuntimeError("KubeRay pytest must execute without skipped tests")


def _write_docker_guard(directory: Path, docker_executable: str) -> None:
    """Prevent Kind from falling back to a Docker pull after preflight."""
    wrapper = directory / "docker"
    wrapper.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = pull ] || { [ "$1" = image ] && [ "$2" = pull ]; }; then\n'
        '  echo "Docker pulls are disabled for this test" >&2\n'
        "  exit 1\n"
        "fi\n"
        f'exec {shlex.quote(docker_executable)} "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)


def _write_kind_config(directory: Path) -> Path:
    """Route uncached node image pulls to an unavailable loopback registry."""
    registry = directory / "containerd-registry"
    default = registry / "_default"
    default.mkdir(parents=True)
    (default / "hosts.toml").write_text(REGISTRY_GUARD, encoding="utf-8")
    config = {
        "kind": "Cluster",
        "apiVersion": "kind.x-k8s.io/v1alpha4",
        "nodes": [
            {
                "role": "control-plane",
                "extraMounts": [
                    {
                        "hostPath": str(registry.resolve()),
                        "containerPath": "/etc/containerd/certs.d",
                        "readOnly": True,
                    }
                ],
            }
        ],
        "containerdConfigPatches": [
            '[plugins."io.containerd.grpc.v1.cri".registry]\n'
            '  config_path = "/etc/containerd/certs.d"\n'
        ],
    }
    path = directory / "kind-config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _kind_network(env: dict[str, str]) -> dict | None:
    """Inspect the standard Kind network without altering pre-existing state."""
    ids = _run(
        ["docker", "network", "ls", "-q", "--filter", "name=^kind$"],
        env=env,
        capture=True,
    ).splitlines()
    if not ids:
        return None
    networks = json.loads(
        _run(["docker", "network", "inspect", *ids], env=env, capture=True)
    )
    matches = [item for item in networks if item.get("Name") == KIND_NETWORK]
    if len(matches) != 1:
        raise RuntimeError("Kind network name is ambiguous")
    if not isinstance(matches[0].get("Id"), str) or not matches[0]["Id"]:
        raise RuntimeError("Kind network identity is unavailable")
    if matches[0].get("Internal"):
        raise RuntimeError("existing Kind network must provide a gateway")
    ipam = matches[0].get("IPAM") or {}
    if not any(
        "." in str(item.get("Gateway", "")) for item in ipam.get("Config") or []
    ):
        raise RuntimeError("existing Kind network must provide an IPv4 gateway")
    return matches[0]


def _check_kubectl(env: dict[str, str]) -> None:
    """Enforce Kubernetes' supported client/server minor-version skew."""
    try:
        version = json.loads(
            _run(
                ["kubectl", "version", "--client", "--output=json"],
                env=env,
                capture=True,
            )
        )["clientVersion"]
        major = int(version["major"])
        minor = int(version["minor"].rstrip("+"))
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("cannot determine kubectl client version") from exc
    if major != 1 or abs(minor - NODE_KUBERNETES_MINOR) > 1:
        raise RuntimeError(
            "kubectl must be within one minor version of Kubernetes 1.33"
        )


def _snapshot_images(
    log_dir: Path, phase: str, base_image: str, image: str, env: dict[str, str]
) -> None:
    """Record image and shared storage evidence without deleting shared caches."""
    commands = {
        "dangling": [
            "docker",
            "image",
            "ls",
            "--all",
            "--no-trunc",
            "--filter",
            "dangling=true",
        ],
        "base": [
            "docker",
            "image",
            "inspect",
            "--format",
            "{{.Id}} {{json .RepoTags}}",
            base_image,
        ],
        "test-image": [
            "docker",
            "image",
            "ls",
            "--all",
            "--no-trunc",
            "--filter",
            f"reference={image}",
        ],
        "docker-df": ["docker", "system", "df"],
    }
    for label, command in commands.items():
        output = _run(command, env=env, capture=True, timeout=60)
        (log_dir / f"{phase}-{label}.txt").write_text(output + "\n", encoding="utf-8")


def run(
    base_image: str,
    log_dir: Path,
    *,
    scenario: str = "all",
    head_cpus: int = 1,
    head_memory: str = "4Gi",
    worker_cpus: int = 1,
    worker_memory: str = "2Gi",
    release_wheel: Path | None = None,
) -> None:
    log_dir = log_dir.resolve()
    run_id = uuid.uuid4().hex[:16]
    cluster = f"tributo-it-{run_id}"
    namespace = cluster
    network = KIND_NETWORK
    image = f"tributo-kuberay-it:{run_id}"
    base_alias = f"localhost:1/tributo-kuberay-cache:{run_id}"
    log_dir.mkdir(parents=True, exist_ok=False)
    (log_dir / "identity.txt").write_text(
        f"cluster={cluster}\nnamespace={namespace}\nnetwork={network}\nimage={image}\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    docker_env = {key: value for key, value in env.items() if key not in PROXY_KEYS}
    docker_env.pop("KIND_EXPERIMENTAL_DOCKER_NETWORK", None)
    docker_env["KIND_EXPERIMENTAL_PROVIDER"] = "docker"
    docker_executable = shutil.which("docker")
    if docker_executable is None:
        raise RuntimeError("Docker executable is unavailable")
    test_python = _run(
        [
            "uv",
            "run",
            "--locked",
            "--no-sync",
            "python",
            "-c",
            "import sys, kubernetes, pytest, ray; from tributo._common.runtime_versions import SUPPORTED_RAY_VERSION; assert ray.__version__ == SUPPORTED_RAY_VERSION; print(sys.executable)",
        ],
        env=env,
        timeout=60,
        capture=True,
    )
    for required in (NODE_IMAGE, OPERATOR_IMAGE, base_image):
        _run(["docker", "image", "inspect", required], env=docker_env, capture=True)
    node_digests = json.loads(
        _run(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                "{{json .RepoDigests}}",
                NODE_IMAGE,
            ],
            env=docker_env,
            capture=True,
        )
    )
    if not isinstance(node_digests, list) or not any(
        isinstance(digest, str) and digest.endswith(f"@{NODE_DIGEST}")
        for digest in node_digests
    ):
        raise RuntimeError("Kind node image does not match the pinned digest")
    _check_kubectl(env)
    if (
        cluster
        in _run(["kind", "get", "clusters"], env=docker_env, capture=True).splitlines()
    ):
        raise RuntimeError("generated Kind cluster name already exists")
    for resource in ("container", "network", "volume"):
        command = ["docker", resource, "ls", "-q"]
        if resource == "container":
            command.append("--all")
        command.extend(("--filter", f"label=io.x-k8s.kind.cluster={cluster}"))
        if _run(command, env=docker_env, capture=True):
            raise RuntimeError(f"generated cluster already owns a {resource}")
    existing_tags = _run(
        [
            "docker",
            "image",
            "ls",
            "--format",
            "{{.Repository}}:{{.Tag}}",
            "--filter",
            f"reference={image}",
        ],
        env=docker_env,
        capture=True,
    ).splitlines()
    if image in existing_tags:
        raise RuntimeError("generated test image tag already exists")
    alias_tags = _run(
        [
            "docker",
            "image",
            "ls",
            "--format",
            "{{.Repository}}:{{.Tag}}",
            "--filter",
            f"reference={base_alias}",
        ],
        env=docker_env,
        capture=True,
    ).splitlines()
    if base_alias in alias_tags:
        raise RuntimeError("generated test base alias already exists")
    network_before = _kind_network(docker_env)
    with (log_dir / "identity.txt").open("a", encoding="utf-8") as identity:
        identity.write(
            f"network_preexisting={str(network_before is not None).lower()}\n"
        )
        if network_before is not None:
            identity.write(f"network_id={network_before['Id']}\n")
    if network_before is not None and env.get("TRIBUTO_KUBERAY_DOCKER_SUBNET"):
        print("Reusing the existing Kind network; requested subnet is not applied.")
    baseline_volumes = set(
        _run(
            ["docker", "volume", "ls", "-q"], env=docker_env, capture=True
        ).splitlines()
    )
    _snapshot_images(log_dir, "before", base_image, image, docker_env)
    built_id: str | None = None
    base_id: str | None = None
    attempted_build = False
    attempted_alias = False
    attempted_cluster = False
    attempted_network = False
    network_id: str | None = None
    with tempfile.TemporaryDirectory(prefix="tributo-kuberay-it-") as scratch:
        temp = Path(scratch)
        env["KUBECONFIG"] = str(temp / "kubeconfig")
        env["HELM_CACHE_HOME"] = str(temp / "helm-cache")
        env["HELM_CONFIG_HOME"] = str(temp / "helm-config")
        env["HELM_DATA_HOME"] = str(temp / "helm-data")
        wheels = temp / "wheels"
        wheels.mkdir()
        guard_directory = temp / "bin"
        guard_directory.mkdir()
        _write_docker_guard(guard_directory, docker_executable)
        kind_config = _write_kind_config(temp)
        docker_env["PATH"] = (
            f"{guard_directory}{os.pathsep}{docker_env.get('PATH', '')}"
        )
        try:
            if release_wheel is None:
                _run(
                    [
                        "uv",
                        "build",
                        "--wheel",
                        "--no-python-downloads",
                        "--out-dir",
                        str(wheels),
                        str(ROOT),
                    ],
                    env=env,
                )
            else:
                shutil.copy2(release_wheel, wheels)
            base_id = _run(
                ["docker", "image", "inspect", "--format", "{{.Id}}", base_image],
                env=docker_env,
                capture=True,
            )
            attempted_alias = True
            _run(["docker", "tag", base_id, base_alias], env=docker_env)
            alias_id = _run(
                ["docker", "image", "inspect", "--format", "{{.Id}}", base_alias],
                env=docker_env,
                capture=True,
            )
            if alias_id != base_id:
                raise RuntimeError("cached image alias does not match the source image")
            attempted_build = True
            _run(
                [
                    "docker",
                    "build",
                    "--pull=false",
                    "--network=none",
                    "--tag",
                    image,
                    "--label",
                    f"io.tributo.kuberay-it={run_id}",
                    "--file",
                    "tests/integrations/Dockerfile.kuberay",
                    "--build-context",
                    f"cached-base=docker-image://{base_alias}",
                    "--build-context",
                    f"project-wheelhouse={wheels}",
                    ".",
                ],
                env=docker_env,
                timeout=1800,
            )
            built_id = _run(
                ["docker", "image", "inspect", "--format", "{{.Id}}", image],
                env=docker_env,
                capture=True,
            )
            if network_before is None:
                attempted_network = True
                network_command = [
                    "docker",
                    "network",
                    "create",
                    "--label",
                    f"io.tributo.kuberay-it={run_id}",
                ]
                subnet = env.get("TRIBUTO_KUBERAY_DOCKER_SUBNET")
                if subnet:
                    network_command.extend(("--subnet", subnet))
                network_command.append(network)
                network_id = _run(network_command, env=docker_env, capture=True)
                network_created = _kind_network(docker_env)
                if (
                    network_created is None
                    or network_created.get("Id") != network_id
                    or (network_created.get("Labels") or {}).get(
                        "io.tributo.kuberay-it"
                    )
                    != run_id
                ):
                    raise RuntimeError("created Kind network identity does not match")
                with (log_dir / "identity.txt").open("a", encoding="utf-8") as identity:
                    identity.write(f"network_id={network_id}\n")
            attempted_cluster = True
            _run(
                [
                    "kind",
                    "create",
                    "cluster",
                    "--name",
                    cluster,
                    "--image",
                    NODE_IMAGE,
                    "--config",
                    str(kind_config),
                    "--kubeconfig",
                    env["KUBECONFIG"],
                    "--retain",
                    "--wait",
                    "180s",
                ],
                env=docker_env,
                timeout=300,
            )
            for loaded in (OPERATOR_IMAGE, image):
                _run(
                    ["kind", "load", "docker-image", loaded, "--name", cluster],
                    env=docker_env,
                    timeout=600,
                )
            _run(
                [
                    "helm",
                    "pull",
                    "kuberay-operator",
                    "--repo",
                    "https://ray-project.github.io/kuberay-helm/",
                    "--version",
                    CHART_VERSION,
                    "--untar",
                    "--untardir",
                    scratch,
                ],
                env=env,
            )
            _run(["kubectl", "create", "namespace", namespace], env=env)
            _run(
                [
                    "helm",
                    "install",
                    "kuberay-operator",
                    str(temp / "kuberay-operator"),
                    "--namespace",
                    namespace,
                    "--set",
                    "image.pullPolicy=Never",
                    "--wait",
                    "--timeout",
                    "180s",
                ],
                env=env,
                timeout=240,
            )
            env["TRIBUTO_KUBERAY_TEST_IMAGE"] = image
            env["TRIBUTO_KUBERAY_NAMESPACE"] = namespace
            env["TRIBUTO_KUBERAY_EVIDENCE_DIR"] = str(log_dir.resolve())
            env["TRIBUTO_KUBERAY_HEAD_CPUS"] = str(head_cpus)
            env["TRIBUTO_KUBERAY_HEAD_MEMORY"] = head_memory
            env["TRIBUTO_KUBERAY_WORKER_CPUS"] = str(worker_cpus)
            env["TRIBUTO_KUBERAY_WORKER_MEMORY"] = worker_memory
            test_command = [
                test_python,
                "-m",
                "pytest",
                "-o",
                "addopts=",
                "-p",
                "no:cacheprovider",
                "-q",
                f"--junitxml={log_dir / 'pytest.xml'}",
            ]
            if scenario == "documentation":
                test_command.append("tests/integration/test_documentation_rayjob.py")
            else:
                test_command.append("tests/integration/test_kuberay_job.py")
                if scenario != "all":
                    test_command.extend(["-k", scenario])
            test_log = log_dir / "pytest.log"
            try:
                with test_log.open("w", encoding="utf-8") as output:
                    subprocess.run(
                        test_command,
                        cwd=ROOT,
                        env=env,
                        timeout=2400,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=True,
                    )
                _require_executed_tests(
                    log_dir / "pytest.xml", expected=2 if scenario == "all" else 1
                )
            finally:
                if test_log.exists():
                    print(test_log.read_text(encoding="utf-8"), flush=True)
        finally:
            errors: list[str] = []
            if attempted_cluster:
                owned_volumes: set[str] = set()
                try:
                    nodes = _run(
                        [
                            "docker",
                            "container",
                            "ls",
                            "-q",
                            "--all",
                            "--filter",
                            f"label=io.x-k8s.kind.cluster={cluster}",
                        ],
                        env=docker_env,
                        capture=True,
                    ).splitlines()
                    for node in nodes:
                        try:
                            _collect_kind_node_logs(node, log_dir, docker_env)
                        except (OSError, ValueError, subprocess.SubprocessError) as exc:
                            errors.append(f"could not collect Kind node logs: {exc}")
                        mounts = json.loads(
                            _run(
                                [
                                    "docker",
                                    "inspect",
                                    "--format",
                                    "{{json .Mounts}}",
                                    node,
                                ],
                                env=docker_env,
                                capture=True,
                            )
                        )
                        for mount in mounts:
                            volume_name = mount.get("Name")
                            if (
                                mount.get("Type") == "volume"
                                and isinstance(volume_name, str)
                                and volume_name not in baseline_volumes
                            ):
                                owned_volumes.add(volume_name)
                except (
                    OSError,
                    subprocess.SubprocessError,
                    ValueError,
                    TypeError,
                    AttributeError,
                ) as exc:
                    errors.append(f"could not inspect Kind node volumes: {exc}")
                try:
                    try:
                        _collect_diagnostics(namespace, log_dir, env)
                    except (OSError, subprocess.SubprocessError):
                        print(
                            "Could not collect Kubernetes diagnostics",
                            file=sys.stderr,
                        )
                    _run(
                        [
                            "kind",
                            "delete",
                            "cluster",
                            "--name",
                            cluster,
                            "--kubeconfig",
                            env["KUBECONFIG"],
                        ],
                        env=docker_env,
                        timeout=300,
                    )
                    if (
                        cluster
                        in _run(
                            ["kind", "get", "clusters"], env=docker_env, capture=True
                        ).splitlines()
                    ):
                        errors.append("Kind cluster remains")
                    remaining_volumes = set(
                        _run(
                            ["docker", "volume", "ls", "-q"],
                            env=docker_env,
                            capture=True,
                        ).splitlines()
                    )
                    for volume in sorted(owned_volumes & remaining_volumes):
                        users = _run(
                            [
                                "docker",
                                "container",
                                "ls",
                                "-q",
                                "--all",
                                "--filter",
                                f"volume={volume}",
                            ],
                            env=docker_env,
                            capture=True,
                        )
                        if users:
                            errors.append(f"test volume {volume} remains in use")
                        else:
                            _run(["docker", "volume", "rm", volume], env=docker_env)
                    final_volumes = set(
                        _run(
                            ["docker", "volume", "ls", "-q"],
                            env=docker_env,
                            capture=True,
                        ).splitlines()
                    )
                    if owned_volumes & final_volumes:
                        errors.append("owned Kind node volumes remain")
                    for resource in ("container", "network", "volume"):
                        command = ["docker", resource, "ls", "-q"]
                        if resource == "container":
                            command.append("--all")
                        command.extend(
                            ("--filter", f"label=io.x-k8s.kind.cluster={cluster}")
                        )
                        remaining = _run(command, env=docker_env, capture=True)
                        if remaining:
                            errors.append(
                                f"Kind {resource} resources remain: {remaining}"
                            )
                except (OSError, subprocess.SubprocessError) as exc:
                    errors.append(f"Kind cleanup failed: {exc}")
            if attempted_network:
                try:
                    listing = [
                        "docker",
                        "network",
                        "ls",
                        "--format",
                        "{{.Name}}",
                        "--filter",
                        f"name={network}",
                    ]
                    if (
                        network
                        in _run(listing, env=docker_env, capture=True).splitlines()
                    ):
                        info = _run(
                            [
                                "docker",
                                "network",
                                "inspect",
                                "--format",
                                '{{.Id}} {{index .Labels "io.tributo.kuberay-it"}} {{len .Containers}}',
                                network,
                            ],
                            env=docker_env,
                            capture=True,
                        ).split()
                        if (
                            len(info) != 3
                            or info[1:] != [run_id, "0"]
                            or (network_id is not None and info[0] != network_id)
                        ):
                            errors.append(
                                "refusing to delete a changed or in-use network"
                            )
                        else:
                            _run(["docker", "network", "rm", info[0]], env=docker_env)
                            if (
                                network
                                in _run(
                                    listing, env=docker_env, capture=True
                                ).splitlines()
                            ):
                                errors.append("test network remains")
                except (OSError, subprocess.SubprocessError) as exc:
                    errors.append(f"network cleanup failed: {exc}")
            elif network_before is not None:
                try:
                    network_after = _kind_network(docker_env)
                    if network_after is None or network_after.get(
                        "Id"
                    ) != network_before.get("Id"):
                        errors.append(
                            "pre-existing Kind network changed or disappeared"
                        )
                except (
                    OSError,
                    ValueError,
                    RuntimeError,
                    subprocess.SubprocessError,
                ) as exc:
                    errors.append(f"could not verify pre-existing Kind network: {exc}")
            if attempted_build:
                try:
                    listing = [
                        "docker",
                        "image",
                        "ls",
                        "--format",
                        "{{.Repository}}:{{.Tag}}",
                        "--filter",
                        f"reference={image}",
                    ]
                    tags = _run(listing, env=docker_env, capture=True).splitlines()
                    current = (
                        _run(
                            [
                                "docker",
                                "image",
                                "inspect",
                                "--format",
                                '{{.Id}} {{index .Config.Labels "io.tributo.kuberay-it"}}',
                                image,
                            ],
                            env=docker_env,
                            capture=True,
                        )
                        if image in tags
                        else ""
                    )
                    if current and (
                        not current.endswith(f" {run_id}")
                        or (
                            built_id is not None
                            and not current.startswith(f"{built_id} ")
                        )
                    ):
                        errors.append("refusing to delete a changed image tag")
                    elif current:
                        _run(["docker", "image", "rm", image], env=docker_env)
                        if (
                            image
                            in _run(listing, env=docker_env, capture=True).splitlines()
                        ):
                            errors.append("test image tag remains")
                except (OSError, subprocess.SubprocessError) as exc:
                    errors.append(f"image cleanup failed: {exc}")
            if attempted_alias:
                try:
                    listing = [
                        "docker",
                        "image",
                        "ls",
                        "--format",
                        "{{.Repository}}:{{.Tag}}",
                        "--filter",
                        f"reference={base_alias}",
                    ]
                    if (
                        base_alias
                        in _run(listing, env=docker_env, capture=True).splitlines()
                    ):
                        alias_id = _run(
                            [
                                "docker",
                                "image",
                                "inspect",
                                "--format",
                                "{{.Id}}",
                                base_alias,
                            ],
                            env=docker_env,
                            capture=True,
                        )
                        original_id = _run(
                            [
                                "docker",
                                "image",
                                "inspect",
                                "--format",
                                "{{.Id}}",
                                base_image,
                            ],
                            env=docker_env,
                            capture=True,
                        )
                        if alias_id != base_id or original_id != base_id:
                            errors.append(
                                "refusing to remove changed or sole cached image alias"
                            )
                        else:
                            _run(["docker", "image", "rm", base_alias], env=docker_env)
                            if (
                                base_alias
                                in _run(
                                    listing, env=docker_env, capture=True
                                ).splitlines()
                            ):
                                errors.append("cached image alias remains")
                except (OSError, subprocess.SubprocessError) as exc:
                    errors.append(f"cached image alias cleanup failed: {exc}")
            try:
                _snapshot_images(log_dir, "after", base_image, image, docker_env)
            except (OSError, subprocess.SubprocessError) as exc:
                errors.append(f"could not record final image evidence: {exc}")
            if errors:
                raise RuntimeError("; ".join(errors))


def run_local(log_dir: Path) -> None:
    """Submit a small job using Tributo's owned local Ray Jobs provider."""
    log_dir = log_dir.resolve()
    log_dir.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="tr-ray-", dir="/tmp") as scratch:
        keys = ("RAY_TMPDIR", "RAY_AUTH_MODE", "RAY_AUTH_TOKEN", "RAY_AUTH_TOKEN_PATH")
        previous = {key: os.environ.get(key) for key in keys}
        token = secrets.token_hex(32)
        os.environ["RAY_TMPDIR"] = scratch
        os.environ["RAY_AUTH_MODE"] = "token"
        os.environ["RAY_AUTH_TOKEN"] = token
        os.environ.pop("RAY_AUTH_TOKEN_PATH", None)
        try:
            from tributo.job import TributoClient
            from tributo.runtime import RuntimeTarget
            from tributo.runtime_providers import LocalRayJobsProvider

            target = RuntimeTarget.from_master("local")
            with LocalRayJobsProvider().provision(target) as lease:
                client = TributoClient(lease.address)
                entrypoint = f"{shlex.quote(sys.executable)} -c " + shlex.quote(
                    "print('TRIBUTO_LOCAL_SUBMISSION_OK', flush=True)"
                )
                job_id = client.submit(entrypoint=entrypoint, entrypoint_num_cpus=1)
                (log_dir / "identity.txt").write_text(
                    f"job_id={job_id}\n", encoding="utf-8"
                )
                try:
                    deadline = time.monotonic() + 300
                    while time.monotonic() < deadline:
                        status = client.get_status(job_id)
                        if status in {"SUCCEEDED", "FAILED", "STOPPED"}:
                            break
                        time.sleep(2)
                    else:
                        raise TimeoutError("local Ray job did not finish")
                    logs = client.get_logs(job_id)
                    if (
                        status != "SUCCEEDED"
                        or "TRIBUTO_LOCAL_SUBMISSION_OK" not in logs
                    ):
                        raise RuntimeError(f"local Ray job failed: {status}")
                    print("Local Ray job submitted and completed", flush=True)
                finally:
                    try:
                        (log_dir / "ray-job.log").write_text(
                            client.get_logs(job_id), encoding="utf-8"
                        )
                    except Exception as exc:
                        print(
                            f"Could not capture local Ray job logs: {type(exc).__name__}",
                            file=sys.stderr,
                        )
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-image", help="pre-existing Tributo IT dependency image")
    parser.add_argument(
        "--release-wheel", type=Path, help="local Tributo release Wheel"
    )
    parser.add_argument("--log-dir", required=True, type=Path)
    parser.add_argument(
        "--scenario",
        choices=("local", "workers-2", "workers-3", "documentation", "all"),
        default="all",
    )
    parser.add_argument("--head-cpus", type=int, default=1)
    parser.add_argument("--head-memory", default="4Gi")
    parser.add_argument("--worker-cpus", type=int, default=1)
    parser.add_argument("--worker-memory", default="2Gi")
    args = parser.parse_args()
    if args.head_cpus < 1 or args.worker_cpus < 1:
        parser.error("head and worker CPU counts must be positive integers")
    if args.scenario != "local" and not args.base_image:
        parser.error("--base-image is required for Kind scenarios")
    if args.scenario == "documentation" and args.release_wheel is None:
        parser.error("--release-wheel is required for the documentation scenario")
    if args.release_wheel is not None and (
        args.release_wheel.suffix != ".whl" or not args.release_wheel.is_file()
    ):
        parser.error("--release-wheel must identify an existing Wheel file")
    if args.scenario != "local":
        from kubernetes.utils.quantity import parse_quantity

        for name, value in (
            ("--head-memory", args.head_memory),
            ("--worker-memory", args.worker_memory),
        ):
            try:
                quantity = parse_quantity(value)
                if not quantity.is_finite() or quantity <= 0:
                    raise ValueError("memory must be positive")
            except (TypeError, ValueError) as exc:
                parser.error(f"{name} must be a positive Kubernetes quantity: {exc}")

    def terminate(_signum: int, _frame: object) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    if args.scenario == "local":
        run_local(args.log_dir)
    else:
        run(
            args.base_image,
            args.log_dir,
            scenario=args.scenario,
            head_cpus=args.head_cpus,
            head_memory=args.head_memory,
            worker_cpus=args.worker_cpus,
            worker_memory=args.worker_memory,
            release_wheel=args.release_wheel,
        )


if __name__ == "__main__":
    main()
