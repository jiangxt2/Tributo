"""Suite-specific commands using the shared Docker Ray lifecycle."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from tools import tributo_it as it


def _suite_directory(prefix: str) -> tuple[str, Path]:
    default_prefix = (
        "tributo-model-export-it" if prefix == "tributo-model-export" else prefix
    )
    project = os.environ.get("COMPOSE_PROJECT_NAME") or it._default_project(
        default_prefix
    )
    it._validate_project(project, prefix)
    directory = Path("/tmp") / project
    if directory.exists():
        raise it.TributoITError(f"refusing to reuse IT log directory {directory}")
    directory.mkdir(parents=True)
    return project, directory


def _pytest(
    suite: it.DockerRaySuite,
    targets: tuple[str, ...],
    *,
    environment: dict[str, str],
    cache_name: str,
    markers: str | None = "integration",
    timeout: int = 900,
) -> None:
    options = ["exec", "-T"]
    for name, value in environment.items():
        options.extend(("--env", f"{name}={value}"))
    options.extend(
        (
            "ray-head",
            "python",
            "-m",
            "pytest",
            *targets,
            "-o",
            "addopts=",
            "-o",
            f"cache_dir=/workspace/tributo-work/cache/{cache_name}",
            "-vv",
            "-rP",
            "--tb=short",
            f"--timeout={timeout}",
        )
    )
    if markers is not None:
        options.extend(("-m", markers))
    it._run_streamed(suite.command(*options), suite.env, suite.test_log, append=True)


def _wait_for_nodes(suite: it.DockerRaySuite, expected: int, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    stable_samples = 0
    readiness_log = suite.log_dir / "cluster-readiness.log"
    while time.monotonic() < deadline:
        result = it._run(
            suite.command(
                "exec",
                "-T",
                "ray-head",
                "ray",
                "list",
                "nodes",
                "--format",
                "json",
                "--filter",
                "state=ALIVE",
                "--limit",
                "100",
                "--address",
                "http://127.0.0.1:8265",
            ),
            env=suite.env,
            check=False,
        )
        observed: int | None = None
        if result.returncode == 0:
            try:
                nodes = json.loads(result.stdout)
                if isinstance(nodes, list):
                    observed = len(nodes)
            except ValueError:
                pass
        stable_samples = stable_samples + 1 if observed == expected else 0
        with readiness_log.open("a", encoding="utf-8") as stream:
            stream.write(
                f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
                f"expected_nodes={expected} observed_nodes={observed} stable_samples={stable_samples}/3\n"
            )
            stream.write(result.stderr)
        if stable_samples == 3:
            return
        time.sleep(2)
    raise it.TributoITError(f"Ray cluster did not stabilize at {expected} alive nodes")


def _scale_workers(suite: it.DockerRaySuite, replicas: int, timeout: int) -> None:
    it._run(
        suite.command(
            "up",
            "--detach",
            "--no-build",
            "--pull",
            "never",
            "--wait",
            "--wait-timeout",
            str(timeout),
            "--no-deps",
            "--no-recreate",
            "--scale",
            f"ray-worker={replicas}",
            "ray-worker",
        ),
        env=suite.env,
        capture_output=False,
    )
    _wait_for_nodes(suite, replicas + 1, timeout)


def run_model_export(selection: str, *, preflight_only: bool = False) -> None:
    project, directory = _suite_directory("tributo-model-export")
    source = directory / "preflight-source"
    digest = it.create_source_snapshot(
        it.ROOT, source, owner_uid=os.getuid(), owner_gid=os.getgid()
    )
    (directory / "preflight-snapshot.sha256").write_text(digest + "\n")
    targets = "tests/training/exporters/test_first_party_conformance.py"
    command = [
        "uv",
        "run",
        "--locked",
        "--no-sync",
        "python",
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
    ]
    it._run_streamed(
        [
            *command,
            str(source / "tests/integration/test_it_component_versions.py"),
            "-o",
            "addopts=",
            "-q",
        ],
        os.environ.copy(),
        directory / "preflight-tests.log",
    )
    collection_log = directory / "preflight-collection.log"
    it._run_streamed(
        [
            *command,
            str(source / targets),
            "-o",
            "addopts=",
            "-m",
            "integration",
            "--collect-only",
            "-q",
        ],
        os.environ.copy(),
        collection_log,
    )
    if targets + "::" not in collection_log.read_text():
        raise it.TributoITError(f"Model-export preflight did not collect {targets}")
    if preflight_only:
        print("Model-export preflight passed before Docker access", flush=True)
        return
    with it.docker_ray_suite(
        it.load_profile("data-ingestion"),
        project_prefix="tributo-model-export",
        project=project,
        log_dir=directory,
        environment={
            "TRIBUTO_IT_SOURCE_ROOT": str(source),
            "TRIBUTO_IT_RAY_HEAD_CPUS": os.environ.get("TRIBUTO_IT_RAY_HEAD_CPUS")
            or "0",
        },
    ) as suite:
        environment = {"TRIBUTO_DOCKER_MODEL_EXPORT_IT": "1"}
        _pytest(
            suite,
            ("tests/integration/test_it_component_versions.py",),
            environment=environment,
            cache_name="pytest-model-export",
            markers=None,
        )
        _pytest(
            suite, (targets,), environment=environment, cache_name="pytest-model-export"
        )
        if selection == "full":
            _pytest(
                suite,
                (
                    "tests/integration/test_export_s3.py",
                    "tests/integration/test_minio_compat.py",
                ),
                environment=environment,
                cache_name="pytest-model-export",
                markers="s3_contract or minio_compat",
            )


def run_tune() -> None:
    project, directory = _suite_directory("tributo-tune-it")
    with it.docker_ray_suite(
        it.load_profile("data-ingestion"),
        project_prefix="tributo-tune-it",
        project=project,
        log_dir=directory,
        environment={
            "TRIBUTO_IT_RAY_HEAD_CPUS": os.environ.get("TRIBUTO_IT_RAY_HEAD_CPUS")
            or "0",
        },
        start_args=("--wait", "--wait-timeout", "60", "--scale", "ray-worker=1"),
    ) as suite:
        _wait_for_nodes(suite, 2, 60)
        _scale_workers(suite, 2, 60)
        _scale_workers(suite, 3, 60)
        _pytest(
            suite,
            ("tests/integration/test_tune_ray_cluster.py",),
            environment={"TRIBUTO_DOCKER_TUNE_IT": "1"},
            cache_name="pytest-tune",
            timeout=1200,
        )


def _build_wheel(source: Path, output: Path, log: Path) -> Path:
    it._run_streamed(
        [
            "uv",
            "build",
            "--wheel",
            "--out-dir",
            str(output),
            "--no-create-gitignore",
            str(source),
        ],
        os.environ.copy(),
        log,
    )
    wheels = sorted(output.glob("*.whl"))
    if len(wheels) != 1:
        raise it.TributoITError(f"expected one Wheel in {output}, found {len(wheels)}")
    return wheels[0]


def _fixture_bundle(name: str, directory: Path, *, offline: bool) -> Path:
    plugin = _build_wheel(
        it.ROOT / "tests/fixtures" / name,
        directory / f"{name}-dist",
        directory / f"{name}.log",
    )
    output = directory / ("offline-bundle" if offline else "torch-recipe-bundle")
    command = [
        "uv",
        "run",
        "--locked",
        "--no-sync",
        "python",
        "tools/build_algorithm_bundle.py",
        "--algorithm-wheel",
        str(plugin),
        "--output",
        str(output),
        "--algorithm-id",
        "offline.algorithm" if offline else "torch_recipe.fixture",
        "--profile-id",
        "data-ingestion.cpu.v1",
    ]
    if offline:
        dependency = _build_wheel(
            it.ROOT / "tests/fixtures/offline_algorithm_dependency",
            directory / "dependency-dist",
            directory / "offline-dependency-wheel.log",
        )
        command.extend(("--dependency-wheel", str(dependency)))
    else:
        command.extend(("--plugin-name", "third_party_binary_linear"))
    it._run_streamed(command, os.environ.copy(), directory / f"{output.name}.log")
    return output


def _copy_bundle(suite: it.DockerRaySuite, source: Path, target: str) -> None:
    it._run(
        suite.command("exec", "-T", "ray-head", "mkdir", "-p", f"{target}/wheelhouse"),
        env=suite.env,
    )
    for path in (
        source / "algorithm.whl",
        source / "requirements.lock",
        source / "manifest.json",
        *sorted((source / "wheelhouse").glob("*.whl")),
    ):
        it._run(
            suite.command(
                "cp",
                str(path),
                f"ray-head:{target}/{path.relative_to(source).as_posix()}",
            ),
            env=suite.env,
        )


def _prepare_core_wheel_jobs(
    suite: it.DockerRaySuite, wheel: str, directory: str
) -> str:
    site = f"{directory}/core-wheel-site"
    it._run_streamed(
        suite.command(
            "exec",
            "-T",
            "ray-head",
            "python",
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-deps",
            "--no-index",
            "--no-compile",
            "--target",
            site,
            wheel,
        ),
        suite.env,
        suite.log_dir / "core-wheel-install.log",
    )
    return site


def _capture_job_diagnostics(suite: it.DockerRaySuite, directory: Path) -> None:
    script = """import json
from pathlib import Path
from urllib.parse import quote
from ray.job_submission import JobSubmissionClient
import ray

directory = Path("/workspace/tributo-work/job-diagnostics")
directory.mkdir(exist_ok=True)
client = JobSubmissionClient("http://127.0.0.1:8265")
records = []
for job in client.list_jobs():
    identity = job.submission_id
    if identity is None:
        continue
    records.append({
        "submission_id": identity, "status": str(job.status),
        "entrypoint": job.entrypoint, "message": job.message,
    })
    try:
        text = client.get_job_logs(identity)
    except Exception as error:
        text = f"Could not retrieve logs: {type(error).__name__}"
    (directory / (quote(identity, safe="") + ".log")).write_text(text)
(directory / "jobs.json").write_text(json.dumps(records, indent=2))
ray.init(address="auto")
try:
    resources = {"total": ray.cluster_resources(), "available": ray.available_resources()}
    (directory / "resources.json").write_text(json.dumps(resources, indent=2))
finally:
    ray.shutdown()
"""
    result = it._run(
        suite.command(
            "exec", "-T", "ray-head", "timeout", "30", "python", "-c", script
        ),
        env=suite.env,
        check=False,
    )
    if result.returncode:
        print("Ray job diagnostic collection was incomplete", file=sys.stderr)
    it._run(
        suite.command(
            "cp", "ray-head:/workspace/tributo-work/job-diagnostics", str(directory)
        ),
        env=suite.env,
        check=False,
    )


def _url_bytes(url: str, timeout: int) -> bytes:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _download_release_wheel(directory: Path) -> tuple[Path, str]:
    output = directory / "release-dist"
    output.mkdir()
    metadata = json.loads(_url_bytes("https://pypi.org/pypi/tributo/2.0.0/json", 30))
    artifact = next(
        item
        for item in metadata["urls"]
        if item["packagetype"] == "bdist_wheel"
        and item["filename"].endswith("py3-none-any.whl")
    )
    wheel = output / artifact["filename"]
    digest = artifact["digests"]["sha256"]
    payload = _url_bytes(artifact["url"], 60)
    if hashlib.sha256(payload).hexdigest() != digest:
        raise it.TributoITError("released Tributo 2.0.0 Wheel digest mismatch")
    wheel.write_bytes(payload)
    (directory / "release-wheel.json").write_text(
        json.dumps(
            {
                "filename": wheel.name,
                "url": artifact["url"],
                "sha256": digest,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return wheel, digest


def _submit_stable_gate(
    suite: it.DockerRaySuite,
    *,
    mode: str,
    site: str,
    wheel_sha256: str,
    version: str,
    root: str,
) -> None:
    runtime_env = {
        "working_dir": "/workspace/tributo-src",
        "excludes": ["/src/", "/*.dist-info/"],
        "env_vars": {
            "PYTHONPATH": site,
            "RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0",
            "RAY_TRAIN_V2_ENABLED": "1",
            "OMP_NUM_THREADS": "1",
            "TRIBUTO_CORE_WHEEL_SITE": site,
            "TRIBUTO_CORE_WHEEL_SHA256": wheel_sha256,
            "TRIBUTO_GATE_EXPECTED_VERSION": version,
            "TRIBUTO_STABLE_GATE_ROOT": f"{root}/gate",
            "TRIBUTO_STABLE_GATE_MODE": mode,
        },
    }
    it._run_streamed(
        suite.command(
            "exec",
            "-T",
            "ray-head",
            "ray",
            "job",
            "submit",
            "--address=http://127.0.0.1:8265",
            f"--submission-id=tabular-torch-stable-{mode}",
            f"--runtime-env-json={json.dumps(runtime_env, sort_keys=True)}",
            "--",
            "python",
            "tests/training/jobs/tabular_torch_stable_gate_job.py",
        ),
        suite.env,
        suite.log_dir / f"{mode}-ray-job.log",
    )


def run_tabular_torch_stable() -> None:
    project, directory = _suite_directory("tributo-algorithm-contract-it")
    core_wheel = _build_wheel(
        it.ROOT, directory / "core-dist", directory / "core-wheel.log"
    )
    release_wheel, _ = _download_release_wheel(directory)
    override = directory / "without-s3.yml"
    override.write_text(
        """services:
  minio:
    image: ${TRIBUTO_IT_RUNTIME_IMAGE}
    entrypoint: [/bin/bash, -lc]
    command: ['exec sleep infinity']
  ray-head:
    healthcheck:
      test: [CMD-SHELL, 'ray status --address=127.0.0.1:6379 >/dev/null 2>&1']
""",
        encoding="utf-8",
    )
    with it.docker_ray_suite(
        it.load_profile("data-ingestion"),
        project_prefix="tributo-algorithm-contract-it",
        project=project,
        log_dir=directory,
        enable_minio=False,
        extra_files=(override,),
        environment={"TRIBUTO_IT_RAY_HEAD_CPUS": "2"},
        start_args=("--wait", "--wait-timeout", "120"),
    ) as suite:
        _wait_for_nodes(suite, 2, 120)
        root = "/workspace/tributo-work/tabular-torch-stable"
        it._run(
            suite.command("exec", "-T", "ray-head", "mkdir", "-p", root),
            env=suite.env,
        )
        for mode, wheel in (("candidate", core_wheel), ("release", release_wheel)):
            target = f"{root}/{wheel.name}"
            it._run(
                suite.command("cp", str(wheel), f"ray-head:{target}"), env=suite.env
            )
            site = _prepare_core_wheel_jobs(suite, target, f"{root}/{mode}")
            digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
            version = "2.0.0" if mode == "release" else wheel.name.split("-")[1]
            if mode == "release":
                release_site, release_digest, release_version = (
                    site,
                    digest,
                    version,
                )
            else:
                candidate_site, candidate_digest, candidate_version = (
                    site,
                    digest,
                    version,
                )
        _submit_stable_gate(
            suite,
            mode="release",
            site=release_site,
            wheel_sha256=release_digest,
            version=release_version,
            root=root,
        )
        _submit_stable_gate(
            suite,
            mode="candidate",
            site=candidate_site,
            wheel_sha256=candidate_digest,
            version=candidate_version,
            root=root,
        )


def run_algorithm_contract(selection: str) -> None:
    if selection == "stable-torch":
        run_tabular_torch_stable()
        return
    project, directory = _suite_directory("tributo-algorithm-contract-it")
    core_wheel = _build_wheel(
        it.ROOT, directory / "core-dist", directory / "core-wheel.log"
    )
    recipe = (
        _fixture_bundle("torch_recipe_algorithm_plugin", directory, offline=False)
        if selection != "xgboost-quality"
        else None
    )
    offline = (
        _fixture_bundle("offline_algorithm_plugin", directory, offline=True)
        if selection == "all"
        else None
    )
    archive_path = directory / "offline-bundle.zip"
    archive_digest = ""
    if offline is not None:
        with zipfile.ZipFile(
            archive_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for path in sorted(offline.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(offline).as_posix())
        archive_digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    override = directory / "ray-node-tempdir-override.yml"
    override.write_text("""services:
  ray-head:
    command: [/bin/bash, -lc, 'exec ray start --head --port=6379 --dashboard-host=0.0.0.0 --num-cpus=${TRIBUTO_IT_RAY_HEAD_CPUS:-1} --temp-dir="/workspace/tributo-work/tmp/ray-$${HOSTNAME}" --block']
  ray-worker:
    command: [/bin/bash, -lc, 'exec ray start --address=ray-head:6379 --num-cpus=2 --temp-dir="/workspace/tributo-work/tmp/ray-$${HOSTNAME}" --block']
""")
    with it.docker_ray_suite(
        it.load_profile("data-ingestion"),
        project_prefix="tributo-algorithm-contract-it",
        project=project,
        log_dir=directory,
        extra_files=(override,),
        environment={
            "TRIBUTO_IT_RAY_HEAD_CPUS": os.environ.get("TRIBUTO_IT_RAY_HEAD_CPUS")
            or "1",
        },
        start_args=("--wait", "--wait-timeout", "120", "--scale", "ray-worker=1"),
    ) as suite:
        _wait_for_nodes(suite, 2, 120)
        _scale_workers(suite, 2, 120)
        container_root = "/workspace/tributo-work/algorithm-contract"
        core_path = f"{container_root}/{core_wheel.name}"
        recipe_path = f"{container_root}/torch-recipe-bundle"
        offline_path = f"{container_root}/offline-bundle"
        offline_uri = f"s3://tributo-algorithm-contract-it/{project}/offline-bundle.zip"
        it._run(
            suite.command("exec", "-T", "ray-head", "mkdir", "-p", container_root),
            env=suite.env,
        )
        if recipe is not None:
            _copy_bundle(suite, recipe, recipe_path)
        it._run(
            suite.command("cp", str(core_wheel), f"ray-head:{core_path}"), env=suite.env
        )
        core_site = (
            _prepare_core_wheel_jobs(suite, core_path, container_root)
            if selection in {"all", "xgboost-quality"}
            else ""
        )
        if offline is not None:
            _copy_bundle(suite, offline, offline_path)
            it._run(
                suite.command("cp", str(archive_path), f"ray-head:{offline_path}.zip"),
                env=suite.env,
            )
            it._run(
                suite.command(
                    "exec",
                    "-T",
                    "ray-head",
                    "python",
                    "-c",
                    f"""import os
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

client = boto3.client(
    "s3",
    endpoint_url=os.environ["TRIBUTO_MINIO_ENDPOINT"],
    aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
    region_name=os.environ["AWS_DEFAULT_REGION"],
    config=Config(s3={{"addressing_style": "path"}}),
)
bucket = "tributo-algorithm-contract-it"
try:
    client.head_bucket(Bucket=bucket)
except ClientError:
    client.create_bucket(Bucket=bucket)
client.upload_file({offline_path + ".zip"!r}, bucket, {project + "/offline-bundle.zip"!r})
""",
                ),
                env=suite.env,
            )
        targets = (
            "tests/training/test_dnn_pu_training.py",
            "tests/integration/test_fitted_preprocessing_ray.py",
            "tests/training/test_graph_core_gate.py",
            "tests/training/test_framework_native_input_coverage.py",
            "tests/training/test_xgboost_quality.py",
        )
        if selection == "train-tune":
            targets = (
                "tests/training/test_dnn_pu_training.py::test_out_of_tree_torch_recipe_completes_on_ray_cluster",
                "tests/training/test_dnn_pu_training.py::test_portable_tune_trials_remain_fit_only_on_ray_jobs",
            )
        elif selection == "xgboost-quality":
            targets = ("tests/training/test_xgboost_quality.py",)
        try:
            _pytest(
                suite,
                targets,
                environment={
                    "TRIBUTO_DOCKER_ALGORITHM_CONTRACT_IT": "1",
                    "TRIBUTO_DOCKER_GRAPH_CORE_GATE": "1",
                    "TRIBUTO_DOCKER_FRAMEWORK_NATIVE_COVERAGE": "1",
                    "TRIBUTO_DOCKER_XGBOOST_QUALITY": "1",
                    "TRIBUTO_XGBOOST_QUALITY_RESULT": "/workspace/tributo-work/xgboost-quality-result.json",
                    "TRIBUTO_XGBOOST_QUALITY_LOG": "/workspace/tributo-work/xgboost-quality-ray-jobs.log",
                    "TRIBUTO_CORE_WHEEL": core_path,
                    "TRIBUTO_CORE_WHEEL_SITE": core_site,
                    "TRIBUTO_TORCH_RECIPE_PLUGIN_BUNDLE": recipe_path,
                    "TRIBUTO_OFFLINE_ALGORITHM_BUNDLE": offline_path,
                    "TRIBUTO_OFFLINE_ALGORITHM_BUNDLE_URI": offline_uri,
                    "TRIBUTO_OFFLINE_ALGORITHM_BUNDLE_SHA256": archive_digest,
                    "TRIBUTO_ALGORITHM_IMAGE_DIGEST": suite.runtime.image_id.removeprefix(
                        "sha256:"
                    ),
                    "TRIBUTO_IT_RUNTIME_IMAGE": suite.runtime.identity.local_tag,
                    "TRIBUTO_DISTRIBUTED_GATE_LOG": "/workspace/tributo-work/algorithm-contract-ray-jobs.log",
                },
                cache_name="pytest-algorithm-contract-ray-jobs",
                markers="integration and slow",
                timeout=7200,
            )
        finally:
            try:
                _capture_job_diagnostics(suite, directory)
            except Exception as exc:
                print(
                    f"Ray job diagnostic collection failed ({type(exc).__name__})",
                    file=sys.stderr,
                )
            artifacts = []
            if selection != "xgboost-quality":
                artifacts.append(("algorithm-contract-ray-jobs.log", "ray-jobs.log"))
            if selection in {"all", "xgboost-quality"}:
                artifacts.extend(
                    (
                        ("xgboost-quality-result.json", "xgboost-quality-result.json"),
                        (
                            "xgboost-quality-ray-jobs.log",
                            "xgboost-quality-ray-jobs.log",
                        ),
                    )
                )
            for source, destination in artifacts:
                it._run(
                    suite.command(
                        "cp",
                        f"ray-head:/workspace/tributo-work/{source}",
                        str(directory / destination),
                    ),
                    env=suite.env,
                    check=False,
                )
