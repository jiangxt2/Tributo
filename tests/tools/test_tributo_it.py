"""Unit tests for the Docker IT lifecycle helper."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

import pytest

from tests.support.runtime_versions import RAY_VERSION
from tools import tributo_it
from tributo._common.runtime_env import find_project_root


def _write_profile(root: Path) -> tributo_it.RuntimeProfile:
    integration_dir = root / "tests" / "integrations"
    integration_dir.mkdir(parents=True)
    (root / "src").mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='example'\n")
    (root / "uv.lock").write_text("version = 1\n")
    dockerfile = integration_dir / "Dockerfile.data-ingestion"
    digest_a = "a" * 64
    digest_b = "b" * 64
    digest_c = "c" * 64
    digest_d = "d" * 64
    dockerfile.write_text(
        f"FROM example:1@sha256:{digest_a}\nRUN uv sync --extra data\n"
    )
    (root / ".dockerignore").write_text("root-only\n")
    dockerfile.with_name(f"{dockerfile.name}.dockerignore").write_text("src/**\n")
    definition = {
        "base_image": f"example:1@sha256:{digest_a}",
        "dockerfile": "tests/integrations/Dockerfile.data-ingestion",
        "extras": ["data"],
        "minio_image": f"example:2@sha256:{digest_b}",
        "python_version": "3.12",
        "runtime_repository": "tributo-it-runtime",
        "tool_image": f"python:3@sha256:{digest_c}",
        "uv_image": f"uv:1@sha256:{digest_d}",
        "version_contract": {"ray": RAY_VERSION},
    }
    (integration_dir / "runtime-profiles.json").write_text(
        json.dumps({"schema_version": 1, "profiles": {"data-ingestion": definition}})
    )
    return tributo_it.load_profile("data-ingestion", root=root)


def _write_host_uv_profile(root: Path) -> tributo_it.RuntimeProfile:
    integration_dir = root / "tests" / "integrations"
    integration_dir.mkdir(parents=True)
    (root / "src").mkdir()
    (root / "pyproject.toml").write_text(
        "[project]\nname='example'\n[project.optional-dependencies]\ndata=['example-dependency==1.0']\n"
    )
    (root / "uv.lock").write_text("version = 1\n")
    dockerfile = integration_dir / "Dockerfile.data-ingestion"
    digest_a = "a" * 64
    digest_b = "b" * 64
    dockerfile.write_text(
        f"ARG BASE_IMAGE=example:1@sha256:{digest_a}\n"
        "FROM ${BASE_IMAGE}\n"
        "COPY --from=locked-requirements /requirements.txt /requirements.txt\n"
        "RUN python -m pip install --require-hashes -r /requirements.txt\n"
    )
    definition = {
        "base_image": f"example:1@sha256:{digest_a}",
        "base_image_mirror": f"mirror/example:1@sha256:{digest_a}",
        "dependency_mode": "host-uv-export",
        "dockerfile": "tests/integrations/Dockerfile.data-ingestion",
        "extras": ["data"],
        "minio_image": f"example:2@sha256:{digest_b}",
        "python_version": "3.12",
        "runtime_repository": "tributo-it-runtime",
        "uv_version": "0.11.23",
        "version_contract": {"ray": RAY_VERSION},
    }
    (integration_dir / "runtime-profiles.json").write_text(
        json.dumps({"schema_version": 1, "profiles": {"data-ingestion": definition}})
    )
    return tributo_it.load_profile("data-ingestion", root=root)


def _fake_host_uv(
    monkeypatch: pytest.MonkeyPatch,
    *,
    version: str = "0.12.5",
    mutate_lock: bool = False,
    export_error: bool = False,
    lock_error: bool = False,
    exported_content: str | None = None,
) -> None:
    monkeypatch.setattr(tributo_it.shutil, "which", lambda name: f"/bin/{name}")

    def fake_run(
        args: list[str],
        *,
        cwd: Path = tributo_it.ROOT,
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        if len(args) >= 2 and Path(args[0]).name == "uv" and args[1:] == ["--version"]:
            return subprocess.CompletedProcess(args, 0, f"uv {version}\n", "")
        if (
            len(args) >= 3
            and Path(args[0]).name == "uv"
            and args[1:3] == ["lock", "--check"]
        ):
            if lock_error:
                raise tributo_it.TributoITError("simulated uv lock failure")
            return subprocess.CompletedProcess(args, 0, "", "")
        if len(args) >= 2 and Path(args[0]).name == "uv" and args[1] == "export":
            output = Path(args[args.index("--output-file") + 1])
            output.write_text(
                exported_content
                if exported_content is not None
                else "example-dependency==1.0 --hash=sha256:" + "c" * 64 + "\n"
            )
            if mutate_lock:
                (cwd / "uv.lock").write_text("version = 2\n")
            if export_error:
                raise tributo_it.TributoITError("simulated uv export failure")
            return subprocess.CompletedProcess(args, 0, "", "")
        raise AssertionError(args)

    monkeypatch.setattr(tributo_it, "_run", fake_run)


def _hold_runtime_lock(
    identity: tributo_it.RuntimeIdentity,
    ready: multiprocessing.synchronize.Event,
) -> None:
    with tributo_it.runtime_lock(identity):
        ready.set()
        time.sleep(0.4)


def _prepare_runtime_worker(
    profile: tributo_it.RuntimeProfile,
    ready: multiprocessing.synchronize.Event,
    results: multiprocessing.queues.Queue,
) -> None:
    ready.wait(timeout=2)
    prepared = tributo_it.prepare_runtime(profile, platform="linux/amd64")
    results.put(prepared.source)


def _compose_contract_config(
    runtime_image: str,
    minio_image: str,
) -> dict[str, object]:
    ray_service = {
        "image": runtime_image,
        "pull_policy": "never",
        "volumes": [
            {"target": "/workspace/tributo-src", "read_only": True},
            {"target": "/workspace/tributo-work", "read_only": False},
        ],
        "depends_on": {"source-init": {"condition": "service_completed_successfully"}},
    }
    services: dict[str, object] = {
        "ray-head": dict(ray_service),
        "ray-worker": dict(ray_service),
        "source-init": {
            "image": runtime_image,
            "pull_policy": "never",
            "user": "0:0",
            "restart": "no",
            "volumes": [{"target": "/host-source", "read_only": True}],
        },
        "workspace-init": {
            "image": runtime_image,
            "pull_policy": "never",
            "user": "0:0",
            "restart": "no",
        },
        "minio": {"image": minio_image, "pull_policy": "never"},
    }
    return {"services": services}


def test_runtime_key_ignores_source_but_tracks_dependency_inputs(
    tmp_path: Path,
) -> None:
    profile = _write_profile(tmp_path)
    source = tmp_path / "src" / "example.py"
    source.write_text("value = 1\n")
    original = tributo_it.runtime_identity(profile, "linux/amd64")

    source.write_text("value = 2\n")
    source_changed = tributo_it.runtime_identity(profile, "linux/amd64")
    assert source_changed.runtime_key == original.runtime_key

    (tmp_path / ".dockerignore").write_text("root-changed\n")
    unused_root_ignore_changed = tributo_it.runtime_identity(profile, "linux/amd64")
    assert unused_root_ignore_changed.runtime_key == original.runtime_key

    dockerfile_ignore = profile.dockerfile.with_name(
        f"{profile.dockerfile.name}.dockerignore"
    )
    dockerfile_ignore.write_text("src/**\ntests/**\n")
    ignore_changed = tributo_it.runtime_identity(profile, "linux/amd64")
    assert ignore_changed.runtime_key != original.runtime_key

    (tmp_path / "uv.lock").write_text("version = 2\n")
    dependency_changed = tributo_it.runtime_identity(profile, "linux/amd64")
    assert dependency_changed.runtime_key != ignore_changed.runtime_key

    profile.definition["minio_image"] = "example:3@sha256:changed"
    infrastructure_changed = tributo_it.runtime_identity(profile, "linux/amd64")
    assert infrastructure_changed.runtime_key == dependency_changed.runtime_key


def test_profile_requires_named_digest_pinned_minio_image(tmp_path: Path) -> None:
    profile = _write_profile(tmp_path)
    profile_file = tmp_path / "tests" / "integrations" / "runtime-profiles.json"
    payload = json.loads(profile_file.read_text())
    del payload["profiles"][profile.name]["minio_image"]
    profile_file.write_text(json.dumps(payload))

    with pytest.raises(tributo_it.TributoITError, match="missing fields.*minio_image"):
        tributo_it.load_profile(profile.name, root=tmp_path)


def test_profile_rejects_mutable_minio_image(tmp_path: Path) -> None:
    profile = _write_profile(tmp_path)
    profile_file = tmp_path / "tests" / "integrations" / "runtime-profiles.json"
    payload = json.loads(profile_file.read_text())
    payload["profiles"][profile.name]["minio_image"] = "minio/minio:latest"
    profile_file.write_text(json.dumps(payload))

    with pytest.raises(tributo_it.TributoITError, match="readable tag@sha256"):
        tributo_it.load_profile(profile.name, root=tmp_path)


def test_host_uv_profile_warns_on_version_difference_and_hashes_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile = _write_host_uv_profile(tmp_path)
    _fake_host_uv(monkeypatch)

    identity = tributo_it.runtime_identity(profile, "linux/amd64")

    assert identity.uv_version == "0.12.5"
    assert identity.requirements_content is not None
    assert (
        identity.requirements_sha256
        == hashlib.sha256(identity.requirements_content).hexdigest()
    )
    assert "validated with uv 0.11.23; detected uv 0.12.5" in capsys.readouterr().err
    labels = tributo_it._expected_labels(identity)
    assert labels[tributo_it.UV_VERSION_LABEL] == "0.12.5"
    assert labels[tributo_it.REQUIREMENTS_SHA_LABEL] == identity.requirements_sha256


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("platform", ["linux/arm64", "linux/amd64"])
@pytest.mark.parametrize(
    ("python_version", "directory"), [("3.12", "cpu"), ("3.13", "cpu-py313")]
)
def test_cpu_profile_routing_and_version_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    platform: str,
    python_version: str,
    directory: str,
) -> None:
    profile = _write_host_uv_profile(tmp_path)
    profile.definition["torch_cpu"] = enabled
    profile.definition["python_version"] = python_version
    content = b"torch==2.13.0+cpu --hash=sha256:" + b"a" * 64 + b"\n"
    observed = []

    def export(**kwargs: object) -> tributo_it.HostDependencyExport:
        observed.append(kwargs)
        return tributo_it.HostDependencyExport(
            uv_version="0.11.23",
            content=content,
            sha256=hashlib.sha256(content).hexdigest(),
        )

    monkeypatch.setattr(tributo_it, "export_locked_requirements", export)
    identity = tributo_it.runtime_identity(profile, platform)
    expected = enabled and platform == "linux/arm64"
    assert observed[0]["cpu_profile"] == (
        tmp_path / "docker" / "tributo-runtime" / directory if expected else None
    )
    assert observed[0]["platform"] == platform
    assert observed[0]["python_version"] == python_version
    code = tributo_it._version_check_code(identity)
    assert ("assert metadata.version('torch') == '2.13.0+cpu'" in code) is expected
    assert ("assert torch.version.cuda is None" in code) is expected


def test_cpu_requirements_change_runtime_identity_without_changing_sdk_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _write_host_uv_profile(tmp_path)
    profile.definition["torch_cpu"] = True
    lock_before = (tmp_path / "uv.lock").read_bytes()
    content = b"torch==2.13.0+cpu --hash=sha256:" + b"a" * 64 + b"\n"

    def export(**kwargs: object) -> tributo_it.HostDependencyExport:
        assert kwargs["cpu_profile"] == tmp_path / "docker/tributo-runtime/cpu"
        return tributo_it.HostDependencyExport(
            uv_version="0.11.23",
            content=content,
            sha256=hashlib.sha256(content).hexdigest(),
        )

    monkeypatch.setattr(tributo_it, "export_locked_requirements", export)
    before = tributo_it.runtime_identity(profile, "linux/arm64")
    content += b"filelock==3.20.0 --hash=sha256:" + b"b" * 64 + b"\n"
    after = tributo_it.runtime_identity(profile, "linux/arm64")
    assert before.runtime_key != after.runtime_key
    assert before.requirements_sha256 != after.requirements_sha256
    assert before.lock_sha256 == after.lock_sha256
    assert (tmp_path / "uv.lock").read_bytes() == lock_before


def test_host_uv_profile_accepts_baseline_without_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile = _write_host_uv_profile(tmp_path)
    _fake_host_uv(monkeypatch, version="0.11.23")

    identity = tributo_it.runtime_identity(profile, "linux/amd64")

    assert identity.uv_version == "0.11.23"
    assert capsys.readouterr().err == ""


def test_host_uv_profile_rejects_missing_uv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _write_host_uv_profile(tmp_path)
    monkeypatch.setattr(tributo_it.shutil, "which", lambda _name: None)

    with pytest.raises(tributo_it.TributoITError, match="uv is required"):
        tributo_it.runtime_identity(profile, "linux/amd64")


def test_host_uv_profile_propagates_lock_check_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _write_host_uv_profile(tmp_path)
    _fake_host_uv(monkeypatch, lock_error=True)

    with pytest.raises(tributo_it.TributoITError, match="uv lock failure"):
        tributo_it.runtime_identity(profile, "linux/amd64")


def test_host_uv_profile_propagates_export_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _write_host_uv_profile(tmp_path)
    _fake_host_uv(monkeypatch, export_error=True)

    with pytest.raises(tributo_it.TributoITError, match="uv export failure"):
        tributo_it.runtime_identity(profile, "linux/amd64")


def test_host_uv_profile_rejects_unhashed_or_local_requirements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _write_host_uv_profile(tmp_path)
    _fake_host_uv(monkeypatch, exported_content="example-dependency==1.0\n")
    with pytest.raises(tributo_it.TributoITError, match="hashed requirements"):
        tributo_it.runtime_identity(profile, "linux/amd64")

    local_reference = (
        "local-package @ file:///Users/collaborator/local-package\nexample-dependency==1.0 --hash=sha256:"
        + "c" * 64
        + "\n"
    )
    _fake_host_uv(monkeypatch, exported_content=local_reference)
    with pytest.raises(tributo_it.TributoITError, match="host paths"):
        tributo_it.runtime_identity(profile, "linux/amd64")


def test_host_uv_profile_fails_if_locked_export_changes_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _write_host_uv_profile(tmp_path)
    _fake_host_uv(monkeypatch, mutate_lock=True)

    with pytest.raises(tributo_it.TributoITError, match="changed uv.lock"):
        tributo_it.runtime_identity(profile, "linux/amd64")


def test_host_uv_profile_checks_lock_even_when_export_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _write_host_uv_profile(tmp_path)
    _fake_host_uv(monkeypatch, mutate_lock=True, export_error=True)

    with pytest.raises(tributo_it.TributoITError, match="changed uv.lock"):
        tributo_it.runtime_identity(profile, "linux/amd64")


def test_host_uv_build_inputs_prepare_only_the_ray_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _write_host_uv_profile(tmp_path)
    profile.definition["python_version"] = "3.13"
    _fake_host_uv(monkeypatch, version="0.11.23")
    identity = tributo_it.runtime_identity(profile, "linux/arm64")
    prepared: list[dict[str, str]] = []
    monkeypatch.setattr(
        tributo_it,
        "_prepare_mirrored_image",
        lambda **kwargs: prepared.append(kwargs),
    )

    assert tributo_it._prepare_runtime_build_inputs(
        identity,
        build_input_mode=tributo_it.RuntimeBuildInputMode.LOCAL_MIRROR,
    ) == (f"tributo-ray-base:{RAY_VERSION}-py313", None)
    assert prepared == [
        {
            "mirror": profile.base_image_mirror,
            "canonical": profile.base_image,
            "local": f"tributo-ray-base:{RAY_VERSION}-py313",
            "platform": "linux/arm64",
        }
    ]


def test_host_uv_runtime_build_uses_requirements_context_without_uv_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _write_host_uv_profile(tmp_path)
    _fake_host_uv(monkeypatch, version="0.11.23")
    identity = tributo_it.runtime_identity(profile, "linux/amd64")
    commands: list[list[str]] = []
    observed_requirements: list[bytes] = []
    observed_version_checks: list[str] = []

    monkeypatch.setattr(
        tributo_it,
        "_prepare_runtime_build_inputs",
        lambda *_args, **_kwargs: ("local-ray:base", None),
    )
    monkeypatch.setattr(
        tributo_it, "validate_runtime_image", lambda _identity: "sha256:image"
    )

    def fake_build_run(
        args: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        commands.append(args)
        metadata = Path(args[args.index("--metadata-file") + 1])
        metadata.write_text('{"containerimage.digest":"sha256:image"}')
        context_arg = next(
            value for value in args if value.startswith("locked-requirements=")
        )
        context = Path(context_arg.split("=", 1)[1])
        observed_requirements.append((context / "requirements.txt").read_bytes())
        observed_version_checks.append(
            (context / "runtime-version-check.py").read_text()
        )
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(tributo_it, "_run", fake_build_run)

    assert (
        tributo_it._build_runtime(
            identity,
            build_input_mode=tributo_it.RuntimeBuildInputMode.LOCAL_MIRROR,
        )
        == "sha256:image"
    )
    command = commands[0]
    assert not any("UV_IMAGE=" in value for value in command)
    assert f"TRIBUTO_RAY_VERSION={profile.version_contract['ray']}" in command
    assert any(value.startswith("locked-requirements=") for value in command)
    assert observed_requirements == [identity.requirements_content]
    assert observed_version_checks == [tributo_it._version_check_code(identity)]


def test_host_uv_profile_rejects_uv_or_python_tool_images(tmp_path: Path) -> None:
    profile = _write_host_uv_profile(tmp_path)
    profile_file = tmp_path / "tests" / "integrations" / "runtime-profiles.json"
    payload = json.loads(profile_file.read_text())
    payload["profiles"][profile.name]["tool_image"] = "python:3@sha256:" + "d" * 64
    profile_file.write_text(json.dumps(payload))

    with pytest.raises(tributo_it.TributoITError, match="forbids fields"):
        tributo_it.load_profile(profile.name, root=tmp_path)


def test_domestic_mirror_reference_maps_supported_registries() -> None:
    digest = "sha256:" + "a" * 64

    assert tributo_it._domestic_mirror_reference(f"minio/minio:latest@{digest}") == (
        f"docker.m.daocloud.io/minio/minio:latest@{digest}"
    )
    assert (
        tributo_it._domestic_mirror_reference(f"ghcr.io/astral-sh/uv:0.11.23@{digest}")
        == f"ghcr.m.daocloud.io/astral-sh/uv:0.11.23@{digest}"
    )
    custom = f"quay.io/example/image:1@{digest}"
    assert tributo_it._domestic_mirror_reference(custom) == custom


def test_runtime_build_inputs_default_to_verified_local_mirror_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _write_profile(tmp_path)
    base_digest = profile.base_image.rsplit("@", 1)[1]
    uv_digest = profile.uv_image.rsplit("@", 1)[1]
    profile.definition["base_image_mirror"] = (
        f"docker.m.daocloud.io/example:1@{base_digest}"
    )
    profile.definition["uv_image_mirror"] = (
        f"ghcr.m.daocloud.io/example/uv:1@{uv_digest}"
    )
    identity = tributo_it.runtime_identity(profile, "linux/amd64")
    prepared: list[dict[str, str]] = []
    monkeypatch.setattr(
        tributo_it,
        "_prepare_mirrored_image",
        lambda **kwargs: prepared.append(kwargs),
    )

    inputs = tributo_it._prepare_runtime_build_inputs(
        identity,
        build_input_mode=tributo_it.RuntimeBuildInputMode.LOCAL_MIRROR,
    )

    assert inputs == (
        f"tributo-ray-base:{RAY_VERSION}-py312",
        tributo_it.LOCAL_RUNTIME_UV_IMAGE,
    )
    assert prepared == [
        {
            "mirror": profile.base_image_mirror,
            "canonical": profile.base_image,
            "local": f"tributo-ray-base:{RAY_VERSION}-py312",
            "platform": "linux/amd64",
        },
        {
            "mirror": profile.uv_image_mirror,
            "canonical": profile.uv_image,
            "local": tributo_it.LOCAL_RUNTIME_UV_IMAGE,
            "platform": "linux/amd64",
        },
    ]


def test_canonical_runtime_build_inputs_bypass_daemon_local_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _write_profile(tmp_path)
    profile.definition["base_image_mirror"] = (
        "docker.m.daocloud.io/example:1@sha256:" + "a" * 64
    )
    profile.definition["uv_image_mirror"] = (
        "ghcr.m.daocloud.io/example/uv:1@sha256:" + "d" * 64
    )
    identity = tributo_it.runtime_identity(profile, "linux/amd64")

    def fail_mirror_prepare(**_kwargs: str) -> None:
        pytest.fail(
            "canonical build inputs must remain visible to containerized Buildx"
        )

    monkeypatch.setattr(
        tributo_it,
        "_prepare_mirrored_image",
        fail_mirror_prepare,
    )

    assert tributo_it._prepare_runtime_build_inputs(
        identity,
        build_input_mode=tributo_it.RuntimeBuildInputMode.CANONICAL,
    ) == (profile.base_image, profile.uv_image)


@pytest.mark.parametrize(
    ("architecture", "digest", "error"),
    [
        pytest.param("arm64", "a" * 64, None, id="matching-cache"),
        pytest.param("amd64", "a" * 64, "platform mismatch", id="wrong-platform"),
        pytest.param("arm64", "b" * 64, "digest mismatch", id="wrong-digest"),
    ],
)
def test_prepare_mirrored_image_validates_cached_image_before_tagging(
    monkeypatch: pytest.MonkeyPatch,
    architecture: str,
    digest: str,
    error: str | None,
) -> None:
    source = "example:1@sha256:" + "a" * 64
    local = "tributo-ray-base:local-test"
    commands: list[list[str]] = []
    monkeypatch.setattr(
        tributo_it,
        "_image_inspect",
        lambda _reference: {
            "Os": "linux",
            "Architecture": architecture,
            "RepoDigests": [f"example@sha256:{digest}"],
        },
    )
    monkeypatch.setattr(tributo_it, "_run", lambda args: commands.append(args))
    expectation = (
        nullcontext()
        if error is None
        else pytest.raises(tributo_it.TributoITError, match=error)
    )
    with expectation:
        tributo_it._prepare_mirrored_image(
            mirror=source, canonical=source, local=local, platform="linux/arm64"
        )
    assert commands == ([["docker", "tag", source, local]] if error is None else [])


def test_docker_command_environment_removes_pandafan_proxy_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:10080")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:10080")

    assert all(
        variable not in tributo_it._docker_environment()
        for variable in tributo_it.DOCKER_PROXY_VARIABLES
    )


@pytest.mark.parametrize(
    "project",
    [
        "tributo-ingestion-Run-1",
        "tributo-ingestion-run.1",
        "tributo-ingestion-",
    ],
)
def test_project_validation_rejects_names_compose_cannot_use(project: str) -> None:
    with pytest.raises(tributo_it.TributoITError, match="COMPOSE_PROJECT_NAME"):
        tributo_it._validate_project(project)


def test_project_validation_accepts_generated_and_ci_names() -> None:
    tributo_it._validate_project("tributo-ingestion-123-1-deadbeef")
    tributo_it._validate_project("tributo-ingestion-ci_run-1")


def test_source_snapshot_uses_allowlist_manifest_and_completion_marker(
    tmp_path: Path,
) -> None:
    source = tmp_path / "checkout"
    destination = tmp_path / "snapshot"
    (source / "ci").mkdir(parents=True)
    (source / "docker" / "tributo-runtime").mkdir(parents=True)
    (source / "src" / "tributo" / "__pycache__").mkdir(parents=True)
    (source / "scripts").mkdir()
    (source / "tests").mkdir()
    (source / "tools").mkdir()
    (source / ".git").mkdir()
    (source / "pyproject.toml").write_text(
        """[project]
name = "tributo"
version = "1.2.3"
requires-python = ">=3.12"

[project.scripts]
tributo = "tributo.cli:main"
"""
    )
    (source / "uv.lock").write_text("version = 1\n")
    (source / "ci" / "test-suites.json").write_text("{}\n")
    (source / "docker" / "tributo-runtime" / "Dockerfile").write_text(
        "FROM example:1\n"
    )
    module = source / "src" / "tributo" / "module.py"
    module.write_text("uncommitted = True\n")
    (source / "src" / "tributo" / "__pycache__" / "module.pyc").write_bytes(b"x")
    (source / "src" / "tributo" / "module-link.py").symlink_to("module.py")
    (source / "tests" / ".env.local").write_text("TOKEN=secret\n")
    (source / "tests" / "test_example.py").write_text("def test_example(): pass\n")
    (source / "scripts" / "ci_test_plan.py").write_text("MARKER = True\n")
    (source / "tools" / "tributo-runtime-full.json").write_text("{}\n")
    (source / ".git" / "config").write_text("secret\n")

    digest = tributo_it.create_source_snapshot(
        source,
        destination,
        owner_uid=os.getuid(),
        owner_gid=os.getgid(),
    )

    copied_module = destination / "src" / "tributo" / "module.py"
    assert copied_module.is_file()
    assert (
        destination / "scripts" / "ci_test_plan.py"
    ).read_text() == "MARKER = True\n"
    assert (
        destination / "docker" / "tributo-runtime" / "Dockerfile"
    ).read_text() == "FROM example:1\n"
    assert (destination / "tools" / "tributo-runtime-full.json").read_text() == "{}\n"
    assert (destination / "src" / "tributo" / "module-link.py").is_symlink()
    assert not (destination / "src" / "tributo" / "__pycache__").exists()
    assert not (destination / "tests" / ".env.local").exists()
    assert not (destination / ".git").exists()
    assert find_project_root(destination / "src" / "tributo") == destination
    distributions = list(importlib.metadata.distributions(path=[str(destination)]))
    tributo_distribution = next(
        distribution
        for distribution in distributions
        if distribution.metadata["Name"] == "tributo"
    )
    assert tributo_distribution.version == "1.2.3"
    assert {
        (entry_point.group, entry_point.name, entry_point.value)
        for entry_point in tributo_distribution.entry_points
    } == {
        ("console_scripts", "tributo", "tributo.cli:main"),
    }
    module.write_text("changed after snapshot\n")
    assert copied_module.read_text() == "uncommitted = True\n"
    assert (destination / tributo_it.SNAPSHOT_READY).read_text().strip() == digest
    manifest_bytes = (destination / tributo_it.SNAPSHOT_MANIFEST).read_bytes()
    assert (
        tributo_it._canonical_json(json.loads(manifest_bytes)) + b"\n" == manifest_bytes
    )
    assert (
        hashlib.sha256(manifest_bytes).hexdigest()
        == (destination / tributo_it.SNAPSHOT_DIGEST).read_text().strip()
        == digest
    )


def test_source_snapshot_rejects_symlink_that_escapes_checkout(tmp_path: Path) -> None:
    source = tmp_path / "checkout"
    destination = tmp_path / "snapshot"
    (source / "ci").mkdir(parents=True)
    (source / "docker" / "tributo-runtime").mkdir(parents=True)
    (source / "src").mkdir(parents=True)
    (source / "scripts").mkdir()
    (source / "tools").mkdir()
    (source / "tests").mkdir()
    (source / "pyproject.toml").write_text("[project]\n")
    (source / "uv.lock").write_text("version = 1\n")
    (source / "ci" / "test-suites.json").write_text("{}\n")
    (source / "docker" / "tributo-runtime" / "Dockerfile").write_text("FROM scratch\n")
    (source / "scripts" / "ci_test_plan.py").write_text("MARKER = True\n")
    (source / "tools" / "tributo-runtime-full.json").write_text("{}\n")
    (source / "src" / "outside").symlink_to("../../outside.txt")
    (tmp_path / "outside.txt").write_text("secret\n")

    with pytest.raises(tributo_it.TributoITError, match="escapes source snapshot"):
        tributo_it.create_source_snapshot(
            source,
            destination,
            owner_uid=os.getuid(),
            owner_gid=os.getgid(),
        )
    assert not (destination / tributo_it.SNAPSHOT_READY).exists()


def test_runtime_lock_has_bounded_wait_and_releases_with_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _write_profile(tmp_path / "repository")
    identity = tributo_it.runtime_identity(profile, "linux/amd64")
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(mode=0o700)
    monkeypatch.setattr(tributo_it, "_lock_directory", lambda: lock_dir)
    monkeypatch.setattr(tributo_it, "_docker_daemon_identity", lambda: "daemon")
    monkeypatch.setattr(tributo_it, "_image_inspect", lambda _reference: None)
    monkeypatch.setenv("TRIBUTO_IT_RUNTIME_LOCK_TIMEOUT_SECONDS", "0.1")
    context = multiprocessing.get_context("fork")
    ready = context.Event()
    process = context.Process(target=_hold_runtime_lock, args=(identity, ready))
    process.start()
    assert ready.wait(timeout=2)
    try:
        with pytest.raises(tributo_it.TributoITError, match="timed out"):
            with tributo_it.runtime_lock(identity):
                pytest.fail("a second process must not acquire the held lock")
    finally:
        process.join(timeout=2)
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)
    assert process.exitcode == 0
    with tributo_it.runtime_lock(identity):
        pass


def test_concurrent_prepare_has_exactly_one_builder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _write_profile(tmp_path / "repository")
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(mode=0o700)
    context = multiprocessing.get_context("fork")
    built = context.Value("i", 0)
    build_count = context.Value("i", 0)
    start = context.Event()
    results = context.Queue()
    image_id = "sha256:" + "d" * 64

    def fake_inspect(_reference: str) -> dict[str, str] | None:
        return {"Id": image_id} if built.value else None

    def fake_build(
        _identity: tributo_it.RuntimeIdentity,
        *,
        build_input_mode: tributo_it.RuntimeBuildInputMode,
    ) -> str:
        assert build_input_mode == tributo_it.RuntimeBuildInputMode.LOCAL_MIRROR
        with build_count.get_lock():
            build_count.value += 1
        time.sleep(0.2)
        built.value = 1
        return image_id

    monkeypatch.setattr(tributo_it, "_lock_directory", lambda: lock_dir)
    monkeypatch.setattr(tributo_it, "_docker_daemon_identity", lambda: "daemon")
    monkeypatch.setattr(tributo_it, "_image_inspect", fake_inspect)
    monkeypatch.setattr(tributo_it, "_build_runtime", fake_build)
    monkeypatch.setattr(
        tributo_it, "validate_runtime_image", lambda _identity: image_id
    )
    processes = [
        context.Process(
            target=_prepare_runtime_worker,
            args=(profile, start, results),
        )
        for _ in range(2)
    ]
    for process in processes:
        process.start()
    start.set()
    for process in processes:
        process.join(timeout=3)
        assert process.exitcode == 0

    assert build_count.value == 1
    assert {results.get(timeout=1) for _ in processes} == {
        "build",
        "concurrent-local",
    }


def test_prepare_runtime_propagates_canonical_build_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _write_profile(tmp_path / "repository")
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(mode=0o700)
    build_modes: list[tributo_it.RuntimeBuildInputMode] = []

    def fake_build(
        _identity: tributo_it.RuntimeIdentity,
        *,
        build_input_mode: tributo_it.RuntimeBuildInputMode,
    ) -> str:
        build_modes.append(build_input_mode)
        return "sha256:image"

    monkeypatch.setattr(tributo_it, "_lock_directory", lambda: lock_dir)
    monkeypatch.setattr(tributo_it, "_docker_daemon_identity", lambda: "daemon")
    monkeypatch.setattr(tributo_it, "_image_inspect", lambda _reference: None)
    monkeypatch.setattr(tributo_it, "_build_runtime", fake_build)

    prepared = tributo_it.prepare_runtime(
        profile,
        platform="linux/amd64",
        build_input_mode=tributo_it.RuntimeBuildInputMode.CANONICAL,
    )

    assert prepared.source == "build"
    assert prepared.image_id == "sha256:image"
    assert build_modes == [tributo_it.RuntimeBuildInputMode.CANONICAL]


def test_compose_contract_rejects_service_level_build(tmp_path: Path) -> None:
    profile = _write_profile(tmp_path)
    identity = tributo_it.runtime_identity(profile, "linux/amd64")
    runtime = tributo_it.PreparedRuntime(identity, "sha256:image", "local")
    config = {
        "services": {
            "ray-head": {"build": {"context": "."}},
        }
    }
    with pytest.raises(tributo_it.TributoITError, match="must not define build"):
        tributo_it.validate_compose_contract(config, runtime, profile)


def test_compose_contract_accepts_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _write_host_uv_profile(tmp_path)
    _fake_host_uv(monkeypatch, version="0.11.23")
    identity = tributo_it.runtime_identity(profile, "linux/amd64")
    runtime = tributo_it.PreparedRuntime(identity, "sha256:image", "local")

    tributo_it.validate_compose_contract(
        _compose_contract_config(identity.local_tag, profile.minio_image),
        runtime,
        profile,
    )


def test_compose_contract_rejects_root_runtime_service_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _write_host_uv_profile(tmp_path)
    _fake_host_uv(monkeypatch, version="0.11.23")
    identity = tributo_it.runtime_identity(profile, "linux/amd64")
    runtime = tributo_it.PreparedRuntime(identity, "sha256:image", "local")
    config = _compose_contract_config(identity.local_tag, profile.minio_image)
    services = config["services"]
    assert isinstance(services, dict)
    ray_head = services["ray-head"]
    assert isinstance(ray_head, dict)
    ray_head["user"] = "0:100"

    with pytest.raises(tributo_it.TributoITError, match="must not.*root"):
        tributo_it.validate_compose_contract(config, runtime, profile)


def test_registry_runtime_is_resolved_and_pulled_by_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    digest = "sha256:" + "a" * 64
    commands: list[list[str]] = []

    def fake_run(
        args: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        commands.append(args)
        if "imagetools" in args:
            return subprocess.CompletedProcess(args, 0, f"Digest: {digest}\n", "")
        return subprocess.CompletedProcess(args, 0, "pulled\n", "")

    monkeypatch.setattr(tributo_it, "_run", fake_run)
    monkeypatch.setattr(tributo_it, "_image_inspect", lambda _reference: None)
    result, pinned = tributo_it._pull_registry_runtime(
        "ghcr.io/example/runtime:data-key", wait_seconds=0
    )

    assert result.returncode == 0
    assert pinned == f"ghcr.io/example/runtime:data-key@{digest}"
    assert commands[-1] == ["docker", "pull", pinned]


def test_registry_miss_accepts_exact_ghcr_not_found_response() -> None:
    reference = "ghcr.io/example/runtime:data-key"

    assert tributo_it._registry_miss(
        f"ERROR: {reference}: not found\n",
        reference,
    )


@pytest.mark.parametrize(
    "marker",
    ("manifest unknown", "manifest not found", "name unknown", "404 not found"),
)
def test_registry_miss_accepts_oci_marker_for_exact_reference(marker: str) -> None:
    reference = "ghcr.io/example/runtime:data-key"

    assert tributo_it._registry_miss(f"ERROR: {reference}: {marker}\n", reference)


@pytest.mark.parametrize(
    "output",
    (
        "ERROR: failed to authorize: unexpected status: 403 Forbidden",
        "ERROR: denied: permission_denied: write_package",
        "ERROR: failed to do request: dial tcp: network is unreachable",
        "ERROR: ghcr.io/example/other:data-key: not found",
        "ERROR: ghcr.io/example/other:data-key: manifest unknown",
        (
            "Inspecting ghcr.io/example/runtime:data-key\n"
            "ERROR: ghcr.io/example/other:data-key: manifest unknown"
        ),
        (
            "ERROR: ghcr.io/example/runtime:data-key: manifest unknown\n"
            "ERROR: failed to authorize: unexpected status: 403 Forbidden"
        ),
    ),
)
def test_registry_miss_rejects_non_missing_failures(output: str) -> None:
    assert not tributo_it._registry_miss(
        output,
        "ghcr.io/example/runtime:data-key",
    )


def test_publish_runtime_builds_and_pushes_exact_missing_tag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _write_profile(tmp_path)
    identity = tributo_it.runtime_identity(profile, "linux/amd64")
    registry = "ghcr.io/example/runtime"
    remote = f"{registry}:{profile.name}-{identity.runtime_key}"
    digest = "sha256:" + "a" * 64
    prepared = tributo_it.PreparedRuntime(identity, "sha256:image", "build")
    pulls = iter(
        (
            (
                subprocess.CompletedProcess(
                    ["docker", "buildx"], 1, "", f"ERROR: {remote}: not found\n"
                ),
                None,
            ),
            (
                subprocess.CompletedProcess(["docker", "pull"], 0, "pulled", ""),
                f"{remote}@{digest}",
            ),
        )
    )
    commands: list[list[str]] = []
    prepare_kwargs: dict[str, object] = {}

    def fake_prepare_runtime(
        *_args: object, **kwargs: object
    ) -> tributo_it.PreparedRuntime:
        prepare_kwargs.update(kwargs)
        return prepared

    monkeypatch.setattr(
        tributo_it,
        "_pull_registry_runtime",
        lambda _reference, *, wait_seconds: next(pulls),
    )
    monkeypatch.setattr(tributo_it, "prepare_runtime", fake_prepare_runtime)
    monkeypatch.setattr(
        tributo_it,
        "validate_runtime_image",
        lambda _identity, _reference=None: "sha256:image",
    )
    monkeypatch.setattr(
        tributo_it,
        "_run",
        lambda args, **_kwargs: (
            commands.append(args) or subprocess.CompletedProcess(args, 0, "", "")
        ),
    )

    tributo_it.publish_runtime(
        profile,
        platform="linux/amd64",
        registry=registry,
        build_input_mode=tributo_it.RuntimeBuildInputMode.CANONICAL,
    )

    assert prepare_kwargs == {
        "platform": "linux/amd64",
        "allow_build": True,
        "build_input_mode": tributo_it.RuntimeBuildInputMode.CANONICAL,
    }
    assert commands == [
        ["docker", "tag", identity.local_tag, remote],
        ["docker", "push", remote],
    ]


@pytest.mark.parametrize("registry", ["docker.io", "ghcr.io"])
@pytest.mark.parametrize("use_mirror", [None, False])
@pytest.mark.parametrize("wrong_digest", [False, True])
def test_digest_image_sources_keep_pins_and_verify_downloads(
    monkeypatch: pytest.MonkeyPatch,
    registry: str,
    use_mirror: bool | None,
    wrong_digest: bool,
) -> None:
    reference = f"{registry}/example/tool:1@sha256:" + "b" * 64
    mirror = tributo_it._domestic_mirror_reference(reference)
    selected = mirror if use_mirror is None else reference
    image_id = "sha256:" + "c" * 64
    commands: list[list[str]] = []
    pulled = False
    tagged = False

    def inspect(target: str) -> dict[str, object] | None:
        if pulled and target == selected:
            return {
                "Id": image_id,
                "RepoDigests": [
                    selected if not wrong_digest else "example:1@sha256:" + "d" * 64
                ],
            }
        if tagged and target == reference.split("@", 1)[0]:
            return {"Id": image_id}
        return None

    def run(args: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal pulled, tagged
        commands.append(args)
        if args[1] == "pull":
            assert args == ["docker", "pull", "--platform", "linux/amd64", selected]
            pulled = True
        else:
            assert args == ["docker", "tag", image_id, reference.split("@", 1)[0]]
            tagged = True
        return subprocess.CompletedProcess(args, 0, "", "")

    if use_mirror is False:
        monkeypatch.setattr(
            tributo_it,
            "_domestic_mirror_reference",
            lambda _: pytest.fail("canonical source must not resolve a mirror"),
        )
    monkeypatch.setattr(tributo_it, "_image_inspect", inspect)
    monkeypatch.setattr(tributo_it, "_run", run)
    monkeypatch.setattr(tributo_it, "docker_platform", lambda: "linux/amd64")
    options = {} if use_mirror is None else {"use_mirror": use_mirror}
    if wrong_digest:
        with pytest.raises(tributo_it.TributoITError, match="digest mismatch"):
            tributo_it.ensure_digest_image(reference, **options)
        assert not tagged
        assert len(commands) == 1
    else:
        assert tributo_it.ensure_digest_image(reference, **options) == image_id
        assert tagged


def test_digest_image_gets_readable_tag_without_overwriting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = "example/tool:1@sha256:" + "b" * 64
    readable_tag = reference.split("@", 1)[0]
    image_id = "sha256:" + "c" * 64
    tagged = False

    def fake_inspect(target: str) -> dict[str, object] | None:
        if target == reference:
            return {
                "Id": image_id,
                "RepoDigests": [reference],
            }
        if target == readable_tag and tagged:
            return {"Id": image_id}
        return None

    def fake_run(
        args: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        nonlocal tagged
        assert args == ["docker", "tag", image_id, readable_tag]
        tagged = True
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(tributo_it, "_image_inspect", fake_inspect)
    monkeypatch.setattr(tributo_it, "_run", fake_run)

    assert tributo_it.ensure_digest_image(reference) == image_id
    assert tagged


def test_digest_image_refuses_to_move_existing_readable_tag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = "example/tool:1@sha256:" + "e" * 64
    wrong = "example/tool:1@sha256:" + "f" * 64

    monkeypatch.setattr(
        tributo_it,
        "_image_inspect",
        lambda reference: (
            {"Id": "sha256:wrong", "RepoDigests": [wrong]}
            if reference == "example/tool:1"
            else None
        ),
    )

    with pytest.raises(tributo_it.TributoITError, match="refusing to overwrite"):
        tributo_it.ensure_digest_image(expected)


def test_run_data_ingestion_cli_dispatches_without_platform_argument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _write_profile(tmp_path)
    called: list[tributo_it.RuntimeProfile] = []
    monkeypatch.setattr(tributo_it, "load_profile", lambda _name: profile)
    monkeypatch.setattr(tributo_it, "run_data_ingestion", called.append)

    assert tributo_it.main(["run-data-ingestion"]) == 0
    assert called == [profile]


def test_publish_runtime_cli_propagates_canonical_build_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _write_profile(tmp_path)
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(tributo_it, "load_profile", lambda _name: profile)
    monkeypatch.setattr(
        tributo_it,
        "publish_runtime",
        lambda _profile, **kwargs: calls.append(kwargs),
    )

    assert (
        tributo_it.main(
            [
                "publish-runtime",
                "--profile",
                profile.name,
                "--platform",
                "linux/amd64",
                "--build-input-mode",
                "canonical",
                "--registry",
                "ghcr.io/example/runtime",
            ]
        )
        == 0
    )
    assert calls == [
        {
            "platform": "linux/amd64",
            "registry": "ghcr.io/example/runtime",
            "build_input_mode": tributo_it.RuntimeBuildInputMode.CANONICAL,
        }
    ]


def test_runtime_image_workflow_selects_canonical_build_inputs() -> None:
    workflow = (
        Path(__file__).resolve().parents[2]
        / ".github"
        / "workflows"
        / "it-runtime-image.yml"
    ).read_text(encoding="utf-8")

    assert "docker/setup-buildx-action" in workflow
    assert "driver: docker-container" in workflow
    assert "--build-input-mode canonical" in workflow
    trigger_paths = workflow.split("    paths:\n", 1)[1].split(
        "  workflow_dispatch:", 1
    )[0]
    assert '      - "tools/tributo-runtime-full.json"' in trigger_paths
    assert '      - "tools/runtime_image_contract.py"' in trigger_paths


def test_container_states_capture_ownership_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container_id = "a" * 64
    unlabeled_id = "b" * 64
    output = (
        f"{container_id}\trunning\tray-head\ttributo-other-run\n"
        f"{unlabeled_id}\texited\tstandalone\t\n"
    )
    monkeypatch.setattr(
        tributo_it,
        "_run",
        lambda args, **_kwargs: subprocess.CompletedProcess(args, 0, output, ""),
    )

    assert tributo_it._container_states() == {
        container_id: tributo_it.ContainerSnapshot(
            state="running",
            name="ray-head",
            compose_project="tributo-other-run",
        ),
        unlabeled_id: tributo_it.ContainerSnapshot(
            state="exited",
            name="standalone",
            compose_project="",
        ),
    }


def test_container_diagnostic_baseline_failure_is_advisory(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail() -> dict[str, tributo_it.ContainerSnapshot]:
        raise tributo_it.TributoITError("diagnostic unavailable")

    monkeypatch.setattr(tributo_it, "_container_states", fail)

    assert tributo_it._capture_container_diagnostic_baseline() is None
    assert "owned-project checks remain authoritative" in capsys.readouterr().err


def test_external_container_activity_is_reported_without_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    container_id = "c" * 64
    before = {
        container_id: tributo_it.ContainerSnapshot(
            state="created",
            name="other-ray-worker",
            compose_project="tributo-other-run",
        )
    }
    monkeypatch.setattr(
        tributo_it,
        "_container_states",
        lambda: {
            container_id: tributo_it.ContainerSnapshot(
                state="running",
                name="other-ray-worker",
                compose_project="tributo-other-run",
            )
        },
    )

    tributo_it._report_external_container_activity(
        "tributo-ingestion-current",
        before,
    )

    diagnostic = capsys.readouterr().err
    assert "Concurrent external Docker activity detected and ignored" in diagnostic
    assert "tributo-other-run" in diagnostic
    assert "tributo-ingestion-current" in diagnostic


def test_new_external_container_is_reported_without_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    new_id = "e" * 64
    monkeypatch.setattr(
        tributo_it,
        "_container_states",
        lambda: {
            new_id: tributo_it.ContainerSnapshot(
                state="running",
                name="unrelated-service",
                compose_project="another-project",
            )
        },
    )

    tributo_it._report_external_container_activity(
        "tributo-ingestion-current",
        {},
    )

    diagnostic = capsys.readouterr().err
    assert new_id in diagnostic
    assert '"before": "<missing>"' in diagnostic
    assert "another-project" in diagnostic


def test_external_container_diagnostic_failure_does_not_fail_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = {
        "d" * 64: tributo_it.ContainerSnapshot(
            state="running",
            name="other-service",
            compose_project="tributo-other-run",
        )
    }

    def fail() -> dict[str, tributo_it.ContainerSnapshot]:
        raise tributo_it.TributoITError("diagnostic unavailable")

    monkeypatch.setattr(tributo_it, "_container_states", fail)

    tributo_it._report_external_container_activity(
        "tributo-ingestion-current",
        before,
    )

    assert "owned-project checks remain authoritative" in capsys.readouterr().err


def test_image_diagnostics_exclude_pulled_digest_only_references(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dangling_id = "sha256:" + "1" * 64
    pulled_id = "sha256:" + "2" * 64

    def fake_run(
        args: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if "dangling=true" in args:
            return subprocess.CompletedProcess(args, 0, f"{dangling_id}\n", "")
        if "inspect" in args:
            return subprocess.CompletedProcess(
                args,
                0,
                '["example/runtime@sha256:' + "3" * 64 + '"]',
                "",
            )
        return subprocess.CompletedProcess(
            args,
            0,
            f"example/runtime\t<none>\t{pulled_id}\n",
            "",
        )

    monkeypatch.setattr(tributo_it, "_run", fake_run)

    assert tributo_it._diagnostic_image_ids() == {dangling_id}


def test_new_image_artifacts_are_advisory(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    new_id = "sha256:" + "4" * 64
    monkeypatch.setattr(
        tributo_it,
        "_diagnostic_image_ids",
        lambda: {new_id},
    )

    tributo_it._report_new_image_artifacts(
        "tributo-ingestion-current",
        set(),
    )

    diagnostic = capsys.readouterr().err
    assert "detected and ignored" in diagnostic
    assert new_id in diagnostic


def test_image_diagnostic_failures_are_advisory(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail() -> set[str]:
        raise tributo_it.TributoITError("diagnostic unavailable")

    monkeypatch.setattr(tributo_it, "_diagnostic_image_ids", fail)

    assert tributo_it._capture_image_diagnostic_baseline() is None
    tributo_it._report_new_image_artifacts(
        "tributo-ingestion-current",
        set(),
    )
    diagnostic = capsys.readouterr().err
    assert diagnostic.count("owned-project checks remain authoritative") == 2


def test_project_resources_are_queried_by_exact_compose_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []

    def fake_run(
        args: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        commands.append(args)
        return subprocess.CompletedProcess(args, 0, "owned-resource-id\n", "")

    monkeypatch.setattr(tributo_it, "_run", fake_run)

    assert tributo_it._project_resource_ids("tributo-ingestion-current") == {
        "containers": ["owned-resource-id"],
        "networks": ["owned-resource-id"],
        "volumes": ["owned-resource-id"],
    }
    assert len(commands) == 3
    assert all(
        "label=com.docker.compose.project=tributo-ingestion-current" in command
        for command in commands
    )


def test_owned_project_residue_remains_a_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        tributo_it,
        "_project_resource_ids",
        lambda _project: {
            "containers": [],
            "networks": ["owned-network-id"],
            "volumes": [],
        },
    )

    with pytest.raises(tributo_it.TributoITError, match="still owns resources"):
        tributo_it._assert_project_absent("tributo-ingestion-current")


@pytest.mark.parametrize("failure", [None, "start", "body", "interrupt", "cleanup"])
def test_shared_compose_lifecycle_cleans_up_after_each_failure_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None
) -> None:
    profile = _write_profile(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname='example'\nversion='1.0'\n"
    )
    runtime = tributo_it.PreparedRuntime(
        tributo_it.runtime_identity(profile, "linux/amd64"),
        "sha256:" + "a" * 64,
        "local",
    )
    commands: list[list[str]] = []

    def run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(args)
        if (failure == "start" and "up" in args) or (
            failure == "cleanup" and "down" in args
        ):
            raise tributo_it.TributoITError(f"{failure} failed")
        config = _compose_contract_config(
            runtime.identity.local_tag, profile.minio_image
        )
        return subprocess.CompletedProcess(
            args, 0, json.dumps(config) if "config" in args else "", ""
        )

    monkeypatch.setattr(tributo_it, "ROOT", tmp_path)
    monkeypatch.setattr(tributo_it, "_run", run)
    monkeypatch.setattr(tributo_it, "docker_platform", lambda: "linux/amd64")
    monkeypatch.setattr(tributo_it, "prepare_runtime", lambda *args, **kwargs: runtime)
    monkeypatch.setattr(tributo_it, "ensure_digest_image", lambda *args: None)
    monkeypatch.setattr(tributo_it, "_local_digest_reference", lambda ref: ref)
    monkeypatch.setattr(
        tributo_it, "_image_inspect", lambda ref: {"Id": runtime.image_id}
    )
    monkeypatch.setattr(
        tributo_it,
        "_compose_environment",
        lambda project, *args, **kwargs: {"COMPOSE_PROJECT_NAME": project},
    )
    monkeypatch.setattr(tributo_it, "_project_resource_ids", lambda project: {})
    monkeypatch.setattr(tributo_it, "_wait_for_services", lambda env: None)
    monkeypatch.setattr(tributo_it, "_snapshot_digest_in_service", lambda *args: "same")
    monkeypatch.setattr(tributo_it, "_project_version_in_service", lambda *args: "1.0")
    monkeypatch.setattr(tributo_it, "_capture_image_diagnostic_baseline", lambda: None)
    monkeypatch.setattr(
        tributo_it, "_capture_container_diagnostic_baseline", lambda: None
    )
    expected = (
        nullcontext()
        if failure is None
        else pytest.raises(
            SystemExit if failure == "interrupt" else tributo_it.TributoITError
        )
    )
    with expected:
        with tributo_it.docker_ray_suite(
            profile,
            project_prefix="tributo-tune-it",
            project="tributo-tune-it-test",
            log_dir=tmp_path,
        ) as suite:
            assert suite.env["OMP_NUM_THREADS"] == "1"
            if failure == "body":
                raise ValueError("test failed")
            if failure == "interrupt":
                raise SystemExit(130)
    down = next(command for command in commands if "down" in command)
    assert "--volumes" in down and "--remove-orphans" in down
    up = next(command for command in commands if "up" in command)
    assert "--no-build" in up and up[up.index("--pull") + 1] == "never"
    assert (tmp_path / "tributo-tune-it-test-final-docker-df.txt").is_file()


@pytest.mark.parametrize(
    ("selection", "head_cpus", "expected_head_cpus"),
    [
        pytest.param("ci", None, "0", id="ci-default"),
        pytest.param("full", None, "0", id="full-default"),
        pytest.param("preflight", None, "0", id="preflight"),
        pytest.param("ci", "", "0", id="empty-head-cpus"),
        pytest.param("ci", "2", "2", id="explicit-head-cpus"),
        pytest.param("ci", "0", "0", id="zero-head-cpus"),
    ],
)
def test_model_export_keeps_preflight_and_full_suite_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    selection: str,
    head_cpus: str | None,
    expected_head_cpus: str,
) -> None:
    from tools import compose_suite_it as suites

    monkeypatch.delenv("TRIBUTO_IT_RAY_HEAD_CPUS", raising=False)
    if head_cpus is not None:
        monkeypatch.setenv("TRIBUTO_IT_RAY_HEAD_CPUS", head_cpus)
    calls: list[tuple[str, ...]] = []
    opened: list[dict[str, object]] = []
    monkeypatch.setattr(
        suites,
        "_suite_directory",
        lambda prefix: ("tributo-model-export-test", tmp_path),
    )
    monkeypatch.setattr(
        tributo_it, "create_source_snapshot", lambda *args, **kwargs: "digest"
    )
    monkeypatch.setattr(tributo_it, "load_profile", lambda *args: None)
    monkeypatch.setattr(
        tributo_it,
        "_run_streamed",
        lambda command, env, log: log.write_text(
            "tests/training/exporters/test_first_party_conformance.py::test_example\n"
        ),
    )

    @contextmanager
    def lifecycle(*args: object, **kwargs: object) -> Iterator[None]:
        opened.append(kwargs)
        yield

    monkeypatch.setattr(tributo_it, "docker_ray_suite", lifecycle)
    monkeypatch.setattr(
        suites, "_pytest", lambda suite, targets, **kwargs: calls.append(targets)
    )
    suites.run_model_export(
        "full" if selection == "preflight" else selection,
        preflight_only=selection == "preflight",
    )
    if selection == "preflight":
        assert opened == [] and calls == []
    else:
        environment = opened[0]["environment"]
        assert isinstance(environment, dict)
        assert environment["TRIBUTO_IT_SOURCE_ROOT"] == str(
            tmp_path / "preflight-source"
        )
        assert environment.get("TRIBUTO_IT_RAY_HEAD_CPUS", "0") == expected_head_cpus
        assert calls[:2] == [
            ("tests/integration/test_it_component_versions.py",),
            ("tests/training/exporters/test_first_party_conformance.py",),
        ]
        assert calls[2:] == (
            [
                (
                    "tests/integration/test_export_s3.py",
                    "tests/integration/test_minio_compat.py",
                )
            ]
            if selection == "full"
            else []
        )


def test_compose_suite_cli_rejects_an_unsafe_project_before_docker() -> None:
    env = os.environ.copy()
    env["COMPOSE_PROJECT_NAME"] = "../other-project"
    result = subprocess.run(
        [sys.executable, "tools/tributo_it.py", "run-tune"],
        cwd=tributo_it.ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 1
    assert result.stderr.startswith("ERROR: COMPOSE_PROJECT_NAME")
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("head_cpus", "expected_head_cpus"),
    [
        pytest.param(None, "0", id="default"),
        pytest.param("", "0", id="empty"),
        pytest.param("2", "2", id="explicit"),
        pytest.param("0", "0", id="zero"),
    ],
)
def test_tune_runner_preserves_worker_scaling_before_tests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    head_cpus: str | None,
    expected_head_cpus: str,
) -> None:
    from tools import compose_suite_it as suites

    monkeypatch.delenv("TRIBUTO_IT_RAY_HEAD_CPUS", raising=False)
    if head_cpus is not None:
        monkeypatch.setenv("TRIBUTO_IT_RAY_HEAD_CPUS", head_cpus)
    calls: list[object] = []
    monkeypatch.setattr(
        suites, "_suite_directory", lambda prefix: ("tributo-tune-it-test", tmp_path)
    )
    monkeypatch.setattr(tributo_it, "load_profile", lambda name: None)

    @contextmanager
    def lifecycle(*args: object, **kwargs: object) -> Iterator[None]:
        environment = kwargs.get("environment", {})
        assert isinstance(environment, dict)
        assert environment.get("TRIBUTO_IT_RAY_HEAD_CPUS", "0") == expected_head_cpus
        yield

    monkeypatch.setattr(tributo_it, "docker_ray_suite", lifecycle)
    monkeypatch.setattr(
        suites,
        "_wait_for_nodes",
        lambda suite, count, timeout: calls.append(("ready", count, timeout)),
    )
    monkeypatch.setattr(
        suites,
        "_scale_workers",
        lambda suite, count, timeout: calls.append(("scale", count, timeout)),
    )
    monkeypatch.setattr(
        suites, "_pytest", lambda suite, targets, **kwargs: calls.append(targets)
    )
    suites.run_tune()
    assert calls == [
        ("ready", 2, 60),
        ("scale", 2, 60),
        ("scale", 3, 60),
        ("tests/integration/test_tune_ray_cluster.py",),
    ]


@pytest.mark.parametrize(
    ("selection", "head_cpus", "expected_head_cpus"),
    [
        pytest.param("all", None, "1", id="all-default"),
        pytest.param("train-tune", None, "1", id="train-tune-default"),
        pytest.param("xgboost-quality", None, "1", id="xgboost-quality"),
        pytest.param("all", "", "1", id="empty-head-cpus"),
        pytest.param("all", "2", "2", id="explicit-head-cpus"),
        pytest.param("all", "0", "0", id="zero-head-cpus"),
    ],
)
def test_algorithm_runner_preserves_bundle_delivery_and_suite_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    selection: str,
    head_cpus: str | None,
    expected_head_cpus: str,
) -> None:
    from tools import compose_suite_it as suites

    monkeypatch.delenv("TRIBUTO_IT_RAY_HEAD_CPUS", raising=False)
    if head_cpus is not None:
        monkeypatch.setenv("TRIBUTO_IT_RAY_HEAD_CPUS", head_cpus)
    bundles: list[str] = []
    tests: list[tuple[tuple[str, ...], dict[str, object]]] = []
    commands: list[list[str]] = []
    scaled_workers: list[int] = []
    fixture = tmp_path / "bundle"
    fixture.mkdir()
    (fixture / "manifest.json").write_text("{}")
    suite = SimpleNamespace(
        env={},
        log_dir=tmp_path,
        runtime=SimpleNamespace(
            image_id="sha256:" + "a" * 64,
            identity=SimpleNamespace(local_tag="runtime:local"),
        ),
        command=lambda *args: ["docker", "compose", *args],
    )
    monkeypatch.setattr(
        suites,
        "_suite_directory",
        lambda prefix: ("tributo-algorithm-contract-it-test", tmp_path),
    )
    monkeypatch.setattr(suites, "_build_wheel", lambda *args: tmp_path / "tributo.whl")
    monkeypatch.setattr(
        suites,
        "_fixture_bundle",
        lambda name, directory, **kwargs: bundles.append(name) or fixture,
    )
    monkeypatch.setattr(suites, "_copy_bundle", lambda *args: None)
    monkeypatch.setattr(
        suites,
        "_scale_workers",
        lambda suite, count, timeout: scaled_workers.append(count),
    )
    monkeypatch.setattr(suites, "_wait_for_nodes", lambda *args: None)
    monkeypatch.setattr(tributo_it, "load_profile", lambda name: None)

    @contextmanager
    def lifecycle(*args: object, **kwargs: object) -> Iterator[SimpleNamespace]:
        environment = kwargs.get("environment", {})
        assert isinstance(environment, dict)
        assert environment.get("TRIBUTO_IT_RAY_HEAD_CPUS", "0") == expected_head_cpus
        assert kwargs["start_args"][-2:] == ("--scale", "ray-worker=1")
        yield suite

    monkeypatch.setattr(tributo_it, "docker_ray_suite", lifecycle)
    monkeypatch.setattr(
        tributo_it,
        "_run",
        lambda args, **kwargs: (
            commands.append(args) or subprocess.CompletedProcess(args, 0, "", "")
        ),
    )
    installs: list[list[str]] = []
    monkeypatch.setattr(
        tributo_it,
        "_run_streamed",
        lambda command, env, log: installs.append(command),
    )
    monkeypatch.setattr(
        suites,
        "_pytest",
        lambda suite, targets, **kwargs: tests.append((targets, kwargs)),
    )
    suites.run_algorithm_contract(selection)
    assert (
        tributo_it._parser()
        .parse_args(["run-algorithm-contract", "--suite", selection])
        .suite
        == selection
    )
    assert scaled_workers == [2]
    targets, options = tests[0]
    environment = options["environment"]
    assert options["markers"] == "integration and slow"
    assert options["timeout"] == 7200
    assert environment["TRIBUTO_CORE_WHEEL"].endswith("/tributo.whl")
    assert environment["TRIBUTO_ALGORITHM_IMAGE_DIGEST"] == "a" * 64
    copied_logs = {
        command[3]
        for command in commands
        if command[2] == "cp" and command[3].startswith("ray-head:")
    }
    if selection != "xgboost-quality":
        assert (
            "ray-head:/workspace/tributo-work/algorithm-contract-ray-jobs.log"
            in copied_logs
        )
    if selection in {"all", "xgboost-quality"}:
        assert environment["TRIBUTO_DOCKER_XGBOOST_QUALITY"] == "1"
        for name in ("TRIBUTO_XGBOOST_QUALITY_RESULT", "TRIBUTO_XGBOOST_QUALITY_LOG"):
            assert f"ray-head:{environment[name]}" in copied_logs
        assert "tests/training/test_xgboost_quality.py" in targets
    diagnostic = next(command for command in commands if "timeout" in command)
    compile(diagnostic[-1], "job-diagnostics", "exec")
    assert any(
        "ray-head:/workspace/tributo-work/job-diagnostics" in command
        for command in commands
    )
    if selection in {"all", "xgboost-quality"}:
        assert len(installs) == 1
        install = installs[0]
        assert "--no-deps" in install and "--no-index" in install
        assert (
            install[install.index("--target") + 1]
            == environment["TRIBUTO_CORE_WHEEL_SITE"]
        )
        assert install[-1] == environment["TRIBUTO_CORE_WHEEL"]
    if selection == "all":
        assert bundles == ["torch_recipe_algorithm_plugin", "offline_algorithm_plugin"]
        assert "tests/training/test_graph_core_gate.py" in targets
        assert (
            environment["TRIBUTO_OFFLINE_ALGORITHM_BUNDLE_SHA256"]
            == hashlib.sha256(
                (tmp_path / "offline-bundle.zip").read_bytes()
            ).hexdigest()
        )
    elif selection == "train-tune":
        assert installs == []
        assert environment["TRIBUTO_CORE_WHEEL_SITE"] == ""
        assert bundles == ["torch_recipe_algorithm_plugin"]
        assert len(targets) == 2 and all(
            target.startswith("tests/training/test_dnn_pu_training.py::")
            for target in targets
        )
        assert environment["TRIBUTO_OFFLINE_ALGORITHM_BUNDLE_SHA256"] == ""
    else:
        assert bundles == []
        assert targets == ("tests/training/test_xgboost_quality.py",)
        assert environment["TRIBUTO_OFFLINE_ALGORITHM_BUNDLE_SHA256"] == ""


def test_core_wheel_jobs_exclude_checkout_code_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support import core_wheel

    wheel = tmp_path / "tributo-2.1.0.dev0-py3-none-any.whl"
    wheel.write_bytes(b"wheel for digest selection")
    monkeypatch.setenv("TRIBUTO_CORE_WHEEL_SITE", str(tmp_path))
    runtime = core_wheel.core_wheel_runtime_env(
        wheel, env_vars={"PYTHONPATH": "/workspace/tributo-src/src", "GATE": "graph"}
    )

    assert "pip" not in runtime and "py_modules" not in runtime
    assert runtime["excludes"] == ["/src/", "/*.dist-info/"]
    assert runtime["env_vars"]["PYTHONPATH"] == str(tmp_path.resolve())
    assert runtime["env_vars"]["GATE"] == "graph"


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        pytest.param(None, None, id="installed-wheel-and-image-ray"),
        pytest.param("source", "outside the Wheel site", id="source-shadow"),
        pytest.param("metadata", "metadata is shadowed", id="metadata-shadow"),
        pytest.param("digest", "submitted Wheel digest", id="wrong-wheel"),
        pytest.param("ray-version", "cluster Ray runtime", id="ray-version-drift"),
        pytest.param("ray-origin", "cluster Ray runtime", id="ray-path-shadow"),
    ],
)
def test_core_wheel_origin_and_ray_evidence_reject_shadowing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: str | None,
    message: str | None,
) -> None:
    from tests.support import core_wheel

    site = tmp_path / "site"
    site.mkdir()
    ray_origin = str(tmp_path / "image" / "ray" / "__init__.py")
    for name, value in {
        "TRIBUTO_CORE_WHEEL_SITE": str(site),
        "TRIBUTO_CORE_WHEEL_SHA256": "a" * 64,
        "TRIBUTO_CORE_RAY_VERSION": "2.60.0",
        "TRIBUTO_CORE_RAY_ORIGIN": ray_origin,
    }.items():
        monkeypatch.setenv(name, value)
    modules = {
        "tributo": SimpleNamespace(
            __file__=str(
                (tmp_path / "src" if failure == "source" else site)
                / "tributo"
                / "__init__.py"
            )
        ),
        "ray": SimpleNamespace(
            __version__="2.59.0" if failure == "ray-version" else "2.60.0",
            __file__=str(tmp_path / "overlay" / "ray.py")
            if failure == "ray-origin"
            else ray_origin,
        ),
    }
    original_import = core_wheel.importlib.import_module
    monkeypatch.setattr(
        core_wheel.importlib,
        "import_module",
        lambda name: modules[name] if name in modules else original_import(name),
    )
    distribution = SimpleNamespace(
        version="2.1.0.dev0",
        locate_file=lambda name: tmp_path if failure == "metadata" else site,
        read_text=lambda name: json.dumps(
            {
                "archive_info": {
                    "hashes": {"sha256": ("b" if failure == "digest" else "a") * 64}
                }
            }
        ),
    )
    monkeypatch.setattr(
        core_wheel.importlib.metadata, "distribution", lambda name: distribution
    )
    monkeypatch.setattr(core_wheel.importlib.metadata, "version", lambda name: "2.60.0")

    if message is not None:
        with pytest.raises(AssertionError, match=message):
            core_wheel.assert_core_wheel_runtime()
    else:
        core_wheel.assert_core_wheel_runtime()
        assert f"ray=2.60.0 ({ray_origin})" in capsys.readouterr().out
