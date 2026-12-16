"""Unit tests for the reproducible full-runtime image builder."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from tests.support.runtime_versions import RAY_VERSION
from tools.build_tributo_image import (
    BASE_IMAGE,
    DOCKERFILE,
    PLATFORM_AUTO,
    PYTHON_VERSION,
    RUNTIME_EXTRAS,
    UV_VERSION,
    HostDependencyExport,
    ImageBuildError,
    _manifest_core,
    _prepare_pinned_image,
    build_command,
    build_image,
    canonical_json,
    detect_host_platform,
    load_config,
    local_base_image,
    pip_check_baseline,
    prepared_wheelhouse,
    sha256_bytes,
    wheel_records,
)
from tools.runtime_image_contract import (
    REQUIRED_DISTRIBUTION_VERSIONS,
    REQUIRED_DISTRIBUTIONS,
    REQUIRED_IMPORTS,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "tools" / "tributo-runtime-full.json"


@pytest.mark.parametrize("platform", ["linux/arm64", "linux/amd64"])
def test_full_runtime_requires_strict_dependency_preflight(platform: str) -> None:
    assert pip_check_baseline(platform) == ()
    dockerfile = (ROOT / "docker/tributo-runtime/Dockerfile").read_text()
    assert "python -m pip check" in dockerfile
    assert "is not supported on this platform" not in dockerfile
    assert "ARG PIP_INDEX_URL=https://pypi.org/simple" in dockerfile
    assert "ARG PIP_DEFAULT_TIMEOUT=15" in dockerfile
    assert 'PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT}"' in dockerfile
    assert "pip install --require-hashes" in dockerfile


def test_full_runtime_config_is_pinned_and_complete() -> None:
    config = load_config(CONFIG, root=ROOT)

    assert config.base_image == BASE_IMAGE
    assert config.base_image_mirror == BASE_IMAGE
    assert config.uv_version == UV_VERSION
    assert config.platform == detect_host_platform()
    assert config.runtime_extras == RUNTIME_EXTRAS
    assert config.external_wheelhouse is None


def test_old_release_config_resolves_to_the_official_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = json.loads(CONFIG.read_text(encoding="utf-8"))
    previous_source = f"registry.example/{BASE_IMAGE}"
    payload["base_image_mirror"] = previous_source
    monkeypatch.setattr("tools.build_tributo_image.BASE_IMAGE_MIRROR", previous_source)
    candidate = tmp_path / CONFIG.name
    candidate.write_text(json.dumps(payload), encoding="utf-8")

    config = load_config(candidate, root=ROOT)

    assert config.base_image_mirror == config.base_image == BASE_IMAGE


def test_locked_production_export_covers_required_distributions() -> None:
    config = load_config(CONFIG, root=ROOT)
    command = [
        "uv",
        "export",
        "--locked",
        "--offline",
        "--no-emit-project",
        "--no-default-groups",
        "--no-annotate",
        "--no-header",
    ]
    for extra in config.runtime_extras:
        command.extend(("--extra", extra))
    exported = subprocess.run(
        command, cwd=ROOT, check=True, capture_output=True, text=True, timeout=60
    ).stdout
    requirements = [
        Requirement(line.split("--hash=", 1)[0].strip())
        for line in exported.replace("\\\n", "").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    project_name = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["name"]
    required = {canonicalize_name(name) for name in REQUIRED_DISTRIBUTIONS}
    assert "test-integration" not in config.runtime_extras
    assert "--hash=sha256:" in exported
    for machine in ("aarch64", "x86_64"):
        environment = default_environment()
        environment.update(
            sys_platform="linux",
            platform_system="Linux",
            platform_machine=machine,
            python_version=PYTHON_VERSION,
            python_full_version=f"{PYTHON_VERSION}.0",
            extra="",
        )
        available = {
            canonicalize_name(requirement.name)
            for requirement in requirements
            if requirement.marker is None or requirement.marker.evaluate(environment)
        }
        # Core itself is installed from the separately built project Wheel.
        available.add(canonicalize_name(project_name))
        assert not (missing := required - available), (machine, sorted(missing))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("base_image", f"rayproject/ray:{RAY_VERSION}-py312"),
        ("base_image_mirror", f"registry.example/{BASE_IMAGE}"),
        ("uv_version", "0.11.22"),
        ("platform", "linux/ppc64le"),
    ],
)
def test_config_rejects_unpinned_or_unsupported_values(
    field: str, value: str, tmp_path: Path
) -> None:
    payload = json.loads(CONFIG.read_text(encoding="utf-8"))
    payload[field] = value
    candidate = tmp_path / "tributo-runtime-invalid.json"
    candidate.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ImageBuildError):
        load_config(candidate, root=ROOT)


@pytest.mark.parametrize(
    ("machine", "expected"),
    [
        ("arm64", "linux/arm64"),
        ("aarch64", "linux/arm64"),
        ("x86_64", "linux/amd64"),
    ],
)
def test_auto_platform_follows_host_architecture(
    machine: str, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "tools.build_tributo_image.host_platform.machine", lambda: machine
    )

    assert load_config(CONFIG, root=ROOT).platform == expected


def test_explicit_platform_overrides_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "tools.build_tributo_image.host_platform.machine", lambda: "arm64"
    )

    config = load_config(CONFIG, root=ROOT, platform_override="linux/amd64")

    assert config.platform == "linux/amd64"


def test_auto_is_the_default_config_value() -> None:
    payload = json.loads(CONFIG.read_text(encoding="utf-8"))

    assert payload["platform"] == PLATFORM_AUTO


def test_config_rejects_missing_and_unknown_keys(tmp_path: Path) -> None:
    payload = json.loads(CONFIG.read_text(encoding="utf-8"))
    payload.pop("runtime_extras")
    payload["unexpected"] = True
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ImageBuildError, match="keys differ"):
        load_config(path, root=ROOT)


def test_wheel_records_are_digest_only_and_deterministic(tmp_path: Path) -> None:
    wheel = tmp_path / "example_pkg-1.2.3-py3-none-any.whl"
    wheel.write_bytes(b"wheel-content")

    records = wheel_records(tmp_path)

    assert records == [
        {
            "filename": wheel.name,
            "name": "example-pkg",
            "version": "1.2.3",
            "size": len(b"wheel-content"),
            "sha256": sha256_bytes(b"wheel-content"),
        }
    ]
    assert "path" not in records[0]


def test_wheelhouse_context_copies_only_wheels(tmp_path: Path) -> None:
    wheel = tmp_path / "example_pkg-1.2.3-py3-none-any.whl"
    wheel.write_bytes(b"wheel-content")
    (tmp_path / "README.txt").write_text("ignored", encoding="utf-8")

    with prepared_wheelhouse(tmp_path) as context:
        assert (context / wheel.name).read_bytes() == b"wheel-content"
        assert not (context / "README.txt").exists()


def test_build_command_is_shell_free_and_uses_named_context() -> None:
    config = load_config(CONFIG, root=ROOT)
    command = build_command(
        config,
        root=ROOT,
        wheelhouse_context=Path("/tmp/empty-wheelhouse"),
        requirements_context=Path("/tmp/requirements"),
        project_wheelhouse_context=Path("/tmp/project-wheelhouse"),
        manifest_sha256="unsealed",
    )

    assert command[:4] == ["docker", "buildx", "build", "--load"]
    assert "--platform" in command
    assert "--file" in command
    assert str(DOCKERFILE) in command
    assert "--push" not in command
    assert "external-wheelhouse=/tmp/empty-wheelhouse" in command
    assert "locked-requirements=/tmp/requirements" in command
    assert "project-wheelhouse=/tmp/project-wheelhouse" in command
    assert f"BASE_IMAGE={local_base_image(config.platform)}" in command
    assert not any("UV_IMAGE=" in value for value in command)
    assert f"TRIBUTO_BASE_IMAGE={BASE_IMAGE}" in command
    assert f"TRIBUTO_RAY_VERSION={RAY_VERSION}" in command
    assert f"TRIBUTO_PLATFORM={config.platform}" in command
    assert f"TRIBUTO_RUNTIME_EXTRAS={','.join(RUNTIME_EXTRAS)}" in command
    expected_version = tomllib.loads(
        (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )["project"]["version"]
    assert f"TRIBUTO_VERSION={expected_version}" in command
    assert f"ARG TRIBUTO_VERSION={expected_version}" in DOCKERFILE.read_text(
        encoding="utf-8"
    )


def test_runtime_image_contract_is_shared_with_the_gate_job() -> None:
    gate_job = (
        ROOT / "tests" / "integrations" / "jobs" / "runtime_image_gate_job.py"
    ).read_text(encoding="utf-8")

    from tools import build_tributo_image

    assert build_tributo_image.REQUIRED_IMPORTS is REQUIRED_IMPORTS
    assert build_tributo_image.REQUIRED_DISTRIBUTIONS is REQUIRED_DISTRIBUTIONS
    assert (
        build_tributo_image.REQUIRED_DISTRIBUTION_VERSIONS
        is REQUIRED_DISTRIBUTION_VERSIONS
    )
    assert "from tools.runtime_image_contract import" in gate_job


def test_runtime_image_dockerfile_seals_and_generates_its_inventory() -> None:
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")

    expected_manifest_line = (
        "RUN printf '%s\\n' \""
        + "$"
        + '{TRIBUTO_MANIFEST_SHA256}" > /opt/tributo-image/manifest-seal'
    )
    assert expected_manifest_line in dockerfile
    assert "COPY --chown=ray:users tools/generate_distributions.py" in dockerfile
    assert "RUN python /opt/tributo-image/generate_distributions.py" in dockerfile


@pytest.mark.parametrize(
    ("pulled_digest", "architecture", "error"),
    [
        ("a" * 64, "arm64", None),
        ("b" * 64, "arm64", "digest mismatch"),
        ("a" * 64, "amd64", "platform mismatch"),
    ],
)
def test_official_pinned_image_pull_checks_digest_and_platform(
    monkeypatch: pytest.MonkeyPatch,
    pulled_digest: str,
    architecture: str,
    error: str | None,
) -> None:
    registry_tag = BASE_IMAGE.split("@", 1)[0]
    image = f"{registry_tag}@sha256:{'a' * 64}"
    calls: list[list[str]] = []

    def fake_run(args: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append(args)
        return SimpleNamespace(
            returncode=0,
            stdout=f"Digest: sha256:{pulled_digest}\n",
            stderr="",
        )

    monkeypatch.setattr("tools.build_tributo_image._run", fake_run)
    monkeypatch.setattr(
        "tools.build_tributo_image._inspect_image",
        lambda image, **kwargs: {"Os": "linux", "Architecture": architecture},
    )

    pull = ["docker", "pull", "--platform", "linux/arm64", image]
    if error:
        with pytest.raises(ImageBuildError, match=error):
            _prepare_pinned_image(
                canonical=image, local="tributo-example:arm64", platform="linux/arm64"
            )
        assert calls == [pull]
    else:
        _prepare_pinned_image(
            canonical=image, local="tributo-example:arm64", platform="linux/arm64"
        )
        assert calls == [pull, ["docker", "tag", image, "tributo-example:arm64"]]


def test_docker_environment_removes_all_proxy_spellings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:10080")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:10080")

    from tools.build_tributo_image import _no_pandafan_environment

    environment = _no_pandafan_environment()

    assert all(
        name not in environment
        for name in (
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        )
    )


def test_manifest_hash_is_canonical() -> None:
    left = {"b": 2, "a": [1, True]}
    right = {"a": [1, True], "b": 2}

    assert canonical_json(left) == canonical_json(right)
    assert sha256_bytes(canonical_json(left)) == sha256_bytes(canonical_json(right))


def test_build_image_seals_dependency_closure_without_docker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config(CONFIG, root=ROOT)
    built_manifests: list[str] = []

    def fake_build_once(*args: object, manifest_sha256: str, **kwargs: object) -> None:
        built_manifests.append(manifest_sha256)

    def fake_validate(
        *args: object, manifest_sha256: str, **kwargs: object
    ) -> dict[str, str]:
        return {"Id": "sha256:" + "a" * 64}

    distributions = {
        "bayesian-optimization": "1.4.3",
        "pip": "25.0",
        "ray": RAY_VERSION,
        "tributo": "1.0.0",
    }
    monkeypatch.setattr("tools.build_tributo_image._build_once", fake_build_once)
    dependency_export = HostDependencyExport(
        uv_version="0.12.5",
        content=f"ray=={RAY_VERSION} --hash=sha256:".encode() + b"a" * 64 + b"\n",
        sha256="a" * 64,
    )
    monkeypatch.setattr(
        "tools.build_tributo_image._host_dependency_export",
        lambda *args, **kwargs: dependency_export,
    )
    monkeypatch.setattr(
        "tools.build_tributo_image._prepare_pinned_images", lambda *args, **kwargs: None
    )
    monkeypatch.setattr("tools.build_tributo_image._validate_image", fake_validate)
    monkeypatch.setattr(
        "tools.build_tributo_image._installed_distributions",
        lambda *args, **kwargs: distributions,
    )

    manifest, profile = build_image(config, root=ROOT, output_dir=tmp_path / "result")

    assert built_manifests[0] == "unsealed"
    assert len(built_manifests[1]) == 64
    assert manifest["manifest_sha256"] == built_manifests[1]
    assert profile.image_digest == "a" * 64
    assert (tmp_path / "result" / "image-profile.json").is_file()


def test_manifest_core_contains_alpha_and_runtime_closure() -> None:
    config = load_config(CONFIG, root=ROOT)
    core = _manifest_core(
        config,
        root=ROOT,
        dependency_export=HostDependencyExport(
            uv_version="0.12.5",
            content=b"requirements",
            sha256="a" * 64,
        ),
        distributions={"ray": RAY_VERSION},
        external_wheels=[],
    )

    assert core["platform"] == config.platform
    assert core["runtime_extras"] == list(RUNTIME_EXTRAS)
    assert core["alpha_capabilities"] == ["explainability"]
    assert "torch_geometric" not in core["required_imports"]
    assert {"dowhy", "econml"}.isdisjoint(core["required_distributions"])
    assert "bayesian-optimization" in core["required_distributions"]
    assert core["pip_check_baseline"] == list(pip_check_baseline(config.platform))
    assert core["image_sources"]["base_image"]["mirror"] == BASE_IMAGE
    assert core["dependency_mode"] == "host-uv-export"
    assert core["host_uv_version"] == "0.12.5"
    assert core["requirements_sha256"] == "a" * 64


def test_runtime_gate_reads_platform_without_an_unversioned_python(
    tmp_path: Path,
) -> None:
    image = tmp_path / "image"
    image.mkdir()
    (image / "manifest.json").write_text('{"platform": "linux/arm64"}')
    tools = tmp_path / "bin"
    tools.mkdir()
    uv = tools / "uv"
    uv.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "assert sys.argv[1:5] == ['run', '--locked', '--no-sync', 'python']\n"
        "os.execv(sys.executable, [sys.executable, *sys.argv[5:]])\n"
    )
    uv.chmod(0o755)
    script = (ROOT / "scripts/run_runtime_image_it.sh").read_text()
    command = next(
        line for line in script.splitlines() if line.startswith("runtime_platform=")
    )
    environment = os.environ.copy()
    environment.update(PATH=str(tools), OUTPUT_DIR=str(tmp_path))
    result = subprocess.run(
        ["/bin/bash", "-c", command + '\nprintf "%s" "$runtime_platform"'],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "linux/arm64"
