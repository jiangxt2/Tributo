"""Static contract tying Docker IT images to uv.lock package versions."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

from tests.support.it_versions import load_it_component_versions
from tests.support.runtime_versions import RAY_VERSION
from tools.tributo_it import load_profile

ROOT = Path(__file__).parents[2]


def test_hf_export_dependency_version_boundaries() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    requirements = project["optional-dependencies"]["model-export-hf"]
    requirement = next(
        Requirement(text) for text in requirements if text.startswith("transformers")
    )
    for version in ("4.40.0", "4.57.6", "5.19.0", "5.20.0", "5.21.0", "5.22.0"):
        assert version in requirement.specifier
    for version in ("5.0.0", "5.10.0", "5.18.0", "5.23.0", "6.0.0"):
        assert version not in requirement.specifier


def _locked_versions() -> dict[str, str]:
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    return {package["name"]: package["version"] for package in lock["package"]}


def test_hive_connector_is_absent_from_runtime_dependencies() -> None:
    for root in (ROOT, ROOT / "docker/tributo-runtime/cpu"):
        project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
        lock = tomllib.loads((root / "uv.lock").read_text())
        assert "hive-ray" not in project["optional-dependencies"]
        assert "ray-hive" not in {item["name"] for item in lock["package"]}


def test_pyarrow_minimum_supported_version() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert "pyarrow>=23.0.1" in project["dependencies"]


def test_connector_extras_declare_minimum_supported_versions() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    connectors = {
        "ray-doris": ">=2.0",
        "ray-clickhouse": ">=2.0",
    }
    seen = set()
    for requirements in project["optional-dependencies"].values():
        for text in requirements:
            requirement = Requirement(text)
            if requirement.name in connectors:
                seen.add(requirement.name)
                assert str(requirement.specifier) == connectors[requirement.name]
                assert requirement.url is None
    assert seen == set(connectors)


def test_component_versions_match_lock_and_are_digest_pinned() -> None:
    versions = load_it_component_versions()
    locked = _locked_versions()
    package_keys = {
        "boto3": "BOTO3_VERSION",
        "botocore": "BOTOCORE_VERSION",
        "ray": "RAY_VERSION",
        "xgboost": "XGBOOST_VERSION",
        "onnx": "ONNX_VERSION",
        "onnxruntime": "ONNXRUNTIME_VERSION",
        "onnxmltools": "ONNXMLTOOLS_VERSION",
        "torch": "TORCH_VERSION",
        "transformers": "TRANSFORMERS_VERSION",
        "pyarrow": "PYARROW_VERSION",
        "pandas": "PANDAS_VERSION",
    }
    for package, key in package_keys.items():
        assert versions[key] == locked[package]

    assert re.fullmatch(r"3\.(12|13)", versions["PYTHON_VERSION"])
    python_tag = versions["PYTHON_VERSION"].replace(".", "")
    assert f":{versions['RAY_VERSION']}-py{python_tag}@sha256:" in versions["RAY_IMAGE"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", versions["UV_VERSION"])
    assert f":{versions['MINIO_RELEASE']}@sha256:" in versions["MINIO_IMAGE"]
    assert f":{versions['POSTGRES_VERSION']}@sha256:" in versions["POSTGRES_IMAGE"]
    for key in (
        "RAY_IMAGE",
        "MINIO_IMAGE",
        "POSTGRES_IMAGE",
    ):
        assert re.search(r"@sha256:[0-9a-f]{64}$", versions[key])


def test_dockerfiles_and_compose_consume_the_version_contract() -> None:
    dockerfile = (ROOT / "tests/integrations/Dockerfile.data-ingestion").read_text()
    compose = (
        ROOT / "tests/integrations/docker-compose.data-ingestion.yml"
    ).read_text()
    profile = load_profile("data-ingestion", root=ROOT).definition
    versions = load_it_component_versions()

    assert profile["python_version"] == "3.13"
    ray_version = re.escape(versions["RAY_VERSION"])
    assert re.fullmatch(
        rf"rayproject/ray:{ray_version}-py313@sha256:[0-9a-f]{{64}}",
        profile["base_image"],
    )
    assert profile["base_image_mirror"] == profile["base_image"]
    assert profile["dependency_mode"] == "host-uv-export"
    assert profile["torch_cpu"] is True
    assert profile["uv_version"] == versions["UV_VERSION"]
    assert profile["minio_image"] == versions["MINIO_IMAGE"]
    assert profile["postgres_image"] == versions["POSTGRES_IMAGE"]
    assert "postgresql" in profile["extras"]
    assert "uv_image" not in profile
    assert "tool_image" not in profile
    assert "ARG BASE_IMAGE" in dockerfile
    assert "FROM ${BASE_IMAGE}" in dockerfile
    assert "ARG UV_IMAGE" not in dockerfile
    assert "FROM ${UV_IMAGE}" not in dockerfile
    assert "COPY --from=uv" not in dockerfile
    assert "COPY --from=locked-requirements" in dockerfile
    assert "python -m pip install --require-hashes" in dockerfile
    assert "image: ${TRIBUTO_IT_RUNTIME_IMAGE:" in compose
    assert "image: ${TRIBUTO_IT_MINIO_IMAGE:" in compose
    assert compose.count("image: ${TRIBUTO_IT_RUNTIME_IMAGE:") >= 3
    assert "TRIBUTO_IT_TOOL_IMAGE" not in compose
    assert "python:3.12.13-alpine3.22" not in compose
    assert "/opt/hive/bin/beeline" not in compose
    assert "JAVA_TOOL_OPTIONS" not in compose
    assert "build:" not in compose


def test_full_runtime_profile_matches_the_image_builder_contract() -> None:
    profile = load_profile("runtime-full", root=ROOT).definition
    dockerfile = (ROOT / profile["dockerfile"]).read_text()
    config = json.loads((ROOT / "tools/tributo-runtime-full.json").read_text())
    locked = _locked_versions()

    assert profile["base_image"] == config["base_image"]
    assert profile["base_image_mirror"] == config["base_image_mirror"]
    assert "uv_image" not in profile
    assert "uv_image_mirror" not in profile
    assert "uv_image" not in config
    assert "uv_image_mirror" not in config
    assert profile["dependency_mode"] == config["dependency_mode"] == "host-uv-export"
    assert profile["uv_version"] == config["uv_version"]
    assert (
        profile["base_image"].rsplit("@", 1)[1]
        == profile["base_image_mirror"].rsplit("@", 1)[1]
    )
    assert profile["extras"] == config["runtime_extras"]
    assert profile["python_version"] == "3.12"
    assert profile["version_contract"]["ray"] == RAY_VERSION
    for package, contract_key in {
        "ray-doris": "ray_doris",
    }.items():
        assert profile["version_contract"][contract_key] == locked[package]
    assert "TRIBUTO_BASE_IMAGE" in dockerfile
    assert "python -m venv /opt/tributo/.venv" in dockerfile
    assert "ARG UV_IMAGE" not in dockerfile
    assert "FROM ${UV_IMAGE}" not in dockerfile
    assert "uv sync" not in dockerfile
    assert "COPY --from=locked-requirements" in dockerfile
    assert "COPY --from=project-wheelhouse" in dockerfile
    assert "COPY --from=external-wheelhouse" in dockerfile
    assert "python -m pip install --require-hashes" in dockerfile

    runner = (ROOT / "scripts/run_runtime_image_it.sh").read_text()
    assert 'case "$runtime_platform" in' in runner
    assert 'export TRIBUTO_RUNTIME_PLATFORM="$runtime_platform"' in runner
    assert "-u HTTP_PROXY" in runner
    assert "-u http_proxy" in runner
    assert "--wait-timeout 180" in runner
