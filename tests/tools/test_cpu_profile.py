"""Validate generated CPU locks without network access or package installation."""

from __future__ import annotations

import json
import subprocess
import tomllib
from pathlib import Path

import pytest

from tools import generate_cpu_profile as generator
from tools.host_uv_export import HostUVExportError, _cpu_export_root


@pytest.mark.parametrize(
    ("name", "python_version", "wheel_tag", "wheel_sha256"),
    [
        ("cpu", "3.12", "cp312", generator.TORCH_SHA256),
        ("cpu-py313", "3.13", "cp313", generator.TORCH_PY313_SHA256),
    ],
)
def test_checked_in_cpu_profile_matches_repository_inputs(
    name: str, python_version: str, wheel_tag: str, wheel_sha256: str
) -> None:
    profile = generator.PROFILE.with_name(name)
    assert (
        _cpu_export_root(generator.ROOT, profile, "linux/arm64", python_version)
        == profile.resolve()
    )
    with pytest.raises(HostUVExportError, match="target platform or Python version"):
        other_version = "3.13" if python_version == "3.12" else "3.12"
        _cpu_export_root(generator.ROOT, profile, "linux/arm64", other_version)
    manifest = json.loads((profile / "profile.json").read_text())
    assert f"-{wheel_tag}-{wheel_tag}-" in manifest["torch_url"]
    assert manifest["torch_sha256"] == wheel_sha256
    packages = tomllib.loads((profile / "uv.lock").read_text())["package"]
    names = {package["name"]: package["version"] for package in packages}
    baseline = tomllib.loads((generator.ROOT / "uv.lock").read_text())["package"]
    assert names["xgboost-cpu"] == next(
        package["version"] for package in baseline if package["name"] == "xgboost"
    )
    assert "xgboost" not in names
    assert "tributo-server" not in names
    assert not any(name.startswith("nvidia-nccl") for name in names)


@pytest.mark.parametrize("failure", [None, "hash", "version"])
def test_cpu_profile_preserves_sdk_inputs_and_rejects_artifact_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str | None,
) -> None:
    project = (
        '[project]\nname="tributo"\nversion="1.3.0.dev0"\n'
        'requires-python = ">=3.12,<3.14"\n'
        '[project.optional-dependencies]\ntest-integration=["xgboost>=2.1,<4"]\n'
        'studio = ["tributo-server==0.1.0", "tributo[linear-regression]"]\n'
        'studio-full = ["tributo[studio,xgboost,lightgbm,xlearner,dnn,pu]"]\n'
        "[tool.uv.sources]\n"
        'tributo-server = { path = "server" }\n'
    )
    original_lock = (
        '[[package]]\nname="torch"\nversion="2.13.0"\n'
        '[[package]]\nname="filelock"\nversion="3.20.0"\n'
        '[[package]]\nname="xgboost"\nversion="3.3.0"\n'
    )
    (tmp_path / "pyproject.toml").write_text(project)
    (tmp_path / "uv.lock").write_text(original_lock)
    (tmp_path / "README.md").write_text("SDK\n")
    profile = tmp_path / "cpu"
    monkeypatch.setattr(generator, "ROOT", tmp_path)
    monkeypatch.setattr(generator, "PROFILE", profile)

    def resolve(args: list[str], *, cwd: Path, check: bool) -> None:
        assert args[:2] == ["uv", "lock"] and cwd == tmp_path and check
        generated = tomllib.loads((profile / "pyproject.toml").read_text())
        assert "studio" not in generated["project"]["optional-dependencies"]
        assert "studio-full" not in generated["project"]["optional-dependencies"]
        assert "tributo-server" not in generated["tool"]["uv"]["sources"]
        digest = "0" * 64 if failure == "hash" else generator.TORCH_SHA256
        version = "3.21.0" if failure == "version" else "3.20.0"
        (profile / "uv.lock").write_text(
            '[[package]]\nname="torch"\nversion="2.13.0+cpu"\n'
            'wheels=[{hash="sha256:' + digest + '"}]\n'
            f'[[package]]\nname="filelock"\nversion="{version}"\n'
            '[[package]]\nname="xgboost-cpu"\nversion="3.3.0"\n'
        )

    monkeypatch.setattr(subprocess, "run", resolve)
    if failure:
        with pytest.raises(ValueError, match="hash differs|version drift"):
            generator.main()
        assert not (profile / "profile.json").exists()
    else:
        generator.main()
        manifest = json.loads((profile / "profile.json").read_text())
        assert manifest["platform"] == "linux/arm64"
        assert manifest["torch_sha256"] == generator.TORCH_SHA256
        assert "package = false" in (profile / "pyproject.toml").read_text()
        assert '"xgboost-cpu==3.3.0"' in (profile / "pyproject.toml").read_text()
    assert (tmp_path / "pyproject.toml").read_text() == project
    assert (tmp_path / "uv.lock").read_text() == original_lock
