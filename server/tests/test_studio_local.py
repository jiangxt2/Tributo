"""Local metadata and runtime ownership checks without starting Ray."""

import os
import sys
import tomllib
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest
import ray
from click.testing import CliRunner
from packaging.requirements import Requirement
from tributo_server import app, local
from tributo_server.local import local_workspace
from tributo_server.run_store import AttemptSpec, RunStore

from tributo.cli import main as sdk_cli


def test_server_owns_studio_dependencies():
    root = Path(__file__).resolve().parents[2]
    sdk = tomllib.loads((root / "pyproject.toml").read_text())
    server = tomllib.loads((root / "server/pyproject.toml").read_text())
    extras = sdk["project"]["optional-dependencies"]
    assert {"studio", "studio-full"}.isdisjoint(extras)
    assert "tributo-server" not in sdk["tool"]["uv"]["sources"]
    for dependencies in [sdk["project"]["dependencies"], *extras.values()]:
        assert all(Requirement(dep).name != "tributo-server" for dep in dependencies)

    dependencies = [Requirement(dep) for dep in server["project"]["dependencies"]]
    runtime = next(dep for dep in dependencies if dep.name == "tributo")
    assert "linear-regression" in runtime.extras
    assert sdk["project"]["version"] in runtime.specifier
    assert "2.4.0" not in runtime.specifier and "2.4.1" not in runtime.specifier
    assert "2.3.0" not in runtime.specifier
    full = server["project"]["optional-dependencies"]["full"]
    assert any(
        dep.name == "tributo"
        and {"xgboost", "lightgbm", "xlearner", "dnn", "pu"} <= dep.extras
        for dep in map(Requirement, full)
    )


def test_sdk_does_not_expose_studio():
    result = CliRunner().invoke(sdk_cli, ["--help"])
    assert result.exit_code == 0
    assert "studio" not in result.output.lower()
    assert "studio" not in sdk_cli.commands


def test_server_studio_command(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        local, "launch", lambda *args, container: calls.append((*args, container))
    )
    monkeypatch.delenv("TRIBUTO_STUDIO_DEMO", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["tributo-server", "studio"])
    app.main()
    assert calls == [
        (tmp_path.resolve() / ".tributo/studio", 8080, False, True, None, False)
    ]

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tributo-server",
            "studio",
            "--no-browser",
            "--demo",
            "--port",
            "8123",
            "--data-dir",
            str(tmp_path),
            "--studio-dist",
            "studio/dist",
        ],
    )
    app.main()
    assert calls[-1] == (
        tmp_path.resolve(),
        8123,
        True,
        False,
        Path("studio/dist"),
        False,
    )

    monkeypatch.setattr(sys, "argv", ["tributo-server", "studio", "--container"])
    app.main()
    assert calls[-1] == (
        tmp_path.resolve() / ".tributo/studio",
        8080,
        False,
        False,
        None,
        True,
    )


@pytest.mark.parametrize("token", [None, "", "two words", "不合法"])
def test_container_requires_token_before_creating_workspace(
    tmp_path, monkeypatch, token
):
    directory = tmp_path / "workspace"
    if token is None:
        monkeypatch.delenv("TRIBUTO_STUDIO_TOKEN", raising=False)
    else:
        monkeypatch.setenv("TRIBUTO_STUDIO_TOKEN", token)
    with pytest.raises(ValueError, match="TRIBUTO_STUDIO_TOKEN"):
        local.launch(directory, 0, False, False, None, container=True)
    assert not directory.exists()


@pytest.mark.parametrize("container", [False, True])
def test_studio_listener_and_runtime_environment(tmp_path, monkeypatch, container):
    (tmp_path / "index.html").write_text("<h1>Studio</h1>")
    if container:
        monkeypatch.setenv("TRIBUTO_STUDIO_TOKEN", uuid4().hex)
    observed = []

    def inspect_server(server, *, sockets):
        observed.append(sockets[0].getsockname()[0])
        assert server.config.proxy_headers is False
        if container:
            assert "TRIBUTO_STUDIO_TOKEN" not in os.environ
        assert not ray.is_initialized()

    monkeypatch.setattr(local.uvicorn.Server, "run", inspect_server)
    local.launch(tmp_path / "data", 0, False, False, tmp_path, container=container)
    assert observed == ["0.0.0.0" if container else "127.0.0.1"]


@pytest.mark.parametrize(
    "args",
    [
        ["studio", "--port", "0"],
        ["studio", "--port", "65536"],
        ["--controller", "studio"],
        ["--migrate", "studio"],
        ["--local-preview", "studio"],
    ],
)
def test_server_rejects_invalid_studio_options(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["tributo-server", *args])
    monkeypatch.setattr(local, "launch", lambda *args: pytest.fail("unexpected launch"))
    with pytest.raises(SystemExit) as error:
        app.main()
    assert error.value.code == 2


def test_local_studio_reopens_without_ray_or_duplicate_profiles(tmp_path):
    with local_workspace(tmp_path, demo=True) as (store, _, runtime):
        assert not ray.is_initialized()
        assert runtime.thread is None
        connections = store.list("connection")
        assert len(connections) == 1
        assert connections[0]["settings"] == {
            "kind": "local",
            "name": "Local Disk",
            "root": str(tmp_path.resolve()),
        }
        profiles = store.list("profile")
        assert len(profiles) == 1
        assert profiles[0]["kind"] == "local"
        store.update_preferences({"locale": "zh-CN"})
        with pytest.raises(ValueError, match="Another Studio"):
            with local_workspace(tmp_path, demo=False):
                pytest.fail("A second launcher acquired the workspace")
        runs = RunStore(store)
        run = runs.create(
            uuid4(), "local", "a" * 64, {}, AttemptSpec(uuid4(), "job", {})
        )
        claim = runs.claim(timedelta(minutes=1))
        assert claim and runs.mark_submitting(claim)
    with local_workspace(tmp_path, demo=False) as (store, _, runtime):
        assert store.list("connection") == connections
        assert store.list("profile") == profiles
        assert store.read_preferences()["locale"] == "zh-CN"
        runs = RunStore(store)
        assert runs.read(run)[1][0]["state"] == "result_unconfirmed"
        assert not runs.complete_check(claim, "succeeded")
        assert runtime.thread is None
        assert not ray.is_initialized()
