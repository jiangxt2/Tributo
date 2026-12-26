"""Local metadata and runtime ownership checks without starting Ray."""

from datetime import timedelta
from uuid import uuid4

import pytest
import ray
from tributo_server.local import local_workspace
from tributo_server.run_store import AttemptSpec, RunStore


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
