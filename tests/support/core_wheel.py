"""Install and verify the built Core Wheel in the owned Ray Jobs workspace."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any


def _module_path(module: ModuleType) -> Path:
    if not module.__file__:
        raise AssertionError(f"Missing file origin for {module.__name__}")
    return Path(module.__file__).resolve()


def core_wheel_runtime_env(wheel: Path, *, env_vars: dict[str, str]) -> dict[str, Any]:
    """Put the isolated Wheel installation ahead of the cluster source path."""
    site = Path(os.environ["TRIBUTO_CORE_WHEEL_SITE"]).resolve(strict=True)
    ray = importlib.import_module("ray")
    return {
        "working_dir": "/workspace/tributo-src",
        "excludes": ["/src/", "/*.dist-info/"],
        "env_vars": {
            **env_vars,
            "PYTHONPATH": str(site),
            "TRIBUTO_CORE_WHEEL_SITE": str(site),
            "TRIBUTO_CORE_WHEEL_SHA256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
            "TRIBUTO_CORE_RAY_VERSION": ray.__version__,
            "TRIBUTO_CORE_RAY_ORIGIN": str(_module_path(ray)),
        },
    }


def assert_core_wheel_runtime(*, isolated: bool = False) -> str:
    """Prove this Driver or Worker imports the Wheel and retains cluster Ray."""
    site = Path(os.environ["TRIBUTO_CORE_WHEEL_SITE"]).resolve(strict=True)
    core = importlib.import_module("tributo")
    ray = importlib.import_module("ray")
    distribution = importlib.metadata.distribution("tributo")
    core_origin = _module_path(core)
    if isolated:
        for entry in sys.path:
            path = Path(entry).resolve()
            if (path / "src/tributo/__init__.py").is_file() or (
                path != site and (path / "tributo/__init__.py").is_file()
            ):
                raise AssertionError(f"Unexpected Tributo import path: {path}")
    if not core_origin.is_relative_to(site):
        raise AssertionError(f"Core was imported outside the Wheel site: {core_origin}")
    if Path(str(distribution.locate_file(""))).resolve() != site:
        raise AssertionError("Core distribution metadata is shadowed by the checkout")
    direct_url = json.loads(distribution.read_text("direct_url.json") or "{}")
    archive_info = direct_url.get("archive_info", {})
    digest = archive_info.get("hashes", {}).get("sha256")
    if digest != os.environ["TRIBUTO_CORE_WHEEL_SHA256"]:
        raise AssertionError("Core was not installed from the submitted Wheel digest")
    ray_origin = _module_path(ray)
    expected_ray = os.environ["TRIBUTO_CORE_RAY_VERSION"]
    if (
        ray.__version__ != expected_ray
        or importlib.metadata.version("ray") != expected_ray
        or ray_origin != Path(os.environ["TRIBUTO_CORE_RAY_ORIGIN"])
    ):
        raise AssertionError("Core Wheel installation changed the cluster Ray runtime")
    print(
        f"CORE_WHEEL_RUNTIME: tributo={distribution.version} ({core_origin}) "
        f"wheel={digest} ray={ray.__version__} ({ray_origin}) python={sys.executable}",
        flush=True,
    )
    return str(digest)


def record_worker_wheel(directory: Path) -> None:
    """Record the verified installation once per participating Ray worker."""
    import ray

    worker = directory / str(ray.get_runtime_context().get_worker_id())
    if not worker.exists():
        worker.write_text(assert_core_wheel_runtime(isolated=True), encoding="ascii")
