"""Public Ray APIs and Tributo binding contracts in the installed environment."""

from __future__ import annotations

import importlib.metadata
import os

import pytest

pytestmark = pytest.mark.ci_safe


def test_installed_ray_matches_matrix_selection() -> None:
    import ray

    installed = importlib.metadata.version("ray")
    assert ray.__version__ == installed
    expected = os.environ.get("TRIBUTO_TEST_RAY_VERSION")
    if expected is not None:
        assert installed == expected


def test_all_public_ray_data_preprocessors_are_available() -> None:
    from ray.data import Preprocessor, preprocessors

    from tributo.training.features.ray_preprocessing import resolve_ray_preprocessor

    assert preprocessors.__all__
    for name in preprocessors.__all__:
        native = getattr(preprocessors, name)
        if isinstance(native, type) and issubclass(native, Preprocessor):
            assert resolve_ray_preprocessor(name) is native


def test_ray_public_interfaces_and_tributo_bindings() -> None:
    from ray.data import Dataset
    from ray.train import DataConfig
    from ray.tune import TuneConfig

    from tributo.data.bindings import default_engine_bindings
    from tributo.data.engine_binding import BindingKey
    from tributo.data.scan_plan import ScanKind
    from tributo.data.writing.native_bindings import RayParquetWriteBinding
    from tributo.data.writing.registry import WriteBindingRegistry

    assert callable(Dataset.write_parquet)
    assert callable(DataConfig.configure)
    assert callable(TuneConfig)
    binding = default_engine_bindings().resolve(
        BindingKey("tributo.ray_data", ScanKind.FILE, "parquet", "tributo.ray.parquet")
    )
    assert binding is not None
    registry = WriteBindingRegistry()
    registry.register(RayParquetWriteBinding._descriptor, RayParquetWriteBinding)
