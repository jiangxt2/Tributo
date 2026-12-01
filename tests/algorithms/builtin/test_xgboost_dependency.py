"""XGBoost distribution identity must agree before execution."""

from unittest.mock import patch

import pytest

from tributo.algorithms.api import AlgorithmDependencyError
from tributo.algorithms.builtin.xgboost.dependency import validate_xgboost


def test_xgboost_rejects_driver_worker_distribution_drift() -> None:
    with (
        patch(
            "tributo.algorithms.builtin.xgboost.dependency.validate_worker_environment",
            return_value={"python": "3.12.1", "xgboost": "3.4.1"},
        ),
        patch(
            "tributo.algorithms.builtin.xgboost.dependency.importlib.metadata.version",
            return_value="1.4.0.dev0",
        ),
        pytest.raises(AlgorithmDependencyError, match="differs from driver"),
    ):
        validate_xgboost({"xgboost-cpu": "3.4.1", "tributo": "1.4.0.dev0"})


def test_xgboost_conflict_has_extra_install_hint() -> None:
    with (
        patch(
            "tributo.algorithms.builtin.xgboost.dependency.validate_worker_environment",
            side_effect=AlgorithmDependencyError("conflict"),
        ),
        pytest.raises(AlgorithmDependencyError, match=r"tributo\[xgboost-cpu\]"),
    ):
        validate_xgboost()


def test_training_worker_rejects_environment_drift_before_accessing_data() -> None:
    from tributo.algorithms.builtin.xgboost.algorithm import _train_loop

    expected = {"tributo": "1.4.0", "xgboost-cpu": "3.3.0"}
    with (
        patch(
            "tributo.algorithms.builtin.xgboost.dependency.validate_xgboost",
            side_effect=AlgorithmDependencyError("worker environment drift"),
        ),
        pytest.raises(AlgorithmDependencyError, match="worker environment drift"),
    ):
        _train_loop({"expected_environment": expected})


def test_mixed_distributions_are_rejected_before_ray_imports_xgboost(tmp_path) -> None:
    import os
    import subprocess
    import sys

    metadata = tmp_path / "xgboost_cpu-3.3.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: xgboost-cpu\nVersion: 3.3.0\n"
    )
    code = """
import sys
from types import SimpleNamespace
from tributo.algorithms.builtin.xgboost.algorithm import DistributedXGBoost
from tributo.algorithms.api import AlgorithmDependencyError
plan = SimpleNamespace(runtime=SimpleNamespace(resume_from=None))
try:
    DistributedXGBoost(plan).build_trainer({}, {})
except AlgorithmDependencyError as exc:
    assert "conflict" in str(exc)
else:
    raise AssertionError("mixed XGBoost distributions must fail")
assert "xgboost" not in sys.modules
assert "ray.train.xgboost" not in sys.modules
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(tmp_path), environment.get("PYTHONPATH", ""))
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=environment
    )
    assert completed.returncode == 0, completed.stderr
