from __future__ import annotations

import json
from pathlib import Path

from tributo.config import AlgorithmExecutionConfig

_ROOT = Path(__file__).resolve().parents[2]


def test_algorithm_installation_documents_builtin_extras() -> None:
    documentation = (_ROOT / "docs/algorithms/getting-started.md").read_text(
        encoding="utf-8"
    )
    assert "tributo[xgboost-cpu]==2.0.0" in documentation
    assert "`xlearner-cpu`" in documentation
    assert "`dnn`" in documentation
    assert "`pu`" in documentation
    assert "old standalone official `tributo-algorithms`" in documentation


def test_distributed_example_uses_x_learner_contract() -> None:
    example = json.loads(
        (_ROOT / "examples/distributed_algorithm_execution.json").read_text(
            encoding="utf-8"
        )
    )
    request = AlgorithmExecutionConfig.model_validate(example)
    assert request.algorithm == "x_learner"
    assert {"val_size", "test_size", "curve_points"}.isdisjoint(
        request.algorithm_config["training"]
    )
    assert {"num_workers", "max_failures"}.isdisjoint(request.algorithm_config["ray"])
    assert request.algorithm_config["ray"]["storage_path"]
    assert request.algorithm_config["output"]["bundle_uri"]
