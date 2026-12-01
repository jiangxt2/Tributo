from __future__ import annotations

import json
from pathlib import Path

from tributo.config import AlgorithmExecutionConfig

_ROOT = Path(__file__).resolve().parents[2]


def test_algorithm_installation_documents_builtin_extras() -> None:
    documentation = (_ROOT / "docs/algorithms/getting-started.md").read_text(
        encoding="utf-8"
    )
    current, historical = documentation.split("## Historical source snapshot", 1)
    assert "tributo[xgboost-cpu]" in current
    assert "`xlearner-cpu`" in current
    assert "uninstall the old `tributo-algorithms`" in current
    assert "not promised to resume" in current
    assert "71a6a16c3fd3676aba2225a0c528817634927fc7" in historical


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
