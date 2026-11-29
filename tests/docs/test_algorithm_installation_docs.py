from __future__ import annotations

import json
from pathlib import Path

from tributo.config import AlgorithmExecutionConfig

_ROOT = Path(__file__).resolve().parents[2]


def test_algorithm_installation_documents_the_aggregate_distribution() -> None:
    documentation = (_ROOT / "docs/algorithms/getting-started.md").read_text(
        encoding="utf-8"
    )
    current, historical = documentation.split("## Historical source snapshot", 1)

    assert "tributo-algorithms[boosting]" in current
    assert "tributo-algorithms[causal-xlearner]" in current
    assert "`0.2.0` aggregate Wheel contains 37" in current
    assert "`0.3.0.dev0` development source contains 10" in current
    assert "Core 1.2 or newer" in current
    assert '--project "${TRIBUTO_ALGORITHMS_ROOT}"' in current
    assert "tributo_algorithms-0.3.0.dev0-py3-none-any.whl[boosting]" in current
    assert "--package" not in current
    assert '"${TRIBUTO_ALGORITHMS_ROOT}/packages/boosting"' not in current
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
