"""The Job boundary retains the actual explainability receipt status."""

import argparse
import json
import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tributo.explainability.batch_job import main
from tributo.explainability.executor import ExplainabilityExecutionError


@pytest.mark.parametrize(
    ("status", "first_attempt", "exit_code"),
    [
        pytest.param("succeeded", True, 0, id="success"),
        pytest.param("partial", False, 1, id="cached-partial"),
        pytest.param("partial", True, 1, id="initial-partial"),
        pytest.param("failed", True, 1, id="execution-exception"),
    ],
)
def test_driver_retains_execution_status_and_identity(
    tmp_path, caplog, status, first_attempt, exit_code
):
    path = tmp_path / "request.json"
    path.write_text(
        json.dumps(
            {
                "bundle_uri": "bundle",
                "input": {
                    "source": {"type": "parquet", "path": "input.parquet"},
                    "engine": "ray",
                },
                "result_uri": "results",
                "operation_store_uri": "operations",
                "operation_id": "operation-1",
                "request_id": "request-1",
            }
        ),
        encoding="utf-8",
    )
    receipt = SimpleNamespace(
        status=status,
        operation_id="operation-1",
        request_id="request-1",
        bundle_id="bundle-1",
    )
    failure = None
    if first_attempt and status != "succeeded":
        failure = ExplainabilityExecutionError(
            "operation-1", "ResultWriteError", receipt if status == "partial" else None
        )
    with (
        patch("tributo.explainability.batch_job.bootstrap_logging"),
        patch("tributo.explainability.batch_job.ray.init"),
        patch(
            "tributo.explainability.executor.run_batch_explainability",
            return_value=receipt,
            side_effect=failure,
        ) as execute,
        caplog.at_level(logging.INFO),
    ):
        assert main(argparse.Namespace(config=str(path))) == exit_code
    execute.assert_called_once()
    terminal = next(
        r
        for r in caplog.records
        if getattr(r, "phase", None) == "explainability_driver"
    )
    assert terminal.status == status
    assert terminal.operation_id == receipt.operation_id
    if failure is None:
        assert terminal.request_id == receipt.request_id
    else:
        assert terminal.error_type == "ResultWriteError"
