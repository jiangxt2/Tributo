"""Tests for the fit coverage policy shared by built-in algorithms."""

import pytest

from tributo.algorithms.builtin._worker_coverage import validate_fit_coverage


@pytest.mark.parametrize(
    ("count", "distributed"),
    [
        pytest.param(1, False, id="single-worker"),
        pytest.param(2, True, id="multi-worker"),
    ],
)
def test_complete_fit_accepts_the_requested_topology(
    count: int, distributed: bool
) -> None:
    receipt = {
        "requested_worker_count": count,
        "input_complete": True,
        "distributed": distributed,
    }
    assert validate_fit_coverage(receipt, "incomplete", "unproven") is receipt


@pytest.mark.parametrize(
    ("count", "complete", "distributed", "error"),
    [
        pytest.param(1, False, False, "incomplete", id="incomplete-single"),
        pytest.param(2, False, True, "incomplete", id="incomplete-multiple"),
        pytest.param(2, True, False, "unproven", id="unproven-multiple"),
        pytest.param(True, True, False, "unproven", id="boolean-count"),
    ],
)
def test_fit_rejects_incomplete_input_or_unproven_topology(
    count: object, complete: bool, distributed: bool, error: str
) -> None:
    receipt = {
        "requested_worker_count": count,
        "input_complete": complete,
        "distributed": distributed,
    }
    with pytest.raises(ValueError, match=error):
        validate_fit_coverage(receipt, "incomplete", "unproven")
