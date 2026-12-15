"""Shared training coverage checks for built-in algorithms."""

from collections.abc import Mapping
from typing import Any


def validate_fit_coverage(
    receipt: Mapping[str, Any],
    input_error: str,
    distributed_error: str | None = None,
    *,
    allow_single_worker: bool = True,
) -> Mapping[str, Any]:
    """Require complete input and evidence for the requested worker topology."""
    if receipt.get("input_complete") is not True:
        raise ValueError(input_error)
    worker_count = receipt.get("requested_worker_count")
    distributed = receipt.get("distributed")
    if distributed is True or (
        allow_single_worker
        and type(worker_count) is int
        and worker_count == 1
        and distributed is False
    ):
        return receipt
    raise ValueError(distributed_error or input_error)
