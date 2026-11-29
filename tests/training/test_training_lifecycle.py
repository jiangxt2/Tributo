"""Tests for retained training result and cancellation contracts."""

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from ray.exceptions import RayTaskError, TaskCancelledError

from tributo._common.cancellation import _is_cancellation
from tributo.exporting.models import HookStatus
from tributo.training.results import (
    BundleStatus,
    TrainingHookStatus,
    TrainingResult,
    TrainingStatus,
    aggregate_hook_status,
)


def test_ray_and_explicit_cancellation_are_recognized_without_name_matching() -> None:
    cancelled = TaskCancelledError(error_message="cancelled")
    wrapped = RuntimeError("wrapped")
    wrapped.__cause__ = cancelled
    assert _is_cancellation(cancelled)
    assert _is_cancellation(asyncio.CancelledError())
    assert _is_cancellation(wrapped)
    assert _is_cancellation(RayTaskError("train", "traceback", cancelled))
    assert not _is_cancellation(RayTaskError("train", "traceback", ValueError("bad")))
    assert not _is_cancellation(type("TaskCancelledError", (RuntimeError,), {})())


class TestTrainingResultContract:
    def test_hook_aggregation_is_closed_and_deterministic(self) -> None:
        def receipt(status: HookStatus) -> SimpleNamespace:
            return SimpleNamespace(status=status)

        assert aggregate_hook_status([]) == TrainingHookStatus.NOT_CONFIGURED
        assert aggregate_hook_status([receipt(HookStatus.ACCEPTED)]) == "pending"
        assert aggregate_hook_status([receipt(HookStatus.SKIPPED)]) == "skipped"
        assert (
            aggregate_hook_status(
                [receipt(HookStatus.SUCCEEDED), receipt(HookStatus.SKIPPED)]
            )
            == "succeeded"
        )
        assert (
            aggregate_hook_status(
                [receipt(HookStatus.SUCCEEDED), receipt(HookStatus.TERMINAL_FAILED)]
            )
            == "partial"
        )
        assert (
            aggregate_hook_status(
                [
                    receipt(HookStatus.RETRYABLE_FAILED),
                    receipt(HookStatus.TERMINAL_FAILED),
                ]
            )
            == "failed"
        )

    def test_illegal_state_combinations_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="failed or cancelled"):
            TrainingResult(
                training_status=TrainingStatus.FAILED,
                bundle_status=BundleStatus.SUCCEEDED,
                hook_status=TrainingHookStatus.NOT_CONFIGURED,
                bundle_uri="s3://bucket/bundle-1",
                execution_id="exec-1",
            )
        with pytest.raises(ValidationError, match="hooks cannot run"):
            TrainingResult(
                training_status=TrainingStatus.SUCCEEDED,
                bundle_status=BundleStatus.FAILED,
                hook_status=TrainingHookStatus.FAILED,
            )
