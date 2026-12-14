"""Cluster-side entrypoint: batch inference job.

Executed inside the Ray cluster, submitted via Jobs API:
    python -m tributo.inference.batch_job --resolved-plan-env PLAN_ENV
"""

from __future__ import annotations

import argparse
import base64
import logging
import os
import sys
from typing import TYPE_CHECKING

import ray

from tributo._common.logging import bootstrap_logging, emit_event
from tributo._common.reporting.session import ray_options, reporting_operation

if TYPE_CHECKING:
    from tributo.inference.contracts import InferenceResult, ResolvedInference

logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Distributed batch inference via Ray Data"
    )
    entry = parser.add_mutually_exclusive_group(required=True)
    entry.add_argument(
        "--resolved-plan-env",
        help="Environment variable containing a base64 encoded ResolvedInference",
    )
    entry.add_argument(
        "--request-env",
        help="Environment variable containing a base64 encoded InferenceRequest",
    )
    return parser.parse_args(argv)


@reporting_operation
def main(args: argparse.Namespace | None = None) -> int:
    if args is None:
        args = _parse_args()

    bootstrap_logging()

    ray.init(address="auto", **ray_options(driver=True))

    try:
        request_env = getattr(args, "request_env", None)
        if request_env is not None:
            inference_result = _run_deferred_request(request_env)
        else:
            inference_result = _run_resolved_plan(args.resolved_plan_env)
        if inference_result.status != "succeeded":
            failure = inference_result.failure
            emit_event(
                logger,
                "tributo.stage.finished",
                level=(
                    logging.INFO
                    if inference_result.status == "cancelled"
                    else logging.ERROR
                ),
                phase=failure.phase if failure is not None else "batch_driver",
                status=inference_result.status,
                error_type=failure.error_type if failure is not None else None,
                run_id=inference_result.run_id,
                attempt_id=inference_result.attempt_id,
            )
            return 1
        emit_event(
            logger, "tributo.stage.finished", phase="batch_driver", status="succeeded"
        )
        return 0
    except Exception as exc:
        logger.error("Inference job failed (%s)", type(exc).__name__)
        return 1


def _decode_env(env_name: str) -> str:
    raw = os.environ.get(env_name)
    if raw is None:
        raise ValueError(f"Required environment variable {env_name!r} is not set")
    try:
        return base64.urlsafe_b64decode(raw.encode("ascii")).decode("utf-8")
    except Exception:
        raise ValueError("Inference job payload is not valid base64 UTF-8") from None


def _run_deferred_request(env_name: str) -> InferenceResult:
    from tributo.inference.api import resolve_inference
    from tributo.inference.contracts import InferenceRequest

    request = InferenceRequest.model_validate_json(_decode_env(env_name))
    if request.execution.cpu_io is None:
        raise ValueError("Deferred inference requires CPU I/O")
    return _run_job_plan(resolve_inference(request))


def _run_resolved_plan(env_name: str) -> InferenceResult:
    from tributo.inference.contracts import ResolvedInference

    return _run_job_plan(ResolvedInference.model_validate_json(_decode_env(env_name)))


def _run_job_plan(plan: ResolvedInference) -> InferenceResult:
    from tributo.inference.api import run_resolved_inference

    if os.environ.get("TRIBUTO_RUN_ID") != plan.run_id:
        raise ValueError("Resolved plan run_id conflicts with TRIBUTO_RUN_ID")
    if os.environ.get("TRIBUTO_ATTEMPT_ID") != plan.attempt_id:
        raise ValueError("Resolved plan attempt_id conflicts with TRIBUTO_ATTEMPT_ID")
    if os.environ.get("TRIBUTO_SUBMISSION_ID") != plan.submission_id:
        raise ValueError(
            "Resolved plan submission_id conflicts with TRIBUTO_SUBMISSION_ID"
        )
    return run_resolved_inference(plan)


if __name__ == "__main__":
    sys.exit(main())
