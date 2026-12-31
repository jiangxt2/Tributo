"""Ray Jobs API submission for explainability requests."""

from __future__ import annotations

import logging
import shlex
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

from ray.job_submission import JobSubmissionClient

from tributo._common import DEFAULT_DASHBOARD_URL, build_runtime_env
from tributo._common.ray_options import (
    job_client_options,
    job_options,
    submission_options,
)
from tributo._common.submission_id import generate_submission_id
from tributo.exceptions import JobConfigurationError
from tributo.runtime import RuntimeExecutionMode, RuntimeTarget
from tributo.util.annotations import PublicAPI

logger = logging.getLogger(__name__)


@PublicAPI(stability="alpha")
def explainability_submission_id(config_path: str) -> str:
    """Return the Ray Jobs identity used for this immutable request path."""
    return generate_submission_id("explain", str(Path(config_path).resolve()))


@PublicAPI(stability="alpha")
def submit_explainability_job(
    config_path: str,
    *,
    dashboard_url: str = DEFAULT_DASHBOARD_URL,
    runtime_target: RuntimeTarget | None = None,
    env_vars: dict[str, str] | None = None,
    project_root: Path | None = None,
    ray_options: dict[str, object] | None = None,
) -> str:
    """Submit a JSON request, uploading a local file when using installed Tributo."""
    if runtime_target is not None:
        if runtime_target.execution_mode is RuntimeExecutionMode.LOCAL:
            raise JobConfigurationError(
                "explainability Jobs require an attached or managed Ray Jobs runtime"
            )
        if runtime_target.is_managed:
            raise JobConfigurationError(
                "managed runtime targets require a lifecycle-aware explainability runner"
            )
        dashboard_url = runtime_target.require_jobs_address()
    config = Path(config_path)
    if config.suffix.lower() in {".yaml", ".yml"}:
        raise ValueError("YAML config is no longer supported; please use JSON")
    runtime_env = build_runtime_env(project_root=project_root, env_vars=env_vars)
    submission_id = explainability_submission_id(config_path)
    jobs = job_options(ray_options, legacy_submit=True)
    client = JobSubmissionClient(dashboard_url, **job_client_options(jobs["client"]))
    with ExitStack() as stack:
        if "working_dir" not in runtime_env and config.is_file():
            staging_dir = Path(
                stack.enter_context(
                    tempfile.TemporaryDirectory(prefix="tributo-explain-")
                )
            )
            shutil.copyfile(config, staging_dir / "request.json")
            runtime_env["working_dir"] = str(staging_dir)
            config_path = "request.json"
        job_id = client.submit_job(
            **submission_options(
                jobs["submit_job"],
                entrypoint=(
                    "python -m tributo.explainability.batch_job --config "
                    + shlex.quote(config_path)
                ),
                runtime_env=runtime_env,
                submission_id=submission_id,
            )
        )
    logger.info("Submitted explainability job %s", job_id)
    return job_id


__all__ = ["explainability_submission_id", "submit_explainability_job"]
