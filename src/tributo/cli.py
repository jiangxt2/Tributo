"""Command-line interface for Tributo.

Provides CLI commands for submitting and managing Ray jobs.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import sys
import tempfile
import time
import uuid
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Optional, TypeVar
from urllib.parse import urlsplit

import click

from tributo import JobConfig
from tributo._common import DEFAULT_DASHBOARD_URL
from tributo._common.logging import bootstrap_logging
from tributo._common.reporting.config import ReportingError
from tributo._common.reporting.session import session_scope
from tributo.exceptions import (
    BundleExportError,
    DataSourceError,
    JobConfigurationError,
    JobExecutionError,
    PostPublishCallbackError,
    TrainingTuningError,
    TributoError,
)
from tributo.job import TributoClient
from tributo.runtime import (
    RuntimeExecutionMode,
    RuntimeSubmissionMode,
    RuntimeTarget,
)
from tributo.runtime_providers import open_job_submission_client, open_ray_client

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from pydantic import BaseModel

    from tributo.algorithms.api import ExecutionRequest
    from tributo.algorithms.core.runtime import RayRuntimeSession
    from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
    from tributo.config import AlgorithmExecutionConfig
    from tributo.data.ingestion import _FailureDiagnostic
    from tributo.inference import InferenceRequest

_ALGORITHM_DIAGNOSTIC_ENV = "TRIBUTO_ALGO_JOB_DIAGNOSTIC_ID"
_ALGORITHM_DIAGNOSTIC_PREFIX = "Tributo algorithm diagnostic "


class _LazyTributoGroup(click.Group):
    """Load the broker command module only when that command is selected."""

    def invoke(self, ctx: click.Context) -> Any:
        try:
            with session_scope():
                return super().invoke(ctx)
        except ReportingError as exc:
            raise click.ClickException(str(exc)) from None

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        if cmd_name == "broker":
            from tributo.cli_broker import broker

            return broker
        return super().get_command(ctx, cmd_name)

    def list_commands(self, ctx: click.Context) -> list[str]:
        commands = super().list_commands(ctx)
        if "broker" not in commands:
            commands.append("broker")
        return sorted(commands)

    def format_commands(
        self,
        ctx: click.Context,
        formatter: click.HelpFormatter,
    ) -> None:
        """Render root help without importing the broker command module."""
        commands: list[tuple[str, click.Command]] = []
        for command_name in self.list_commands(ctx):
            command = (
                click.Command(
                    "broker",
                    help="Discover and validate explicitly selected broker providers.",
                )
                if command_name == "broker"
                else self.get_command(ctx, command_name)
            )
            if command is not None and not command.hidden:
                commands.append((command_name, command))
        if not commands:
            return
        limit = formatter.width - 6 - max(len(name) for name, _ in commands)
        rows = [(name, command.get_short_help_str(limit)) for name, command in commands]
        with formatter.section("Commands"):
            formatter.write_dl(rows)


@click.group(cls=_LazyTributoGroup)
@click.version_option(package_name="tributo")
def main():
    """Tributo: Unified framework for submitting Ray Jobs."""
    bootstrap_logging(default_format="text")


def _jobs_json(value: str | None, *, client_only: bool = False) -> dict[str, Any]:
    from tributo._common.ray_options import job_options

    try:
        return job_options(
            json.loads(value) if value is not None else {}, client_only=client_only
        )
    except ValueError:
        raise click.UsageError("Invalid --ray-options JSON or Jobs scope.") from None


_jobs_option = click.option(
    "--ray-options",
    "ray_options_json",
    help="JSON with jobs.client and jobs.submit_job options.",
)
_client_option = click.option(
    "--ray-options", "ray_options_json", help="JSON with jobs.client options."
)


@main.command()
@click.option(
    "--address",
    default=None,
    help="Deprecated alias for --master with a Ray Jobs endpoint",
)
@click.option(
    "--master",
    default=None,
    help="Runtime target: local, Ray Jobs URL, or a managed provider target",
)
@click.option("--entrypoint", required=True, help="Command to run for the job")
@click.option("--config", type=click.Path(exists=True), help="Path to config JSON file")
@click.option("--num-cpus", type=float, help="Number of CPUs to allocate")
@click.option("--num-gpus", type=float, help="Number of GPUs to allocate")
@click.option("--memory", type=int, help="Memory to allocate for entrypoint (in bytes)")
@click.option(
    "--wait/--no-wait",
    default=False,
    help="Wait for completion; required for provider-owned managed targets",
)
@click.option(
    "--timeout",
    type=float,
    default=3600.0,
    show_default=True,
    help="Maximum wait time in seconds when --wait is enabled",
)
@_jobs_option
def submit(
    ray_options_json: str | None,
    address: str | None,
    master: str | None,
    entrypoint: str,
    config: Optional[str],
    num_cpus: Optional[float],
    num_gpus: Optional[float],
    memory: Optional[int],
    wait: bool,
    timeout: float,
):
    """Submit a job through the selected deployment-neutral Ray target."""
    jobs = _jobs_json(ray_options_json)
    try:
        if address is not None and master is not None:
            raise JobConfigurationError("use only one of --master and --address")
        target = RuntimeTarget.from_master(master or address or DEFAULT_DASHBOARD_URL)
        if target.execution_mode.value == "local" and not wait:
            raise JobConfigurationError(
                "local targets require --wait so the local runtime remains alive "
                "until the entrypoint exits"
            )
        if (
            target.submission_mode is not RuntimeSubmissionMode.JOBS
            and target.execution_mode.value != "local"
        ):
            raise JobConfigurationError(
                "submit uses the Ray Jobs API; local and ray:// targets require "
                "their dedicated execution or interactive entrypoint"
            )
        if timeout <= 0:
            raise JobConfigurationError("timeout must be positive")
        if target.is_managed and not wait:
            raise JobConfigurationError(
                "managed targets require --wait so the provider-owned cluster "
                "remains alive until the job reaches a terminal state"
            )

        # Load config from file if provided
        config_dict: dict[str, Any] = {}
        if config:
            from pathlib import Path

            if Path(config).suffix.lower() in {".yaml", ".yml"}:
                raise ValueError("YAML config is no longer supported; please use JSON.")
            with open(config, encoding="utf-8") as f:
                config_dict = json.load(f)

        # Override with CLI options
        config_dict["entrypoint"] = entrypoint
        if num_cpus is not None:
            config_dict["num_cpus"] = num_cpus
        if num_gpus is not None:
            config_dict["num_gpus"] = num_gpus
        if memory is not None:
            config_dict["memory"] = memory

        job_config = JobConfig(**config_dict)

        def submit_with_client(client: TributoClient) -> None:
            job_id = client.submit(
                entrypoint=job_config.entrypoint,
                ray_options=jobs["submit_job"],
                runtime_env=job_config.runtime_env,
                metadata=job_config.metadata,
                submission_id=job_config.submission_id,
                entrypoint_num_cpus=job_config.num_cpus,
                entrypoint_num_gpus=job_config.num_gpus,
                entrypoint_memory=job_config.memory,
                algorithm_artifact=job_config.algorithm_artifact,
                image_profile=job_config.image_profile,
                declared_dependencies=job_config.declared_dependencies,
                project_root=job_config.project_root,
            )
            click.echo(f"Job submitted successfully: {job_id}")
            if (
                wait
                or target.is_managed
                or target.execution_mode is RuntimeExecutionMode.LOCAL
            ):
                _wait_for_job(client, job_id, timeout=timeout)

        if target.execution_mode is RuntimeExecutionMode.LOCAL or target.is_managed:
            with open_job_submission_client(
                target, ray_options=jobs["client"]
            ) as submission_client:
                submit_with_client(
                    TributoClient._from_submission_client(
                        submission_client,
                        address=submission_client.get_address(),
                    )
                )
        else:
            submit_with_client(
                TributoClient(target.require_jobs_address(), ray_options=jobs["client"])
            )
    except TributoError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Unexpected error: {e}", err=True)
        sys.exit(1)


def _wait_for_job(
    client: TributoClient,
    job_id: str,
    *,
    timeout: float,
    diagnostic_id: str | None = None,
) -> None:
    """Wait for a submitted Ray Job and fail on non-success terminal states."""
    deadline = time.monotonic() + timeout
    terminal = {"SUCCEEDED", "FAILED", "STOPPED"}
    while time.monotonic() < deadline:
        if diagnostic_id is None:
            status, message = client.get_status(job_id), None
        else:
            status, message = client._get_status_and_message(job_id)
        if status in terminal:
            if status != "SUCCEEDED":
                diagnostic = (
                    _parse_algorithm_job_diagnostic(message, diagnostic_id)
                    if status == "FAILED" and diagnostic_id is not None
                    else None
                )
                raise JobExecutionError(
                    f"Ray Job {job_id} ended with status {status}; "
                    f"{diagnostic or 'retrieve logs with the logs command'}"
                )
            click.echo(f"Job {job_id} completed successfully")
            return
        time.sleep(1.0)
    raise JobExecutionError(
        f"Ray Job {job_id} did not reach a terminal state within {timeout:g}s"
    )


def _parse_algorithm_job_diagnostic(
    message: str | None, diagnostic_id: str
) -> str | None:
    """Read the driver's validated diagnostic from Ray's bounded failure message."""
    from pydantic import ValidationError

    from tributo.data.ingestion import _FailureDiagnostic

    if not message:
        return None
    prefix = f"{_ALGORITHM_DIAGNOSTIC_PREFIX}{diagnostic_id} "
    for line in reversed(message.splitlines()):
        if not line.startswith(prefix) or len(line) > 2048:
            continue
        try:
            return _FailureDiagnostic.model_validate_json(line[len(prefix) :]).format()
        except ValidationError:
            continue
    return None


def _diagnose_train_failure(error: BaseException) -> _FailureDiagnostic:
    """Prefer a diagnosed worker failure, falling back to the lowest-rank failure."""
    from tributo.data.ingestion import _diagnose_failure

    worker_failures = getattr(error, "worker_failures", {})
    first_worker = None
    for rank in sorted(worker_failures):
        diagnostic = _diagnose_failure(
            worker_failures[rank], stage="execute_worker", category="execution"
        )
        if (
            diagnostic._from_connector
            or diagnostic.stage != "execute_worker"
            or diagnostic.diagnostic_code is not None
            or diagnostic.mysql_error_code is not None
        ):
            return diagnostic
        if first_worker is None:
            first_worker = diagnostic
    return first_worker or _diagnose_failure(
        error, stage="execute_worker", category="execution"
    )


def _echo_algorithm_job_result(
    client: TributoClient, job_id: str, diagnostic_id: str
) -> None:
    try:
        _wait_for_job(client, job_id, timeout=3600.0, diagnostic_id=diagnostic_id)
        click.echo(client.get_logs(job_id))
    except JobExecutionError as exc:
        raise click.ClickException(str(exc)) from exc


class _AlgorithmRunFailure(click.ClickException):
    """Render a local failure and publish bounded metadata to a waiting parent."""

    def __init__(self, message: str, diagnostic: _FailureDiagnostic) -> None:
        super().__init__(f"{message} ({diagnostic.format()})")
        self.diagnostic = diagnostic

    def show(self, file: IO[Any] | None = None) -> None:
        super().show(file)
        diagnostic_id = os.getenv(_ALGORITHM_DIAGNOSTIC_ENV, "")
        if re.fullmatch(r"[a-f0-9]{32}", diagnostic_id):
            click.echo(
                f"{_ALGORITHM_DIAGNOSTIC_PREFIX}{diagnostic_id} "
                f"{self.diagnostic.model_dump_json(exclude_none=True)}",
                file=file,
                err=True,
            )


@main.command()
@click.option(
    "--address",
    required=True,
    help="Ray cluster address (e.g., http://127.0.0.1:8265)",
)
@click.argument("job_id")
@_client_option
def status(address: str, job_id: str, ray_options_json: str | None):
    """Get the status of a submitted job."""
    try:
        client = TributoClient(
            address,
            ray_options=_jobs_json(ray_options_json, client_only=True)["client"],
        )
        job_status = client.get_status(job_id)

        click.echo(f"Job {job_id} status: {job_status}")
    except TributoError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Unexpected error: {e}", err=True)
        sys.exit(1)


@main.command()
@click.option(
    "--address",
    required=True,
    help="Ray cluster address (e.g., http://127.0.0.1:8265)",
)
@click.argument("job_id")
@_client_option
def logs(address: str, job_id: str, ray_options_json: str | None):
    """Get logs for a submitted job."""
    try:
        client = TributoClient(
            address,
            ray_options=_jobs_json(ray_options_json, client_only=True)["client"],
        )
        job_logs = client.get_logs(job_id)

        click.echo(job_logs)
    except TributoError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Unexpected error: {e}", err=True)
        sys.exit(1)


def _batch_target(value: str, *, option: str) -> RuntimeTarget:
    try:
        target = RuntimeTarget.from_master(value)
        if target.execution_mode != RuntimeExecutionMode.LOCAL:
            target.require_jobs_address()
    except JobConfigurationError:
        hint = "an HTTP(S) endpoint for an existing Ray Jobs cluster or local"
        raise click.BadParameter(f"expected {hint}", param_hint=option) from None
    return target


_BatchRequest = TypeVar("_BatchRequest", bound="BaseModel")


def _read_batch_request(
    config: Path, model: type[_BatchRequest], *, operation: str
) -> _BatchRequest:
    from pydantic import ValidationError

    if config.suffix.lower() in {".yaml", ".yml"}:
        raise click.ClickException(f"Use an {operation} request JSON file.")
    try:
        return model.model_validate_json(config.read_bytes())
    except OSError as exc:
        raise click.ClickException(
            f"Unable to read {operation} request JSON ({type(exc).__name__})."
        ) from None
    except ValidationError as exc:
        details = []
        for error in exc.errors(
            include_url=False, include_context=False, include_input=False
        ):
            location = error["loc"]
            field = (
                location[0]
                if location and location[0] in model.model_fields
                else "request"
            )
            details.append(f"{field} ({error['type']})")
        report = "\n".join(details)
        raise click.ClickException(
            f"Invalid {operation} request JSON.\n{report}"
        ) from None


def _open_local_batch_runtime() -> RayRuntimeSession:
    from tributo.algorithms.api import ExecutionProfile
    from tributo.algorithms.core.runtime import RayRuntimeManager

    return RayRuntimeManager().open(ExecutionProfile.LOCAL)


def _batch_error(exc: Exception) -> dict[str, str]:
    from tributo.exceptions import ResultMaterializationError, ResultWriteError

    category = "execution"
    if isinstance(exc, JobConfigurationError):
        category = "configuration"
    elif isinstance(exc, DataSourceError):
        category = "input"
    elif isinstance(exc, (ResultMaterializationError, ResultWriteError)):
        category = "result"
    return {"category": category, "error_type": type(exc).__name__}


def _batch_result(
    operation: str, result: dict[str, Any], *, as_json: bool, message: str = ""
) -> None:
    status = result["status"]
    successful = status in {"submitted", "succeeded"}
    if as_json:
        click.echo(json.dumps(result))
    elif message:
        click.echo(message, err=not successful)
    else:
        click.echo(f"{operation} {status}: {json.dumps(result)}", err=not successful)
    if not successful:
        raise click.exceptions.Exit(1)


def _batch_result_uri(uri: str) -> str | None:
    """Expose the result location without URL authentication or query values."""
    if "://" not in uri:
        return uri
    try:
        parsed = urlsplit(uri)
    except ValueError:
        return None
    return parsed._replace(
        netloc=parsed.netloc.rsplit("@", 1)[-1], query="", fragment=""
    ).geturl()


@main.command()
@click.option(
    "--config",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to a batch inference request JSON file",
)
@click.option(
    "--master", required=True, help="local or an existing HTTP(S) Ray Jobs endpoint"
)
@click.option(
    "--wait/--no-wait",
    default=None,
    help="Wait for completion (default for local execution only).",
)
@click.option(
    "--timeout",
    type=click.IntRange(min=1),
    help="Polling timeout in seconds for a remote job. The job keeps running on timeout.",
)
@click.option("--json", "as_json", is_flag=True, help="Print a JSON result.")
@_jobs_option
def infer(
    config: Path,
    master: str,
    wait: bool | None,
    timeout: int | None,
    as_json: bool,
    ray_options_json: str | None,
) -> None:
    """Run local batch inference or submit to an existing Ray Jobs cluster."""
    from tributo.inference import InferenceRequest

    target = _batch_target(master, option="--master")
    local = target.execution_mode == RuntimeExecutionMode.LOCAL
    if local and ray_options_json is not None:
        raise click.UsageError("--ray-options requires a Ray Jobs endpoint.")
    options = (
        {"jobs": _jobs_json(ray_options_json)} if ray_options_json is not None else {}
    )
    if local and wait is False:
        raise click.UsageError("Local inference requires synchronous execution.")
    if timeout is not None and (local or not wait):
        raise click.UsageError("--timeout requires --wait and a Ray Jobs endpoint.")
    request = _read_batch_request(config, InferenceRequest, operation="inference")
    if local:
        _infer_locally(request, as_json=as_json)
    else:
        _infer_on_jobs(
            target,
            request,
            ray_options=options,
            wait=bool(wait),
            timeout=timeout,
            as_json=as_json,
        )


def _infer_locally(request: InferenceRequest, *, as_json: bool) -> None:
    from tributo.inference import run_inference

    try:
        with redirect_stdout(sys.stderr), _open_local_batch_runtime():
            result = run_inference(request)
    except Exception as exc:
        _batch_result(
            "Inference",
            {"status": "failed", "failure": _batch_error(exc)},
            as_json=as_json,
        )
        return
    summary = result.model_dump(
        mode="json",
        include={
            "status",
            "run_id",
            "attempt_id",
            "bundle_id",
            "manifest_sha256",
            "predictor_ref",
            "role",
            "flavor_id",
            "input_rows",
            "output_rows",
            "failure",
        },
    )
    if receipt := result.sink_receipt:
        summary["sink_receipt"] = {
            "sink_id": receipt.sink_id,
            "result_id": receipt.result_id,
            "uri": receipt.uri,
            "rows_written": receipt.rows_written,
        }
    _batch_result("Inference", summary, as_json=as_json)


def _infer_on_jobs(
    target: RuntimeTarget,
    request: InferenceRequest,
    *,
    ray_options: dict[str, Any],
    wait: bool,
    timeout: int | None,
    as_json: bool,
) -> None:
    from tributo.inference import submit_inference_request
    from tributo.inference._credential_safety import safe_exception_summary
    from tributo.inference.job_runner import (
        DEFAULT_TIMEOUT,
        _InferenceWaitTimeoutError,
        map_ray_job_status,
        wait_for_job,
    )

    try:
        with redirect_stdout(sys.stderr):
            submission_id = submit_inference_request(
                request,
                dashboard_url=target.require_jobs_address(),
                ray_options=ray_options,
            )
    except Exception as exc:
        _batch_result(
            "Inference submission",
            {"status": "failed", "failure": _batch_error(exc)},
            as_json=as_json,
            message=f"Inference submission failed: {safe_exception_summary(exc)}",
        )
        return
    summary: dict[str, Any] = {"status": "submitted", "submission_id": submission_id}
    if not wait:
        _batch_result("Inference", summary, as_json=as_json, message=submission_id)
        return

    try:
        client_options = ray_options.get("jobs", {}).get("client", {})
        with (
            redirect_stdout(sys.stderr),
            open_job_submission_client(
                target, **({"ray_options": client_options} if client_options else {})
            ) as client,
        ):
            terminal = wait_for_job(
                client, submission_id, timeout=timeout or DEFAULT_TIMEOUT
            )
            summary["status"] = map_ray_job_status(terminal["status"])
    except _InferenceWaitTimeoutError:
        summary["status"] = "wait_timeout"
    except Exception as exc:
        summary.update(status="wait_failed", failure=_batch_error(exc))
    _batch_result("Inference job", summary, as_json=as_json)


@main.command("explain")
@click.option(
    "--config",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to an explainability request JSON file",
)
@click.option(
    "--address",
    help=f"Ray Dashboard address (default: {DEFAULT_DASHBOARD_URL})",
)
@click.option("--master", help="local or an existing HTTP(S) Ray Jobs endpoint")
@click.option("--json", "as_json", is_flag=True, help="Print a JSON result.")
@_jobs_option
def explain(
    ray_options_json: str | None,
    config: Path,
    address: str | None,
    master: str | None,
    as_json: bool,
) -> None:
    """Run local batch explainability or submit a Ray Job."""
    if address is not None and master is not None:
        raise click.UsageError("--address and --master are mutually exclusive.")
    dashboard_url = DEFAULT_DASHBOARD_URL if address is None else address
    if master is not None:
        target = _batch_target(master, option="--master")
        if target.execution_mode == RuntimeExecutionMode.LOCAL:
            if ray_options_json is not None:
                raise click.UsageError("--ray-options requires a Ray Jobs endpoint.")
            _explain_locally(config, as_json=as_json)
            return
        dashboard_url = target.require_jobs_address()

    from tributo.explainability.job_runner import submit_explainability_job

    extra: dict[str, Any] = {}
    if ray_options_json is not None:
        extra["ray_options"] = {"jobs": _jobs_json(ray_options_json)}

    try:
        with redirect_stdout(sys.stderr):
            job_id = submit_explainability_job(
                str(config), dashboard_url=dashboard_url, **extra
            )
    except Exception as exc:
        _batch_result(
            "Explainability submission",
            {"status": "failed", "failure": _batch_error(exc)},
            as_json=as_json,
        )
        return
    _batch_result(
        "Explainability",
        {"status": "submitted", "submission_id": job_id},
        as_json=as_json,
        message=f"Explainability job submitted: {job_id}",
    )


def _explain_locally(config: Path, *, as_json: bool) -> None:
    from tributo.explainability import ExplainabilityRequest
    from tributo.explainability.executor import (
        ExplainabilityExecutionError,
        run_batch_explainability,
    )

    request = _read_batch_request(
        config, ExplainabilityRequest, operation="explainability"
    )
    if request.input.engine != "tributo.ray_data":
        raise click.ClickException(
            "Batch explainability requires the Ray Data ingestion engine."
        )
    try:
        with redirect_stdout(sys.stderr), _open_local_batch_runtime():
            receipt = run_batch_explainability(request)
    except ExplainabilityExecutionError as exc:
        if exc.partial_receipt is None:
            _batch_result(
                "Explainability",
                {
                    "status": "failed",
                    "operation_id": exc.operation_id,
                    "failure_code": exc.failure_code,
                },
                as_json=as_json,
            )
            return
        receipt = exc.partial_receipt
    except Exception as exc:
        _batch_result(
            "Explainability",
            {
                "status": "failed",
                "operation_id": request.operation_id or request.request_id,
                "failure": _batch_error(exc),
            },
            as_json=as_json,
        )
        return
    summary = receipt.model_dump(
        mode="json",
        include={
            "status",
            "request_id",
            "operation_id",
            "bundle_id",
            "bundle_digest",
            "model_digest",
            "backend",
            "exactness",
            "feature_view",
            "output_target",
            "output_selection",
            "input_rows",
            "explanation_rows",
            "failed_rows",
            "result_digest",
            "failure_code",
        },
    )
    summary["result_uri"] = _batch_result_uri(receipt.result_uri)
    _batch_result("Explainability", summary, as_json=as_json)


@main.command()
@click.option(
    "--address",
    required=True,
    help="Ray cluster address (e.g., http://127.0.0.1:8265)",
)
@click.argument("job_id")
@_client_option
def stop(address: str, job_id: str, ray_options_json: str | None):
    """Stop a running job."""
    try:
        client = TributoClient(
            address,
            ray_options=_jobs_json(ray_options_json, client_only=True)["client"],
        )
        result = client.stop_job(job_id)

        if result:
            click.echo(f"Job {job_id} stopped successfully")
        else:
            click.echo(f"Failed to stop job {job_id}")
    except TributoError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Unexpected error: {e}", err=True)
        sys.exit(1)


@main.command()
@click.option(
    "--source",
    required=True,
    help="Model source understood by the selected source-provider plugin",
)
@click.option(
    "--source-provider",
    default=None,
    help=(
        "Explicit tributo.source_providers provider_id; hf:// defaults to hf-v1, "
        "all other sources require this option"
    ),
)
@click.option(
    "--targets",
    required=True,
    help="Comma-separated export targets (e.g. 'onnx,safetensors')",
)
@click.option(
    "--output",
    required=True,
    help="Bundle output URI (local path or s3://bucket/prefix)",
)
@click.option(
    "--alias",
    default=None,
    help="Optional alias name for the published bundle",
)
@click.option(
    "--storage-profile",
    default=None,
    help="Storage profile name for S3 credentials",
)
@click.option(
    "--request-id",
    default=None,
    help="Idempotency key (same request_id → same bundle_id)",
)
@click.option(
    "--role",
    "roles",
    multiple=True,
    help="Role assignments: name=target (repeatable)",
)
@click.option(
    "--hook",
    "hooks",
    multiple=True,
    help=(
        "Post-publish HookBinding as JSON (repeatable), for example "
        '\'{"hook_id":"example-hook-v1","options":{...}}\''
    ),
)
@click.option(
    "--json",
    "json_output",
    is_flag=True,
    default=False,
    help="Output result as JSON",
)
def export(
    source: str,
    source_provider: str | None,
    targets: str,
    output: str,
    alias: str | None,
    storage_profile: str | None,
    request_id: str | None,
    roles: tuple[str, ...],
    hooks: tuple[str, ...],
    json_output: bool,
):
    """Export a trained model to one or more formats as a bundle."""
    try:
        from tributo.exporting.models import (
            AliasConfig,
            BundleOutputConfig,
            ExportTarget,
            HookBinding,
        )
        from tributo.exporting.service import BundleExportService

        # Parse targets.
        target_list = [
            ExportTarget(name=fmt.strip(), format=fmt.strip())
            for fmt in targets.split(",")
            if fmt.strip()
        ]
        if not target_list:
            raise click.BadParameter("At least one target format is required")

        # Parse roles.
        roles_dict: dict[str, str] = {}
        for r in roles:
            if "=" not in r:
                raise click.BadParameter(f"Role must be 'name=target', got {r!r}")
            name, target = r.split("=", 1)
            roles_dict[name.strip()] = target.strip()

        hook_bindings: list[HookBinding] = []
        for raw_hook in hooks:
            try:
                hook_bindings.append(HookBinding.model_validate_json(raw_hook))
            except Exception as exc:
                raise click.BadParameter(
                    "Hook must be a valid HookBinding JSON object "
                    f"({type(exc).__name__})",
                    param_hint="--hook",
                ) from exc

        # Build config.
        config = BundleOutputConfig(
            bundle_uri=output,
            targets=target_list,
            request_id=request_id,
            storage_profile=storage_profile,
            roles=roles_dict,
            hooks=tuple(hook_bindings),
            alias=AliasConfig(name=alias) if alias else None,
        )

        # Resolve the source provider by explicit plugin identity. Core must
        # not infer an algorithm implementation from a checkpoint URI.
        source_uri = source
        if source.startswith("ray://"):
            source_uri = source[6:]  # strip ray:// prefix
        elif source.startswith("hf://"):
            source_uri = source[5:]  # strip hf:// prefix

        from tributo._bootstrap import first_party_source_providers
        from tributo.exporting.registries import SourceProviderRegistry
        from tributo.plugin import discover_source_provider_plugins

        provider_id = source_provider or (
            "hf-v1" if source.startswith("hf://") else None
        )
        if provider_id is None:
            raise click.BadParameter(
                "--source-provider is required for non-hf sources",
                param_hint="--source-provider",
            )
        provider_registry = SourceProviderRegistry()
        for provider_cls in (
            *first_party_source_providers(),
            *discover_source_provider_plugins(),
        ):
            provider_registry.register(provider_cls)
        provider = provider_registry.get(provider_id)()
        service = BundleExportService()

        with provider.open_source(source_uri) as export_source:
            result = service.export_bundle(
                source=export_source,
                config=config,
                tributo_version=_get_tributo_version(),
            )

        if json_output:
            click.echo(result.model_dump_json(indent=2))
        else:
            click.echo(f"Bundle exported: {result.canonical_uri}")
            click.echo(f"  Bundle ID:   {result.bundle_id}")
            click.echo(f"  Manifest:    {result.manifest_uri}")
            click.echo(f"  Status:      {result.status}")
            if result.alias_uri:
                click.echo(f"  Alias:       {result.alias_uri} ({result.alias_status})")
            for receipt in result.hook_receipts:
                click.echo(f"  Hook:        {receipt.hook_id} ({receipt.status.value})")

    except PostPublishCallbackError as e:
        click.echo(
            "Bundle committed, but a required post-publish Hook failed.", err=True
        )
        if e.bundle_result is not None:
            click.echo(f"  Bundle:      {e.bundle_result.canonical_uri}", err=True)
            click.echo(f"  Manifest:    {e.bundle_result.manifest_uri}", err=True)
            for receipt in e.receipts:
                click.echo(
                    f"  Hook:        {receipt.hook_id} ({receipt.status.value})",
                    err=True,
                )
        sys.exit(1)
    except Exception as e:
        click.echo(f"Export failed: {e}", err=True)
        sys.exit(1)


@main.command("inspect")
@click.argument("uri")
@click.option(
    "--storage-profile",
    default=None,
    help="Storage profile name for S3 credentials",
)
@click.option(
    "--json",
    "json_output",
    is_flag=True,
    default=False,
    help="Output the manifest as JSON",
)
def inspect(uri: str, storage_profile: str | None, json_output: bool):
    """Inspect a published bundle manifest.

    URI can be a local path, ``file://``, ``s3://`` manifest/bundle URI,
    or an ``s3://`` alias pointer.
    """
    try:
        from tributo.exporting.bundle_reader import BundleReader
        from tributo.exporting.manifest import ExportManifestV2

        reader = BundleReader()
        manifest = reader.read_manifest(uri, storage_profile=storage_profile)

        if json_output:
            click.echo(manifest.model_dump_json(indent=2))
            return

        click.echo(f"Bundle ID:     {manifest.bundle_id}")
        click.echo(f"Status:        {manifest.status}")
        click.echo(f"Created:       {manifest.created_at.isoformat()}")
        click.echo(f"Canonical URI: {manifest.canonical_uri}")
        click.echo("Roles:")
        for name, target in (manifest.roles or {}).items():
            click.echo(f"  {name} → {target}")
        click.echo("Artifacts:")
        for a in manifest.artifacts:
            click.echo(
                f"  {a.name}  [{a.format}/{a.flavor_id}]  digest {a.tree_digest[:12]}…"
            )
        if isinstance(manifest, ExportManifestV2) and manifest.explainability:
            descriptor = manifest.explainability
            click.echo(f"Explainability: {descriptor.backend} ({descriptor.exactness})")
            click.echo(f"  Feature view: {descriptor.feature_view}")
            click.echo(f"  Output target: {descriptor.output_target}")
            click.echo(f"  Model roles: {', '.join(descriptor.model_roles)}")
    except Exception as e:
        click.echo(f"Inspect failed: {e}", err=True)
        sys.exit(1)


@main.command("export-gc")
@click.argument("bundle_uri")
@click.option(
    "--storage-profile",
    default=None,
    help="Storage profile name for S3 credentials",
)
@click.option(
    "--orphan-ttl",
    default=3600,
    type=int,
    help="Minimum age (seconds) before an orphan prefix is collectable",
)
@click.option(
    "--yes",
    "confirmed",
    is_flag=True,
    default=False,
    help="Actually delete orphans (default is a dry run)",
)
def export_gc(
    bundle_uri: str,
    storage_profile: str | None,
    orphan_ttl: int,
    confirmed: bool,
):
    """Collect orphaned bundle prefixes on S3 (dry-run by default).

    BUNDLE_URI must be the exact store root used for publication. Only
    prefixes that look like bundle IDs, have no manifest, are older than
    --orphan-ttl, and are not lease-protected are deleted.
    """
    try:
        from tributo.exporting.gc import BundleGarbageCollector

        collector = BundleGarbageCollector()
        result = collector.collect(
            bundle_uri,
            storage_profile=storage_profile,
            orphan_ttl_seconds=orphan_ttl,
            dry_run=not confirmed,
        )
        click.echo(f"Scanned:       {result['scanned']}")
        click.echo(f"Orphans found: {result['orphans_found']}")
        click.echo(f"Deleted:       {result['deleted']}")
        for err in result["errors"]:
            click.echo(f"  error: {err}", err=True)
        if not confirmed:
            click.echo("Dry-run — pass --yes to delete.")
    except Exception as e:
        click.echo(f"GC failed: {e}", err=True)
        sys.exit(1)


def _get_tributo_version() -> str:
    """Get the current tributo version string."""
    from importlib.metadata import PackageNotFoundError

    try:
        from importlib.metadata import version

        return version("tributo")
    except PackageNotFoundError:
        return "0.0.0"


@main.group()
def serve():
    """Manage inference services."""
    pass


@serve.command("start")
@click.option(
    "--model-path",
    type=click.Path(exists=True),
    help="Path to ONNX model file (legacy entry)",
)
@click.option(
    "--bundle-uri",
    help="Published bundle URI (stable serving entry point)",
)
@click.option(
    "--role",
    default="inference",
    show_default=True,
    help="Artifact role to serve from the bundle",
)
@click.option(
    "--unsafe",
    is_flag=True,
    default=False,
    help="Permit bundles without typed signatures or flavors that are "
    "not safe (compat-only)",
)
@click.option(
    "--storage-profile",
    default=None,
    help="Storage profile name for S3 bundles",
)
@click.option(
    "--app-name",
    default="tributo-onnx",
    help="Serve application name",
)
@click.option(
    "--route-prefix",
    default="/predict",
    help="HTTP route prefix",
)
@click.option(
    "--num-replicas",
    default=None,
    type=int,
    help="Number of serve replicas (default 1)",
)
@click.option(
    "--ray-address",
    default=None,
    help="Ray cluster address (e.g., ray://127.0.0.1:10001)",
)
@click.option(
    "--expected-manifest-sha256",
    help="Require this Bundle manifest SHA-256 on every Serve replica.",
)
@click.option(
    "--ray-options",
    "ray_options_json",
    help="JSON object with init, start, deployment and run options.",
)
def serve_start(
    expected_manifest_sha256: str | None,
    model_path: str | None,
    bundle_uri: str | None,
    role: str,
    unsafe: bool,
    storage_profile: str | None,
    app_name: str,
    route_prefix: str,
    num_replicas: int | None,
    ray_options_json: str | None,
    ray_address: str | None,
):
    """Start ONNX inference service.

    Exactly one of ``--model-path`` (legacy) or ``--bundle-uri`` must be
    provided.
    """
    if (model_path is None) == (bundle_uri is None):
        raise click.ClickException(
            "exactly one of --model-path (legacy) or --bundle-uri must be provided"
        )
    from tributo.serving import start_serving

    try:
        start_serving(
            expected_manifest_sha256=expected_manifest_sha256,
            model_path=model_path,
            bundle_uri=bundle_uri,
            role=role,
            unsafe=unsafe,
            storage_profile=storage_profile,
            app_name=app_name,
            route_prefix=route_prefix,
            num_replicas=num_replicas,
            **(
                {"ray_options": json.loads(ray_options_json)}
                if ray_options_json
                else {}
            ),
            ray_address=ray_address,
        )
        click.echo(f"Serve app '{app_name}' started at {route_prefix}")
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@serve.command("stop")
@click.option(
    "--app-name",
    default="tributo-onnx",
    help="Serve application name",
)
@click.option(
    "--ray-address",
    default=None,
    help="Ray cluster address (e.g., ray://127.0.0.1:10001)",
)
def serve_stop(app_name: str, ray_address: str | None):
    """Stop ONNX inference service."""
    from tributo.serving import stop_serving

    try:
        stopped = stop_serving(app_name, ray_address=ray_address)
        if stopped:
            click.echo(f"Serve app '{app_name}' stopped.")
        else:
            click.echo(f"Failed to stop serve app '{app_name}'.")
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@serve.command("status")
@click.option(
    "--app-name",
    default="tributo-onnx",
    help="Serve application name",
)
@click.option(
    "--ray-address",
    default=None,
    help="Ray cluster address (e.g., ray://127.0.0.1:10001)",
)
def serve_status(app_name: str, ray_address: str | None):
    """Get ONNX inference service status."""
    from tributo.serving import get_serving_status

    try:
        status = get_serving_status(app_name, ray_address=ray_address)
        click.echo(f"App: {status['app_name']}")
        click.echo(f"Running: {status['running']}")
        click.echo(f"Route: {status['route']}")
        click.echo(f"Status: {status['status']}")
        click.echo(f"Deployments: {', '.join(status['deployments'])}")
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@serve.group()
def grpc():
    """gRPC inference service management."""
    pass


@grpc.command("start")
@click.option(
    "--model-path",
    type=click.Path(exists=True),
    help="Path to ONNX model file (legacy entry)",
)
@click.option(
    "--bundle-uri",
    help="Published bundle URI (stable serving entry point)",
)
@click.option(
    "--role",
    default="inference",
    show_default=True,
    help="Artifact role to serve from the bundle",
)
@click.option(
    "--unsafe",
    is_flag=True,
    default=False,
    help="Permit bundles without typed signatures or flavors that are "
    "not safe (compat-only)",
)
@click.option(
    "--storage-profile",
    default=None,
    help="Storage profile name for S3 bundles",
)
@click.option(
    "--app-name",
    default="tributo-grpc",
    help="Serve application name",
)
@click.option(
    "--grpc-port",
    default=8001,
    type=int,
    help="gRPC port",
)
@click.option(
    "--num-replicas",
    default=None,
    type=int,
    help="Number of serve replicas (default 1)",
)
@click.option(
    "--ray-address",
    default=None,
    help="Ray cluster address (e.g., ray://127.0.0.1:10001)",
)
@click.option(
    "--enable-http/--disable-http",
    default=True,
    help="Whether to also start the HTTP proxy (default: enabled)",
)
@click.option(
    "--ray-options",
    "ray_options_json",
    help="JSON object with init, start, deployment and run options.",
)
def grpc_start(
    model_path: str | None,
    bundle_uri: str | None,
    role: str,
    unsafe: bool,
    storage_profile: str | None,
    app_name: str,
    grpc_port: int,
    num_replicas: int | None,
    ray_options_json: str | None,
    ray_address: Optional[str],
    enable_http: bool,
):
    """Start gRPC inference service.

    Exactly one of ``--model-path`` (legacy) or ``--bundle-uri`` must be
    provided.
    """
    if (model_path is None) == (bundle_uri is None):
        raise click.ClickException(
            "exactly one of --model-path (legacy) or --bundle-uri must be provided"
        )
    from tributo.serving.grpc_runner import start_grpc_serving

    try:
        start_grpc_serving(
            model_path=model_path,
            bundle_uri=bundle_uri,
            role=role,
            unsafe=unsafe,
            storage_profile=storage_profile,
            app_name=app_name,
            grpc_port=grpc_port,
            num_replicas=num_replicas,
            **(
                {"ray_options": json.loads(ray_options_json)}
                if ray_options_json
                else {}
            ),
            ray_address=ray_address,
            enable_http=enable_http,
        )
        protocol = "HTTP+gRPC" if enable_http else "gRPC"
        click.echo(
            f"{protocol} serve app '{app_name}' started on gRPC port {grpc_port}"
        )
    except TributoError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Unexpected error: {e}", err=True)
        sys.exit(1)


@grpc.command("stop")
@click.option(
    "--app-name",
    default="tributo-grpc",
    help="Serve application name",
)
@click.option(
    "--ray-address",
    default=None,
    help="Ray cluster address (e.g., ray://127.0.0.1:10001)",
)
def grpc_stop(app_name: str, ray_address: Optional[str]):
    """Stop gRPC inference service."""
    from tributo.serving.grpc_runner import stop_grpc_serving

    try:
        stopped = stop_grpc_serving(app_name, ray_address=ray_address)
        if stopped:
            click.echo(f"gRPC serve app '{app_name}' stopped.")
        else:
            click.echo(f"Failed to stop gRPC serve app '{app_name}'.")
    except TributoError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Unexpected error: {e}", err=True)
        sys.exit(1)


@grpc.command("status")
@click.option(
    "--app-name",
    default="tributo-grpc",
    help="Serve application name",
)
@click.option(
    "--ray-address",
    default=None,
    help="Ray cluster address (e.g., ray://127.0.0.1:10001)",
)
def grpc_status(app_name: str, ray_address: Optional[str]):
    """Get gRPC inference service status."""
    from tributo.serving.grpc_runner import get_grpc_serving_status

    try:
        status = get_grpc_serving_status(app_name, ray_address=ray_address)
        click.echo(f"App: {status['app_name']}")
        click.echo(f"Running: {status['running']}")
        click.echo("Protocol: gRPC")
        click.echo(f"Status: {status['status']}")
        click.echo(f"Deployments: {', '.join(status['deployments'])}")
    except TributoError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Unexpected error: {e}", err=True)
        sys.exit(1)


# ── Algo ────────────────────────────────────────────────────────────────────────


@main.group()
def algo():
    """Algorithm catalog: list, inspect, and validate algorithm configurations."""
    pass


@algo.command("list")
@click.option("--family", type=str, default=None, help="Problem family filter")
@click.option("--problem-type", type=str, default=None, help="Problem type filter")
@click.option("--modality", type=str, default=None, help="Data modality filter")
@click.option("--tag", type=str, default=None, help="Tag filter")
@click.option("--extras", type=str, default=None, help="Extras group filter")
@click.option(
    "--deprecated/--no-deprecated", default=False, help="Include deprecated algorithms"
)
@click.option("--json", "json_output", is_flag=True, default=False, help="JSON output")
def algo_list(
    family: str | None,
    problem_type: str | None,
    modality: str | None,
    tag: str | None,
    extras: str | None,
    deprecated: bool,
    json_output: bool,
):
    """List available algorithms."""
    from tributo.training.algorithm_spec import (
        PROBLEM_FAMILY_MAP,
        ProblemFamily,
        ProblemType,
    )
    from tributo.training.catalog import get_algorithm_catalog
    from tributo.training.support_snapshot import (
        build_algorithm_support_snapshot,
        snapshot_json_objects,
    )

    catalog = get_algorithm_catalog()

    try:
        pf = ProblemFamily(family) if family else None
    except ValueError as e:
        raise click.BadParameter(
            f"'{family}' is not a valid problem family. "
            f"Choices: {[pf.value for pf in ProblemFamily]}",
            param_hint="--family",
        ) from e
    try:
        pt = ProblemType(problem_type) if problem_type else None
    except ValueError as e:
        raise click.BadParameter(
            f"'{problem_type}' is not a valid problem type. "
            f"Choices: {[pt.value for pt in ProblemType]}",
            param_hint="--problem-type",
        ) from e

    records = catalog.list_records(
        problem_family=pf,
        problem_type=pt,
        modality=modality,
        tag=tag,
        extras_group=extras,
        include_deprecated=deprecated,
    )

    if json_output:
        result = snapshot_json_objects(build_algorithm_support_snapshot(records))
        click.echo(json.dumps(result, indent=2))
    else:
        if not records:
            click.echo("No algorithms found.")
            return
        header = (
            f"{'NAME':<20} {'FAMILY':<25} {'MODALITY':<12} {'GPU REQ':<8} "
            f"{'STATUS':<10} {'AVAILABLE':<10} {'COMPAT':<8} "
            f"{'TESTED':<7} {'SUPPORTED':<9}"
        )
        click.echo(header)
        click.echo("-" * len(header))
        for record in records:
            spec = record.spec
            name = record.name
            families = sorted(
                {
                    pf.value
                    for pf in ProblemFamily
                    if spec is not None
                    and any(pt in spec.problem_types for pt in PROBLEM_FAMILY_MAP[pf])
                }
            )
            family_str = ", ".join(families) if families else "-"
            modality_str = (
                ", ".join(spec.data_modality) if spec and spec.data_modality else "-"
            )
            gpu_required = (
                "-"
                if spec is None
                else ("Y" if spec.resource_hints.gpu_required else "N")
            )
            status = spec.status.value if spec is not None else "-"
            click.echo(
                f"{name:<20} {family_str:<25} "
                f"{modality_str:<12} {gpu_required:<8} {status:<10} "
                f"{'Y' if record.available else 'N':<10} "
                f"{'Y' if record.compatibility_only else 'N':<8} "
                f"{'Y' if record.tested else 'N':<7} "
                f"{'Y' if record.supported else 'N':<9}"
            )


@algo.command("info")
@click.argument("name")
def algo_info(name: str):
    """Show detailed information about an algorithm."""
    from tributo.training.catalog import get_algorithm_catalog

    catalog = get_algorithm_catalog()
    try:
        record = catalog.get_record(name)
    except TributoError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    spec = record.spec
    click.echo(f"Name:           {record.name}")
    click.echo(f"Available:      {record.available}")
    click.echo(f"Compatibility:  {record.compatibility_only}")
    click.echo(f"Tested:         {record.tested}")
    click.echo(f"Supported:      {record.supported}")
    click.echo(f"Implementations: {list(record.implementation_ids) or '-'}")
    click.echo(f"Topologies:     {list(record.runtime_topologies) or '-'}")
    click.echo(f"Distribution:   {list(record.distribution_strategies) or '-'}")
    click.echo(f"Profiles:       {list(record.execution_profiles) or '-'}")
    click.echo(f"Validated:      {list(record.validated_execution_profiles) or '-'}")
    click.echo(f"Input Views:    {list(record.input_views) or '-'}")
    click.echo(f"Limitations:    {list(record.limitations) or '-'}")
    if spec is None:
        return
    click.echo(f"Version:        {spec.version}")
    click.echo(f"Status:         {spec.status.value}")
    click.echo(f"Problem Types:  {[pt.value for pt in spec.problem_types] or '-'}")
    click.echo(f"Data Modality:  {list(spec.data_modality) or '-'}")
    click.echo(f"Tags:           {list(spec.tags) or '-'}")
    click.echo(f"GPU Required:   {spec.resource_hints.gpu_required}")
    click.echo(f"Min Memory GB:  {spec.resource_hints.min_memory_gb}")
    click.echo(f"Min CPUs:       {spec.resource_hints.min_cpus}")
    click.echo(f"Extras Group:   {spec.extras_group or '-'}")
    click.echo(f"Supported Tasks:{list(spec.supported_tasks)}")
    click.echo(f"Execution Kind: {spec.execution_kind.value}")
    click.echo(f"Capabilities:   {[cap.value for cap in spec.capabilities] or '-'}")
    click.echo(
        f"Config Model:   {spec.config_model.__name__ if spec.config_model else '-'}"
    )
    click.echo(f"Data Loading:   {spec.data_loading.value}")
    if spec.deprecated_since:
        click.echo(
            f"Deprecated:     since {spec.deprecated_since} → {spec.replacement}"
        )


@algo.command("config-schema")
@click.argument("name")
def algo_config_schema(name: str):
    """Print the JSON Schema for an algorithm's config model."""
    from tributo.training.catalog import get_algorithm_catalog

    catalog = get_algorithm_catalog()
    try:
        schema = catalog.get_config_schema(name)
    except TributoError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    click.echo(json.dumps(schema, indent=2))


@algo.command("validate")
@click.option("--algo", "algo_name", required=True, help="Algorithm name")
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True),
    required=True,
    help="Path to config JSON file",
)
def algo_validate(algo_name: str, config_path: str):
    """Validate a config against the algorithm's default fit implementation."""
    from tributo.algorithms.api import AlgorithmOperation
    from tributo.algorithms.core.contracts import resolve_algorithm_config
    from tributo.training.registry import get_execution_registry

    try:
        registration = get_execution_registry().resolve(
            algorithm=algo_name,
            operation=AlgorithmOperation.FIT,
            implementation_id=None,
        )
        user_config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if not isinstance(user_config, dict):
            raise JobConfigurationError("algorithm config must be a JSON object")
        if registration.contract_bindings is None:
            raise JobConfigurationError("algorithm has no executable config contract")
        resolve_algorithm_config(registration, user_config)
    except (OSError, ValueError, TributoError) as exc:
        raise click.ClickException(
            f"Validation failed: {type(exc).__name__}: {exc}"
        ) from exc

    click.echo(f"Config is valid for algorithm '{algo_name}'.")


def _validate_tuning_test_input(execution_config: AlgorithmExecutionConfig) -> None:
    """Keep a configured test dataset separate from all inputs used to tune."""
    inputs = execution_config.inputs
    if inputs is None or "test" not in inputs:
        return
    test_ingestion = inputs["test"].ingestion
    if any(
        role != "test" and source.ingestion == test_ingestion
        for role, source in inputs.items()
    ):
        raise JobConfigurationError("Tune requires a separate test input")


def _algorithm_execution_inputs(
    execution_config: AlgorithmExecutionConfig,
) -> tuple[ExecutionRequest, InputExecutionContext, InputResolutionContext]:
    from tributo.integrations.algorithm_inputs.execution_config import (
        algorithm_execution_inputs,
    )

    return algorithm_execution_inputs(execution_config)


def _load_training_overrides(
    config: AlgorithmExecutionConfig, path: Path
) -> dict[str, Any]:
    from tributo._common.immutable import deep_thaw
    from tributo.algorithms.api import AlgorithmOperation
    from tributo.algorithms.core.contracts import resolve_algorithm_config
    from tributo.training.config import apply_dot_overrides
    from tributo.training.portable_tune import validate_tuning_paths
    from tributo.training.registry import _registry

    def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        mapping = dict(pairs)
        if len(mapping) != len(pairs):
            raise ValueError("duplicate parameter keys")
        return mapping

    def reject_constant(_value: str) -> None:
        raise ValueError("non-finite parameter value")

    if config.operation is not AlgorithmOperation.FIT:
        raise JobConfigurationError("best parameters require the fit operation")
    overrides = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=unique_keys,
        parse_constant=reject_constant,
    )
    if not isinstance(overrides, dict) or not overrides:
        raise JobConfigurationError("best parameters must be a non-empty JSON object")
    # Reject non-finite values including overflow from JSON exponent notation.
    json.dumps(overrides, allow_nan=False)
    descriptor = _registry.distributed_descriptor(
        config.algorithm, config.operation, config.implementation_id
    )
    effective = dict(deep_thaw(descriptor.registration.spec.default_config))
    effective.update(deep_thaw(config.algorithm_config))
    validate_tuning_paths(descriptor, effective, overrides)
    merged = apply_dot_overrides(effective, overrides)
    resolve_algorithm_config(descriptor.registration, merged)
    return merged


@algo.command("run")
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False),
    required=True,
    help="Execution JSON with optional ray_options for the selected Ray runtime.",
)
@click.option(
    "--master",
    default=None,
    help="Override the workload runtime: local, Ray Jobs URL, ray://, or managed target",
)
@click.option(
    "--wait/--no-wait",
    default=True,
    help="Wait for a remote Ray Job to finish before returning",
)
@click.option(
    "--best-params",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Apply a JSON object of winning Tune parameters before training",
)
@click.option("--submitted-job", is_flag=True, hidden=True)
def algo_run(
    config_path: str,
    master: str | None,
    wait: bool,
    best_params: Path | None,
    submitted_job: bool = False,
) -> None:
    """Run one formal algorithm through a local or attached Ray runtime.

    For linear regression, logistic regression and K-Means, set
    ``algorithm_config.max_iter`` in the JSON file to limit training rounds.
    """
    from pydantic import ValidationError
    from ray.exceptions import RayError

    from tributo._common.immutable import deep_thaw
    from tributo.algorithms.composition import build_algorithm_dispatcher
    from tributo.algorithms.core import LocalRuntimeOptions, RayRuntimeManager
    from tributo.config import AlgorithmExecutionConfig
    from tributo.data.ingestion import (
        _diagnose_failure,
        _diagnostic_error_type,
        _explicit_failure_chain,
        _FailureDiagnostic,
    )

    path = Path(config_path)
    if path.suffix.lower() in {".yaml", ".yml"}:
        raise click.ClickException(
            "YAML config is not supported; use one JSON execution envelope"
        )
    try:
        raw_config = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw_config, dict):
            raise click.ClickException(
                "Distributed algorithm execution JSON must be an object"
            )
        original_profile = raw_config.get("profile")
        target = RuntimeTarget.from_master(master) if master else None
        if submitted_job:
            # The Jobs client already consumed these settings. Keep the original
            # working directory and remove the submission scope only in memory.
            if target is not None or original_profile != "cluster":
                raise click.ClickException("Expected a submitted cluster workload")
        native = raw_config.get("ray_options")
        if isinstance(native, dict) and (submitted_job or native.get("jobs") == {}):
            native.pop("jobs", None)
        if target is not None:
            expected_profile = (
                "local"
                if target.execution_mode is RuntimeExecutionMode.LOCAL
                else "cluster"
            )
            configured_profile = raw_config.get("profile")
            allowed_profiles = {None, expected_profile}
            if expected_profile == "cluster":
                allowed_profiles.add("kubernetes")
            if configured_profile not in allowed_profiles:
                raise click.ClickException(
                    "--master conflicts with the JSON execution profile; "
                    "choose one deployment target"
                )
            raw_config = dict(raw_config)
            raw_config["profile"] = expected_profile
        execution_config = AlgorithmExecutionConfig.model_validate(raw_config)
        if execution_config.tuning is not None and execution_config.tuning.enabled:
            _validate_tuning_test_input(execution_config)
    except JobConfigurationError as exc:
        raise click.ClickException(str(exc)) from exc
    except ValidationError as exc:
        diagnostics = "; ".join(
            f"{'.'.join(str(item) for item in error['loc'])}: {error['msg']}"
            for error in exc.errors(include_url=False, include_input=False)
        )
        raise click.ClickException(
            f"Distributed algorithm execution config is invalid: {diagnostics}"
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise click.ClickException(
            f"Unable to read distributed algorithm JSON: {type(exc).__name__}"
        ) from exc

    if best_params is not None:
        try:
            merged = _load_training_overrides(execution_config, best_params)
            raw_config["algorithm_config"] = merged
            execution_config = AlgorithmExecutionConfig.model_validate(raw_config)
        except (OSError, ValueError, TributoError) as exc:
            raise click.ClickException(
                f"Unable to apply best parameters ({type(exc).__name__}); "
                "use a finite, non-empty JSON object with valid training parameter paths"
            ) from exc

    def execute_workload() -> None:
        """Execute the shared workload through the selected Ray context."""
        request, input_context, resolution_context = _algorithm_execution_inputs(
            execution_config
        )
        local_runtime = execution_config.local_runtime
        manager = RayRuntimeManager(
            default_local_options=(
                LocalRuntimeOptions(
                    num_cpus=local_runtime.num_cpus,
                    num_gpus=local_runtime.num_gpus,
                )
                if local_runtime is not None
                else None
            )
        )
        try:
            dispatcher = build_algorithm_dispatcher(runtime_manager=manager)
            # Tune can emit a console summary even at its silent verbosity.
            workload_output = (
                redirect_stdout(sys.stderr)
                if request.tuning is not None and request.tuning.enabled
                else nullcontext()
            )
            with workload_output:
                result = dispatcher.execute(
                    request,
                    input_context,
                    resolution_context=resolution_context,
                )
        except Exception as exc:
            # Let the training runtime select Ray Train before its first import.
            from ray.train.v2.api.exceptions import TrainingFailedError

            if not isinstance(exc, (TributoError, RayError, TrainingFailedError)):
                raise
            category = "execution"
            stage = "execute"
            if isinstance(exc, JobConfigurationError):
                category = "configuration"
            elif isinstance(exc, DataSourceError):
                category = "input"
            elif isinstance(exc, TrainingTuningError):
                stage = "tuning"
            elif any(
                isinstance(error, (BundleExportError, PostPublishCallbackError))
                for error in _explicit_failure_chain(exc)
            ):
                stage = "publication"
            detail = (
                "Ray execution error"
                if isinstance(exc, (RayError, TrainingFailedError))
                else f"{type(exc).__name__}: {exc}"
            )
            diagnostic = (
                _diagnose_train_failure(exc)
                if isinstance(exc, TrainingFailedError)
                else _diagnose_failure(exc, stage=stage, category=category)
            )
            raise _AlgorithmRunFailure(
                f"Distributed algorithm execution failed: {detail}",
                diagnostic,
            ) from exc
        if result.execution.status == "failed":
            failure_category = result.execution.failure_category
            run_id = result.run_id
            raise _AlgorithmRunFailure(
                "Distributed algorithm worker failed",
                _FailureDiagnostic(
                    stage="execute_worker",
                    category=failure_category.value
                    if failure_category
                    else "execution",
                    error_type=_diagnostic_error_type(result.execution.error_type),
                    run_id=run_id
                    if re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id)
                    else None,
                ),
            )
        receipt = result.execution_receipt
        if receipt is None:
            raise click.ClickException(
                "Formal distributed execution completed without an ExecutionReceipt"
            )
        click.echo(
            json.dumps(
                {
                    "run_id": result.run_id,
                    "plan_id": result.plan_id,
                    "status": result.execution.status,
                    "metrics": deep_thaw(result.execution.metrics),
                    "outputs": deep_thaw(result.execution.outputs),
                    "execution_receipt": receipt.to_dict(),
                    **(
                        {"tuning": deep_thaw(result.tuning)}
                        if result.tuning is not None
                        else {}
                    ),
                },
                indent=2,
                sort_keys=True,
            )
        )

    # The submission options belong to this client, not the remote driver.
    from tributo._common.ray_options import job_options

    jobs = execution_config.ray_options.get("jobs", {})
    if jobs and (
        target is None or target.submission_mode is not RuntimeSubmissionMode.JOBS
    ):
        raise click.ClickException("ray_options.jobs requires a Ray Jobs target")
    try:
        job_sections = job_options({"jobs": jobs})
    except (ValueError, AttributeError) as exc:
        raise click.ClickException("Invalid ray_options.jobs configuration") from exc
    client_args: dict[str, Any] = {}
    submit_args: dict[str, Any] = {}
    if job_sections["client"]:
        client_args["ray_options"] = job_sections["client"]
    if job_sections["submit_job"]:
        submit_args["ray_options"] = job_sections["submit_job"]
    if jobs:
        raw_config["ray_options"].pop("jobs")

    if target is None or target.execution_mode is RuntimeExecutionMode.LOCAL:
        execute_workload()
        return
    if target.submission_mode is RuntimeSubmissionMode.CLIENT:
        with open_ray_client(target):
            execute_workload()
        return

    if target.is_managed and not wait:
        raise click.ClickException(
            "managed algorithm targets require --wait so the provider-owned "
            "cluster remains alive until the workload exits"
        )
    config_directory: tempfile.TemporaryDirectory[str] | None = None
    if (
        best_params is None
        and raw_config.get("profile") == "cluster"
        and original_profile == "cluster"
    ):
        working_directory = path.parent
        remote_config_name = path.name
    else:
        config_directory = tempfile.TemporaryDirectory(prefix="tributo-algo-")
        working_directory = Path(config_directory.name)
        remote_config_name = "execution.json"
        (working_directory / remote_config_name).write_text(
            json.dumps(raw_config, sort_keys=True),
            encoding="utf-8",
        )
    try:
        entrypoint = (
            f"python -m tributo.cli algo run --config {shlex.quote(remote_config_name)}"
        )
        if jobs and config_directory is None:
            entrypoint += " --submitted-job"
        diagnostic_id = uuid.uuid4().hex
        runtime_env: dict[str, Any] = {"working_dir": str(working_directory)}
        if wait:
            runtime_env["env_vars"] = {_ALGORITHM_DIAGNOSTIC_ENV: diagnostic_id}
        if target.is_managed:
            with open_job_submission_client(target, **client_args) as submission_client:
                client = TributoClient._from_submission_client(
                    submission_client,
                    address=submission_client.get_address(),
                )
                job_id = client.submit(
                    entrypoint=entrypoint,
                    **submit_args,
                    runtime_env=runtime_env,
                )
                click.echo(f"Algorithm Job submitted: {job_id}")
                if wait:
                    _echo_algorithm_job_result(client, job_id, diagnostic_id)
        else:
            client = TributoClient(target.require_jobs_address(), **client_args)
            job_id = client.submit(
                entrypoint=entrypoint,
                **submit_args,
                runtime_env=runtime_env,
            )
            click.echo(f"Algorithm Job submitted: {job_id}")
            if wait:
                _echo_algorithm_job_result(client, job_id, diagnostic_id)
    finally:
        if config_directory is not None:
            config_directory.cleanup()


# ── Tune ────────────────────────────────────────────────────────────────────────


@main.group()
def tune():
    """Hyperparameter tuning with Ray Tune."""
    pass


def _write_best_parameters(path: Path, parameters: dict[str, Any]) -> None:
    payload = json.dumps(parameters, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / "parameters.json"
        pending.write_text(payload, encoding="utf-8")
        pending.replace(path)


@tune.command("run")
@click.option(
    "--master",
    type=click.Choice(["local"]),
    help="Create a local Ray runtime for the Tune driver",
)
@click.option(
    "--best-params-out",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Write the selected flat parameter JSON to a local file",
)
@click.option("--json", "json_output", is_flag=True, help="Print one JSON result")
@click.option("--progress-attr", help="Progress attribute reported by the algorithm")
@click.option(
    "--scheduler-max-t",
    type=click.IntRange(min=1),
    help="Upper progress bound for ASHA rungs",
)
@click.option(
    "--space",
    required=True,
    type=click.Path(exists=True),
    help="Search space JSON file path",
)
@click.option(
    "--config",
    required=True,
    type=click.Path(exists=True),
    help="Training config JSON file path",
)
@click.option(
    "--output",
    required=True,
    help="Output path (local or S3)",
)
@click.option(
    "--metric",
    default=None,
    help="Optimization metric name (defaults to the algorithm objective)",
)
@click.option(
    "--mode",
    default=None,
    type=click.Choice(["min", "max"]),
    help="Optimization direction",
)
@click.option(
    "--num-samples",
    default=1,
    type=int,
    help="Number of samples per configuration",
)
@click.option(
    "--search-alg",
    default="random",
    type=click.Choice(["random", "bayesopt"]),
    help="Search algorithm. Set constructor arguments in ray_options.tune.search_alg.",
)
@click.option(
    "--scheduler",
    default="fifo",
    type=click.Choice(["fifo", "asha", "hyperband"]),
    help="Trial scheduler. Set constructor arguments in ray_options.tune.scheduler.",
)
@click.option(
    "--max-concurrent",
    default=None,
    type=int,
    help="Max concurrent trials",
)
@click.option(
    "--time-budget",
    default=None,
    type=float,
    help="Global time budget in seconds",
)
@click.option(
    "--fail-fast",
    is_flag=True,
    default=False,
    help="Stop experiment on first trial failure",
)
@click.option(
    "--experiment-name",
    default="tributo-tune",
    help="Experiment name for Ray Tune",
)
def tune_run(
    space: str,
    config: str,
    output: str,
    metric: str | None,
    mode: str | None,
    num_samples: int,
    search_alg: str,
    scheduler: str,
    max_concurrent: int | None,
    time_budget: float | None,
    fail_fast: bool,
    experiment_name: str,
    master: str | None,
    best_params_out: Path | None,
    json_output: bool,
    progress_attr: str | None,
    scheduler_max_t: int | None,
) -> None:
    """Run portable fit-only trials on owned local or attached Ray."""
    import ray
    from pydantic import ValidationError
    from ray.tune import FailureConfig, RunConfig, TuneConfig

    from tributo._common.immutable import deep_thaw
    from tributo.algorithms.api import AlgorithmOperation, ExecutionProfile
    from tributo.algorithms.core import LocalRuntimeOptions, RayRuntimeManager
    from tributo.config import AlgorithmExecutionConfig
    from tributo.training._tune_common import (
        _join_storage_path,
    )
    from tributo.training.portable_tune import (
        PortableTuneRunner,
        resolve_tune_objective,
        select_completed_trial,
    )
    from tributo.training.registry import _registry
    from tributo.training.tune_config import TuneSearchConfig, build_tune_components
    from tributo.training.tune_space import (
        parse_search_space,
        to_ray_param_space,
        validate_search_targets,
        warn_search_space_conflicts,
    )

    try:
        if Path(config).suffix.lower() in {".yaml", ".yml"}:
            raise JobConfigurationError("Tune execution requires JSON configuration")
        raw_config = json.loads(Path(config).read_text(encoding="utf-8"))
        if not isinstance(raw_config, dict):
            raise JobConfigurationError(
                "Tune execution configuration must be an object"
            )
        if best_params_out is not None and best_params_out.resolve() in {
            Path(config).resolve(),
            Path(space).resolve(),
        }:
            raise JobConfigurationError(
                "best parameter output must differ from the input files"
            )
        if master == "local":
            if raw_config.get("profile") not in (None, "local"):
                raise JobConfigurationError(
                    "--master conflicts with the JSON execution profile"
                )
            raw_config["profile"] = "local"
        execution_config = AlgorithmExecutionConfig.model_validate(raw_config)
        if execution_config.operation is not AlgorithmOperation.FIT:
            raise JobConfigurationError("Tune requires the fit operation")
        if execution_config.resume_from is not None:
            raise JobConfigurationError("Portable Tune cannot resume training")
        _validate_tuning_test_input(execution_config)
        trial_inputs = execution_config.inputs
        if trial_inputs is not None and "test" in trial_inputs:
            trial_inputs = {
                role: data for role, data in trial_inputs.items() if role != "test"
            }
        request, input_context, resolution_context = _algorithm_execution_inputs(
            execution_config.model_copy(
                update={"profile": ExecutionProfile.CLUSTER, "inputs": trial_inputs}
            )
        )
        descriptor = _registry.distributed_descriptor(
            execution_config.algorithm,
            execution_config.operation,
            execution_config.implementation_id,
        )
        space_spec = parse_search_space(space)
        effective_config = dict(deep_thaw(descriptor.registration.spec.default_config))
        effective_config.update(deep_thaw(execution_config.algorithm_config))
        validate_search_targets(
            effective_config,
            space_spec,
            optional_sections=descriptor.registration.implementation.tune_config_sections
            or (),
        )
        warn_search_space_conflicts(execution_config.algorithm_config, space_spec)
        ray_param_space = to_ray_param_space(space_spec)
        metric, mode = resolve_tune_objective(
            descriptor,
            request,
            metric
            or ("loss" if not descriptor.registration.spec.tune_objectives else None),
            mode,
            search_paths=ray_param_space,
        )
        from tributo._common.ray_options import check_tune_budget

        ctx = click.get_current_context()
        declared = {
            name: value
            for name, flag, value in (
                ("num_samples", "num_samples", num_samples),
                ("max_concurrent_trials", "max_concurrent", max_concurrent),
                ("time_budget_s", "time_budget", time_budget),
            )
            if ctx.get_parameter_source(flag) is not click.core.ParameterSource.DEFAULT
        }
        check_tune_budget(request.ray_options, declared)
        search_config = TuneSearchConfig(
            metric=metric,
            mode=mode,
            num_samples=num_samples,
            max_concurrent_trials=max_concurrent,
            time_budget_s=time_budget,
            search_alg=search_alg,
            scheduler=scheduler,
            fail_fast=fail_fast,
            progress_attr=progress_attr,
            scheduler_max_t=scheduler_max_t,
        )
        request, selected_scheduler, searcher = build_tune_components(
            request,
            search_config,
            descriptor,
            effective_config,
            frozenset(ray_param_space),
        )
        tune_config = TuneConfig(
            metric=search_config.metric,
            mode=search_config.mode,
            num_samples=search_config.num_samples,
            max_concurrent_trials=search_config.max_concurrent_trials,
            time_budget_s=search_config.time_budget_s,
            search_alg=searcher,
            scheduler=selected_scheduler,
        )
        runner = PortableTuneRunner(
            descriptor,
            request,
            tune_config,
            ray_param_space,
            input_context,
            resolution_context,
            progress_attr=search_config.progress_attr,
            report_completion=True,
        )
        local = execution_config.local_runtime
        manager = RayRuntimeManager(
            default_local_options=LocalRuntimeOptions(
                num_cpus=local.num_cpus, num_gpus=local.num_gpus
            )
            if local is not None
            else None
        )
        output_context = redirect_stdout(sys.stderr) if json_output else nullcontext()
        with (
            output_context,
            manager.open(
                execution_config.profile,
                **(
                    {"init_options": request.ray_options["init"]}
                    if request.ray_options.get("init")
                    else {}
                ),
            ) as session,
        ):
            if execution_config.profile is ExecutionProfile.LOCAL:
                distribution = descriptor.registration.distribution_spec
                assert distribution is not None
                workers = (
                    request.resources_per_worker or distribution.resources_per_worker
                )
                available = dict(session.cluster_resources)
                if available.get("CPU", 0) < 1:
                    raise JobConfigurationError(
                        "local Tune requires one Ray CPU for its driver"
                    )
                available["CPU"] -= 1
                manager.validate_resources(
                    workers,
                    request.worker_count,
                    cluster_resources=available,
                    nodes=ray.nodes(),
                )
            result_grid = runner.run(
                run_config=RunConfig(
                    name=experiment_name,
                    storage_path=_join_storage_path(output, "trials"),
                    failure_config=FailureConfig(fail_fast=search_config.fail_fast),
                    verbose=0 if json_output else None,
                )
            )
            selection = select_completed_trial(
                (result_grid[index] for index in range(len(result_grid))),
                metric,
                mode,
                frozenset(ray_param_space),
            )
        if best_params_out is not None:
            _write_best_parameters(best_params_out, selection["parameters"])
        if json_output:
            click.echo(json.dumps(selection, allow_nan=False, sort_keys=True))
        else:
            click.echo(f"Best parameters: {selection['parameters']}")
    except ValidationError as exc:
        diagnostics = "; ".join(
            f"{'.'.join(str(item) for item in error['loc'])}: {error['msg']}"
            for error in exc.errors(include_url=False, include_input=False)
        )
        raise click.ClickException(
            f"Invalid Tune configuration: {diagnostics}"
        ) from exc
    except JobConfigurationError as exc:
        raise click.ClickException(f"Invalid Tune configuration: {exc}") from exc
    except JobExecutionError as exc:
        raise click.ClickException(str(exc)) from exc
    except (OSError, TributoError, ValueError, RuntimeError, ImportError) as exc:
        raise click.ClickException(f"Tune failed ({type(exc).__name__})") from exc


if __name__ == "__main__":
    main()
