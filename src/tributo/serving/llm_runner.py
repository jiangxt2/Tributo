"""Ray Serve LLM application lifecycle."""

from __future__ import annotations

from sys import platform as _platform
from typing import Any

import ray
from ray import serve

from tributo._common.reporting.session import (
    reporting_operation,
    reserve_serve_app,
    serve_runtime_env,
)
from tributo._common.serve_utils import delete_serve_app, get_serve_app_status
from tributo.util.annotations import PublicAPI

DEFAULT_APP_NAME = "tributo-llm"


@PublicAPI(stability="alpha")
@reporting_operation
def start_llm_serving(
    config: dict[str, Any],
    *,
    app_name: str = DEFAULT_APP_NAME,
    route_prefix: str = "/",
    ray_address: str | None = None,
) -> str:
    """Start a Ray Serve LLM OpenAI-compatible application.

    Install ``ray[llm]`` separately in the same Linux environment, matching
    the installed Ray version.

    Args:
        config: Ray LLMServingArgs as a dictionary. Model configurations must
            be inline objects rather than paths to configuration files.
        app_name: Ray Serve application name.
        route_prefix: Application HTTP route prefix.
        ray_address: Ray cluster address, or None for the default cluster.

    Returns:
        The deployed application name.
    """
    models = config.get("llm_configs")
    if not isinstance(models, list) or any(
        not isinstance(item, dict) for item in models
    ):
        raise ValueError("llm_configs must be a list of inline configuration objects")
    if _platform != "linux":
        raise RuntimeError("Ray Serve LLM requires a Linux environment")

    try:
        from ray.serve.llm import build_openai_app
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Ray Serve LLM requires 'ray[llm]' matching the installed Ray version"
        ) from exc

    try:
        application = build_openai_app(config)
    except Exception:
        raise ValueError(
            "Unable to build the Ray Serve LLM application; "
            "check the configuration and dependencies"
        ) from None
    # Check the reporting session's serving lifetime before starting the app.
    serve_runtime_env(None, app_name)
    if not ray.is_initialized():
        ray.init(address=ray_address, ignore_reinit_error=True)
    serve.start(http_options={"host": "0.0.0.0", "port": 8000})
    if app_name in serve.status().applications:
        raise ValueError(f"Ray Serve application '{app_name}' already exists")
    reserve_serve_app(app_name)
    try:
        serve.run(application, name=app_name, route_prefix=route_prefix)
    except Exception:
        raise RuntimeError(
            "LLM deployment failed; inspect the Ray Serve status and stop "
            "the failed application if it is yours before retrying"
        ) from None
    return app_name


@PublicAPI(stability="alpha")
def stop_llm_serving(
    app_name: str = DEFAULT_APP_NAME, *, ray_address: str | None = None
) -> bool:
    """Stop a Ray Serve LLM application."""
    return delete_serve_app(app_name, ray_address=ray_address)


@PublicAPI(stability="alpha")
def get_llm_serving_status(
    app_name: str = DEFAULT_APP_NAME, *, ray_address: str | None = None
) -> dict[str, Any]:
    """Get application status; running means Ray reports RUNNING.

    The route can be unavailable when Ray does not expose it in its status.
    """
    status = get_serve_app_status(app_name, ray_address=ray_address)
    status["running"] = status["status"] == "RUNNING"
    return status
