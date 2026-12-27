"""Serve Studio and its API on a local origin."""

import argparse
import hmac
import os
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, get_args
from uuid import NAMESPACE_URL, uuid4, uuid5

import uvicorn
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles

from tributo.exceptions import JobConfigurationError
from tributo.training.catalog import AlgorithmCatalogRecord, get_algorithm_catalog

from . import catalog
from .demo import seed_demo
from .platform_api import platform_routes
from .platform_store import PlatformStore, database_engine, migrate
from .tributo_platform_worker.contracts import (
    Deployment,
    Dialect,
    PlatformError,
    read_deployment,
)


def require_loopback(request: Request) -> None:
    client = request.client
    if client is None or client.host not in {"127.0.0.1", "::1"}:
        raise HTTPException(403, "Local preview requires a loopback connection.")


def require_same_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    own_origin = f"{request.url.scheme}://{request.url.netloc}"
    fetch_site = request.headers.get("sec-fetch-site")
    if (origin is not None and origin != own_origin) or fetch_site not in {
        None,
        "none",
        "same-origin",
    }:
        raise HTTPException(403, "Studio requires a same-origin request.")


def validate_access_token(access_token: str) -> None:
    if (
        not access_token
        or not access_token.isascii()
        or any(char.isspace() for char in access_token)
    ):
        raise ValueError("Set TRIBUTO_STUDIO_TOKEN to a nonempty ASCII token.")


def create_app(
    access_token: str,
    studio_dist: Path | None = None,
    *,
    store: PlatformStore | None = None,
    deployment: Deployment | None = None,
    local_preview: bool = False,
    demo_enabled: bool = False,
    start_runtime: Callable[[], None] | None = None,
    local_dir: Path | None = None,
) -> FastAPI:
    if not local_preview:
        validate_access_token(access_token)
    bearer = HTTPBearer(auto_error=False)

    def require_token(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> None:
        if credentials is None or not hmac.compare_digest(
            credentials.credentials.encode(), access_token.encode()
        ):
            raise HTTPException(
                401, "Authentication required.", {"WWW-Authenticate": "Bearer"}
            )

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    # Docker port forwarding changes the peer address. Only the native
    # loopback preview can omit authentication.
    local_workspace = local_dir is not None
    session_checks = []
    if local_preview:
        session_checks.append(Depends(require_loopback))
    if local_preview or local_workspace:
        session_checks.append(Depends(require_same_origin))
    api_checks = session_checks.copy()
    if not local_preview:
        api_checks.append(Depends(require_token))
    api = APIRouter(prefix="/api", dependencies=api_checks)

    @app.get("/api/session", dependencies=session_checks)
    def session() -> dict[str, bool]:
        return {"local_preview": local_preview}

    @app.exception_handler(RequestValidationError)
    async def invalid_body(
        _request: Request, _error: RequestValidationError
    ) -> JSONResponse:
        if _request.url.path.endswith(("/runs/validate", "/predictions/validate")):
            location = _error.errors()[0]["loc"]
            path = ".".join(str(key) for key in location if key != "body")
            return JSONResponse(
                {"detail": "Invalid parameter value.", "path": path}, status_code=422
            )
        return JSONResponse(
            {"detail": "Expected a JSON configuration object."}, status_code=422
        )

    @app.exception_handler(PlatformError)
    async def platform_error(_request: Request, error: PlatformError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=error.status)

    if store is not None and deployment is not None:
        api.include_router(
            platform_routes(
                store,
                deployment,
                demo_enabled=demo_enabled,
                manual_connections=local_preview or local_workspace,
                start_runtime=start_runtime,
            )
        )

    def find_record(name: str) -> AlgorithmCatalogRecord:
        try:
            return get_algorithm_catalog().get_record(name)
        except JobConfigurationError as exc:
            raise HTTPException(404, "Algorithm not found.") from exc

    @api.get("/capabilities")
    def capabilities() -> dict[str, bool | str | tuple[str, ...]]:
        return {
            **(
                {
                    "platform_metadata": True,
                    "managed_source_types": get_args(Dialect),
                    "task_monitoring": True,
                    "workspace_scope": uuid5(
                        NAMESPACE_URL, f"{store.project}:{local_dir or ''}"
                    ).hex,
                }
                if store is not None and deployment is not None
                else {}
            ),
            **({"demo_charts": True} if demo_enabled else {}),
            **({"local_examples": True} if local_workspace else {}),
            "catalog": True,
            "config_validation": True,
            **(
                {"model_serving": True}
                if deployment
                and store
                and any(
                    t.serving and t.supports_local_prediction
                    for t in deployment.clusters.values()
                )
                else {}
            ),
            "preferences_storage": "project"
            if store is not None and deployment is not None
            else "browser",
            "submit": store is not None
            and deployment is not None
            and bool(deployment.clusters),
            **(
                {"batch_prediction": True}
                if store is not None
                and deployment is not None
                and any(
                    target.supports_local_prediction
                    for target in deployment.clusters.values()
                )
                and deployment.prediction_output is not None
                else {}
            ),
            "runtime": "unchecked",
        }

    @api.get("/algorithms")
    def algorithms() -> list[catalog.AlgorithmSummary]:
        return [
            catalog.summarize(record, local=local_dir is not None)
            for record in get_algorithm_catalog().list_records()
        ]

    @api.get("/algorithms/{name}")
    def algorithm(name: str) -> catalog.AlgorithmDetail:
        detail = catalog.describe(find_record(name), local=local_dir is not None)
        if local_dir and detail.example:
            example = detail.model_copy(deep=True)
            output = uuid4().hex
            if "output" in example.example:
                example.example["output"]["bundle_uri"] = str(
                    local_dir / "models" / output
                )
            if "ray" in example.example:
                example.example["ray"]["storage_path"] = str(
                    local_dir / "checkpoints" / output
                )
            return example
        return detail

    @api.post("/algorithms/{name}/validate")
    def validate(name: str, config: dict[str, Any]) -> catalog.ConfigValidation:
        find_record(name)
        registration = catalog.default_fit(name)
        if registration is None or registration.contract_bindings is None:
            raise HTTPException(
                409, "This algorithm has no executable FIT configuration contract."
            )
        return catalog.validate(registration, config)

    if local_dir is not None:
        from .examples import example_routes

        api.include_router(example_routes(local_dir, algorithm))

    app.include_router(api)
    if studio_dist is not None:
        assets = StaticFiles(directory=studio_dist, html=True)

        async def studio_page(request: Request) -> Response:
            return await assets.get_response("index.html", request.scope)

        # Keep in sync with studio/src/workspaceState.tsx. Unknown paths stay 404s.
        for path in (
            "/overview",
            "/algorithms",
            "/data",
            "/train",
            "/train/new",
            "/models",
            "/inference",
            "/inference/new",
        ):
            app.add_api_route(path, studio_page, methods=["GET", "HEAD"])
        app.mount("/", assets, name="studio")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Tributo Server or a local Studio workspace."
    )
    parser.add_argument("--studio-dist", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--migrate", action="store_true")
    mode.add_argument("--controller", action="store_true")
    mode.add_argument(
        "--local-preview",
        action="store_true",
        help="Allow same-origin access on loopback without a token.",
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Seed or show the separate 30-day chart example.",
    )
    studio = parser.add_subparsers(dest="command").add_parser(
        "studio",
        help="Start a local Studio workspace with SQLite and on-demand Ray.",
        argument_default=argparse.SUPPRESS,
    )
    studio.add_argument(
        "--data-dir",
        type=Path,
        default=Path("~/.tributo/studio"),
        help="Workspace directory (default: ~/.tributo/studio).",
    )
    studio.add_argument("--port", type=int, help="Studio port (default: 8080).")
    studio.add_argument(
        "--container",
        action="store_true",
        default=False,
        help="Listen on all IPv4 interfaces with TRIBUTO_STUDIO_TOKEN required. "
        "Publish the port on host loopback only.",
    )
    studio.add_argument(
        "--demo", action="store_true", help="Include 30 days of sample charts."
    )
    studio.add_argument(
        "--no-browser",
        action="store_true",
        default=False,
        help="Print the URL without opening a browser.",
    )
    studio.add_argument("--studio-dist", type=Path, help="Use a local Studio build.")
    args = parser.parse_args()
    demo = args.demo or os.environ.get("TRIBUTO_STUDIO_DEMO") == "1"
    if args.command == "studio":
        if args.migrate or args.controller or args.local_preview:
            parser.error("Run studio separately from other Server modes.")
        if not 1 <= args.port <= 65535:
            studio.error("--port must be between 1 and 65535.")
        from .local import launch

        try:
            launch(
                args.data_dir.expanduser().resolve(),
                args.port,
                demo,
                not (args.no_browser or args.container),
                args.studio_dist,
                container=args.container,
            )
        except (ValueError, OSError) as exc:
            studio.error(str(exc))
        return

    url = os.environ.get("TRIBUTO_PLATFORM_DATABASE_URL")
    if args.migrate:
        if not url:
            parser.error("Set TRIBUTO_PLATFORM_DATABASE_URL before running migrations.")
        try:
            engine = database_engine(url)
            migrate(engine)
            if demo:
                seed_demo(engine)
        except Exception:
            parser.error(
                "Platform migration failed. Check the database connection and migration permissions."
            )
        return
    if not args.controller and (
        args.studio_dist is None or not (args.studio_dist / "index.html").is_file()
    ):
        parser.error("Build Studio and pass its dist directory.")
    try:
        settings = os.environ.get("TRIBUTO_PLATFORM_CONFIG")
        if bool(url) != bool(settings):
            raise ValueError("Set both platform database and deployment configuration.")
        deployment = read_deployment(settings) if settings else None
        store = (
            PlatformStore(database_engine(url), deployment.project)
            if url and deployment
            else None
        )
        if args.controller:
            if store is None or deployment is None:
                parser.error("Configure the platform database and training deployment.")
            from .run_store import RunStore
            from .training_controller import TrainingController

            TrainingController(RunStore(store), deployment).run()
            return
        app = create_app(
            os.environ.get("TRIBUTO_STUDIO_TOKEN", ""),
            args.studio_dist,
            store=store,
            deployment=deployment,
            local_preview=args.local_preview,
            demo_enabled=demo and store is not None,
        )
    except ValueError as exc:
        parser.error(str(exc))
    uvicorn.run(app, host="127.0.0.1", port=args.port, proxy_headers=False)
