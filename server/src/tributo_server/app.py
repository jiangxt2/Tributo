"""Serve Studio and its API on a local origin."""

import argparse
import hmac
import os
from pathlib import Path
from typing import Annotated, Any, get_args

import uvicorn
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles

from tributo.exceptions import JobConfigurationError
from tributo.training.catalog import AlgorithmCatalogRecord, get_algorithm_catalog

from . import catalog
from .platform_api import platform_routes
from .platform_store import PlatformStore, migrate, postgres_engine
from .tributo_platform_worker.contracts import (
    Deployment,
    Dialect,
    PlatformError,
    read_deployment,
)


def require_local_preview_request(request: Request) -> None:
    client = request.client
    if client is None or client.host not in {"127.0.0.1", "::1"}:
        raise HTTPException(403, "Local preview requires a loopback connection.")

    origin = request.headers.get("origin")
    own_origin = f"{request.url.scheme}://{request.url.netloc}"
    fetch_site = request.headers.get("sec-fetch-site")
    if (origin is not None and origin != own_origin) or fetch_site not in {
        None,
        "none",
        "same-origin",
    }:
        raise HTTPException(403, "Local preview requires a same-origin request.")


def create_app(
    access_token: str,
    studio_dist: Path | None = None,
    *,
    store: PlatformStore | None = None,
    deployment: Deployment | None = None,
    local_preview: bool = False,
) -> FastAPI:
    if not local_preview and (
        not access_token
        or not access_token.isascii()
        or any(char.isspace() for char in access_token)
    ):
        raise ValueError("Set TRIBUTO_STUDIO_TOKEN to a nonempty ASCII token.")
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
    preview_dependencies = (
        [Depends(require_local_preview_request)] if local_preview else []
    )
    api = APIRouter(
        prefix="/api",
        dependencies=preview_dependencies
        if local_preview
        else [Depends(require_token)],
    )

    @app.get("/api/session", dependencies=preview_dependencies)
    def session() -> dict[str, bool]:
        return {"local_preview": local_preview}

    @app.exception_handler(RequestValidationError)
    async def invalid_body(
        _request: Request, _error: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            {"detail": "Expected a JSON configuration object."}, status_code=422
        )

    @app.exception_handler(PlatformError)
    async def platform_error(_request: Request, error: PlatformError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=error.status)

    if store is not None and deployment is not None:
        api.include_router(platform_routes(store, deployment))

    def find_record(name: str) -> AlgorithmCatalogRecord:
        try:
            return get_algorithm_catalog().get_record(name)
        except JobConfigurationError as exc:
            raise HTTPException(404, "Algorithm not found.") from exc

    @api.get("/capabilities")
    def capabilities() -> dict[str, bool | str | tuple[str, ...]]:
        return {
            **(
                {"platform_metadata": True, "managed_source_types": get_args(Dialect)}
                if store is not None and deployment is not None
                else {}
            ),
            "catalog": True,
            "config_validation": True,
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
            catalog.summarize(record)
            for record in get_algorithm_catalog().list_records()
        ]

    @api.get("/algorithms/{name}")
    def algorithm(name: str) -> catalog.AlgorithmDetail:
        return catalog.describe(find_record(name))

    @api.post("/algorithms/{name}/validate")
    def validate(name: str, config: dict[str, Any]) -> catalog.ConfigValidation:
        find_record(name)
        registration = catalog.default_fit(name)
        if registration is None or registration.contract_bindings is None:
            raise HTTPException(
                409, "This algorithm has no executable FIT configuration contract."
            )
        return catalog.validate(registration, config)

    app.include_router(api)
    if studio_dist is not None:
        app.mount("/", StaticFiles(directory=studio_dist, html=True), name="studio")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Tributo Studio on loopback.")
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
    args = parser.parse_args()
    url = os.environ.get("TRIBUTO_PLATFORM_DATABASE_URL")
    if args.migrate:
        if not url:
            parser.error("Set TRIBUTO_PLATFORM_DATABASE_URL before running migrations.")
        try:
            migrate(postgres_engine(url))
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
            PlatformStore(postgres_engine(url), deployment.project)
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
        )
    except ValueError as exc:
        parser.error(str(exc))
    uvicorn.run(app, host="127.0.0.1", port=args.port, proxy_headers=False)
