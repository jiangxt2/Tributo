"""Serve Studio and the authenticated catalog API on a local origin."""

import argparse
import hmac
import os
from pathlib import Path
from typing import Annotated, Any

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


def create_app(access_token: str, studio_dist: Path | None = None) -> FastAPI:
    if (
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
    api = APIRouter(prefix="/api", dependencies=[Depends(require_token)])

    @app.exception_handler(RequestValidationError)
    async def invalid_body(
        _request: Request, _error: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            {"detail": "Expected a JSON configuration object."}, status_code=422
        )

    def find_record(name: str) -> AlgorithmCatalogRecord:
        try:
            return get_algorithm_catalog().get_record(name)
        except JobConfigurationError as exc:
            raise HTTPException(404, "Algorithm not found.") from exc

    @api.get("/capabilities")
    def capabilities() -> dict[str, bool | str]:
        return {
            "catalog": True,
            "config_validation": True,
            "submit": False,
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
    parser.add_argument("--studio-dist", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    if not (args.studio_dist / "index.html").is_file():
        parser.error("Build Studio and pass its dist directory.")
    try:
        app = create_app(os.environ.get("TRIBUTO_STUDIO_TOKEN", ""), args.studio_dist)
    except ValueError as exc:
        parser.error(str(exc))
    uvicorn.run(app, host="127.0.0.1", port=args.port, proxy_headers=False)
