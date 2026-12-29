import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
import ray
from click.testing import CliRunner
from tributo_server.app import create_app

from tributo.cli import main
from tributo.training.catalog import get_algorithm_catalog

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app("test-token")),
        base_url="http://localhost",
        headers={"Authorization": "Bearer test-token"},
    ) as client:
        yield client


@pytest.mark.parametrize(
    ("method", "route"),
    [
        ("GET", "/api/capabilities"),
        ("GET", "/api/algorithms"),
        ("GET", "/api/algorithms/xgboost"),
        ("POST", "/api/algorithms/xgboost/validate"),
    ],
)
async def test_catalog_routes_require_local_authentication(
    method: str, route: str
) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app("test-token")),
        base_url="http://localhost",
    ) as client:
        for headers in ({}, {"Authorization": "Bearer invalid"}):
            response = await client.request(method, route, headers=headers, json={})
            assert response.status_code == 401


async def test_catalog_and_studio_share_the_local_origin(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<h1>Studio</h1>")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/app.js").write_text("export {};")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app("test-token", tmp_path)),
        base_url="http://127.0.0.1",
    ) as client:
        for path in (
            "/",
            "/overview",
            "/algorithms?algorithm=xgboost",
            "/data?tab=Datasets",
            "/train?run=a&tab=Logs",
            "/train/new?algorithm=xgboost",
            "/models?model=v1",
            "/inference?run=b",
            "/inference/new?model=v1",
        ):
            response = await client.get(path)
            assert response.status_code == 200
            assert response.text == "<h1>Studio</h1>"
            assert response.headers["content-type"].startswith("text/html")
        assert (await client.head("/train/new")).status_code == 200
        assert (await client.post("/data")).status_code == 405
        assert (await client.get("/assets/app.js")).text == "export {};"
        for path in ("/api/missing", "/assets/missing.js", "/train/missing", "/other"):
            assert (await client.get(path)).status_code == 404
        assert (await client.get("/api/session")).json() == {"local_preview": False}
        assert (await client.get("/api/algorithms")).status_code == 401
        assert (
            await client.get("/", headers={"Host": "example.org"})
        ).status_code == 400


async def test_local_preview_accepts_only_loopback_and_same_origin() -> None:
    app = create_app("", local_preview=True)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 9000)),
        base_url="http://127.0.0.1:8080",
    ) as client:
        assert (await client.get("/api/session")).json() == {"local_preview": True}
        assert (await client.get("/api/capabilities")).status_code == 200
        assert (
            await client.get(
                "/api/algorithms",
                headers={
                    "Origin": "http://127.0.0.1:8080",
                    "Sec-Fetch-Site": "same-origin",
                },
            )
        ).status_code == 200
        for headers in (
            {"Origin": "http://127.0.0.1:9000"},
            {"Origin": "null"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            assert (
                await client.get("/api/capabilities", headers=headers)
            ).status_code == 403
        assert (
            await client.post(
                "/api/algorithms/xgboost/validate",
                json={},
                headers={"Origin": "http://127.0.0.1:9000"},
            )
        ).status_code == 403

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("192.0.2.10", 9000)),
        base_url="http://127.0.0.1:8080",
    ) as client:
        assert (await client.get("/api/session")).status_code == 403
        assert (await client.get("/api/capabilities")).status_code == 403


def test_token_is_required_unless_local_preview_is_explicit() -> None:
    with pytest.raises(ValueError, match="TRIBUTO_STUDIO_TOKEN"):
        create_app("")


async def test_forwarded_studio_requires_token_and_same_origin(tmp_path: Path) -> None:
    app = create_app("test-token", local_dir=tmp_path)
    origin = "http://localhost:18080"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("192.0.2.10", 9000)),
        base_url=origin,
    ) as client:
        assert (await client.get("/api/session")).json() == {"local_preview": False}
        for headers in (
            {},
            {"X-Forwarded-For": "127.0.0.1"},
            {"Authorization": "Bearer wrong"},
        ):
            assert (
                await client.get("/api/examples", headers=headers)
            ).status_code == 401
        client.headers["Authorization"] = "Bearer test-token"
        response = await client.get("/api/capabilities", headers={"Origin": origin})
        assert response.json()["local_examples"] is True
        assert (
            await client.get("/", headers={"Host": "example.org"})
        ).status_code == 400
        for headers in (
            {"Origin": "http://localhost:8080"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            response = await client.post(
                "/api/examples/logistic_regression", headers=headers
            )
            assert response.status_code == 403
        assert not (tmp_path / "examples").exists()


async def test_catalog_projects_sdk_facts_without_a_running_cluster(
    client: httpx.AsyncClient,
) -> None:
    records = {record.name: record for record in get_algorithm_catalog().list_records()}
    listing = (await client.get("/api/algorithms")).json()
    assert {entry["name"] for entry in listing} == set(records)
    xgboost = (await client.get("/api/algorithms/xgboost")).json()
    assert xgboost["stability"] == records["xgboost"].stability
    assert xgboost["implementations"] == list(records["xgboost"].implementation_ids)
    assert xgboost["input_roles"] == [
        {"name": "train", "required": True},
        {"name": "validation", "required": False},
    ]
    assert xgboost["form_schema"]["properties"]["training"]["properties"]["num_rounds"]
    assert (await client.get("/api/algorithms/unknown")).status_code == 404
    assert (await client.get("/api/capabilities")).json() == {
        "catalog": True,
        "config_validation": True,
        "preferences_storage": "browser",
        "submit": False,
        "runtime": "unchecked",
    }
    assert not ray.is_initialized()


@pytest.mark.parametrize(
    ("name", "default"),
    [("linear_regression", 200), ("logistic_regression", 200), ("kmeans", 100)],
)
async def test_iteration_limit_form_and_cli(
    client: httpx.AsyncClient, tmp_path: Path, name: str, default: int
) -> None:
    endpoint = f"/api/algorithms/{name}"
    detail = (await client.get(endpoint)).raise_for_status().json()
    field = detail["form_schema"]["properties"]["max_iter"]
    assert field["type"] == "integer" and field["minimum"] == 1
    assert detail["example"]["max_iter"] == default
    path = tmp_path / "config.json"
    for limit, valid in [(default + 1, True), (0, False)]:
        config = {**detail["example"], "max_iter": limit}
        result = (await client.post(f"{endpoint}/validate", json=config)).json()
        assert result["valid"] is valid
        path.write_text(json.dumps(config))
        cli = CliRunner().invoke(
            main, ["algo", "validate", "--algo", name, "--config", str(path)]
        )
        assert cli.exit_code == (0 if valid else 1), cli.output


@pytest.mark.parametrize("name", ["dnn", "pu"])
async def test_torch_fit_input_roles_and_form(
    client: httpx.AsyncClient, name: str
) -> None:
    detail = (await client.get(f"/api/algorithms/{name}")).raise_for_status().json()
    assert {role["name"]: role["required"] for role in detail["input_roles"]} == {
        "train": True,
        "val": False,
        "test": False,
    }
    assert "hidden_units" in detail["form_schema"]["properties"]["model"]["properties"]


@pytest.mark.parametrize(
    ("rounds", "expected"), [(2, True), (0, False)], ids=["valid", "invalid-rounds"]
)
async def test_real_xgboost_contract_agrees_with_cli(
    client: httpx.AsyncClient,
    tmp_path: Path,
    rounds: int,
    expected: bool,
) -> None:
    config = (await client.get("/api/algorithms/xgboost")).json()["example"]
    config["training"]["num_rounds"] = rounds
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    response = await client.post("/api/algorithms/xgboost/validate", json=config)
    assert response.status_code == 200
    result = response.json()
    assert result["valid"] is expected
    assert [issue["path"] for issue in result["issues"]] == (
        [] if expected else [["training", "num_rounds"]]
    )
    cli = CliRunner().invoke(
        main, ["algo", "validate", "--algo", "xgboost", "--config", str(path)]
    )
    assert cli.exit_code == (0 if expected else 1), cli.output
    assert not ray.is_initialized()


async def test_validation_errors_keep_configuration_values_out_of_responses(
    client: httpx.AsyncClient,
) -> None:
    endpoint = "/api/algorithms/xgboost/validate"
    malformed = await client.post(endpoint, json=["private-value"])
    assert malformed.status_code == 422
    assert "private-value" not in malformed.text
    rejected = (await client.post(endpoint, json={"private-value": True})).json()
    assert rejected["valid"] is False
    assert rejected["issues"] == [
        {"path": [], "message": "The SDK rejected this configuration."}
    ]
