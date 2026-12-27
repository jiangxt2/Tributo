"""Local data and SDK contract checks. No Ray runtime or external network."""

from pathlib import Path

import httpx
import numpy as np
import pyarrow.parquet as pq
import pytest
from tributo_server import catalog, examples
from tributo_server.app import create_app
from tributo_server.bindings import validate_sdk_inputs
from tributo_server.local import local_workspace
from tributo_server.tributo_platform_worker.contracts import PlatformError
from tributo_server.tributo_platform_worker.training import Search, tuning_plan

from tributo.algorithms.api import EnvironmentSpec
from tributo.config import AlgorithmExecutionConfig, AlgorithmInputConfig


@pytest.mark.asyncio
async def test_authenticated_local_workspace_keeps_examples_and_connections(tmp_path):
    with local_workspace(tmp_path, demo=False) as (store, deployment, runtime):
        app = create_app(
            "test-token",
            store=store,
            deployment=deployment,
            start_runtime=runtime.start,
            local_dir=tmp_path,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("192.0.2.10", 9000)),
            base_url="http://localhost",
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            connections = await client.get("/api/platform/connections")
            assert connections.json()["manual"] is True
            example = await client.post("/api/examples/logistic_regression")
            assert example.json()["config"]["output"]["bundle_uri"].startswith(
                str(tmp_path / "models") + "/"
            )
            assert runtime.thread is None


@pytest.mark.asyncio
async def test_local_examples(tmp_path, monkeypatch):
    app = create_app("", local_preview=True, local_dir=tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        result = await client.get("/api/examples")
        assert result.status_code == 200
        assert [item["ready"] for item in result.json()] == [True, False]
        cover, criteo = [Path(item["location"]) for item in result.json()]
        assert cover == tmp_path / "examples/covertype-v2"
        assert result.json()[0]["algorithms"][0] == "logistic_regression"
        assert set(result.json()[0]["algorithms"]) == set(examples.GRIDS)
        assert len(examples.GRIDS) == 9
        assert (cover / "train.parquet").is_file()
        assert criteo == tmp_path / "examples/criteo-v1"
        assert not criteo.exists()
        assert (
            await client.post("/api/examples/x_learner?dataset=criteo")
        ).status_code == 422
        assert (
            await client.post("/api/examples/kmeans?dataset=criteo")
        ).status_code == 422

        def fixture():
            ids = np.arange(220000)
            return {
                "row_id": ids,
                **dict.fromkeys(examples.UPLIFT, ids % 17),
                "treatment": ids % 2,
                "visit": ids % 3 == 1,
            }

        monkeypatch.setattr(examples, "_uplift", fixture)
        for name in examples.GRIDS:
            response = await client.post(f"/api/examples/{name}")
            assert response.status_code == 200, response.text
            data = response.json()
            config = data["config"]
            inputs = {
                key: AlgorithmInputConfig.model_validate(item)
                for key, item in data["inputs"].items()
            }
            validate_sdk_inputs(name, inputs, config)
            examples.validate_example(tmp_path, name, inputs, config, True)
            sdk = AlgorithmExecutionConfig(
                algorithm=name,
                profile="cluster",
                worker_count=2 if name in {"dnn", "pu"} else 1,
                inputs=inputs,
                algorithm_config=config,
            )
            _, key, metric, mode = tuning_plan(sdk)
            assert key == data["grid"][0] and metric and mode in ("min", "max")
            if name in {"xgboost", "dnn", "pu"}:
                preset = "validation-logloss" if name == "xgboost" else "val_loss"
                assert (metric, mode) == (preset, "min")
                custom = Search(action="search", grid={key: data["grid"][1]})
                explicit = custom.model_copy(update={"metric": preset})
                assert tuning_plan(sdk, explicit)[2:] == (preset, "min")
                # Custom train-only inputs use the SDK's objective for the actual task.
                settings = dict(config)
                if name == "xgboost":
                    settings["model"] = {"objective": "reg:squarederror"}
                train_only = sdk.model_copy(
                    update={
                        "inputs": {"train": inputs["train"]},
                        "algorithm_config": settings,
                    }
                )
                expected = "train-rmse" if name == "xgboost" else "train_loss"
                assert tuning_plan(train_only, custom)[2:] == (expected, "min")
            assert "test" not in inputs
            assert len(data["grid"][1]) == 3
            if name == "pu":
                assert 0 < config["loss"]["class_prior"] < 1
            train = inputs["train"]
            assert Path(train.ingestion.source.path).parent == cover
            assert train.label not in train.features
            if name == "x_learner":
                assert train.label == config["data"]["outcome_col"] == "outcome"
                assert config["data"]["feature_columns"] == examples.features_for(name)
            sample = pq.read_schema(
                Path(train.ingestion.source.path).with_name("inference.parquet")
            )
            assert set(examples.features_for(name)) <= set(sample.names)
        assert not criteo.exists()
        extra = (
            (
                await client.post(
                    "/api/examples/x_learner?dataset=criteo&accept_license=true"
                )
            )
            .raise_for_status()
            .json()
        )
        mapped = {
            "train": AlgorithmInputConfig.model_validate(extra["inputs"]["train"])
        }
        assert mapped["train"].label == "label"
        assert extra["config"]["data"]["feature_columns"] == examples.UPLIFT
        validate_sdk_inputs("x_learner", mapped, extra["config"])
        examples.validate_example(tmp_path, "x_learner", mapped, extra["config"], True)
        with pytest.raises(PlatformError):
            examples.validate_example(tmp_path, "xgboost", {}, config, False)
    for directory in (tmp_path / "examples").iterdir():
        parts = [pq.read_table(directory / f"{key}.parquet") for key in examples.SPLITS]
        assert [len(p) for p in parts] == [100000, 20000, 100000]
        truth = pq.read_table(directory / "truth.parquet")
        assert "label" in truth.column_names
        assert truth["row_id"].equals(parts[-1]["row_id"])
        assert (
            len(np.unique(np.concatenate([p["row_id"].to_numpy() for p in parts])))
            == 220000
        )
        assert not {"label", "positive", "treatment", "outcome"} & set(
            parts[-1].column_names
        )
        if directory == cover:
            for field in ("outcome", "treatment"):
                assert set(np.unique(parts[0][field].to_numpy())) == {0, 1}
                assert set(np.unique(truth[field].to_numpy())) == {0, 1}


def test_local_dependency_status():
    env = EnvironmentSpec(environment_id="test.studio", dependencies=("numpy",))
    assert catalog._missing_dependencies(env) == []
    missing = EnvironmentSpec(
        environment_id="test.studio",
        dependencies=("numpy>=9999",),
        dependency_alternatives=(("missing-engine", "missing-engine-cpu"),),
    )
    assert catalog._missing_dependencies(missing) == [
        "numpy>=9999",
        "missing-engine / missing-engine-cpu",
    ]
