"""Local data and SDK contract checks. No Ray runtime or external network."""

from pathlib import Path

import httpx
import numpy as np
import pyarrow.parquet as pq
import pytest
from tributo_server import examples
from tributo_server.app import create_app
from tributo_server.bindings import validate_sdk_inputs
from tributo_server.tributo_platform_worker.contracts import PlatformError
from tributo_server.tributo_platform_worker.training import tuning_plan

from tributo.config import AlgorithmExecutionConfig, AlgorithmInputConfig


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
        assert cover == tmp_path / "examples/covertype-v1"
        assert (cover / "train.parquet").is_file()
        assert criteo == tmp_path / "examples/criteo-v1"
        assert not criteo.exists()
        assert (await client.post("/api/examples/x_learner")).status_code == 422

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
            response = await client.post(f"/api/examples/{name}?accept_license=true")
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
            assert "test" not in inputs
            assert len(data["grid"][1]) == 3
            if name == "pu":
                assert 0 < config["loss"]["class_prior"] < 1
            train = inputs["train"]
            assert train.label not in train.features
            sample = pq.read_schema(
                Path(train.ingestion.source.path).with_name("inference.parquet")
            )
            assert set(examples.features_for(name)) <= set(sample.names)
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
        assert not {"label", "positive", "treatment"} & set(parts[-1].column_names)
