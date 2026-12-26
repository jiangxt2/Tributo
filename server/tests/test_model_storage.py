"""Verify model publication and registration without training or starting Ray."""

import os
from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

import httpx
import numpy as np
import pytest
import sqlalchemy as sa
from tributo_server.app import create_app
from tributo_server.local import local_deployment
from tributo_server.model_api import (
    ModelRegistration,
    register_model,
    validate_model_destination,
)
from tributo_server.platform_store import PlatformStore, database_engine, migrate
from tributo_server.run_store import AttemptSpec, RunStore
from tributo_server.tributo_platform_worker.contracts import (
    PlatformError,
    RuntimeProfile,
)
from tributo_server.tributo_platform_worker.training import (
    TrainingExecution,
    TrainingReceipt,
)

from tributo.algorithms.builtin.classical.unsupervised_exporter import (
    export_kmeans_model,
)
from tributo.algorithms.builtin.classical.unsupervised_models import KMeansModel
from tributo.exporting.models import BundleRef


@pytest.mark.parametrize(
    ("uri", "profile"),
    [
        ("s3://user:secret@bucket/model", "test"),
        ("s3://bucket/path?query=x", "test"),
        ("s3://bucket/../models", None),
        ("s3://bucket/", None),
        ("https://example.com/models", None),
        ("/mnt/model", "unexpected"),
        ("s3://bucket/models", "bad/profile"),
    ],
)
def test_invalid_model_destination(uri, profile):
    with pytest.raises(PlatformError):
        validate_model_destination(uri, profile)


@pytest.mark.asyncio
async def test_storage_roundtrip(tmp_path):
    # A caller can explicitly opt in to persisting a small reference model on MinIO.
    remote = os.getenv("TRIBUTO_STUDIO_FIXTURE_S3")
    destination = remote or str(tmp_path / "models")
    profile_name = "MINIO" if remote else None
    validate_model_destination(destination, profile_name)
    output = {"bundle_uri": destination, "storage_profile": profile_name}
    run = uuid4()
    model = KMeansModel(
        np.array([[0.0, 0.0], [1.0, 1.0]]), ("aspect", "slope"), 1, "kmeans"
    )
    plan = SimpleNamespace(
        algorithm_config={"output": output},
        runtime=SimpleNamespace(distribution_digest=None),
        resolution=SimpleNamespace(algorithm="kmeans"),
    )
    exported = export_kmeans_model(model=model, plan=plan, run_id=str(run))
    outputs = exported.outputs
    bundle = BundleRef(
        canonical_uri=outputs["bundle_uri"],
        bundle_id=outputs["bundle_id"],
        manifest_sha256=outputs["manifest_sha256"],
    )
    assert bundle.canonical_uri.startswith(destination + "/")
    engine = database_engine(
        sa.URL.create("sqlite", database=str(tmp_path / "model.db"))
    )
    try:
        migrate(engine)
        platform = PlatformStore(engine, "local")
        deployment = local_deployment(tmp_path)
        target = deployment.clusters["local"]
        saved = platform.save(
            "profile",
            {
                "target": "local",
                "name": "CPU",
                "instance": target.instance,
                "environment": target.environment,
                "kind": "local",
            },
        )
        profile = RuntimeProfile.model_validate(saved)
        store = RunStore(platform)
        attempt = uuid4()
        common = {
            "run_id": run,
            "attempt_id": attempt,
            "submission_id": "fixture",
            "request_digest": "a" * 64,
        }
        execution = TrainingExecution(
            **common,
            project="local",
            algorithm="kmeans",
            config={"output": output},
            workers=1,
            cpus_per_worker=1,
            profile=profile,
            cluster_id="fixture",
        )
        store.create(
            run,
            "fixture",
            common["request_digest"],
            {},
            AttemptSpec(attempt, "fixture", execution.model_dump(mode="json")),
        )
        claim = store.claim(timedelta(minutes=1))
        receipt = TrainingReceipt(
            **common, status="succeeded", sdk_version="fixture", bundle=bundle
        )
        store.complete_check(
            claim, "succeeded", receipt=receipt.model_dump(mode="json")
        )
        registered = register_model(
            platform, ModelRegistration(run_id=run, attempt_id=attempt)
        )
        assert registered.get("storage_profile") == profile_name
        assert registered["batch_supported"]
        assert registered["task_type"] == "clustering"
        app = create_app("", local_preview=True, store=platform, deployment=deployment)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost"
        ) as client:
            row = (
                (await client.get("/api/platform/models/assets"))
                .raise_for_status()
                .json()["items"][0]
            )
            assert row["storage_profile"] == profile_name
            assert row["bundle"]["canonical_uri"] == bundle.canonical_uri
            check = await client.post(
                "/api/platform/predictions/validate",
                json={
                    "request_key": "validate",
                    "profile_revision": str(profile.revision),
                    "model_version": str(registered["id"]),
                    "input_path": str(tmp_path / "input.parquet"),
                    "input_binding": {
                        "tensors": [
                            {
                                "tensor_name": "float_input",
                                "columns": ["aspect", "slope"],
                            }
                        ]
                    },
                    "output_binding": {
                        "tensors": [
                            {"tensor_name": k, "column": k, "semantic": "tensor"}
                            for k in ("label", "distance")
                        ]
                    },
                },
            )
            assert check.status_code == 200, check.text
        print("Verified", bundle.canonical_uri)
    finally:
        engine.dispose()
