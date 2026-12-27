from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from tributo_server.app import create_app
from tributo_server.bindings import validate_binding
from tributo_server.platform_api import RuntimeCheck, capacity
from tributo_server.platform_probe import ProbeEvidence
from tributo_server.tributo_platform_worker.__main__ import source_target
from tributo_server.tributo_platform_worker.contracts import (
    BindingInput,
    DatasetInput,
    DatasetRevision,
    Deployment,
    PlatformError,
    SourceRevision,
    credentials,
)


@pytest.mark.asyncio
async def test_platform_configuration_requires_authentication():
    deployment = Deployment(project="example", sources={})
    # A failed authenticated request would use this service only for persistence.
    app = create_app("unit-test-token", store=object(), deployment=deployment)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        assert (await client.get("/api/platform/targets")).status_code == 401
        client.headers["Authorization"] = "Bearer unit-test-token"
        response = await client.get("/api/platform/targets")
        assert response.json() == {"sources": [], "clusters": []}


@pytest.fixture
def revision():
    return DatasetRevision(
        id=uuid4(),
        revision=uuid4(),
        name="Training",
        source_revision=uuid4(),
        table="training",
        columns=("row_id", "feature", "treatment", "label"),
        schema_columns=tuple(
            {"name": item, "type": "Int64"}
            for item in ("row_id", "feature", "treatment", "label")
        ),
    )


def test_platform_reuses_expected_xgboost_binding_and_early_stopping(revision):
    from tributo_server.xgboost import XGBOOST_FORM

    config = XGBOOST_FORM["examples"][0]
    config = {**config, "data": {"label_col": "label", "feature_columns": ["feature"]}}
    payload = {"revision": revision.revision, "features": ["feature"], "label": "label"}
    request = BindingInput(
        workflow="xgboost", roles={"train": payload}, configuration=config
    )
    assert (
        validate_binding(request, {"train": revision})["bindings"][0]["label_name"]
        == "label"
    )
    stopping = {"early_stopping_rounds": 1, "num_rounds": 3, "maximize": False}
    config = {
        **config,
        "training": stopping,
        "model": {**config["model"], "eval_metric": "logloss"},
    }
    request = BindingInput(
        workflow="xgboost", roles={"train": payload}, configuration=config
    )
    with pytest.raises(PlatformError, match="early stopping requires"):
        validate_binding(request, {"train": revision})
    request = BindingInput(
        workflow="xgboost",
        roles={"train": payload, "validation": payload},
        configuration=config,
    )
    assert (
        len(
            validate_binding(request, {"train": revision, "validation": revision})[
                "bindings"
            ]
        )
        == 2
    )


def test_xlearner_and_prediction_mappings_share_dataset_without_mutation(revision):
    original = revision.model_dump()
    payload = {
        "revision": revision.revision,
        "features": ["feature"],
        "label": "label",
        "identity": "row_id",
        "treatment": "treatment",
    }
    request = BindingInput(workflow="x_learner", roles={"train": payload})
    assert validate_binding(request, {"train": revision})["bindings"][0][
        "feature_names"
    ] == ["feature", "row_id", "treatment"]
    payload.update(label=None, treatment=None)
    request = BindingInput(workflow="prediction", roles={"test": payload})
    assert validate_binding(request, {"test": revision})["primary_role"] == "test"
    assert revision.model_dump() == original


def test_deployment_does_not_rebind_a_pinned_target_or_credential(monkeypatch):
    config = {
        "dialect": "doris",
        "host": "doris",
        "port": 9030,
        "database": "ml",
        "metadata_ref": "metadata_one",
        "worker_ref": "worker_one",
    }
    deployment = Deployment(project="example", sources={"first": config})
    source = SourceRevision(
        id=uuid4(),
        revision=uuid4(),
        name="First",
        target="first",
        target_config=config,
    )
    assert source_target(deployment, source).database == "ml"
    changed = Deployment(
        project="example", sources={"first": {**config, "database": "different"}}
    )
    with pytest.raises(PlatformError, match="no longer authorized"):
        source_target(changed, source)
    monkeypatch.setenv("TRIBUTO_DORIS_PASSWORD", "ignored-test-value")
    monkeypatch.delenv("TRIBUTO_PLATFORM_CREDENTIAL_worker_one", raising=False)
    with pytest.raises(PlatformError, match="credential reference is unavailable"):
        credentials(source.target_config.worker_ref)


def test_dataset_rejects_filters_on_unselected_columns():
    with pytest.raises(ValueError, match="structured filters on selected columns"):
        DatasetInput(
            name="Dataset",
            source_revision=uuid4(),
            table="training",
            columns=("feature",),
            filters={"steps": [{"type": "filter_eq", "column": "hidden", "value": 1}]},
        )


def test_worker_capacity_counts_per_node_without_reporting_total_as_free():
    from datetime import UTC, datetime

    body = RuntimeCheck(dataset_revision=uuid4(), workers=2, cpus_per_worker=2)
    evidence = ProbeEvidence(
        observed_at=datetime.now(UTC), worker_cpus=(3, 1), reason="Test"
    )
    assert capacity(evidence, body) == "insufficient_capacity"
    assert (
        capacity(evidence.model_copy(update={"worker_cpus": (2, 2)}), body)
        == "sufficient_capacity"
    )
    assert capacity(evidence.model_copy(update={"worker_cpus": ()}), body) == "unknown"


@pytest.mark.parametrize("failure", ["timeout", "submit", "status", "stop", "logs"])
def test_probe_cleanup_applies_only_to_a_potentially_running_job(
    monkeypatch, revision, failure
):
    import json

    from tributo_server import platform_probe
    from tributo_server.tributo_platform_worker.__main__ import ProbeRequest

    submitted = []
    stopped = []

    class Client:
        def __init__(self, dashboard):
            assert dashboard == "http://ray-head:8265"

        def submit_job(self, **job):
            submitted.append(job)
            if failure == "submit":
                raise TimeoutError

        def get_job_status(self, job_id):
            assert job_id == submitted[0]["submission_id"]
            if failure == "status":
                raise TimeoutError
            return SimpleNamespace(is_terminal=lambda: True, value="SUCCEEDED")

        def get_job_logs(self, job_id):
            assert job_id == submitted[0]["submission_id"]
            raise TimeoutError

        def stop_job(self, job_id):
            stopped.append(job_id)
            if failure == "stop":
                raise TimeoutError

    clock = iter((1, 32) if failure in {"timeout", "stop"} else (1, 2))
    monkeypatch.setattr(platform_probe, "ProbeClient", Client)
    monkeypatch.setattr(
        platform_probe, "time", SimpleNamespace(monotonic=lambda: next(clock))
    )
    config = {
        "dialect": "doris",
        "host": "doris",
        "port": 9030,
        "database": "ml",
        "metadata_ref": "metadata_one",
        "worker_ref": "worker_one",
    }
    source = SourceRevision(
        id=uuid4(),
        revision=revision.source_revision,
        name="Example",
        target="first",
        target_config=config,
    )
    request = ProbeRequest(
        project="example",
        instance="ray",
        environment="cpu",
        source=source,
        dataset=DatasetInput.model_validate(
            revision.model_dump(include=set(DatasetInput.model_fields))
        ),
    )
    evidence = platform_probe.probe("http://ray-head:8265", request)
    assert evidence.reason == (
        "Runtime probe timed out."
        if failure in {"timeout", "stop"}
        else "Runtime evidence is unavailable."
    )
    assert not evidence.read
    assert stopped == ([] if failure == "logs" else [submitted[0]["submission_id"]])
    assert submitted[0]["entrypoint"] == "python -m tributo_platform_worker"
    envelope = submitted[0]["runtime_env"]["env_vars"]["TRIBUTO_PLATFORM_PROBE_REQUEST"]
    assert json.loads(envelope)["source"]["target_config"]["worker_ref"] == "worker_one"
    assert "password" not in envelope


@pytest.mark.parametrize("supported", [True, False], ids=["mixed", "unsupported"])
def test_discovery_ignores_unsupported_column_names(monkeypatch, supported):
    from tributo_server import source_metadata
    from tributo_server.tributo_platform_worker.contracts import SourceTarget

    target = SourceTarget(
        dialect="clickhouse",
        host="clickhouse",
        port=8123,
        database="ml",
        metadata_ref="metadata_one",
        worker_ref="worker_one",
    )
    rows = [("display name", "String"), ("unit-price", "Int64")]
    if supported:
        rows.insert(1, ("row_id", "Int64"))
        rows.append(("signal", "Float64"))
    monkeypatch.setattr(source_metadata, "_query", lambda *args: rows)

    if not supported:
        with pytest.raises(PlatformError, match="no supported column names") as exc:
            source_metadata.list_columns(target, "events")
        assert exc.value.status == 422
        return

    assert [
        (column.name, column.type)
        for column in source_metadata.list_columns(target, "events")
    ] == [
        ("row_id", "Int64"),
        ("signal", "Float64"),
    ]


@pytest.mark.parametrize("kind", ["LARGEINT", "Decimal(18, 2)", "Nullable(UInt128)"])
def test_binding_rejects_connector_types_outside_xgboost_arrow_contract(revision, kind):
    columns = tuple(
        column.model_copy(update={"type": kind}) if column.name == "feature" else column
        for column in revision.schema_columns
    )
    request = BindingInput(
        workflow="xgboost",
        roles={
            "train": {
                "revision": revision.revision,
                "features": ["feature"],
                "label": "label",
            }
        },
    )
    with pytest.raises(PlatformError, match="train column feature must be numeric"):
        validate_binding(
            request, {"train": revision.model_copy(update={"schema_columns": columns})}
        )


@pytest.mark.parametrize(
    "worker_versions, expected",
    [
        (
            {"node-a": {"python": "3.12.12"}, "node-b": {"python": "3.12.12"}},
            "verified",
        ),
        ({"node-a": {"python": "3.12.12"}, "node-b": None}, "missing_or_incompatible"),
        (
            {"node-a": {"python": "3.12.12"}, "node-b": {"python": "3.13.18"}},
            "missing_or_incompatible",
        ),
    ],
)
def test_algorithm_check_compares_each_eligible_worker(
    monkeypatch, worker_versions, expected
):
    import ray
    from tributo_server.tributo_platform_worker import __main__ as worker

    checked = []
    node_ids = ("a" * 56, "b" * 56)
    expected_by_node = dict(zip(node_ids, worker_versions.values(), strict=True))

    class Check:
        def options(self, *, scheduling_strategy):
            assert not scheduling_strategy.soft
            return SimpleNamespace(remote=lambda algorithm: scheduling_strategy.node_id)

    def collect(refs, *, timeout):
        assert timeout > 0
        checked.extend(refs)
        return [expected_by_node[node_id] for node_id in refs]

    monkeypatch.setattr(
        worker, "_algorithm_environment", lambda algorithm: {"python": "3.12.12"}
    )
    monkeypatch.setattr(ray, "remote", lambda **kwargs: lambda function: Check())
    monkeypatch.setattr(ray, "get", collect)
    assert worker._worker_algorithm_dependency(node_ids) == expected
    assert checked == list(node_ids)


@pytest.mark.parametrize(
    "removed, conflicting",
    [
        (None, False),
        (None, True),
        ("onnxmltools", False),
        ("scikit-learn", False),
    ],
)
def test_algorithm_check_reuses_full_sdk_worker_environment(
    monkeypatch, removed, conflicting
):
    from importlib import metadata

    from tributo_server.tributo_platform_worker import __main__ as worker

    from tributo.algorithms.builtin.xgboost.descriptor import XGBOOST_DESCRIPTOR

    environment = XGBOOST_DESCRIPTOR.registration.environment
    package_versions = {
        "tributo": next(
            item.split("==")[1]
            for item in environment.dependencies
            if item.startswith("tributo==")
        ),
        "onnxmltools": "1.13.0",
        "scikit-learn": "1.4.0",
        "xgboost": "2.1.0",
    }
    if removed is not None:
        del package_versions[removed]
    if conflicting:
        package_versions["xgboost-cpu"] = "2.1.0"

    def version(name):
        if name not in package_versions:
            raise metadata.PackageNotFoundError(name)
        return package_versions[name]

    monkeypatch.setattr(metadata, "version", version)
    if conflicting or removed is not None:
        assert worker._algorithm_environment("xgboost") is None
    else:
        assert worker._algorithm_environment("xgboost")["xgboost"] == "2.1.0"
