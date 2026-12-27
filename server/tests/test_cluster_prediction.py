"""Opt-in policy for remote prediction targets."""

from uuid import uuid4

import pytest
from pydantic import ValidationError
from tributo_server.tributo_platform_worker.contracts import (
    ClusterTarget,
    Deployment,
    PredictionStorage,
)


def test_remote_storage_requires_explicit_opt_in(tmp_path):
    target = ClusterTarget(
        dashboard="http://head:8265", instance="prod", environment="cpu"
    )
    d = Deployment(
        project="team", sources={}, clusters={"cpu": target}, prediction_output=tmp_path
    )
    assert not d.can_predict(target)
    with pytest.raises(ValueError, match="authorized"):
        d.result_uri(target, uuid4())
    for root, profile in [(str(tmp_path), ""), ("s3://results/tenant", "storage")]:
        policy = PredictionStorage(
            root=root,
            read_roots=(str(tmp_path), "s3://models/team"),
            storage_profile=profile or None,
        )
        remote = target.model_copy(update={"prediction": policy})
        assert d.can_predict(remote)
        attempt = uuid4()
        assert d.result_uri(remote, attempt) == root + "/team/" + str(attempt)
        assert policy.permits("s3://models/team/bundle")
        assert policy.permits((tmp_path / "input.parquet").as_uri())
        assert not policy.permits("s3://models/team2/bundle")
        assert not policy.permits("s3://models/team/%2e%2e/private")
        assert not policy.permits(str(tmp_path / "../outside"))


@pytest.mark.parametrize(
    "root",
    [
        "relative/path",
        "s3://bucket/",
        "s3://test/p?token=denied",
        "s3://bucket/p/../q",
        "/",
    ],
)
def test_reject_unsafe_root(root):
    with pytest.raises(ValidationError):
        PredictionStorage(root=root, read_roots=("/safe",), storage_profile="profile")


def test_shared_root_does_not_follow_escape(tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    (root / "out").symlink_to(tmp_path)
    policy = PredictionStorage(root=str(root), read_roots=(str(root),))
    assert not policy.permits(str(root / "out/private.parquet"))
    target = ClusterTarget(
        dashboard="http://head:8265", instance="a", environment="b", prediction=policy
    )
    with pytest.raises(ValueError, match="redirected"):
        Deployment(project="out", sources={}).result_uri(target, uuid4())


def test_object_reader_verifies_content_and_conditional_put(monkeypatch):
    import hashlib
    from io import BytesIO

    from botocore.response import StreamingBody
    from tributo_server.tributo_platform_worker import result_storage as storage
    from tributo_server.tributo_platform_worker.prediction import Fragment

    objects = {}

    class Storage:
        def put_object(self, *, Bucket, Key, Body, IfNoneMatch):
            assert Bucket == "test" and IfNoneMatch == "*"
            objects[Key] = Body.read()

        def get_object(self, *, Bucket, Key):
            assert Bucket == "test"
            content = objects[Key]
            return {
                "ContentLength": len(content),
                "Body": StreamingBody(BytesIO(content), len(content)),
            }

        def close(self):
            pass

    monkeypatch.setattr(storage, "_client", lambda _: Storage())
    ref = storage.location("s3://test/attempt", "PROFILE")
    fragment = Fragment(
        name="a" * 32 + ".parquet", sha256=hashlib.sha256(b"rows").hexdigest()
    )
    storage.put(ref, fragment.name, BytesIO(b"rows"))
    storage.verify(ref, fragment)
    objects["attempt/" + fragment.name] = b"lost"
    with pytest.raises(ValueError, match="changed"):
        storage.verify(ref, fragment)
    with pytest.raises(ValueError, match="too large"):
        storage.metadata(ref, fragment.name, limit=3)


def test_confirmation_renews_and_fences_a_slow_scan(tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    import sqlalchemy as sa
    from tributo_server import training_controller as controller
    from tributo_server.platform_store import PlatformStore, database_engine, migrate
    from tributo_server.run_store import AttemptSpec, RunStore

    engine = database_engine("sqlite:///" + str(tmp_path / "runs.sqlite"))
    migrate(engine)
    try:
        store = RunStore(PlatformStore(engine, "p"), kind="prediction")
        start = datetime.now(UTC) + timedelta(seconds=1)
        seconds = 0
        monkeypatch.setattr(
            store,
            "_clock",
            lambda delay=timedelta(): sa.literal(
                start + timedelta(seconds=seconds) + delay
            ),
        )
        monkeypatch.setattr(
            controller, "time", SimpleNamespace(monotonic=lambda: seconds)
        )
        store.create(
            uuid4(),
            "slow",
            "a" * 64,
            {"kind": "prediction"},
            AttemptSpec(uuid4(), "job", {}),
        )
        claim = store.claim(controller._LEASE)
        assert store.mark_confirming(claim)
        check = controller._verification_guard(store, claim)
        for elapsed in (0, 61, 122, 183, 244):
            seconds = elapsed
            check()
            assert store.claim(controller._LEASE) is None
        seconds = 430
        successor = store.claim(controller._LEASE)
        assert successor["generation"] > claim["generation"]
        with pytest.raises(TimeoutError, match="lease"):
            check()
        assert not store.complete_check(claim, "succeeded")
        assert store.complete_check(successor, "succeeded")
    finally:
        engine.dispose()


def test_manifest_lookup_does_not_fetch_data(monkeypatch):
    import hashlib
    from types import SimpleNamespace

    from tributo_server.tributo_platform_worker import prediction as pred

    directory = pred.storage.location("s3://test/p/out", "profile")
    fragment = pred.Fragment(name="b" * 32 + ".parquet", sha256="a" * 64)
    raw = (
        pred.PredictionManifest(fragments=(fragment,), rows=2)
        .model_dump_json()
        .encode()
    )
    digest = hashlib.sha256(raw).hexdigest()
    sink = SimpleNamespace(
        uri=pred.storage.uri(directory), result_id=digest, rows_written=2
    )
    attempt = {
        "run_id": uuid4(),
        "attempt_id": uuid4(),
        "request_digest": "b" * 64,
        "submission_id": "job",
        "model_version": uuid4(),
    }
    receipt = SimpleNamespace(
        **attempt, status="succeeded", sink=sink, fragments_sha256=digest
    )

    def metadata(target, name):
        assert name == "fragments.json" and target == directory
        return raw

    monkeypatch.setattr(pred.storage, "metadata", metadata)
    monkeypatch.setattr(
        pred.storage, "reader", lambda *_: pytest.fail("unexpected data read")
    )
    job = SimpleNamespace(**attempt, output=directory)
    assert pred.PredictionExecution.result_manifest(job, receipt).rows == 2
