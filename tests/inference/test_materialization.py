"""Worker ownership and preparation ordering for temporary inference inputs."""

from __future__ import annotations

from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call, patch

import numpy as np
import pyarrow as pa
import pytest
from ray.exceptions import GetTimeoutError

from tests.inference.test_executor import (
    _BoundSink,
    _Factory,
    _Inputs,
    _plan,
    _Sink,
)
from tributo.data import (
    InputMaterialization,
    ProviderSourceConfig,
    RayReadTaskOptions,
    SqlSourceConfig,
)
from tributo.data.scan_plan import ScanKind
from tributo.inference.executor import RayMapBatchesExecutor, prepared_inference_plan
from tributo.inference.materialization import (
    PreparedInferenceWorkers,
    _CancellableShard,
    _PreparedPredictor,
)


class _Source:
    calls = 0

    def iter_batches(self, **kwargs: Any):
        self.calls += 1
        table = pa.table({"feature": np.arange(5, dtype=np.float32)})
        for offset in range(0, table.num_rows, kwargs["batch_size"]):
            yield table.slice(offset, kwargs["batch_size"])


@pytest.mark.parametrize("fail_prediction", [False, True])
def test_owner_predicts_from_its_prepared_shard_and_closes(
    tmp_path: Path, fail_prediction: bool
) -> None:
    events: list[str] = []

    class Predictor:
        def __init__(self, *args, **kwargs):
            events.append("loaded")

        def __call__(self, batch):
            events.append("predict")
            if fail_prediction:
                raise RuntimeError("kernel failed")
            return {"score": batch["feature"] * 2}

        def close(self):
            events.append("closed")

    plan = prepared_inference_plan(_plan())
    plan = plan.model_copy(
        update={
            "execution": plan.execution.model_copy(
                update={"materialization": InputMaterialization(path=str(tmp_path))}
            )
        }
    )
    source = _Source()
    owner = _PreparedPredictor(plan, _Factory(), {})
    with patch(
        "tributo.inference.materialization.ray.get_runtime_context",
        return_value=SimpleNamespace(is_canceled=lambda: False),
    ):
        rows, size_bytes, groups = owner.prepare(source, "attempt", 0)
    assert rows == 5 and size_bytes > 0 and groups == 1 and events == []
    assert len(list(tmp_path.glob("tributo-input-*/input.parquet"))) == 1
    with patch("tributo.inference.materialization.KernelBatchPredictor", Predictor):
        try:
            if fail_prediction:
                with pytest.raises(RuntimeError, match="kernel failed"):
                    owner.predict_group(0)
            else:
                result = owner.predict_group(0)
                np.testing.assert_array_equal(result["score"], np.arange(5) * 2)
            assert events[0] == "loaded"
            assert source.calls == 1
        finally:
            owner.close()
    assert events[-1] == "closed"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "prepare",
        "sink",
        "callback",
        "cleanup",
        "interrupt-prepare",
        "interrupt-callback",
        "interrupt-sink",
    ],
)
def test_executor_reports_count_before_prediction_and_cleans_on_all_paths(
    failure: str | None,
) -> None:
    events: list[str] = []
    plan = _plan()
    plan = plan.model_copy(
        update={
            "execution": plan.execution.model_copy(
                update={"materialization": InputMaterialization()}
            )
        }
    )
    inputs = _Inputs(object())

    class Workers:
        rows = 5
        size_bytes = 300

        def prepare(self, *args, source_read_cpus):
            events.append("prepare")
            if failure == "prepare":
                raise RuntimeError("prepare failed")
            if failure == "interrupt-prepare":
                raise KeyboardInterrupt("interrupted during preparation")

        def predictions(self):
            events.append("predict")
            return "prepared-predictions"

        def close(self):
            events.append("cleanup")
            return int(failure == "cleanup")

    class Sink(_Sink):
        def write(self, dataset, request, **kwargs):
            assert dataset == "prepared-predictions"
            events.append("write")
            if failure == "sink":
                raise RuntimeError("sink failed")
            if failure == "interrupt-sink":
                raise KeyboardInterrupt("interrupted during sink write")
            return super().write(dataset, request, **kwargs)

    def count(rows, size_bytes):
        assert (rows, size_bytes) == (5, 300)
        assert events == ["prepare"]
        events.append("count")
        if failure == "callback":
            raise RuntimeError("callback failed")
        if failure == "interrupt-callback":
            raise KeyboardInterrupt("interrupted during callback")

    executor = RayMapBatchesExecutor(
        inputs, kernel_factory=_Factory(), on_input_prepared=count
    )
    with patch("tributo.inference.materialization.PreparedInferenceWorkers", Workers):
        if failure and failure.startswith("interrupt-"):
            with pytest.raises(KeyboardInterrupt, match="interrupted during"):
                executor.execute_bound(plan, _BoundSink(Sink(), plan.result_sink))
            assert events.count("cleanup") == 1
            assert inputs.opened.cancel_calls == 1
            assert inputs.opened.close_calls == 0
            return
        result = executor.execute_bound(plan, _BoundSink(Sink(), plan.result_sink))
    assert events.count("cleanup") == 1
    if failure in {"prepare", "sink", "callback"}:
        assert result.status == "failed"
        assert inputs.opened.cancel_calls == 1
    else:
        assert events == ["prepare", "count", "predict", "write", "cleanup"]
        assert result.status == "succeeded" and result.input_rows == 5
        assert result.metrics == {
            "prepared_input_bytes": 300,
            "input_cleanup_failures": int(failure == "cleanup"),
        }
        assert inputs.opened.close_calls == 1


def test_preparation_rejects_reserving_all_cpus_before_opening_input() -> None:
    plan = prepared_inference_plan(_plan())
    workers = PreparedInferenceWorkers()
    with patch(
        "tributo.inference.materialization.ray.cluster_resources",
        return_value={"CPU": 4},
    ):
        with pytest.raises(ValueError, match="source reads"):
            workers.prepare(object(), plan, _Factory(), {})
    assert workers.actors == [] and workers.close() == 0


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            SqlSourceConfig(
                dialect="doris",
                host="doris",
                database="example",
                table="events",
                ray_remote_args=RayReadTaskOptions(num_cpus=2),
            ),
            id="typed-doris-source",
        ),
        pytest.param(
            ProviderSourceConfig(
                provider="tributo.doris",
                uri="doris://doris/example",
                options={"table": "events", "ray_remote_args": {"num_cpus": 2}},
            ),
            id="canonical-doris-source",
        ),
    ],
)
def test_inference_requires_a_node_that_fits_the_doris_read_task(
    source: SqlSourceConfig | ProviderSourceConfig,
) -> None:
    plan = _plan()
    descriptor = plan.input.descriptor.model_copy(
        update={
            "binding_id": "ray_doris.ray.doris",
            "provider_id": "tributo.doris",
            "connector_id": "doris",
            "scan_kind": ScanKind.SQL,
        }
    )
    request = plan.input.request.model_copy(
        update={"source": source, "binding_id": descriptor.binding_id}
    )
    plan = plan.model_copy(
        update={
            "input": plan.input.model_copy(
                update={"request": request, "descriptor": descriptor}
            ),
            "execution": plan.execution.model_copy(
                update={"concurrency": 2, "materialization": InputMaterialization()}
            ),
        }
    )
    dataset = Mock()
    actors = [Mock(), Mock()]
    worker = Mock()
    worker.options.return_value.remote.side_effect = actors
    nodes = [
        {"Alive": True, "NodeID": name, "Resources": {"CPU": 2}} for name in ("a", "b")
    ]

    with (
        patch(
            "tributo.inference.materialization.ray.cluster_resources",
            return_value={"CPU": 4},
        ),
        patch("tributo.inference.materialization.ray.nodes", return_value=nodes),
        patch("tributo.inference.materialization.ray.remote", return_value=worker),
        patch("tributo.inference.materialization.ray.get", return_value=["a", "b"]),
        patch("tributo.inference.materialization.ray.kill") as kill,
    ):
        result = RayMapBatchesExecutor(
            _Inputs(dataset), kernel_factory=_Factory()
        ).execute_bound(plan, _BoundSink(_Sink(), plan.result_sink))

    assert result.status == "failed" and result.failure is not None
    assert result.failure.error_type == "InsufficientReadCapacityError"
    dataset.streaming_split.assert_not_called()
    for actor in actors:
        actor.close.remote.assert_not_called()
        kill.assert_any_call(actor, no_restart=True)


@pytest.mark.parametrize(
    "actors_ready", [False, True], ids=["actor-start", "source-admission"]
)
def test_scheduling_timeout_releases_owners_before_source_reads(
    actors_ready: bool,
) -> None:
    plan = _plan()
    plan = plan.model_copy(
        update={
            "execution": plan.execution.model_copy(
                update={"concurrency": 2, "materialization": InputMaterialization()}
            )
        }
    )
    dataset = Mock()
    inputs = _Inputs(dataset)
    actors = [Mock(), Mock()]
    worker = Mock()
    worker.options.return_value.remote.side_effect = actors
    probe = Mock()
    probe_ref = probe.options.return_value.remote.return_value
    nodes = [{"Alive": True, "NodeID": "node", "Resources": {"CPU": 4}}]
    with (
        patch(
            "tributo.inference.materialization.ray.cluster_resources",
            return_value={"CPU": 4},
        ),
        patch("tributo.inference.materialization.ray.nodes", return_value=nodes),
        patch("tributo.inference.materialization.ray.remote", return_value=worker),
        patch(
            "tributo.inference.materialization.ray.get",
            side_effect=[["node", "node"], GetTimeoutError()]
            if actors_ready
            else [GetTimeoutError()],
        ) as get,
        patch("tributo.inference.materialization._probe_source_read_capacity", probe),
        patch("tributo.inference.materialization.ray.cancel") as cancel,
        patch("tributo.inference.materialization.ray.kill") as kill,
    ):
        executor = RayMapBatchesExecutor(inputs, kernel_factory=_Factory())
        result = executor.execute_bound(plan, _BoundSink(_Sink(), plan.result_sink))

    assert result.status == "failed" and result.failure is not None
    assert result.failure.error_type == "InsufficientReadCapacityError"
    expected_calls = [
        call([actor.node_id.remote.return_value for actor in actors], timeout=60)
    ]
    if actors_ready:
        probe.options.assert_called_once_with(num_cpus=1.0)
        expected_calls.append(call(probe_ref, timeout=30))
        cancel.assert_called_once_with(probe_ref, force=False, recursive=False)
    else:
        probe.options.assert_not_called()
        cancel.assert_not_called()
    assert get.call_args_list == expected_calls
    assert kill.call_count == len(actors)
    for actor in actors:
        kill.assert_any_call(actor, no_restart=True)
        actor.prepare.remote.assert_not_called()
        actor.close.remote.assert_not_called()
    dataset.streaming_split.assert_not_called()
    assert inputs.opened.cancel_calls == 1


def test_cancellation_does_not_wait_for_a_blocked_split_reader() -> None:
    blocked = Event()
    release = Event()
    cancelled = Event()

    class Source:
        def iter_batches(self, **kwargs):
            yield pa.table({"id": [1]})
            blocked.set()
            assert release.wait(5)

    batches = _CancellableShard(Source(), cancelled.is_set).iter_batches(batch_size=1)
    try:
        assert next(batches).num_rows == 1
        assert blocked.wait(2)
        cancelled.set()
        with pytest.raises(RuntimeError, match="preparation was cancelled"):
            next(batches)
    finally:
        release.set()
        batches.close()


@pytest.mark.parametrize(
    ("nodes", "actor_cpus", "actor_nodes", "match"),
    [
        pytest.param(
            [1, 1, 1, 1], 1.5, [], "do not fit", id="actor-does-not-fit-a-node"
        ),
        pytest.param(
            [2, 2], 0.75, ["a", "b", "a", "b"], "no node", id="fragmented-read-cpu"
        ),
    ],
)
def test_preparation_rejects_infeasible_node_layout_before_source_reads(
    nodes: list[float], actor_cpus: float, actor_nodes: list[str], match: str
) -> None:
    plan = prepared_inference_plan(_plan())
    plan = plan.model_copy(
        update={
            "execution": plan.execution.model_copy(
                update={
                    "concurrency": 2 if actor_cpus == 1.5 else 4,
                    "num_cpus_per_actor": actor_cpus,
                }
            )
        }
    )
    worker_nodes = [
        {"Alive": True, "NodeID": chr(97 + rank), "Resources": {"CPU": cpu}}
        for rank, cpu in enumerate(nodes)
    ]
    actor = SimpleNamespace(node_id=SimpleNamespace(remote=lambda: "unused"))
    factory = SimpleNamespace(
        options=lambda **kwargs: SimpleNamespace(remote=lambda *args: actor)
    )
    workers = PreparedInferenceWorkers()
    with (
        patch(
            "tributo.inference.materialization.ray.cluster_resources",
            return_value={"CPU": sum(nodes)},
        ),
        patch("tributo.inference.materialization.ray.nodes", return_value=worker_nodes),
        patch("tributo.inference.materialization.ray.remote", return_value=factory),
        patch("tributo.inference.materialization.ray.get", return_value=actor_nodes),
    ):
        with pytest.raises(ValueError, match=match):
            workers.prepare(object(), plan, _Factory(), {})
    assert workers.preparation_tasks is None


def test_cleanup_cancels_preparation_and_waits_for_owner_before_termination() -> None:
    events: list[str] = []
    actor = SimpleNamespace(
        close=SimpleNamespace(remote=lambda: events.append("close") or "close-ref")
    )
    workers = PreparedInferenceWorkers()
    workers.actors = [actor]
    workers.preparation_tasks = ["prepare-ref"]

    def cancel(task, *, force):
        assert task == "prepare-ref" and force is False
        events.append("cancel")

    def wait(tasks, *, num_returns, timeout):
        assert tasks == ["close-ref"] and num_returns == 1 and timeout == 30
        assert events == ["cancel", "close"]
        events.append("wait")
        return tasks, []

    def get(task, *, timeout):
        assert task == "close-ref"
        assert timeout == 0
        assert events == ["cancel", "close", "wait"]
        events.append("closed")

    def kill(target, *, no_restart):
        assert target is actor and no_restart
        assert events[-1] == "closed"
        events.append("kill")

    with (
        patch("tributo.inference.materialization.ray.cancel", cancel),
        patch("tributo.inference.materialization.ray.wait", wait),
        patch("tributo.inference.materialization.ray.get", get),
        patch("tributo.inference.materialization.ray.kill", kill),
    ):
        assert workers.close() == 0
    assert events == ["cancel", "close", "wait", "closed", "kill"]


def test_cleanup_times_out_pending_actors_with_one_deadline(
    caplog: pytest.LogCaptureFixture,
) -> None:
    actors = [Mock(), Mock(), Mock()]
    refs = ["ready", "slow", "stuck"]
    for actor, ref in zip(actors, refs, strict=True):
        actor.close.remote.return_value = ref
    workers = PreparedInferenceWorkers()
    workers.actors = actors.copy()
    workers.preparation_tasks = []

    with (
        patch(
            "tributo.inference.materialization.ray.wait",
            return_value=(["ready"], ["slow", "stuck"]),
        ) as wait,
        patch("tributo.inference.materialization.ray.get") as get,
        patch("tributo.inference.materialization.ray.kill") as kill,
    ):
        assert workers.close() == 2

    wait.assert_called_once_with(refs, num_returns=3, timeout=30)
    get.assert_called_once_with("ready", timeout=0)
    assert kill.call_count == 3
    for actor in actors:
        kill.assert_any_call(actor, no_restart=True)
    assert "timed out after 30 seconds for 2 worker(s)" in caplog.text
    assert workers.actors == []


def test_fractional_cpu_rounding_keeps_a_whole_reader_cpu_available() -> None:
    plan = prepared_inference_plan(_plan())
    plan = plan.model_copy(
        update={
            "execution": plan.execution.model_copy(
                update={"concurrency": 20, "num_cpus_per_actor": 0.05}
            )
        }
    )
    actor = SimpleNamespace(
        node_id=SimpleNamespace(remote=lambda: "node"),
        prepare=SimpleNamespace(remote=lambda *args: "prepare-ref"),
    )
    worker = SimpleNamespace(
        options=lambda **kwargs: SimpleNamespace(remote=lambda *args: actor)
    )
    source = SimpleNamespace(streaming_split=lambda *args, **kwargs: [object()] * 20)
    probe = Mock()
    with (
        patch(
            "tributo.inference.materialization.ray.cluster_resources",
            return_value={"CPU": 2},
        ),
        patch(
            "tributo.inference.materialization.ray.nodes",
            return_value=[{"Alive": True, "NodeID": "node", "Resources": {"CPU": 2}}],
        ),
        patch("tributo.inference.materialization.ray.remote", return_value=worker),
        patch("tributo.inference.materialization._probe_source_read_capacity", probe),
        patch(
            "tributo.inference.materialization.ray.get",
            side_effect=[["node"] * 20, None, [(1, 10, 1)] * 20],
        ) as get,
    ):
        workers = PreparedInferenceWorkers()
        workers.prepare(source, plan, _Factory(), {})
    assert workers.rows == 20 and workers.size_bytes == 200
    assert get.call_args == call(["prepare-ref"] * 20)


def test_prediction_is_generated_only_when_next_batch_is_requested(
    tmp_path: Path,
) -> None:
    calls: list[int] = []

    class Predictor:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, batch):
            calls.append(len(batch["feature"]))
            return batch

        def close(self):
            calls.append(-1)

    plan = prepared_inference_plan(_plan())
    plan = plan.model_copy(
        update={
            "execution": plan.execution.model_copy(
                update={
                    "batch_size": 2,
                    "materialization": InputMaterialization(path=str(tmp_path)),
                }
            )
        }
    )
    owner = _PreparedPredictor(plan, _Factory(), {})
    with patch(
        "tributo.inference.materialization.ray.get_runtime_context",
        return_value=SimpleNamespace(is_canceled=lambda: False),
    ):
        owner.prepare(_Source(), "attempt", 0)
    with patch("tributo.inference.materialization.KernelBatchPredictor", Predictor):
        try:
            assert len(owner.predict_group(0)["feature"]) == 2
            assert calls == [2]
            assert len(owner.predict_group(1)["feature"]) == 2
            assert calls == [2, 2]
        finally:
            owner.close()
    assert calls == [2, 2, -1]
    assert not list(tmp_path.iterdir())


def test_kernel_close_error_still_cleans_the_prepared_input(tmp_path: Path) -> None:
    class Predictor:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, batch):
            return batch

        def close(self):
            raise RuntimeError("kernel close failed")

    plan = prepared_inference_plan(_plan())
    plan = plan.model_copy(
        update={
            "execution": plan.execution.model_copy(
                update={"materialization": InputMaterialization(path=str(tmp_path))}
            )
        }
    )
    owner = _PreparedPredictor(plan, _Factory(), {})
    with patch(
        "tributo.inference.materialization.ray.get_runtime_context",
        return_value=SimpleNamespace(is_canceled=lambda: False),
    ):
        owner.prepare(_Source(), "attempt", 0)
    with patch("tributo.inference.materialization.KernelBatchPredictor", Predictor):
        assert owner.predict_group(0) is not None
        with pytest.raises(RuntimeError, match="kernel close failed"):
            owner.close()
    assert not list(tmp_path.iterdir())


def test_each_prediction_execution_replays_the_whole_prepared_shard(
    tmp_path: Path,
) -> None:
    class Predictor:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, batch):
            return batch

        def close(self):
            pass

    plan = prepared_inference_plan(_plan())
    plan = plan.model_copy(
        update={
            "execution": plan.execution.model_copy(
                update={
                    "batch_size": 2,
                    "materialization": InputMaterialization(path=str(tmp_path)),
                }
            )
        }
    )
    source = _Source()
    owner = _PreparedPredictor(plan, _Factory(), {})
    with patch(
        "tributo.inference.materialization.ray.get_runtime_context",
        return_value=SimpleNamespace(is_canceled=lambda: False),
    ):
        owner.prepare(source, "attempt", 0)
    with patch("tributo.inference.materialization.KernelBatchPredictor", Predictor):
        try:
            assert len(owner.predict_group(0)["feature"]) == 2
            rows = []
            assert owner.shard is not None
            for index in range(owner.shard.row_group_count()):
                batch = owner.predict_group(index)
                rows.extend(batch["feature"])
            np.testing.assert_array_equal(rows, np.arange(5))
            assert source.calls == 1
        finally:
            owner.close()
    assert not list(tmp_path.iterdir())
