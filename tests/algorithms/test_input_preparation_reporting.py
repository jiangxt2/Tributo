"""Driver-side acceptance is delivered before Ray Train workers can fit."""

from __future__ import annotations

import queue
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
from ray.util.queue import Empty

from tributo.algorithms.api import AlgorithmExecutionError
from tributo.algorithms.spi import InputExecutionContext
from tributo.integrations.algorithm_runtimes import input_preparation


class _Channel:
    def __init__(self, maxsize: int, actor_options: dict[str, int]) -> None:
        assert actor_options == {"num_cpus": 0}
        self.queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self.closed = False
        self.actor = SimpleNamespace(
            put_nowait_batch=SimpleNamespace(remote=self.put_batch)
        )

    def put(self, value: Any) -> None:
        self.queue.put(value)

    def put_batch(self, values: list[bool]) -> None:
        for value in values:
            self.put(value)

    def get(self, *, timeout: float | None = None) -> Any:
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty as exc:
            raise Empty from exc

    def shutdown(self, *, force: bool) -> None:
        assert force
        self.closed = True


def _metrics(rows: int = 7) -> list[dict[str, Any]]:
    return [
        {
            "_tributo_input_preparation": {
                "phase": "prepared",
                "invocation": "attempt",
            },
            "prepared_input_rows": {"train": rows},
            "prepared_input_bytes": {"train": 300},
        }
        for _ in range(2)
    ]


@pytest.mark.parametrize(
    "failure",
    [None, "callback", "cancel", "before-report", "different-counts", "missing-report"],
)
def test_prepared_callback_runs_in_calling_thread_and_releases_workers(
    monkeypatch: pytest.MonkeyPatch, failure: str | None
) -> None:
    channels: list[_Channel] = []

    def make_channel(**kwargs):
        channel = _Channel(**kwargs)
        channels.append(channel)
        return channel

    monkeypatch.setattr(input_preparation, "Queue", make_channel)
    expected_thread = threading.get_ident()
    context_value: ContextVar[str] = ContextVar("test_preparation_context")
    token = context_value.set("caller-context")
    events: list[str] = []

    def callback(rows, sizes):
        assert threading.get_ident() == expected_thread
        assert context_value.get() == "caller-context"
        assert dict(rows) == {"train": 7} and dict(sizes) == {"train": 300}
        events.append("callback")
        if failure == "cancel":
            raise KeyboardInterrupt("cancel before fit")
        if failure == "callback":
            raise ValueError("caller rejected prepared input")

    reporting = input_preparation.PreparedInputReporting(callback, 2, {"train"})
    reporting.start()

    class Trainer:
        def __init__(self):
            self.run_config = SimpleNamespace(callbacks=[])

        def fit(self):
            assert threading.get_ident() != expected_thread
            if failure == "before-report":
                raise RuntimeError("source failed before preparation")
            if failure == "missing-report":
                return "unexpected success"
            metrics = _metrics()
            if failure == "different-counts":
                metrics[1]["prepared_input_rows"] = {"train": 8}
            reporter = self.run_config.callbacks[0]
            reporter.after_report(None, [{"training_rounds": 1}] * 2, None)
            reporter.after_report(
                None, [{"_tributo_input_preparation": {"phase": "training"}}] * 2, None
            )
            reporter.after_report(None, metrics, None)
            assert reporting.acknowledgements is not None
            allowed = [reporting.acknowledgements.get(timeout=2) for _ in range(2)]
            if not all(allowed):
                events.append("workers-cleaned")
                raise AlgorithmExecutionError("input rejected")
            assert events == ["callback"]
            events.append("fit")
            return "trained"

    monkeypatch.setattr(input_preparation, "DataParallelTrainer", Trainer)
    trainer = Trainer()
    reporting.attach(trainer)
    executor = ThreadPoolExecutor(max_workers=1)
    run_fit = Mock()
    run_fit.options.return_value.remote.side_effect = executor.submit
    monkeypatch.setattr(input_preparation, "_run_fit", run_fit)
    monkeypatch.setattr(
        input_preparation.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_node_id=lambda: "a" * 56),
    )

    def wait_for_fit(refs, *, timeout, fetch_local):
        assert not fetch_local
        ready, pending = wait(refs, timeout=timeout)
        return list(ready), list(pending)

    def cancel_fit(ref, *, force, recursive):
        assert force and recursive
        if failure == "cancel" and not ref.done():
            events.append("fit-cancelled")
            channels[1].put_batch([False, False])

    monkeypatch.setattr(input_preparation.ray, "wait", wait_for_fit)
    monkeypatch.setattr(input_preparation.ray, "get", lambda ref: ref.result(timeout=3))
    monkeypatch.setattr(input_preparation.ray, "cancel", cancel_fit)
    try:
        if failure == "callback":
            with pytest.raises(ValueError, match="caller rejected"):
                reporting.fit(trainer.fit)
            assert events == ["callback", "workers-cleaned"]
        elif failure == "cancel":
            with pytest.raises(KeyboardInterrupt, match="cancel before fit"):
                reporting.fit(trainer.fit)
            assert events == ["callback", "fit-cancelled", "workers-cleaned"]
        elif failure == "before-report":
            with pytest.raises(RuntimeError, match="source failed"):
                reporting.fit(trainer.fit)
            assert not events
        elif failure == "different-counts":
            with pytest.raises(AlgorithmExecutionError, match="different"):
                reporting.fit(trainer.fit)
            assert events == ["workers-cleaned"]
        elif failure == "missing-report":
            with pytest.raises(AlgorithmExecutionError, match="without reporting"):
                reporting.fit(trainer.fit)
            assert not events
        else:
            assert reporting.fit(trainer.fit) == "trained"
            assert events == ["callback", "fit"]
    finally:
        executor.shutdown()
        reporting.close()
        context_value.reset(token)
    assert len(channels) == 2 and all(channel.closed for channel in channels)


def test_interrupt_before_report_cancels_pending_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    callback = Mock()
    reporting = input_preparation.PreparedInputReporting(callback, 2, {"train"})
    monkeypatch.setattr(input_preparation, "Queue", _Channel)
    reporting.start()
    assert reporting._events is not None
    assert reporting.acknowledgements is not None
    publish_ack = Mock()
    monkeypatch.setattr(
        reporting.acknowledgements.actor.put_nowait_batch, "remote", publish_ack
    )
    monkeypatch.setattr(reporting._events, "get", Mock(side_effect=KeyboardInterrupt))
    fit = Mock()
    run_fit = Mock()
    fit_ref = object()
    run_fit.options.return_value.remote.return_value = fit_ref
    monkeypatch.setattr(input_preparation, "_run_fit", run_fit)
    monkeypatch.setattr(
        input_preparation.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_node_id=lambda: "a" * 56),
    )
    wait_for_fit = Mock(side_effect=[([], [fit_ref]), ([fit_ref], [])])
    get = Mock(side_effect=AssertionError("interruption must not wait for fit"))
    cancel = Mock()
    monkeypatch.setattr(input_preparation.ray, "wait", wait_for_fit)
    monkeypatch.setattr(input_preparation.ray, "get", get)
    monkeypatch.setattr(input_preparation.ray, "cancel", cancel)

    try:
        with pytest.raises(KeyboardInterrupt):
            reporting.fit(fit)
    finally:
        reporting.close()

    cancel.assert_called_once_with(fit_ref, force=True, recursive=True)
    get.assert_not_called()
    publish_ack.assert_not_called()
    callback.assert_not_called()
    assert wait_for_fit.call_args.kwargs["timeout"] > 0


def test_input_observer_is_ephemeral_and_excluded_from_repr_and_equality() -> None:
    def callback(rows, sizes):
        pass

    context = InputExecutionContext({}, on_input_prepared=callback)
    assert context == InputExecutionContext({})
    assert "on_input_prepared" not in repr(context)
    assert context.on_input_prepared is callback
    with pytest.raises(TypeError, match="callable"):
        InputExecutionContext({}, on_input_prepared=cast(Any, object()))
