"""Bridge Ray Train preparation reports to the Driver's calling thread."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import MappingProxyType
from typing import Any, cast

from ray.train.v2.api.callback import UserCallback
from ray.train.v2.api.config import RunConfig
from ray.train.v2.api.data_parallel_trainer import DataParallelTrainer
from ray.util.queue import Empty, Queue

from tributo.algorithms.api import AlgorithmConfigurationError, AlgorithmExecutionError

logger = logging.getLogger(__name__)


class _PreparedInputReport(UserCallback):
    """Send only preparation metadata across the controller process boundary."""

    def __init__(self, events: Queue) -> None:
        self._events = events
        self._sent = False

    def after_report(
        self, run_context: Any, metrics: list[dict[str, Any]], checkpoint: Any
    ) -> None:
        markers = [item.get("_tributo_input_preparation") for item in metrics]
        if self._sent or not any(
            isinstance(marker, Mapping) and marker.get("phase") == "prepared"
            for marker in markers
        ):
            return
        self._events.put((metrics, checkpoint is None))
        self._sent = True


class PreparedInputReporting:
    """Wait for a caller to accept prepared counts before workers begin fitting."""

    def __init__(
        self,
        callback: Callable[[Mapping[str, int], Mapping[str, int]], None],
        worker_count: int,
        roles: set[str],
    ) -> None:
        self._callback = callback
        self._worker_count = worker_count
        self._roles = roles
        self._events: Queue | None = None
        self.acknowledgements: Queue | None = None
        self._released = False
        self._delivered = False

    def start(self) -> None:
        self._events = Queue(maxsize=1, actor_options={"num_cpus": 0})
        self.acknowledgements = Queue(
            maxsize=self._worker_count, actor_options={"num_cpus": 0}
        )

    def attach(self, trainer: object) -> None:
        if not isinstance(trainer, DataParallelTrainer):
            raise AlgorithmConfigurationError(
                "on_input_prepared requires a Ray Train V2 trainer"
            )
        if self._events is None:
            raise RuntimeError("preparation reporting has not started")
        config = cast(RunConfig, trainer.run_config)
        callbacks = cast(list[UserCallback], config.callbacks)
        callbacks.append(_PreparedInputReport(self._events))

    def _accept(self, event: Any) -> None:
        metrics, checkpoint_absent = event
        if not checkpoint_absent or len(metrics) != self._worker_count:
            raise AlgorithmExecutionError("Incomplete input preparation report")
        rows: dict[str, int] | None = None
        sizes: dict[str, int] | None = None
        invocation: str | None = None
        for item in metrics:
            marker = item.get("_tributo_input_preparation")
            reported_rows = item.get("prepared_input_rows")
            reported_sizes = item.get("prepared_input_bytes")
            if (
                not isinstance(marker, Mapping)
                or marker.get("phase") != "prepared"
                or not isinstance(marker.get("invocation"), str)
                or not marker["invocation"]
                or not isinstance(reported_rows, Mapping)
                or not isinstance(reported_sizes, Mapping)
                or set(reported_rows) != self._roles
                or set(reported_sizes) != self._roles
                or any(
                    type(value) is not int or value < 0
                    for value in reported_rows.values()
                )
                or any(
                    type(value) is not int or value < 0
                    for value in reported_sizes.values()
                )
            ):
                raise AlgorithmExecutionError("Invalid input preparation report")
            current_rows = dict(reported_rows)
            current_sizes = dict(reported_sizes)
            if rows is not None and (
                current_rows != rows
                or current_sizes != sizes
                or marker["invocation"] != invocation
            ):
                raise AlgorithmExecutionError(
                    "Workers reported different prepared inputs"
                )
            rows = current_rows
            sizes = current_sizes
            invocation = marker["invocation"]
        assert rows is not None and sizes is not None
        self._callback(MappingProxyType(rows), MappingProxyType(sizes))
        self._delivered = True
        self._release(True)

    def _release(self, accepted: bool) -> None:
        if self._released or self.acknowledgements is None:
            return
        self._released = True
        for _ in range(self._worker_count):
            self.acknowledgements.put(accepted)

    def fit(self, fit: Callable[[], Any]) -> Any:
        if self._events is None:
            raise RuntimeError("preparation reporting has not started")
        context = copy_context()
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(context.run, fit)
            try:
                while not future.done() and not self._delivered:
                    try:
                        event = self._events.get(timeout=0.1)
                    except Empty:
                        continue
                    self._accept(event)
                result = future.result()
                if not self._delivered:
                    raise AlgorithmExecutionError(
                        "Trainer finished without reporting prepared input counts"
                    )
                return result
            except BaseException:
                self._release(False)
                try:
                    future.result()
                except BaseException:
                    pass
                raise

    def close(self) -> None:
        for channel in (self._events, self.acknowledgements):
            if channel is not None:
                try:
                    channel.shutdown(force=True)
                except Exception as exc:
                    logger.warning(
                        "Input preparation channel cleanup failed (%s)",
                        type(exc).__name__,
                    )
