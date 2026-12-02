"""Ray actors that prepare and consume their own temporary input shards."""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from functools import partial
from queue import Empty, Full, Queue
from typing import Any
from uuid import uuid4

import numpy as np
import ray

from tributo.data.materialization import PreparedShard, prepare_shards
from tributo.inference.contracts import PreparedInferencePlan
from tributo.inference.kernel import KernelBatchPredictor, PredictionKernelFactory

logger = logging.getLogger(__name__)


class InsufficientReadCapacityError(ValueError):
    """Predictor actors leave too little CPU for a source read task."""


class _CancellableShard:
    """Keep blocking split reads away from the writer's cancellation checkpoints."""

    def __init__(self, iterator: Any, cancelled: Callable[[], bool]) -> None:
        self.iterator = iterator
        self.cancelled = cancelled

    def iter_batches(self, **kwargs: Any) -> Iterator[Any]:
        queue: Queue[tuple[Any, BaseException | None, bool]] = Queue(maxsize=1)
        stop = threading.Event()

        def send(item: tuple[Any, BaseException | None, bool]) -> bool:
            while not stop.is_set():
                try:
                    queue.put(item, timeout=0.1)
                    return True
                except Full:
                    continue
            return False

        def read() -> None:
            try:
                for batch in self.iterator.iter_batches(**kwargs):
                    if not send((batch, None, False)):
                        return
                send((None, None, True))
            except BaseException as exc:
                send((None, exc, True))

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        try:
            while True:
                if self.cancelled():
                    raise RuntimeError("Inference input preparation was cancelled")
                try:
                    batch, error, finished = queue.get(timeout=0.1)
                except Empty:
                    continue
                if self.cancelled():
                    raise RuntimeError("Inference input preparation was cancelled")
                if error is not None:
                    raise error
                if finished:
                    return
                yield batch
        finally:
            stop.set()


class _PreparedPredictor:
    def __init__(
        self,
        plan: PreparedInferencePlan,
        factory: PredictionKernelFactory,
        constructor_options: dict[str, Any],
    ) -> None:
        self.plan = plan
        self.factory = factory
        self.options = constructor_options
        self.stack = ExitStack()
        self.shard: PreparedShard | None = None
        self.predictor: KernelBatchPredictor | None = None
        self.closed = False

    def node_id(self) -> str:
        return str(ray.get_runtime_context().get_node_id())

    def prepare(
        self, iterator: Any, invocation: str, rank: int
    ) -> tuple[int, int, int]:
        if self.shard is not None:
            raise RuntimeError("Inference input is already prepared")
        storage = self.plan.execution.materialization
        assert storage is not None
        shards = self.stack.enter_context(
            prepare_shards(
                storage.path,
                invocation,
                rank,
                {
                    "input": _CancellableShard(
                        iterator, ray.get_runtime_context().is_canceled
                    )
                },
                self.plan.execution.batch_size,
            )
        )
        self.shard = shards["input"]
        return self.shard.rows, self.shard.size_bytes, self.shard.row_group_count()

    def predict_group(self, index: int) -> dict[str, np.ndarray]:
        if self.shard is None or self.closed:
            raise RuntimeError("Inference requires an open prepared shard")
        if self.predictor is None:
            self.predictor = KernelBatchPredictor(
                self.factory,
                self.plan.input_binding,
                self.plan.output_binding,
                **self.options,
            )
        return self.predictor(self.shard.read_numpy_row_group(index))

    def close(self) -> None:
        try:
            self.closed = True
            if self.predictor is not None:
                self.predictor.close()
        finally:
            self.stack.close()


def _read_predictions(
    batch: dict[str, np.ndarray], *, actors: list[Any]
) -> Iterator[dict[str, np.ndarray]]:
    for rank, groups, expected in zip(
        batch["rank"], batch["groups"], batch["rows"], strict=True
    ):
        rows = 0
        for index in range(int(groups)):
            result = ray.get(actors[int(rank)].predict_group.remote(index))
            rows += len(next(iter(result.values())))
            yield result
        if rows != int(expected):
            raise ValueError("Inference input differs from the prepared count")


class PreparedInferenceWorkers:
    """Keep worker ownership through preparation, prediction and input cleanup."""

    def __init__(self) -> None:
        self.actors: list[Any] = []
        self.rows = 0
        self.size_bytes = 0
        self.preparation_tasks: list[Any] | None = None
        self.layouts: list[dict[str, int]] = []

    def prepare(
        self,
        dataset: Any,
        plan: PreparedInferencePlan,
        factory: PredictionKernelFactory,
        constructor_options: dict[str, Any],
        *,
        source_read_cpus: float = 1.0,
    ) -> None:
        predictor_cpus = plan.execution.concurrency * plan.execution.num_cpus_per_actor
        total_cpus = ray.cluster_resources().get("CPU", 0)
        required_cpus = predictor_cpus + source_read_cpus
        if total_cpus < required_cpus and not math.isclose(
            total_cpus, required_cpus, rel_tol=0, abs_tol=1e-9
        ):
            raise InsufficientReadCapacityError(
                f"Prepared inference needs {source_read_cpus:g} CPU capacity for "
                "source reads in addition to its predictor actors; "
                "reduce execution.concurrency"
            )
        nodes = [node for node in ray.nodes() if node["Alive"]]
        slots = 0
        for node in nodes:
            resources = node["Resources"]
            capacity = plan.execution.concurrency
            for resource, amount in (
                ("CPU", plan.execution.num_cpus_per_actor),
                ("GPU", plan.execution.num_gpus_per_actor),
            ):
                if amount:
                    capacity = min(
                        capacity, math.floor(resources.get(resource, 0) / amount + 1e-9)
                    )
            slots += capacity
        if slots < plan.execution.concurrency:
            raise ValueError("Predictor actors do not fit the cluster's node resources")
        worker = ray.remote(_PreparedPredictor).options(
            num_cpus=plan.execution.num_cpus_per_actor,
            num_gpus=plan.execution.num_gpus_per_actor,
            max_restarts=0,
            max_task_retries=0,
            scheduling_strategy="SPREAD",
        )
        for _ in range(plan.execution.concurrency):
            self.actors.append(worker.remote(plan, factory, constructor_options))
        actor_nodes = ray.get([actor.node_id.remote() for actor in self.actors])
        allocated: dict[str, float] = {}
        for node_id in actor_nodes:
            allocated[node_id] = (
                allocated.get(node_id, 0) + plan.execution.num_cpus_per_actor
            )
        remaining = [
            node["Resources"].get("CPU", 0) - allocated.get(node["NodeID"], 0)
            for node in nodes
        ]
        if not any(
            cpus >= source_read_cpus
            or math.isclose(cpus, source_read_cpus, rel_tol=0, abs_tol=1e-9)
            for cpus in remaining
        ):
            raise InsufficientReadCapacityError(
                "Predictor placement leaves no node with "
                f"{source_read_cpus:g} CPU capacity for source reads; "
                "reduce execution.concurrency"
            )
        iterators = dataset.streaming_split(
            len(self.actors), equal=False, locality_hints=actor_nodes
        )
        invocation = uuid4().hex
        preparations: list[Any] = []
        self.preparation_tasks = preparations
        for rank, (actor, iterator) in enumerate(
            zip(self.actors, iterators, strict=True)
        ):
            preparations.append(actor.prepare.remote(iterator, invocation, rank))
        for rank, (rows, size_bytes, groups) in enumerate(ray.get(preparations)):
            self.rows += rows
            self.size_bytes += size_bytes
            self.layouts.append({"rank": rank, "groups": groups, "rows": rows})

    def predictions(self) -> Any:
        import ray.data

        ranks = ray.data.from_items(
            self.layouts,
            override_num_blocks=len(self.actors),
        )
        return ranks.map_batches(
            partial(_read_predictions, actors=self.actors),
            batch_size=1,
            batch_format="numpy",
            num_cpus=0,
            max_retries=0,
        )

    def close(self) -> int:
        """Ask live owners to clean their files, then terminate all owned actors."""
        if not self.actors:
            return 0
        failures = 0
        preparations = self.preparation_tasks
        # Before any preparation is submitted, there are no files to clean.
        # Killing these actors also cancels actors that are still scheduling.
        owners = self.actors if preparations is not None else []
        finished = [] if preparations is not None else self.actors.copy()
        try:
            for task in preparations or ():
                try:
                    ray.cancel(task, force=False)
                except Exception as exc:
                    failures += 1
                    logger.warning(
                        "Prepared inference cancellation failed (%s)",
                        type(exc).__name__,
                    )
            tasks = [(actor, actor.close.remote()) for actor in owners]
            for actor, task in tasks:
                try:
                    ray.get(task)
                    finished.append(actor)
                except Exception as exc:
                    failures += 1
                    if isinstance(
                        exc,
                        (ray.exceptions.RayTaskError, ray.exceptions.ActorDiedError),
                    ):
                        finished.append(actor)
                    logger.warning(
                        "Prepared inference input cleanup failed (%s)",
                        type(exc).__name__,
                    )
        finally:
            for actor in finished:
                try:
                    ray.kill(actor, no_restart=True)
                except Exception as exc:
                    failures += 1
                    logger.warning(
                        "Prepared inference worker termination failed (%s)",
                        type(exc).__name__,
                    )
            self.actors = [
                actor
                for actor in self.actors
                if all(actor is not done for done in finished)
            ]
            if preparations is not None:
                preparations.clear()
        return failures
