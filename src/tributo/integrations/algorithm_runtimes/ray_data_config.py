"""Ray 2.59.0 DataConfig compatibility for exact row coverage."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ray.train import DataConfig

from tributo.algorithms.api.errors import AlgorithmExecutionError
from tributo.util.annotations import DeveloperAPI

if TYPE_CHECKING:
    from ray.actor import ActorHandle
    from ray.data import DataIterator, Dataset, NodeIdStr


@dataclass(frozen=True)
class EmptyWorkerShards:
    """Return the roles with an empty shard before any model updates."""

    roles: tuple[str, ...]


def split_dataset_rows(
    dataset: Dataset, row_count: int, worker_count: int
) -> tuple[Dataset, ...]:
    """Split known rows into disjoint, non-empty shards through Ray Data."""
    if worker_count < 1 or row_count < worker_count:
        raise AlgorithmExecutionError(
            f"Cannot assign {row_count} rows to {worker_count} workers"
        )
    if worker_count == 1:
        return (dataset,)
    boundaries = [row_count * rank // worker_count for rank in range(1, worker_count)]
    return tuple(dataset.split_at_indices(boundaries))


@DeveloperAPI
class ExactCoverageDataConfig(DataConfig):
    """Keep every input row when Ray Train assigns Dataset iterators."""

    def __init__(
        self,
        *args: Any,
        assigned_shards: Mapping[str, tuple[Dataset, ...]] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._assigned_shards = dict(assigned_shards or {})

    @DeveloperAPI
    def configure(
        self,
        datasets: dict[str, Dataset],
        world_size: int,
        worker_handles: list[ActorHandle] | None,
        worker_node_ids: list[NodeIdStr] | None,
        **kwargs: Any,
    ) -> list[dict[str, DataIterator]]:
        """Assign prepared shards, or stream with Ray's lossless split."""
        del worker_handles, kwargs
        output: list[dict[str, DataIterator]] = [{} for _ in range(world_size)]
        for dataset_name, dataset in datasets.items():
            if dataset.name is None:
                dataset.set_name(dataset_name)

        datasets_to_split = (
            set(datasets)
            if self._datasets_to_split == "all"
            else set(self._datasets_to_split)
        )
        locality_hints = worker_node_ids if self._enable_shard_locality else None
        for name, dataset in datasets.items():
            if name in self._assigned_shards:
                self._assign_shards(name, output)
                continue
            configured = self._configured_copy(name, dataset)
            if name in datasets_to_split:
                splits = configured.streaming_split(
                    world_size,
                    equal=False,
                    locality_hints=locality_hints,
                )
                for rank, split in enumerate(splits):
                    output[rank][name] = split
            else:
                for rank in range(world_size):
                    output[rank][name] = configured.iterator()
        return output

    def _assign_shards(self, name: str, output: list[dict[str, DataIterator]]) -> None:
        shards = self._assigned_shards[name]
        if len(shards) != len(output):
            raise AlgorithmExecutionError(
                f"Prepared shards for role {name!r} do not match the worker count"
            )
        for assignment, shard in zip(output, shards, strict=True):
            configured = self._configured_copy(name, shard)
            if configured.name is None:
                configured.set_name(name)
            assignment[name] = configured.iterator()

    def _configured_copy(self, name: str, dataset: Dataset) -> Dataset:
        configured = dataset.copy(dataset)
        configured.context.execution_options = self._resolve_execution_options(name)
        return configured


@DeveloperAPI
class TorchRoleDataConfig(ExactCoverageDataConfig):
    """Route Torch roles independently: split_exact roles shard, replicate roles do not."""

    def __init__(
        self,
        routes: Mapping[str, object],
        *,
        train_shards: tuple[Dataset, ...] | None = None,
        **kwargs: Any,
    ) -> None:
        split_roles = [
            role
            for role, route in routes.items()
            if getattr(route, "mode", None) == "split_exact"
        ]
        super().__init__(datasets_to_split=split_roles, **kwargs)
        self._train_shards = train_shards

    def configure(
        self,
        datasets: dict[str, Dataset],
        world_size: int,
        worker_handles: list[ActorHandle] | None,
        worker_node_ids: list[NodeIdStr] | None,
        **kwargs: Any,
    ) -> list[dict[str, DataIterator]]:
        if self._train_shards is None:
            return super().configure(
                datasets, world_size, worker_handles, worker_node_ids, **kwargs
            )

        other_roles = dict(datasets)
        other_roles.pop("train")
        output = super().configure(
            other_roles, world_size, worker_handles, worker_node_ids, **kwargs
        )
        for assignment, shard in zip(output, self._train_shards, strict=True):
            configured = self._configured_copy("train", shard)
            if configured.name is None:
                configured.set_name("train")
            assignment["train"] = configured.iterator()
        return output


__all__ = [
    "EmptyWorkerShards",
    "ExactCoverageDataConfig",
    "TorchRoleDataConfig",
    "split_dataset_rows",
]
