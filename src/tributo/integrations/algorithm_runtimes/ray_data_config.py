"""Ray 2.59.0 DataConfig compatibility for exact row coverage."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ray.train import DataConfig

from tributo.util.annotations import DeveloperAPI

if TYPE_CHECKING:
    from ray.actor import ActorHandle
    from ray.data import DataIterator, Dataset, NodeIdStr


@DeveloperAPI
class ExactCoverageDataConfig(DataConfig):
    """Keep every input row when Ray Train assigns Dataset iterators."""

    @DeveloperAPI
    def configure(
        self,
        datasets: dict[str, Dataset],
        world_size: int,
        worker_handles: list[ActorHandle] | None,
        worker_node_ids: list[NodeIdStr] | None,
        **kwargs: Any,
    ) -> list[dict[str, DataIterator]]:
        """Mirror Ray 2.59.0 ``DataConfig`` except for ``equal=False``."""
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


__all__ = ["ExactCoverageDataConfig", "TorchRoleDataConfig"]
