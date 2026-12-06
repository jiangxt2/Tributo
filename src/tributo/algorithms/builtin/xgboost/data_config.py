"""Ray Train data configuration that preserves every input row.

Ray's stock :class:`ray.train.DataConfig` uses ``streaming_split(...,
equal=True)``.  That is convenient for synchronous data-parallel algorithms, but
it intentionally drops a remainder when the row count is not divisible by the
worker count.  Tributo's execution receipt promises complete input coverage, so
official algorithms use this configuration to request the lossless split.
"""

from __future__ import annotations

import copy
from typing import Any

from ray.train import DataConfig

from tributo.algorithms.api import AlgorithmExecutionError
from tributo.integrations.algorithm_runtimes.ray_data_config import (
    ExactCoverageDataConfig as CompleteCoverageDataConfig,
)
from tributo.integrations.algorithm_runtimes.ray_data_config import split_dataset_rows


class StageRowsDataConfig(DataConfig):
    """Assign contiguous, lossless row ranges to XGBoost stage workers."""

    def __init__(self, dataset: Any, rows: int, worker_count: int) -> None:
        super().__init__(datasets_to_split=["train"])
        if rows < worker_count:
            raise AlgorithmExecutionError(
                "XGBoost stage has insufficient rows for every Worker"
            )
        self.splits = split_dataset_rows(dataset, rows, worker_count)

    def configure(
        self,
        datasets: dict[str, Any],
        world_size: int,
        worker_handles: list[Any] | None,
        worker_node_ids: list[str] | None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del worker_handles, worker_node_ids, kwargs
        if len(self.splits) != world_size:
            raise AlgorithmExecutionError(
                "XGBoost stage shard count does not match the Worker count"
            )
        if "train" not in datasets:
            raise AlgorithmExecutionError("XGBoost stage train dataset is missing")
        output: list[dict[str, Any]] = []
        for split in self.splits:
            split = split.copy(split)
            if split.name is None:
                split.set_name("train")
            split.context.execution_options = copy.deepcopy(
                DataConfig.default_ingest_options()
            )
            output.append({"train": split.iterator()})
        return output


__all__ = ["CompleteCoverageDataConfig"]
