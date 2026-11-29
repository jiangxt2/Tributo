"""Importable predictor for the Docker Ray Parquet integration test."""

from __future__ import annotations

import pyarrow as pa


class ParquetPredictor:
    """Return deterministic predictions from one Arrow batch."""

    def __call__(self, batch: pa.Table) -> pa.Table:
        return pa.table(
            {
                "id": batch.column("id"),
                "prediction": [
                    value + 1 for value in batch.column("value").to_pylist()
                ],
            }
        )
