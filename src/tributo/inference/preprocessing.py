"""Verify and replay bundled feature preprocessing across prediction transports."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from tributo.training.features.fitted import FittedPreprocessing
from tributo.training.features.ray_execution import transform_ray_frame
from tributo.training.features.ray_preprocessing import RayFittedPreprocessing

if TYPE_CHECKING:
    from pathlib import Path

    from ray.data import Preprocessor

    from tributo.inference.contracts import PreprocessingInput


def _raw_column(values: Any) -> Any:
    if isinstance(values, np.ndarray) and values.ndim > 1:
        return list(values)
    if (
        isinstance(values, list)
        and any(type(value) is int and abs(value) > 2**53 for value in values)
        and any(value is None for value in values)
        and all(value is None or type(value) is int for value in values)
    ):
        # Pandas would otherwise round large integer IDs while representing nulls.
        return pd.Series(values, dtype=object)
    return values


@dataclass(frozen=True)
class BundlePreprocessing:
    state: RayFittedPreprocessing | FittedPreprocessing
    digest: str
    unsafe: bool = False

    @property
    def output_columns(self) -> tuple[str, ...]:
        return self.state.output_columns

    @property
    def raw_columns(self) -> tuple[str, ...]:
        if isinstance(self.state, RayFittedPreprocessing):
            return self.state.raw_columns
        return tuple(feature.name for feature in self.state.features)

    @cached_property
    def _processor(self) -> Preprocessor | None:
        if isinstance(self.state, RayFittedPreprocessing):
            return self.state.load(unsafe=self.unsafe)
        return None

    def validate_input(
        self, config: PreprocessingInput, model_columns: tuple[str, ...]
    ) -> None:
        if config.state_sha256 is not None and config.state_sha256 != self.digest:
            raise ValueError("preprocessing state digest does not match model")
        if model_columns != self.output_columns:
            raise ValueError(
                "model feature binding does not match fitted feature order"
            )
        if config.mode == "raw" and config.raw_columns != self.raw_columns:
            raise ValueError("raw feature binding does not match fitted feature order")

    def transform(self, inputs: Mapping[str, Any]) -> dict[str, np.ndarray]:
        missing = set(self.raw_columns).difference(inputs)
        if missing:
            raise ValueError(f"missing raw features: {sorted(missing)}")
        batch = pd.DataFrame(
            {name: _raw_column(inputs[name]) for name in self.raw_columns}
        )
        if isinstance(self.state, RayFittedPreprocessing):
            processor = self._processor
            transformed = transform_ray_frame(processor, batch) if processor else batch
            transformed = self.state.bind_batch(transformed)
        else:
            transformed = self.state.transform_batch(batch)
        if len(transformed) != len(batch):
            raise ValueError("preprocessing changed the prediction batch row count")
        return {name: transformed[name].to_numpy() for name in self.output_columns}


def load_bundle_preprocessing(
    path: Path, expected_digest: str, *, unsafe: bool
) -> BundlePreprocessing:
    from tributo.exporting.executor import RAY_PREPROCESSING_FILE

    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_digest:
        raise ValueError("fitted preprocessing state digest mismatch")
    state = (
        RayFittedPreprocessing.model_validate_json(payload)
        if path.name == RAY_PREPROCESSING_FILE
        else FittedPreprocessing.model_validate_json(payload)
    )
    return BundlePreprocessing(state, expected_digest, unsafe=unsafe)
