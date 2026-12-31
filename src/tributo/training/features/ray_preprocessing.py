"""Build and fit native Ray Data preprocessors for training and inference."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Callable, Mapping
from importlib import import_module
from inspect import isabstract
from typing import TYPE_CHECKING, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    model_serializer,
    model_validator,
)

from tributo._common.ray_options import (
    RayOptions,
    freeze_options,
    native_options,
    scopes,
    serialize_ray_options,
)
from tributo.util.annotations import PublicAPI

if TYPE_CHECKING:
    import pandas as pd
    from ray.data import Dataset, Preprocessor


@PublicAPI(stability="alpha")
class RayPreprocessorStep(BaseModel):
    """One public Ray Data preprocessor and its native constructor arguments."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    name: str = Field(min_length=1)
    args: tuple[JsonValue, ...] = ()
    kwargs: dict[str, JsonValue] = Field(default_factory=dict)
    steps: tuple[RayPreprocessorStep, ...] = ()

    @model_validator(mode="after")
    def _validate_composition(self) -> RayPreprocessorStep:
        if self.name == "Chain":
            if not self.steps or self.args or self.kwargs:
                raise ValueError("Chain requires steps as its constructor arguments")
        elif self.steps:
            raise ValueError("nested steps require a Ray Data Chain")
        return self


@PublicAPI(stability="alpha")
class RayPreprocessingSpec(BaseModel):
    """Portable options for the feature and, optionally, label pipelines."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    _serialize_ray_options = model_serializer(mode="wrap")(serialize_ray_options)
    ray_options: RayOptions = Field(default_factory=dict, validate_default=True)
    kind: Literal["ray_data"] = "ray_data"
    steps: tuple[RayPreprocessorStep, ...] = ()
    label_steps: tuple[RayPreprocessorStep, ...] = ()
    label_output_column: str | None = Field(default=None, min_length=1)
    output_columns: tuple[str, ...] = ()
    reference: str | None = Field(default=None, min_length=1)
    reference_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    trusted_checkpoint: bool = False

    @model_validator(mode="after")
    def _validate_bindings(self) -> RayPreprocessingSpec:
        scopes(self.ray_options, "map_batches", "layout", "bind")
        if not (self.steps or self.label_steps or self.reference):
            raise ValueError("Ray Data preprocessing requires feature or label steps")
        if self.reference is not None and self.steps:
            raise ValueError("choose either feature steps or a native Ray reference")
        if (self.reference is None) != (self.reference_sha256 is None):
            raise ValueError("a native Ray reference requires its state digest")
        if self.label_output_column is not None and not self.label_steps:
            raise ValueError("label_output_column requires label_steps")
        if any(not name for name in self.output_columns) or len(
            set(self.output_columns)
        ) != len(self.output_columns):
            raise ValueError("output columns must be non-empty and unique")
        return self


def resolve_ray_preprocessor(name: str) -> type[Preprocessor]:
    """Resolve public concrete types from the installed Ray Data namespace."""
    from ray.data import Preprocessor

    namespace = import_module("ray.data.preprocessors")
    exports = getattr(namespace, "__all__", ())
    constructor = getattr(namespace, name, None) if name in exports else None
    if (
        not isinstance(constructor, type)
        or not issubclass(constructor, Preprocessor)
        or isabstract(constructor)
    ):
        raise ValueError(f"{name!r} is not a public Ray Data preprocessor")
    return constructor


def build_ray_preprocessor(
    steps: tuple[RayPreprocessorStep, ...],
) -> Preprocessor:
    """Pass the configuration to Ray without adapting preprocessor parameters."""

    def build_step(step: RayPreprocessorStep) -> Preprocessor:
        constructor: Callable[..., Preprocessor] = resolve_ray_preprocessor(step.name)
        if step.steps:
            return constructor(*(build_step(child) for child in step.steps))
        return constructor(
            *step.args, **native_options("preprocessor." + step.name, step.kwargs)
        )

    if not steps:
        raise ValueError("cannot build an empty Ray Data preprocessing pipeline")
    preprocessors = tuple(build_step(step) for step in steps)
    if len(preprocessors) == 1:
        return preprocessors[0]
    chain: Callable[..., Preprocessor] = resolve_ray_preprocessor("Chain")
    return chain(*preprocessors)


def fit_ray_preprocessing(
    datasets: Mapping[str, Dataset],
    preprocessor: Preprocessor,
    *,
    ray_options: Mapping[str, Any] | None = None,
) -> dict[str, Dataset]:
    """Fit a run-owned native instance using train and reuse it for every role."""
    if "train" not in datasets:
        raise ValueError("Ray Data preprocessing requires a train role")
    sections = scopes(freeze_options(ray_options or {}), "fit_transform", "transform")
    transformed_train = preprocessor.fit_transform(
        datasets["train"],
        **native_options(
            "preprocessing.fit_transform", sections["fit_transform"], owned=("ds",)
        ),
    )
    return {
        role: transformed_train
        if role == "train"
        else preprocessor.transform(
            dataset,
            **native_options(
                "preprocessing.transform", sections["transform"], owned=("ds",)
            ),
        )
        for role, dataset in datasets.items()
    }


@PublicAPI(stability="alpha")
class RayPreprocessorState(BaseModel):
    """Keep Ray's opaque serialized state separate from executable loading."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    ray_version: str = Field(min_length=1)
    payload_b64: str = Field(min_length=1)
    payload_type: Literal["bytes", "text"]

    @property
    def digest(self) -> str:
        """Identify captured bytes and their Ray format."""
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()

    @classmethod
    def capture(cls, preprocessor: Preprocessor) -> RayPreprocessorState:
        """Collect state using Ray's serializer without inspecting its statistics."""
        from ray import __version__

        serialized = preprocessor.serialize()
        payload = (
            serialized.encode("utf-8") if isinstance(serialized, str) else serialized
        )
        return cls(
            ray_version=__version__,
            payload_b64=base64.b64encode(payload).decode("ascii"),
            payload_type="text" if isinstance(serialized, str) else "bytes",
        )

    def restore(self, *, unsafe: bool = False) -> Preprocessor:
        """Rehydrate an explicitly trusted Ray payload using its native reader."""
        if unsafe is not True:
            raise ValueError("Ray preprocessor state requires unsafe=True")

        from ray.data.preprocessor import SerializablePreprocessorBase

        payload = base64.b64decode(self.payload_b64, validate=True)
        serialized = payload.decode("utf-8") if self.payload_type == "text" else payload
        return SerializablePreprocessorBase.deserialize(serialized)


class RayFeatureColumn(BaseModel):
    """A Ray output column and its layout in the consuming tabular model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    width: int | None = Field(default=None, gt=0)

    @property
    def model_columns(self) -> tuple[str, ...]:
        if self.width is None:
            return (self.name,)
        return tuple(f"{self.name}__{index}" for index in range(self.width))


class RayFittedPreprocessing(BaseModel):
    """Portable model binding and optional executable Ray state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["ray_data"] = "ray_data"
    raw_columns: tuple[str, ...] = Field(min_length=1)
    columns: tuple[RayFeatureColumn, ...] = Field(min_length=1)
    state: RayPreprocessorState | None = None
    stateless: tuple[RayPreprocessorStep, ...] = ()
    label_state: RayPreprocessorState | None = None
    configuration_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _validate_layout(self) -> RayFittedPreprocessing:
        if self.state is not None and self.stateless:
            raise ValueError("choose either captured Ray state or stateless steps")
        if len(set(self.output_columns)) != len(self.output_columns):
            raise ValueError("Ray output columns collide in the model binding")
        return self

    @property
    def output_columns(self) -> tuple[str, ...]:
        return tuple(name for column in self.columns for name in column.model_columns)

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    def load(self, *, unsafe: bool = False) -> Preprocessor | None:
        if self.state is not None:
            return self.state.restore(unsafe=unsafe)
        if self.stateless:
            preprocessor = build_ray_preprocessor(self.stateless)
            if preprocessor.fit_status().name != "NOT_FITTABLE":
                raise ValueError(
                    "state for a fit-dependent Ray preprocessor is missing"
                )
            return preprocessor
        return None

    def bind_batch(self, batch: pd.DataFrame) -> pd.DataFrame:
        """Expose scalar model fields for Ray vector columns without re-encoding."""
        import numpy as np

        output = batch.copy(deep=False)
        for column in self.columns:
            if column.width is None:
                continue
            conflicts = set(column.model_columns).intersection(batch.columns)
            if conflicts:
                raise ValueError(
                    f"Ray vector binding collides with {sorted(conflicts)}"
                )
            values = output.pop(column.name)
            if values.empty:
                for name in column.model_columns:
                    output[name] = np.empty(0, dtype=np.float32)
                continue
            matrix = np.stack(values.to_list())
            if matrix.shape != (len(batch), column.width):
                raise ValueError(
                    f"Ray output {column.name!r} does not have width {column.width}"
                )
            for index, name in enumerate(column.model_columns):
                output[name] = matrix[:, index]
        return output
