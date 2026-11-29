"""Bundle-backed model-kernel provider."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from tributo.exporting.executor import FITTED_PREPROCESSING_FILE
from tributo.exporting.runtime import BundleModelLoader, BundleModelRuntime
from tributo.inference.contracts import ResolvedModelSelection
from tributo.inference.kernel import PredictionKernel, PredictionKernelFactory
from tributo.training.features.fitted import FittedPreprocessing
from tributo.util.annotations import PublicAPI


@PublicAPI(stability="alpha")
@dataclass(frozen=True)
class BundlePredictionKernelFactory:
    """Load one pinned Bundle prediction kernel inside a worker process."""

    factory_id: ClassVar[str] = "tributo.bundle-prediction-v1"
    model: ResolvedModelSelection

    def create(self) -> PredictionKernel:
        """Open the verified Bundle artifact selected by the opaque model ref."""
        options: dict[str, Any] = {
            "role": self.model.role,
            "storage_profile": self.model.storage_profile,
            "unsafe": self.model.unsafe,
            "expected_manifest_sha256": self.model.bundle_ref.manifest_sha256,
            "use_case": "batch",
        }
        if self.model.preprocessing_sha256 is not None:
            options["_allow_fitted_preprocessing"] = True
        runtime = BundleModelLoader().open(
            self.model.bundle_ref.canonical_uri, **options
        )
        if self.model.preprocessing_sha256 is None:
            return runtime
        try:
            path = runtime.resolved_artifact.path_for(FITTED_PREPROCESSING_FILE)
            state = FittedPreprocessing.model_validate_json(path.read_bytes())
            if state.digest != self.model.preprocessing_sha256:
                raise ValueError("fitted preprocessing state digest mismatch")
            return _FittedBundleKernel(runtime, state)
        except BaseException:
            runtime.close()
            raise


@dataclass
class _FittedBundleKernel:
    """Expose verified fitted state without leaking Bundle files to inference."""

    runtime: BundleModelRuntime
    fitted_preprocessing: FittedPreprocessing

    def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return self.runtime.predict(inputs)

    def close(self) -> None:
        self.runtime.close()


@PublicAPI(stability="alpha")
class BundleModelKernelProvider:
    """Adapt resolved Bundle selections to format-neutral kernel factories."""

    provider_id: ClassVar[str] = "tributo.bundle-model-runtime-v1"

    def prediction_factory(self, model: object) -> PredictionKernelFactory:
        """Return a serializable factory without loading weights on the driver."""
        if not isinstance(model, ResolvedModelSelection):
            raise TypeError(
                "BundleModelKernelProvider requires ResolvedModelSelection, got "
                f"{type(model).__name__}"
            )
        return BundlePredictionKernelFactory(model=model)


__all__ = ["BundleModelKernelProvider", "BundlePredictionKernelFactory"]
