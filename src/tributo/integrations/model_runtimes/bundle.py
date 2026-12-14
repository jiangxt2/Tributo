"""Bundle-backed model-kernel provider."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar

import numpy as np

from tributo._common.cpu_io import CpuIOConfig, cpu_io_call
from tributo.exporting.bundle_reader import BundleReader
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
    snapshot: Any = None

    def prepare_cpu_io(self, policy: CpuIOConfig) -> BundlePredictionKernelFactory:
        """Read one immutable snapshot on CPU and share it across actors."""
        import ray

        if self.snapshot is not None:
            return self
        payload = cpu_io_call(policy, _read_model_snapshot, self.model)
        return replace(self, snapshot=ray.put(payload))

    def create(self) -> PredictionKernel:
        """Open the verified Bundle artifact selected by the opaque model ref."""
        if self.snapshot is None:
            return self._load(self.model.bundle_ref.canonical_uri)
        import ray

        staging = TemporaryDirectory(prefix="tributo-prediction-bundle-")
        try:
            manifest, name, files = ray.get(self.snapshot)
            root = Path(staging.name).resolve()
            (root / "manifest.json").write_bytes(manifest)
            for relative, content in files.items():
                target = (root / "artifacts" / name / relative).resolve()
                if not target.is_relative_to(root / "artifacts"):
                    raise ValueError("Transferred artifact path escapes the Bundle")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            kernel = self._load(root.as_uri())
        except BaseException:
            staging.cleanup()
            raise
        return _StagedBundleKernel(kernel, staging)

    def _load(self, bundle_uri: str) -> PredictionKernel:
        options: dict[str, Any] = {
            "role": self.model.role,
            "storage_profile": self.model.storage_profile,
            "unsafe": self.model.unsafe,
            "expected_manifest_sha256": self.model.bundle_ref.manifest_sha256,
            "use_case": "batch",
        }
        if self.model.preprocessing_sha256 is not None:
            options["_allow_fitted_preprocessing"] = True
        runtime = BundleModelLoader().open(bundle_uri, **options)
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


def _read_model_snapshot(
    model: ResolvedModelSelection,
) -> tuple[bytes, str, dict[str, bytes]]:
    reader = BundleReader()
    manifest, raw = reader.read_manifest_with_bytes(
        model.bundle_ref, storage_profile=model.storage_profile
    )
    with reader.open_artifact(
        model.bundle_ref,
        role=model.role,
        storage_profile=model.storage_profile,
        manifest=manifest,
        manifest_bytes=raw,
    ) as artifact:
        return (
            raw,
            artifact.descriptor.name,
            {
                file.relative_path: artifact.path_for(file.relative_path).read_bytes()
                for file in artifact.descriptor.files
            },
        )


@dataclass
class _StagedBundleKernel:
    kernel: PredictionKernel
    staging: TemporaryDirectory[str]

    @property
    def fitted_preprocessing(self) -> FittedPreprocessing | None:
        return getattr(self.kernel, "fitted_preprocessing", None)

    def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return self.kernel.predict(inputs)

    def close(self) -> None:
        try:
            self.kernel.close()
        finally:
            self.staging.cleanup()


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
