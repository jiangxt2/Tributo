"""Worker-local loading of a user-provided prediction kernel."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import ClassVar

from tributo.inference.contracts import PredictorReference
from tributo.inference.kernel import PredictionKernel, PredictionKernelFactory
from tributo.integrations.model_runtimes.bundle import BundleModelKernelProvider


@dataclass(frozen=True)
class PredictorKernelFactory:
    """Load a trusted factory only inside the Ray worker."""

    factory_id: ClassVar[str] = "tributo.python-predictor-v1"
    reference: PredictorReference

    def create(self) -> PredictionKernel:
        module_name, _, qualified_name = self.reference.factory.partition(":")
        factory = importlib.import_module(module_name)
        for part in qualified_name.split("."):
            factory = getattr(factory, part)
        if not callable(factory):
            raise TypeError("predictor factory must be callable")
        kernel = factory(**self.reference.options)
        if not isinstance(kernel, PredictionKernel):
            raise TypeError("predictor must provide predict() and close()")
        return kernel


class InferenceModelKernelProvider:
    """Select a worker-local factory for Bundle or user Predictor input."""

    provider_id: ClassVar[str] = "tributo.inference-model-runtime-v1"

    def prediction_factory(self, model: object) -> PredictionKernelFactory:
        if isinstance(model, PredictorReference):
            return PredictorKernelFactory(model)
        return BundleModelKernelProvider().prediction_factory(model)
