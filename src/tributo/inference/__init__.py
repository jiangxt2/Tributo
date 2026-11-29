"""Bundle-backed and user-provided batch inference on Ray Data."""

from __future__ import annotations

from tributo.inference.api import (
    prepared_inference_plan,
    resolve_inference,
    run_inference,
    run_prepared_inference,
    run_resolved_inference,
)
from tributo.inference.contracts import (
    ArtifactModelReference,
    BoundResultSink,
    BundleModelReference,
    InferenceRequest,
    InferenceResult,
    InputBindingSpec,
    LanceResultSinkRequest,
    LanceVectorColumnSpec,
    OutputBindingSpec,
    ParquetResultSinkRequest,
    PredictorReference,
    PreparedInferencePlan,
    PreparedModelProvenance,
    RayExecutionPolicy,
    RegistryModelReference,
    ResultSinkProvider,
    TensorInputBinding,
    TensorOutputBinding,
)
from tributo.inference.job_runner import (
    submit_inference_request,
    submit_inference_request_with_identity,
    submit_resolved_inference,
    submit_resolved_inference_with_identity,
)
from tributo.inference.kernel import (
    KernelBatchPredictor,
    ModelKernelProvider,
    PredictionKernel,
    PredictionKernelFactory,
)
from tributo.inference.resolver import ModelReferenceResolver

__all__ = [
    "ArtifactModelReference",
    "BoundResultSink",
    "BundleModelReference",
    "InferenceRequest",
    "InferenceResult",
    "InputBindingSpec",
    "KernelBatchPredictor",
    "LanceResultSinkRequest",
    "LanceVectorColumnSpec",
    "OutputBindingSpec",
    "ParquetResultSinkRequest",
    "PreparedInferencePlan",
    "PreparedModelProvenance",
    "PredictorReference",
    "RayExecutionPolicy",
    "RegistryModelReference",
    "ModelKernelProvider",
    "ModelReferenceResolver",
    "PredictionKernel",
    "PredictionKernelFactory",
    "ResultSinkProvider",
    "TensorInputBinding",
    "TensorOutputBinding",
    "resolve_inference",
    "prepared_inference_plan",
    "run_inference",
    "run_prepared_inference",
    "run_resolved_inference",
    "submit_inference_request",
    "submit_inference_request_with_identity",
    "submit_resolved_inference",
    "submit_resolved_inference_with_identity",
]
