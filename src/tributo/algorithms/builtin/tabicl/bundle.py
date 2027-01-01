"""Trusted, batch-only TabICL artifact. No checkpoint weights in the Bundle."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, ConfigDict

from tributo.algorithms.api import AlgorithmExecutionResult, ResolvedAlgorithmPlan
from tributo.exceptions import ModelLoadError, UnsupportedArtifactFormat
from tributo.exporting.models import (
    ArtifactDraft,
    BundleOutputConfig,
    CheckpointField,
    DraftFile,
    ExportCheckpointV1,
    ExportContext,
    ExportSource,
    ExportTarget,
    PlannedTarget,
    ProducerInfo,
    ResolvedArtifact,
    SupportRequest,
    SupportResult,
    ValidatorBinding,
)
from tributo.exporting.runtime import SECURITY_MODE_PICKLE, BundleModel
from tributo.exporting.service import BundleExportService

from .recipe import CHECKPOINTS, Context, checkpoint, versions


class _Options(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TabICLExporter:
    api_version = 2
    exporter_id = "tabicl-native-v1"
    output_format = "tabicl"
    output_flavor_id = exporter_id
    priority = 90
    source_kinds = ("tabicl",)
    options_model = _Options
    validator_bindings = (ValidatorBinding(validator_id="structure-v1", required=True),)
    mutates_source = False
    upstream_requirements: ClassVar[tuple[Any, ...]] = ()

    @classmethod
    def supports(cls, request: SupportRequest) -> SupportResult:
        supported = request.source_kind in cls.source_kinds
        return SupportResult(
            supported=supported,
            code="OK" if supported else "UNSUPPORTED_SOURCE_KIND",
            reason="TabICL fitted context" if supported else "wrong source kind",
        )

    def export(
        self,
        context: ExportContext,
        source: ExportSource,
        upstream: Mapping[str, ResolvedArtifact],
        target: PlannedTarget,
    ) -> ArtifactDraft:
        model = source.model_object
        if not isinstance(model, Context):
            raise TypeError("Expected a fitted TabICL context")
        (context.artifact_dir / "context.pkl").write_bytes(model.state)
        (context.artifact_dir / "context.json").write_text(
            json.dumps(model.metadata, sort_keys=True), encoding="utf-8"
        )
        return ArtifactDraft(
            name=target.target.name,
            format=self.output_format,
            flavor_id=self.output_flavor_id,
            files=(
                DraftFile(relative_path="context.pkl", role="model"),
                DraftFile(relative_path="context.json", role="config"),
            ),
            entrypoint="context.json",
            producer=ProducerInfo(exporter_id=self.exporter_id),
        )


def export_tabicl(
    *, model: Context, plan: ResolvedAlgorithmPlan, run_id: str
) -> AlgorithmExecutionResult:
    metadata = model.metadata
    output = plan.algorithm_config["output"]
    classes = metadata["classes"]
    outputs = (
        (
            CheckpointField(name="label", dtype="int64", shape=("batch",)),
            CheckpointField(
                name="probabilities", dtype="float32", shape=("batch", len(classes))
            ),
        )
        if classes
        else (CheckpointField(name="prediction", dtype="float32", shape=("batch",)),)
    )
    source = ExportSource(
        source_kind="tabicl",
        architecture_id="tabicl",
        model_object=model,
        feature_schema={"feature_names": metadata["features"]},
        metadata={
            "framework": "tabicl",
            "framework_versions": metadata["versions"],
            "task_type": metadata["task"],
        },
        source_fingerprint=hashlib.sha256(model.state).hexdigest(),
        checkpoint_contract=ExportCheckpointV1(
            trainer_type="tabicl",
            architecture_id="tabicl",
            input_schema=(
                CheckpointField(
                    name="float_input",
                    dtype="float32",
                    shape=("batch", len(metadata["features"])),
                ),
            ),
            output_schema=outputs,
            task_type=metadata["task"],
            framework="tabicl",
            framework_version=metadata["versions"]["tabicl"],
        ),
    )
    bundle = BundleExportService().export_bundle(
        source,
        BundleOutputConfig(
            bundle_uri=output["bundle_uri"],
            storage_profile=output.get("storage_profile"),
            request_id=run_id,
            run_id=run_id,
            targets=[
                ExportTarget(
                    name="context",
                    format="tabicl",
                    exporter_id=TabICLExporter.exporter_id,
                )
            ],
            roles={"inference": "context"},
        ),
    )
    return AlgorithmExecutionResult(
        status="succeeded",
        outputs={
            "bundle_id": bundle.bundle_id,
            "bundle_uri": bundle.canonical_uri,
            "execution_id": bundle.execution_id,
            "manifest_sha256": bundle.manifest_sha256,
        },
    )


class TabICLFlavor:
    api_version = 1
    flavor_id = "tabicl-native-v1"
    supported_formats = ("tabicl",)
    batch_supported = True
    serveable = False
    security_mode = SECURITY_MODE_PICKLE
    signature_required = True
    strict_manifest = True
    required_dependencies = ("tabicl", "torch")

    def load(
        self,
        artifact: ResolvedArtifact,
        *,
        role: str,
        unsafe: bool = False,
        architecture_id: str | None = None,
    ) -> BundleModel:
        if not unsafe or role != "inference" or architecture_id != "tabicl":
            raise UnsupportedArtifactFormat(
                "TabICL requires a trusted inference Bundle and unsafe=True"
            )
        from tabicl import TabICLClassifier, TabICLRegressor

        metadata = json.loads(artifact.entrypoint_path.read_text(encoding="utf-8"))
        task = metadata["task"]
        if (
            task not in CHECKPOINTS
            or metadata["checkpoint"] != list(CHECKPOINTS[task])
            or metadata["versions"] != versions()
        ):
            raise ModelLoadError("TabICL checkpoint or environment mismatch")
        if str(checkpoint(task)) != metadata["path"]:
            raise ModelLoadError(
                "Mount TRIBUTO_TABICL_DIR at the same path used during fit"
            )
        cls = TabICLClassifier if task == "classification" else TabICLRegressor
        estimator = cls.load(artifact.path_for("context.pkl"), device="cpu")
        if (
            not isinstance(estimator, cls)
            or estimator.allow_auto_download
            or estimator.model_path != metadata["path"]
            or estimator.n_features_in_ != len(metadata["features"])
            or list(getattr(estimator, "classes_", ())) != metadata["classes"]
        ):
            raise ModelLoadError("TabICL fitted context does not match metadata")
        return _BatchModel(estimator, metadata["classes"])


class _BatchModel:
    def __init__(self, estimator: Any, classes: list[int]):
        self.estimator = estimator
        self.classes = np.asarray(classes, dtype=np.int64)
        self.input_names = ("float_input",)
        self.input_dtypes = ("float32",)
        self.input_shapes: tuple[tuple[int | None, ...], ...] = (
            (None, estimator.n_features_in_),
        )
        self.output_names = ("label", "probabilities") if classes else ("prediction",)
        self.output_dtypes = ("int64", "float32") if classes else ("float32",)
        self.output_shapes: tuple[tuple[int | None, ...], ...] = (
            ((None,), (None, len(classes))) if classes else ((None,),)
        )

    def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        x = inputs["float_input"]
        if not np.isfinite(x).all():
            raise ValueError("TabICL requires finite features")
        if self.classes.size:
            probabilities = self.estimator.predict_proba(x)
            return {
                "label": self.classes[probabilities.argmax(axis=1)],
                "probabilities": probabilities.astype(np.float32),
            }
        return {"prediction": self.estimator.predict(x).astype(np.float32)}
