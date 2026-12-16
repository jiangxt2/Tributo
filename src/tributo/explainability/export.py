"""Algorithm-neutral export boundary for explainability configuration."""

from __future__ import annotations

from tributo.exporting.models import BundleOutputConfig, ExportSource
from tributo.util.annotations import PublicAPI


@PublicAPI(stability="alpha")
def prepare_bundle_output_config(
    config: BundleOutputConfig,
    source: ExportSource,
) -> BundleOutputConfig:
    """Preserve explicit targets; algorithm Wheels add required companions.

    Core never infers an algorithm-specific model format from ``source_kind``.
    A Wheel that offers exact native attribution must publish its companion
    artifact and bind ``explainability_model`` explicitly.
    """
    explainability = config.explainability
    fitted = source.fitted_preprocessing or {}
    if (
        explainability is not None
        and explainability.enabled
        and explainability.feature_view == "raw"
        and (
            explainability.backend == "model_agnostic"
            or (
                explainability.backend == "auto"
                and "explainability_model" not in config.roles
            )
        )
        and fitted.get("kind") == "ray_data"
    ):
        from tributo.training.features.ray_preprocessing import RayFittedPreprocessing

        preprocessing = RayFittedPreprocessing.model_validate(fitted)
        if (
            preprocessing.state is not None
            or preprocessing.raw_columns != preprocessing.output_columns
        ):
            raise ValueError(
                "Raw model-agnostic SHAP requires matching raw and model columns "
                'and no executable Ray feature state. Use feature_view="model_input".'
            )
    return config


__all__ = ["prepare_bundle_output_config"]
