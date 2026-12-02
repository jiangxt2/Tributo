"""Capability planning for explainability operations."""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError

from tributo.explainability.contracts import ExplainabilityRequest
from tributo.explainability.protocols import (
    ExplainableModelContext,
    ExplainerAdapter,
    SupportDecision,
)
from tributo.explainability.registry import (
    ExplainerRegistry,
    get_default_explainer_registry,
)
from tributo.util.annotations import PublicAPI


@PublicAPI(stability="alpha")
@dataclass(frozen=True)
class ExplainabilityPlan:
    """Pinned adapter/backend selection for one request."""

    request: ExplainabilityRequest
    adapter_id: str
    adapter: type[ExplainerAdapter]
    decision: SupportDecision
    resource_requirements: dict[str, int | float] = field(default_factory=dict)


@PublicAPI(stability="alpha")
class ExplainabilityPlanner:
    """Select an adapter from verified context and explicit request policy."""

    def __init__(self, registry: ExplainerRegistry | None = None) -> None:
        self._registry = registry or get_default_explainer_registry()

    @staticmethod
    def preflight_limits(
        request: ExplainabilityRequest,
        *,
        input_rows: int,
        output_count: int,
    ) -> dict[str, int | float]:
        """Reject a request whose known upper bound exceeds its byte budget."""
        if output_count < 1:
            raise ValueError("output_count must be positive")
        limit = request.limits.max_explanation_bytes
        feature_count = min(
            len(request.feature_columns) or request.limits.max_features or 1,
            request.limits.max_features or len(request.feature_columns) or 1,
        )
        effective_output_count = (
            1 if request.output_selection == "predicted" else output_count
        )
        background_rows = (
            request.limits.max_background_rows
            or (request.reference.rows if request.reference is not None else None)
            or 1
        )
        estimated_rows = input_rows * feature_count * effective_output_count
        estimated_bytes = estimated_rows * 512
        if limit is not None and estimated_bytes > limit:
            raise ValueError(
                "estimated explanation output exceeds "
                f"limits.max_explanation_bytes={limit}"
            )
        if (
            request.limits.max_explanation_rows is not None
            and estimated_rows > request.limits.max_explanation_rows
        ):
            raise ValueError(
                "estimated explanation output rows exceed "
                f"limits.max_explanation_rows={request.limits.max_explanation_rows}"
            )
        return {
            "estimated_output_rows": estimated_rows,
            "estimated_output_bytes": estimated_bytes,
            "estimated_output_count": effective_output_count,
            "estimated_background_rows": background_rows,
            "batch_size": request.resource_policy.batch_size,
            "concurrency": request.resource_policy.concurrency,
        }

    def plan(
        self,
        context: ExplainableModelContext,
        request: ExplainabilityRequest,
        *,
        output_count: int,
    ) -> ExplainabilityPlan:
        adapter_id = f"{request.explainer}-v1"
        adapter = self._registry.get(adapter_id)
        options_model = getattr(adapter, "options_model", None)
        if options_model is None:
            if request.explainer_options:
                raise ValueError(f"Explainer {adapter_id!r} does not accept options")
        else:
            if not isinstance(options_model, type) or not issubclass(
                options_model, BaseModel
            ):
                raise ValueError(
                    f"Explainer {adapter_id!r} must declare a Pydantic options_model"
                )
            try:
                options = options_model.model_validate(request.explainer_options)
            except ValidationError:
                raise ValueError(
                    f"Invalid explainer_options for {adapter_id!r}"
                ) from None
            normalized_options = options.model_dump(mode="json")
            if not isinstance(normalized_options, dict):
                raise ValueError(
                    f"Explainer {adapter_id!r} options must serialize to a JSON object"
                )
            request = ExplainabilityRequest.model_validate(
                {
                    **request.model_dump(mode="python"),
                    "explainer_options": normalized_options,
                }
            )
        decision = adapter.supports(context, request)
        if not decision.supported:
            missing = (
                f"; missing dependencies={decision.required_dependencies}"
                if decision.required_dependencies
                else ""
            )
            raise ValueError(
                f"Explainability adapter {adapter_id!r} does not support this "
                f"request: {decision.reason}{missing}"
            )
        return ExplainabilityPlan(
            request=request,
            adapter_id=adapter_id,
            adapter=adapter,
            decision=decision,
            resource_requirements=self.preflight_limits(
                request,
                input_rows=0,
                output_count=output_count,
            ),
        )


__all__ = ["ExplainabilityPlan", "ExplainabilityPlanner"]
