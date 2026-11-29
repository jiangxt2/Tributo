"""Causal inference domain value types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tributo.util.annotations import PublicAPI

# ── Causal domain types ──────────────────────────────────────────────────────


@PublicAPI(stability="beta")
@dataclass
class CausalGraph:
    """Identified causal graph.

    Attributes:
        treatment: Treatment variable name.
        outcome: Outcome variable name.
        confounders: Confounder variable names.
        instruments: Instrumental variable names (optional).
        edges: Inferred causal edges as ``(source, target)`` tuples.
        graph_description: Human-readable description of the DAG.
    """

    treatment: str
    outcome: str
    confounders: list[str] = field(default_factory=list)
    instruments: list[str] = field(default_factory=list)
    edges: list[tuple[str, str]] = field(default_factory=list)
    graph_description: str = ""


@PublicAPI(stability="beta")
@dataclass
class CausalEffect:
    """Estimated causal effect.

    Attributes:
        method: Estimation method (e.g. ``"backdoor.linear_regression"``).
        estimand: The estimand expression.
        estimate_value: Point estimate.
        ci_lower: Lower bound of the confidence interval.
        ci_upper: Upper bound of the confidence interval.
        p_value: P-value of the estimate.
        interpretation: Human-readable interpretation.
        metadata: Additional estimator-specific metadata.
    """

    method: str
    estimand: str = ""
    estimate_value: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    p_value: float | None = None
    interpretation: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@PublicAPI(stability="beta")
@dataclass
class RefutationResult:
    """Result of a refutation test.

    Attributes:
        method: Refutation method (e.g. ``"placebo_treatment_refuter"``).
        passed: Whether the estimate survived refutation.
        new_effect: Estimated effect after refutation.
        p_value: P-value of the refutation test.
        interpretation: Human-readable interpretation.
    """

    method: str
    passed: bool
    new_effect: float = 0.0
    p_value: float | None = None
    interpretation: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
