"""Compile ordered Studio operations to SDK contracts. Only Preview uses sample statistics."""

import math
from collections import Counter
from typing import Literal

import numpy as np
import pyarrow as pa
from pydantic import Field, model_validator

from tributo.data.transform_ir import TransformPipeline
from tributo.training.features.ray_preprocessing import RayPreprocessingSpec

from .connections import Selection
from .dataset_preview import apply_step, scalar
from .tributo_platform_worker.contracts import (
    Identifier,
    Name,
    PlatformError,
    PlatformModel,
)

Operator = Literal[
    "eq",
    "ne",
    "lt",
    "lte",
    "gt",
    "gte",
    "between",
    "in",
    "null",
    "not_null",
    "select",
    "drop",
    "rename",
    "cast",
    "fill",
    "limit",
    "SimpleImputer",
    "StandardScaler",
    "MinMaxScaler",
    "MaxAbsScaler",
    "RobustScaler",
    "Normalizer",
    "OrdinalEncoder",
    "OneHotEncoder",
]
FEATURES = {
    "SimpleImputer",
    "StandardScaler",
    "MinMaxScaler",
    "MaxAbsScaler",
    "RobustScaler",
    "Normalizer",
    "OrdinalEncoder",
    "OneHotEncoder",
}
FILTERS = {"eq", "ne", "lt", "lte", "gt", "gte", "between", "in", "null", "not_null"}


class Step(PlatformModel):
    op: Operator
    columns: list[Identifier] = Field(default_factory=list, max_length=128)
    value: str = Field(default="", max_length=2048)
    upper: str = Field(default="", max_length=256)
    enabled: bool = Field(default=True, strict=True)


class Definition(PlatformModel):
    name: Name
    connection: Selection
    columns: list[Identifier] = Field(min_length=1, max_length=128)
    steps: list[Step] = Field(default_factory=list, max_length=64)
    features: list[Identifier] = Field(default_factory=list, max_length=128)
    label: Identifier | None = None
    identity: Identifier | None = None
    treatment: Identifier | None = None
    sample_weight: Identifier | None = None

    @model_validator(mode="after")
    def unique_names(self):
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("Duplicate input columns.")
        roles = [
            *self.features,
            *(
                v
                for v in (self.label, self.identity, self.treatment, self.sample_weight)
                if v
            ),
        ]
        if len(set(roles)) != len(roles):
            raise ValueError("Do not reuse a feature as another role.")
        return self


def _operation(step, schema):
    op, cols, value = step.op, step.columns, step.value
    if op == "limit":
        return {"type": "limit", "count": int(value)}
    if op in ("select", "drop"):
        return {"type": op + "_columns", "columns": cols}
    (column,) = cols
    if op == "rename":
        from .dataset_preview import IDENT

        if not IDENT.fullmatch(value) or value in schema.names:
            raise ValueError
        return {
            "type": "rename_columns",
            "renames": [{"source": column, "target": value}],
        }
    if op == "cast":
        if value not in ("float32", "float64", "int32", "int64", "string", "bool"):
            raise ValueError
        return {
            "type": "cast_column",
            "column": column,
            "target_type": str(pa.type_for_alias(value)),
        }
    item = {"column": column}
    if op in ("null", "not_null"):
        return {**item, "type": "filter_" + op}
    typ = schema.field(column).type
    if op == "in":
        return {
            **item,
            "type": "filter_isin",
            "values": [scalar(x.strip(), typ) for x in value.split(",")],
        }
    number = scalar(value, typ)
    if op == "between":
        return {
            **item,
            "type": "filter_range",
            "low": number,
            "high": scalar(step.upper, typ),
        }
    item.update(value=number)
    if op in ("lt", "lte", "gt", "gte"):
        return {**item, "type": "filter_comparison", "operator": op}
    return {
        **item,
        "type": {"eq": "filter_eq", "ne": "filter_not_eq", "fill": "fill_null"}[op],
    }


def _feature(step):
    kwargs = {"columns": step.columns}
    if step.op == "SimpleImputer":
        if step.value not in ("mean", "most_frequent"):
            raise ValueError
        kwargs["strategy"] = step.value
    if step.op == "Normalizer":
        if step.value not in ("l1", "l2", "max"):
            raise ValueError
        kwargs["norm"] = step.value
    return {"name": step.op, "kwargs": kwargs}


def _sample_features(table, steps):
    # Bounded illustration only. Never persist or reuse these learned values.
    frame = table.to_pandas()
    for step in steps:
        cols = step.columns
        x = frame[cols]
        op = step.op
        if op == "SimpleImputer":
            replacement = x.mean() if step.value == "mean" else x.mode().iloc[0]
            frame[cols] = x.fillna(replacement)
        elif op in ("OneHotEncoder", "OrdinalEncoder"):
            for name in cols:
                if x[name].isna().any():
                    raise ValueError
                levels = sorted(x[name].unique())
                codes = x[name].map({key: i for i, key in enumerate(levels)})
                frame[name] = (
                    codes
                    if op == "OrdinalEncoder"
                    else [[int(i == k) for k in range(len(levels))] for i in codes]
                )
        elif op == "Normalizer":
            norm = np.linalg.norm(
                x.to_numpy(dtype=float),
                ord={"l1": 1, "l2": 2, "max": np.inf}[step.value],
                axis=1,
            )
            frame[cols] = x.div(np.where(norm == 0, 1, norm), axis=0)
        else:
            if op == "StandardScaler":
                offset, scale = x.mean(), x.std(ddof=0)
            elif op == "MinMaxScaler":
                offset, scale = x.min(), x.max() - x.min()
            elif op == "RobustScaler":
                offset, scale = x.median(), x.quantile(0.75) - x.quantile(0.25)
            else:
                offset, scale = 0, x.abs().max()
            frame[cols] = (x - offset) / scale.replace(0, 1)
    return pa.Table.from_pandas(frame, preserve_index=False)


def compile_plan(plan: Definition, table: pa.Table, preview: bool = False):
    if not set(plan.columns) <= set(table.column_names):
        raise PlatformError("Selected columns are no longer available.", 422)
    table = table.select(plan.columns)
    operations = []
    learning = []
    vector = set()
    numeric = set()
    for i, step in enumerate(plan.steps, 1):
        if not step.enabled:
            continue
        try:
            cols = step.columns
            if (
                (step.op != "limit" and not cols)
                or len(set(cols)) != len(cols)
                or not set(cols) <= set(table.column_names)
            ):
                raise ValueError
            if step.op in FILTERS and any(
                previous.enabled and previous.op not in FILTERS
                for previous in plan.steps[: i - 1]
            ):
                raise ValueError
            if step.op in FEATURES:
                if not set(cols) <= set(plan.features) or vector.intersection(cols):
                    raise ValueError
                if step.op not in ("OrdinalEncoder", "OneHotEncoder") and not (
                    step.op == "SimpleImputer" and step.value == "most_frequent"
                ):
                    for name in cols:
                        typ = table.schema.field(name).type
                        if name not in numeric and not (
                            pa.types.is_integer(typ)
                            or pa.types.is_floating(typ)
                            or pa.types.is_decimal(typ)
                        ):
                            raise ValueError
                if step.op == "OneHotEncoder":
                    vector.update(cols)
                elif step.op == "OrdinalEncoder":
                    numeric.update(cols)
                _feature(step)
                learning.append(step)
            else:
                if learning:
                    raise ValueError
                compiled = TransformPipeline.model_validate(
                    {"steps": [_operation(step, table.schema)]}
                ).steps[0]
                table = apply_step(table, compiled)
                if not table.num_columns:
                    raise ValueError
                operations.append(compiled)
        except (
            TypeError,
            ValueError,
            KeyError,
            OverflowError,
            ArithmeticError,
        ) as error:
            raise PlatformError(
                f"Invalid pipeline step {i} ({step.op}). Check columns, order and values.",
                422,
            ) from error
    mappings = [
        *plan.features,
        plan.label,
        plan.identity,
        plan.treatment,
        plan.sample_weight,
    ]
    if any(name and name not in table.column_names for name in mappings):
        raise PlatformError("Choose roles from the transformed columns.", 422)
    preprocessing = None
    if learning:
        preprocessing = RayPreprocessingSpec.model_validate(
            {
                "kind": "ray_data",
                "steps": [_feature(step) for step in learning],
                "output_columns": plan.features,
            }
        ).model_dump(mode="json", exclude_none=True)
        if preview and table.num_rows:
            try:
                table = _sample_features(table, learning)
            except Exception as exc:
                raise PlatformError(
                    "Cannot transform this sample. Check missing values and column types.",
                    422,
                ) from exc
    return TransformPipeline(steps=tuple(operations)), preprocessing, table


def schema(table):
    return [
        {"name": field.name, "type": str(field.type), "nullable": field.nullable}
        for field in table.schema
    ]


def _display(value):
    if isinstance(value, int) and abs(value) > 9007199254740991:
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (float, int, bool)):
        return value
    return str(value)[:160]


def summary(table):
    stats = []
    for name in table.column_names:
        values = [_display(x) for x in table[name].to_pylist()]
        present = [x for x in values if x is not None]
        if present and all(isinstance(x, (float, int)) for x in present):
            counts, edges = np.histogram(present, bins=8)
            distribution = [
                {"label": f"{a:.4g} – {b:.4g}", "count": int(n)}
                for a, b, n in zip(edges, edges[1:], counts)
            ]
        else:
            distribution = [
                {"label": str(k), "count": n}
                for k, n in Counter(present).most_common(8)
            ]
        outliers = None
        if len(present) >= 4 and all(type(v) in (int, float) for v in present):
            lo, hi = np.quantile(present, [0.25, 0.75])
            width = 1.5 * (hi - lo)
            outliers = int(sum(v < lo - width or v > hi + width for v in present))
        stats.append(
            {
                "name": name,
                "missing": len(values) - len(present),
                "distinct": len(set(present)),
                "outliers": outliers,
                "distribution": distribution,
            }
        )
    return {
        "schema": schema(table),
        "rows": [[_display(v) for v in row.values()] for row in table.to_pylist()],
        "stats": stats,
    }
