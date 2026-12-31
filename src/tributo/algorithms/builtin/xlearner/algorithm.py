"""Five-stage distributed X-Learner using the official boosting StageRunner."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, cast

from tributo._common.immutable import deep_thaw
from tributo._common.ray_options import native_options
from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    AlgorithmExecutionError,
    EnvironmentSpec,
    ResolvedAlgorithmPlan,
    ResultPolicy,
    WorkerResources,
)
from tributo.algorithms.builtin.xgboost import XGBoostStageRunner
from tributo.algorithms.builtin.xlearner.metrics import (
    CATE_COLUMN,
    CONTRIBUTION_COLUMN,
    IDENTITY_COLUMN,
    MU0_COLUMN,
    MU1_COLUMN,
    OUTCOME_COLUMN,
    QUADRANT_COLUMN,
    TREATMENT_COLUMN,
    evaluate_xlearner_dataset,
)
from tributo.algorithms.builtin.xlearner.model import STAGES, XLearnerModel
from tributo.algorithms.spi import FrameworkNativeAlgorithm
from tributo.integrations.algorithm_runtimes.ray_data_config import split_dataset_rows
from tributo.training.features.ray_execution import prepare_ray_roles
from tributo.training.features.ray_preprocessing import (
    RayFittedPreprocessing,
    RayPreprocessingSpec,
)

_STAGE_LABEL = "__tributo_xlearner_label"


def _validate_treatment_batch(batch: object, *, treatment_name: str) -> object:
    """Reject missing, non-finite, or non-binary treatment values."""
    import numpy as np

    frame = cast(Any, batch)
    if treatment_name not in frame.columns:
        raise ValueError(f"treatment column {treatment_name!r} is missing")
    try:
        treatment = frame[treatment_name].to_numpy(dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            "X-Learner treatment values must be numeric binary values"
        ) from error
    if not np.isfinite(treatment).all():
        raise ValueError("X-Learner treatment values must be finite")
    if not np.isin(treatment, (0.0, 1.0)).all():
        raise ValueError("X-Learner treatment values must be exactly 0 or 1")
    normalized = frame.copy()
    normalized[treatment_name] = treatment.astype(np.int8)
    return normalized


def _lossless_folds(
    dataset: object,
    treatment_name: str,
    fold_count: int,
    *,
    seed: int,
    options: Mapping[str, Any] | None = None,
) -> tuple[tuple[object, object], ...]:
    """Create stratified folds as separate treated/control datasets."""
    from ray.data.expressions import col

    options = options or {}

    def group(value: int, shuffle_seed: int) -> Any:
        return (
            cast(Any, dataset)
            .filter(
                **native_options(
                    "x_learner.fold_filter",
                    options.get("fold_filter", {}),
                    {"expr": col(treatment_name) == value},
                    owned=("expr", "fn", "fn_args", "fn_kwargs"),
                )
            )
            .random_shuffle(
                **native_options(
                    "x_learner.random_shuffle",
                    options.get("random_shuffle", {}),
                    {"seed": shuffle_seed},
                    owned=("seed",),
                )
            )
            .materialize()
        )

    treated = group(1, seed)
    control = group(0, seed + 1)
    treated_rows = int(treated.count())
    control_rows = int(control.count())
    if treated_rows < fold_count or control_rows < fold_count:
        raise AlgorithmExecutionError(
            "X-Learner cross-fitting requires treated and control rows in every fold"
        )
    treated_folds = split_dataset_rows(
        treated, treated_rows, fold_count, remainder_first=True
    )
    control_folds = split_dataset_rows(
        control, control_rows, fold_count, remainder_first=True
    )
    return tuple(
        (treated_folds[index], control_folds[index]) for index in range(fold_count)
    )


def _label_batch(
    batch: object,
    *,
    feature_names: tuple[str, ...],
    label_name: str,
) -> object:
    frame = cast(Any, batch)
    result = frame.loc[:, list(feature_names)].copy()
    result[_STAGE_LABEL] = frame[label_name].to_numpy()
    return result


def _check_execution_environment(
    environment: EnvironmentSpec,
    expected_versions: Mapping[str, str],
    expected_xgboost: dict[str, str],
) -> None:
    from tributo.algorithms import validate_worker_environment
    from tributo.algorithms.builtin.xgboost.dependency import validate_xgboost

    validate_xgboost(expected_xgboost)
    if validate_worker_environment(environment) != dict(expected_versions):
        raise AlgorithmExecutionError(
            "X-Learner data worker environment differs from driver"
        )


def _pseudo_batch(
    batch: object,
    *,
    feature_names: tuple[str, ...],
    outcome_name: str,
    booster_raw: bytes,
    treated: bool,
    environment: EnvironmentSpec,
    expected_versions: Mapping[str, str],
    expected_xgboost: dict[str, str],
) -> object:
    _check_execution_environment(environment, expected_versions, expected_xgboost)
    import numpy as np
    import xgboost

    frame = cast(Any, batch)
    features = frame.loc[:, list(feature_names)]
    booster = xgboost.Booster()
    booster.load_model(bytearray(booster_raw))
    prediction = booster.predict(xgboost.DMatrix(features.to_numpy()))
    observed = frame[outcome_name].to_numpy(dtype=np.float64)
    result = features.copy()
    result[_STAGE_LABEL] = observed - prediction if treated else prediction - observed
    return result


def _score_batch(
    batch: object,
    *,
    feature_names: tuple[str, ...],
    identity_name: str,
    treatment_name: str,
    outcome_name: str,
    booster_raw: Mapping[str, bytes],
    response_threshold: float,
    propensity_clip: tuple[float, float],
    treatment_ratio: float,
    environment: EnvironmentSpec,
    expected_versions: Mapping[str, str],
    expected_xgboost: dict[str, str],
) -> dict[str, object]:
    _check_execution_environment(environment, expected_versions, expected_xgboost)
    import numpy as np

    frame = cast(Any, batch)
    model = XLearnerModel.from_raw(
        booster_raw,
        feature_names=feature_names,
        response_threshold=response_threshold,
        propensity_clip=propensity_clip,
    )
    prediction = model.predict(frame.loc[:, list(feature_names)].to_numpy())
    treatment = frame[treatment_name].to_numpy(dtype=np.int8)
    outcome = frame[outcome_name].to_numpy(dtype=np.float64)
    contribution = outcome * (treatment == 1) - (
        outcome * (treatment == 0) * treatment_ratio
    )
    return {
        IDENTITY_COLUMN: frame[identity_name].to_numpy(),
        TREATMENT_COLUMN: treatment,
        OUTCOME_COLUMN: outcome,
        MU0_COLUMN: prediction.mu0,
        MU1_COLUMN: prediction.mu1,
        CATE_COLUMN: prediction.cate,
        QUADRANT_COLUMN: prediction.quadrant,
        CONTRIBUTION_COLUMN: contribution,
    }


@dataclass(frozen=True)
class XLearnerResult:
    booster_raw: Mapping[str, bytes]
    stage_evidence: Mapping[str, Mapping[str, object]]
    feature_names: tuple[str, ...]
    response_threshold: float
    propensity_clip: tuple[float, float]
    metrics: Mapping[str, object]
    composition_digest: str
    preprocessing: RayFittedPreprocessing | None = None


class _XLearnerDriver:
    def __init__(
        self,
        *,
        plan: ResolvedAlgorithmPlan,
        dataset: object,
        preprocessing_input: object | None = None,
    ) -> None:
        self.plan = plan
        self.dataset = dataset
        self.preprocessing_input = preprocessing_input

    def fit(self) -> XLearnerResult:
        from tributo.algorithms import validate_worker_environment
        from tributo.algorithms.builtin.xgboost.dependency import validate_xgboost

        expected_xgboost = validate_xgboost()
        expected_versions = validate_worker_environment(self.plan.environment)
        config = self.plan.algorithm_config
        data = cast(Mapping[str, Any], config["data"])
        model = cast(Mapping[str, Any], config["model"])
        training = cast(Mapping[str, Any], config["training"])
        ray_config = cast(Mapping[str, Any], config["ray"])
        features = tuple(str(name) for name in data["feature_columns"])
        treatment_name = str(data["treatment_col"])
        outcome_name = str(data["outcome_col"])
        identity_name = str(data["identity_col"])
        raw_features = features
        preprocess = self.plan.preprocessing
        spec = (
            RayPreprocessingSpec.model_validate(deep_thaw(preprocess))
            if preprocess is not None and preprocess.get("kind") == "ray_data"
            else None
        )

        def preprocess_scope(
            roles: Mapping[str, Any],
        ) -> tuple[dict[str, Any], RayFittedPreprocessing]:
            assert spec is not None
            return prepare_ray_roles(
                roles,
                spec,
                raw_columns=raw_features,
                label=outcome_name,
                invocation={spec.reference: self.preprocessing_input}
                if spec.reference
                else {},
            )

        options = self.plan.ray_options.get("x_learner", {})

        def xlearner_batch_options(
            role: str, arguments: dict[str, Any]
        ) -> dict[str, Any]:
            return native_options(
                "x_learner." + role,
                options.get(role, {}),
                {"batch_format": "pandas", "fn_kwargs": arguments},
                owned=("fn", "fn_args", "fn_kwargs", "udf_modifying_row_count"),
            )

        filter_options = native_options(
            "x_learner.filter",
            options.get("filter", {}),
            owned=("fn", "expr", "fn_args", "fn_kwargs"),
        )
        dataset = cast(Any, self.dataset)
        dataset = dataset.map_batches(
            _validate_treatment_batch,
            **xlearner_batch_options("validate", {"treatment_name": treatment_name}),
        )
        treated = dataset.filter(lambda row: row[treatment_name] == 1, **filter_options)
        control = dataset.filter(lambda row: row[treatment_name] == 0, **filter_options)
        treated_rows = int(treated.count())
        control_rows = int(control.count())
        rows = treated_rows + control_rows
        fold_count = int(training.get("cross_fit_folds", 5))
        if fold_count < 2 or fold_count > 20:
            raise AlgorithmConfigurationError(
                "training.cross_fit_folds must be between 2 and 20"
            )
        if treated_rows < max(
            self.plan.runtime.worker_count, fold_count
        ) or control_rows < max(self.plan.runtime.worker_count, fold_count):
            raise AlgorithmExecutionError(
                "X-Learner treatment groups are too small for worker and fold coverage"
            )
        if rows < fold_count * 2:
            raise AlgorithmExecutionError(
                "X-Learner cross-fitting requires one treated and control row per fold"
            )
        folds = _lossless_folds(
            dataset,
            treatment_name,
            fold_count,
            seed=int(training.get("seed", 7)),
            options=options,
        )
        runner = XGBoostStageRunner(
            worker_count=self.plan.runtime.worker_count,
            resources_per_worker=WorkerResources(
                num_cpus=self.plan.runtime.num_cpus,
                num_gpus=self.plan.runtime.num_gpus,
                custom=self.plan.runtime.custom_resources,
                memory_bytes=self.plan.runtime.memory_bytes,
            ),
            storage_path=str(ray_config["storage_path"]),
            input_binding_digest=self.plan.primary_input_descriptor.binding_digest,
            ray_options=self.plan.ray_options,
            environment=self.plan.environment,
        )

        def pseudo(source: Any, booster_raw: bytes, *, treated: bool) -> Any:
            return source.map_batches(
                _pseudo_batch,
                **xlearner_batch_options(
                    "pseudo",
                    {
                        "feature_names": features,
                        "outcome_name": outcome_name,
                        "booster_raw": booster_raw,
                        "environment": self.plan.environment,
                        "expected_versions": expected_versions,
                        "expected_xgboost": expected_xgboost,
                        "treated": treated,
                    },
                ),
            )

        def labelled(source: object, label: str) -> object:
            return cast(Any, source).map_batches(
                _label_batch,
                **xlearner_batch_options(
                    "label", {"feature_names": features, "label_name": label}
                ),
            )

        outcome_params = dict(cast(Mapping[str, object], model.get("outcome", {})))
        outcome_params.setdefault("objective", "reg:squarederror")
        effect_params = dict(cast(Mapping[str, object], model.get("effect", {})))
        effect_params.setdefault("objective", "reg:squarederror")
        propensity_params = dict(
            cast(Mapping[str, object], model.get("propensity", {}))
        )
        propensity_params.setdefault("objective", "binary:logistic")
        rounds = int(training.get("num_rounds", 10))
        clip_value = training.get("propensity_clip", (0.01, 0.99))
        propensity_clip = (float(clip_value[0]), float(clip_value[1]))
        response_threshold = float(training.get("response_threshold", 0.5))
        treatment_ratio = treated_rows / control_rows
        scored_folds: list[object] = []
        stage_folds: dict[str, list[dict[str, object]]] = {name: [] for name in STAGES}
        stage_digests: dict[str, list[str]] = {name: [] for name in STAGES}
        for fold_index, (heldout_treated, heldout_control) in enumerate(folds):
            training_parts = folds[:fold_index] + folds[fold_index + 1 :]
            train_treated_parts = tuple(part[0] for part in training_parts)
            train_control_parts = tuple(part[1] for part in training_parts)
            train_treated = cast(Any, train_treated_parts[0])
            train_control = cast(Any, train_control_parts[0])
            if len(training_parts) > 1:
                train_treated = train_treated.union(*train_treated_parts[1:])
                train_control = train_control.union(*train_control_parts[1:])
            train_data = train_treated.union(train_control)
            heldout_data = cast(Any, heldout_treated).union(heldout_control)
            train_treated_rows = int(train_treated.count())
            train_control_rows = int(train_control.count())
            heldout_treated_rows = int(cast(Any, heldout_treated).count())
            heldout_control_rows = int(cast(Any, heldout_control).count())
            if (
                train_treated_rows < self.plan.runtime.worker_count
                or train_control_rows < self.plan.runtime.worker_count
                or heldout_treated_rows < 1
                or heldout_control_rows < 1
            ):
                raise AlgorithmExecutionError(
                    "X-Learner cross-fitting fold lacks treatment/control overlap"
                )
            if spec is not None:
                transformed, fold_state = preprocess_scope(
                    {
                        "train": train_data,
                        "treated": train_treated,
                        "control": train_control,
                        "heldout": heldout_data,
                    }
                )
                train_data = transformed["train"]
                train_treated = transformed["treated"]
                train_control = transformed["control"]
                heldout_data = transformed["heldout"]
                features = fold_state.output_columns
            stages = {}
            stages["mu0"] = runner.fit(
                f"fold-{fold_index}-mu0",
                labelled(train_control, outcome_name),
                feature_names=features,
                label_name=_STAGE_LABEL,
                params=outcome_params,
                num_boost_round=rounds,
            )
            stages["mu1"] = runner.fit(
                f"fold-{fold_index}-mu1",
                labelled(train_treated, outcome_name),
                feature_names=features,
                label_name=_STAGE_LABEL,
                params=outcome_params,
                num_boost_round=rounds,
            )
            tau0_data = pseudo(train_control, stages["mu1"].booster_raw, treated=False)
            tau1_data = pseudo(train_treated, stages["mu0"].booster_raw, treated=True)
            stages["tau0"] = runner.fit(
                f"fold-{fold_index}-tau0",
                tau0_data,
                feature_names=features,
                label_name=_STAGE_LABEL,
                params=effect_params,
                num_boost_round=rounds,
            )
            stages["tau1"] = runner.fit(
                f"fold-{fold_index}-tau1",
                tau1_data,
                feature_names=features,
                label_name=_STAGE_LABEL,
                params=effect_params,
                num_boost_round=rounds,
            )
            stages["propensity"] = runner.fit(
                f"fold-{fold_index}-propensity",
                labelled(train_data, treatment_name),
                feature_names=features,
                label_name=_STAGE_LABEL,
                params=propensity_params,
                num_boost_round=rounds,
            )
            raw = {name: stages[name].booster_raw for name in STAGES}
            scored_folds.append(
                heldout_data.map_batches(
                    _score_batch,
                    **xlearner_batch_options(
                        "score",
                        {
                            "feature_names": features,
                            "identity_name": identity_name,
                            "treatment_name": treatment_name,
                            "outcome_name": outcome_name,
                            "booster_raw": raw,
                            "environment": self.plan.environment,
                            "expected_versions": expected_versions,
                            "expected_xgboost": expected_xgboost,
                            "response_threshold": response_threshold,
                            "propensity_clip": propensity_clip,
                            "treatment_ratio": treatment_ratio,
                        },
                    ),
                )
            )
            for name in STAGES:
                evidence = dict(cast(Mapping[str, object], stages[name].evidence))
                evidence["heldout_rows"] = heldout_treated_rows + heldout_control_rows
                evidence["fold_index"] = fold_index
                stage_folds[name].append(evidence)
                stage_digests[name].append(
                    str(
                        cast(Mapping[str, Any], stages[name].evidence["state"])[
                            "global_model_digest"
                        ]
                    )
                )
        oof_scores = cast(Any, scored_folds[0]).union(*scored_folds[1:])
        metrics = evaluate_xlearner_dataset(
            oof_scores,
            rows=rows,
            treated_rows=treated_rows,
            control_rows=control_rows,
            fold_count=fold_count,
            options=options,
        )

        final_state = None
        if spec is not None:
            transformed, final_state = preprocess_scope(
                {"train": dataset, "treated": treated, "control": control}
            )
            dataset, treated, control = (
                transformed["train"],
                transformed["treated"],
                transformed["control"],
            )
            features = final_state.output_columns
        final_stages = {}
        final_stages["mu0"] = runner.fit(
            "final-mu0",
            labelled(control, outcome_name),
            feature_names=features,
            label_name=_STAGE_LABEL,
            params=outcome_params,
            num_boost_round=rounds,
        )
        final_stages["mu1"] = runner.fit(
            "final-mu1",
            labelled(treated, outcome_name),
            feature_names=features,
            label_name=_STAGE_LABEL,
            params=outcome_params,
            num_boost_round=rounds,
        )
        final_tau0_data = pseudo(
            control, final_stages["mu1"].booster_raw, treated=False
        )
        final_tau1_data = pseudo(treated, final_stages["mu0"].booster_raw, treated=True)
        final_stages["tau0"] = runner.fit(
            "final-tau0",
            final_tau0_data,
            feature_names=features,
            label_name=_STAGE_LABEL,
            params=effect_params,
            num_boost_round=rounds,
        )
        final_stages["tau1"] = runner.fit(
            "final-tau1",
            final_tau1_data,
            feature_names=features,
            label_name=_STAGE_LABEL,
            params=effect_params,
            num_boost_round=rounds,
        )
        final_stages["propensity"] = runner.fit(
            "final-propensity",
            labelled(dataset, treatment_name),
            feature_names=features,
            label_name=_STAGE_LABEL,
            params=propensity_params,
            num_boost_round=rounds,
        )
        final_raw = {name: final_stages[name].booster_raw for name in STAGES}
        final_digests = {
            name: str(
                cast(Mapping[str, Any], final_stages[name].evidence["state"])[
                    "global_model_digest"
                ]
            )
            for name in STAGES
        }
        stage_evidence = {
            name: {
                "workers": final_stages[name].evidence["workers"],
                "state": final_stages[name].evidence["state"],
                "input_complete": True,
                "expected_training_rows": final_stages[name].row_count,
                "evaluation_cross_fit_folds": stage_folds[name],
                "final_fit": dict(final_stages[name].evidence),
            }
            for name in STAGES
        }
        composition_digest = hashlib.sha256(
            json.dumps(
                {
                    "cross_fit": stage_digests,
                    "final": final_digests,
                    "features": features,
                    "propensity_clip": propensity_clip,
                    "response_threshold": response_threshold,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        return XLearnerResult(
            booster_raw=final_raw,
            stage_evidence=stage_evidence,
            feature_names=features,
            response_threshold=response_threshold,
            propensity_clip=propensity_clip,
            metrics=metrics,
            composition_digest=composition_digest,
            preprocessing=final_state,
        )


class DistributedXLearner(FrameworkNativeAlgorithm):
    supports_cpu_io = True

    def __init__(self, plan: ResolvedAlgorithmPlan) -> None:
        self.plan = plan
        self._preprocessing_input: object | None = None

    def bind_cross_fitted_preprocessing(self, preprocessing_input: object) -> None:
        self._preprocessing_input = preprocessing_input

    def validate_environment(self) -> None:
        try:
            from tributo.algorithms.builtin.xgboost.dependency import validate_xgboost

            validate_xgboost()
            import xgboost
        except ImportError as exc:
            raise AlgorithmConfigurationError("X-Learner requires XGBoost") from exc
        if not xgboost.__version__:
            raise AlgorithmConfigurationError("X-Learner environment is invalid")

    def bind_datasets(self, datasets: Mapping[str, object]) -> Mapping[str, object]:
        if len(datasets) != 1:
            raise AlgorithmConfigurationError("X-Learner requires one Dataset")
        dataset = next(iter(datasets.values()))
        data = cast(Mapping[str, Any], self.plan.algorithm_config["data"])
        features = tuple(data["feature_columns"])
        required = (
            *features,
            str(data["treatment_col"]),
            str(data["outcome_col"]),
            str(data["identity_col"]),
        )
        binding = self.plan.primary_input_binding
        if set(binding.feature_names) != set(required) - {str(data["outcome_col"])}:
            raise AlgorithmConfigurationError("X-Learner InputBinding columns drifted")
        if binding.label_name != data["outcome_col"]:
            raise AlgorithmConfigurationError("X-Learner outcome label drifted")
        return {"train": cast(Any, dataset).select_columns(list(required))}

    def build_trainer(
        self, config: Mapping[str, Any], datasets: Mapping[str, object]
    ) -> object:
        del config
        return _XLearnerDriver(
            plan=self.plan,
            dataset=datasets["train"],
            preprocessing_input=self._preprocessing_input,
        )

    def _fit(
        self,
        config: Mapping[str, Any],
        datasets: Mapping[str, object],
        expected_role_rows: Mapping[str, int],
        fit_trainer: Callable[[object], object],
    ) -> object:
        result = super()._fit(config, datasets, expected_role_rows, fit_trainer)
        distribution = self.plan.distribution_spec
        if (
            distribution is not None
            and distribution.result_policy is ResultPolicy.FIT_ONLY
        ):
            if not isinstance(result, XLearnerResult):
                raise AlgorithmExecutionError("X-Learner returned an invalid result")
            status = cast(Mapping[str, str], result.metrics["metric_status"])
            metrics = {
                f"oof-{name}": result.metrics[name]
                for name in ("auuc", "qini")
                if status.get(name) == "ok"
            }
            if "oof-auuc" in metrics:
                normalization = cast(
                    Mapping[str, float], result.metrics["normalization"]
                )
                if normalization["full_cohort_gain"] < 0:
                    # Tune maximizes gain area even when OOF normalization reverses it.
                    metrics["oof-auuc"] = -cast(float, metrics["oof-auuc"])
            result = replace(result, metrics=metrics)
        return result

    def collect_evidence(self, result: object) -> Mapping[str, Any]:
        if not isinstance(result, XLearnerResult):
            raise AlgorithmExecutionError("X-Learner returned an invalid result")
        return {
            "stages": dict(result.stage_evidence),
            "composition_digest": result.composition_digest,
        }

    def checkpoint_source(self, result: object) -> object:
        if not isinstance(result, XLearnerResult):
            raise AlgorithmExecutionError("X-Learner checkpoint result is invalid")
        return result


def create_algorithm(
    *,
    plan: ResolvedAlgorithmPlan,
    implementation: object,
    artifacts: tuple[object, ...],
) -> DistributedXLearner:
    del artifacts
    if implementation is not DistributedXLearner:
        raise AlgorithmConfigurationError("X-Learner implementation drifted")
    return DistributedXLearner(plan)


__all__ = ["DistributedXLearner", "XLearnerResult", "create_algorithm"]
