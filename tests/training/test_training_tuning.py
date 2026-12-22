"""Contracts for tuning as part of formal training."""

from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
from ray.data.preprocessors import StandardScaler
from ray.tune import Result

from tributo.algorithms.api import (
    AlgorithmOperation,
    AlgorithmRequest,
    ExecutionProfile,
    ExecutionRequest,
    InputBinding,
    InputBindingSet,
)
from tributo.algorithms.builtin.lightgbm.lightgbm_descriptor import LIGHTGBM_DESCRIPTOR
from tributo.algorithms.builtin.xgboost.descriptor import XGBOOST_DESCRIPTOR
from tributo.algorithms.core.dispatcher import AlgorithmDispatcher
from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
from tributo.exceptions import JobConfigurationError, TrainingTuningError
from tributo.training import TrainingTuningConfig
from tributo.training.features.ray_preprocessing import RayPreprocessorState
from tributo.training.portable_tune import _TRAINING_COMPLETED, PortableTuneRunner
from tributo.training.training_tuning import tune_training_request


def _trial(
    value: object,
    *,
    depth: int = 3,
    metric: str = "loss",
    completed: bool = True,
    done: bool = True,
    error: Exception | None = None,
) -> Result:
    return Result(
        checkpoint=None,
        path="/tmp/trial",
        metrics={
            "config": {"model.max_depth": depth},
            metric: value,
            "done": done,
            _TRAINING_COMPLETED: completed,
            "trial_id": f"trial-{depth}",
        },
        error=error,
    )


@pytest.fixture
def request_spec() -> ExecutionRequest:
    return ExecutionRequest(
        AlgorithmRequest(
            "xgboost",
            AlgorithmOperation.FIT,
            InputBinding("train", "test.resolver", "source", ("feature",)),
        ),
        ExecutionProfile.LOCAL,
        2,
    )


def test_disabled_tuning_reuses_formal_execution(
    request_spec: ExecutionRequest,
) -> None:
    dispatcher = AlgorithmDispatcher(Mock(), Mock())
    request = replace(request_spec, tuning=TrainingTuningConfig(enabled=False))
    context = InputExecutionContext({})
    with (
        patch.object(dispatcher, "execute_plan") as formal,
        patch("tributo.training.training_tuning.tune_training_request") as tune,
    ):
        assert dispatcher.execute(request, context) is formal.return_value
    tune.assert_not_called()
    formal.assert_called_once()


def test_ineligible_search_never_enters_formal_training(
    request_spec: ExecutionRequest,
) -> None:
    planner = Mock()
    planner.plan.return_value.implementation = (
        XGBOOST_DESCRIPTOR.registration.implementation
    )
    runtime = Mock(open=Mock(return_value=nullcontext()))
    dispatcher = AlgorithmDispatcher(planner, Mock(), runtime_manager=runtime)
    metric = "train-logloss"
    request = replace(
        request_spec,
        profile=ExecutionProfile.CLUSTER,
        algorithm_request=replace(
            request_spec.algorithm_request,
            algorithm_config={"model": {"max_depth": 6, "eval_metric": ["logloss"]}},
        ),
        tuning=TrainingTuningConfig(
            enabled=True,
            metric=metric,
            search_space={"model.max_depth": {"type": "grid_search", "values": [3, 5]}},
        ),
    )
    ineligible = [
        _trial(0.1, depth=3, metric=metric, completed=False),
        _trial(float("nan"), depth=5, metric=metric),
    ]
    with (
        patch.object(dispatcher, "execute_plan") as formal,
        patch(
            "tributo.training.training_tuning._registry.distributed_descriptor",
            return_value=XGBOOST_DESCRIPTOR,
        ),
        patch.object(PortableTuneRunner, "run", return_value=ineligible) as tune,
        pytest.raises(TrainingTuningError, match="no eligible trial"),
    ):
        dispatcher.execute(request, InputExecutionContext({}))
    tune.assert_called_once()
    formal.assert_not_called()


def test_isolates_trial_inputs_and_preserves_formal_settings(
    request_spec: ExecutionRequest,
) -> None:
    preprocessing_state = RayPreprocessorState.capture(StandardScaler(["feature"]))
    original = replace(
        request_spec,
        profile=ExecutionProfile.CLUSTER,
        tuning=TrainingTuningConfig(
            enabled=True,
            metric="validation-logloss",
            search_space={"model.max_depth": {"type": "grid_search", "values": [3]}},
        ),
        algorithm_request=replace(
            request_spec.algorithm_request,
            preprocessing={
                "kind": "ray_data",
                "reference": "feature-preprocessor",
                "reference_sha256": preprocessing_state.digest,
            },
            input_binding=InputBindingSet(
                tuple(
                    InputBinding(role, "test.resolver", role, ("feature",))
                    for role in ("train", "validation", "test")
                )
            ),
            algorithm_config={
                "model": {
                    "max_depth": 6,
                    "learning_rate": 0.2,
                    "eval_metric": ["logloss"],
                },
                "training": {"num_rounds": 3},
                "ray": {"storage_path": "/checkpoints"},
            },
        ),
    )
    values = {
        "train": object(),
        "validation": object(),
        "test": object(),
        "feature-preprocessor": preprocessing_state,
        "unused": object(),
    }
    plan = Mock(implementation=XGBOOST_DESCRIPTOR.registration.implementation)
    report = _trial(0.3)
    assert report.metrics is not None
    report.metrics["validation-logloss"] = 0.3
    runtime = Mock(open=Mock(return_value=nullcontext()))

    with (
        patch(
            "tributo.training.training_tuning._registry.distributed_descriptor",
            return_value=XGBOOST_DESCRIPTOR,
        ),
        patch("tributo.training.training_tuning.PortableTuneRunner") as runner,
    ):
        runner.return_value.run.return_value = [report]
        with tune_training_request(
            original,
            plan,
            InputExecutionContext(values),
            InputResolutionContext(values=values),
            runtime,
        ) as (selected, summary):
            assert (
                runner.return_value.run.call_args.kwargs["trainer_owns_workers"] is True
            )
            arguments = runner.call_args.args
            assert arguments[1].tuning is None
            assert set(arguments[4].values) == {
                "train",
                "validation",
                "feature-preprocessor",
            }
            assert arguments[4].values["feature-preprocessor"] is preprocessing_state
            assert set(arguments[5].values) == {"train", "validation"}
            assert (
                selected.algorithm_request.input_bindings
                == original.algorithm_request.input_bindings
            )
            assert (
                selected.algorithm_request.algorithm_config["model"]["max_depth"] == 3
            )
            assert (
                selected.algorithm_request.algorithm_config["model"]["learning_rate"]
                == 0.2
            )
            assert (
                selected.algorithm_request.algorithm_config["ray"]["storage_path"]
                == "/checkpoints"
            )
            assert (
                original.algorithm_request.algorithm_config["model"]["max_depth"] == 6
            )
            assert summary["trial_id"] == "trial-3"


def test_rejects_lightgbm_before_starting_automatic_search(
    request_spec: ExecutionRequest,
) -> None:
    request = replace(
        request_spec,
        algorithm_request=replace(request_spec.algorithm_request, algorithm="lightgbm"),
        tuning=TrainingTuningConfig(
            enabled=True,
            search_space={"model.num_leaves": {"type": "choice", "values": [8]}},
        ),
    )
    plan = Mock(implementation=LIGHTGBM_DESCRIPTOR.registration.implementation)
    runtime = Mock()

    with (
        patch(
            "tributo.training.training_tuning._registry.distributed_descriptor",
            return_value=LIGHTGBM_DESCRIPTOR,
        ),
        patch("tributo.training.training_tuning.PortableTuneRunner") as runner,
        pytest.raises(
            JobConfigurationError,
            match="automatic training tuning is not supported for lightgbm",
        ),
    ):
        with tune_training_request(
            request, plan, InputExecutionContext({}), None, runtime
        ):
            pytest.fail("LightGBM automatic tuning must not enter the workflow")

    runner.assert_not_called()
    runtime.open.assert_not_called()
