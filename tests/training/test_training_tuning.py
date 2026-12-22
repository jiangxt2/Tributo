"""Contracts for tuning as part of formal training."""

import os
import signal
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
from tributo.training.portable_tune import _TRAINING_COMPLETED
from tributo.training.training_tuning import (
    _interrupt_training_on_sigint,
    _select_trial,
    tune_training_request,
)


def _trial(
    value: object,
    *,
    depth: int = 3,
    completed: bool = True,
    done: bool = True,
    error: Exception | None = None,
) -> Result:
    return Result(
        checkpoint=None,
        path="/tmp/trial",
        metrics={
            "config": {"model.max_depth": depth},
            "loss": value,
            "done": done,
            _TRAINING_COMPLETED: completed,
            "trial_id": f"trial-{depth}",
        },
        error=error,
    )


@pytest.mark.parametrize("mode, winner", [("min", 3), ("max", 5)])
def test_selects_from_finite_completed_trials_only(mode: str, winner: int) -> None:
    results = [
        _trial(0.3),
        _trial(0.6, depth=5),
        _trial(0.0, completed=False),
        _trial(1.0, done=False),
        _trial(-1.0, error=RuntimeError("training failed")),
    ]
    result = _select_trial(results, "loss", mode, {"model.max_depth"})
    assert result == {
        "parameters": {"model.max_depth": winner},
        "metric": "loss",
        "mode": mode,
        "objective_value": 0.3 if mode == "min" else 0.6,
        "trial_id": f"trial-{winner}",
    }


@pytest.mark.parametrize(
    "metric", [None, True, "0.1", float("nan"), float("inf"), -float("inf")]
)
def test_rejects_unusable_final_objective(metric: object) -> None:
    with pytest.raises(TrainingTuningError, match="no eligible trial"):
        _select_trial([_trial(metric)], "loss", "min", {"model.max_depth"})


def test_sigint_interrupts_search_and_restores_process_settings() -> None:
    previous_handler = signal.getsignal(signal.SIGINT)
    previous_setting = os.environ.get("TUNE_DISABLE_SIGINT_HANDLER")
    with (
        pytest.raises(TrainingTuningError, match="interrupted"),
        _interrupt_training_on_sigint(),
    ):
        assert os.environ["TUNE_DISABLE_SIGINT_HANDLER"] == "1"
        signal.raise_signal(signal.SIGINT)
    assert signal.getsignal(signal.SIGINT) == previous_handler
    assert os.environ.get("TUNE_DISABLE_SIGINT_HANDLER") == previous_setting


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
    dispatcher = AlgorithmDispatcher(Mock(), Mock())
    request = replace(
        request_spec,
        tuning=TrainingTuningConfig(enabled=True, search_space={"depth": {}}),
    )
    with (
        patch.object(dispatcher, "execute_plan") as formal,
        patch(
            "tributo.training.training_tuning.tune_training_request",
            side_effect=TrainingTuningError("training tuning found no eligible trial"),
        ),
        pytest.raises(TrainingTuningError, match="no eligible trial"),
    ):
        dispatcher.execute(request, InputExecutionContext({}))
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
            match="automatic training tuning is not supported for LightGBM",
        ),
    ):
        with tune_training_request(
            request, plan, InputExecutionContext({}), None, runtime
        ):
            pytest.fail("LightGBM automatic tuning must not enter the workflow")

    runner.assert_not_called()
    runtime.open.assert_not_called()
