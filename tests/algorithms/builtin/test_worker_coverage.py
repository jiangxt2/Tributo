"""Exercise the fit coverage contracts registered by Tributo."""

from importlib.metadata import EntryPoint, distribution

import pytest

from tributo.algorithms.api import AlgorithmConfigurationError, ExecutionProfile
from tributo.algorithms.builtin.xgboost.contracts import XGBoostCoverageValidator
from tributo.algorithms.core.contracts import validate_contract_value


@pytest.mark.parametrize(
    "entry",
    distribution("tributo").entry_points.select(group="tributo.algorithms"),
    ids=lambda entry: entry.name,
)
def test_builtin_fit_worker_policy(entry: EntryPoint) -> None:
    registration = entry.load().registration
    spec = registration.distribution_spec
    requires_distributed_fit = registration.spec.name in {"dnn", "pu", "tabm"}
    assert spec.supports(ExecutionProfile.LOCAL, 1) is not requires_distributed_fit
    assert spec.supports(ExecutionProfile.CLUSTER, 1) is not requires_distributed_fit
    if entry.name in {"realmlp", "tabicl.joblib"}:
        assert not spec.supports(ExecutionProfile.CLUSTER, 2)
    else:
        assert spec.supports(ExecutionProfile.CLUSTER, 2)
    assert spec.distributed_min_workers == 2

    receipt: dict[str, object] = {
        "requested_worker_count": 1,
        "input_complete": True,
        "distributed": False,
    }
    if registration.spec.name == "pu":
        rows = {"train": 2, "coverage.positive": 1, "coverage.unlabeled": 1}
        receipt["workers"] = [{"input_rows": rows}]
    elif registration.spec.name == "x_learner":
        receipt["state"] = {
            "details": {"component_stages": "mu0,mu1,tau0,tau1,propensity"}
        }
    coverage = registration.contract_bindings.coverage
    if requires_distributed_fit:
        with pytest.raises(AlgorithmConfigurationError, match="contract validation"):
            validate_contract_value(coverage, receipt)
    else:
        assert validate_contract_value(coverage, receipt) == receipt


def test_complete_distributed_fit_is_accepted() -> None:
    receipt = {"requested_worker_count": 2, "input_complete": True, "distributed": True}
    assert XGBoostCoverageValidator().validate(receipt) == receipt


@pytest.mark.parametrize(
    "worker_count,input_complete,distributed,error",
    [
        pytest.param(1, False, False, "input coverage", id="incomplete-single-worker"),
        pytest.param(2, False, True, "input coverage", id="incomplete-multi-worker"),
        pytest.param(
            2, True, False, "distributed coverage", id="unproven-multi-worker"
        ),
        pytest.param(True, True, False, "distributed coverage", id="invalid-count"),
    ],
)
def test_coverage_rejects_incomplete_or_unproven_execution(
    worker_count: int | bool, input_complete: bool, distributed: bool, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        XGBoostCoverageValidator().validate(
            {
                "requested_worker_count": worker_count,
                "input_complete": input_complete,
                "distributed": distributed,
            }
        )
