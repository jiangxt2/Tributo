"""Register TabM without importing its optional training dependencies."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from tributo import __version__
from tributo.algorithms import AlgorithmBuilder
from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    DistributedAlgorithmDescriptor,
    EnvironmentSpec,
    ExecutionProfile,
    QualifiedReference,
    WorkerRange,
    WorkerResources,
)
from tributo.algorithms.builtin.tabm.recipe import TabMRecipe, TabMRegressionRecipe
from tributo.algorithms.builtin.tabular_torch.contracts import (
    TabularTorchConfigValidator,
)
from tributo.algorithms.builtin.tabular_torch.descriptor import (
    _contracts,
    _policy,
    _spec,
)
from tributo.training.algorithm_spec import Capability, ProblemType


class TabMConfigValidator:
    api_version = 1
    schema_digest = hashlib.sha256(b"tributo.tabm.numeric.v1").hexdigest()

    def validate(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        config = dict(value)
        model = config.pop("model", {})
        if not isinstance(model, Mapping):
            raise ValueError("model must be a mapping")
        if "loss" in config or "metrics" in config:
            raise ValueError(
                "TabM sets loss and metrics from the selected implementation"
            )
        TabularTorchConfigValidator().validate(config)
        if unknown := set(model) - {
            "num_classes",
            "k",
            "n_blocks",
            "d_block",
            "dropout",
        }:
            raise ValueError(f"unknown TabM model keys: {sorted(unknown)}")
        for key, number in model.items():
            if key == "dropout":
                if (
                    isinstance(number, bool)
                    or not isinstance(number, (int, float))
                    or not 0 <= number < 1
                ):
                    raise ValueError("model.dropout must be in [0, 1)")
            else:
                minimum = 2 if key == "num_classes" else 1
                if type(number) is not int or number < minimum:
                    raise ValueError(f"model.{key} must be an integer >= {minimum}")
        return dict(value)


class TabMRegressionConfigValidator(TabMConfigValidator):
    schema_digest = hashlib.sha256(b"tributo.tabm.numeric.regression.v1").hexdigest()

    def validate(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        model = value.get("model")
        if isinstance(model, Mapping) and "num_classes" in model:
            raise AlgorithmConfigurationError(
                "TabM regression does not accept model.num_classes"
            )
        return super().validate(value)


def _descriptor(recipe: type[TabMRecipe]) -> DistributedAlgorithmDescriptor:
    regression = recipe is TabMRegressionRecipe
    validator = TabMRegressionConfigValidator if regression else TabMConfigValidator
    contracts = _contracts("tabm", pu=False)
    contracts = replace(
        contracts,
        config=replace(
            contracts.config,
            schema_digest=validator.schema_digest,
            validator_ref=QualifiedReference.parse(f"{__name__}:{validator.__name__}"),
        ),
    )
    spec = replace(
        _spec("tabm", "accuracy", contracts, pu=False),
        problem_types=(
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTI_CLASS_CLASSIFICATION,
            ProblemType.REGRESSION,
        ),
        capabilities=(Capability.EXPORTABLE, Capability.DISTRIBUTED),
        tune_objectives=(),
        tune_intermediate_reporting=None,
    )
    return AlgorithmBuilder.from_torch(
        spec=spec,
        implementation_id="tributo.official.tabm.regression"
        if regression
        else "tributo.official.tabm",
        implementation_version="1.0.0",
        recipe=f"{recipe.__module__}:{recipe.__name__}",
        environment=EnvironmentSpec(
            environment_id="tributo.official.tabm.v1",
            dependencies=(
                "tabm==0.0.3",
                "torch>=2.5",
                "onnx>=1.16",
                "onnxruntime>=1.20",
                f"tributo=={__version__}",
            ),
        ),
        supported_worker_range=WorkerRange(2, 64),
        supported_execution_profiles=(ExecutionProfile.LOCAL, ExecutionProfile.CLUSTER),
        resources_per_worker=WorkerResources(num_cpus=1),
        package_name="tributo",
        package_version=__version__,
        tributo_version_spec=">=1.1",
        policy=_policy(recipe),
        code_digest=hashlib.sha256(
            Path(__file__).with_name("recipe.py").read_bytes()
        ).hexdigest(),
        contract_bindings=contracts,
        delegate_config=True,
        is_default=not regression,
    )


TABM_DESCRIPTOR = _descriptor(TabMRecipe)
TABM_REGRESSION_DESCRIPTOR = _descriptor(TabMRegressionRecipe)
