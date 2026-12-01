"""Contract identity snapshots for the PyTorch migration."""

from __future__ import annotations

from typing import Any

import pytest

from tributo.algorithms.builtin.tabular_torch import DNN_DESCRIPTOR, PU_DESCRIPTOR
from tributo.algorithms.builtin.tabular_torch.contracts import (
    DNNTensorInputValidator,
    DNNTorchBundleOutputValidator,
    PUTensorInputValidator,
    PUTorchBundleOutputValidator,
    TabularTorchConfigValidator,
)


@pytest.mark.parametrize(
    ("validator", "features", "label"),
    (
        (DNNTensorInputValidator, ["x0", "x1"], "label"),
        (PUTensorInputValidator, ["x0", "x1"], "label"),
    ),
)
def test_recipe_input_contracts_accept_matching_optional_evaluation_roles(
    validator: type[Any], features: list[str], label: str | None
) -> None:
    bindings = [
        {
            "name": role,
            "feature_names": list(features),
            "label_name": label,
            "sample_weight_name": None,
        }
        for role in ("train", "val", "test")
    ]
    value = {"primary_role": "train", "bindings": bindings, "descriptors": {}}
    assert validator().validate(value) == value
    bindings[1] = {**bindings[1], "feature_names": [*features, "drift"]}
    with pytest.raises(ValueError):
        validator().validate(value)


def test_all_torch_output_contracts_reject_incomplete_results() -> None:
    validators = (DNNTorchBundleOutputValidator, PUTorchBundleOutputValidator)
    for validator in validators:
        for value in (
            {"status": "failed", "outputs": {}},
            {"status": "succeeded", "outputs": {}},
            {"status": "succeeded", "outputs": {"bundle_uri": 123}},
        ):
            with pytest.raises(ValueError):
                validator().validate(value)


def test_existing_v1_config_and_output_digests_remain_stable() -> None:
    assert TabularTorchConfigValidator.schema_digest == "5" * 64


def test_all_torch_descriptors_freeze_contract_identity() -> None:
    descriptors = {"dnn": DNN_DESCRIPTOR, "pu": PU_DESCRIPTOR}
    expected = {
        "dnn": (
            "tributo.official.tabular_torch.dnn",
            "tributo.algorithm-config.dnn.v1|tributo.official.dnn.named-tensor.v2|tributo.official.dnn.onnx-bundle.v2|tributo.official.dnn.torch-coverage.v2",
        ),
        "pu": (
            "tributo.official.tabular_torch.pu",
            "tributo.algorithm-config.pu.v1|tributo.official.pu.named-tensor.v2|tributo.official.pu.onnx-bundle.v2|tributo.official.pu.torch-coverage.v2",
        ),
    }
    expected_validators = {
        "dnn": "TabularTorchConfigValidator|DNNTensorInputValidator|DNNTorchBundleOutputValidator|DNNTorchCoverageValidator",
        "pu": "PUConfigValidator|PUTensorInputValidator|PUTorchBundleOutputValidator|PUCoverageValidator",
    }
    expected_digests = {
        "TabularTorchConfigValidator": "5" * 64,
        "PUConfigValidator": "6" * 64,
        "DNNTensorInputValidator": "38e53672a698d960b3e4bd221b7712190f330f90468f5e4d60c5adeb0642e80c",
        "DNNTorchBundleOutputValidator": "785f9b729a9d7b33900b4f15f4441de656fb52f7c3420afc1d6021172e01302f",
        "DNNTorchCoverageValidator": "a195d09564fff453deafa2e1911a1b3cd998d61c7d20af7cf2667b8fc753c238",
        "PUTensorInputValidator": "3dfe33eca244df5644f23d02dbc61d989fefff0a4f5e05d1d094260ab1e28aad",
        "PUTorchBundleOutputValidator": "1b6398112fe11485ee6474278e2a66381da6ba5a463fe54c9c70181f4d0fadb1",
        "PUCoverageValidator": "eea4663d7e0c3d4d0a78b6928457d7b1fc0e74bcd57b04526ee05dfdefadd2b2",
    }
    assert set(descriptors) == set(expected)
    for name, descriptor in descriptors.items():
        registration = descriptor.registration
        contracts = registration.contract_bindings
        assert contracts is not None
        assert registration.implementation.implementation_id == expected[name][0]
        assert registration.implementation.version == "2.0.0"
        bindings = (
            contracts.config,
            contracts.input,
            contracts.output,
            contracts.coverage,
        )
        assert tuple((binding.contract_id for binding in bindings)) == tuple(
            expected[name][1].split("|")
        )
        output_version = 2 if name in {"dnn", "pu"} else 1
        assert tuple((binding.schema_version for binding in bindings)) == (
            1,
            2,
            output_version,
            2,
        )
        assert tuple(
            (str(binding.validator_ref).rsplit(":", 1)[1] for binding in bindings)
        ) == tuple(expected_validators[name].split("|"))
        for binding in bindings:
            validator_name = str(binding.validator_ref).rsplit(":", 1)[1]
            assert validator_name in expected_digests
            assert binding.schema_digest == expected_digests[validator_name]
