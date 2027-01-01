"""TabICL contracts without model downloads."""

from dataclasses import replace
from pathlib import Path

import pytest

from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    AlgorithmInputError,
    DistributionSpec,
    ExecutionProfile,
)
from tributo.algorithms.api.support import (
    DistributedSemantics,
    descriptor_distributed_semantics,
)
from tributo.algorithms.builtin.tabicl.descriptor import (
    TABICL_DESCRIPTOR,
    TabICLInputValidator,
)
from tributo.algorithms.builtin.tabicl.recipe import TabICLRecipe, checkpoint
from tributo.algorithms.core.contracts import resolve_algorithm_config
from tributo.algorithms.input.tabular import InMemoryTabularInputView


def test_only_one_worker_can_fit() -> None:
    spec = TABICL_DESCRIPTOR.registration.distribution_spec
    assert spec is not None
    assert DistributionSpec.from_dict(spec.to_dict()) == spec
    for profile in (ExecutionProfile.LOCAL, ExecutionProfile.CLUSTER):
        assert spec.supports(profile, 1)
        assert not spec.supports(profile, 2)
    assert (
        descriptor_distributed_semantics(TABICL_DESCRIPTOR)
        == DistributedSemantics.SINGLE_WORKER
    )
    with pytest.raises(AlgorithmConfigurationError, match="distributed_min_workers"):
        replace(spec, distributed_min_workers=3)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_context_rows", 1025),
        ("max_context_rows", True),
        ("n_estimators", 9),
        ("kv_cache", "auto"),
        ("allow_auto_download", True),
        ("model_path", "file"),
        ("task", "ranking"),
    ],
)
def test_invalid_configuration(key: str, value: object) -> None:
    with pytest.raises(AlgorithmConfigurationError):
        resolve_algorithm_config(
            TABICL_DESCRIPTOR.registration,
            {"output": {"bundle_uri": "result"}, key: value},
        )


def test_reject_wide_context_before_read() -> None:
    binding = {
        "name": "train",
        "label_name": "y",
        "feature_names": [f"x{i}" for i in range(17)],
    }
    with pytest.raises(AlgorithmConfigurationError, match="16 features"):
        TabICLInputValidator().validate(
            {"bindings": [binding], "descriptors": {"train": {}}}
        )


def test_context_limits_and_integer_classes() -> None:
    recipe = TabICLRecipe()
    recipe.task = "classification"
    view = InMemoryTabularInputView({"x": (1, 2), "y": (2, 7)}, ("x",), "y")
    args, _ = recipe.fit_arguments({"train": view}, {"max_context_rows": 2})
    assert len(args) == 2
    with pytest.raises(AlgorithmInputError, match="1 rows"):
        recipe.fit_arguments({"train": view}, {"max_context_rows": 1})
    with pytest.raises(AlgorithmInputError, match="two integer classes"):
        recipe.fit_arguments(
            {"train": replace(view, _columns={"x": (1, 2), "y": (2, 2)})}, {}
        )


def test_missing_or_modified_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tributo.algorithms.builtin.tabicl.recipe import CHECKPOINTS

    monkeypatch.setenv("TRIBUTO_TABICL_DIR", str(tmp_path))
    name, size, _ = CHECKPOINTS["classification"]
    with pytest.raises(AlgorithmConfigurationError, match="Provision"):
        checkpoint("classification")
    with (tmp_path / name).open("wb") as stream:
        stream.truncate(size)
    with pytest.raises(AlgorithmConfigurationError, match="SHA-256 mismatch"):
        checkpoint("classification")


def test_kv_cache_applies_tighter_limits() -> None:
    config = resolve_algorithm_config(
        TABICL_DESCRIPTOR.registration,
        {"output": {"bundle_uri": "result"}, "kv_cache": True},
    )
    assert config["max_context_rows"] == 128
    assert config["materialization_budget"]["max_input_rows_per_worker"] == 128
    with pytest.raises(AlgorithmConfigurationError, match="derived"):
        resolve_algorithm_config(
            TABICL_DESCRIPTOR.registration, {**config, "materialization_budget": {}}
        )
    with pytest.raises(AlgorithmConfigurationError, match="max_context_rows"):
        resolve_algorithm_config(
            TABICL_DESCRIPTOR.registration, {**config, "max_context_rows": 129}
        )
    recipe = TabICLRecipe()
    recipe.task = "classification"
    values = tuple(range(11))
    view = InMemoryTabularInputView({"x": values, "y": values}, ("x",), "y")
    with pytest.raises(AlgorithmInputError, match="Disable kv_cache"):
        recipe.fit_arguments({"train": view}, config)


def test_context_adapter_rejects_extra_row_before_conversion() -> None:
    from types import SimpleNamespace
    from typing import cast
    from unittest.mock import Mock

    import pyarrow as pa

    from tributo.algorithms.api import (
        InputBinding,
        ResolvedAlgorithmPlan,
        RuntimeTopology,
    )
    from tributo.algorithms.spi import ResolvedInputLease
    from tributo.data import RayDataHandle
    from tributo.integrations.algorithm_inputs import (
        IngestionInputRuntimeAdapter,
        prepare_ingestion_input,
    )

    dataset = Mock()
    projected = dataset.select_columns.return_value
    projected.limit.return_value.iter_batches.return_value = [
        pa.table({"x": [1, 2], "y": [0, 1]}),
        pa.table({"x": [3], "y": [0]}),
    ]
    registration = TABICL_DESCRIPTOR.registration
    plan = cast(
        ResolvedAlgorithmPlan,
        SimpleNamespace(
            runtime=SimpleNamespace(topology=RuntimeTopology.RAY_JOBLIB_ESTIMATOR),
            primary_input_binding=InputBinding(
                "train", "tributo.ingestion", "context", ("x",), "y"
            ),
            distribution_spec=registration.distribution_spec,
            algorithm_config=resolve_algorithm_config(
                registration,
                {"max_context_rows": 2, "output": {"bundle_uri": "result"}},
            ),
        ),
    )
    lease = ResolvedInputLease(handle=RayDataHandle(dataset), provenance={})
    binding = IngestionInputRuntimeAdapter().bind(lease, plan)
    try:
        with pytest.raises(AlgorithmInputError, match="exceeds 2 rows"):
            prepare_ingestion_input(binding.payloads[0])
        projected.limit.assert_called_once_with(3)
    finally:
        binding.close()
        lease.close()


def test_tabicl_requires_pinned_typed_manifest_even_with_unsafe(tmp_path: Path) -> None:
    import hashlib
    import json

    from tests.serving.bundle_fixtures import build_test_bundle
    from tributo.exceptions import JobConfigurationError, UnsupportedArtifactFormat
    from tributo.exporting.runtime import BundleModelLoader
    from tributo.inference.contracts import BundleModelReference
    from tributo.integrations.model_runtimes.resolver import (
        BundleModelReferenceResolver,
    )

    root = build_test_bundle(
        tmp_path, with_signature=False, flavor_id="tabicl-native-v1"
    )
    path = root / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["artifacts"][0]["format"] = "tabicl"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    loader = BundleModelLoader()
    resolver = BundleModelReferenceResolver()
    reference = BundleModelReference(uri=str(root), unsafe=True)
    with pytest.raises(JobConfigurationError, match="expected_manifest_sha256"):
        resolver.resolve(reference)
    with pytest.raises(UnsupportedArtifactFormat, match="trusted manifest"):
        loader.open(str(root), unsafe=True, use_case="batch")
    with pytest.raises(UnsupportedArtifactFormat, match="typed input"):
        resolver.resolve(
            reference.model_copy(update={"expected_manifest_sha256": digest})
        )
    with pytest.raises(UnsupportedArtifactFormat, match="typed input"):
        loader.open(
            str(root), unsafe=True, use_case="batch", expected_manifest_sha256=digest
        )
