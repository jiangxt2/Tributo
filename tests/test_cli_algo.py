"""Tests for the ``tributo algo`` CLI command group."""

from __future__ import annotations

import json
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from click.testing import CliRunner
from pydantic import BaseModel, ConfigDict, Field

from tributo._common.registry import Registry
from tributo.cli import main
from tributo.training.algorithm_spec import (
    AlgorithmSpec,
    Capability,
    DataLoadingMode,
    ProblemType,
)

_registry: Registry[str, AlgorithmSpec] = Registry(name="test-cli")

_CLI_ALGORITHM = "_test_cli_algorithm"


class _CliDataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: dict[str, object] | None = None


class _CliAlgorithmConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data: _CliDataConfig = Field(default_factory=_CliDataConfig)
    training: dict[str, object] = Field(default_factory=dict)


@pytest.fixture(scope="module", autouse=True)
def _register_cli_algorithm() -> Iterator[None]:
    _registry.register(
        _CLI_ALGORITHM,
        AlgorithmSpec(
            name=_CLI_ALGORITHM,
            trainer_cls=type("CliFixtureTrainer", (), {}),
            supported_tasks=("fit",),
            problem_types=(ProblemType.BINARY_CLASSIFICATION,),
            data_modality=("tabular",),
            capabilities=(Capability.TUNABLE, Capability.DISTRIBUTED),
            data_loading=DataLoadingMode.CANONICAL_DRIVER,
            config_model=_CliAlgorithmConfig,
        ),
    )
    with patch("tributo.training.registry._registry", _registry):
        yield
    _registry.unregister(_CLI_ALGORITHM)


@pytest.fixture
def runner():
    return CliRunner()


# ---------------------------------------------------------------------------
# algo list
# ---------------------------------------------------------------------------


class TestAlgoList:
    def test_list_default(self, runner) -> None:
        result = runner.invoke(main, ["algo", "list"])
        assert result.exit_code == 0
        assert _CLI_ALGORITHM in result.output
        assert "MODALITY" in result.output
        assert "GPU REQ" in result.output
        assert "STATUS" in result.output
        assert "STABILITY" in result.output
        assert "AVAILABLE" in result.output
        assert "TESTED" in result.output
        assert "SUPPORTED" in result.output

    def test_list_json_output(self, runner) -> None:
        result = runner.invoke(main, ["algo", "list", "--json"])
        assert result.exit_code == 0
        parsed = json.loads(result.stdout)
        assert isinstance(parsed, list)
        names = [item["name"] for item in parsed]
        assert _CLI_ALGORITHM in names
        by_name = {item["name"]: item for item in parsed}
        record = by_name[_CLI_ALGORITHM]
        assert record["execution_kind"] == "train"
        assert record["supported_tasks"] == ["fit"]
        assert record["capabilities"] == [
            "tunable",
            "distributed",
        ]
        assert record["data_loading"] == "canonical_driver"
        assert record["stability"] == "beta"
        assert record["available"] is False
        assert record["compatibility_only"] is True
        assert record["tested"] is False
        assert record["supported"] is False
        assert record["native_migration_complete"] is False
        assert record["implementation_ids"] == []
        assert record["distribution_strategies"] == []
        assert record["execution_profiles"] == []
        assert record["validated_execution_profiles"] == []

    def test_list_filter_family(self, runner) -> None:
        result = runner.invoke(main, ["algo", "list", "--family", "classification"])
        assert result.exit_code == 0
        assert _CLI_ALGORITHM in result.output

    def test_list_filter_modality(self, runner) -> None:
        result = runner.invoke(main, ["algo", "list", "--modality", "tabular"])
        assert result.exit_code == 0
        assert _CLI_ALGORITHM in result.output

    def test_list_no_results(self, runner) -> None:
        """Filter combination that nothing matches."""
        result = runner.invoke(main, ["algo", "list", "--family", "clustering"])
        assert result.exit_code == 0
        assert "No algorithms found" in result.output

    def test_list_include_deprecated(self, runner) -> None:
        result = runner.invoke(main, ["algo", "list", "--deprecated"])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# algo info
# ---------------------------------------------------------------------------


class TestAlgoInfo:
    def test_info_known_algorithm(self, runner) -> None:
        result = runner.invoke(main, ["algo", "info", _CLI_ALGORITHM])
        assert result.exit_code == 0
        assert _CLI_ALGORITHM in result.output
        assert "Problem Types" in result.output
        assert "Data Modality" in result.output
        assert "Execution Kind" in result.output
        assert "Capabilities" in result.output
        assert "distributed" in result.output
        assert "Stability:      beta" in result.output
        assert "Implementations: -" in result.output
        assert "Distribution:   -" in result.output
        assert "Profiles:       -" in result.output
        assert "Validated:      -" in result.output

    def test_info_unknown_algorithm(self, runner) -> None:
        result = runner.invoke(main, ["algo", "info", "nonexistent_algo_xyz"])
        assert result.exit_code == 1
        assert "Error" in result.output


# ---------------------------------------------------------------------------
# algo config-schema
# ---------------------------------------------------------------------------


class TestAlgoConfigSchema:
    def test_schema_for_registered_algorithm(self, runner) -> None:
        result = runner.invoke(main, ["algo", "config-schema", _CLI_ALGORITHM])
        assert result.exit_code == 0
        schema = json.loads(result.stdout)
        assert "properties" in schema

    def test_schema_no_config_model_exits_1(self, runner) -> None:
        """Algorithm without config_model → error exit 1."""
        from tributo.training.algorithm_spec import AlgorithmSpec
        from tributo.training.registry import _registry

        name = "_test_no_cfg_schema"
        _registry.register(
            name, AlgorithmSpec(name=name, trainer_cls=type("Fake", (), {}))
        )
        try:
            result = runner.invoke(main, ["algo", "config-schema", name])
            assert result.exit_code == 1
            assert "Error" in result.output
        finally:
            _registry.unregister(name)


# ---------------------------------------------------------------------------
# algo validate
# ---------------------------------------------------------------------------


class TestAlgoValidate:
    def test_validates_portable_config_contract(self, runner, tmp_path) -> None:
        from dataclasses import replace

        from tests.algorithms.conftest import formal_registration
        from tests.algorithms.test_contract_bindings import _contracts

        registration = formal_registration(_CLI_ALGORITHM)
        registration = replace(registration, contract_bindings=_contracts(registration))
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps({"threshold": 0.3}))
        with patch("tributo.training.registry.get_execution_registry") as registry:
            registry.return_value.resolve.return_value = registration
            result = runner.invoke(
                main,
                [
                    "algo",
                    "validate",
                    "--algo",
                    _CLI_ALGORITHM,
                    "--config",
                    str(config_file),
                ],
            )
        assert result.exit_code == 0, result.output
        registry.return_value.resolve.assert_called_once()

    def test_rejects_invalid_portable_config(self, runner, tmp_path) -> None:
        from dataclasses import replace

        from tests.algorithms.conftest import formal_registration
        from tests.algorithms.test_contract_bindings import _contracts

        registration = formal_registration(_CLI_ALGORITHM)
        registration = replace(registration, contract_bindings=_contracts(registration))
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps({"threshold": "bad"}))
        with patch("tributo.training.registry.get_execution_registry") as registry:
            registry.return_value.resolve.return_value = registration
            result = runner.invoke(
                main,
                [
                    "algo",
                    "validate",
                    "--algo",
                    _CLI_ALGORITHM,
                    "--config",
                    str(config_file),
                ],
            )
        assert result.exit_code == 1
        assert "contract validation failed" in result.output


class TestAlgoRun:
    def test_run_master_submits_the_same_cluster_workload_through_ray_jobs(
        self, runner, tmp_path
    ) -> None:
        config_file = tmp_path / "execution.json"
        config_file.write_text(
            json.dumps(
                {
                    "algorithm": "multinomial_nb",
                    "profile": "cluster",
                    "worker_count": 2,
                    "input": {
                        "ingestion": {
                            "source": {
                                "type": "parquet",
                                "path": "/tmp/data.parquet",
                            },
                            "engine": "ray",
                        },
                        "features": ["f1"],
                        "label": "label",
                    },
                    "algorithm_config": {},
                }
            )
        )

        with (
            patch("tributo.cli.TributoClient") as client_cls,
            patch("tributo.cli._wait_for_job") as wait_for_job,
        ):
            client = client_cls.return_value
            client.submit.return_value = "job-1"
            client.get_logs.return_value = "job logs"
            result = runner.invoke(
                main,
                [
                    "algo",
                    "run",
                    "--config",
                    str(config_file),
                    "--master",
                    "http://ray-head:8265",
                ],
            )

        assert result.exit_code == 0, result.output
        client_cls.assert_called_once_with("http://ray-head:8265")
        submit_kwargs = client.submit.call_args.kwargs
        assert submit_kwargs["entrypoint"] == (
            "python -m tributo.cli algo run --config execution.json"
        )
        assert submit_kwargs["runtime_env"] == {"working_dir": str(tmp_path)}
        wait_for_job.assert_called_once()
        assert "Algorithm Job submitted: job-1" in result.output
        assert "job logs" in result.output

    def test_run_rejects_non_object_execution_json(self, runner, tmp_path) -> None:
        config_file = tmp_path / "execution.json"
        config_file.write_text("[]")

        result = runner.invoke(
            main,
            ["algo", "run", "--config", str(config_file), "--master", "local"],
        )

        assert result.exit_code == 1
        assert "JSON must be an object" in result.output

    def test_run_builds_one_formal_request_from_json(self, runner, tmp_path) -> None:
        from tributo.algorithms.api import (
            AlgorithmExecutionResult,
            DistributionStrategy,
            ExecutionProfile,
            ExecutionReceipt,
            StateCoordination,
            StateCoordinationEvidence,
            WorkerExecutionEvidence,
            WorkerResources,
        )

        config_file = tmp_path / "execution.json"
        config_file.write_text(
            json.dumps(
                {
                    "algorithm": "multinomial_nb",
                    "profile": "local",
                    "worker_count": 1,
                    "input": {
                        "ingestion": {
                            "source": {"type": "parquet", "path": "/tmp/data.parquet"},
                            "engine": "ray",
                        },
                        "features": ["f1", "f2"],
                        "label": "label",
                    },
                    "algorithm_config": {"output": {"bundle_uri": "/tmp/bundles"}},
                    "local_runtime": {"num_cpus": 1, "num_gpus": 0},
                }
            )
        )
        receipt = ExecutionReceipt(
            run_id="run-1",
            plan_id="a" * 64,
            requested_algorithm="multinomial_nb",
            canonical_algorithm="multinomial_nb",
            profile=ExecutionProfile.LOCAL,
            strategy=DistributionStrategy.RAY_MAP_REDUCE,
            requested_worker_count=1,
            distributed_min_workers=2,
            requested_resources_per_worker=WorkerResources(),
            workers=(
                WorkerExecutionEvidence(
                    worker_id="worker-0",
                    node_id="node-0",
                    rank=0,
                    world_size=1,
                    shard_id="shard-0",
                    resources=WorkerResources(),
                    rows_processed=2,
                ),
            ),
            input_complete=True,
            state=StateCoordinationEvidence(
                coordination=StateCoordination.ASSOCIATIVE_REDUCE,
                synchronized=True,
                bounded=True,
                global_model_digest="b" * 64,
            ),
        )
        fake_result = SimpleNamespace(
            run_id="run-1",
            plan_id="a" * 64,
            execution=AlgorithmExecutionResult(
                status="succeeded",
                metrics={"row_count": 2},
                outputs={"bundle_uri": "/tmp/bundles/bundle"},
            ),
            execution_receipt=receipt,
        )
        fake_dispatcher = SimpleNamespace(execute=lambda *args, **kwargs: fake_result)

        with patch(
            "tributo.algorithms.composition.build_algorithm_dispatcher",
            return_value=fake_dispatcher,
        ) as build_dispatcher:
            result = runner.invoke(main, ["algo", "run", "--config", str(config_file)])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        assert payload["status"] == "succeeded"
        assert payload["execution_receipt"]["execution_profile"] == "local"
        manager = build_dispatcher.call_args.kwargs["runtime_manager"]
        assert manager._default_local_options.num_cpus == 1.0

    def test_run_rejects_local_runtime_for_cluster(self, runner, tmp_path) -> None:
        config_file = tmp_path / "execution.json"
        config_file.write_text(
            json.dumps(
                {
                    "algorithm": "multinomial_nb",
                    "profile": "cluster",
                    "worker_count": 2,
                    "input": {
                        "ingestion": {
                            "source": {"type": "parquet", "path": "/tmp/data.parquet"},
                            "engine": "ray",
                        },
                        "features": ["f1"],
                        "label": "label",
                    },
                    "algorithm_config": {},
                    "local_runtime": {"num_cpus": 2},
                }
            )
        )

        result = runner.invoke(main, ["algo", "run", "--config", str(config_file)])

        assert result.exit_code == 1
        assert "local_runtime is valid only" in result.output
