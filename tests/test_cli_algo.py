"""Tests for the ``tributo algo`` CLI command group."""

from __future__ import annotations

import json
import shlex
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import click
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
from tributo.training.registry import _registry as _builtin_registry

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
        assert "STABILITY" not in result.output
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
        assert "Stability:" not in result.output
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
    @pytest.fixture
    def run_config(self, tmp_path):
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
                }
            )
        )
        return ["algo", "run", "--config", str(config_file)]

    def test_run_submits_merged_parameters_and_retains_named_inputs(
        self, runner, run_config, tmp_path
    ) -> None:
        path = Path(run_config[-1])
        raw = json.loads(path.read_text())
        raw["algorithm"] = "xgboost"
        train = raw.pop("input")
        raw["inputs"] = {
            "train": train,
            "validation": {
                **train,
                "ingestion": {
                    "engine": "ray",
                    "source": {"type": "parquet", "path": "/tmp/validation.parquet"},
                },
            },
        }
        raw["algorithm_config"] = {
            "data": {"label_col": "label"},
            "model": {"objective": "binary:logistic", "max_depth": 8},
            "ray": {"storage_path": "/tmp/cluster-storage"},
            "output": {"bundle_uri": "/tmp/bundle"},
        }
        path.write_text(json.dumps(raw))
        params = tmp_path / "selected.json"
        params.write_text('{"model.max_depth": 2}')
        submitted = []

        def submit(*, entrypoint, runtime_env):
            assert entrypoint.endswith("--config execution.json")
            working_dir = Path(runtime_env["working_dir"])
            assert not (working_dir / params.name).exists()
            submitted.append(json.loads((working_dir / "execution.json").read_text()))
            return "job-1"

        with (
            patch("tributo.cli.TributoClient") as client,
            patch("tributo.training.registry._registry", _builtin_registry),
        ):
            client.return_value.submit.side_effect = submit
            result = runner.invoke(
                main,
                [
                    *run_config,
                    "--master",
                    "http://ray-head:8265",
                    "--no-wait",
                    "--best-params",
                    str(params),
                ],
            )
        assert result.exit_code == 0, result.output
        assert len(submitted) == 1
        assert submitted[0]["inputs"] == raw["inputs"]
        assert submitted[0]["algorithm_config"]["model"]["max_depth"] == 2
        assert (
            json.loads(path.read_text())["algorithm_config"]["model"]["max_depth"] == 8
        )

    @pytest.mark.parametrize(
        "invalid_params",
        [
            pytest.param('{"model.max_depth":2,"model.max_depth":3}', id="duplicate"),
            pytest.param('{"model.max_depth":1e999}', id="non-finite"),
            pytest.param('{"model.max_depth":2,"model":3}', id="prefix"),
            pytest.param('{"ray.storage_path":"/another/location"}', id="storage"),
        ],
    )
    def test_invalid_best_params_fail_before_job_submission(
        self, runner, run_config, tmp_path, invalid_params
    ) -> None:
        path = Path(run_config[-1])
        raw = json.loads(path.read_text())
        raw["algorithm"] = "xgboost"
        raw["algorithm_config"] = {
            "data": {"label_col": "label"},
            "model": {"objective": "binary:logistic", "max_depth": 8},
            "ray": {"storage_path": "/tmp/cluster-storage"},
            "output": {"bundle_uri": "/tmp/bundle"},
        }
        path.write_text(json.dumps(raw))
        params = tmp_path / "selected.json"
        params.write_text(invalid_params)
        with (
            patch("tributo.cli.TributoClient") as client,
            patch("tributo.training.registry._registry", _builtin_registry),
        ):
            result = runner.invoke(
                main,
                [
                    *run_config,
                    "--master",
                    "http://ray-head:8265",
                    "--best-params",
                    str(params),
                ],
            )
        assert result.exit_code == 1
        assert "Unable to apply best parameters" in result.stderr
        client.assert_not_called()

    @pytest.mark.parametrize("with_jobs", [False, True], ids=["legacy", "native"])
    def test_run_master_submits_the_same_cluster_workload_through_ray_jobs(
        self, runner, tmp_path, monkeypatch, with_jobs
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

        if with_jobs:
            payload = json.loads(config_file.read_text())
            payload["ray_options"] = {
                "jobs": {"submit_job": {"entrypoint_num_cpus": 0.5}},
                "init": {"log_to_driver": False},
            }
            config_file.write_text(json.dumps(payload))
        original = config_file.read_bytes()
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
        if with_jobs:
            assert submit_kwargs["ray_options"] == {"entrypoint_num_cpus": 0.5}
            args = shlex.split(submit_kwargs["entrypoint"])[3:]
            monkeypatch.chdir(tmp_path)
            with patch(
                "tributo.cli._algorithm_execution_inputs",
                side_effect=click.exceptions.Exit(0),
            ) as inputs:
                driver = runner.invoke(main, args)
            assert driver.exit_code == 0, driver.output
            assert inputs.call_args.args[0].ray_options == {
                "init": {"log_to_driver": False}
            }
        else:
            assert (
                submit_kwargs["entrypoint"]
                == "python -m tributo.cli algo run --config execution.json"
            )
        assert config_file.read_bytes() == original
        assert submit_kwargs["runtime_env"]["working_dir"] == str(tmp_path)
        diagnostic_id = submit_kwargs["runtime_env"]["env_vars"][
            "TRIBUTO_ALGO_JOB_DIAGNOSTIC_ID"
        ]
        wait_for_job.assert_called_once_with(
            client, "job-1", timeout=3600.0, diagnostic_id=diagnostic_id
        )
        assert "Algorithm Job submitted: job-1" in result.output
        assert "job logs" in result.output

    @pytest.mark.parametrize(
        ("worker_wrapper", "include_codes"),
        [
            pytest.param("ray", True, id="ray"),
            pytest.param("adapter", True, id="adapter"),
            pytest.param("train-v2", True, id="train-v2"),
            pytest.param("train-v2", False, id="train-v2-without-codes"),
        ],
    )
    def test_run_forwards_new_doris_diagnostics_from_worker_through_ray_jobs(
        self, runner, run_config, worker_wrapper: str, include_codes: bool
    ) -> None:
        from ray.exceptions import RayTaskError
        from ray.train.v2.api.exceptions import WorkerGroupError

        from tributo.algorithms.api import AlgorithmExecutionError

        class FutureDorisError(RuntimeError):
            pass

        class DorisReadError(RuntimeError):
            pass

        FutureDorisError.__module__ = "ray_doris"
        DorisReadError.__module__ = "ray_doris"
        original: RuntimeError
        if include_codes:
            original = FutureDorisError("password=example-secret")
            vars(original).update(
                diagnostic_code="mysql_describe_failed", mysql_error_code=1146
            )
        else:
            original = DorisReadError("password=example-secret")
        # Ray's task wrapper retains the public connector cause separately.
        remote_error = RayTaskError(
            "read_doris", "Traceback\nexample-secret", original, pid=1, ip="127.0.0.1"
        )
        wrapper = AlgorithmExecutionError("Ray input execution failed")
        wrapper.__cause__ = remote_error
        failures = {
            "ray": remote_error,
            "adapter": wrapper,
            "train-v2": WorkerGroupError(
                "Worker error with example-secret",
                {0: RuntimeError("Peer failed"), 1: remote_error},
            ),
        }
        diagnostic_id = "1" * 32
        with patch(
            "tributo.algorithms.composition.build_algorithm_dispatcher"
        ) as builder:
            builder.return_value.execute.side_effect = failures[worker_wrapper]
            driver = runner.invoke(
                main,
                run_config,
                env={"TRIBUTO_ALGO_JOB_DIAGNOSTIC_ID": diagnostic_id},
            )
        assert driver.exit_code == 1, driver.output

        with (
            patch("tributo.cli.TributoClient") as factory,
            patch(
                "tributo.cli.uuid.uuid4",
                return_value=SimpleNamespace(hex=diagnostic_id),
            ),
        ):
            client = factory.return_value
            client.submit.return_value = "job-1"
            message = (
                driver.output
                + "unrelated log example-secret\n"
                + f'Tributo algorithm diagnostic {diagnostic_id} {{"message":"example-secret"}}\n'
            )
            client._get_status_and_message.return_value = ("FAILED", message)
            submitter = runner.invoke(
                main, [*run_config, "--master", "http://ray-head:8265"]
            )
        assert submitter.exit_code == 1, submitter.output
        for result in (driver, submitter):
            assert f"error_type={type(original).__name__}" in result.output
            if include_codes:
                assert "diagnostic_code=mysql_describe_failed" in result.output
                assert "mysql_error_code=1146" in result.output
            else:
                assert "diagnostic_code=" not in result.output
                assert "mysql_error_code=" not in result.output
            assert "example-secret" not in result.output
            if worker_wrapper == "train-v2":
                assert "stage=execute_worker" in result.output
        assert "Ray Job job-1 ended with status FAILED" in submitter.output
        assert diagnostic_id not in submitter.output
        client._get_status_and_message.assert_called_once_with("job-1")
        client.get_logs.assert_not_called()

    @pytest.mark.parametrize("status_message", [None, "password=example-secret"])
    def test_run_preserves_failed_job_without_diagnostic(
        self, runner, run_config, status_message: str | None
    ) -> None:
        with patch("tributo.cli.TributoClient") as factory:
            client = factory.return_value
            client.submit.return_value = "job-1"
            client._get_status_and_message.return_value = ("FAILED", status_message)
            result = runner.invoke(
                main, [*run_config, "--master", "http://ray-head:8265"]
            )
        assert result.exit_code == 1
        assert "Ray Job job-1 ended with status FAILED" in result.output
        assert "retrieve logs" in result.output
        assert "example-secret" not in result.output
        client.get_logs.assert_not_called()

    def test_run_no_wait_does_not_request_driver_diagnostics(
        self, runner, run_config
    ) -> None:
        with patch("tributo.cli.TributoClient") as factory:
            client = factory.return_value
            client.submit.return_value = "job-1"
            result = runner.invoke(
                main, [*run_config, "--master", "http://ray-head:8265", "--no-wait"]
            )
        assert result.exit_code == 0, result.output
        assert "env_vars" not in client.submit.call_args.kwargs["runtime_env"]
        client.get_status.assert_not_called()
        client._get_status_and_message.assert_not_called()
        client.get_logs.assert_not_called()

    def test_run_reports_worker_failed_result_before_missing_receipt(
        self, runner, run_config
    ) -> None:
        from tributo.algorithms.api import AlgorithmExecutionResult, FailureCategory

        with patch(
            "tributo.algorithms.composition.build_algorithm_dispatcher"
        ) as builder:
            builder.return_value.execute.return_value = SimpleNamespace(
                run_id="run-1",
                execution=AlgorithmExecutionResult(
                    status="failed",
                    failure_category=FailureCategory.INPUT,
                    error_type="DorisReadError",
                    error_message="password=example-secret",
                ),
                execution_receipt=None,
            )
            result = runner.invoke(main, run_config)
        assert result.exit_code == 1
        assert "category=input" in result.output
        assert "error_type=DorisReadError" in result.output
        assert "run_id=run-1" in result.output
        assert "ExecutionReceipt" not in result.output
        assert "example-secret" not in result.output

    def test_run_rejects_non_object_execution_json(self, runner, tmp_path) -> None:
        config_file = tmp_path / "execution.json"
        config_file.write_text("[]")

        result = runner.invoke(
            main,
            ["algo", "run", "--config", str(config_file), "--master", "local"],
        )

        assert result.exit_code == 1
        assert "JSON must be an object" in result.output

    @pytest.mark.parametrize(
        ("algorithm", "label"),
        [
            pytest.param("multinomial_nb", "label", id="labeled"),
            pytest.param("kmeans", None, id="feature-only"),
        ],
    )
    def test_run_builds_one_formal_request_from_json(
        self, runner, tmp_path, algorithm: str, label: str | None
    ) -> None:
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
                    "algorithm": algorithm,
                    "profile": "local",
                    "worker_count": 1,
                    "input": {
                        "ingestion": {
                            "source": {"type": "parquet", "path": "/tmp/data.parquet"},
                            "engine": "ray",
                        },
                        "features": ["f1", "f2"],
                        **({"label": label} if label is not None else {}),
                    },
                    "algorithm_config": {"output": {"bundle_uri": "/tmp/bundles"}},
                    "local_runtime": {"num_cpus": 1, "num_gpus": 0},
                }
            )
        )
        receipt = ExecutionReceipt(
            run_id="run-1",
            plan_id="a" * 64,
            requested_algorithm=algorithm,
            canonical_algorithm=algorithm,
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
            tuning=None,
        )

        def execute_with_progress(*args: object, **kwargs: object) -> SimpleNamespace:
            print("Ray worker exporting model")
            return fake_result

        fake_dispatcher = SimpleNamespace(
            execute=Mock(side_effect=execute_with_progress)
        )

        with patch(
            "tributo.algorithms.composition.build_algorithm_dispatcher",
            return_value=fake_dispatcher,
        ) as build_dispatcher:
            result = runner.invoke(main, ["algo", "run", "--config", str(config_file)])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        assert "Ray worker exporting model" in result.stderr
        assert payload["status"] == "succeeded"
        assert "tuning" not in payload
        assert payload["execution_receipt"]["execution_profile"] == "local"
        request = fake_dispatcher.execute.call_args.args[0]
        assert request.algorithm_request.input_bindings.primary.label_name == label
        manager = build_dispatcher.call_args.kwargs["runtime_manager"]
        assert manager._default_local_options.num_cpus == 1.0

    def test_run_passes_named_inputs_and_tuning_to_sdk(self, runner, run_config):
        from tributo.algorithms.api import AlgorithmExecutionResult

        path = run_config[-1]
        with open(path, encoding="utf-8") as stream:
            config = json.load(stream)
        train = config.pop("input")
        validation = {
            **train,
            "ingestion": {
                "source": {"type": "parquet", "path": "validation.parquet"},
                "engine": "ray",
            },
        }
        config["inputs"] = {"train": train, "validation": validation}
        config["tuning"] = {
            "enabled": True,
            "search_space": {
                "model.max_depth": {"type": "grid_search", "values": [2, 3]}
            },
        }
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(config, stream)

        summary = {
            "parameters": {"model.max_depth": 3},
            "metric": "loss",
            "objective_value": 0.1,
        }
        with patch(
            "tributo.algorithms.composition.build_algorithm_dispatcher"
        ) as build:
            execute = build.return_value.execute
            execute.return_value = SimpleNamespace(
                run_id="run-1",
                plan_id="a" * 64,
                execution=AlgorithmExecutionResult(
                    status="succeeded", metrics={"loss": 0.2}
                ),
                execution_receipt=Mock(to_dict=Mock(return_value={})),
                tuning=summary,
            )

            def execute_with_progress(*args, **kwargs):
                print("Ray Tune experiment configuration")
                return execute.return_value

            execute.side_effect = execute_with_progress
            result = runner.invoke(main, run_config)
        assert result.exit_code == 0, result.output
        assert "Ray Tune experiment configuration" in result.stderr
        payload = json.loads(result.stdout)
        assert payload["tuning"] == summary
        assert payload["metrics"] == {"loss": 0.2}
        request, context = execute.call_args.args
        assert request.tuning.enabled
        bindings = request.algorithm_request.input_bindings
        assert bindings.get("train").reference != bindings.get("validation").reference
        assert set(context.values) == {
            binding.reference for binding in bindings.bindings
        }

    def test_run_rejects_tuning_with_validation_and_test_from_same_source(
        self, runner, run_config
    ) -> None:
        path = Path(run_config[-1])
        config = json.loads(path.read_text(encoding="utf-8"))
        train = config.pop("input")
        validation = {
            **train,
            "ingestion": {
                "source": {"type": "parquet", "path": "held-out.parquet"},
                "engine": "ray",
            },
        }
        config.update(
            algorithm="dnn",
            inputs={"train": train, "val": validation, "test": validation},
            tuning={
                "enabled": True,
                "search_space": {"training.lr": {"type": "choice", "values": [0.01]}},
            },
        )
        path.write_text(json.dumps(config), encoding="utf-8")

        with patch(
            "tributo.algorithms.composition.build_algorithm_dispatcher"
        ) as build:
            result = runner.invoke(main, run_config)
        assert result.exit_code == 1
        assert "Tune requires a separate test input" in result.output
        build.assert_not_called()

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
