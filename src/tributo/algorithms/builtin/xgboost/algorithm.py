"""Public Ray Train/XGBoost distributed implementation."""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import logging
import math
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from traceback import clear_frames
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from tributo._common.cpu_io import cpu_io_scope
from tributo._common.ray_options import native_options, train_options, worker_resources
from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    AlgorithmExecutionError,
    AlgorithmExecutionResult,
    QualifiedReference,
    ResolvedAlgorithmPlan,
)
from tributo.algorithms.api.errors import EmptyTrainingInputError
from tributo.algorithms.builtin.xgboost.contracts import (
    XGBoostInputValidator,
    _checkpoint_evaluation_config,
    _validate_recovery_options,
    _validate_training_metadata,
    _validate_training_options,
)
from tributo.algorithms.builtin.xgboost.data_config import CompleteCoverageDataConfig
from tributo.algorithms.spi import FrameworkNativeAlgorithm
from tributo.integrations.algorithm_runtimes.ray_data_config import (
    EmptyWorkerShards,
    dataset_for_row_count,
    repartition_dataset_role,
    require_shard_rows,
)
from tributo.integrations.algorithm_runtimes.ray_train import enable_ray_train_v2
from tributo.training.checkpoint_io import open_checkpoint, report_checkpoint

if TYPE_CHECKING:
    from ray.data import Dataset

_XGBOOST_BATCH_ROWS = 65_536
logger = logging.getLogger(__name__)


class _EvidenceCollector:
    def __init__(self) -> None:
        self.records: dict[int, dict[str, object]] = {}
        self.final: dict[str, Any] | None = None

    def record(self, value: dict[str, object]) -> None:
        rank = value.get("rank")
        if not isinstance(rank, int) or isinstance(rank, bool):
            raise TypeError("XGBoost evidence rank must be an integer")
        if rank in self.records:
            raise ValueError(f"duplicate XGBoost evidence rank: {rank}")
        self.records[rank] = dict(value)

    def snapshot(self) -> list[dict[str, object]]:
        return [self.records[rank] for rank in sorted(self.records)]

    def replace_final(self, value: dict[str, Any]) -> None:
        self.final = value

    def final_snapshot(self) -> dict[str, Any] | None:
        return self.final


def _train_loop(config: dict[str, Any]) -> EmptyWorkerShards | None:
    with cpu_io_scope(config.get("cpu_io")):
        return _fit_worker(config)


def _fit_worker(config: dict[str, Any]) -> EmptyWorkerShards | None:
    import ray

    from tributo.algorithms.builtin.xgboost.dependency import validate_xgboost

    validate_xgboost(config["expected_environment"])
    from tributo.algorithms import validate_worker_environment
    from tributo.integrations.algorithm_runtimes.decomposition import assigned_resources

    actual = validate_worker_environment(config["expected_environment_spec"])
    if actual != config["expected_environment_versions"]:
        raise AlgorithmExecutionError("XGBoost worker environment differs from driver")
    import numpy as np
    import xgboost
    from ray import train

    from tributo.algorithms.builtin.xgboost.checkpointing import (
        REPORT_KEY,
        early_stopping_callback,
        read_checkpoint,
        recovery_identity,
        training_callback,
        write_checkpoint,
    )

    feature_names = list(config["feature_names"])
    label_name = str(config["label_name"])
    training = {"num_rounds": config["num_boost_round"]}
    for key in (
        "early_stopping_rounds",
        "maximize",
        "selection_metric",
        "checkpoint_interval_rounds",
    ):
        if key in config:
            training[key] = config[key]
    try:
        rounds, patience, maximize, selection_metric = _validate_training_options(
            training, config["params"]
        )
        interval, _ = _validate_recovery_options(training, {}, config["params"])
    except ValueError as exc:
        raise AlgorithmExecutionError(str(exc)) from exc
    roles = tuple(config.get("input_roles", ("train",)))
    if (
        not roles
        or roles[0] != "train"
        or len(set(roles)) != len(roles)
        or set(roles) - {"train", "validation"}
        or (patience is not None and "validation" not in roles)
    ):
        raise AlgorithmExecutionError(
            "XGBoost early stopping requires validation input"
        )

    class ShardDataIter(xgboost.DataIter):
        def __init__(self, role: str, cache_prefix: str) -> None:
            super().__init__(cache_prefix=cache_prefix, release_data=True)
            self.role = role
            self.iterator: Any = None
            self.has_rows = False
            self.sent_empty_batch = False

        def reset(self) -> None:
            self.has_rows = False
            self.sent_empty_batch = False
            shard = train.get_dataset_shard(self.role)
            if shard is None:
                raise AlgorithmExecutionError(f"XGBoost {self.role} shard is missing")
            self.iterator = iter(
                shard.iter_batches(
                    **native_options(
                        "iter_batches",
                        config.get("_ray_iterator", {}),
                        {"batch_format": "pandas"},
                        defaults={
                            "batch_size": _XGBOOST_BATCH_ROWS,
                            "prefetch_batches": 1,
                        },
                        owned=("drop_last", "batch_format"),
                    )
                )
            )

        def next(self, input_data: Any) -> bool:
            if self.iterator is None:
                self.reset()
            for frame in self.iterator:
                if not frame.empty:
                    self.has_rows = True
                    input_data(
                        data=frame[feature_names].to_numpy(
                            dtype=np.float32, na_value=np.nan
                        ),
                        label=frame[label_name].to_numpy(),
                    )
                    return True
            if not self.has_rows:
                if not recover_empty_shards:
                    raise AlgorithmExecutionError(
                        f"XGBoost {self.role} Worker shard is empty"
                    )
                # External-memory DMatrix initialization synchronizes feature
                # metadata across ranks. Provide the schema without adding rows.
                if not self.sent_empty_batch:
                    input_data(
                        data=np.empty((0, len(feature_names)), dtype=np.float32),
                        label=np.empty(0, dtype=np.float32),
                    )
                    self.sent_empty_batch = True
                    return True
            return False

    context = train.get_context()
    rank = context.get_world_rank()
    world_size = context.get_world_size()
    evidence_actor = config["evidence_actor"]
    identity = recovery_identity(config, world_size) if interval else None
    restored = None
    restore_model = None
    if interval:
        checkpoint = train.get_checkpoint()
        if checkpoint is not None:
            with open_checkpoint(checkpoint) as directory:
                restore_model, restored = read_checkpoint(
                    Path(directory),
                    identity=cast(Mapping[str, Any], identity),
                    rounds=rounds,
                    patience=patience,
                    maximize=maximize,
                    selection_metric=selection_metric,
                )
    recover_empty_shards = (
        config.get("recover_empty_shards", False) and restored is None
    )

    def periodic_report(model: Any, state: Any) -> None:
        metrics = {
            "training_rounds": state.completed,
            **state.last_metrics,
            REPORT_KEY: {"phase": "training", "invocation": config["invocation"]},
        }
        if rank == 0:
            with tempfile.TemporaryDirectory(
                prefix="tributo-xgboost-periodic-"
            ) as directory:
                root = Path(directory)
                write_checkpoint(
                    root,
                    full_model=bytes(model.save_raw(raw_format="ubj")),
                    state=state,
                    identity=cast(Mapping[str, Any], identity),
                )
                report_checkpoint(metrics, root)
        else:
            report_checkpoint(metrics, None)

    with tempfile.TemporaryDirectory(prefix="tributo-xgboost-pages-") as cache_root:
        iterators: dict[str, Any] = {}
        matrices: dict[str, Any] = {}
        evals: list[Any] = []
        history: dict[str, Any] = {}
        state = None
        try:
            for role in roles:
                iterators[role] = ShardDataIter(role, str(Path(cache_root) / role))
                matrices[role] = xgboost.DMatrix(iterators[role])
            input_rows = {
                role: int(matrix.num_row()) for role, matrix in matrices.items()
            }
            if recover_empty_shards:
                empty = np.asarray([input_rows[role] == 0 for role in roles], np.int32)
                # All ranks have drained the role iterators before entering
                # the collective, so an empty shard cannot strand its peers.
                if world_size > 1:
                    empty = xgboost.collective.allreduce(
                        empty, xgboost.collective.Op.MAX
                    )
                empty_roles = tuple(
                    role for role, flag in zip(roles, empty, strict=True) if flag
                )
                if empty_roles:
                    return EmptyWorkerShards(empty_roles)
            elif any(rows < 1 for rows in input_rows.values()):
                raise AlgorithmExecutionError("XGBoost Worker shard is empty")
            callbacks = []
            if interval:
                state = training_callback(
                    dtrain=matrices["train"],
                    patience=patience,
                    maximize=maximize,
                    selection_metric=selection_metric,
                    interval=interval,
                    restored=restored,
                    report=periodic_report,
                )
                callbacks.append(state)
            elif patience is not None:
                callbacks.append(
                    early_stopping_callback(
                        patience=patience,
                        selection_metric=selection_metric,
                        maximize=maximize,
                    )
                )
            evals = [(matrices[role], role) for role in roles]
            params = dict(config["params"])
            if isinstance(params.get("eval_metric"), tuple):
                params["eval_metric"] = list(params["eval_metric"])
            booster = xgboost.train(
                params,
                matrices["train"],
                num_boost_round=(
                    0
                    if restored and restored["stopped"]
                    else rounds - (restored["completed_rounds"] if restored else 0)
                ),
                **(
                    {"xgb_model": bytearray(restore_model)}
                    if restore_model is not None
                    else {}
                ),
                evals=evals,
                evals_result=history,
                callbacks=callbacks,
                verbose_eval=False,
            )
            metadata: dict[str, Any] = {
                "schema_version": 1,
                "training_rounds": state.completed if state is not None else rounds,
                "model_rounds": int(booster.num_boosted_rounds()),
            }
            if patience is not None:
                validation_history = (
                    {state.metric: state.scores}
                    if state is not None
                    else history.get("validation", {})
                )
                metric = selection_metric
                if metric is None and len(validation_history) == 1:
                    metric = next(iter(validation_history))
                if metric not in validation_history:
                    raise AlgorithmExecutionError("XGBoost selection metric is missing")
                scores = validation_history[metric]
                if not scores or any(not math.isfinite(score) for score in scores):
                    raise AlgorithmExecutionError(
                        "XGBoost selection scores must be finite"
                    )
                metadata.update(
                    training_rounds=len(scores),
                    best_iteration=int(booster.best_iteration),
                    best_score=float(booster.best_score),
                    selection_metric=f"validation-{metric}",
                    maximize=maximize,
                )
            try:
                metadata = _validate_training_metadata(metadata)
            except ValueError as exc:
                raise AlgorithmExecutionError(str(exc)) from exc
            if metadata["training_rounds"] > rounds:
                raise AlgorithmExecutionError(
                    "XGBoost exceeded the requested training rounds"
                )
        except BaseException as exc:
            # Completed native frames retain DMatrix arguments on report failure.
            # Release those locals before removing their cache pages.
            clear_frames(exc.__traceback__)
            raise
        finally:
            # DMatrix owns external-memory pages. Release it before its cache directory.
            evals.clear()
            matrices.clear()
            iterators.clear()
            if state is not None:
                state.matrix = None
            gc.collect()

    raw = bytes(booster.save_raw(raw_format="ubj"))
    digest = hashlib.sha256(raw).hexdigest()
    runtime = ray.get_runtime_context()

    evidence = {
        "worker_id": str(runtime.get_worker_id()),
        "node_id": str(runtime.get_node_id()),
        "rank": rank,
        "world_size": world_size,
        "shard_id": hashlib.sha256(
            f"{config['binding_digest']}:{rank}/{world_size}".encode("ascii")
        ).hexdigest(),
        "rows_processed": input_rows["train"],
        "input_rows": input_rows,
        "batch_count": state.completed - state.start
        if state is not None
        else metadata["training_rounds"],
        "collective_steps": state.completed - state.start
        if state is not None
        else metadata["training_rounds"],
        "model_state_digest": digest,
        "resources": assigned_resources().to_dict(),
    }
    metrics = {
        "model_state_digest": digest,
        **{key: value for key, value in metadata.items() if key != "schema_version"},
    }
    if state is not None:
        metrics.update(
            state.last_metrics,
            resumed_from_round=state.start,
            attempt_training_rounds=state.completed - state.start,
        )
        metrics[REPORT_KEY] = {
            "phase": "final",
            "invocation": config["invocation"],
            "worker": evidence,
        }
    for role, values in history.items():
        for metric, scores in values.items():
            if not scores or not math.isfinite(scores[-1]):
                raise AlgorithmExecutionError(
                    "XGBoost evaluation scores must be finite"
                )
            metrics[f"{role}-{metric}"] = scores[-1]
    if not interval:
        ray.get(evidence_actor.record.remote(evidence))
    if rank == 0:
        with tempfile.TemporaryDirectory(prefix="tributo-xgboost-") as directory:
            root = Path(directory)
            booster.save_model(root / "model.ubj")
            (root / "feature_names.json").write_text(
                json.dumps(feature_names), encoding="utf-8"
            )
            (root / "training_metadata.json").write_text(
                json.dumps(metadata, sort_keys=True, allow_nan=False), encoding="utf-8"
            )
            if state is not None:
                write_checkpoint(
                    root,
                    full_model=state.full_model,
                    state=state,
                    identity=cast(Mapping[str, Any], identity),
                    selected=raw,
                    metadata=metadata,
                )
            report_checkpoint(metrics, root)
    else:
        report_checkpoint(metrics, None)
    return None


class DistributedXGBoost(FrameworkNativeAlgorithm):
    """Train one synchronized Booster through Ray's public XGBoostTrainer."""

    supports_cpu_io = True

    def __init__(self, plan: ResolvedAlgorithmPlan) -> None:
        self.plan = plan
        self.collector: Any | None = None
        self.invocation: str | None = None
        if plan.runtime.resume_from is not None:
            raise AlgorithmConfigurationError(
                "official XGBoost resume requires a separate failure-recovery gate"
            )

    def validate_environment(self) -> None:
        enable_ray_train_v2()
        try:
            from tributo.algorithms.builtin.xgboost.dependency import validate_xgboost

            validate_xgboost()
            import xgboost
            from ray.train.v2.xgboost.xgboost_trainer import XGBoostTrainer
        except ImportError as exc:
            raise AlgorithmConfigurationError(
                "official XGBoost requires xgboost and Ray Train"
            ) from exc
        if not xgboost.__version__ or XGBoostTrainer is None:
            raise AlgorithmConfigurationError("XGBoost environment is invalid")

    def _empty_training_input_error(self) -> AlgorithmConfigurationError:
        workers = self.plan.runtime.worker_count
        return EmptyTrainingInputError(
            f"XGBoost train input has 0 rows for {workers} workers"
        )

    def bind_datasets(self, datasets: Mapping[str, object]) -> Mapping[str, object]:
        try:
            XGBoostInputValidator().validate(
                self.plan.input_bindings.descriptor_payload()
            )
        except ValueError as exc:
            raise AlgorithmConfigurationError(str(exc)) from exc
        expected_roles = {binding.name for binding in self.plan.input_bindings.bindings}
        if set(datasets) != expected_roles:
            raise AlgorithmConfigurationError(
                "XGBoost Dataset roles must match bindings"
            )
        data = cast(Mapping[str, Any], self.plan.algorithm_config.get("data", {}))
        configured_features = tuple(data.get("feature_columns", ()))
        binding = self.plan.primary_input_binding
        feature_names = configured_features or binding.feature_names
        if tuple(feature_names) != binding.feature_names:
            raise AlgorithmConfigurationError(
                "XGBoost data.feature_columns must match InputBinding"
            )
        if data.get("label_col") != binding.label_name:
            raise AlgorithmConfigurationError(
                "XGBoost data.label_col must match InputBinding label"
            )
        training = cast(
            Mapping[str, Any], self.plan.algorithm_config.get("training", {})
        )
        if (
            training.get("early_stopping_rounds") is not None
            and "validation" not in datasets
        ):
            raise AlgorithmConfigurationError(
                "XGBoost early stopping requires validation input"
            )
        import pyarrow as pa
        from pandas.api.types import is_numeric_dtype

        columns = [*feature_names, cast(str, binding.label_name)]
        output: dict[str, object] = {}
        for role in ("train", "validation"):
            if role not in datasets:
                continue
            dataset = cast(Any, datasets[role])
            schema = dataset.schema(fetch_if_missing=role != "train")
            if schema is None:
                # Reuse one bounded read for both the row and schema checks.
                sample = dataset.limit(1).materialize()
                if sample.count() == 0:
                    if role == "train":
                        raise self._empty_training_input_error()
                    raise self._insufficient_role_rows(role, 0)
                schema = sample.schema(fetch_if_missing=False)
            if schema is None:
                raise AlgorithmConfigurationError(
                    f"XGBoost {role} schema is unavailable"
                )
            types = dict(zip(schema.names, schema.types, strict=True))
            for column in columns:
                dtype = types.get(column)
                numeric = (
                    pa.types.is_integer(dtype)
                    or pa.types.is_floating(dtype)
                    or pa.types.is_boolean(dtype)
                    if isinstance(dtype, pa.DataType)
                    else dtype is not None and is_numeric_dtype(dtype)
                )
                if not numeric:
                    raise AlgorithmConfigurationError(
                        f"XGBoost {role} column {column!r} must exist and be numeric"
                    )
            output[role] = dataset_for_row_count(dataset.select_columns(columns))
        return output

    def _insufficient_role_rows(
        self, role: str, rows: int
    ) -> AlgorithmConfigurationError:
        workers = self.plan.runtime.worker_count
        return AlgorithmConfigurationError(
            f"XGBoost {role} input has {rows} rows for {workers} workers"
        )

    def _fit(
        self,
        config: Mapping[str, Any],
        datasets: Mapping[str, object],
        expected_role_rows: Mapping[str, int],
        fit_trainer: Callable[[object], object],
    ) -> object:
        worker_count = self.plan.runtime.worker_count
        for role, rows in expected_role_rows.items():
            require_shard_rows(f"XGBoost {role}", rows, worker_count)

        assigned_shards: dict[str, tuple[Dataset, ...]] = {}
        while True:
            try:
                result = fit_trainer(
                    self.build_trainer(
                        config, datasets, assigned_shards=assigned_shards
                    )
                )
            except BaseException:
                self._release_collector()
                raise

            returned = getattr(result, "return_value", None)
            if not isinstance(returned, EmptyWorkerShards):
                return result
            self._release_collector()
            empty_roles = set(returned.roles)
            if not empty_roles or not empty_roles <= expected_role_rows.keys():
                raise AlgorithmExecutionError(
                    "XGBoost reported invalid empty shard roles"
                )
            if already_assigned := empty_roles.intersection(assigned_shards):
                roles = ", ".join(sorted(already_assigned))
                raise AlgorithmExecutionError(
                    f"XGBoost worker shards are still empty after repartitioning: {roles}"
                )
            # Ray Train has torn down the worker group, freeing CPUs for Ray Data.
            for role in sorted(empty_roles):
                assigned_shards[role] = repartition_dataset_role(
                    cast("Dataset", datasets[role]),
                    f"XGBoost {role}",
                    expected_role_rows[role],
                    worker_count,
                )
                logger.warning(
                    "Repartitioning XGBoost %s rows after an empty worker shard", role
                )

    def build_trainer(
        self,
        config: Mapping[str, Any],
        datasets: Mapping[str, object],
        *,
        assigned_shards: Mapping[str, tuple[Dataset, ...]] | None = None,
    ) -> object:
        from tributo.algorithms import validate_worker_environment
        from tributo.algorithms.builtin.xgboost.dependency import validate_xgboost

        expected_environment = validate_xgboost()
        expected_versions = validate_worker_environment(self.plan.environment)
        enable_ray_train_v2()

        # Initialize Ray's XGBoost package before importing its V2 backend.
        import ray.train.xgboost
        from ray.train.v2.api.config import RunConfig, ScalingConfig
        from ray.train.v2.xgboost.config import XGBoostConfig
        from ray.train.v2.xgboost.xgboost_trainer import XGBoostTrainer

        data = cast(Mapping[str, Any], config.get("data", {}))
        model = dict(cast(Mapping[str, Any], config.get("model", {})))
        training = cast(Mapping[str, Any], config.get("training", {}))
        ray_config = cast(Mapping[str, Any], config.get("ray", {}))
        binding = self.plan.primary_input_binding
        rounds, patience, maximize, selection_metric = _validate_training_options(
            training, model
        )
        interval, failures = _validate_recovery_options(training, ray_config, model)
        self.invocation = uuid4().hex
        cpu_io = self.plan.runtime.cpu_io
        # Keep the collector alive when an isolated training node is replaced.
        collector_type = ray.remote(_EvidenceCollector).options(
            num_cpus=0,
            label_selector=dict(cpu_io.label_selector) if cpu_io is not None else None,
        )
        self.collector = collector_type.remote()
        return XGBoostTrainer(
            **train_options(
                self.plan.ray_options,
                "trainer",
                train_loop_per_worker=_train_loop,
                xgboost_config=XGBoostConfig(
                    **train_options(self.plan.ray_options, "backend_config")
                ),
                train_loop_config={
                    "_ray_iterator": self.plan.ray_options.get("train", {}).get(
                        "iter_batches", {}
                    ),
                    "expected_environment": expected_environment,
                    "cpu_io": self.plan.runtime.cpu_io,
                    "expected_environment_spec": self.plan.environment,
                    "expected_environment_versions": expected_versions,
                    "feature_names": list(binding.feature_names),
                    "label_name": str(data["label_col"]),
                    "params": model,
                    "num_boost_round": rounds,
                    "input_roles": list(datasets),
                    "recover_empty_shards": True,
                    **(
                        {
                            "checkpoint_interval_rounds": interval,
                            "invocation": self.invocation,
                            "plan_id": self.plan.plan_id,
                        }
                        if interval
                        else {}
                    ),
                    **(
                        {
                            "early_stopping_rounds": patience,
                            "maximize": maximize,
                            "selection_metric": selection_metric,
                        }
                        if patience is not None
                        else {}
                    ),
                    "evidence_actor": self.collector,
                    "binding_digest": self.plan.primary_input_descriptor.binding_digest,
                },
                scaling_config=ScalingConfig(
                    **train_options(
                        self.plan.ray_options,
                        "scaling_config",
                        num_workers=self.plan.runtime.worker_count,
                        use_gpu=self.plan.runtime.num_gpus > 0,
                        placement_strategy="SPREAD",
                        resources_per_worker=worker_resources(
                            self.plan.runtime.num_cpus,
                            self.plan.runtime.num_gpus,
                            self.plan.runtime.custom_resources,
                            self.plan.runtime.memory_bytes,
                        ),
                    )
                ),
                datasets=cast(dict[str, Any], dict(datasets)),
                dataset_config=CompleteCoverageDataConfig(
                    datasets_to_split=list(datasets), assigned_shards=assigned_shards
                ),
                run_config=RunConfig(
                    **train_options(
                        self.plan.ray_options,
                        "run_config",
                        name=f"tributo-official-xgboost-{self.invocation}",
                        storage_path=str(ray_config["storage_path"]),
                        **self._recovery_run_options(interval, failures),
                    )
                ),
            )
        )

    def _recovery_run_options(self, interval: int, failures: int) -> dict[str, Any]:
        if not interval:
            return {}
        from ray.train.v2.api.config import CheckpointConfig, FailureConfig

        from tributo.algorithms.builtin.xgboost.checkpointing import evidence_callback

        failure_options: dict[str, Any] = {
            "max_failures": failures,
            "controller_failure_limit": 0,
            "max_preemption_failures": 0,
        }
        return {
            "failure_config": FailureConfig(**failure_options),
            "checkpoint_config": CheckpointConfig(num_to_keep=1),
            "callbacks": [
                evidence_callback(
                    self.collector,
                    cast(str, self.invocation),
                    self.plan.runtime.worker_count,
                )
            ],
        }

    def _release_collector(self) -> None:
        import ray

        if self.collector is not None:
            ray.kill(self.collector, no_restart=True)
            self.collector = None

    def collect_evidence(self, result: object) -> Mapping[str, Any]:
        import ray

        if self.collector is None:
            raise AlgorithmExecutionError("XGBoost evidence collector is missing")
        interval = self.plan.algorithm_config.get("training", {}).get(
            "checkpoint_interval_rounds", 0
        )
        try:
            if interval:
                from tributo.algorithms.builtin.xgboost.checkpointing import (
                    check_final_result,
                )

                group = ray.get(self.collector.final_snapshot.remote())
                if group is None:
                    raise AlgorithmExecutionError(
                        "XGBoost final Worker evidence is missing"
                    )
                check_final_result(result, group, cast(str, self.invocation))
                workers = group["workers"]
            else:
                workers = ray.get(self.collector.snapshot.remote())
        finally:
            self._release_collector()
        if len(workers) != self.plan.runtime.worker_count:
            raise AlgorithmExecutionError("XGBoost did not report every Worker")
        digests = {str(item.get("model_state_digest")) for item in workers}
        if len(digests) != 1:
            raise AlgorithmExecutionError("XGBoost Booster state diverged")
        return {
            "workers": workers,
            "state": {
                "coordination": "framework_native",
                "synchronized": True,
                "bounded": True,
                "global_model_digest": next(iter(digests)),
                "details": {"framework": "xgboost", "collective": "rabit"},
            },
            "input_complete": True,
        }

    def checkpoint_source(self, result: object) -> object:
        checkpoint = getattr(result, "checkpoint", None)
        if checkpoint is None:
            raise AlgorithmExecutionError("XGBoost result has no checkpoint")
        return checkpoint


def create_algorithm(
    *,
    plan: ResolvedAlgorithmPlan,
    implementation: object,
    artifacts: tuple[object, ...],
) -> DistributedXGBoost:
    del artifacts
    if implementation is not DistributedXGBoost:
        raise AlgorithmConfigurationError("XGBoost implementation drifted")
    return DistributedXGBoost(plan)


def _evaluation_options(value: object) -> object:
    """Copy portable options out of the immutable resolved plan."""
    if isinstance(value, Mapping):
        return {key: _evaluation_options(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_evaluation_options(item) for item in value]
    return value


def _evaluate_checkpoint(
    config: Mapping[str, Any], model_bytes: bytes, feature_names: tuple[str, ...]
) -> tuple[dict[str, float], Mapping[str, Any] | None]:
    from tributo.algorithms.builtin.xgboost.dependency import validate_xgboost

    validate_xgboost()
    import xgboost

    from tributo.algorithms.builtin.xgboost.evaluation import CheckpointEvaluation

    reference = QualifiedReference.parse(config["callback"])
    try:
        callback: object = importlib.import_module(reference.module)
        for part in reference.qualname.split("."):
            callback = getattr(callback, part)
        if not callable(callback):
            raise TypeError("callback is not callable")
        model = xgboost.Booster(model_file=bytearray(model_bytes))
        result = callback(
            model,
            feature_names=feature_names,
            options=_evaluation_options(config.get("options", {})),
        )
    except Exception:
        raise AlgorithmExecutionError("XGBoost checkpoint evaluation failed") from None

    report = None
    if isinstance(result, CheckpointEvaluation):
        report = result.report
        if not isinstance(report, Mapping):
            raise AlgorithmExecutionError(
                "XGBoost checkpoint evaluation report is invalid"
            )
        result = result.metrics
    if not isinstance(result, Mapping):
        raise AlgorithmExecutionError(
            "XGBoost checkpoint evaluation metrics are invalid"
        )
    metrics: dict[str, float] = {}
    for name, value in result.items():
        if not isinstance(name, str) or not name or type(value) not in (int, float):
            raise AlgorithmExecutionError(
                "XGBoost checkpoint evaluation metrics are invalid"
            )
        try:
            score = float(value)
        except (OverflowError, ValueError):
            raise AlgorithmExecutionError(
                "XGBoost checkpoint evaluation metrics are invalid"
            ) from None
        if not math.isfinite(score):
            raise AlgorithmExecutionError(
                "XGBoost checkpoint evaluation metrics are invalid"
            )
        metrics[name] = score
    return metrics, report


def export_result(
    *,
    result: object,
    checkpoint: object,
    plan: ResolvedAlgorithmPlan,
    run_id: str,
) -> AlgorithmExecutionResult:
    from tributo.algorithms.builtin.xgboost.dependency import validate_xgboost

    validate_xgboost()
    import xgboost

    from tributo.algorithms.builtin.xgboost.native import _check_training_metadata
    from tributo.exporting.models import (
        BundleOutputConfig,
        CheckpointField,
        ExportCheckpointV1,
        ExportSource,
        ExportTarget,
    )
    from tributo.exporting.service import BundleExportService

    raw_metrics = getattr(result, "metrics", {})
    if not isinstance(raw_metrics, Mapping):
        raise AlgorithmExecutionError("XGBoost result metrics must be a mapping")
    metrics: dict[str, Any] = {}
    for key, value in raw_metrics.items():
        if isinstance(key, str) and key.startswith(("train-", "validation-")):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise AlgorithmExecutionError(
                    "XGBoost evaluation scores must be finite"
                )
            metrics[key] = float(value)
        elif key in {
            "training_rounds",
            "resumed_from_round",
            "attempt_training_rounds",
        }:
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < (1 if key == "training_rounds" else 0)
            ):
                raise AlgorithmExecutionError(
                    "XGBoost reported training rounds are invalid"
                )
            metrics[key] = value
    output = plan.algorithm_config.get("output")
    if not isinstance(output, Mapping) or not isinstance(output.get("bundle_uri"), str):
        raise AlgorithmConfigurationError("XGBoost output.bundle_uri is required")
    try:
        evaluation = _checkpoint_evaluation_config(output)
    except ValueError as exc:
        raise AlgorithmConfigurationError(str(exc)) from exc
    with cast(Any, checkpoint).as_directory() as directory:
        root = Path(directory)
        training = cast(Mapping[str, Any], plan.algorithm_config.get("training", {}))
        if training.get("checkpoint_interval_rounds", 0):
            from tributo.algorithms.builtin.xgboost.checkpointing import (
                REPORT_KEY,
                read_checkpoint,
                recovery_identity,
            )

            internal = raw_metrics.get(REPORT_KEY, {})
            if not isinstance(internal, Mapping) or internal.get("phase") != "final":
                raise AlgorithmExecutionError(
                    "XGBoost export requires a final checkpoint"
                )
            identity = recovery_identity(
                {
                    "invocation": internal.get("invocation"),
                    "plan_id": plan.plan_id,
                    "feature_names": plan.primary_input_binding.feature_names,
                    "label_name": plan.primary_input_binding.label_name,
                    "input_roles": [
                        binding.name for binding in plan.input_bindings.bindings
                    ],
                },
                plan.runtime.worker_count,
            )
            _, _, _, selection_metric = _validate_training_options(
                training,
                cast(Mapping[str, Any], plan.algorithm_config.get("model", {})),
            )
            _, recovery = read_checkpoint(
                root,
                identity=identity,
                rounds=training.get("num_rounds", 10),
                patience=training.get("early_stopping_rounds"),
                maximize=training.get("maximize"),
                selection_metric=selection_metric,
            )
            if (
                recovery["phase"] != "final"
                or recovery["selected_sha256"] != raw_metrics.get("model_state_digest")
                or recovery["completed_rounds"] != metrics.get("training_rounds")
                or metrics.get("resumed_from_round", -1)
                + metrics.get("attempt_training_rounds", -1)
                != recovery["completed_rounds"]
            ):
                raise AlgorithmExecutionError(
                    "XGBoost final checkpoint and result diverged"
                )
        booster = xgboost.Booster()
        booster.load_model(root / "model.ubj")
        metadata_path = root / "training_metadata.json"
        try:
            metadata = (
                _validate_training_metadata(
                    json.loads(metadata_path.read_text(encoding="utf-8"))
                )
                if metadata_path.is_file()
                else None
            )
            if metadata is not None:
                _check_training_metadata(booster, metadata)
        except (ValueError, OSError, AttributeError) as exc:
            raise AlgorithmExecutionError(
                "XGBoost checkpoint training metadata is invalid"
            ) from exc
        training = cast(Mapping[str, Any], plan.algorithm_config.get("training", {}))
        if training.get("early_stopping_rounds") is not None and metadata is None:
            raise AlgorithmExecutionError(
                "XGBoost early stopping checkpoint metadata is missing"
            )
        if metadata is not None:
            metrics.update(
                {
                    key: value
                    for key, value in metadata.items()
                    if key != "schema_version"
                }
            )
        try:
            raw_feature_names = json.loads(
                (root / "feature_names.json").read_text(encoding="utf-8")
            )
            if not isinstance(raw_feature_names, list) or not all(
                isinstance(name, str) and name for name in raw_feature_names
            ):
                raise ValueError("invalid feature names")
            feature_names = tuple(raw_feature_names)
            if (
                feature_names != plan.primary_input_binding.feature_names
                or len(feature_names) != booster.num_features()
                or (
                    booster.feature_names is not None
                    and tuple(booster.feature_names) != feature_names
                )
            ):
                raise ValueError("feature names or count differ")
        except (OSError, ValueError) as exc:
            raise AlgorithmExecutionError(
                "XGBoost checkpoint features do not match the training binding or model"
            ) from exc
        learner = json.loads(booster.save_config())["learner"]
        objective = str(learner["objective"]["name"])
        classification = objective.startswith(("binary:", "multi:"))
        class_count = max(2, int(learner["learner_model_param"]["num_class"]))
        output_schema = (
            (
                CheckpointField(name="label", dtype="int64", shape=("batch",)),
                CheckpointField(
                    name="probabilities",
                    dtype="float32",
                    shape=("batch", class_count),
                ),
            )
            if classification
            else (
                CheckpointField(
                    name="prediction",
                    dtype="float32",
                    shape=("batch", 1),
                ),
            )
        )
        checkpoint_contract = ExportCheckpointV1(
            trainer_type="xgboost",
            architecture_id="xgboost",
            input_schema=(
                CheckpointField(
                    name="float_input",
                    dtype="float32",
                    shape=("batch", len(feature_names)),
                ),
            ),
            output_schema=output_schema,
            preprocessing={"type": "none"},
            task_type="classification" if classification else "regression",
            framework="xgboost",
            framework_version=xgboost.__version__,
            checkpoint_format_version=1,
        )
        model_bytes = bytes(booster.save_raw(raw_format="ubj"))
        source_fingerprint = hashlib.sha256(model_bytes).hexdigest()
        metrics["model_state_digest"] = source_fingerprint
        evaluation_report: Mapping[str, Any] | None = None
        if evaluation is not None:
            evaluation_metrics, evaluation_report = _evaluate_checkpoint(
                evaluation, model_bytes, feature_names
            )
            metrics["checkpoint_evaluation"] = evaluation_metrics
            if evaluation_report is not None:
                try:
                    # Validate the same portable JSON contract before publication.
                    validated = AlgorithmExecutionResult(
                        status="succeeded",
                        metrics=metrics,
                        outputs={"checkpoint_evaluation": evaluation_report},
                    )
                    encoded = json.dumps(
                        validated.outputs["checkpoint_evaluation"], allow_nan=False
                    ).encode("utf-8")
                    if len(encoded) > 1_048_576:
                        raise ValueError("evaluation report exceeds 1 MiB")
                    evaluation_report = validated.outputs["checkpoint_evaluation"]
                except (TypeError, ValueError, AlgorithmConfigurationError):
                    raise AlgorithmExecutionError(
                        "XGBoost checkpoint evaluation report is invalid"
                    ) from None
        source = ExportSource(
            source_kind="xgboost_result",
            model_object=booster,
            architecture_id="xgboost",
            feature_schema={"feature_names": list(feature_names)},
            metadata={
                "framework": "xgboost",
                "framework_versions": {"xgboost": xgboost.__version__},
                "objective": objective,
                "task_type": checkpoint_contract.task_type,
                "producer_distribution": "tributo",
                **({"training_metadata": metadata} if metadata is not None else {}),
            },
            source_fingerprint=source_fingerprint,
            checkpoint_contract=checkpoint_contract,
        )
        from tributo.explainability.contracts import ExplainabilityConfig

        explainability = ExplainabilityConfig.model_validate(
            _evaluation_options(output.get("explainability", {}))
        )
        roles = {"inference": "onnx-model", "native": "native-model"}
        if explainability.enabled and explainability.backend in {"auto", "tree"}:
            roles["explainability_model"] = "native-model"
        bundle = BundleExportService().export_bundle(
            source,
            BundleOutputConfig(
                bundle_uri=str(output["bundle_uri"]),
                storage_profile=output.get("storage_profile"),
                request_id=run_id,
                run_id=run_id,
                targets=[
                    ExportTarget(
                        name="onnx-model",
                        format="onnx",
                        exporter_id="official-xgboost-onnx-v1",
                    ),
                    ExportTarget(
                        name="native-model",
                        format="ubj",
                        exporter_id="official-xgboost-ubj-v1",
                    ),
                ],
                roles=roles,
                explainability=explainability,
            ),
        )
    return AlgorithmExecutionResult(
        status="succeeded",
        metrics=metrics,
        outputs={
            "bundle_id": bundle.bundle_id,
            "bundle_uri": bundle.canonical_uri,
            "execution_id": bundle.execution_id,
            "manifest_sha256": bundle.manifest_sha256,
            **(
                {"checkpoint_evaluation": evaluation_report}
                if evaluation_report is not None
                else {}
            ),
        },
    )


__all__ = ["DistributedXGBoost", "create_algorithm", "export_result"]
