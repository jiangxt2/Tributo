"""Reusable public XGBoost stage runner for official multi-stage algorithms."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, cast

from tributo._common.cpu_io import current_cpu_io
from tributo._common.ray_options import train_options, worker_resources
from tributo.algorithms.api import (
    AlgorithmExecutionError,
    EnvironmentSpec,
    WorkerResources,
)
from tributo.algorithms.builtin.xgboost.algorithm import _EvidenceCollector, _train_loop
from tributo.algorithms.builtin.xgboost.data_config import StageRowsDataConfig
from tributo.integrations.algorithm_runtimes.ray_train import enable_ray_train_v2
from tributo.training.checkpoint_io import fit_on_cpu, open_checkpoint


@dataclass(frozen=True)
class XGBoostStageResult:
    """One completed distributed Booster stage and its bounded evidence."""

    name: str
    checkpoint: object
    booster_raw: bytes
    evidence: Mapping[str, object]
    row_count: int


class XGBoostStageRunner:
    """Run named Ray Train/XGBoost stages through one audited implementation."""

    def __init__(
        self,
        *,
        worker_count: int,
        resources_per_worker: WorkerResources,
        storage_path: str,
        input_binding_digest: str,
        environment: EnvironmentSpec | None = None,
        ray_options: Mapping[str, Any] | None = None,
    ) -> None:
        self.ray_options = ray_options or {}
        self.worker_count = worker_count
        self.resources = resources_per_worker
        self.storage_path = storage_path
        self.input_binding_digest = input_binding_digest
        if environment is None:
            from tributo.algorithms.builtin.xgboost.descriptor import XGBOOST_DESCRIPTOR

            environment = XGBOOST_DESCRIPTOR.registration.environment
        self.environment = environment

    def fit(
        self,
        name: str,
        dataset: object,
        *,
        feature_names: tuple[str, ...],
        label_name: str,
        params: Mapping[str, object],
        num_boost_round: int,
    ) -> XGBoostStageResult:
        enable_ray_train_v2()
        from tributo.algorithms import validate_worker_environment
        from tributo.algorithms.builtin.xgboost.dependency import validate_xgboost

        expected_environment = validate_xgboost()
        expected_versions = validate_worker_environment(self.environment)
        # Initialize Ray's XGBoost package before importing its V2 backend.
        import ray.train.xgboost
        import xgboost
        from ray.train.v2.api.config import RunConfig, ScalingConfig
        from ray.train.v2.xgboost.config import XGBoostConfig
        from ray.train.v2.xgboost.xgboost_trainer import XGBoostTrainer

        dataset_value = cast(Any, dataset).materialize()
        rows = int(dataset_value.count())
        if rows < self.worker_count:
            raise AlgorithmExecutionError(
                f"XGBoost stage {name!r} has insufficient rows for every Worker"
            )
        # Split before Train reserves worker CPUs: splitting inside configure()
        # can wait forever for a CPU when the workers occupy the whole cluster.
        dataset_config = StageRowsDataConfig(dataset_value, rows, self.worker_count)
        collector_type = ray.remote(_EvidenceCollector).options(num_cpus=0)
        collector: Any = collector_type.remote()
        stage_digest = hashlib.sha256(
            f"{self.input_binding_digest}:{name}".encode("utf-8")
        ).hexdigest()
        try:
            trainer = XGBoostTrainer(
                **train_options(
                    self.ray_options,
                    "trainer",
                    train_loop_per_worker=_train_loop,
                    xgboost_config=XGBoostConfig(
                        **train_options(self.ray_options, "backend_config")
                    ),
                    train_loop_config={
                        "_ray_iterator": self.ray_options.get("train", {}).get(
                            "iter_batches", {}
                        ),
                        "expected_environment": expected_environment,
                        "cpu_io": current_cpu_io(),
                        "expected_environment_spec": self.environment,
                        "expected_environment_versions": expected_versions,
                        "feature_names": list(feature_names),
                        "label_name": label_name,
                        "params": dict(params),
                        "num_boost_round": num_boost_round,
                        "evidence_actor": collector,
                        "binding_digest": stage_digest,
                    },
                    scaling_config=ScalingConfig(
                        **train_options(
                            self.ray_options,
                            "scaling_config",
                            num_workers=self.worker_count,
                            use_gpu=self.resources.num_gpus > 0,
                            placement_strategy="SPREAD",
                            resources_per_worker=worker_resources(
                                self.resources.num_cpus,
                                self.resources.num_gpus,
                                self.resources.custom,
                                self.resources.memory_bytes,
                            ),
                        )
                    ),
                    datasets={"train": dataset_value},
                    dataset_config=dataset_config,
                    run_config=RunConfig(
                        **train_options(
                            self.ray_options,
                            "run_config",
                            name=f"tributo-xgboost-stage-{name}",
                            storage_path=self.storage_path,
                        )
                    ),
                )
            )
            result = fit_on_cpu(trainer.fit, current_cpu_io())
            checkpoint = result.checkpoint
            if checkpoint is None:
                raise AlgorithmExecutionError(
                    f"XGBoost stage {name!r} did not publish a Checkpoint"
                )
            workers = ray.get(collector.snapshot.remote())
            digests = {str(item.get("model_state_digest")) for item in workers}
            if len(workers) != self.worker_count or len(digests) != 1:
                raise AlgorithmExecutionError(
                    f"XGBoost stage {name!r} evidence is incomplete"
                )
            with open_checkpoint(checkpoint) as directory:
                booster = xgboost.Booster()
                booster.load_model(f"{directory}/model.ubj")
                booster_raw = bytes(booster.save_raw(raw_format="ubj"))
            evidence: Mapping[str, object] = {
                "workers": workers,
                "state": {
                    "coordination": "framework_native",
                    "synchronized": True,
                    "bounded": True,
                    "global_model_digest": next(iter(digests)),
                    "details": {
                        "framework": "xgboost",
                        "collective": "rabit",
                        "stage": name,
                    },
                },
                "input_complete": True,
                "expected_training_rows": rows,
            }
            return XGBoostStageResult(
                name=name,
                checkpoint=checkpoint,
                booster_raw=booster_raw,
                evidence=evidence,
                row_count=rows,
            )
        finally:
            ray.kill(collector, no_restart=True)


__all__ = ["XGBoostStageResult", "XGBoostStageRunner"]
