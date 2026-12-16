"""Certify built-in DNN and PU on the pinned two-node Linux CPU profile."""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import ray
from ray.data import DataContext

from tributo.algorithms import (
    AlgorithmOperation,
    AlgorithmRequest,
    ExecutionProfile,
    ExecutionRequest,
    InputBinding,
    build_algorithm_dispatcher,
)
from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
from tributo.data import IngestionRequest
from tributo.inference import (
    BundleModelReference,
    InferenceRequest,
    InputBindingSpec,
    OutputBindingSpec,
    ParquetResultSinkRequest,
    RayExecutionPolicy,
    TensorInputBinding,
    TensorOutputBinding,
    run_inference,
)
from tributo.integrations.algorithm_inputs import (
    INGESTION_RESOLVER_ID,
    IngestionInputInvocation,
)

ROWS = 64
POSITIVE_ROWS = 16
TOLERANCE = 1e-6
ROW_ID_BY_USAGE = {
    float(value): index
    for index, value in enumerate(np.linspace(-2.0, 2.0, ROWS, dtype=np.float32))
}


def _assert_wheel_installation() -> str:
    import tributo

    expected_version = os.environ["TRIBUTO_GATE_EXPECTED_VERSION"]
    expected_site = Path(os.environ["TRIBUTO_CORE_WHEEL_SITE"]).resolve()
    expected_sha256 = os.environ["TRIBUTO_CORE_WHEEL_SHA256"]
    distribution = importlib.metadata.distribution("tributo")
    origin = Path(tributo.__file__).resolve()
    if distribution.version != expected_version or not origin.is_relative_to(
        expected_site
    ):
        raise AssertionError(
            f"wrong Tributo installation: version={distribution.version} "
            f"origin={origin} expected_site={expected_site}"
        )
    direct_url = json.loads(distribution.read_text("direct_url.json") or "{}")
    digest = direct_url.get("archive_info", {}).get("hashes", {}).get("sha256")
    if digest != expected_sha256:
        raise AssertionError("Tributo Wheel digest does not match the candidate")
    return expected_sha256


def _stage_inputs(root: Path) -> tuple[Path, Path]:
    source = root / "input"
    source.mkdir(parents=True, exist_ok=True)
    frame = pa.table(
        {
            "row_id": np.arange(ROWS, dtype=np.int64),
            "usage": np.linspace(-2.0, 2.0, ROWS, dtype=np.float32),
            "tenure": np.linspace(1.0, -1.0, ROWS, dtype=np.float32),
            "label": np.asarray(
                [1 if index % 4 == 0 else 0 for index in range(ROWS)],
                dtype=np.int64,
            ),
        }
    )
    pq.write_table(frame.slice(0, 32), source / "part-0.parquet")
    pq.write_table(frame.slice(32), source / "part-1.parquet")
    fixed = root / "fixed.parquet"
    pq.write_table(frame.slice(0, 8), fixed)
    return source, fixed


def _configuration(
    algorithm: str,
    source: Path,
    case: Path,
    *,
    worker_count: int = 2,
    max_failures: int = 0,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "model": {"input_features": 2, "hidden_units": [8, 4]},
        "optimizer": {"learning_rate": 0.01},
        "training": {"epochs": 2, "batch_size": 8, "seed": 7},
        "ray": {
            "storage_path": str(case / "ray"),
            "max_failures": max_failures,
        },
        "output": {"bundle_uri": str(case / "bundle")},
    }
    if algorithm == "pu":
        config["loss"] = {"type": "nnpu", "class_prior": 0.25}
    return {
        "algorithm": algorithm,
        "operation": "fit",
        "profile": "cluster",
        "worker_count": worker_count,
        "input": {
            "ingestion": {
                "source": {"type": "parquet", "path": str(source)},
                "engine": "ray",
            },
            "features": ["usage", "tenure"],
            "label": "label",
        },
        "algorithm_config": config,
    }


def _decode_cli_result(output: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    for index, character in enumerate(output):
        if character != "{":
            continue
        try:
            result, _ = decoder.raw_decode(output[index:])
        except json.JSONDecodeError:
            continue
        if (
            isinstance(result, dict)
            and "status" in result
            and "execution_receipt" in result
        ):
            return result
    raise ValueError("algo run returned no result JSON")


def _run_cli(
    config: dict[str, Any], case: Path, *, trace_actor: str | None = None
) -> dict[str, Any]:
    path = case / "execution.json"
    case.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config), encoding="utf-8")
    entrypoint = (
        "from ray.data import DataContext; "
        "DataContext.get_current().target_min_block_size = 1; "
    )
    if trace_actor is not None:
        entrypoint += (
            "from tests.training.jobs.tabular_torch_stable_gate_job "
            "import _enable_worker_trace; "
            f"_enable_worker_trace({trace_actor!r}); "
        )
    entrypoint += "from tributo.cli import main; main()"
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            entrypoint,
            "algo",
            "run",
            "--config",
            str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if completed.returncode:
        raise AssertionError(
            f"algo run failed with {completed.returncode}:\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
    try:
        return _decode_cli_result(completed.stdout)
    except ValueError as error:
        raise AssertionError(
            f"algo run returned no result JSON:\n{completed.stdout}\n{completed.stderr}"
        ) from error


def _validate_receipt(result: dict[str, Any], algorithm: str) -> dict[str, Any]:
    receipt = result["execution_receipt"]
    workers = receipt["workers"]
    if (
        result["status"] != "succeeded"
        or receipt["requested_worker_count"] != 2
        or len(workers) != 2
        or len({worker["node_id"] for worker in workers}) != 2
        or receipt["distributed"] is not True
        or receipt["cross_node"] is not True
        or receipt["input_complete"] is not True
    ):
        raise AssertionError("two-node distributed execution evidence is incomplete")
    if sum(worker["input_rows"]["train"] for worker in workers) != ROWS:
        raise AssertionError("training rows were omitted or counted more than once")
    digests = {worker["model_state_digest"] for worker in workers}
    if len(digests) != 1 or receipt["state"]["global_model_digest"] not in digests:
        raise AssertionError("workers did not produce the same model state")
    if algorithm == "pu":
        groups = {
            name: sum(worker["input_rows"][f"coverage.{name}"] for worker in workers)
            for name in ("positive", "unlabeled")
        }
        if groups != {"positive": POSITIVE_ROWS, "unlabeled": ROWS - POSITIVE_ROWS}:
            raise AssertionError(f"PU group coverage is wrong: {groups}")
    return receipt


def _predict(bundle: dict[str, str], fixed: Path, output: Path) -> np.ndarray:
    request = InferenceRequest(
        model=BundleModelReference(
            uri=bundle["bundle_uri"],
            expected_manifest_sha256=bundle["manifest_sha256"],
        ),
        input={
            "source": {"type": "parquet", "path": str(fixed)},
            "engine": "ray",
        },
        input_binding=InputBindingSpec(
            tensors=(
                TensorInputBinding(
                    tensor_name="features",
                    columns=("usage", "tenure"),
                    dtype="float32",
                ),
            ),
            passthrough_columns=("row_id",),
        ),
        output_binding=OutputBindingSpec(
            tensors=(
                TensorOutputBinding(
                    tensor_name="output",
                    column="score",
                    semantic="score",
                    squeeze_singleton=True,
                ),
            )
        ),
        execution=RayExecutionPolicy(batch_size=8, concurrency=1),
        result_sink=ParquetResultSinkRequest(uri=str(output)),
    )
    result = run_inference(request)
    if result.status != "succeeded":
        raise AssertionError(f"batch inference failed: {result.failure}")
    table = pq.read_table(output).sort_by("row_id")
    if table.num_rows != 8:
        raise AssertionError("batch inference did not return every fixed input")
    return np.asarray(table["score"].to_pylist(), dtype=np.float64)


@ray.remote(num_cpus=0)
class _WorkerFailureState:
    def __init__(self) -> None:
        self.failures = 0
        self.starts = []
        self.row_ids = {}

    def start(self, rank: int, version: str, origin: str, node_id: str) -> None:
        self.starts.append(
            {"rank": rank, "version": version, "origin": origin, "node_id": node_id}
        )

    def fail_once(self) -> bool:
        if self.failures:
            return False
        self.failures += 1
        return True

    def record_rows(self, rank: int, row_ids: list[int]) -> None:
        self.row_ids.setdefault(rank, []).extend(row_ids)

    def read(self) -> dict[str, Any]:
        return {
            "failures": self.failures,
            "starts": self.starts,
            "row_ids": self.row_ids,
        }


class _TracedShard:
    def __init__(self, dataset: Any, actor: Any, rank: int) -> None:
        self._dataset = dataset
        self._actor = actor
        self._rank = rank
        self._epochs = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dataset, name)

    def iter_torch_batches(self, *args: Any, **kwargs: Any) -> Any:
        self._epochs += 1
        batches = self._dataset.iter_torch_batches(*args, **kwargs)
        if self._epochs > 1:
            yield from batches
            return
        for batch in batches:
            values = batch.get("row_id")
            if values is not None:
                row_ids = [int(value) for value in values.tolist()]
            else:
                usages = batch.get("usage")
                if usages is None:
                    raise AssertionError("training batch has no row identity")
                try:
                    row_ids = [ROW_ID_BY_USAGE[float(value)] for value in usages]
                except KeyError as error:
                    raise AssertionError("training batch has an unknown row") from error
            ray.get(self._actor.record_rows.remote(self._rank, row_ids))
            yield batch


def _trace_loop(config: dict[str, Any], *, original: Any, actor_name: str) -> Any:
    import tributo

    actor = ray.get_actor(actor_name, namespace="tributo-stable-gate")
    rank = ray.train.get_context().get_world_rank()
    ray.get(
        actor.start.remote(
            rank,
            importlib.metadata.version("tributo"),
            str(Path(tributo.__file__).resolve()),
            ray.get_runtime_context().get_node_id(),
        )
    )
    original_get_dataset_shard = ray.train.get_dataset_shard

    def traced_get_dataset_shard(role: str) -> Any:
        dataset = original_get_dataset_shard(role)
        return _TracedShard(dataset, actor, rank) if role == "train" else dataset

    ray.train.get_dataset_shard = traced_get_dataset_shard
    try:
        return original(config)
    finally:
        ray.train.get_dataset_shard = original_get_dataset_shard


def _enable_worker_trace(actor_name: str) -> None:
    import tributo.integrations.algorithm_runtimes.ray_train_torch as torch_runtime

    original = torch_runtime.torch_recipe_train_loop_per_worker
    torch_runtime.torch_recipe_train_loop_per_worker = partial(
        _trace_loop, original=original, actor_name=actor_name
    )


def _run_normal(config: dict[str, Any], case: Path, algorithm: str) -> dict[str, Any]:
    actor_name = f"trace-{algorithm}-{case.name}"
    actor = _WorkerFailureState.options(
        name=actor_name, namespace="tributo-stable-gate"
    ).remote()
    try:
        result = _run_cli(config, case, trace_actor=actor_name)
        _validate_receipt(result, algorithm)
        evidence = ray.get(actor.read.remote())
        starts = evidence["starts"]
        expected_site = Path(os.environ["TRIBUTO_CORE_WHEEL_SITE"]).resolve()
        expected_version = os.environ["TRIBUTO_GATE_EXPECTED_VERSION"]
        if (
            {item["rank"] for item in starts} != {0, 1}
            or len(starts) != 2
            or any(
                item["version"] != expected_version
                or not Path(item["origin"]).is_relative_to(expected_site)
                for item in starts
            )
        ):
            raise AssertionError("normal training workers loaded the wrong Wheel")
        row_ids = evidence["row_ids"]
        if set(row_ids) != {0, 1} or sorted(
            row_id for values in row_ids.values() for row_id in values
        ) != list(range(ROWS)):
            raise AssertionError(
                "normal training did not consume every row exactly once"
            )
        return result
    finally:
        ray.kill(actor)


def _fault_loop(config: dict[str, Any], *, original: Any, actor_name: str) -> Any:
    import tributo

    actor = ray.get_actor(actor_name, namespace="tributo-stable-gate")
    rank = ray.train.get_context().get_world_rank()
    ray.get(
        actor.start.remote(
            rank,
            importlib.metadata.version("tributo"),
            str(Path(tributo.__file__).resolve()),
            ray.get_runtime_context().get_node_id(),
        )
    )
    if rank == 1 and ray.get(actor.fail_once.remote()):
        raise RuntimeError("injected retryable rank-one worker failure")
    return original(config)


def _execute_api(config: dict[str, Any]) -> Any:
    ingestion = IngestionRequest.model_validate(config["input"]["ingestion"])
    values = {"training": IngestionInputInvocation(request=ingestion)}
    request = ExecutionRequest(
        algorithm_request=AlgorithmRequest(
            algorithm=config["algorithm"],
            operation=AlgorithmOperation.FIT,
            input_binding=InputBinding(
                name="train",
                resolver_id=INGESTION_RESOLVER_ID,
                reference="training",
                feature_names=tuple(config["input"]["features"]),
                label_name=config["input"]["label"],
            ),
            algorithm_config=config["algorithm_config"],
        ),
        profile=ExecutionProfile.CLUSTER,
        worker_count=config["worker_count"],
    )
    return build_algorithm_dispatcher().execute(
        request,
        InputExecutionContext(values),
        resolution_context=InputResolutionContext(values=values),
    )


def _retry_checks(
    algorithm: str,
    source: Path,
    root: Path,
    baseline_receipt: dict[str, Any],
) -> dict[str, Any]:
    import tributo.integrations.algorithm_runtimes.ray_train_torch as torch_runtime

    original = torch_runtime.torch_recipe_train_loop_per_worker
    summaries = {}
    expected_site = Path(os.environ["TRIBUTO_CORE_WHEEL_SITE"]).resolve()
    expected_version = os.environ["TRIBUTO_GATE_EXPECTED_VERSION"]
    try:
        for max_failures in (0, 1):
            case = root / f"candidate-{algorithm}-retry-{max_failures}"
            actor_name = f"{algorithm}-{max_failures}-{case.name}"
            actor = _WorkerFailureState.options(
                name=actor_name, namespace="tributo-stable-gate"
            ).remote()
            torch_runtime.torch_recipe_train_loop_per_worker = partial(
                _fault_loop, original=original, actor_name=actor_name
            )
            try:
                try:
                    result = _execute_api(
                        _configuration(
                            algorithm, source, case, max_failures=max_failures
                        )
                    )
                except Exception:
                    if max_failures != 0:
                        raise
                    result = None
                evidence = ray.get(actor.read.remote())
                starts = evidence["starts"]
                if evidence["failures"] != 1:
                    raise AssertionError("injected worker failure did not occur once")
                if {item["rank"] for item in starts} != {0, 1} or any(
                    item["version"] != expected_version
                    or not Path(item["origin"]).is_relative_to(expected_site)
                    for item in starts
                ):
                    raise AssertionError("training workers loaded the wrong Wheel")
                if max_failures == 0:
                    if result is not None or len(starts) != 2:
                        raise AssertionError("max_failures=0 did not fail immediately")
                    summaries["default"] = {"failed": True, "worker_starts": 2}
                else:
                    if result is None or len(starts) != 4:
                        raise AssertionError(
                            "max_failures=1 did not retry both workers"
                        )
                    receipt = _validate_receipt(
                        {
                            "status": result.execution.status,
                            "execution_receipt": result.execution_receipt.to_dict(),
                        },
                        algorithm,
                    )
                    if (
                        receipt["state"]["global_model_digest"]
                        != baseline_receipt["state"]["global_model_digest"]
                    ):
                        raise AssertionError(
                            "retry did not restart the deterministic stage"
                        )
                    summaries["retry"] = {
                        "worker_starts": 4,
                        "run_id": receipt["run_id"],
                        "model_digest": receipt["state"]["global_model_digest"],
                    }
            finally:
                ray.kill(actor)
    finally:
        torch_runtime.torch_recipe_train_loop_per_worker = original
    return summaries


def _release(root: Path) -> dict[str, Any]:
    wheel_sha256 = _assert_wheel_installation()
    source, fixed = _stage_inputs(root)
    summaries = {}
    for algorithm in ("dnn", "pu"):
        case = root / f"release-{algorithm}"
        result = _run_normal(_configuration(algorithm, source, case), case, algorithm)
        _validate_receipt(result, algorithm)
        predictions = _predict(result["outputs"], fixed, case / "predictions")
        summaries[algorithm] = {
            "outputs": result["outputs"],
            "predictions": predictions.tolist(),
        }
    summary = {
        "version": "2.0.0",
        "wheel_sha256": wheel_sha256,
        "algorithms": summaries,
    }
    (root / "release-summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return summary


def _candidate(root: Path) -> dict[str, Any]:
    wheel_sha256 = _assert_wheel_installation()
    source, fixed = _stage_inputs(root)
    release = json.loads((root / "release-summary.json").read_text(encoding="utf-8"))
    summaries = {}
    for algorithm in ("dnn", "pu"):
        single = root / f"candidate-{algorithm}-single"
        try:
            _run_cli(_configuration(algorithm, source, single, worker_count=1), single)
        except AssertionError as error:
            if "1 worker(s)" not in str(error):
                raise
        else:
            raise AssertionError("formal single-worker DNN/PU fit was accepted")

        case = root / f"candidate-{algorithm}"
        result = _run_normal(_configuration(algorithm, source, case), case, algorithm)
        receipt = _validate_receipt(result, algorithm)
        candidate_predictions = _predict(result["outputs"], fixed, case / "predictions")
        old = release["algorithms"][algorithm]
        old_predictions = _predict(old["outputs"], fixed, case / "release-predictions")
        np.testing.assert_allclose(
            old_predictions,
            np.asarray(old["predictions"], dtype=np.float64),
            rtol=TOLERANCE,
            atol=TOLERANCE,
        )
        retries = _retry_checks(algorithm, source, root, receipt)
        summaries[algorithm] = {
            "run_id": receipt["run_id"],
            "nodes": sorted({worker["node_id"] for worker in receipt["workers"]}),
            "model_digest": receipt["state"]["global_model_digest"],
            "candidate_prediction_rows": len(candidate_predictions),
            "retries": retries,
            "release_prediction_max_delta": float(
                np.max(
                    np.abs(
                        old_predictions
                        - np.asarray(old["predictions"], dtype=np.float64)
                    )
                )
            ),
        }
    return {
        "version": importlib.metadata.version("tributo"),
        "wheel_sha256": wheel_sha256,
        "algorithms": summaries,
        "prediction_tolerance": TOLERANCE,
    }


def main() -> int:
    root = Path(os.environ["TRIBUTO_STABLE_GATE_ROOT"])
    root.mkdir(parents=True, exist_ok=True)
    mode = os.environ["TRIBUTO_STABLE_GATE_MODE"]
    ray.init(address="auto")
    DataContext.get_current().target_min_block_size = 1
    try:
        result = _release(root) if mode == "release" else _candidate(root)
        (root / f"{mode}-summary.json").write_text(
            json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
        )
        print("RESULT: " + json.dumps(result, sort_keys=True), flush=True)
    finally:
        ray.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
