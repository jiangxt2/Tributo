"""Validate worker-local input preparation through the public execution APIs.

Run inside the owned Ray Jobs test cluster after creating dataset.json and the
test Iceberg catalog. All paths below are scoped to the supplied test root.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.dataset as pads
import pyarrow.parquet as pq
import ray
import ray.data

from tributo.algorithms import build_algorithm_dispatcher
from tributo.algorithms.api import (
    AlgorithmOperation,
    AlgorithmRequest,
    ExecutionProfile,
    ExecutionRequest,
    InputBinding,
)
from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
from tributo.data import (
    IcebergSourceConfig,
    IngestionRequest,
    InputMaterialization,
    ParquetSourceConfig,
)
from tributo.inference import (
    BundleModelReference,
    InferenceRequest,
    InputBindingSpec,
    OutputBindingSpec,
    ParquetResultSinkRequest,
    PredictorReference,
    RayExecutionPolicy,
    TensorInputBinding,
    TensorOutputBinding,
    run_inference,
)
from tributo.inference.executor import RayMapBatchesExecutor
from tributo.integrations.algorithm_inputs import (
    INGESTION_RESOLVER_ID,
    IngestionInputInvocation,
)
from tributo.runtime import default_model_kernel_provider, default_result_sink_provider


def _source(metadata: dict[str, Any]) -> IngestionRequest:
    return IngestionRequest(
        source=IcebergSourceConfig(
            catalog="experiment",
            table="test.events",
            catalog_properties={"type": "rest", "uri": "http://catalog:8181"},
            s3={"endpoint": "http://observer:9000", "region": "us-east-1"},
            snapshot_id=metadata["snapshot_id"],
            row_filter=metadata["filter"],
            selected_fields=["id", "f0", "f1", "f2", "filter_group", "label"],
        ),
        engine="ray",
    )


def _counted_train_loop(
    config: dict[str, Any], *, root: str, case: str, expected_rows: int
) -> None:
    import xgboost

    from tributo.algorithms.builtin.xgboost.algorithm import _train_loop

    if case == "train-cancel":
        node = ray.get_runtime_context().get_node_id()
        (Path(root) / f"blocked-train-{node}.json").write_text(
            json.dumps({"node": node, "pid": os.getpid()})
        )
        threading.Event().wait(90)
        raise AssertionError("Training worker was not cancelled")

    native_fit = xgboost.train

    def fit(*args, **kwargs):
        marker = Path(root) / f"stats-{case}.json"
        assert marker.exists()
        data = json.loads(marker.read_text())
        assert data["rows"] == {"train": expected_rows}
        (Path(root) / f"fit-{case}-{os.uname().nodename}.json").write_text(
            json.dumps({"time": time.time(), "pid": os.getpid()})
        )
        return native_fit(*args, **kwargs)

    with patch.object(xgboost, "train", fit):
        _train_loop(config)


def _interrupt_blocked_training(root: Path, stopped: threading.Event) -> None:
    deadline = time.monotonic() + 60
    while not stopped.wait(0.05):
        if (
            len(list(root.glob("blocked-train-*.json"))) == 2
            or time.monotonic() >= deadline
        ):
            os.kill(os.getpid(), signal.SIGINT)
            return


def _assert_training_workers_exited(root: Path) -> None:
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    workers = [json.loads(p.read_text()) for p in root.glob("blocked-train-*.json")]
    assert len(workers) == 2 and len({w["node"] for w in workers}) == 2

    @ray.remote(num_cpus=0)
    def is_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        refs = [
            is_alive.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    w["node"], soft=False
                )
            ).remote(w["pid"])
            for w in workers
        ]
        if not any(ray.get(refs, timeout=max(0, deadline - time.monotonic()))):
            return
        time.sleep(0.1)
    raise AssertionError(f"Cancelled training still has live workers: {workers}")


def _train(root: Path, ingestion: IngestionRequest, rows: int, *, case: str) -> None:
    from functools import partial

    from tributo.algorithms.builtin.xgboost import algorithm

    reject = case == "train-reject"
    algorithm._train_loop = partial(
        _counted_train_loop, root=str(root), case=case, expected_rows=rows
    )
    inputs = {"train": IngestionInputInvocation(request=ingestion)}
    request = ExecutionRequest(
        algorithm_request=AlgorithmRequest(
            algorithm="xgboost",
            operation=AlgorithmOperation.FIT,
            input_binding=InputBinding(
                name="train",
                resolver_id=INGESTION_RESOLVER_ID,
                reference="train",
                feature_names=("f0", "f1", "f2"),
                label_name="label",
            ),
            algorithm_config={
                "data": {"label_col": "label", "materialization": {}},
                "model": {
                    "objective": "multi:softprob",
                    "num_class": 3,
                    "eval_metric": "mlogloss",
                    "tree_method": "hist",
                    "seed": 7,
                    "nthread": 1,
                    "max_depth": 3,
                },
                "training": {"num_rounds": 3},
                "ray": {"storage_path": str(root / "checkpoints")},
                "output": {"bundle_uri": str(root / "bundle")},
            },
        ),
        profile=ExecutionProfile.CLUSTER,
        worker_count=2,
    )
    caller_thread = threading.get_ident()

    def prepared(counts, sizes):
        assert threading.get_ident() == caller_thread
        assert counts == {"train": rows} and sizes["train"] > 0
        assert not list(root.glob(f"fit-{case}-*.json"))
        (root / f"stats-{case}.json").write_text(
            json.dumps(
                {"rows": dict(counts), "bytes": dict(sizes), "time": time.time()}
            )
        )
        (root / "stage").write_text(f"{case}.consume")
        print("FILTERED_COUNT", dict(counts), "PREPARED_BYTES", dict(sizes), flush=True)
        if reject:
            raise RuntimeError("INJECTED_COUNT_REJECTION")

    stopped = threading.Event()
    interrupter = None
    if case == "train-cancel":
        interrupter = threading.Thread(
            target=_interrupt_blocked_training, args=(root, stopped), daemon=True
        )
        interrupter.start()
    try:
        result = build_algorithm_dispatcher().execute(
            request,
            InputExecutionContext(inputs, on_input_prepared=prepared),
            resolution_context=InputResolutionContext(values=inputs),
        )
    except KeyboardInterrupt:
        if case != "train-cancel":
            raise
        assert not (root / f"stats-{case}.json").exists()
        assert not list(root.glob(f"fit-{case}-*.json"))
        _assert_training_workers_exited(root)
        print("RESULT", json.dumps({"cancelled_before_report": True}), flush=True)
        return
    except RuntimeError as exc:
        if not reject or "INJECTED_COUNT_REJECTION" not in str(exc):
            raise
        assert not list(root.glob(f"fit-{case}-*.json"))
        print("RESULT", json.dumps({"callback_rejected": True}), flush=True)
        return
    finally:
        stopped.set()
        if interrupter is not None:
            interrupter.join()
    assert case != "train-cancel", "interrupted training returned a result"
    assert not reject, "rejected input reached training"
    assert result.execution.status == "succeeded"
    receipt = result.execution_receipt
    assert receipt is not None and receipt.input_complete
    assert len(receipt.workers) == 2
    assert len({worker.node_id for worker in receipt.workers}) == 2
    assert sum(worker.input_rows["train"] for worker in receipt.workers) == rows
    assert result.execution.metrics["prepared_input_rows"] == {"train": rows}
    (root / "model.json").write_text(json.dumps(dict(result.execution.outputs)))
    print("RESULT", json.dumps(dict(result.execution.metrics)), flush=True)


class TensorSumPredictor:
    def predict(self, inputs):
        values = inputs["values"]
        return {"sum": values.sum(axis=tuple(range(1, values.ndim)))}

    def close(self):
        pass


def _arrow_input(root: Path, case: str) -> None:
    import pandas as pd

    path = root / f"{case}.parquet"
    ids = np.arange(17, dtype=np.int64)
    if case == "native-tensor":
        values = np.arange(68, dtype=np.float32).reshape(17, 2, 2)
        table = pa.table(
            {
                "id": ids,
                "embedding": pa.FixedShapeTensorArray.from_numpy_ndarray(values),
            }
        )
        expected = values.sum(axis=(1, 2))
    else:
        values = ids.astype(np.float32)
        table = pa.Table.from_pandas(
            pd.DataFrame({"embedding": values}, index=pd.Index(ids, name="id")),
            preserve_index=True,
        )
        expected = values
        # Verify the metadata-preserving legacy reader, which is still supported.
        ray.data.DataContext.get_current().use_datasource_v2 = False
    pq.write_table(table, path)
    request = InferenceRequest(
        model=PredictorReference(
            factory="tests.integrations.jobs.worker_input_materialization_job:TensorSumPredictor"
        ),
        input=IngestionRequest(
            source=ParquetSourceConfig(path=str(path)), engine="ray"
        ),
        input_binding=InputBindingSpec(
            tensors=(
                TensorInputBinding(
                    tensor_name="values", columns=("embedding",), dtype="float32"
                ),
            ),
            passthrough_columns=("id",),
        ),
        output_binding=OutputBindingSpec(
            tensors=(
                TensorOutputBinding(tensor_name="sum", column="sum", semantic="score"),
            )
        ),
        result_sink=ParquetResultSinkRequest(uri=str(root / f"predictions-{case}")),
        execution=RayExecutionPolicy(
            concurrency=2, batch_size=4, materialization=InputMaterialization()
        ),
    )
    result = run_inference(request)
    assert result.status == "succeeded", result
    output = pads.dataset(root / f"predictions-{case}", format="parquet").to_table()
    order = np.argsort(output["id"].to_numpy())
    np.testing.assert_array_equal(output["id"].to_numpy()[order], ids)
    np.testing.assert_array_equal(output["sum"].to_numpy()[order], expected)
    assert result.input_rows == len(ids)
    print("RESULT", result.model_dump_json(), flush=True)


class _SlowPreparation:
    def __init__(self, iterator, root: Path, rank: int):
        self.iterator = iterator
        self.root = root
        self.rank = rank

    def iter_batches(self, **kwargs):
        for batch in self.iterator.iter_batches(**kwargs):
            yield batch
            if self.rank == 0:
                deadline = time.monotonic() + 30
                while not (self.root / "peer-input-written").exists():
                    assert time.monotonic() < deadline
                    time.sleep(0.05)
                raise RuntimeError("INJECTED_PREPARATION_FAILURE")
            # Simulate a split reader that will not return until its actor exits.
            while True:
                time.sleep(1)


@dataclass
class _ObservedFactory:
    factory_id: ClassVar[str] = "materialization-test"
    factory: Any
    root: str
    case: str

    def create(self) -> Any:
        root = Path(self.root)
        runtime = ray.get_runtime_context()
        paths = list(Path(os.environ["TMPDIR"]).glob("tributo-input-*/input.parquet"))
        if self.case.startswith("s3"):
            assert not paths
            prepared = None
        else:
            assert paths
            prepared = max(paths, key=lambda path: path.stat().st_mtime_ns)
        payload = {
            "node": str(runtime.get_node_id()),
            "host": os.uname().nodename,
            "pid": os.getpid(),
            "time": time.time(),
            "bytes": prepared.stat().st_size if prepared else None,
            "scratch": str(prepared) if prepared else None,
        }
        (root / f"owner-{self.case}-{runtime.get_node_id()}.json").write_text(
            json.dumps(payload)
        )
        if self.case in {"cancel", "kill-worker", "kill-driver"}:
            time.sleep(120)
        if self.case == "missing":
            assert prepared is not None
            prepared.unlink()
        kernel = self.factory.create()
        if self.case not in {"prediction-error", "s3-error"}:
            return kernel

        class FailingKernel:
            def predict(self, inputs):
                raise RuntimeError("INJECTED_PREDICT_FAILURE")

            def close(self):
                kernel.close()

        return FailingKernel()


def _infer(root: Path, case: str, ingestion: IngestionRequest, metadata: dict) -> None:
    model = json.loads((root / "model.json").read_text())
    request = InferenceRequest(
        model=BundleModelReference(
            uri=model["bundle_uri"],
            role="native",
            expected_manifest_sha256=model["manifest_sha256"],
        ),
        input=ingestion,
        input_binding=InputBindingSpec(
            tensors=(
                TensorInputBinding(
                    tensor_name="float_input",
                    columns=("f0", "f1", "f2"),
                    dtype="float32",
                ),
            ),
            passthrough_columns=("id",),
        ),
        output_binding=OutputBindingSpec(
            tensors=(
                TensorOutputBinding(
                    tensor_name="label", column="prediction", semantic="label"
                ),
                TensorOutputBinding(
                    tensor_name="probabilities",
                    column="probabilities",
                    semantic="probability",
                ),
            )
        ),
        result_sink=ParquetResultSinkRequest(uri=str(root / f"predictions-{case}")),
        execution=RayExecutionPolicy(
            batch_size=8192,
            concurrency=4 if case == "resources" else 2,
            num_cpus_per_actor=0.75 if case == "resources" else 1,
            materialization=InputMaterialization(
                path=(
                    "s3://experiment/inference-scratch" if case.startswith("s3") else ""
                )
            ),
        ),
    )

    class Provider:
        def prediction_factory(self, selection):
            factory = default_model_kernel_provider().prediction_factory(selection)
            return _ObservedFactory(factory, str(root), case)

    def prepared(rows: int, size_bytes: int) -> None:
        assert rows == metadata["expected_rows"] and size_bytes > 0
        assert not list(root.glob(f"owner-{case}-*.json"))
        (root / f"stats-{case}.json").write_text(
            json.dumps({"rows": rows, "size_bytes": size_bytes, "time": time.time()})
        )
        (root / "stage").write_text(f"{case}.consume")
        print("FILTERED_COUNT", rows, "PREPARED_BYTES", size_bytes, flush=True)

    from tributo.inference import materialization as materialization_module

    base_predictor = materialization_module._PreparedPredictor

    class FailingPreparation(base_predictor):
        def prepare(self, iterator, invocation, rank):
            wrapped = _SlowPreparation(iterator, root, rank)
            native_writer = pq.ParquetWriter

            class SignallingWriter(native_writer):
                def write_table(self, *args, **kwargs):
                    result = super().write_table(*args, **kwargs)
                    if rank == 1:
                        (root / "peer-input-written").write_text("ready")
                    return result

            with patch.object(pq, "ParquetWriter", SignallingWriter):
                return super().prepare(wrapped, invocation, rank)

    with patch.object(
        materialization_module,
        "_PreparedPredictor",
        FailingPreparation if case == "preparation-error" else base_predictor,
    ):

        class SchemaFirstSink:
            api_version = 1
            sink_id = "parquet-v1"

            def write(self, dataset, request, *, run_id, plan_digest):
                assert dataset.schema() is not None
                return (
                    default_result_sink_provider()
                    .create(request)
                    .write(dataset, request, run_id=run_id, plan_digest=plan_digest)
                )

        result = run_inference(
            request,
            executor=RayMapBatchesExecutor(
                kernel_provider=Provider(), on_input_prepared=prepared
            ),
            sink=SchemaFirstSink() if case in {"schema-replay", "s3-schema"} else None,
        )
    if case in {"resources", "preparation-error"}:
        assert result.status == "failed", result
        assert not (root / f"stats-{case}.json").exists()
        assert not list(root.glob(f"owner-{case}-*.json"))
        if case == "preparation-error":
            assert (root / "peer-input-written").exists()
        (root / f"result-{case}.json").write_text(result.model_dump_json(indent=2))
        print("RESULT", result.model_dump_json(), flush=True)
        return
    if case in {"prediction-error", "s3-error", "missing", "kill-worker"}:
        assert result.status == "failed", result
    else:
        assert result.status == "succeeded", result
        assert result.input_rows == metadata["expected_rows"]
        assert result.metrics["input_cleanup_failures"] == 0
        table = pads.dataset(root / f"predictions-{case}", format="parquet").to_table()
        ids = table["id"].to_numpy()
        probabilities = np.asarray(table["probabilities"].to_pylist())
        assert len(ids) == metadata["expected_rows"]
        assert len(np.unique(ids)) == len(ids)
        assert int(ids.sum()) == metadata["expected_id_sum"]
        assert bool(np.all(ids % 2 == 1))
        assert probabilities.shape == (len(ids), 3)
        assert bool(np.isfinite(probabilities).all())
        assert bool(np.allclose(probabilities.sum(axis=1), 1, atol=1e-5))
        np.testing.assert_array_equal(
            table["prediction"].to_numpy(), probabilities.argmax(axis=1)
        )
    owners = [
        json.loads(path.read_text()) for path in root.glob(f"owner-{case}-*.json")
    ]
    assert len(owners) == 2 and len({owner["node"] for owner in owners}) == 2
    (root / f"result-{case}.json").write_text(result.model_dump_json(indent=2))
    print("RESULT", result.model_dump_json(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--case",
        choices=[
            "train",
            "train-cancel",
            "train-reject",
            "native-tensor",
            "named-index",
            "resources",
            "preparation-error",
            "local",
            "s3",
            "s3-schema",
            "schema-replay",
            "s3-error",
            "prediction-error",
            "missing",
            "cancel",
            "kill-worker",
            "kill-driver",
        ],
        required=True,
    )
    args = parser.parse_args()
    ray.init(address="auto")
    metadata = json.loads((args.root / "dataset.json").read_text())
    (args.root / "stage").write_text(f"{args.case}.prepare")
    (args.root / f"driver-{args.case}.pid").write_text(str(os.getpid()))
    ingestion = _source(metadata)
    if args.case in {"native-tensor", "named-index"}:
        _arrow_input(args.root, args.case)
    elif args.case in {"train", "train-reject", "train-cancel"}:
        _train(
            args.root,
            ingestion,
            metadata["expected_rows"],
            case=args.case,
        )
    else:
        _infer(args.root, args.case, ingestion, metadata)
    if args.case not in {"kill-worker", "kill-driver", "cancel"}:
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        @ray.remote(num_cpus=0)
        def scratch():
            return list(Path(os.environ["TMPDIR"]).glob("tributo-input-*"))

        checks = [
            scratch.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node["NodeID"], soft=False
                )
            ).remote()
            for node in ray.nodes()
            if node["Alive"] and node["Resources"].get("CPU", 0) > 0
        ]
        assert all(not remaining for remaining in ray.get(checks))
    (args.root / f"case-{args.case}.json").write_text(
        json.dumps({"validated": True, "case": args.case})
    )


if __name__ == "__main__":
    main()
