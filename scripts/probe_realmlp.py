"""Compare fitted CPU RealMLP, its tensor path and ONNX independently of Bundle I/O.

Run from the repository root with python -m scripts.probe_realmlp in the
PyTabKit probe environment. Only synthetic data and job-local state are used.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import ray

from tributo.algorithms.api import JoblibEstimatorPolicy
from tributo.algorithms.builtin.classical.models import SklearnModel
from tributo.algorithms.builtin.classical.random_forest import PickleCodec
from tributo.integrations.algorithm_runtimes.decomposition import codec_payload
from tributo.integrations.algorithm_runtimes.joblib_estimator import _MAX_MODEL_BYTES

TASKS = {"binary": 2, "multiclass": 3, "regression": 0}
HOLDOUT = 37
RTOL = 1e-5
ATOL = 1e-6


def _holdout_order() -> np.ndarray:
    return np.random.default_rng(7).permutation(HOLDOUT)


def _predict(estimator: Any, x: np.ndarray) -> dict[str, np.ndarray]:
    result = {"prediction": np.asarray(estimator.predict(x)).reshape(-1)}
    if hasattr(estimator, "classes_"):
        probabilities = estimator.predict_proba(x)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
        for i, label in enumerate(estimator.classes_):
            result[f"class_{label}"] = probabilities[:, i]
    return result


def _decode(values: np.ndarray, labels: list[int]) -> dict[str, np.ndarray]:
    if values.ndim != 2 or values.shape[1] != (len(labels) or 1):
        raise ValueError(f"Unexpected output shape {values.shape}")
    if not labels:
        return {"prediction": values[:, 0]}
    return {
        "prediction": np.asarray(labels)[values.argmax(axis=1)],
        **{f"class_{label}": values[:, i] for i, label in enumerate(labels)},
    }


def _export(
    estimator: Any, x: np.ndarray
) -> tuple[bytes, list[int], str, dict[str, np.ndarray], Any]:
    import onnx
    import torch

    from tributo.exporting.models import (
        ExportContext,
        ExportSource,
        ExportTarget,
        PlannedTarget,
    )
    from tributo.integrations.exporters.torch_onnx import TorchONNXExporter

    labels = estimator.classes_.tolist() if hasattr(estimator, "classes_") else []
    fitted = estimator.alg_interface_.model

    class NumericRealMLP(torch.nn.Module):
        """PyTabKit 1.8.0, one split, no refit, continuous float32 inputs."""

        def __init__(self) -> None:
            super().__init__()
            self.static = fitted.creator.static_model
            self.network = fitted.model

        def forward(self, features: torch.Tensor) -> torch.Tensor:
            # Match get_predict_dataloader before adding the split dimension.
            inputs = self.static(
                {
                    "x_cont": features,
                    "x_cat": features[:, :0].long(),
                }
            )
            split = {key: value.unsqueeze(0) for key, value in inputs.items()}
            scores = self.network(split)["x_cont"]
            if labels:
                scores = torch.softmax(scores, dim=-1)
            return scores.mean(dim=0)

    module = NumericRealMLP().eval()
    raw = torch.from_numpy(x)
    with torch.no_grad():
        eager = _decode(module(raw).numpy(), labels)
    exporter = TorchONNXExporter()
    with TemporaryDirectory(prefix="realmlp-") as tmp:
        folder = Path(tmp)
        draft = exporter.export(
            ExportContext(execution_id="probe", node_id="realmlp", artifact_dir=folder),
            ExportSource(
                source_kind="torch_module",
                model_object=module,
                model_config_data={"classes": labels},
                sample_inputs={"input": raw[:4]},
            ),
            {},
            PlannedTarget(
                target=ExportTarget(name="realmlp", format="onnx"),
                exporter_id=exporter.exporter_id,
            ),
        )
        graph = (folder / draft.entrypoint).read_bytes()
        onnx.checker.check_model(graph)
        saved = json.loads((folder / "model_config.json").read_text())["classes"]
        if saved != labels or draft.variant not in ("dynamo", "legacy"):
            raise AssertionError("Unexpected class mapping or ONNX exporter variant")
        return graph, saved, draft.variant, eager, module


def _session(graph: bytes, *, disable_optimizations: bool = False) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    if disable_optimizations:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(
        graph, sess_options=options, providers=["CPUExecutionProvider"]
    )


def regression_atol(module: Any) -> float:
    """Use the fitted target scale, never the evaluation predictions."""
    from pytabkit.models.nn_models.nn import NormalizeOutputLayer

    (normalizer,) = (
        layer for layer in module.modules() if isinstance(layer, NormalizeOutputLayer)
    )
    sigma = float(normalizer.std.detach().item())
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Expected a nonconstant fitted regression target")
    return 32 * float(np.finfo(np.float32).eps) * sigma


def regression_scale_probe(scale: float, offset: float, seed: int) -> dict[str, Any]:
    """Compare fixed and scale-dependent tolerances on a single CPU fit."""
    import torch
    from pytabkit import RealMLP_TD_Regressor
    from pytabkit.models.nn_models.nn import NormalizeOutputLayer

    x = np.random.default_rng(seed).standard_normal((512 + 2048, 8), dtype=np.float32)
    train, holdout = x[:512], x[512:]
    y = scale * (offset + 3.0 * (train[:, 0] + 0.5 * train[:, 1]))
    estimator = RealMLP_TD_Regressor(
        device="cpu",
        random_state=seed,
        n_epochs=2,
        n_cv=1,
        n_repeats=1,
        n_refit=0,
        n_threads=1,
    )
    estimator.fit(train, y)
    expected = _predict(estimator, holdout)
    graph, _, variant, eager, module = _export(estimator, holdout)
    _compare(expected, eager)
    (normalizer,) = (
        layer for layer in module.modules() if isinstance(layer, NormalizeOutputLayer)
    )
    sigma = float(normalizer.std.detach().item())
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Expected a nonconstant fitted regression target")

    session = _session(graph)
    actual = np.concatenate(
        [
            _decode(session.run(None, {"input": holdout[start : start + 128]})[0], [])[
                "prediction"
            ]
            for start in range(0, len(holdout), 128)
        ]
    )
    reference = expected["prediction"].astype(np.float64)
    if actual.shape != reference.shape or not np.isfinite(actual).all():
        raise AssertionError("Invalid ONNX regression output")
    delta = np.abs(actual - reference)
    near = np.abs(reference) <= 0.05 * sigma
    # Evaluate a fixed float32 error budget in normalized target units.
    candidate_atol = regression_atol(module)
    fixed = ~np.isclose(actual, reference, rtol=RTOL, atol=ATOL)
    candidate = ~np.isclose(actual, reference, rtol=RTOL, atol=candidate_atol)

    def count_rejections(shift: float, gain: float) -> int:
        # Inject an incorrect inverse transform before the original clamp.
        def wrong_inverse(
            layer: Any, args: tuple[Any, ...], result: dict[str, Any]
        ) -> dict[str, Any]:
            z = args[0]["x_cont"]
            return {**result, "x_cont": (gain * z + shift) * layer.std + layer.mean}

        handle = normalizer.register_forward_hook(wrong_inverse)
        try:
            with torch.no_grad():
                wrong = module(torch.from_numpy(holdout)).numpy()[:, 0]
        finally:
            handle.remove()
        if wrong.shape != reference.shape or not np.isfinite(wrong).all():
            raise AssertionError("Invalid negative control")
        return int(
            np.count_nonzero(
                ~np.isclose(wrong, reference, rtol=RTOL, atol=candidate_atol)
            )
        )

    return {
        "scale": scale,
        "offset": offset,
        "seed": seed,
        "variant": variant,
        "rows": len(reference),
        "sigma": sigma,
        "candidate_atol": candidate_atol,
        "near_zero": int(near.sum()),
        "min_abs_over_sigma": float(np.abs(reference).min() / sigma),
        "max_abs": float(delta.max()),
        "max_over_sigma": float(delta.max() / sigma),
        "p99_over_sigma": float(np.quantile(delta / sigma, 0.99)),
        "fixed_failures": int(fixed.sum()),
        "fixed_near_failures": int(fixed[near].sum()),
        "candidate_failures": int(candidate.sum()),
        "candidate_near_failures": int(candidate[near].sum()),
        "wrong_mean_rejected": count_rejections(0.001, 1.0),
        "wrong_gain_rejected": count_rejections(0.0, 1.001),
    }


def _regression_outputs(
    estimator: Any, module: Any, graph: bytes, x: np.ndarray
) -> dict[str, np.ndarray]:
    """Replay the same shuffled holdout with only batch size and ORT settings varied."""
    import torch

    sessions = {
        "default": _session(graph),
        "disabled": _session(graph, disable_optimizations=True),
    }
    order = _holdout_order()
    outputs = {}
    for size in (HOLDOUT, 16):
        for start in range(0, HOLDOUT, size):
            ids = order[start : start + size]
            batch = x[ids]
            values = {"official": _predict(estimator, batch)["prediction"]}
            with torch.no_grad():
                values["torch"] = module(torch.from_numpy(batch)).numpy()[:, 0]
            for name, session in sessions.items():
                (scores,) = session.run(None, {"input": batch})
                values[name] = scores[:, 0]
            for name, array in values.items():
                if array.shape != ids.shape or not np.isfinite(array).all():
                    raise AssertionError(f"Invalid {name} regression output")
                key = f"{name}_{size}"
                if key not in outputs:
                    outputs[key] = np.empty(HOLDOUT, dtype=np.float64)
                outputs[key][ids] = array
    return outputs


def _trace_layers(
    module: Any, x: np.ndarray, reference: np.ndarray, outputs: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Expose fitted sequential boundaries without modifying the graph under test."""
    import torch
    from pytabkit.models.nn_models.base import SequentialLayer

    from tributo.integrations.exporters.torch_onnx import TorchONNXExporter

    def flatten(layer: Any) -> list[Any]:
        if isinstance(layer, SequentialLayer):
            return [part for child in layer.tfms for part in flatten(child)]
        return [layer]

    class Trace(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.static = torch.nn.ModuleList(flatten(module.static))
            self.network = torch.nn.ModuleList(flatten(module.network))

        def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, ...]:
            state = {"x_cont": features, "x_cat": features[:, :0].long()}
            checkpoints = []
            for layer in self.static:
                state = layer(state)
                checkpoints.append(state["x_cont"].clone())
            state = {k: v.unsqueeze(0) for k, v in state.items()}
            for layer in self.network:
                state = layer(state)
                checkpoints.append(state["x_cont"].squeeze(0).clone())
            return tuple(checkpoints)

    trace = Trace().eval()
    layers = [*trace.static, *trace.network]
    names = [
        f"{group}_{i}_{type(layer).__name__}"
        for group, parts in (("static", trace.static), ("network", trace.network))
        for i, layer in enumerate(parts)
    ]
    order = _holdout_order()
    batch = x[order]
    raw = torch.from_numpy(batch)
    with torch.no_grad():
        expected = [v.numpy() for v in trace(raw)]
        np.testing.assert_array_equal(expected[-1], module(raw).numpy())
    with TemporaryDirectory(prefix="realmlp-layers-") as tmp:
        path = TorchONNXExporter._legacy_export(
            trace, (raw[:4],), ["input"], names, 18, Path(tmp), False, use_dynamo=True
        )
        graph = path.read_bytes()

    baseline = outputs[f"default_{HOLDOUT}"]
    focus = int(
        np.argmax(np.abs(baseline - reference) / (ATOL + RTOL * np.abs(reference)))
    )
    pos = int(np.flatnonzero(order == focus)[0])
    report: dict[str, Any] = {"row_id": focus}
    for mode in ("default", "disabled"):
        session = _session(graph, disable_optimizations=mode == "disabled")
        actual = session.run(None, {"input": batch})
        rows = []
        for i, (name, left, right) in enumerate(
            zip(names, expected, actual, strict=True)
        ):
            if left.shape != right.shape or left.shape[0] != HOLDOUT:
                raise AssertionError(f"Unexpected checkpoint dimensions at {name}")
            diff = np.abs(left - right)
            if not np.isfinite(diff).all():
                raise AssertionError(f"Non-finite checkpoint at {name}")
            row: dict[str, Any] = {
                "layer": name,
                "max_abs": float(diff.max()),
                "row_abs": float(diff[pos].max()),
                "row_over_limit": int(
                    np.count_nonzero(diff[pos] > ATOL + RTOL * np.abs(left[pos]))
                ),
            }
            if left[pos].size == 1:
                row.update(
                    torch_value=float(left[pos].item()),
                    ort_value=float(right[pos].item()),
                )
            if i and type(layers[i]).__name__ in ("NormalizeOutputLayer", "ClampLayer"):
                # Replay the fitted operation with the ONNX input to isolate inherited error.
                with torch.no_grad():
                    replay = layers[i](
                        {"x_cont": torch.from_numpy(actual[i - 1]).unsqueeze(0)}
                    )
                row["same_input_abs"] = float(
                    np.abs(replay["x_cont"].numpy()[0, pos] - right[pos]).max()
                )
            rows.append(row)
        original = outputs[f"{mode}_{HOLDOUT}"][order]
        drift = np.abs(actual[-1][:, 0] - original)
        report[mode] = {
            "trace_drift": float(drift.max()),
            "row_drift": float(drift[pos]),
            "layers": rows,
        }
    return report


def _log_regression(
    outputs: dict[str, np.ndarray], reference: np.ndarray, actor: np.ndarray
) -> None:
    """Emit evidence before the original numerical assertion can interrupt pytest."""
    outputs = {**outputs, "actor": actor}
    worst = int(
        np.argmax(np.abs(actor - reference) / (ATOL + RTOL * np.abs(reference)))
    )

    def delta(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
        return {
            "max_abs": float(np.max(np.abs(left - right))),
            "failed_rows": np.flatnonzero(
                ~np.isclose(left, right, rtol=RTOL, atol=ATOL)
            ).tolist(),
        }

    diagnostics = {
        "worst_row": worst,
        "reference": float(reference[worst]),
        "values": {k: float(v[worst]) for k, v in outputs.items()},
        "vs_reference": {k: delta(v, reference) for k, v in outputs.items()},
        "batch_effect": {
            name: delta(outputs[f"{name}_16"], outputs[f"{name}_{HOLDOUT}"])
            for name in ("official", "torch", "default", "disabled")
        },
        "optimization_effect": {
            size: delta(outputs[f"default_{size}"], outputs[f"disabled_{size}"])
            for size in (HOLDOUT, 16)
        },
        "actor_vs_worker": delta(actor, outputs["default_16"]),
    }
    print(
        json.dumps({"regression_diagnostics": diagnostics}, sort_keys=True), flush=True
    )


def _fit(
    task: str, rows: int, width: int
) -> tuple[dict[str, Any], bytes, bytes, np.ndarray, dict[str, np.ndarray]]:
    from pytabkit import RealMLP_TD_Classifier, RealMLP_TD_Regressor

    classes = TASKS[task]
    rng = np.random.default_rng(42)
    x = rng.standard_normal((rows + HOLDOUT, width), dtype=np.float32)
    signal = x[:rows, 0] + 0.5 * x[:rows, 1]
    y = 7.0 + 3.0 * signal
    if classes:
        # Non-contiguous labels expose confusion between class IDs and indices.
        ranks = signal.argsort().argsort()
        y = 10 + 2 * (ranks * classes // rows)
    train, holdout = x[:rows], x[rows:]
    factory = RealMLP_TD_Classifier if classes else RealMLP_TD_Regressor
    estimator = factory(
        device="cpu", random_state=42, n_epochs=2, n_cv=1, n_repeats=1, n_refit=0
    )
    policy = JoblibEstimatorPolicy(n_jobs_parameter="n_threads")
    estimator.set_params(**{policy.n_jobs_parameter: 1})
    start = time.monotonic()
    estimator.fit(train, y)
    elapsed = time.monotonic() - start
    model = SklearnModel(
        estimator,
        tuple(f"x{i}" for i in range(width)),
        "classification" if classes else "regression",
    )
    payload, _ = codec_payload(PickleCodec(), model, max_bytes=_MAX_MODEL_BYTES)
    expected = _predict(estimator, holdout)
    graph, labels, variant, eager, module = _export(estimator, holdout)
    eager_errors = _compare(expected, eager)
    diagnostics = (
        _regression_outputs(estimator, module, graph, holdout)
        if task == "regression"
        else None
    )
    layers = (
        _trace_layers(module, holdout, expected["prediction"], diagnostics)
        if diagnostics is not None
        else None
    )

    return (
        {
            "task": task,
            "rows": rows,
            "width": width,
            "fit_pid": os.getpid(),
            "threads": estimator.n_threads_,
            "input_bytes": train.nbytes + y.nbytes,
            "codec_bytes": len(payload),
            "ray_pickle_bytes": len(ray.cloudpickle.dumps(model)),
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
            "fit_seconds": round(elapsed, 3),
            "labels": labels,
            "variant": variant,
            "onnx_bytes": len(graph),
            "eager_errors": eager_errors,
            "onnx_atol": regression_atol(module) if task == "regression" else ATOL,
            "diagnostics": diagnostics,
            "layer_diagnostics": layers,
        },
        payload,
        graph,
        holdout,
        expected,
    )


class _Predictor:
    def __init__(self, payload: bytes, graph: bytes, labels: list[int]) -> None:
        self.session = _session(graph)
        self.labels = labels
        # Only the bytes produced by this job's fit task may enter this probe.
        model = PickleCodec().loads(payload)
        if not isinstance(model, SklearnModel):
            raise TypeError("Unexpected estimator container")
        self.estimator = model.estimator

    def __call__(self, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        ids = batch["row_id"]
        (values,) = self.session.run(None, {"input": batch["features"]})
        predictions = _decode(values, self.labels)
        return {
            "row_id": ids,
            "pid": np.full(len(ids), os.getpid()),
            "batch_size": np.full(len(ids), len(ids)),
            **{f"onnx_{k}": v for k, v in predictions.items()},
            **_predict(self.estimator, batch["features"]),
        }


def _compare(
    expected: dict[str, np.ndarray],
    actual: dict[str, np.ndarray],
    *,
    atol: float = ATOL,
) -> dict[str, float]:
    if actual.keys() != expected.keys():
        raise AssertionError("Output columns changed")
    errors = {}
    for key, reference in expected.items():
        values = actual[key]
        if not np.isfinite(reference).all() or not np.isfinite(values).all():
            raise AssertionError(f"Non-finite {key}")
        if len(expected) > 1 and key == "prediction":
            np.testing.assert_array_equal(values, reference)
        else:
            np.testing.assert_allclose(values, reference, rtol=RTOL, atol=atol)
        errors[key] = float(np.max(np.abs(values - reference)))
    return errors


def probe(task: str, rows: int = 512, width: int = 8) -> dict[str, Any]:
    """Fit once on one Ray worker and check a separate Ray Data actor."""
    import ray.data

    fit = ray.remote(num_cpus=1, max_calls=1, max_retries=0)(_fit)
    report, payload, graph, x, expected = ray.get(fit.remote(task, rows, width))
    ids = _holdout_order()
    data = ray.data.from_items(
        [{"row_id": int(i), "features": x[i]} for i in ids], override_num_blocks=1
    )
    output = data.map_batches(
        _Predictor,
        fn_constructor_args=(payload, graph, report["labels"]),
        batch_size=16,
        batch_format="numpy",
        compute=ray.data.ActorPoolStrategy(size=1),
        num_cpus=1,
    ).take_all()
    output.sort(key=lambda row: row["row_id"])
    np.testing.assert_array_equal([r["row_id"] for r in output], np.arange(HOLDOUT))
    actor_pids = {int(r["pid"]) for r in output}
    if len(actor_pids) != 1 or report["fit_pid"] in actor_pids:
        raise AssertionError("Expected one independent inference actor")

    def columns(prefix: str) -> dict[str, np.ndarray]:
        return {key: np.asarray([r[prefix + key] for r in output]) for key in expected}

    onnx = columns("onnx_")
    diagnostics = report.pop("diagnostics")
    if diagnostics is not None:
        print(
            json.dumps({"layer_diagnostics": report["layer_diagnostics"]}), flush=True
        )
        _log_regression(diagnostics, expected["prediction"], onnx["prediction"])

    return dict(
        report,
        actor_pid=actor_pids.pop(),
        predicted=len(output),
        batch_sizes=sorted({int(r["batch_size"]) for r in output}),
        errors=_compare(expected, columns("")),
        onnx_errors=_compare(expected, onnx, atol=report["onnx_atol"]),
    )


if __name__ == "__main__":
    ray.init(address="local", num_cpus=2, include_dashboard=False)
    try:
        for name in TASKS:
            print(json.dumps(probe(name), sort_keys=True), flush=True)
    finally:
        ray.shutdown()
