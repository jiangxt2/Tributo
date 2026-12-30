"""Guard the SDK and Server call sites that consume portable Ray options."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Only names of call boundaries belong here. Never enumerate Ray parameter names.
_BUILDERS = {
    "native_options",
    "submission_options",
    "train_options",
    "task_options",
    "batch_options",
    "_worker_options",
    "tune_options",
}
_SINGLE_SOURCE = {
    "RunConfig",
    "ASHAScheduler",
    "BayesOptSearch",
    "BasicVariantGenerator",
    "ScalingConfig",
    "TorchConfig",
    "Tuner",
    "XGBoostConfig",
    "iter_batches",
    "iter_torch_batches",
    "map_batches",
    "options",
    "ray.init",
    "read_parquet",
    "submit_job",
    "write_parquet",
}
_TARGETS = (_SINGLE_SOURCE - {"iter_batches"}) | {
    "ActorPoolStrategy",
    "CheckpointConfig",
    "FailureConfig",
    "JobSubmissionClient",
    "LightGBMTrainer",
    "TorchTrainer",
    "TuneConfig",
    "XGBoostTrainer",
    "read_clickhouse",
    "read_csv",
    "read_doris",
    "read_iceberg",
    "read_sql",
    "serve.deployment",
    "serve.run",
    "ray.tune.report",
    "serve.start",
    "write_clickhouse",
    "write_csv",
    "write_datasink",
    "write_doris",
    "write_iceberg",
}
# Internal calls and constructor defaults finalized at a later boundary.
# Keep exceptions local to a single function and target.
_FIXED = {
    "_common/cpu_io.cpu_io_task": ["options"],
    "_common/serve_utils.delete_serve_app": ["ray.init"],
    "_common/serve_utils.get_serve_app_status": ["ray.init"],
    "algorithms/builtin/lightgbm/lightgbm.build_trainer": ["options"],
    "algorithms/builtin/xgboost/algorithm._recovery_run_options": [
        "CheckpointConfig",
        "FailureConfig",
    ],
    "algorithms/builtin/xgboost/algorithm.build_trainer": ["options"],
    "algorithms/builtin/xgboost/stages.fit": ["options"],
    "algorithms/builtin/xlearner/algorithm.fit": ["map_batches"],
    "algorithms/builtin/xlearner/algorithm.labelled": ["map_batches"],
    "algorithms/builtin/xlearner/metrics.evaluate_xlearner_dataset": [
        "ActorPoolStrategy",
        "map_batches",
    ],
    "cli.tune_run": ["FailureConfig", "RunConfig", "TuneConfig"],
    "data/ingestion.ray_worker_distribution_probe": ["options"],
    "explainability/batch_job.main": ["ray.init"],
    "explainability/job_runner.submit_explainability_job": ["JobSubmissionClient"],
    "inference/batch_job.main": ["ray.init"],
    "inference/job_runner._get_submission_client": ["JobSubmissionClient"],
    "integrations/algorithm_runtimes/collective.execute": ["FailureConfig"],
    "integrations/algorithm_runtimes/ray_train_torch.execute": ["FailureConfig"],
    "local.start": ["ray.init"],
    "platform_probe.probe": ["submit_job"],
    "ray_jobs._get_submission_client": ["JobSubmissionClient"],
    "runtime_providers.open_ray_client": ["ray.init"],
    "runtime_providers.provision": ["ray.init"],
    "serving_api.dispatch": ["submit_job"],
    "training/checkpoint.checkpoint_config": ["CheckpointConfig"],
    "training/features/fitted.apply_preprocessing": ["map_batches"],
    "training/features/fitted.fit_preprocessing": ["map_batches"],
    "training/features/ray_execution.prepare_ray_roles": ["map_batches"],
    "training/job_submitter._get_submission_client": ["JobSubmissionClient"],
    "training/training_tuning.tune_training_request": ["RunConfig", "TuneConfig"],
    "tributo_platform_worker/__main__._worker_algorithm_dependency": ["options"],
    "tributo_platform_worker/__main__.main": ["ray.init"],
    "tributo_platform_worker/online.main": [
        "JobSubmissionClient",
        "ray.init",
        "serve.start",
    ],
    "tributo_platform_worker/prediction.main": ["ray.init"],
    "tributo_platform_worker/prediction.write": ["write_datasink"],
    "tributo_platform_worker/training._tune": ["RunConfig", "ray.init"],
    "tributo_platform_worker/training.tuning_plan": ["TuneConfig"],
}


def _name(value: ast.expr) -> str:
    if isinstance(value, ast.Name):
        return value.id
    if isinstance(value, ast.Attribute):
        return _name(value.value) + "." + value.attr
    return ""


def _local_nodes(fn: ast.AST) -> list[ast.AST]:
    """Analyze each nested function separately, with its own assigned names."""
    nodes = [fn]
    for node in nodes:
        nodes.extend(
            child
            for child in ast.iter_child_nodes(node)
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
    return sorted(nodes, key=lambda node: getattr(node, "lineno", 0))


def _bypasses(path: str, source: str) -> list[str]:
    tree = ast.parse(source)
    module = (
        path.removeprefix("src/tributo/")
        .removeprefix("server/src/tributo_server/")
        .removesuffix(".py")
    )
    aliases = {}
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for item in n.names:
                if (
                    isinstance(n, ast.ImportFrom)
                    and n.module
                    and n.module.startswith("ray")
                ):
                    aliases[item.asname or item.name] = n.module + "." + item.name
                elif item.asname:
                    aliases[item.asname] = item.name
    failures = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        site = f"{module}.{fn.name}"
        resolved = {"self._client_options"} if site == "job._get_client" else set()
        bound = {}
        for call in _local_nodes(fn):
            if isinstance(call, ast.Assign):
                for key in call.targets:
                    if isinstance(key, ast.Subscript):
                        resolved.discard(_name(key.value))
                    elif isinstance(key, ast.Name):
                        resolved.discard(key.id)
                        bound.pop(key.id, None)
                        if isinstance(call.value, (ast.Attribute, ast.Name)):
                            bound[key.id] = _name(call.value)
                        if (
                            isinstance(call.value, ast.Call)
                            and _name(call.value.func) in _BUILDERS
                        ):
                            resolved.add(key.id)
                continue
            if not isinstance(call, ast.Call):
                continue
            if isinstance(call.func, ast.Attribute) and call.func.attr in {
                "update",
                "pop",
                "setdefault",
                "clear",
            }:
                resolved.discard(_name(call.func.value))
            target = _name(call.func)
            if target == "partial" and call.args:
                target = _name(call.args[0])
            target = bound.get(target, target)
            target = ".".join(aliases.get(k, k) for k in target.split("."))
            if target.startswith("ray.serve."):
                target = target.removeprefix("ray.")
            leaf = target.split(".")[-1]
            if target == "pyarrow.csv.read_csv":
                continue
            if module == "training/tune_config" and leaf == "constructor":
                target = "ASHAScheduler"
            elif module == "data/bindings/_file" and leaf == "reader":
                target = "read_parquet"
            elif module == "data/writing/native_bindings" and leaf == "writer":
                target = "write_parquet"
            elif leaf in _TARGETS or (
                leaf == "iter_batches"
                and module == "algorithms/builtin/xgboost/algorithm"
            ):
                target = leaf
            elif target not in _TARGETS and not target.startswith(
                ("ray.data.read_", "ray.data.write_")
            ):
                continue

            location = f"{path}:{fn.name}:{target}"
            if target in _FIXED.get(site, ()):
                if any(
                    isinstance(child, ast.Attribute) and child.attr == "ray_options"
                    for keyword in call.keywords
                    for child in ast.walk(keyword.value)
                ):
                    failures.append(f"{location} bypasses option resolution")
                continue
            if (
                target in _SINGLE_SOURCE
                and len(call.keywords) != 1
                and not (
                    target == "map_batches" and module == "data/transform_compiler"
                )
            ):
                failures.append(f"{location} mixes option sources")
                continue
            if not any(
                k.arg is None
                and (
                    isinstance(k.value, ast.Call)
                    and _name(k.value.func) in _BUILDERS
                    or _name(k.value) in resolved
                )
                for k in call.keywords
            ):
                failures.append(location)
    return failures


def test_ray_option_routing() -> None:
    failures = []
    for directory in ("src/tributo", "server/src/tributo_server"):
        for file in sorted((ROOT / directory).rglob("*.py")):
            failures.extend(
                _bypasses(file.relative_to(ROOT).as_posix(), file.read_text())
            )
    assert not failures, failures


@pytest.mark.parametrize(
    "call",
    [
        "r.data.read_parquet(path, **raw)",
        "r.data.read_future(path, future=True)",
        "partial(ScalingConfig,num_workers=4)",
        "task.options(num_cpus=2)",
        "ds.map_batches(fn, concurrency=4)",
        "TorchConfig(backend='gloo')",
        "TuneConfig(num_samples=1)",
        "ASHAScheduler(grace_period=1)",
        "BayesOptSearch(random_state=7)",
        "r.tune.report(metrics, **raw)",
        "shard.iter_torch_batches(batch_size=8)",
    ],
)
def test_unclassified_call_fails(call: str) -> None:
    assert _bypasses("example", f"import ray as r\ndef read():\n    return {call}")


def test_unknown_leaf_is_not_a_new_route() -> None:
    assert not _bypasses(
        "example",
        "def read():\n    return ray.data.read_parquet(path, **native_options('read', opts))",
    )


def test_mutating_merged_options_is_a_bypass() -> None:
    source = """def read():
    params = native_options("read", opts)
    params["future"] = False
    return ray.data.read_parquet(path, **params)
"""
    assert _bypasses("example", source)


def test_tune_seed_cannot_expand_user_options_directly() -> None:
    path = "src/tributo/cli.py"
    assert not _bypasses(path, "def tune_run(): return TuneConfig(num_samples=1)")
    assert _bypasses(
        path,
        "def tune_run(): return TuneConfig(**request.ray_options['tune']['tune_config'])",
    )
