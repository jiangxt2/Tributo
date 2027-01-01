# Train models on Ray

A training run reads bounded tabular data, fits the selected algorithm, and
publishes a Bundle. Use the `local` profile to let Tributo own the Ray runtime
on one machine. Use the `cluster` profile inside an existing Ray runtime
submitted through Ray Jobs or KubeRay.

Tributo configures Ray Train automatically for its training algorithms on both
profiles.

In execution JSON, use `inputs` to bind distinct datasets by role. XGBoost uses
`train` and optionally `validation`. Tabular Torch uses `train` and optional
`val` and `test` roles. Existing single-input configurations use `input`
for the training dataset. To consume the winning parameters of an independent
search, pass `--best-params` to `tributo algo run`.
See [Tune hyperparameters](tuning.md#run-and-export-a-search-from-the-cli).

## Configure native Ray calls

Put `ray_options` beside `worker_count` in the algorithm execution JSON.
The SDK and `tributo algo run --config` use the same scopes. For an XGBoost
training job with tuning enabled, the following fragment selects a worker
placement strategy and sets the number of batches to load in advance.

```json
{
  "ray_options": {
    "train": {
      "scaling_config": {"placement_strategy": "PACK"},
      "iter_batches": {"prefetch_batches": 2}
    },
    "tune": {"tune_config": {"reuse_actors": false}}
  }
}
```

Use `train.run_config` for Train settings and `tune.run_config` for the
search controller. The controller options are removed before trial and
final training. Configure only the scopes used by the selected runtime.
Worker count and resources must agree with the execution request.
For task-based algorithms, address a role such as `tasks.compute` or
`tasks.merge` for iterative optimization. Use `init` only when Tributo
initializes Ray. For a Ray Jobs target, `jobs.client` and `jobs.submit_job`
are consumed by the submitting CLI. They do not become model parameters.

For example, pass
`--ray-options '{"jobs":{"client":{"verify":true},"submit_job":{"entrypoint_num_cpus":1}}}'`
to `tributo submit`, `infer` or `explain` with a Ray Jobs endpoint.
The SDK accepts the same object as `ray_options` on `submit_ray_job`,
`submit_training_job` and `submit_explainability_job`. Existing flat
submission settings still work on these three functions. Status, logs
and stop commands accept only `jobs.client`.

For `x_learner`, set `ray_options.x_learner.pseudo.batch_size` to control
batch size for pseudo labels in each fold and in final training. The
other batch roles are `validate`, `label`, `score`, `tie_breaker` and
`scan`. Use `filter`, `fold_filter`, `random_shuffle`, `sort` and
`actor_pool` for the corresponding Ray Data calls. Tributo controls the
group conditions, shuffle seeds and sort order. The final scan uses one
actor in order with retries disabled.

Set `ray_options` on the preprocessing specification to configure the
surrounding Ray Data operations. For example,
`{"map_batches": {"batch_size": 256}}` controls the transformation batch
size. Ray preprocessing steps keep their constructor `args` and `kwargs`.
Use `layout` for the output width check and `bind` for vector expansion.
For fitted tabular features, use `fit_map_batches`, `groupby` and `aggregate`
during fitting. Only `map_batches` options follow the fitted state into
replay. Tributo controls the functions, batch format and grouping keys.

See [native data options](../data/index.md#pass-native-ray-data-options)
for the options on each input source.

## Train RealMLP

Install the `realmlp` extra on the driver and workers. This CPU baseline
uses the PyTabKit 1.8.0 classifier or regressor, including its fitted
preprocessing and internal validation split. Use one worker, one unweighted
`train` input, and keep the evaluation rows in a separate dataset. For
comparisons, preserve the train/evaluation split, input order and seed.

Save this example as `train.json`. Replace the paths with absolute paths
accessible to Ray. The example uses two epochs for a quick run. The default
is 256, the allowed range is 1 to 256, and the default seed is 42.

```json
{
  "algorithm": "realmlp",
  "profile": "local",
  "worker_count": 1,
  "input": {
    "ingestion": {"engine": "ray", "source": {"type": "parquet", "path": "/data/train.parquet"}},
    "features": ["usage", "tenure"],
    "label": "target"
  },
  "algorithm_config": {
    "task": "classification",
    "seed": 42,
    "n_epochs": 2,
    "output": {"bundle_uri": "/data/realmlp-models"}
  }
}
```

Run `tributo algo run --master local --config train.json` or submit the
same configuration from Python. Use a fresh output location for each run.

```python
from pathlib import Path

from tributo.algorithms import build_algorithm_dispatcher
from tributo.config import AlgorithmExecutionConfig
from tributo.integrations.algorithm_inputs.execution_config import algorithm_execution_inputs

config = AlgorithmExecutionConfig.model_validate_json(Path("train.json").read_text())
request, inputs, context = algorithm_execution_inputs(config)
run = build_algorithm_dispatcher().execute(request, inputs, resolution_context=context)
print(run.execution.outputs["bundle_uri"], run.execution.outputs["manifest_sha256"])
```

The input must have 32 to 10,000 rows and 1 to 64 ordered numeric features
that remain finite as float32. Classification requires 2 to 64 distinct
integer labels representable as int64. For a single nonconstant numeric
target, set `task` to `regression`. The largest dense float32 feature array
plus int64 labels occupies 2,640,000 bytes. Budget additional memory for
Ray batches, Python objects, training and export. The estimator runtime
rejects encoded model state larger than 64 MiB before publication.
Use a smaller training set or fewer columns if the input exceeds a limit.

Use the returned manifest URI and digest for
[offline predictions](inference.md#realmlp-predictions).
For the CPU float32 export checks, compare labels exactly and probabilities
with relative tolerance 1e-5 and absolute tolerance 1e-6. For regression
use the same relative tolerance and an absolute tolerance of 32 times
float32 machine epsilon times the fitted target standard deviation.
These comparisons use the same fitted estimator before and after export.

## Limit iterative training rounds

Set `algorithm_config.max_iter` to a positive integer in the execution JSON
used by the SDK or `tributo algo run`. Linear and logistic regression default
to 200 rounds. K-Means defaults to 100. For example, add `"max_iter": 300`
to the existing `algorithm_config` to allow up to 300 rounds.

K-Means stores the limit as a signed 64-bit integer in checkpoints.
Training can stop earlier on convergence. When resuming, completed rounds
count toward the limit. Choose a limit greater than the number already completed.
K-Means now honors values above 100, so existing jobs requesting more rounds
may run longer. Set the limit to 100 to retain the previous ceiling.

## Tune hyperparameters during training

Add the optional `tuning` object to the same execution JSON used by
`tributo algo run`. For example, an XGBoost classifier with separate
`inputs.train` and `inputs.validation` bindings can minimize validation log
loss across two values of `model.max_depth`.

```json
{
  "enabled": true,
  "search_space": {
    "model.max_depth": {"type": "grid_search", "values": [3, 5]}
  },
  "metric": "validation-logloss",
  "mode": "min",
  "max_concurrent_trials": 1
}
```

Both training modes accept the original single `input` or named `inputs`
containing a `train` binding. Set `enabled` to `false` or omit `tuning` for
ordinary training. The SDK accepts the same settings through
`ExecutionRequest.tuning` with `tributo.training.TrainingTuningConfig`.

Use the same SDK call, CLI command, and Bundle loading procedure with either
mode. The optional `tuning` result contains the selected parameters, objective
name and value, direction, and trial ID when available. The usual metrics and
Bundle reference come from formal training. If tuning fails or every trial is
ineligible, the request fails before formal training.

Automatic tuning uses the Ray Tune default search and FIFO scheduling. Each
trial fits the model without publishing a Bundle. The winning parameters lead
to one additional fit and the usual Bundle publication. Two grid values with
the default sample count therefore plan two trial fits and one formal fit.
Use `num_samples`, `max_concurrent_trials`, and `time_budget_s` to manage the
search budget. Concurrency limits peak trial allocation and the time budget
applies to the search phase. Local Ray needs a CPU for the Tune driver in
addition to the training workers. Automatic tuning with XGBoost or Torch runs
one trial at a time so Ray Train can reserve the workers. Run `tributo tune run` for standalone
experiments that end after parameter selection. LightGBM does not support the
automatic tuning stage in `algo run`.

## Keep storage I/O on CPU nodes

For a Ray cluster with a separate storage-accessible CPU pool, set the
optional `cpu_io` field on the algorithm execution JSON. For example,
`"cpu_io": {"label_selector": {"pool": "cpu"}}` routes Tributo's external
input, checkpoint, and Bundle operations to nodes with the matching Ray
label. Workers exchange data and checkpoint files through Ray. Training
resources, retries, and checkpoint frequency follow the existing settings.
Ray Train starts its Controller on the CPU pool so it can initialize experiment
storage even when the Tributo driver is on a node without storage access.

Give the CPU pool access to the storage endpoints and use network policy
to isolate compute nodes. The selector controls task placement. The network
policy controls connectivity. Leave `cpu_io` out to use the default execution
path.

## Configure Ray Data preprocessing

Set the optional `preprocessing` field on the algorithm execution JSON. The
example retains `age` and supplies `spend_scaled` to the model after filling
missing values in `spend` and scaling it with training statistics.

```json
{
  "kind": "ray_data",
  "steps": [
    {"name": "SimpleImputer", "kwargs": {"columns": ["spend"], "strategy": "mean"}},
    {"name": "MinMaxScaler", "kwargs": {"columns": ["spend"], "output_columns": ["spend_scaled"]}}
  ],
  "output_columns": ["age", "spend_scaled"]
}
```

Put the raw columns in `input.features`. Step names come from the installed
Ray Data public preprocessor exports. Use `args` and `kwargs` for Ray's
constructor arguments. Steps run in order. Specify `output_columns` when
steps create or rename columns. A fixed-length vector column expands into
ordered `<column>__<index>` model columns. The model still determines which
input dtypes and shapes it can consume.

Use `label_steps` for a separate Ray pipeline over the training label. If a
step creates a separate transformed label column, set `label_output_column`
to that name. Prediction requests contain features only. X-Learner fits its
preprocessing on each fold's training rows and uses the final fit for its
published Bundle.

For Ray constructors that take Python objects, create a native preprocessor
and call `RayPreprocessorState.capture(instance)`. Pass that state in
`InputExecutionContext.values` and set `preprocessing.reference` to its
key and `reference_sha256` to its `digest`. The dispatcher creates a
fresh instance from the supplied state before fitting.

A custom SDK preprocessor must preserve each row's index and order in pandas
batches. For native TreeSHAP with fitted preprocessing, set
`output.explainability.feature_view` to `model_input`.

Iterative and ensemble checkpoints carry the fitted Ray preprocessing state.
On resume, use the same feature and preprocessing configuration. Set
`trusted_checkpoint` in the preprocessing configuration to load a
checkpoint you produced or explicitly trust when it contains executable
Ray state.

## Set native algorithm parameters

Place native options in the selected implementation's `algorithm_config`.
LightGBM and XGBoost forward `model` options to their native trainers.
X-Learner forwards options in `model.outcome`, `model.effect`, and
`model.propensity` to the corresponding XGBoost stages. DNN and PU pass native
options such as `optimizer.betas` to Adam. Options previously accepted and ignored
by the optimizer now take effect. Random Forest accepts estimator arguments
such as `min_samples_leaf` at the top level of `algorithm_config`. The
Joblib implementation accepts forest options such as `bootstrap`, and the
ensemble implementation accepts options for individual scikit-learn trees.

Tributo manages job resources, input and output, and runtime controls. Each
adapter validates the Tributo options it accepts. Native option validation
depends on the adapter and backend. For example, XGBoost can warn about an
unknown native option during training and continue.

Set LightGBM boosting rounds with `training.num_rounds`. The adapter rejects
round-count aliases, distributed topology settings, and non-CPU devices in
`model`. Each option must serialize as a single LightGBM parameter. Configuration
validation checks the native parameter registry when LightGBM is installed on
the client. The training process always checks its installed registry.
For Random Forest with Joblib, set parallelism with the job's `worker_count`.
The legacy `algorithm_config.task_count` is accepted for compatibility and has
no effect. Set the Random Forest seed with `algorithm_config.seed`.

## Train XGBoost

Follow the [case setup](../examples/end-to-end.md#install-the-release), then use
its data and training steps. Tune first to produce the parameters consumed by
the training command.

```bash
python classification_case.py prepare --workspace ./classifier
python classification_case.py tune --workspace ./classifier --profile local
python classification_case.py train --workspace ./classifier --profile local
```

The training request uses ordered numeric features `usage` and `tenure` and an
integer binary label. It binds independent training and validation inputs. The
binary classifier selects on validation log loss and uses two Ray Train workers.
Allow enough Parquet blocks to give both workers input.

For an XGBoost `output.checkpoint_evaluation` callback, supply model-ready
features in the order given by the callback's `feature_names` argument.
Use evaluation batches already transformed with the fitted state used for training.

Empty-shard recovery applies to fresh XGBoost fits. Once a worker restores a
checkpoint, an empty shard raises a training error handled by the configured Ray
Train failure policy. During recovery, the driver triggers materialization of
the affected input in the Ray object store. The receipt field
`driver_materialized_training_rows` counts rows collected into the driver
process, which can be zero even when Ray materializes the input.

```{literalinclude} ../examples/doc_code/classification_case.py
:language: python
:pyobject: training_request
```

Check `training-result.json` for the validation metric, worker receipt, and
Bundle identity. Use the ONNX `inference` role for the case's batch and HTTP
paths. Read the [model support matrix](../reference/support-matrix.md#bundle-and-inference)
for formats and runtime combinations.

## Train TabM on numeric features

Install the `tabm` extra on the driver and workers. The alpha implementation
requires 2 to 64 Ray Train workers to train one model. Each worker processes a separate
shard and computes the mean loss across all `k` ensemble members per row.
Changing `worker_count` changes the training parallelism. Changing `model.k`
changes the ensemble size.

Save this two-worker example as `tabm.json`. Replace the paths with absolute
paths accessible to both workers. Use finite numeric columns and one integer
label column containing 0 or 1. Keep the same feature order at prediction time.

```json
{
  "algorithm": "tabm",
  "profile": "local",
  "worker_count": 2,
  "local_runtime": {"num_cpus": 4},
  "input": {
    "ingestion": {
      "source": {"type": "parquet", "path": "/data/train"},
      "engine": "ray"
    },
    "features": ["x", "y"],
    "label": "label"
  },
  "algorithm_config": {
    "model": {"k": 8, "n_blocks": 2, "d_block": 64, "dropout": 0.1},
    "optimizer": {"learning_rate": 0.001},
    "training": {"epochs": 5, "batch_size": 128, "seed": 7},
    "ray": {"storage_path": "/data/checkpoints"},
    "output": {"bundle_uri": "/data/tabm-bundle"}
  }
}
```

Run `tributo algo run --config tabm.json`. The SDK accepts the same envelope
through `AlgorithmExecutionConfig` and `algorithm_execution_inputs`.
The `model` options above are optional. Omitted architecture settings use
[TabM.make defaults](https://github.com/yandex-research/tabm).

- For multiclass classification, set `algorithm_config.model.num_classes`
  to the class count C and supply integer labels from 0 through C − 1.
  Both classification modes average member probabilities after softmax.
- For single-target regression, set the top-level `implementation_id` to
  `tributo.official.tabm.regression`, omit `num_classes`, and supply a numeric
  target. The model averages member predictions in the target's original units.

Use the [TabM batch bindings](inference.md#score-a-tabm-bundle) with the
returned Bundle URI and manifest digest. The numeric recipe does not accept
sample weights or raw categorical inputs.

## Train a tabular DNN

Install the `dnn` extra with Tributo 2.4.0 and Ray 2.59.0. Save
{download}`algorithm_examples.py <../examples/doc_code/algorithm_examples.py>` and
{download}`classification_case.py <../examples/doc_code/classification_case.py>`
in the same directory.

```bash
python -m pip install "tributo[dnn]==2.4.0" "ray==2.59.0"
python algorithm_examples.py prepare dnn --workspace ./dnn
python algorithm_examples.py tune dnn --workspace ./dnn
python algorithm_examples.py train dnn --workspace ./dnn
python algorithm_examples.py predict dnn --workspace ./dnn
```

The generated JSON binds two ordered numeric features to a binary DNN. It
sets the layer widths, batch size, epochs, and learning rate. The search compares
two learning rates. Training uses the selected rate and records the Bundle,
configuration, metrics, and worker receipt in `dnn/training-result.json`. The prediction
step reads the ONNX Bundle, binds the `features` tensor, and writes 128 scores
to `dnn/predictions/`.

## Predict a continuous target with DNN

The default `dnn` implementation performs binary classification. For single-target
regression, keep `"algorithm": "dnn"` and set the top-level `implementation_id`
to `tributo.official.tabular_torch.dnn.regression` in the execution JSON.
Use the same selection in the SDK and in `tributo algo run --config`.
Check `tributo algo info dnn` for the regression implementation before running
the job. The binary example above uses a release that predates this option.

Bind one finite numeric target per row. The model minimizes mean squared error
and reports `mae` in the target's units. A `val` binding adds `val_loss` and
`val_mae`. The ONNX Bundle declares `regression` as its task type. Read the
single `output` value for each row directly, including negative values and
values above one.

(stable-dnn-and-pu-cpu-training)=
## Validated DNN and PU CPU training

The validated profile covers `tributo algo run` with binary `dnn` and `pu`, operation
`fit`, profile `cluster`, and `worker_count=2`. Formal DNN and PU fits reject a
single worker during planning because distributed result validation requires
two workers. Existing single-worker `fit_only` Tune trials remain supported.

The [two-node validation in PR #285](https://github.com/jiangxt2/Tributo/pull/285)
used Linux arm64, Python 3.12.15, Ray 2.59.0, PyTorch `2.13.0+cpu`, and
PyArrow 19.0.1. For a released SDK, use the wheel and locked dependencies
from the same release.

The `stable-torch` suite now uses the `data-ingestion` profile with Python 3.13
and PyArrow 23.0.1. This combination still needs two-node validation.

Mount one shared filesystem at the same path on the driver and both training
nodes. All nodes need read access to the Parquet input and write access to
`ray.storage_path` and the Bundle output.

```json
{
  "algorithm": "dnn",
  "operation": "fit",
  "profile": "cluster",
  "worker_count": 2,
  "input": {
    "ingestion": {
      "source": {"type": "parquet", "path": "/shared/tributo/input.parquet"},
      "engine": "ray"
    },
    "features": ["usage", "tenure"],
    "label": "label"
  },
  "algorithm_config": {
    "model": {"input_features": 2, "hidden_units": [8, 4]},
    "optimizer": {"learning_rate": 0.01},
    "training": {"epochs": 2, "batch_size": 32, "seed": 7},
    "ray": {
      "storage_path": "/shared/tributo/ray",
      "max_failures": 0
    },
    "output": {"bundle_uri": "/shared/tributo/dnn-bundle"}
  }
}
```

For PU, set `algorithm` to `pu`, use the confirmed-positive label, and add
`"loss": {"type": "nnpu", "class_prior": 0.5}` under `algorithm_config`.
The validated configuration consists of the fields shown above, including
the Parquet source `type` and `path`, `input.ingestion.engine`, `input.features`,
and `input.label`.

The default `ray.max_failures=0` fails the job after a retryable worker error.
Set it to `1` to restart the current training stage once from its beginning in
the same run. This does not resume individual epochs or publish a partial
Bundle.

Use standard batch inference with numeric feature columns for the published
ONNX Bundles. Omit `preprocessing` when the Bundle has no fitted preprocessing
state. The suite loads the same DNN and PU Bundles from Tributo 2.0.0 in the
2.0.0 and candidate runtimes. It compares predictions on fixed inputs with
absolute and relative tolerances of `1e-6`.

When changing this workflow, use a Docker host with native Linux arm64
container support to run the two-node CPU compatibility suite.

```bash
./scripts/run_algorithm_contract_ray_jobs_it.sh --suite stable-torch
```

The Gate builds the candidate Wheel, downloads and hashes the released Tributo
2.0.0 Wheel from PyPI, verifies each installation on its driver, and records
the candidate installation loaded by both training workers. It checks input
coverage, model digests, retry behavior,
batch inference, and prediction compatibility. The local Parquet-only profile
does not start or require an S3 service.

## Choose another training task

- [Train with confirmed positives and unlabeled data](pu-learning.md).
- [Train an uplift model with treatment and outcome columns](x-learner.md).
- [Tune hyperparameters](tuning.md) for a compatible algorithm.
- [Run the full case on Ray Jobs or KubeRay](../examples/end-to-end.md).

## Prepare a TabICLv2 context

Install `tributo[tabicl]` on the driver and workers. Use the same Python
environment for preparation and scoring. The adapter uses TabICL 2.2.1 on CPU.
Provision the required file from the
[pinned checkpoint revision](https://huggingface.co/jingang/TabICL/tree/4dcd344ece2c00be9e831fdd35bed57b5ad83e19)
in a read-only directory. Set `TRIBUTO_TABICL_DIR` to the same absolute
directory on every worker before starting Ray. Tributo checks the file
length and SHA-256 before loading. Missing files fail locally.

| Task | File | SHA-256 |
| --- | --- | --- |
| Binary and multiclass | `tabicl-classifier-v2-20260212.ckpt` | `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0` |
| Single-target regression | `tabicl-regressor-v2-20260212.ckpt` | `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a` |

Use one representative, labeled Parquet sample with finite numeric features
and a separate target. Classification requires at least two integer classes.
Choose `task` as `classification` (default) or `regression`. Use exactly one
fit worker. The estimator prepares context without updating pretrained weights.

| Setting | Maximum rows | Maximum features | Estimators |
| --- | ---: | ---: | ---: |
| Default, `kv_cache=false` | 1,024 | 16 | 1–2 |
| `kv_cache=true` | 128 | 8 | 1–2 |

The default is two estimators and `random_state=42`. Set `max_context_rows`
to a smaller positive limit if needed. Excess rows fail without sampling.
With more than ten classes, disable caching. Fitted state must fit in 64 MiB.
Keep the Bundle and any temporary copies under the same access and retention
controls as the training data. The Bundle includes a pickle with labeled
context and optionally derived cache tensors. Pretrained weights stay external.

Save the following as `fit.json`, replacing the paths with absolute paths.

```json
{
  "algorithm": "tabicl",
  "profile": "local",
  "worker_count": 1,
  "input": {
    "ingestion": {"engine": "ray", "source": {"type": "parquet", "path": "/data/context.parquet"}},
    "features": ["x0", "x1"],
    "label": "target"
  },
  "algorithm_config": {
    "task": "classification",
    "output": {"bundle_uri": "/data/bundles"}
  }
}
```

Run `tributo algo run --config fit.json`. Obtain `outputs.bundle_uri` and
`outputs.manifest_sha256` from the trusted job receipt. Use them in
`infer.json` below. Loading pickle can execute arbitrary code. Only enable
`unsafe` for a Bundle from a trusted producer. A digest supplied alongside
an untrusted model cannot establish trust.

```json
{
  "model": {
    "kind": "bundle",
    "uri": "<bundle_uri>",
    "expected_manifest_sha256": "<manifest_sha256>",
    "unsafe": true
  },
  "input": {"engine": "ray", "source": {"type": "parquet", "path": "/data/held-out.parquet"}},
  "input_binding": {
    "tensors": [{"tensor_name": "float_input", "columns": ["x0", "x1"], "dtype": "float32"}],
    "passthrough_columns": ["id"]
  },
  "output_binding": {
    "tensors": [
      {"tensor_name": "label", "column": "label", "semantic": "label"},
      {"tensor_name": "probabilities", "column": "probabilities", "semantic": "probability"}
    ]
  },
  "execution": {"batch_size": 64, "concurrency": 1},
  "result_sink": {"sink_id": "parquet-v1", "uri": "/data/predictions"}
}
```

Run `tributo infer --master local --config infer.json --json` in a fresh
process. Preserve feature order. Each actor restores the full context once
and processes multiple batches. Use a unique ID to align output rows.
Probabilities follow the estimator's `classes_` order in `context.json`;
for binary data, the second column corresponds to the larger class label.
For regression replace both output bindings with one binding using tensor
`prediction`, column `score`, and semantic `score`.

The SDK consumes the same files. Run each block in its own process.

```python
from pathlib import Path
from tributo.algorithms.composition import build_algorithm_dispatcher
from tributo.config import AlgorithmExecutionConfig
from tributo.integrations.algorithm_inputs.execution_config import algorithm_execution_inputs

config = AlgorithmExecutionConfig.model_validate_json(Path("fit.json").read_text())
request, inputs, resolution = algorithm_execution_inputs(config)
run = build_algorithm_dispatcher().execute(request, inputs, resolution_context=resolution)
print(run.execution.outputs)
```

```python
from pathlib import Path
import ray
from tributo.inference import InferenceRequest, run_inference

request = InferenceRequest.model_validate_json(Path("infer.json").read_text())
with ray.init(num_cpus=2):
    print(run_inference(request))
```

Start with one actor and 64 query rows per batch. Account for each resident
copy of the model, context, optional cache and inference workspace before
raising concurrency. On a Linux CPU with two estimators and a 128 × 8
classification context, caching increased serialized size from 21,305 to
22,061,323 bytes. At 256 query rows per batch, the estimator processed
about 112 rows/s without caching and 275 rows/s with caching across three
warm calls. These measurements exclude Ray I/O. At 1,024 × 16, the cached
state exceeded 64 MiB. Compare labels exactly and probabilities or scores
with `rtol=1e-5` and `atol=1e-6` against the fitted estimator on the same CPU
environment. The local integration test is
`python -m pytest -o addopts= tests/integration/test_tabicl_local.py`.
