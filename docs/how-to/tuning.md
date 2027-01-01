# Tune hyperparameters

Use Ray Tune to compare configurations on validation data. The example tries
two values for XGBoost's tree depth. Each trial reports validation log loss.
Run a separate training job with the winning parameters to publish the model
Bundle.

## Prepare the case

Follow the [case setup](../examples/end-to-end.md#install-the-release) to install
the release and save the example program. Prepare the input once:

```bash
python classification_case.py prepare --workspace ./classifier
```

The program writes separate train, validation, and test datasets. The Tune
trials use only the first two datasets. The test dataset stays independent
until batch prediction.

## Run and export a search from the CLI

Save this execution configuration as `training.json`. Replace `/work/classifier`
with the absolute path created by the prepare step.

```json
{
  "algorithm": "xgboost",
  "profile": "local",
  "worker_count": 2,
  "inputs": {
    "train": {
      "ingestion": {"engine": "ray", "source": {"type": "parquet", "path": "/work/classifier/train"}},
      "features": ["usage", "tenure"],
      "label": "label"
    },
    "validation": {
      "ingestion": {"engine": "ray", "source": {"type": "parquet", "path": "/work/classifier/validation"}},
      "features": ["usage", "tenure"],
      "label": "label"
    }
  },
  "algorithm_config": {
    "data": {"label_col": "label"},
    "model": {"objective": "binary:logistic", "max_depth": 6, "eval_metric": ["logloss"], "nthread": 1},
    "training": {"num_rounds": 8},
    "ray": {"storage_path": "/work/classifier/checkpoints"},
    "output": {"bundle_uri": "/work/classifier/bundle"}
  }
}
```

Save the candidates as `search.json`.

```json
{
  "search_space": {
    "model.max_depth": {"type": "grid_search", "values": [2, 3]}
  }
}
```

```bash
tributo tune run --master local --config training.json --space search.json \
  --output classifier/search --metric validation-logloss --mode min \
  --max-concurrent 1 --best-params-out best-parameters.json --json
tributo algo run --master local --config training.json --best-params best-parameters.json
```

Tune writes trial output under `--output` and writes a flat parameter JSON
object to `--best-params-out` only after successful selection. JSON stdout
includes the objective name, direction, value and available Trial ID.
Check the exit code before using the file. Use a fresh output file for each
search. Tune compares successful terminal reports with finite objective values.
The second command applies those parameters and publishes the Bundle.

In Python, set `report_completion=True` on `PortableTuneRunner` and use
`select_completed_trial` from `tributo.training.portable_tune` for the
same selection rules. Pass the Trial results, the resolved metric and direction,
and the set of searched dot paths.

For an attached Ray runtime, use a `cluster` execution profile and omit
`--master local`. Run the search inside the cluster or submit it through Ray
Jobs. The search waits in the driver process. A job writes the selected
parameters to a path it can access. Use shared storage or retrieve the JSON
before passing it to the formal training client. Formal training submitted
through a Jobs endpoint sends a configuration with the parameters applied.

## Run the search

```bash
python classification_case.py tune --workspace ./classifier --profile local
```

The command starts a single-node Ray runtime on this machine. The portable
trial request uses the cluster profile. Set `--profile cluster` when you submit
the example inside a running Ray cluster.

The example searches the flat key `model.max_depth` over `2` and `3`, minimizes
`validation-logloss`, and runs one trial at a time. Start with a small search
and allow CPU capacity for the trial, its training workers, and Ray Data.
Keep the Tune output directory on storage visible to the nodes executing trials.

```{literalinclude} ../examples/doc_code/classification_case.py
:language: python
:pyobject: tune_model
```

## Report intermediate metrics

Pass `progress_attr` to `PortableTuneRunner` to forward metrics while a trial is
running. XGBoost reports enabled periodic boosting rounds, Core-owned
`TorchRecipe` implementations such as DNN and PU report each epoch, and
iterative optimization reports each completed round. Other implementations
keep their final-only behavior. Intermediate reports contain the selected
objective and progress value, but no training checkpoint or model Bundle.

Use the same progress name for ASHA's `time_attr`, and set `max_t` in the same
unit. For example, use `progress_attr="epoch"`,
`ASHAScheduler(time_attr="epoch", max_t=20)`, and `training.epochs=20` for a
20-epoch Torch trial. XGBoost also requires
`training.checkpoint_interval_rounds` to produce periodic reports. FIFO accepts
intermediate reports without early stopping. HyperBand pause-and-resume and
Population Based Training are not supported by portable Tune.

For CLI searches, use `--scheduler asha` and `--progress-attr`. The CLI
checks whether the selected objective can be reported before completion.
For example, with XGBoost set `training.checkpoint_interval_rounds` below
`training.num_rounds`, then add `--progress-attr training_rounds`.
`--scheduler-max-t` bounds the scheduler's rungs in the same progress unit
and defaults to the training horizon. Trials that survive pruning follow
the algorithm's own stopping rules. Use FIFO for objectives available only
at the end of a Trial.

For TorchRecipe and iterative optimization, the last completed epoch or round
appears only in the final report, together with the final objective. XGBoost
continues to report at its checkpoint interval, including the last round when
it falls on that interval. Torch validation and test objectives are computed
only at completion. You can use them with `progress_attr`, but they cannot
drive early pruning. A periodic report is skipped when the selected objective
has no value for that step.

## Pass native scheduler and search options

Choose components with `--scheduler` and `--search-alg` for `tributo tune run`.
For a training request with tuning enabled, use `tuning.scheduler`,
`tuning.progress_attr` and `tuning.search_alg`. Put constructor arguments in
the execution JSON. For example, use this fragment with
`--scheduler asha --progress-attr round --search-alg bayesopt` for an
iterative model that reports each round. BayesOpt requires the `tune`
extra and a compatible search space.

```json
{
  "ray_options": {
    "tune": {
      "scheduler": {"grace_period": 2, "reduction_factor": 3, "brackets": 2},
      "search_alg": {"random_state": 42, "random_search_steps": 5}
    }
  }
}
```

The default random search accepts `BasicVariantGenerator` options such as
`random_state`. Use `max_concurrent_trials` for its concurrency limit.
The objective, progress field and completion policy remain managed by
Tributo. If you pass constructed Ray objects in a Python `TuneConfig`, set
their options when you create them. Ray 2.59 and 2.61 reserve both arguments
of `tune.report` for the metrics and checkpoint supplied by Tributo.

## Tune the iteration limit

For linear regression, logistic regression, and K-Means, use FIFO to search
the [iteration limit](training.md#limit-iterative-training-rounds). For example,
use this search file with `tributo tune run --space` and the training config.

```json
{
  "search_space": {
    "max_iter": {"type": "grid_search", "values": [50, 100, 250]}
  }
}
```

With ASHA, keep `max_iter` fixed across trials and search other parameters.
The CLI uses the configured round limit as its default `max_t`. When passing
an `ASHAScheduler` directly to `PortableTuneRunner`, set `max_t` in rounds.
Use at least two rounds so that an intermediate report is possible.

## Use the selected parameters

```bash
cat classifier/best-parameters.json
python classification_case.py train --workspace ./classifier --profile local
```

Check that the JSON records a selected depth and that the training step
reports a Bundle ID. Read the run's worker receipt and validation metric in
`classifier/training-result.json`.

## Choose a parameter for another algorithm

Use a parameter supported by the selected implementation. XGBoost exposes
parameters such as `model.max_depth`. DNN and PU expose
`optimizer.learning_rate` and native Adam options such as `optimizer.eps`.
The CLI and SDK can target parameters in omitted sections declared by the
implementation, such as `model` and `training` for XGBoost. Use a specific
parameter path, keep each parent section a mapping, and choose a metric
emitted by the algorithm.
Portable Tune uses the selected implementation's declared objective and
direction when you omit both options. Set `--metric` and `--mode` to select
an alternative from the CLI. The SDK uses the same rules for `TuneConfig`.

| Implementation | Default objective | Direction |
| --- | --- | --- |
| XGBoost | The first configured and declared metric in `model.eval_metric`, or the objective's native default for regression or classification | Depends on the metric |
| LightGBM | `train-loss`, mean squared error for regression or log loss for classification | Minimize |
| DNN and PU | `train_loss` | Minimize |
| Linear and logistic regression | `loss` | Minimize |
| KMeans | `inertia` | Minimize |
| Random Forest, both implementations | `train-score`, training accuracy for classification or R² for regression | Maximize |
| X-Learner | `oof-auuc` on cross-fitted predictions | Maximize |

XGBoost can also use a metric declared in `model.eval_metric`. Use its
`train-` or `validation-` name and specify a direction for native metrics
outside the built-in declarations. Select a metric that the effective
configuration reports. XGBoost Tune keeps `model.objective`,
`model.eval_metric`, and `model.disable_default_eval_metric` fixed across
trials. XGBoost validation objectives require a
`validation` input binding. Use an independent evaluation dataset to assess
generalization. With a `val` input binding, DNN supports `val_loss` and
`val_accuracy` for binary classification. For single-target DNN regression,
minimize `train_loss` or, with a `val` binding, `val_loss`. PU supports
`val_loss` and `val_observed_positive_recall`.
X-Learner's cross-fitted `oof-auuc` and optional `oof-qini` measure
uplift ranking and require defined normalization. Tune reverses the sign of
`oof-auuc` when full-cohort gain is negative so a greater gain area ranks
higher.

For the runnable DNN or PU recipes, save
{download}`algorithm_examples.py <../examples/doc_code/algorithm_examples.py>`
beside `classification_case.py`. After preparing the selected algorithm's
input, run its search and selected-parameter training:

```bash
python algorithm_examples.py tune dnn --workspace ./dnn
python algorithm_examples.py train dnn --workspace ./dnn
python algorithm_examples.py tune pu --workspace ./pu
python algorithm_examples.py train pu --workspace ./pu
```

These searches compare `optimizer.learning_rate` values of `0.005` and `0.01`
using `train_loss`. They record the selected value in `best-parameters.json`.
Use held-out metrics to evaluate your model after training.
