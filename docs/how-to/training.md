# Train models on Ray

A training run reads bounded tabular data, fits the selected algorithm, and
publishes a Bundle. Use the `local` profile to let Tributo own the Ray runtime
on one machine. Use the `cluster` profile inside an existing Ray runtime
submitted through Ray Jobs or KubeRay.

Tributo configures Ray Train automatically for its training algorithms on both
profiles.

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

## Train a tabular DNN

Install the `dnn` extra with Tributo 2.1.0 and Ray 2.59.0. Save
{download}`algorithm_examples.py <../examples/doc_code/algorithm_examples.py>` and
{download}`classification_case.py <../examples/doc_code/classification_case.py>`
in the same directory.

```bash
python -m pip install "tributo[dnn]==2.1.0" "ray==2.59.0"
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

## Choose another training task

- [Train with confirmed positives and unlabeled data](pu-learning.md).
- [Train an uplift model with treatment and outcome columns](x-learner.md).
- [Tune hyperparameters](tuning.md) for a compatible algorithm.
- [Run the full case on Ray Jobs or KubeRay](../examples/end-to-end.md).
