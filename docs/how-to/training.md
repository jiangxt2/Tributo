# Train models on Ray

A training run reads bounded tabular data, fits the selected algorithm, and
publishes a Bundle. Use the `local` profile to let Tributo own the Ray runtime
on one machine. Use the `cluster` profile inside an existing Ray runtime
submitted through Ray Jobs or KubeRay.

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

```{literalinclude} ../examples/doc_code/classification_case.py
:language: python
:pyobject: training_request
```

Check `training-result.json` for the validation metric, worker receipt, and
Bundle identity. Use the ONNX `inference` role for the case's batch and HTTP
paths. Read the [model support matrix](../reference/support-matrix.md#bundle-and-inference)
for formats and runtime combinations.

## XGBoost temporary training input

Set `algorithm_config.data.materialization` to `{}` to prepare each Ray Train shard
once in its worker's local temporary directory before fitting. An absolute
`path` selects a local scratch parent on each worker. An `s3://bucket/prefix`
`path` selects temporary S3 storage using the worker's S3 environment.
Training and batch inference share the same temporary-storage implementation.
`prepared_input_rows` and `prepared_input_bytes` report exact per-role totals
before fitting and in the successful execution metrics. The byte count measures
written Parquet files. Fitting reads the prepared shards.

To receive the preparation totals in the calling thread before fitting, use
Ray Train V2 and pass `on_input_prepared` in `InputExecutionContext`:

```python
from tributo.algorithms.spi import InputExecutionContext

input_context = InputExecutionContext(
    inputs,
    on_input_prepared=lambda rows_by_role, bytes_by_role: print(
        dict(rows_by_role), dict(bytes_by_role)
    ),
)
result = dispatcher.execute(request, input_context, resolution_context=resolution)
```

The callback receives read-only mappings. Workers wait for it to return before
creating their training matrices. Raising an exception rejects the prepared
input and ends the attempt. Interrupting the caller cancels the Ray task that
owns this training attempt, including while workers are reading input. The callback stays
in the calling process; it is not part of the serialized algorithm plan.
For Tune, the calling process is each trial's driver.

Use a job-owned ephemeral volume for hard-kill cleanup on KubeRay. Set the
worker scratch path (or `TMPDIR`) to that volume and configure the RayJob to shut
down its job-owned cluster on completion. On a shared cluster, configure
node-local cleanup for terminated jobs. For S3, configure lifecycle expiration
and incomplete multipart-upload cleanup under the dedicated prefix, with
retention longer than the longest allowed job. For versioned buckets, include
noncurrent object versions and expired delete markers. Workers actively delete
their scratch files on exit when able to run cleanup. A worker error can cause
Ray Train to force-stop peers that are still reading or waiting in a collective.
Their remaining files are reclaimed by the same volume or S3 lifecycle policy.
This mode requires `ray.max_failures=0`. If a shard cannot be replayed, submit a
new job to prepare and count the input again. Native controller and preemption
recovery are also disabled for this temporary-input mode.

## Train a tabular DNN

Install the `dnn` extra with Tributo 2.0.0 and Ray 2.59.0. Save
{download}`algorithm_examples.py <../examples/doc_code/algorithm_examples.py>` and
{download}`classification_case.py <../examples/doc_code/classification_case.py>`
in the same directory.

```bash
python -m pip install "tributo[dnn]==2.0.0" "ray==2.59.0"
export RAY_TRAIN_V2_ENABLED=1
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
