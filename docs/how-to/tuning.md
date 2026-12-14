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
Portable Tune requires `Capability.TUNABLE`. The X-Learner workflow uses its
explicit stage configuration.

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
