# Train with positive-unlabeled data

Use PU learning when a label of `1` marks a confirmed positive and `0` marks an
unlabeled row. The example samples confirmed positives separately and draws
unlabeled examples from a population with 50% positive prevalence.

## Prepare the environment and input

Use Python 3.12 and save
{download}`algorithm_examples.py <../examples/doc_code/algorithm_examples.py>`
and {download}`classification_case.py <../examples/doc_code/classification_case.py>`
in the same directory.

```bash
python -m pip install "tributo[pu]==2.3.0" "ray==2.59.0"
python algorithm_examples.py prepare pu --workspace ./pu
```

The generated JSON binds `usage` and `tenure` to the model features and
`confirmed_positive` to the training label. It selects the `nnpu` loss and
sets a class prior of `0.5` for that unlabeled population. On your data, set
the prior to an estimate of positive prevalence in the unlabeled population. Check that
each worker and training batch receives confirmed positives and unlabeled rows.

## Train and predict

```bash
python algorithm_examples.py tune pu --workspace ./pu
python algorithm_examples.py train pu --workspace ./pu
python algorithm_examples.py predict pu --workspace ./pu
```

Inspect the execution receipt and PU training metrics in
`pu/training-result.json` before using the Bundle. The search compares two
learning rates, and final training uses the selected rate.
Batch inference binds the ordered `features` input and writes the model
`output` scores to `pu/predictions/`. The example reads those results back and
checks for one finite score per test row.

For models trained with a fitted transformation, follow the
[batch input preparation rules](inference.md#bundle-aware-request).

## Interpret training and validation metrics

The development version adds `unlabeled_predicted_positive_rate` alongside
`observed_positive_recall`. It reports the fraction of unlabeled rows with a
nonnegative logit. Tributo sums both counts across batches and
workers before dividing. With a validation input, look for
`val_unlabeled_predicted_positive_rate` in the results.

For example, a rate of 0.2 means the model flagged 20% of the unlabeled rows.
Their true labels are unknown, so this rate cannot measure false positives
or estimate the class prior.
