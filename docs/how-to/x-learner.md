# Train an X-Learner uplift model

Use `x_learner` with a binary treatment, binary observed outcome, a unique row
ID, and numeric features. The example uses an independent test split for
batch inference.

## Prepare the environment and input

Save {download}`algorithm_examples.py <../examples/doc_code/algorithm_examples.py>`
and {download}`classification_case.py <../examples/doc_code/classification_case.py>`
in the same directory. On Linux run:

```bash
python -m pip install "tributo[xlearner-cpu]==2.0.0" "ray==2.59.0" "xgboost-cpu==3.3.0"
export RAY_TRAIN_V2_ENABLED=1
python algorithm_examples.py prepare x_learner --workspace ./uplift
```

The execution envelope projects the identity and treatment columns so the
algorithm can use them for splitting and causal estimation. The algorithm's
`data.feature_columns` lists only `usage` and `tenure`, the model features.

```{literalinclude} ../examples/doc_code/algorithm_examples.py
:language: python
:pyobject: uplift_configuration
```

## Train and score the Bundle

```bash
python algorithm_examples.py train x_learner --workspace ./uplift
python algorithm_examples.py predict x_learner --workspace ./uplift
```

The Bundle contains the `inference` role and a causal report. Check training
metrics such as AUUC and Qini on the reported evaluation split. The batch
request binds `usage` and `tenure` to `float_input`. Bind all seven outputs from
the 2.0.0 signature. The predictions include `cate`, `quadrant`, and the five
component outputs. CATE is the estimated difference in outcome probability
for an example with and without treatment.

X-Learner uses its batch runtime flavor. Keep the treatment and outcome binary
and ensure treated and control rows are present in every cross-fitting fold.
See the [support matrix](../reference/support-matrix.md#bundle-and-inference) for
deployment support.
