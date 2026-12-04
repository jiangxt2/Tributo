# Algorithms and training

Tributo provides a formal, framework-neutral algorithm execution contract.
Start with the released workflows for XGBoost, DNN, positive-unlabeled learning,
and X-Learner causal uplift. Check the support matrix for each implementation
and execution profile.

## Start with a task

```{toctree}
:maxdepth: 1

getting-started
key-concepts
../how-to/training
../how-to/tuning
../how-to/pu-learning
../how-to/x-learner
../model-lifecycle/index
```

Use the formal `tributo algo run` path for algorithm integrations. Ray Tune
trials perform fit without publishing a production Bundle.

See the [generated algorithm matrix](../reference/support-matrix.md#registered-algorithms)
for implementation, topology, profile, and validation evidence.
See the generated
[Algorithms and training API](../reference/api/algorithms-training.md) for
public signatures and stability labels.
