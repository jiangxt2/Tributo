# Tributo

Use Tributo to prepare data, train models, publish bundles, and run inference
on Ray.

## Choose a starting point

- [Install Tributo](getting-started/installation.md) with only the extras your
  workload needs.
- [Run the local quickstart](getting-started/quickstart.md) to read a Parquet
  dataset and write a copy through Tributo's data gateways.
- [Submit work to a Ray cluster](ray-jobs/index.md) through Ray Jobs.
- Check the [support matrix](reference/support-matrix.md) before selecting a
  production path.

## Explore the components

| Component | What you can do |
| --- | --- |
| Data | Plan bounded reads, run portable transforms, and delegate native writes to Ray Data |
| Algorithms and training | Run distributed XGBoost, X-Learner causal uplift, DNN, PU, and Ray Tune workflows |
| Model lifecycle | Export, validate, publish, read, and govern model Bundles |
| Inference and serving | Run Bundle-backed batch inference, explainability jobs, and Ray Serve transports |

```{toctree}
:hidden:
:maxdepth: 4

Overview <overview/index>
Getting started <getting-started/index>
Examples <examples/index>
Data <data/index>
Algorithms and training <algorithms/index>
Model lifecycle <model-lifecycle/index>
Inference and serving <inference/index>
Reference <reference/index>
Ray clusters <ray-jobs/index>
Operations <operations/index>
Developer guides <developer/index>
Security <security/index>
```
