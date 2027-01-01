# Install and inspect an algorithm

First-party algorithm descriptors ship in the Tributo Wheel. Select an extra
to install the runtime dependencies for the algorithm you want to run.

| Algorithm | Installation extra | Tutorial |
| --- | --- | --- |
| XGBoost | `xgboost-cpu` on Linux or `xgboost` on macOS | [XGBoost training](../how-to/training.md#train-xgboost) |
| DNN | `dnn` | [DNN training](../how-to/training.md#train-a-tabular-dnn) |
| RealMLP | `realmlp` | [Single-worker CPU training](../how-to/training.md#train-realmlp) |
| Positive-unlabeled learning | `pu` | [PU training](../how-to/pu-learning.md) |
| TabICLv2 | `tabicl` | [Offline prediction with a labeled context](../how-to/training.md#prepare-a-tabiclv2-context) |
| X-Learner | `xlearner-cpu` on Linux or `xlearner` on macOS | [X-Learner training](../how-to/x-learner.md) |

For example, from a fresh Linux environment with Python 3.12 run:

```bash
python -m pip install "tributo[xgboost-cpu]==2.4.0" "ray==2.59.0" "xgboost-cpu==3.3.0"
tributo algo list --json
tributo algo info xgboost
```

Use the catalog to inspect configuration, available implementations, and
compatibility. Check the [support matrix](../reference/support-matrix.md) for
validation evidence and support boundaries.

`tributo algo validate --algo xgboost --config algorithm-config.json` checks
an algorithm configuration against the executable contract of the default fit
implementation. It accepts the `algorithm_config` object by itself.
`tributo algo config-schema <name>` prints JSON Schema when the algorithm
or its default fit validator declares a `config_model`. Executable configuration validation can work
without a JSON Schema.

## Upgrade an earlier algorithm deployment

Install the same Tributo version and extras on the driver and all workers.
Remove the old standalone official `tributo-algorithms` packages to avoid
duplicate registrations. For a deployment that restricts plug-ins, review
`TRIBUTO_PLUGINS` for the installed algorithm, exporters, validators, and model
flavors. Keep existing checkpoints with the version that created them.

For XGBoost with ONNX and native Bundle roles, enable these plug-ins:

```bash
export TRIBUTO_PLUGINS="group:tributo.algorithms:xgboost.framework_native,group:tributo.exporters:official-xgboost-onnx-v1,group:tributo.exporters:official-xgboost-ubj-v1,group:tributo.validators:official-xgboost-native-runtime-v1,group:tributo.model_flavors:official-xgboost-native-v1"
```
