# Migrating from the former MLflow integration

Tributo no longer provides built-in MLflow tracking, Registry commands, model
import, or publication hooks. The `registry` extra and CLI group,
`MLflowTrackingCallback`, `ModelRegistry`, `mlflow.v2` importer, and
`mlflow-log-artifacts-v1` hook have been removed.

Remove or replace any `mlflow-log-artifacts-v1` binding in
`BundleOutputConfig.hooks` or the CLI `--hook` option. If no installed plugin
provides that hook ID, export fails with `Unknown hook_id` before planning or
publication, even when `required=False`.

Use Ray or MLflow APIs directly, or provide a third-party importer or hook.
Bundle export and the generic importer and hook contracts remain available.
Remove the `registry` extra and update any configuration or code that uses the
removed interfaces.

For the former integration's documentation, see the
[Tributo 1.3.0 MLflow guide](https://github.com/jiangxt2/Tributo/blob/tributo-1.3.0/docs/how-to/mlflow.md).
