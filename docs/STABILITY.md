# API compatibility and migration

Use the [version policy](architecture/version-policy.md#public-api-compatibility)
for compatibility commitments and release changes, the
[API reference](reference/index.md) for public signatures, and the
[support matrix](reference/support-matrix.md) for verified workflows and
execution limits. The
[2.3.0 inventory](https://github.com/jiangxt2/tributo/blob/tributo-2.3.0/docs/STABILITY.md)
records the compatibility scope published with that release.

## Migrate older APIs

- For model exporters, use `tributo.exporting` and
  `tributo.integrations.exporters`. Use `ExportSourceProvider` in place of
  `tributo.exporting.protocols.SourceProvider`.
- For old data configurations, see [data migration](architecture/migration-safety.md).
- For the former Trainer lifecycle or batch inference entry points, see
  [training](how-to/training.md) and [inference](how-to/inference.md).
- For the former streaming runner or MLflow integration, see
  [LLM serving](how-to/serving.md#migrate-the-legacy-llm-service) and
  [MLflow migration](how-to/mlflow.md).
