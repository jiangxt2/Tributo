# Migration guide

Use these paths when updating a configuration or caller from an older Tributo
release. See the [version policy](version-policy.md) for release guidance.

## Data configuration

Use `IngestionRequest` and `IngestionGateway` for bounded reads. The typed
source config accepts built-in `type/path/dialect` fields or the explicit
`provider/uri/options` shape. See the [read guide](../data/user-guides/read-data.md)
for examples.

- Replace `DataConnector` reads with the Gateway and writes with
  `WriteRequest` and `WriteGateway`.
- Replace flat dictionary loader calls with
  `load_ray_dataset_from_source()` or an explicit `IngestionRequest`.
  The old `load_ray_dataset_from_config()` path converts input for the same
  Gateway. Unset `TRIBUTO_DATA_BACKEND=legacy`; it selects the same path.
- Third-party sources used through the Gateway implement Provider planning and
  install a matching Ray Binding. See [data contracts](../adr/001-data-and-bundle-contracts.md).
- See [Lance migration](../data/index.md#lance-migration) for removed routes and
  ignored Parquet output fields.

## Training and inference

- Use [portable algorithm execution](../how-to/training.md) for training.
- Use [`InferenceRequest`](../how-to/inference.md) for batch inference.
- See the [serving guide](../how-to/serving.md#migrate-the-legacy-llm-service)
  and [MLflow migration guide](../how-to/mlflow.md) for removed integration paths.

## Bundle export

Use `tributo.exporting` and `tributo.integrations.exporters` in place of
`tributo.training.exporters`, and import `ExportSourceProvider` in place of
`SourceProvider` from `tributo.exporting.protocols`. Read existing Bundles with
`BundleReader` and verify the [supported manifest versions](version-policy.md#manifest-schema-version)
before updating the reader in a deployment.
