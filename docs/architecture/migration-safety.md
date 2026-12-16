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
- Migrate callers of the former flat dictionary loaders and remove the former
  backend selector from job environments. See the
  [flat source migration guide](../data/user-guides/read-data.md#migrate-legacy-flat-source-configuration).
- Third-party sources used through the Gateway implement Provider planning and
  install a matching Ray Binding. See [data contracts](../adr/001-data-and-bundle-contracts.md).
- See [Lance migration](../data/index.md#lance-migration) for removed routes and
  ignored Parquet output fields.

## Training and inference

- Use [portable algorithm execution](../how-to/training.md) for training.
- Use [`InferenceRequest`](../how-to/inference.md) for batch inference.
- Use [Ray Data preprocessing](../how-to/training.md#configure-ray-data-preprocessing)
  for new pipelines. Existing Torch jobs using `PreprocessingSpec` and
  legacy fitted Bundles retain their original training and batch scoring
  semantics. Keep the recorded digest and column order for prepared
  features. When migrating a pipeline to Ray Data, compare the resulting
  category, missing-value, and scaling behavior before republishing.
- For Bundles with fitted preprocessing, use a standalone
  [`InferenceRequest`](../how-to/inference.md#supply-preprocessing-when-required)
  in place of `PostTrainingInferenceAction` for batch scoring. Use the
  [Bundle-backed HTTP or gRPC deployment](../how-to/serving.md#serve-a-bundle-with-fitted-preprocessing)
  for online scoring with Ray Data preprocessing. Existing `IdentityPredictor`
  deployments can still score raw inputs with their saved feature state.
- See the [serving guide](../how-to/serving.md#migrate-the-legacy-llm-service)
  and [MLflow migration guide](../how-to/mlflow.md) for removed integration paths.

## Bundle export

Use `tributo.exporting` and `tributo.integrations.exporters` in place of
`tributo.training.exporters`, and import `ExportSourceProvider` in place of
`SourceProvider` from `tributo.exporting.protocols`. Read existing Bundles with
`BundleReader` and verify the [supported manifest versions](version-policy.md#manifest-schema-version)
before updating the reader in a deployment.
