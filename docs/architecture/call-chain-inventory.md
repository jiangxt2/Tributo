# Call chain inventory

Use this index to find the main data, training, and model delivery entry
points. See the [support matrix](../reference/support-matrix.md) for verified
runtime combinations.

| Path | Entry and execution |
|------|---------------------|
| Bounded read | `IngestionRequest` enters `IngestionGateway`. The Provider produces a logical plan and the Binding opens a Ray Data handle. |
| Bounded write | `WriteRequest` enters `WriteGateway`. The selected Binding writes through Ray Data and returns a receipt. Batch inference uses this path through a `ResultSink`. |
| Training | An `ExecutionRequest` is planned and dispatched to a Ray runtime. The configured algorithm exporter delivers artifacts through `BundleExportService`. |
| Batch inference | `InferenceRequest` resolves the model Bundle, typed data inputs, and result sink. Ray Data executes prediction. |
| Explainability | Batch explainability reads through the data Gateway and uses the Bundle's explainability descriptor to select a supported runtime. |
| Bundle consumption | `BundleReader` resolves the Bundle and validates the manifest and artifacts before the runtime loads the requested role. |
| Plugin discovery | Providers and Bindings use versioned descriptors. Exporter and model flavor plugins use their own entry-point groups. |

`IngestionGateway.describe()` performs static validation.
`IngestionGateway.open()` performs binding selection and creates the native
handle. Keep credentials in runtime options and use
[the data guides](../data/index.md) for configuration and extension entry points.

A pinned `BundleRef` supplies the manifest digest and Bundle ID for identity
verification. A raw URI lets the reader check internal integrity. Use a
`BundleRef` when the consumer must detect replacement by a different
internally consistent Bundle.

See [training](../how-to/training.md), [inference](../how-to/inference.md), and
[model lifecycle](../model-lifecycle/index.md) for task-level examples.
