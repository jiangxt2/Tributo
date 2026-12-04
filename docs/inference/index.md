# Inference

Tributo separates bounded batch inference from long-running online serving.
Both paths prefer validated model bundles over raw model paths.

```{toctree}
:maxdepth: 1

key-concepts
../how-to/inference
../how-to/serving
../how-to/explainability
```

Batch inference reads a bounded dataset, reuses the model across batches, and
writes predictions through a result sink. Online inference serves an eligible
Bundle through Ray Serve. The [end-to-end case](../examples/end-to-end.md)
compares batch and HTTP predictions from the same model.

See the generated
[Inference and serving API](../reference/api/inference-serving.md) for public
signatures and stability labels.
