# API and CLI

Use the Python API reference to look up public classes and functions.
Use the CLI reference to look up commands and options.

## Choose a reference

- Use the CLI reference for job submission, status, logs, algorithms, Tune,
  and serving commands.
- Use Core API for `TributoClient`, `JobConfig`, and job errors.
- Use Data API for ingestion requests, data handles, transforms, and writes.
- Use Algorithms and training API for algorithm selection and execution.
- Use Model lifecycle API for Bundle export, publication, and reading.
- Use Inference and serving API for batch requests and online deployments.
- Use Extension API when implementing a supported integration.

Each Python reference lists the public signatures and their stability. Check
the [support matrix](support-matrix.md) for execution and format boundaries.

```{toctree}
:maxdepth: 1

CLI reference <../cli>
Core API <api/core>
Data API <api/data>
Algorithms and training API <api/algorithms-training>
Model lifecycle API <api/model-lifecycle>
Inference and serving API <api/inference-serving>
Extension API <api/extensions>
```
