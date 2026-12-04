(monitoring-and-troubleshooting)=
# Deployment and operations

Use Ray Jobs to submit and monitor cluster workloads. The cluster guide
includes KubeRay submission. Use the runtime image guide to prepare an
image for your execution environment.

For a local run, start with the [quickstart](../getting-started/quickstart.md).
For a distributed workflow, submit work through
[Ray Jobs](../ray-jobs/index.md) or use the
[KubeRay case](../examples/end-to-end.md#submit-the-case-with-kuberay). Store
input data, Bundles, and outputs where the workers can access them.

Use Ray job status and logs to diagnose failures. Preserve job,
run, attempt, bundle, request, and trace identifiers when diagnosing a
distributed workflow.

```{toctree}
:maxdepth: 1

../ray-jobs/index
../how-to/runtime-images
../user-guide/troubleshooting
log-reporting
../user-guide/debug-logging
../security/index
```

Operational errors must not expose storage credentials, database passwords,
tokens, or connection URIs containing user information.
