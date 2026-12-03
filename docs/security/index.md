# Security

Tributo treats credentials, bundle integrity, untrusted model artifacts, and
stream-processing offsets as explicit security boundaries. Explainability
reference data and result materialization also require explicit
access, retention, and credential domains.

## Prepare a deployment

Provide credentials through runtime identity, environment variables, or
configured storage profiles. Keep credentials out of source URIs, plans, and
logs. Grant each data source, model store, and result destination only the
access needed by its workers.

Use a Bundle URI and role to load a model. The Bundle reader checks the
manifest and artifact digests before use. For the supported model formats
and deployment boundaries, see the
[support matrix](../reference/support-matrix.md#bundle-and-inference).

The [security threat model](threat-model.md) details trust boundaries and
operational responsibilities for data, models, and execution.

```{toctree}
:maxdepth: 1

threat-model
```
