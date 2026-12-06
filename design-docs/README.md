# Design notes

Describe ordinary changes in the implementation pull request. A short design
note can help when a change affects persisted data, known downstream users,
or behavior that is difficult to roll back.

- **Problem**. Describe the observed behavior and the use case.
- **Design**. Explain what changes and why.
- **Impact**. Identify affected callers, stored data, or operational behavior.
- **Validation**. Describe how to verify the change and recover when relevant.

Keep durable decisions with the relevant [architecture documentation](../docs/architecture/index.md).
Use the [support matrix](../docs/reference/support-matrix.md) for verified
capabilities. Existing proposals retain their original context.
