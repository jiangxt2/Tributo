# Architecture decision log

This page records decisions that explain the current architecture. The
[support matrix](../reference/support-matrix.md) records verified runtime paths.

| Decision | Implication |
|----------|-------------|
| Use a single bounded ingestion gateway and native engine bindings | Training and inference share Provider planning. Ray Data or an installed integration owns physical reads and writes. |
| Keep unbounded streaming outside the core SDK | An external connector owns message consumption, offsets, replay, and delivery. |
| Expose owned local and cluster Ray execution | Algorithms declare their supported distribution strategy and runtime profile. |
| Use versioned entry-point descriptors | Provider and Binding discovery stays scoped to compatible installed extensions. |
| Remove built-in Hive and Lance integrations | External tasks select their own integration. See the support matrix and the [Lance migration guide](../data/index.md#lance-migration). |

Record later decisions in the implementation PR or the relevant architecture
page. Keep evidence and rationale close to the contract they affect.
