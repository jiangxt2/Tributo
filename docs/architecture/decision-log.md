# Architecture decision log

> Historical decisions below describe their original context. The current data path uses Ray.

Purpose: Record every Go/No-Go decision for condition tracks, including timing,
evidence, and maintainer determination. Each track is re-evaluated when its
trigger condition is met.

## How Decisions Are Made

| Attribute | Value |
|-----------|-------|
| Decider | Tributo maintainers (@jiangxt2 for v1.0.0) |
| Evidence required | Measurable signal, not opinion (see per-track criteria) |
| Decision format | `GO` / `NO-GO` with date, evidence summary, and link to supporting data |
| Re-evaluation | At trigger events listed below; also on request from any contributor |
| Record location | This file, in the track's section |

## Condition Tracks

### Dual-engine bounded ingestion

| Date | Decision | Evidence | Decider |
|------|----------|----------|---------|
| 2026-08-05 | **GO — alpha vertical slice** | Explicit Ray Data/Daft Gateway, Local/S3 Parquet Bindings, versioned ETL, typed handles, version evidence, and shared Conformance; all other source modules remain unsupported until their own gates pass | @jiangxt2 |
| 2026-08-06 | **GO — architecture implementation candidate** | One Gateway execution path; four-part Binding identity and descriptor discovery; real Local/MinIO Conformance for Parquet, CSV, Iceberg, and Lance; real PostgreSQL dual-engine Conformance. HDFS, Hive, ClickHouse, and Doris support claims remain blocked on their infrastructure/external-package gates | @jiangxt2 |
| 2026-08-07 | **GO — review corrections** | Raw SQL is explicitly outside the built-in executable contract; Ray PostgreSQL parallel requests fail closed; Iceberg S3 precedence and empty-table schema behavior are tested; third-party open-only Providers remain a warned Ray-adapter exception and are never a Gateway fallback | @jiangxt2 |
| 2026-08-07 | **GO — bounded-source extension contract frozen** | Provider and Binding discovery are symmetric and versioned; Provider-declared projection/path semantics remove consumer source branches; TableScan and Binding constraints cover Hive catalog tables backed by Parquet, ORC, or Iceberg. New bounded sources inside the Ray/Daft contract may add plugins and tests but cannot change Training, Inference, or Graph call chains | @jiangxt2 |
| 2026-08-14 | **GO — native Lance write delegation** | Tributo owns only the WriteGateway control plane. Ray Lance writes use the stable `tributo.ray.lance` Binding and `lance_ray.write_lance(stream=False)`; Daft uses `DataFrame.write_lance`. The Tributo fragment/commit writer is removed, and a future `Dataset.write_lance` adoption is confined to the existing Ray Binding | @jiangxt2 |
| 2026-08-25 | **GO — Ray HiveServer2 vertical slice** | The built-in `tributo.hive` Provider and `tributo.ray.hive` Binding delegate structured projection reads to locked `ray-hive==1.0`. The real Hive 4.2.0 Data Ingestion Gate verifies an ORC-backed fixture on a Ray worker together with Iceberg-on-MinIO; this does not claim native ORC/HDFS, Daft Hive, raw SQL, or writes | @jiangxt2 |
| 2026-11-29 | **GO — remove built-in Hive support** | Remove the `ray-hive` Provider, Binding, runtime dependency, and dedicated test infrastructure. Future adoption of Ray Data `read_hive` requires separate compatibility review; this supersedes the 2026-08-25 decision. | @jiangxt2 |
| 2026-11-29 | **GO — remove built-in Lance support** | Retire the Lance providers, write bindings, inference sink, and vector-index workflows; user-owned jobs can use Ray Data or other independent integrations. This decision supersedes the 2026-08-14 Lance write delegation. | @jiangxt2 |

These decisions do not authorize a custom Reader, automatic engine routing, or
support claims based only on configuration enums or adapter presence. They
record the architectural scope and evidence boundary for the data portion of
Gate A; the original alpha decision did not imply a stable-contract freeze.

### Transform Pushdown Optimization (D4)

The ingestion path may translate versioned Transform IR into engine-native
residual operations for correctness. This track governs performance pushdown
claims only; it does not block the conservative residual compiler.

**Trigger**: D1+D2 is merged AND at least one production `DataSourceProvider`
has a benchmarked pushdown path.

**Decision criteria**:
- A benchmark script exists that measures (a) full Ray Data read, (b) Daft
  pushdown + residual, against the same dataset.
- The pushdown path shows ≥ 20% wall-clock improvement on ≥ 10 GB datasets, OR
  ≥ 2× reduction in data transferred.
- Residual transform correctness is verified by output equivalence test.

| Date | Decision | Evidence | Decider |
|------|----------|----------|---------|
| 2026-08-02 | **NO-GO** | D1+D2 not yet merged; no production Provider exists | @jiangxt2 |

### Data-volume / Multi-worker (T3 Distributed extension)

T3 Core is an unconditional reliability baseline and does not require a
Go/No-Go decision. It owns single-worker batch/worker memory budgets,
input-size validation and fail-fast before unbounded materialization. This
decision track applies only to the distributed extension.

**Trigger**: D1+D2, T1 and T3 Core are merged AND at least one real task exceeds
the declared single-worker safe capacity.

**Decision criteria**:
- A specific task OOMs on a single worker, OR a user reports a training job
  that requires > 16 GB worker memory, OR multi-GPU user requirement is
  documented with a concrete workload.
- The safe capacity is `min(worker_memory * 0.7, 16 GB)` for single-worker
  training per the T3 Core memory budget config.
- `pd.concat` of full `iter_batches` exceeding this limit is the
  signal — not speculation about future scale.

| Date | Decision | Evidence | Decider |
|------|----------|----------|---------|
| 2026-08-02 | **NO-GO** | No reported OOM; no multi-GPU user requirement documented | @jiangxt2 |
| 2026-08-13 | **GO** | Maintainer changed product requirements: Tributo now provides local and Kubernetes Ray execution, real DNN/PU multi-worker training, framework-native XGBoost, and constrained MapReduce/collective/framework-native algorithm extension. This later, more specific decision supersedes the blocking effect of the 2026-08-02 entry while preserving its historical rationale. | @jiangxt2 |

### Plugin Platform (PL1+PL2)

**Trigger**: A1 AND D1+D2 AND E1 are merged AND at least one third-party
package registers a Tributo entry point outside the `tributo` package itself.

**Decision criteria**:
- A package published on PyPI (not a local editable install) declares
  `[project.entry-points."tributo.*"]`.
- OR multiple independent teams maintain Tributo extensions in separate repos.
- The existing `discover_*_plugins()` functions in `plugin.py` are NOT
  considered third-party consumers — they are built-in discovery for the
  framework's own integrations.

| Date | Decision | Evidence | Decider |
|------|----------|----------|---------|
| 2026-08-02 | **NO-GO** | Zero third-party packages registered on PyPI with Tributo entry points | @jiangxt2 |

### Streaming (S0/S1/S2)

> **Status: Superseded (2026-09-16).** The entries below preserve the retired
> Tributo Kafka/`StreamSource` decision history and are not current product or
> API support claims. Future unbounded connectors require a separate ADR.

**Historical S0 status**: The unconditional fail-closed safety baseline was
delivered on 2026-08-03: commit failures retained pending offsets for retry,
poisoned records stopped the source instead of being skipped, and an
uncommitted batch blocked further polling. The retired `StreamSource` contract
tests were added in `tests/streaming/`. S1/S2 remained NO-GO (see table below).

**Historical trigger**: A0 was complete AND a Kafka source ran continuously for
≥ 24 hours in a production or equivalent pre-production environment.

**Historical decision criteria**:
- A `StreamSource` consumer ran for ≥ 24 hours without manual intervention.
- OR a user reported a specific Kafka consumption issue (offset loss, poison
  message, commit failure) that required S1/S2 fixes.
- Passing the existing `kafka_source.py` unit tests was NOT sufficient — the
  Go required demonstrated production load.

| Date | Decision | Evidence | Decider |
|------|----------|----------|---------|
| 2026-08-02 | **NO-GO** | No production Kafka workload; existing tests are unit-level only | @jiangxt2 |

## Re-evaluation Log

When a condition track's trigger fires, update the track's table above with a
new row and document the evidence here.

### Template

```markdown
## YYYY-MM-DD: <Track> Re-evaluation

**Trigger event**: <description>
**Evidence**: <link to benchmark results, user report, or package>
**Decision**: GO / NO-GO
**Rationale**: <1-3 sentences>
**Next steps**: <if GO: create PR; if NO-GO: what would change the decision>
```

<!-- END -->
