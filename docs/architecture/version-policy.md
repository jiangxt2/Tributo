# Version policy

How Tributo handles versioning across the Python package, public API compatibility,
Bundle Manifests, and Plugin contracts.

## Package Version (SemVer)

Tributo follows [Semantic Versioning 2.0.0](https://semver.org/).

| Version component | When to increment |
|------------------|-------------------|
| **Major** (X.0.0) | Breaking change to an existing public compatibility commitment |
| **Minor** (0.X.0) | New feature or public API change consistent with existing compatibility commitments |
| **Patch** (0.0.X) | Bug fix; internal refactor with no API change; dependency version bump within declared range |

Current version: **2.4.0.dev0** (as declared in `pyproject.toml`).

`pyproject.toml` is the authoritative source. README, Docker, CI, and lock
files must be verified against it whenever the version changes.

### Development and release branches

Formal releases use SemVer numbers. Python development versions use the
[PEP 440 development-release format](https://packaging.python.org/en/latest/specifications/version-specifiers/#developmental-releases).
`master` declares `2.4.0.dev0` for ongoing development. The `tributo-2.3.0`
tag identifies the exact validated commit for the `2.3.0` release. A development
version does not determine whether the next published release is a patch or a
minor version.

Release branches start from an explicitly reviewed commit. Their formal-version
changes are not merged back into `master`. Patch releases start from the
appropriate release snapshot and receive selected fixes rather than all new
master features.

README and installation examples distinguish the published source tag from
the development checkout. Update the mainline's published installation entry
only after the corresponding GitHub source release and PyPI package exist.

## Public API compatibility

Public API documentation is generated from `@PublicAPI`. Describe supported
behavior in the relevant API or task guide and record execution evidence in the
[support matrix](../reference/support-matrix.md). Existing compatibility
commitments continue to apply to their documented operations and configurations.
Legacy maturity metadata is accepted for compatibility and carries no new
support claim.

For a breaking change to a released public API, record the affected
behavior and available replacement or migration steps in the release notes.
Choose any transitional support based on known consumers and the impact of
the change.

## Manifest Schema Version

`ExportManifest.schema_version` is an **integer** independent of the Tributo
package version.

The built-in reader supports manifest versions **1** and **2** and rejects
unregistered versions with a list of supported versions. Tributo writes
**v1** for Bundles without an `explainability` descriptor and **v2** for
Bundles that include one.

Readers must support the two preceding schema versions where they exist.
Maintain read compatibility for two schema versions or two Tributo minor
versions, whichever is longer.

When evolving the schema, verify this compatibility and check that the writer
declares the schema it emits. Changes to required fields, field semantics, or
digest interpretation need explicit version handling.

## Plugin API Version

Plugin contracts use `api_version` (integer), independent of both the package
version and the Manifest schema version.

| Contract | Current `api_version` | Defined In |
|----------|----------------------|-----------|
| `ModelExporter` | 2 | `exporting/protocols.py` |
| `ExportValidator` | 1 | `exporting/protocols.py` |
| `ExportSourceProvider` | 1 | `exporting/protocols.py` |
| `ModelFactory` | 1 | `exporting/protocols.py` |
| `ModelFlavor` | 1 | `integrations/` |
| Bounded-ingestion Provider descriptor | 1 | `data/provider_plugins.py` |
| Bounded-ingestion Binding descriptor | 1 | `data/binding_plugins.py` |
| Distributed algorithm descriptor | 1, 2 | `algorithms/api/descriptor.py`; v2 requires explicit contract bindings |
| DistributionSpec | 1 | `algorithms/api/distribution.py` |
| ExecutionReceipt | 1 | `algorithms/api/execution.py` |
| Trainer entry points | N/A (not versioned) | `plugin.py` |

### Plugin Compatibility Rules

- `api_version` is **exact-match** — a plugin declaring `api_version=1` is
  only loaded by a framework that expects `api_version=1`.
- When a protocol changes incompatibly, the framework increments its expected
  `api_version`. Old plugins are rejected with a diagnostic message stating
  the required version.
- The framework MAY support multiple `api_version` values concurrently during
  a transition period (e.g., accept both v1 and v2 plugins). This requires
  explicit code — the default is single-version.
- Bounded-ingestion Provider descriptors declare an exact plugin distribution
  version plus a Tributo version specifier. Binding descriptors declare an exact
  plugin distribution version and an engine version specifier. Discovery
  rejects incompatible descriptors, isolates the bad entry point, and never
  replaces an already registered route.
- Distributed algorithm descriptors declare an exact installed package version,
  a Tributo package compatibility range, and an exact descriptor API version.
  Discovery also verifies inheritance from the strategy named by
  `DistributionSpec`; a failing package remains diagnostic-only and is not
  partially registered.
- Older unversioned plugin groups retain their existing behavior. They do not
  inherit the stronger guarantees of bounded-ingestion or distributed-algorithm
  descriptor discovery.

### Core development-version matching

Provider registration, distributed algorithm descriptor validation, offline
algorithm Bundle validation, and support-evidence matching share one Core
version rule. An explicitly selected Core development version may match its
declared range. The full version remains subject
to PEP 440 bounds, exact pins, and exclusions; it is not converted into the
corresponding formal release.

For `1.4.0.dev0`, `>=1,<2` matches, while `<1.4`, `>=1.4`, `==1.3.0`, and
`!=1.4.*` do not. Formal versions retain the default matching behavior.
Release candidates and beta versions require permission in their version
specifier; this rule does not automatically admit them.

Plugin package versions, descriptor API versions, Wheel digests, and support
evidence identity remain strict. Matching a development version does not award
execution support, change the version recorded in evidence, or certify a
different Core/Wheel combination. Ray and Python version checks retain
their independent policies. Development installations must select Core source
or a Core Wheel explicitly; this runtime rule does not change package-index
resolution.

### Plugin discovery

Plugin groups use separate `importlib.metadata.entry_points()` loaders.
Bounded ingestion discovers Provider and Binding descriptors lazily.
`TRIBUTO_PLUGINS` controls selective loading for supported groups.

## Dependency Version Policy

- **Ray**: Core declares a minimum version. CI checks the baseline and a newer
  version against public APIs and binding contracts; distributed execution and
  optional integrations have their own validated profiles. Ray's own SemVer does
  not guarantee Train/Data/Serve API stability across minor versions.
- **PyIceberg**: Constrained to `>=0.11.1,<0.12.0`. Built-in Iceberg bindings
  select `PyArrowFileIO`; named profiles are materialized into its public S3
  properties and alternative FileIO implementations fail closed.
- **Core dependencies** (pydantic, click): Lower-bound only (`>=X.Y.Z`),
  trusting their SemVer.
- **Optional dependencies** (onnxruntime, xgboost, torch, transformers):
  Lower-bound with upper-bound where known incompatibilities exist.
- **Lock file**: `uv.lock` is committed to the repository and regenerated on
  any dependency change.
- **Transitive-only dependencies** (PyMySQL, ConnectorX): Declared as optional
  extras; imported at runtime with `ModuleNotFoundError` → install hint.

### Maintaining the runtime baseline

SDK defaults and installation hints use the baseline in
`src/tributo/_common/runtime_versions.json`; general data bindings accept the
declared minimum range. Ordinary test fixtures read `uv.lock` independently;
tests compare the lock and dependency declarations with the baseline.
Compatibility boundary tests and source audit notes keep
their explicit versions and require review during an upgrade.

Image builders share pinned base image inputs from
`tools/tributo-runtime-full.json`. Managed IT profiles select their package
checks from `uv.lock`; they do not repeat package version numbers. Use the
repository builders, which supply the required Docker build arguments
and named contexts. Shell runner version files remain explicit inputs for
their separate integration suites.

For an upgrade, update the SDK baseline, dependency declarations and lock,
image inputs, and affected shell runner inputs. Review the
[installation requirements](../getting-started/installation.md),
[support matrix](../reference/support-matrix.md), compatibility tests, and
source audit notes against the new validation evidence. General guides link
to those references; historical recipes retain the versions actually tested.

### Data dependency upgrade gates

- Ray 2.59.0 still accepts Iceberg `row_filter` and `selected_fields`, but both
  reader arguments are deprecated. Before adopting a Ray release that removes
  these arguments for Iceberg, move filtering and projection to the replacement
  public Dataset APIs and rerun local/S3, empty-table, and Ray Iceberg
  Conformance before updating the locked runtime baseline.
- A PyIceberg range change must rerun named-profile, session-token, path-style,
  FileIO rejection, empty-table, and MinIO Iceberg tests. Tributo must not
  support a second FileIO by inheriting backend-specific string semantics;
  that requires a separately declared and tested Connector/Binding.
- The SDK requires `pyarrow>=23.0.1`. The ClickHouse extra requires `ray-clickhouse>=2.0`
  because 1.2 requires PyArrow below 20. Both Doris extras require `ray-doris>=2.0`.
  These minimums apply to master and release branches. Raise them only when
  required APIs or fixes justify a change.
  SDK bindings record installed versions and retain
  driver/worker consistency checks; exact versions and hashes belong to the
  locked test/image environment. A lower bound does not certify every future
  release. Known incompatible versions require an evidence-based exclusion or
  upper bound.

<!-- END -->
