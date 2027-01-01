# Agent Instructions for Tributo

## Project scope

Tributo includes a Ray-native machine learning SDK and CLI, Tributo Server
(`server/`), and Tributo Studio (`studio/`). The SDK provides bounded data I/O,
distributed training and tuning, Bundle delivery, batch inference, and online
serving. Use the [SDK product scope](docs/architecture/product-scope.md) and
[support matrix](docs/reference/support-matrix.md) to verify SDK capability and
validation claims. Use JSON for public job configuration. Python and dependency
constraints come from `pyproject.toml` and `uv.lock`.

Studio uses the SDK's algorithm registry and configuration contracts through
Server for algorithm browsing and configuration validation. Use the
[Server and Studio guide](server/README.md) for local setup, deployment modes,
and supported workflows.

## Development and validation

- Prepare the locked development environment with `uv sync --locked --extra dev`.
  Follow the [contribution guide](CONTRIBUTING.md) for code style, public API
  annotations, DCO, and pull requests. Fix underlying type or lint issues and keep
  new code free of warning suppression comments as enforced by the precheck.
- Passing focused local tests for the affected workflow is sufficient for routine
  changes. Use the [SDK testing guide](docs/developer/testing.md) or the Server
  and Studio guide to choose local checks. For Studio UI changes, run the relevant
  frontend tests and include local Server API tests when the API changes. Verify
  the algorithm catalog and configuration editor locally without PostgreSQL or
  a Ray cluster. For Studio changes to local training or inference, exercise the
  affected workflow through a local Ray Jobs endpoint.
- Use the combined precheck or an external infrastructure suite when needed for
  a specific validation objective.
- Use the Ray Jobs API when submitting a managed job directly to an existing Ray
  cluster, including batch training and detached inference. Use the supported
  KubeRay `RayJob` submission path when KubeRay owns the workload lifecycle.
  Use the test suite's declared entry point for cluster-side validation and
  diagnostics.
- Describe the change and its validation in the implementation PR. For changes
  affecting persisted data, known downstream users, or behavior that is hard to
  roll back, document the decision as described in the contribution guide. Record
  the impact and migration options for breaking public API changes in the release
  notes according to the [version policy](docs/architecture/version-policy.md).

## Pre-commit and PR validation

- Review the cumulative changes against the intended PR target. Before committing
  changes to built-in algorithms, worker policy, shared input adapters, SDK
  dependencies, or CPU profiles, run the [focused precheck](docs/developer/testing.md)
  from the synced development environment with `--focused --base <target>`.
- Compare the reported CI plan with existing evidence. Run any additional
  affected checks, including documentation builds and required infrastructure
  tests, through their documented entry points. Reuse results that still cover
  the final changes. Report failures and outstanding checks in the PR.
- Check for conflicts with the latest target branch before opening the PR.

## SDK and CLI parity

The Python SDK and CLI must offer equivalent behavior for supported, serializable
user workflows. The CLI must build on the SDK's public execution path and share
its request, planning, execution, and result contracts. Workflow parity does not
require a CLI flag for every Python parameter.

- Check both interfaces whenever a user-facing feature is added, changed, or
  removed. Provide equivalent entry points for supported local, cluster, and
  other applicable runtimes. Match runtime selection and resource configuration.
- Share configuration models, defaults, validation, algorithm contracts, and
  capability discovery. Keep results, artifacts, metrics, receipts, errors,
  retries, and timeouts consistent. Provide automation-friendly CLI output and
  exit codes.
- Specify runtime ownership, waiting, timeouts, cancellation, and cleanup.
  Support asynchronous submission only when work can continue after CLI exit.
  Define wait timeouts and cancellation separately. Explain how shutting down
  an owned runtime affects running work.
- Test the applicable SDK and CLI behavior and verify semantic equivalence with
  equivalent configurations. Check input roles, optimization objectives, artifact
  loadability, failure categories, and CLI exit codes. Align predictions by row ID
  and compare floating-point values with appropriate tolerances. Run IDs,
  physical layouts, and Bundle bytes can differ. Reuse integration evidence when
  it covers the same behavior.
- Update SDK documentation, CLI help, configuration schemas, and examples
  together. Check parity during design, implementation, and review. A change on
  one interface is complete only when parity is verified or an exception applies.
- Allow exceptions only for capabilities that lack a reasonable CLI
  representation, such as Python callbacks, in-memory objects, or extension
  SPIs, or when an explicit product boundary and a technical rationale justify
  the difference. Document the reason and scope of each exception. Track
  outstanding parity gaps in issues. Address unrelated existing gaps in separate
  changes.

## Architecture boundaries

- Keep the SDK independently installable and releasable. Server and Studio
  build on the SDK's public contracts, and the SDK must remain independent of
  platform components.
- Route bounded reads through `IngestionRequest`, `IngestionGateway`, and the
  provider and binding interfaces. Delegate physical I/O to Ray Data or its native
  integrations. Route writes through `WriteGateway` and inference results through
  `ResultSink`. External streaming connectors own their consumption lifecycle.
- Keep credentials out of data configuration, logs, errors, identifiers, and
  persisted references. Use the [data guide](docs/data/index.md) to check supported
  input forms and source combinations.
- Declare training capabilities through the algorithm catalog and registration
  entry points. Deliver trained models as validated Bundles. Ray Tune trials
  produce metrics and checkpoints. Run formal model delivery separately.
- Use Ray Data for batch inference and Ray Serve for online serving. Validate
  the manifest, roles, flavors, signatures, and artifact digests when loading a
  Bundle. Use existing extension interfaces to integrate external systems.
- Verify public APIs, persistent formats, and extension contracts against source,
  relevant tests, and the [architecture guide](docs/architecture/index.md).
