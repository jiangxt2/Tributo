# Test execution policy

Tributo separates fast repository checks from environment-owned integration
validation. The policy follows Ray's practical split between small pull-request
tests, budgeted scheduled shards, and explicitly owned external suites. A test
is never promoted into GitHub Actions merely because it is named an
integration test; its dependencies, runtime, evidence, and cleanup contract
must be bounded first.

The authoritative inventory is `ci/test-suites.json`.
`scripts/ci_test_plan.py` validates that inventory, selects affected suites,
and is the only entry point used by the PR and nightly test matrices.

## Execution tiers

| Tier | Purpose | GitHub Actions behavior |
| --- | --- | --- |
| `ci_fast` | Unit tests and small self-owned contracts | May run on PR, push, and merge queue events within a 12-minute suite budget |
| `ci_scheduled` | Broader optional-dependency regression shards | May run only from the scheduled workflow; each shard has a 10-minute execution budget |
| `manual_external` | Docker, Ray Jobs, multi-worker, database, model-download, or other environment-owned validation | Reported as external evidence and excluded from automatic CI. The manual GitHub Actions workflows below cover specific suites. |
| `quarantine` | Tests without a reliable lifecycle, deterministic fixture, or accountable owner | Reported when affected and excluded from all automated execution |

The scheduled shard budgets sum to 30 minutes. Workflow timeouts are larger
only to allow checkout and locked dependency preparation; the suite runner
enforces the narrower test-command budget itself.

The `log-reporting-local` and `log-reporting-cluster` suites are manual-only.
Run local checks with
`python -m pytest tests/reporting tests/tools/test_reporting_it.py -m manual_it`.
See [Lifecycle log reporting](../operations/log-reporting.md) for the
external Collector/Doris/Ray validation command. Neither suite runs in
GitHub Actions.

The `xgboost-explainability-dispatch` suite runs through the manual
[XGBoost Explainability E2E workflow](../../.github/workflows/xgboost-explainability-e2e.yml).
It uses the existing Docker Ray cluster and a locked XGBoost environment to
compare persisted exact and approximate attributions with native Booster
contributions for models with two or three classes. It reads the published
Parquet and receipt, fails on skipped cases, and uploads the JUnit report and
diagnostics. The 30-minute command budget includes runtime setup and testing.
The suite remains `manual_external` and uses the same test module as the
full explainability suite.

To run the same selection with a prepared Docker environment, use
`./scripts/run_inference_it.sh --suite xgboost-explainability`.

## Selection and fallback

Changed paths are evaluated against the manifest's ordered path rules. The
first matching rule supplies the affected domains, and suites select those
domains or declare exact trigger paths. This makes precedence easy to review and
avoids multiple workflow-local path maps.

Selection fails safe:

- A merge-queue event selects every `ci_fast` suite.
- An unknown path or unresolved Git diff selects every `ci_fast` suite and
  reports every external and quarantined suite for review.
- A documentation-only change runs the policy and documentation suites without
  installing or running the unit matrix.
- A source or test-policy change selects the relevant bounded suites and emits
  an external-validation impact report in the job summary.

The impact report is a validation-ledger requirement, not authorization to run
its commands. External suites still require an approved environment and the
project's long-running-test discipline.

## Marker policy

The manifest assigns collection-time execution markers through
`tests/conftest.py`:

- `ci_safe` identifies a bounded integration contract that may run in CI.
- `manual_it` identifies an external suite excluded from automatic CI selection.
- `quarantine` identifies a test excluded from automation; quarantined tests
  also receive `manual_it`.

The repository default deselects `manual_it` and `quarantine`. The manifest
audit and controlled runner prevent every automated suite from selecting
either marker, including the policy suite, which uses an exact audited target
rather than a marker expression. The PR unit suite additionally excludes
`ci_safe` and `s3_contract`. In PR CI, bounded local integration contracts and
S3 cases run once in their dedicated Python 3.12 shards instead of being
repeated by both unit Python versions. Nightly scheduled suites may
intentionally exercise the same cases again as part of broader regression
coverage. The manifest runner rejects a request to execute either non-CI tier
before starting a subprocess.

Some modules contain both ordinary unit cases and marker-selected bounded
contracts. Such a module keeps its default owner, while the manifest must name
exactly one controlled CI suite whose argument list selects the governed
marker. This shared-selector rule currently applies to `s3_contract`; it
prevents duplicate execution without forcing unrelated unit cases into the S3
shard.

Existing semantic markers such as `integration`, `distributed`,
`ray_runtime_env`, `minio_compat`, and `tributo_walking_skeleton` remain useful
for describing test behavior. They do not independently authorize CI
execution.

## Required evidence

Every suite declaration records:

- one accountable owner and one execution tier;
- a structured argument list rather than a shell command string;
- test ownership and impact paths;
- required infrastructure and locked dependency extras;
- a hard execution budget;
- a log or result-evidence contract;
- the reason for its current tier.

Automated suites must use the exact controlled `python -m pytest` entry point.
The audit and the runner both reject arbitrary programs and shell entry points
before dependency preparation or test subprocess creation.

All `scripts/run_*_it.sh` entry points must have exactly one
`manual_external` owner. Integration-sensitive test modules must have an
explicit owner; ordinary unit modules use the one declared default owner. A
governed shared marker must instead have exactly one controlled selector in
the manifest.

Required CI-safe suites cannot silently pass by skipping. Suites marked
`forbid_skips` emit XML test evidence, and the runner fails if required tests are
missing or skipped. Infrastructure absence is therefore either a suite failure
or a reason to classify the suite as external, never green evidence.

## Local checks

Audit the inventory, budgets, markers, path rules, and workflows without
installing project dependencies:

```bash
python3 scripts/ci_test_plan.py audit
```

Inspect the PR plan for explicit changed paths:

```bash
python3 scripts/ci_test_plan.py plan \
  --event pull_request \
  --mode pr \
  --changed-path src/tributo/data/reader.py
```

Run a CI-authorized suite through its locked environment and hard budget:

```bash
python3 scripts/ci_test_plan.py run --suite policy --prepare
```

Run the combined local checks when the change needs broader static
validation:

```bash
uv run --locked --no-sync python scripts/pr-precheck.py
```

Do not call `run` for an external suite. Use the lifecycle-owned command shown
in the impact report only after recording the suite in the long-running test
ledger and obtaining any required Docker or infrastructure authorization.

## Focused PR checks

Run the following command from the repository root after preparing the locked
development environment. Use a current local reference to the PR target branch.

```bash
uv run --locked --no-sync python scripts/pr-precheck.py --focused --base origin/master
```

The default command runs static checks, including spelling when its inputs
change. The `--focused` option also prints the planned CI suites and runs
selected local tests once. The plan includes changes since the merge base,
local edits, removed files, and new files that Git does not ignore.
It does not start CI jobs or external services.

Both modes check the root lock file. Changes to `pyproject.toml`,
`server/pyproject.toml`, or `server/uv.lock` also trigger
`uv lock --project server --check --offline`. The Server lock records the
local SDK's optional dependencies. If it is out of date, run
`uv lock --project server` and review the changes to `server/uv.lock`.

| Changed inputs | Local regression tests |
| --- | --- |
| Built-in algorithms, worker distribution policy, or root `pyproject.toml` | Worker coverage for registered algorithms |
| Shared algorithm input adapters | Ingestion and algorithm input binding |
| Root `pyproject.toml`, `uv.lock`, CPU profiles, or their generation and export tools | CPU profile consistency for Python 3.12 and 3.13 |

Changes to a regression test module also select that module. Worker coverage uses
the installed algorithm entry points. If they differ from the project metadata,
run `uv sync --locked --extra dev` with any required extras and retry.
A failed check returns a nonzero exit status. Run other affected tests and
documentation builds separately.

## Adding or moving a test

When a new test needs only the default unit environment, no explicit manifest
entry is required. Add an explicit suite owner when the module name or path is
integration-sensitive, when it declares a governed marker, or when it has a
distinct environment or evidence contract.

Before assigning `ci_fast` or `ci_scheduled`, verify all of the following:

- the test owns every service it starts and uses no shared fixed port;
- dependencies are locked and require no external credentials or model
  download;
- the suite is deterministic, bounded, and produces traceable failure
  evidence;
- cleanup is exact-project scoped;
- the declared budget is representative and enforced by the runner;
- the workflow contains no direct test-path or external-runner bypass.

If any condition is not met, use `manual_external` with a lifecycle-owned
runner, or `quarantine` with a concrete reliability rationale. Update the
manifest first; the policy tests will reject orphaned modules, duplicate
owners, IT runners without owners, forbidden CI infrastructure, and workflow drift.
