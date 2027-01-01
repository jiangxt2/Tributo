# Contributing to Tributo

Thank you for contributing! Tributo is a Ray-native machine learning SDK.
Tributo owns execution, model delivery, and the included official algorithm
implementations. Third-party algorithms may be distributed as plugins.

## Getting started

- **Python**: 3.12 or 3.13 (`>=3.12,<3.14`)
- **Package manager**: uv (see `pyproject.toml`)

```bash
git clone https://github.com/jiangxt2/Tributo.git
cd Tributo
uv sync --locked --extra dev
uv run --locked --no-sync pre-commit install --hook-type pre-commit
```

The first `uv sync` may need access to the configured package index. Once the
environment is provisioned, repository checks use only the locked project
environment and do not install tools implicitly.

This prepares development dependencies. Official algorithm implementations are
included in the Tributo Wheel; select their runtime dependencies using the
[algorithm installation guide](docs/algorithms/getting-started.md). Follow the [installation guide](docs/getting-started/installation.md)
to select runtime extras, and retain all required extras when syncing an
environment.

## Development workflow

1. Fork the repository and create a feature branch from `master`.
2. Make your changes and cover the affected behavior with focused tests or checks.
3. Commit with a clear message and `Signed-off-by` line.
4. Open a pull request against `master` and summarize the change and validation.

Use the [test guide](docs/developer/testing.md) to select SDK, CLI, and
documentation checks. For changes to Server (`server/`) or Studio (`studio/`),
see the [local setup and checks](server/README.md) and the
[Platform CI workflow](.github/workflows/platform-ci.yml).

For example, inspect the plan for an installation-guide change:

```bash
python3 scripts/ci_test_plan.py plan --event pull_request --mode pr \
  --changed-path docs/getting-started/installation.md
```

Run the combined local precheck when the change benefits from broader static
checks:

```bash
uv run --locked --no-sync python scripts/pr-precheck.py
```

For changes to built-in algorithms, worker policy, shared input adapters,
dependencies, or CPU profiles, add `--focused --base origin/master` before
committing. Replace `origin/master` with the intended PR target. See the
[test guide](docs/developer/testing.md) for the selected regression tests.

The precheck uses the existing locked environment. CI selects its jobs from
the repository test policy. Run affected tests and documentation checks using
their own entry points.

## Pull request guidelines

- Keep each PR focused on one change.
- Test new or changed behavior.
- Mark public API additions with `@PublicAPI` and describe their behavior and supported scope.
- Follow the PR template (`.github/PULL_REQUEST_TEMPLATE.md`).
- Address failures in the applicable CI checks before merging.

## Design proposals

Describe the design and validation in the implementation PR. If the change
affects stored data, known downstream users, or behavior that is difficult to
roll back, capture the decision in a [short design note](design-docs/README.md)
when it helps review. Record breaking public API changes in the release notes
according to the [version policy](docs/architecture/version-policy.md).

## Code style

We use [ruff](https://docs.astral.sh/ruff/) for linting and formatting.

- Line length: 88
- Docstrings: Google-style
- Type annotations required on all public functions

## Reporting bugs

Use the Bug Report template (`.github/ISSUE_TEMPLATE/bug_report.yml`).
Include the affected component, relevant versions, and steps to reproduce.

## Feature requests

Use the Feature Request template
(`.github/ISSUE_TEMPLATE/feature_request.yml`).

## DCO

All commits must be signed off: `Signed-off-by: Your Name <email@example.com>`.
We follow the [Developer Certificate of Origin](https://developercertificate.org/).
