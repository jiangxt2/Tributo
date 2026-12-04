(developer-guide)=
# Development and extensions

Tributo keeps planning, data movement, execution, and publication contracts
separate. New integrations should implement the relevant protocol instead of
adding technology-specific branches to the CLI or pipelines.

Review the [architecture guide](../architecture/index.md) before changing
framework boundaries, and the [security guide](../security/index.md) before
changing credentials, artifacts, streaming, or publication behavior.
The [test execution policy](testing.md) defines CI-safe, scheduled, external,
and quarantined suites.

```{toctree}
:maxdepth: 1

documentation
../architecture/index
../integrations/index
../how-to/custom-distributed-algorithms
testing
```

## Local checks

Install the project development environment:

```bash
uv sync --extra dev --locked
```

Run the normal unit suite:

```bash
python3 scripts/ci_test_plan.py run --suite unit
```

## Documentation checks

Follow the [documentation build guide](documentation.md#build-the-documentation)
for strict HTML, spelling, real API imports, and external links.
