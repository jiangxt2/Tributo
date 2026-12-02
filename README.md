# Tributo

<p align="center">
  <strong>Ray-native machine learning SDK for distributed data, training, model bundles, and inference.</strong>
</p>

<p align="center">
  <a href="https://github.com/jiangxt2/Tributo/releases/latest"><img src="https://img.shields.io/github/v/release/jiangxt2/Tributo?display_name=tag&amp;sort=semver" alt="GitHub Release"></a>
  <a href="https://github.com/jiangxt2/tributo/actions/workflows/pr-test-suite.yml"><img src="https://github.com/jiangxt2/tributo/actions/workflows/pr-test-suite.yml/badge.svg" alt="CI"></a>
  <a href="https://tributo.readthedocs.io/en/latest/"><img src="https://readthedocs.org/projects/tributo/badge/?version=latest" alt="Documentation"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%20%7C%203.13-blue" alt="Python versions"></a>
  <a href="https://github.com/jiangxt2/tributo/blob/master/LICENSE"><img src="https://img.shields.io/github/license/jiangxt2/tributo" alt="License"></a>
</p>

Tributo validates machine learning requests, selects registered implementations,
and publishes verifiable model bundles. Ray executes distributed data
processing, training, tuning, and inference.

## Quick start

Install the Tributo 2.0.0 source release with uv and Python 3.12 or 3.13:

```bash
git clone --branch tributo-2.0.0 --depth 1 https://github.com/jiangxt2/Tributo.git
cd Tributo
uv sync --locked --no-dev
```

Run the following with `uv run --locked --no-sync python`. It requires a reachable
Ray Jobs endpoint and a script available to the cluster.

```python
from tributo import TributoClient

client = TributoClient("http://127.0.0.1:8265")
job_id = client.submit(entrypoint="python my_script.py")
print(client.get_status(job_id))
```

For local Parquet reads and writes, follow the
[2.0.0 quickstart](https://github.com/jiangxt2/Tributo/blob/tributo-2.0.0/docs/getting-started/quickstart.md)
or the [development quickstart](https://tributo.readthedocs.io/en/latest/getting-started/quickstart/).

## Documentation

- [Documentation home](https://tributo.readthedocs.io/en/latest/) for component guides and examples.
- [Installation guide](docs/getting-started/installation.md) for PyPI, optional dependencies, and supported Python versions.
- [Algorithm guide](docs/algorithms/getting-started.md) to select dependencies for the official algorithms included in the wheel.
- [Support matrix](https://tributo.readthedocs.io/en/latest/reference/support-matrix/) for verified paths, runtime versions, and limitations.
- [Runtime image guide](https://tributo.readthedocs.io/en/latest/how-to/runtime-images/) for the sealed Ray runtime.
- [Architecture](docs/architecture/system-landscape.md) for the boundary between Tributo, Ray, and external systems.
- [Contributing](CONTRIBUTING.md) for development setup, test selection, and the PR precheck.

## License

Tributo is licensed under [Apache License 2.0](LICENSE).
