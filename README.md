<h1 align="center">
  <img src="https://raw.githubusercontent.com/jiangxt2/Tributo/master/docs/images/tributo-logo.svg" width="268" alt="Tributo">
</h1>

<p align="center">
  <strong>Ray-native machine learning SDK for distributed data, training, model bundles, and inference.</strong>
</p>

<p align="center">
  <a href="https://github.com/jiangxt2/Tributo/releases/latest"><img src="https://img.shields.io/github/v/release/jiangxt2/Tributo?display_name=tag&amp;sort=semver" alt="GitHub Release"></a>
  <a href="https://github.com/jiangxt2/tributo/actions/workflows/pr-test-suite.yml"><img src="https://github.com/jiangxt2/tributo/actions/workflows/pr-test-suite.yml/badge.svg" alt="CI"></a>
  <a href="https://tributo.readthedocs.io/"><img src="https://readthedocs.org/projects/tributo/badge/" alt="Documentation"></a>
  <a href="https://github.com/jiangxt2/Tributo/blob/master/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%20%7C%203.13-blue" alt="Python versions"></a>
  <a href="https://github.com/jiangxt2/tributo/blob/master/LICENSE"><img src="https://img.shields.io/github/license/jiangxt2/tributo" alt="License"></a>
</p>

Tributo validates machine learning requests, selects registered implementations,
and publishes verifiable model bundles. Ray executes distributed data
processing, training, tuning, and inference.

![Tributo architecture. Python, the CLI and Studio use the SDK. Ray runs the workloads. Studio keeps metadata separate from data and model storage.](https://raw.githubusercontent.com/jiangxt2/Tributo/master/docs/images/tributo-architecture-dark.svg)

## Local Studio

Use [Studio with Docker](https://tributo.readthedocs.io/en/releases-2.4.0/studio/#run-with-docker) to train on built-in
data and inspect predictions. The CPU image includes the web app, Server,
SDK and local Ray runtime. Studio uses SQLite and starts Ray on demand.

To run directly from a checkout with Python 3.12 or 3.13, uv and Node.js 22.22.2:

```bash
npm --prefix studio ci
npm --prefix studio run build
uv run --project server --locked tributo-server studio --studio-dist studio/dist
```

The image and the default Server installation include four algorithms.
In the checkout, add `--extra full` before
`tributo-server studio` for all nine. Each has a local Covertype example.

[Use your own CSV or Parquet data](https://tributo.readthedocs.io/en/releases-2.4.0/studio/#train-on-your-own-data)
to prepare separate inputs, train a classifier and download predictions.

![Studio prediction from an independent customer holdout](https://raw.githubusercontent.com/jiangxt2/Tributo/master/docs/images/studio-holdout.png)

## SDK quick start

Install the Tributo 2.4.0 source release with uv and Python 3.12 or 3.13:

```bash
git clone --branch tributo-2.4.0 --depth 1 https://github.com/jiangxt2/Tributo.git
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
[quickstart](https://tributo.readthedocs.io/page/getting-started/quickstart/).

## Documentation

- [Documentation home](https://tributo.readthedocs.io/) for release guides and examples.
- [2.4.0 release documentation](https://tributo.readthedocs.io/en/releases-2.4.0/) for the published version.
- [Installation guide](https://tributo.readthedocs.io/en/releases-2.4.0/getting-started/installation/) for PyPI, optional dependencies, and supported Python versions.
- [Algorithm guide](https://tributo.readthedocs.io/en/releases-2.4.0/algorithms/getting-started/) to select dependencies for the official algorithms included in the wheel.
- [Support matrix](https://tributo.readthedocs.io/page/reference/support-matrix/) for verified paths, runtime versions, and limitations.
- [Runtime image guide](https://tributo.readthedocs.io/page/how-to/runtime-images/) for the sealed Ray runtime.
- [Architecture](https://tributo.readthedocs.io/en/releases-2.4.0/architecture/system-landscape/) for the boundary between Tributo, Ray, and external systems.
- [Contributing](https://github.com/jiangxt2/Tributo/blob/master/CONTRIBUTING.md) for development setup, test selection, and the PR precheck.

## License

Tributo is licensed under [Apache License 2.0](https://github.com/jiangxt2/Tributo/blob/master/LICENSE).
