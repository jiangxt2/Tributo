# Studio quick start

Studio runs on your machine and uses SQLite for metadata. The local launcher
starts Ray on demand. The built-in Covertype example needs no external services.

## Run with Docker

The CPU image includes Studio, Server and the default four algorithms.
While the first image release is pending, build the candidate once from the
repository root with Docker BuildKit. No host Python or `Node.js` is required.

```bash
export TRIBUTO_STUDIO_IMAGE=tributo-studio:0.1.0-dev
docker build -f docker/tributo-studio/Dockerfile -t "$TRIBUTO_STUDIO_IMAGE" .
```

Set `TRIBUTO_STUDIO_TOKEN` to a private, randomly generated ASCII token without
spaces. For example, paste a value from your password manager at the hidden
prompt in Bash and keep it for the browser.

```bash
read -rs -p 'Studio access token: ' TRIBUTO_STUDIO_TOKEN
export TRIBUTO_STUDIO_TOKEN
```

Start Studio with a named volume.

```bash
docker run --detach --name tributo-studio --init --shm-size=2g \
  --publish 127.0.0.1:8080:8080 --volume tributo-studio:/data \
  --env TRIBUTO_STUDIO_TOKEN "$TRIBUTO_STUDIO_IMAGE"
```

Open <http://127.0.0.1:8080>, enter the token and
[train on Covertype](#train-and-predict). For a busy port, change the host
mapping to `127.0.0.1:18080:8080` and open port 18080. Use
`docker logs tributo-studio` to diagnose startup. Adjust shared memory for
[Ray's object store](https://docs.ray.io/en/latest/ray-overview/installation.html#launch-ray-in-docker)
according to the memory available to Docker.

Wait for jobs to finish before running `docker stop -t 45 tributo-studio`.
Use `docker start tributo-studio` to restart. To replace the stopped
container, run the same command with a new container name and the same
`tributo-studio:/data` volume. Use one running container per volume. Back up
the stopped workspace before upgrading. Interrupted jobs do not resume.

The volume holds SQLite metadata, recorded logs, example data, model Bundles,
checkpoints and predictions under `/data`. For your own files, add a read-only
mount such as `--volume "$PWD/inputs:/inputs:ro"` before the image name and use
`/inputs` in Studio. Keep the same mount paths when recreating the container.

Use a trusted, single-user Docker host. Docker administrators can inspect
container environment variables. Publish only the Studio port on loopback.
Keep Ray services private and use a dedicated bridge network if other
containers are untrusted. See [Docker port publishing](https://docs.docker.com/engine/network/port-publishing/)
for the `localhost` exposure caveat on Docker Engine versions before 28.0.0.

## Start Studio

From the development checkout, use Python 3.12 or 3.13, uv and `Node.js`
22.22.2 or a version supported by `studio/package.json`. Run from the
repository root:

```bash
npm --prefix studio ci
npm --prefix studio run build
uv run --project server --locked tributo-server studio --studio-dist studio/dist
```

The Server project uses its own environment in `server/.venv` and the SDK
from the checkout. The browser opens at <http://127.0.0.1:8080>. Keep the
launcher running until your jobs finish. Reuse the same data directory
to see previous runs after a restart.

Run `tributo-server studio --help` in the Server environment for all options.
Use `--data-dir` to change the default `~/.tributo/studio`, `--port` to select
a port and `--no-browser` to print the URL without opening it. Add `--demo`
for 30 days of sample charts. Built-in datasets work without this flag.

## Choose an installation

- `tributo-server` includes logistic regression (the default example),
  linear regression, random forest and K-Means.
- `tributo-server[full]` also includes XGBoost, `LightGBM`, DNN, PU and X-Learner.
  The larger installation includes `PyTorch`.

**Algorithms** shows local package requirements. Studio cannot install
packages with `pip` from the browser. To switch a development checkout to the
full installation, wait for jobs to finish,
stop Studio and restart with the same data directory and port options:

```bash
uv run --project server --locked --extra full tributo-server studio --studio-dist studio/dist
```

## Train and predict

1. In **Data → Datasets**, choose **Train** on **Covertype**.
2. Select **Logistic Regression** and continue to **Review**. Leave tuning
   off for a single run. Check the parameters and select **Submit training**.
3. In **Train**, inspect the loss curve and logs. After training succeeds,
   find the registered model in **Models** and select **Inference**.
4. Keep the default input and local Parquet output. Select **Check parameters**,
   then **Submit prediction**. Open **Preview results** to inspect the output.

Training and inference use separate sets of 100,000 rows each. All nine
examples use local Covertype data. X-Learner uses simulated treatment and
outcomes. The optional `Criteo Uplift` dataset requires a separate download
and is for non-commercial use only.

For your own data,
add a connection in **Data → Connections** and create a dataset with the
required columns, filters and transformations. Select that dataset when
configuring a run.
