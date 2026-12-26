# Studio quick start

Studio runs on your machine and uses SQLite for metadata. The local launcher
starts Ray on demand. The built-in Covertype example needs no external services.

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
packages with `pip` from the browser. To switch, wait for jobs to finish,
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
