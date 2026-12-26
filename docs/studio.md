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
uv run --locked --no-dev --extra studio tributo studio --studio-dist studio/dist
```

The browser opens at <http://127.0.0.1:8080>. Keep the launcher running until
your jobs finish. Reuse the same [data directory](cli.md#local-studio) to
see previous runs after a restart.

## Choose an installation

- `studio` includes logistic regression (the default example), linear regression,
  random forest and K-Means.
- `studio-full` also includes XGBoost, `LightGBM`, DNN, PU and X-Learner.
  The larger installation includes `PyTorch`.

**Algorithms** shows local package requirements. Studio cannot install
packages with `pip` from the browser. To switch, wait for jobs to finish,
stop Studio and restart with the same data directory and port options:

```bash
uv run --locked --no-dev --extra studio-full tributo studio --studio-dist studio/dist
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
