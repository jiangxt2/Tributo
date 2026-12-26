# Studio quick start

Studio runs on your machine and uses SQLite for metadata. The local launcher
starts Ray on demand. The built-in Covertype example needs no external services.

## Start Studio

From the development checkout, use Python 3.12 or 3.13, uv and Node.js
22.22.2 or a version supported by `studio/package.json`. Run from the
repository root:

```bash
npm --prefix studio ci
npm --prefix studio run build
uv run --locked --no-dev --extra studio --extra logistic-regression tributo studio --studio-dist studio/dist
```

The browser opens at <http://127.0.0.1:8080>. Keep the launcher running until
your jobs finish. Reuse the same [data directory](cli.md#local-studio) to
see previous runs after a restart.

## Train and predict

1. In **Data → Datasets**, choose **Train** on **Covertype**.
2. Select **Logistic Regression** and continue to **Review**. Leave tuning
   off for a single run. Check the parameters and select **Submit training**.
3. In **Train**, inspect the loss curve and logs. After training succeeds,
   find the registered model in **Models** and select **Inference**.
4. Keep the prefilled input and local Parquet output. Select **Check parameters**,
   then **Submit prediction**. Open **Preview results** to inspect the output.

Training and inference use separate sets of 100,000 rows each. For your own data,
add a connection in **Data → Connections** and create a dataset with the
required columns, filters and transformations. Select that dataset when
configuring a run.
