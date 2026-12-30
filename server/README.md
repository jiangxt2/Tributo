# Tributo Server and Studio

For a first local run, follow the [Studio guide](../docs/studio.md).
The instructions below cover packaging and separate Server deployments.

## Native options in managed requests

Training accepts `ray_options` for the selected training runtime. Prediction
uses `resources.ray_options`. Service changes accept `ray_options.deployment`
on new deployments and restore the saved options on rollback. The server
retains control of the deployment target, replica topology and runtime
environment. These settings are for trusted job authors. Do not place
credentials in the options.

## Studio CPU image

Follow [Run with Docker](../docs/studio.md#run-with-docker) to build and run
the image from the repository root. The build installs the local SDK and
Server from the same checkout with `server/uv.lock`. The Server wheel
contains the compiled UI and the offline Covertype sample.

The image runs `tributo-server studio --container --data-dir /data` as UID
10001. A bind-mounted workspace must be writable by that user. Container
mode listens on all IPv4 interfaces inside Docker and requires
`TRIBUTO_STUDIO_TOKEN` before initializing the workspace. It accepts local
Host names and same-origin browser requests. Publish the web port only on
host loopback. Keep the default bridge free of untrusted peers or pass
`--network` with a dedicated network. Do not use host networking or publish
Ray ports. Native `tributo-server studio` retains its loopback-only behavior.

### Validate and publish a candidate

With Docker and the locked development environment available, set
`TRIBUTO_STUDIO_IMAGE` to the local image reference from the quick start.
Run from the repository root.

```bash
uv sync --locked --extra dev
bash scripts/run_studio_image_it.sh
```

The suite uses the local image ID, an isolated network and a disposable
volume. It trains logistic regression, checks automatic registration, runs
batch prediction and reads the results in a replacement container. The
script prints the log directory and retains the input image.

For a manual release, record the tested image ID, source commit, Studio,
Server, SDK and Ray versions and native platform. Use a versioned tag such
as `<studio-version>-cpu-arm64` in the Studio repository. Tag the tested
image ID, push it and verify that the public tag resolves to the recorded
registry digest and platform. Check that an anonymous client can pull the
image before advertising it. Keep existing release tags immutable. Publish a
shared multi-platform tag only for platforms verified on native hosts.

## Local quick start

Install the matching SDK and Server wheels together. A Server wheel built
with the frontend includes Studio. From a checkout, build the assets first
and install both wheels in a Python 3.12 or 3.13 environment. Use a fresh
output directory so each pattern matches a single wheel.

```sh
npm --prefix studio ci
npm --prefix studio run build
uv build --wheel --out-dir dist
uv build --wheel --out-dir dist server
python -m pip install ./dist/tributo-*.whl ./dist/tributo_server-*.whl
tributo-server studio
```

Server depends on the SDK. The SDK can be built and released on its own.
In a checkout, `uv run --project server` uses `server/uv.lock` and the local
SDK. Refresh the Server lock with `uv lock --project server` when updating
the SDK version for Studio development.

When both distributions are available on your package index, use
`pip install tributo-server` for four algorithms or
`pip install 'tributo-server[full]'` for all nine. Studio checks local
dependencies and leaves installation to the terminal.

The local launcher opens <http://127.0.0.1:8080> on loopback without a
token. Use `--no-browser`, `--port`, `--data-dir` or `--demo` to customize it.
The default directory is `~/.tributo/studio`. Studio initializes and upgrades
`studio.db`, creates a Local CPU profile and keeps model and prediction files
outside the metadata database. Only one launcher may own the directory.
The first job or Worker check starts a local Ray runtime and an embedded
Controller. Stopping Studio stops that runtime. On restart Studio marks
unfinished submissions as failed or unconfirmed and retains completed runs.

## Separate Server deployment

Build Studio from the repository root with Node 22.22.2 or later in the 22.x
series, 24.15.0 or later in the 24.x series, or Node 26.0.0 or newer. Install the
separate Server project alongside the SDK in a Python 3.12 or 3.13 environment.

```sh
npm --prefix studio ci
npm --prefix studio run build
uv sync --project server --locked --python 3.12
```

Set `TRIBUTO_STUDIO_TOKEN` to a private, high-entropy ASCII value. Start Server
and enter the same token in Studio at <http://127.0.0.1:8080>.

```sh
server/.venv/bin/tributo-server --studio-dist studio/dist
```

Studio and the API share the loopback origin. Use this setup for local,
trusted users and install only trusted SDK algorithm packages. The four
catalog and validation endpoints require the local access token. Studio keeps
the token in memory for the connection.

For a trusted preview on your own machine, start Studio on loopback with
`--local-preview`. The page connects automatically at
<http://127.0.0.1:8080>. The preview API accepts loopback clients and
same-origin browser requests. Use this mode for a local workspace you control.

```sh
server/.venv/bin/tributo-server --studio-dist studio/dist --local-preview
```

The SDK and CLI can be installed independently using the SDK wheel. Studio
uses the SDK registry and configuration contracts to browse algorithms and
validate configurations. The XGBoost example's Bundle and Ray storage paths
are for offline validation. The runtime and write permissions stay unchecked.
The catalog and configuration editor also run without PostgreSQL or a Ray
cluster.

## Data connections

See the [Docker data sources guide](examples/docker/README.md) for a local
Doris, ClickHouse, S3 Parquet and Iceberg setup using matching samples.

Open **Data → Connections** and choose **New connection** to add a source. The local preview
accepts manual ClickHouse, Doris, PostgreSQL, S3-compatible, HDFS, Iceberg
and local directory connections. A blank name uses the connection address.
HTTP ClickHouse, Doris SQL and PostgreSQL default to ports 8123, 9030 and
5432. Use a runtime credential reference for database login. Supply the
referenced credentials in the Server and Worker environments before startup.
The authenticated deployment uses administrator-approved source targets.

**Location** includes the default database when configured, the storage root
for file connections, or the catalog address for Iceberg. **Configuration**
shows type-specific settings such as the S3 endpoint and region. Open
**Details** to see the storage revision referenced by an Iceberg catalog.

**Datasets** counts active datasets linked directly to this connection,
including those pinned to earlier revisions. Select a count to filter the
dataset list or open an individual dataset from **Details**. Datasets using
an Iceberg catalog count toward the catalog only. Built-in examples are
independent of saved connections.

Save and check are separate operations. An Iceberg catalog can reference a
specific storage revision. Select the table or relative file path in a dataset
or directly under **Train** or **Inference**. Choose Parquet or CSV for files.
Removing a connection hides it from new selections and preserves earlier
revisions for existing jobs. The server stores the latest explicit check result
and timestamp per connection revision. A pre-save check applies only to the
unchanged configuration. Reloading the list does not contact the data sources.

## Reusable datasets

Open **Data → Datasets → New dataset**. Choose a saved connection, enter a
table or relative path, then select **Load schema**. For Iceberg, select a
namespace and table and optionally pin a snapshot. In the JSON editor, use
a string for the snapshot ID to preserve all digits.

**Location** uses the connection revision saved with each dataset. Database
locations show the host, port and qualified table. Files show the absolute
path or the full S3 or HDFS URI. Built-in datasets show their local directory,
including the planned directory for an on-demand download. Hover over a
shortened location to see the full value or use the copy button.

Iceberg rows show the catalog, namespace and table. The list reads only
Studio metadata. Opening **Details → Overview** requests the table's storage
location and snapshot ID from the catalog without scanning rows. If the
catalog is unavailable, the table identifier, configured catalog URI and
any pinned snapshot ID remain visible.

- Select up to 128 columns in order. Filters run in sequence with AND semantics.
  Choose comparisons, an inclusive range, list membership or null checks.
- Under **Features**, select, drop, rename or cast columns, fill nulls or limit
  rows. Set the ordered feature list and optional label, row ID, treatment and
  weight. Place learned operations such as imputation, scaling and encoding
  after these transforms. Use ordinal encoding for fixed-width models.
- **Preview data** reads up to 100 source rows before filtering. The missing
  rates, distributions and fitted values describe this sample only. A directory
  preview uses a single matching file. Saving records a definition and schema
  in the project database. It does not persist sampled rows.
- Editing creates a new version. Compare versions, copy an old definition or
  inspect related runs from the details page. A version pins its connection
  and transformations. Source rows remain live unless an Iceberg snapshot
  is pinned. Removing a dataset hides it and preserves historical references.

Choose **Train** on a dataset row, map each input role and apply the mapped
columns to the algorithm configuration. The SDK fits preprocessing on training
rows only. Validation and test inputs must match the ordered training features.
**Inference** uses the registered model's fitted state. For executable fitted
state, select the exact local project model version and confirm trust only
if you trust the model producer. This consent is not saved in your draft.

The dataset API uses `/api/platform/dataset-library`. Send the pinned
`dataset_revision` with each training role under `sdk_inputs`, or as the
single prediction source. **Check parameters** validates these requests
without launching a job.

## Data and runtime setup

Set `TRIBUTO_PLATFORM_DATABASE_URL` to a PostgreSQL URL for shared deployments or a file URL such as `sqlite:////absolute/path/studio.db` for single-host use. Run
`tributo-server --migrate` before starting the API. Set
`TRIBUTO_PLATFORM_CONFIG` to deployment-managed JSON. Each Server deployment
serves the single project selected by its access token and configuration.

```json
{
  "project": "ml",
  "sources": {
    "events": {
      "dialect": "doris", "host": "doris-fe", "port": 9030, "database": "events",
      "metadata_ref": "events_metadata", "worker_ref": "events_reader"
    }
  },
  "clusters": {
    "cpu": {
      "dashboard": "http://ray-head:8265", "instance": "cpu-cluster",
      "environment": "worker-image-v1"
    }
  }
}
```

Each credential reference resolves through a
`TRIBUTO_PLATFORM_CREDENTIAL_<reference>` environment variable containing a
JSON object with `username` and `password`. Provision read-only metadata
credentials on Server and source-read credentials in the trusted Ray
environment. Server ships the trusted probe entrypoint through Ray Jobs
`py_modules`. The target runtime provides `python` on PATH with the matching SDK
and configured native connectors. Provide the source policy, cluster identity,
and image version with
`TRIBUTO_PLATFORM_CONFIG`, `TRIBUTO_PLATFORM_INSTANCE` and
`TRIBUTO_PLATFORM_ENVIRONMENT` in that environment. Change the instance
identifier after cluster replacement and the environment identifier after an
image change. Store credentials in the deployment's secret mechanism.

Studio exposes only deployment-owned targets. A connection edit creates a new
revision, and old dataset revisions keep their original connection reference.
Both SQL targets are live references. Configure a read-only, scoped account on
each source and select only authorized schemas, tables and columns. The Worker
probe uses the existing ingestion path with bounded parallelism and consumes
at most one row. Reported CPU capacity is the configured capacity observed at
the target, with live admission reserved for the job controller.

For a real PostgreSQL check, set `TRIBUTO_TEST_PLATFORM_POSTGRES` to a disposable
database and run `PYTHONPATH=server/src uv run --no-sync pytest server/integration/test_platform_postgres.py`.
The OLAP integration test uses a disposable source seeded with `row_id` and
`signal` columns plus separate read and denied credentials. Provide the two
deployment target aliases `readable` and `no_read` and set
`TRIBUTO_TEST_PLATFORM_TABLE` before running
`PYTHONPATH=server/src uv run --no-sync pytest server/integration/test_platform_olap.py`.

## Overview demo data

For an optional example, set `TRIBUTO_STUDIO_DEMO=1` when running
`tributo-server --migrate` and the Studio server, or pass `--demo` to both
commands. The initializer stores an idempotent, separate 30-day chart
fixture in the metadata database. The last day is today in the browser's time zone.
Switch between **Project** and **Demo** on Overview. The sample contains
120 training and 200 inference observations across 30 days. It creates
no executable jobs, models or aliases. Real charts count each run once
by creation date and latest attempt. Training success rate uses completed
successes and failures, and inference volume sums confirmed output rows.

## Training jobs

Run `tributo-server --migrate` to upgrade the platform database. Start
`tributo-server --controller` separately with the same database and deployment
configuration as the API. The Ray environment uses the matching SDK and
deployment identity. Its installed SDK dependencies and runtime credentials
determine which data sources and storage backends it can use.

**Algorithms** and **Train** use the SDK's default FIT registration. Studio
offers **New run** for Ray Data algorithms with a CPU Ray Jobs profile and
Bundle output when a training target is configured. The selected target
must have the algorithm's dependencies installed.

Use **Configure** to review the sample configuration. Replace the output
path, check the feature count and choose parameters for your dataset.
K-Means takes features only. DNN and PU require at least two workers and
accept optional `val` and `test` inputs. XGBoost uses `validation` for its
optional evaluation dataset. For X-Learner, include the identity and
treatment columns after the features in SDK inputs, or map them separately
in a saved dataset binding.

For a local XGBoost demo, create a runtime profile for Ray Jobs on the same machine and
use a local Parquet file. Select **SDK inputs** and fill out the form,
or choose **JSON** to paste the complete input mapping. Use **Check parameters**
before submitting to validate the configuration and bindings without creating
a run. The configuration editor automatically validates changes against the SDK.
This is the SDK `inputs` object, with an entry for each input role.

```json
{
  "train": {
    "ingestion": {
      "source": {"type": "parquet", "path": "/path/to/train.parquet"},
      "engine": "tributo.ray_data"
    },
    "features": ["signal"],
    "label": "label"
  }
}
```

Set `ray.storage_path` and `output.bundle_uri` in the algorithm configuration
to local paths such as `/path/to/checkpoints` and `/path/to/bundle`. Edit the
paths in the form or JSON editor and submit. These paths are interpreted in the Ray job's runtime.
The same fields accept paths and URIs supported by the SDK and its configured
plugins. Use runtime credentials or SDK storage profiles for sources that need
credentials. Existing saved dataset bindings remain available for inputs prepared
through Studio.

**Train** shows project activity for 7, 30 or 90 days in the browser's
time zone. Each run counts once on its creation date, using its latest attempt.
Success rate counts successes among successes and failures. Mean duration
uses terminal attempts with both recorded start and end times. Missing
durations stay blank. History is independent of the chart period and loads
100 runs per page. Search and filtering apply to the loaded page.

In **Train**, select two to four successful runs and choose **Compare** to
view their recorded parameters and metrics above the list. Filtering keeps
your selections. Changing the selection closes the results. Open a run to inspect
its state, logs, metrics, and the Bundle URI returned by the SDK.
The Controller copies the SDK execution result from the identified Ray job to
the project database. If the job finishes and the result is unavailable, **Check result
again** reads the same job. Use **Retry run** to start a new Attempt after a
training failure or cancellation.

On a managed Ray cluster, set `retain_training_jobs` on the cluster entry
only when Ray Job records are kept until the Controller observes the job.
The Controller can then recover a definitively absent, previously unconfirmed
submission once with its original ID. A cancellation requested while a
submission is unconfirmed stays pending while the Controller checks the
original ID. If the job appears later, the Controller verifies ownership and
requests a stop.
Network failures and previously confirmed jobs with missing records remain
available for operator review.

For local acceptance, set `TRIBUTO_TEST_PLATFORM_POSTGRES` to a disposable
local database and `TRIBUTO_TEST_RAY_TMPDIR` to an empty temporary directory.
The following suite starts one Ray node and trains with one Worker. It generates
its own Parquet file and reads back the local Bundle.

```sh
PYTHONPATH=server/src uv run --no-sync pytest \
  server/integration/test_platform_training.py \
  server/integration/test_training_ray.py
```

## Models and local batch inference

**Models** lists the current project's successful training attempts with a
delivered Bundle. Search by algorithm, registered flavor, Bundle ID or storage
path. The list uses the URI recorded in each training receipt and sorts by
run creation time. It does not scan storage or check file availability.
The totals include every delivered model in the project. The production
trend groups Bundles by confirmation date. The time range affects this
trend only. Train and Models exclude the Overview demo series.

Open **Features** for ordered inputs and available preprocessing metadata.
**Parameters** shows the training settings and any recorded tuning trials.
**Lineage** links the source attempt and prediction runs for the registered
version. **Evaluation** uses confirmed prediction receipts from that version.
Choose the evaluation dataset and run to inspect its recorded scores.

Select two to four models and choose **Compare**. Studio highlights known
quality metrics only for matching tasks, targets and complete evaluation
sets on the same built-in split or the same dataset revision with a pinned
Iceberg snapshot. An Iceberg input with a `Limit` transform can select
different rows on each read, so Studio displays its scores without ranking
the models. Live inputs, incomplete samples and PU estimates remain
unranked. Training scores are separate from prediction evaluations.

Use **Register model** to verify a local, mounted or S3 Bundle and read its signatures.
Choose **Model storage** in the algorithm form or set `output.bundle_uri` in
JSON. For S3-compatible endpoints set `output.storage_profile` to the name
of an SDK profile configured on both Server and Workers. Studio stores the
profile name with the model so inference uses the same storage configuration.
An NFS or NAS directory must be mounted at the same path on both sides.
Registration links the attempt to a fixed version, which can have aliases.
The list covers only training runs tracked by this project.

The local launcher configures prediction storage automatically. For a separate
Server, set `prediction_output` in the deployment JSON to an absolute local
directory writable by the Ray job. Use a loopback Ray Jobs
profile and a dataset, saved connection or independent local Parquet file. Select a model version or alias
and supply the SDK input and output bindings. The platform fixes the version
when the run is submitted, and every retry writes to a new attempt directory.
Local Parquet is the default output and remains available for preview and
evaluation. In local mode, **Output destination** also accepts a saved Doris
or S3 connection. For Doris, provide an existing empty table with compatible
output and passthrough columns and SELECT and LOAD privileges. Use a dedicated
table per run. Inserts commit in batches, so a failure may leave partial rows.
For S3, enter a relative prefix. Each attempt writes its own subdirectory
and publishes `_manifest.json` after verifying all Parquet uploads.

**Inference** shows 7-, 30- or 90-day activity, confirmed output rows
and throughput. The rate divides rows by processing seconds for completed
jobs with recorded timing. The history list is independent of the chart
period. Select **New inference** to configure an input, or **Duplicate run**
to open a separate draft pinned to the same model. Review and submit
explicitly. Trust in executable preprocessing must be granted again.

Open a prediction to see evaluation charts, results and logs together.
Select **Configuration** to inspect the submitted parameters in a side panel.
File results require a successful attempt and a verified manifest. **Preview results** checks fragment identities and
reads up to 20 rows and 32 mapped output columns, excluding passthrough data.

### Write predictions directly to Doris

Choose **Output destination** and select an approved **Doris Stream Load**
target to write from Ray workers without staging result files. Selecting a
saved local Doris connection still uses SQL and retains Parquet files.

Install the matching SDK with its `mysql` extra in the Ray environment
(including local Studio when it owns Ray). For a source checkout, run
`uv pip install --python server/.venv/bin/python -e '.[mysql]'` after setting
up the Server environment. Set `doris_outputs` on each authorized cluster in
`TRIBUTO_PLATFORM_CONFIG` on Server and Ray. For the local launcher, set
`TRIBUTO_STUDIO_DORIS_OUTPUTS` to the same map before startup. Example map:

```json
{
  "scores": {
    "host": "doris-fe", "mysql_port": 9030, "http_port": 8030,
    "database": "analytics", "table": "scores", "user": "prediction_writer",
    "password_env": "SCORES_WRITER_PASSWORD",
    "redirect_hosts": ["doris-be"], "redirect_ports": [8040]
  }
}
```

Provision the named password variable separately on Server, the Ray driver
and workers. Use a dedicated variable and account with SELECT and LOAD on
the target. Server and Ray need SQL access. Workers also need HTTP access
to the Stream Load endpoint and any allowed BE redirect addresses. Configure
the exact host names or IPs Doris advertises. Keep the usual attempt storage
configured for receipts. A cluster still requires its prediction storage
and approved input and model roots.

Submit `"doris_output": "scores"` instead of `destination` in the prediction
request. Use a dedicated empty table matching the SDK column order:
passthrough columns, any retained features, then bound outputs. Use scalar
outputs or set `squeeze_singleton` for a single value per row with shape
`[batch, 1]`. Choose Parquet or local SQL for probability vectors.

Studio shows the target and confirmed row count when available. Direct
writes have no file preview, download or evaluation. Batches may commit
independently. After failure, cancellation or missing confirmation, check
the table before submitting a new run to an empty target. Checking a
result again only reads the receipt. Studio never replays an uncertain
write or falls back to SQL.

## Serve a registered ONNX version

Use a dedicated, long-running Ray Jobs cluster on the Server host, with a
loopback-only Jobs endpoint. Enable serving explicitly on a cluster entry
in the deployment config on the Server and cluster:

```json
{
  "serving": {
    "prefix": "scoring",
    "port": 8800,
    "model_roots": ["/srv/tributo/bundles"]
  }
}
```

Reserve the prefix exclusively for this Studio project. Protect model roots
against changes after registration and mount them read-only at the same paths
on the replicas. For S3, specify a dedicated prefix and provision the storage
profile on every relevant process. The policy is for one trusted project,
not an externally managed RayService. Do not expose Jobs or Serve publicly.
A conflicting application or an existing proxy on another address blocks the
operation. Use an independently owned deployment if clients on other hosts
need access.

1. In **Models**, open a registered ONNX version. Under **Online services**
   choose a target, a service name such as `churn` and the replica count.
   **Start service** submits a short Ray management job. Reloading Studio
   retrieves the same operation from the project database.
2. **Refresh** checks job identity and the named application. A ready
   application still needs a prediction check. Try a small non-sensitive
   request matching the model, for example `{"features":[[0,1],[1,0]]}`
   for a two-feature classifier. **Test HTTP prediction** checks the returned
   Bundle ID. A request is limited to 64 KiB and the response to 1 MiB.
   For typed inputs and preprocessing, follow the
   [serving guide](../docs/how-to/serving.md).
3. To switch, open a second eligible model and select the existing service.
   **Deploy selected version** replaces that named application. Check it again.
   Under **Service history**, **Restore version** creates a new operation from
   a previously verified revision. Changes can briefly interrupt availability.
4. Stop only the intended application. Confirm its absence by refreshing.
   The model, deployment history and other applications remain available.
   An unknown result requires checking the original cluster before any
   further action. Never stop a similarly named service on a replacement cluster.

Keep Jobs metadata and management job logs until confirmation. If Jobs
explicitly reports no submission and the application is unchanged, select
**Recover missing job** to retry once with the original ID. Unknown ownership
requires inspection on the original cluster. A confirmed application can
be refreshed independently of Job logs. Replicas verify the registered
manifest digest on load. HTTP checks include batch size, output shape and
finite numeric values. The
`TRIBUTO_PLATFORM_CONFIG` environment must be available in Ray Jobs.
On macOS, ensure the Serve dashboard module can import PyArrow. The
integration fixture preloads it in the test forkserver before workers start.

## Monitoring and results

**Train** and **Inference** reload active attempts from the project database
after a browser refresh. The list includes tasks outside the recent history
page. Cancellation targets one attempt. Queued submissions can be cancelled
immediately before dispatch. For submitted jobs the Controller first checks
ownership and waits for Ray to confirm the outcome. A browser restart leaves
the job running. Stopping the local Server also stops its owned runtime.

Choose DEBUG, INFO (default), WARNING, ERROR or CRITICAL before submitting.
Execution stages are recorded independently of the diagnostic threshold.
The selected attempt shows its timeline, metrics, outputs and logs on one page.
Logs appear first during execution or after a failure. Successful attempts show
metrics and outputs first. Open **Configuration** to inspect parameters.
Training histories with a known optimization direction report the best recorded
step and relative improvement from the first point (omitted for a zero baseline).
The number of recorded points can differ from the configured training rounds.

Select a stage to jump to its logs. **Raw logs** uses a read-only xterm.js
terminal. ANSI sequences control the displayed formatting. Plain text uses
the Studio theme. The terminal keeps up to 100,000 scrollback rows, including
wrapped rows. With wrapping off, lines wider than 2,048 columns may still wrap.
The search add-on highlights up to 1,000 matches in the terminal buffer.
Use **Aa** for case sensitivity and Enter or Shift+Enter to navigate.
Copy uses the loaded source text with level and component filters applied.
Download includes all loaded lines in the selected mode. Both retain the
captured escape sequences and whitespace regardless of terminal rendering.
Switch to **Events** for structured messages.

Migration `platform_0008` adds an append-only event table. The local launcher
runs migrations automatically. For managed installations run
`tributo-server --migrate` before upgrading the API and Controller.
Event retention now follows the attempt, so allow for database growth.
Clients read events by cursor, in pages of 500 by default. Live views poll
every four seconds. The Controller stores complete lines from the job stream
and flushes the final partial line on completion. It masks detected secrets in
both raw lines and structured event messages before storage and escapes NUL
characters in raw text. Avoid logging sensitive data. Structured events are stored separately for the timeline and metrics.
Timestamps marked ≈ indicate capture time. A rotated
or unavailable source can leave gaps. Older jobs show only events retained
at the time. A five-minute gap in reported progress triggers a warning.

Training charts use SDK metrics and available numerical round and trial
reports. A single final value stays a number. Paired training and validation
scores use grouped bars. Histories with multiple recorded values use lines.
The zoom controls on longer series and the SVG export are provided by
Apache ECharts. The chart renderer loads on demand.
Inference analyzes up to the first 100,000 output rows in manifest order.
Throughput uses all written rows and elapsed inference and write time.
A user-specified evaluation label passes through to the result and must be
separate from the features. Built-in examples align a separate held-out truth
file by row ID. Classification uses binary 0/1 labels and a threshold of 0.5.
ROC and precision-recall curves require both classes. New evaluations also
record average precision and regression residual histograms (actual minus
predicted). These are not backfilled for older results. PU estimates use
the recorded prior. Regression reports errors and a sample of predicted
versus actual values. KMeans shows
cluster sizes. The uplift example shows cumulative response differences
weighted by coverage, their area and the area above the random baseline.
A missing evaluation does not invalidate successfully written predictions.

## Explain a batch prediction

Train XGBoost with **Include Tree SHAP artifact** enabled and the matching
explainability dependencies on the Jobs runtime. Register the verified
Bundle. Run an independent CSV or Parquet prediction with a unique ID as
the first passthrough column. For the first version, use a fixed file and
a loopback Ray Jobs target with a common prediction directory. The source
is read again. Run the prediction without a `Limit` transform, which can
select different rows on a second read. Set the sample size when running
SHAP. Eligible predictions record a file fingerprint before and
after inference. A changed source, missing fingerprint or duplicate ID
requires a new prediction. If submission is uncertain, refresh the original
operation. Retry submission only when Jobs confirms it is missing.

Open **Models → Evaluation → Explain predictions**. Select the run and a
row limit (1–1,000). **Run SHAP** submits a named batch job. Raw feature
values are omitted by default. Opt in only when those values may be stored
in the workspace. Inspect the selected output, the mean absolute contributions
and the per-row waterfall on the declared output scale. The beeswarm shows
a bounded sample. The dependency plot requires numeric feature values.
An XGBoost margin is not a probability. Native tree explanations require a
compatible descriptor and no executable preprocessing. For reference-based
or approximate models, use the
[SDK and CLI explanation guide](../docs/how-to/explainability.md).

![Per-feature contributions for 16 synthetic inputs](../docs/images/studio-shap.png)

Reopen a result using **Explanation history**. Partial output is not a
confirmed report. The operation record names the attempt and receipt.
The dashboard and result directory must be available to cancel a running
explanation. Canceling does not alter the prediction or trained model.

## Evaluate treatment effects and positive-unlabeled results

For an X-Learner prediction, select the CATE output. To evaluate the ranking
on your own holdout, provide distinct row ID, binary treatment and binary
outcome columns. Keep them separate from the features. To compare AUUC and
Qini across models, use the same treatment and outcome columns on the same
fixed holdout. Without these bindings,
inspect the estimated effect distribution only. Equal estimates stay in the
same group. Read the count, range and mean CATE before interpreting the
uplift curve. A positive estimate alone does not establish a causal benefit
in observational data. The Covertype intervention is simulated.

For PU training, label confirmed positives as 1 and unlabeled examples as 0.
Set the prior to the expected positive fraction among the unlabeled examples.
Supply the observed indicator as the evaluation label. A separate, truly
labeled holdout can also supply an independent truth column and unique row ID.
Only this second case supports ordinary classification scores alongside PU
estimates. The preview is bounded to 100,000 rows. An incomplete set cannot
establish unique evaluation IDs for a full cohort.

## Local examples

Start local Studio with the default Server installation or its `full` extra.
Open **Data → Datasets** and filter by **Built-in**. Select a dataset name
to see sample rows, split sizes and license terms. Built-in datasets are
read-only and appear alongside custom datasets. **Features** counts the
configured input features. Open **Details** on a custom dataset to inspect
operators and versions.

Choose **Train** on a built-in dataset, select an algorithm on the training
page and continue to **Review**. You can also use **Algorithms → Try example**.
Review the prefilled local run and select **Submit training**. Each example
gets a fresh Bundle location. On success Studio attempts to register the
verified Bundle. If registration failed, retry from the run's Artifacts.

Select **Inference** on the built-in dataset to choose a compatible registered
example model. Studio uses that model's held-out Parquet file, ordered features
and row ID. You can also start from **Models → Inference**.

Each source has disjoint splits of 100,000 training, 20,000 validation and
100,000 inference rows under the Studio data directory. Only XGBoost, DNN
and PU bind a separate validation split. Covertype ships offline. Binary
classification identifies cover type 2. PU reveals half of the positives
at random. Linear regression predicts standardized elevation from the other
features. K-Means ignores labels. The default X-Learner example uses
simulated treatment and outcomes on Covertype. To use observed ad exposure
and visits, select Criteo Uplift in **Data → Datasets** instead. Criteo
requires non-commercial use and an explicit first download (8 MiB).
See [sources, changes and licenses](src/tributo_server/samples/NOTICE.md).

**Hyperparameter tuning** is off by default. Each example offers one fixed
three-value grid. Portable Tune runs one trial at a time on the local runtime,
requiring an additional CPU for its driver. XGBoost uses validation log loss,
DNN and PU use validation loss, and other algorithms use their SDK objective.
Training metrics alone do not estimate generalization. Studio trains a
separate final model with the winning parameters. Open the run in **Train**
to see trial scores and the selected value. No trial reads the inference split.

## Compare experiments and tune a model

Use **Train → Experiments** to group selected training runs by name and
comma-separated tags. Save a group to add selected runs or remove them
without changing their execution records. A concurrent edit requires
reloading the group. Filters apply to the current page of runs.

For custom SDK inputs or a saved dataset, open the **Algorithm** step.
Choose **Search only** or **Search and train**. For example, use
`{"model.max_depth":[2,3]}` for XGBoost with separate `train` and
`validation` inputs and validation log loss. Keep the test split separate.
The numeric grid accepts up to eight paths and 128 combinations, allowing
the result to fit in a bounded receipt. The objective defaults to the
algorithm's SDK objective. Trainer-managed trials run serially. Set a time
budget in seconds to limit the search. The destination in the training
configuration is used only if a final fit is requested.

Configure a dedicated absolute `tuning_output` directory on the cluster
entry for shared deployments. All nodes must see the same directory. The
loopback fallback uses the workspace tuning folder. Search-only runs have
trial results and no model. Choose **Use best parameters** to start a new
draft with the winning values. Specify fresh output paths before submitting.
For equivalent SDK and CLI selection, see [Tuning](../docs/how-to/tuning.md).

![Two XGBoost trials with the same validation loss](../docs/images/studio-search.png)

For a confirmed prediction with binary truth and positive-class probabilities,
adjust **Threshold** in 0.01 increments. Scores equal to the threshold count
as positives. Counts and rates change without running prediction again.
KS is the largest absolute gap between true and false positive rates.
Cumulative Lift divides the selected positive rate by the population rate.
Both use all available score groups within the evaluated sample, including
ties. Old results without threshold counts retain their original display.
Choose a threshold on validation data before measuring the final test set.

## Studio execution targets

Set `kind` to `local` or `ray_cluster` on a deployment-owned entry in
`clusters`. Both use the configured Ray Jobs `dashboard`. An existing Jobs
endpoint hosted on Kubernetes uses `ray_cluster`. Older Jobs configurations
remain usable. Open **Settings → Runtime** to manage profiles and choose a project
default. Train and Inference use the latest revision of that profile unless a
task overrides it. Automatic selection prefers a local profile. The Inference
page lists local profiles with `prediction_output` and cluster profiles with
an explicit prediction policy. Inference resources default to one actor with one CPU and
zero GPUs. Local Studio checks the algorithm or model runtime dependencies
before starting Ray. Remote worker checks remain on demand in Train.
See [the SDK guide](../docs/how-to/kuberay-submission.md) for
native RayJob submission.

## Cluster predictions

Enable remote prediction explicitly in a deployment-owned Ray Jobs target.
For example, add this property inside the cluster entry:

```json
{
  "prediction": {
    "root": "s3://analytics/predictions",
    "storage_profile": "RESULTS",
    "read_roots": ["s3://analytics/models", "/mnt/readonly/features"]
  }
}
```

Configure the named SDK storage profile on the Server, Controller and every
worker. Only administrators should control these settings. Use scoped accounts
and immutable model locations. For shared storage, supply an absolute path
such as `/mnt/shared/results` as `root` and omit `storage_profile`. Mount the
same path everywhere. Keep shared input directories read-only during a job.
Studio rejects symbolic links inside those directories before submission
and on the worker before reading. A cluster without this option retains
local behavior.

Select a registered version, a cluster profile and a managed database source
or authorized shared Parquet input. The cluster controls the primary output.
The browser cannot select a second destination or grant executable preprocessing
trust for this target. The job writes a dedicated project and attempt prefix.
Only the fragments named by the confirmed manifest belong to that attempt.
The controller verifies each fragment before confirming success and renews
its lease during the scan (up to 30 minutes). The details page reads only
the authenticated manifest. Preview checks the bytes of each fragment it
uses. S3 verification uses temporary space for one fragment at a time.
Keep the profile and objects available for later inspection. Rechecking a
receipt does not resubmit a completed prediction.

For a disposable integration example see
[the two-node exercise](examples/docker/README.md#cluster-prediction-exercise).

## Reloading a workspace

Studio uses the browser History API for URLs such as `/data`,
`/algorithms?algorithm=xgboost`, `/train?run=<id>&tab=Logs` and
`/models?model=<attempt-id>`. Existing `/#/...` bookmarks are converted in
place. The bundled server serves the Studio entry page on each workspace
route, including `/train/new` and `/inference/new`. If a reverse proxy serves
the UI separately, route those pages to `index.html` on refresh and keep
`/api/` and static asset requests separate.
The URL contains navigation identifiers only. Filters, sort order, selected
runs, editing steps and credential-free working forms use tab-scoped browser
storage when available. Ending a session clears the temporary workspace.
Reloading a page never submits a training or prediction job.

Use **Save draft** to store training or prediction inputs in the project
metadata database. **Saved drafts → Resume draft** restores a saved version.
Saved drafts are shared within the project. Use credential references only.
Model delivery and checkpoint paths need a new destination when reusing an
already completed run. Duplicating a run clears its old destinations and
keeps tuning choices in a separate working copy.

After an uncertain submission, retrying the same request in the same browser
tab reuses its request key. The browser remembers a request fingerprint and
the key until it receives the run ID. This recovery requires browser storage
and Web Crypto. Check the task list first when using another tab or device.

## Studio preferences

Use the fixed language and theme controls in the Studio header. Studio defaults
to English and the system theme. In a platform deployment, preferences are shared by the
project and restored when Studio reconnects. Run `tributo-server --migrate`
before using this feature. Catalog-only deployments store preferences in the
current browser.

## Targeted verification

```sh
uv sync --locked --extra dev
uv pip install -r server/pyproject.toml
PYTHONPATH=server/src uv run --locked --no-sync pytest server/tests tests/training/test_catalog.py tests/test_cli_algo.py
npm --prefix studio run test
```
