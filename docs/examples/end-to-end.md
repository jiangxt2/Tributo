# Run an end-to-end classification case

Train an XGBoost classifier on generated tabular data. Search two tree depths,
publish the selected model as a Bundle, and compare persisted batch predictions
with an HTTP response from Ray Serve. Use the same program locally, on a
multi-node Ray cluster, or in a KubeRay RayJob.

## Install the release

Use Python 3.12 and Tributo 2.3.0. On Linux, install the CPU-only XGBoost
extra. Use the standard XGBoost extra on Apple Silicon (macOS 12+).

```bash
python -m venv .venv
source .venv/bin/activate
```

On Linux:

```bash
python -m pip install "tributo[xgboost-cpu]==2.3.0" "ray==2.59.0" "xgboost-cpu==3.3.0"
```

On Apple Silicon (macOS 12+):

```bash
python -m pip install "tributo[xgboost]==2.3.0" "ray==2.59.0" "xgboost==3.3.0"
```

Save {download}`classification_case.py <doc_code/classification_case.py>` in the
current directory. Every command below uses that file. For a remote Ray
runtime, install the same Python dependencies on the head and workers.

## Run each step locally

Use a machine with enough resources for two XGBoost training workers, Ray
Data, and the Tune trial. The program creates its own Ray runtime for local
steps. Use a new output directory for each run.

```bash
python classification_case.py prepare --workspace ./classifier
python classification_case.py tune --workspace ./classifier --profile local
python classification_case.py train --workspace ./classifier --profile local
python classification_case.py predict --workspace ./classifier --profile local
python classification_case.py serve --workspace ./classifier --profile local
```

| Step | What to check |
| --- | --- |
| Prepare | Four Parquet files for each split. Train and validation each contain 640,000 rows and the test split contains 128. The two training workers need several physical Parquet blocks. |
| Tune | Both trial depths complete. `best-parameters.json` records the winner by validation log loss. |
| Train | `training-result.json` records the Bundle digest, validation metric, and two training workers. |
| Predict | `predictions/` contains one prediction per test row. `prediction-result.json` records the write receipt and holdout accuracy. |
| Serve | `serving-result.json` records an HTTP response for two examples, with the same probabilities as the persisted batch output. |

The final step deploys a temporary Ray Serve application, calls it over HTTP,
and stops the application. It uses port 8000. Run all five steps together by
passing `all` and a new workspace.

To run the prediction step through the CLI, serialize the `InferenceRequest`
constructed in `predict()` using `model_dump_json()`. Keep the trained Bundle
digest and test input, and use a separate Parquet output path when comparing
with SDK predictions.

```bash
tributo infer --master local --config inference.json --json
```

## Submit the case to a Ray cluster

Use a reachable Ray Jobs dashboard and an identical writable shared filesystem
mount on the head and workers. Run the following from a directory containing
only the example program. Setting `--working-dir` uploads that program to Ray Jobs.

```bash
export RAY_ADDRESS=http://127.0.0.1:8265
ray job submit --address "$RAY_ADDRESS" --working-dir . -- \
  python classification_case.py all --profile cluster \
  --workspace /shared/tributo-classifier
```

Set `RAY_ADDRESS` to your Ray Jobs endpoint. For a remote dashboard,
`127.0.0.1` can be the local end of a tunnel. Read the outputs from the shared
filesystem. Check the two entries in `execution_receipt.workers` in
`training-result.json` for training placement.

See the [Ray Jobs guide](../ray-jobs/index.md) for submission and monitoring.

## Submit the case with KubeRay

Use a Kubernetes namespace with the KubeRay operator and a read-write shared PersistentVolumeClaim
that can mount on the head and all workers. The manifest expects a claim named
`tributo-classification`. Make the image available to the Kubernetes nodes
and set both Ray container image references to it.

Save {download}`classification.Dockerfile <doc_code/classification.Dockerfile>`
and build the release image. Replace `<registry>` with a registry your
Kubernetes nodes can pull from.

```bash
docker build --tag <registry>/tributo-classification:2.3.0 \
  --file classification.Dockerfile .
docker push <registry>/tributo-classification:2.3.0
```

The Dockerfile pins the Ray base and installs Tributo 2.3.0 with CPU XGBoost.
Use the built image in both container entries in the RayJob manifest.

Save {download}`classification_rayjob.yaml <doc_code/classification_rayjob.yaml>`
next to the program. Set the namespace explicitly.

```bash
export CASE_NAMESPACE=tributo-examples
kubectl -n "$CASE_NAMESPACE" create configmap tributo-classification-code \
  --from-file=classification_case.py
kubectl -n "$CASE_NAMESPACE" apply -f classification_rayjob.yaml
kubectl -n "$CASE_NAMESPACE" get rayjob tributo-classification -w
```

Check `status.jobStatus` for `SUCCEEDED`. Save
{download}`classification_results.yaml <doc_code/classification_results.yaml>`,
set its image to the same registry image, and print the four result files:

```bash
kubectl -n "$CASE_NAMESPACE" apply -f classification_results.yaml
kubectl -n "$CASE_NAMESPACE" logs -f pod/tributo-classification-results
```

The result Pod reads the same claim. Read the RayJob submitter logs when
diagnosing a failed job. See the
[KubeRay guide](../how-to/kuberay-submission.md) for submission and cleanup.

## Interpret the results

Tune selects from the validation split. The accuracy threshold in the
example applies only to its deterministic holdout data. The persisted
prediction IDs must cover all test rows exactly once, and each probability
vector must sum to one. The online request uses two rows from the same
holdout and the same model Bundle.
