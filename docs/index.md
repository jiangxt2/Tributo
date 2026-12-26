# Getting started

Read and write a small Parquet dataset with Tributo, then continue to
training, tuning, and inference on Ray.

## Prepare the environment

Use Python 3.12 or 3.13 and install the 2.3.0 documentation branch with its
locked dependencies and verified examples. This example uses Tributo 2.3.0
and Ray 2.59.0.

```bash
git clone --branch releases/2.3.0 --depth 1 https://github.com/jiangxt2/Tributo.git
cd Tributo
uv sync --locked --no-dev
```

See the [installation guide](getting-started/installation.md) for PyPI and
optional dependencies.

## Create the input

Generate a Parquet dataset containing eight rows with `message_count`,
`call_duration`, and `label` columns.

```bash
uv run --locked --no-sync python \
  docs/examples/doc_code/create_quickstart_data.py
```

The script writes `tributo-quickstart/input.parquet` in the current directory.

## Read and write the data

Run the local example to read the dataset through the ingestion gateway and
write a Parquet copy through `WriteGateway`. The script starts a one-CPU Ray
runtime and prints the schema and receipts.

```bash
uv run --locked --no-sync python \
  docs/examples/doc_code/local_data.py \
  tributo-quickstart/input.parquet \
  tributo-quickstart/output
```

## Check the result

Confirm that the write receipt contains `committed=True` and that
`tributo-quickstart/output` contains the copied Parquet data. The write uses
overwrite mode. Use a new directory if the output path contains data you need.

## Continue with a task

- [Try Studio](studio.md) to train and run batch inference in a browser from a development checkout.
- [Read and write data](data/index.md), including files and databases.
- [Train a model](how-to/training.md) and [tune its hyperparameters](how-to/tuning.md).
- [Run batch inference](how-to/inference.md) or [serve an ONNX Bundle](how-to/serving.md).
- [Run the full case](examples/end-to-end.md) locally, on Ray Jobs, or on KubeRay.

```{toctree}
:hidden:
:maxdepth: 4

Getting started <getting-started/index>
Data <data/index>
Training and tuning <algorithms/index>
Inference <inference/index>
End-to-end case <examples/end-to-end>
Reference <reference/index>
```
