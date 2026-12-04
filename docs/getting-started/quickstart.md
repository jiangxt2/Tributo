# Run the local bounded-data quickstart

Create a local Parquet dataset, read it with the ingestion gateway, and
write a copy with the write gateway. The scripts start a local Ray runtime.

## Prepare the Core environment

Follow the [source release setup](installation.md#use-a-source-release)
to clone the release and install its locked dependencies. Run the commands
below from the checked-out `Tributo` directory.

## Create the local input

Run the repository-backed input generator from the source checkout:

```bash
uv run --locked --no-sync python \
  docs/examples/doc_code/create_quickstart_data.py
```

The script creates `tributo-quickstart/input.parquet` with a deterministic
schema and eight rows:

```{literalinclude} ../examples/doc_code/create_quickstart_data.py
:language: python
:caption: create_quickstart_data.py
```

## Read and write through Tributo

```bash
uv run --locked --no-sync python \
  docs/examples/doc_code/local_data.py \
  tributo-quickstart/input.parquet \
  tributo-quickstart/output
```

The example owns a one-CPU local Ray runtime, prints the native schema and read
receipt, and copies the input through `WriteGateway` with overwrite semantics.

## Inspect the result

Confirm that the command prints `committed=True` and that
`tributo-quickstart/output` contains the copied Parquet data. Tributo records
the selected Provider, Binding, engine version, and write evidence without
duplicating the data plane owned by Ray Data.

## Continue to training and inference

Use the [end-to-end case](../examples/end-to-end.md) to train, tune, and serve a
model. Use the [read guide](../data/user-guides/read-data.md) and
[write guide](../data/user-guides/write-data.md) for storage and connector options.
