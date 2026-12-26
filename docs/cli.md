# CLI reference

The command reference below is generated from `tributo.cli:main`. Adding,
removing, or changing a Click command updates this page without maintaining a
second command table.

```{click} tributo.cli:main
:prog: tributo
:nested: full
```

## Local Studio

After [installing Studio](studio.md), run `tributo studio` to open
`http://127.0.0.1:8080`. Use `--port` to change the port, `--no-browser` to
print the URL without opening it and `--data-dir` to choose a persistent
workspace. The default is `~/.tributo/studio`. Add `--demo` for 30 days of
sample charts. Built-in datasets are available without this flag.

## Configuration

Commands that accept configuration files use JSON. YAML files are rejected.
The `--source` option used by data commands accepts canonical source JSON.

## Exit behavior

Click reports malformed options and missing arguments with exit code 2.
Tributo runtime failures use a nonzero exit status and write their error
message to standard error.

```bash
uv run tributo --help
uv run tributo submit --help
uv run tributo serve grpc start --help
```

Commands that submit to an attached Ray cluster require a reachable dashboard
or Jobs endpoint. `submit --master local --wait` owns a local Ray runtime;
managed targets require an explicit provider and wait for completion. Generating
`--help` and this reference does not contact those services.

## Component guides

- Use [Algorithms and training](algorithms/index.md) for `algo` and `tune`.
- Use [Model lifecycle](model-lifecycle/index.md) for `export` and `export-gc`.
- Use [Inference and serving](inference/index.md) for `explain` and `serve`.
- Use [Ray clusters](ray-jobs/index.md) for `submit`, `status`, `logs`, `stop`,
  and `inspect`.
