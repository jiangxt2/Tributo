# Architecture

The [system landscape](system-landscape.md) shows the boundary between
Tributo, Ray, and external systems.

## Choose a topic

Read the [product scope](product-scope.md) for component responsibilities and
the [call chain inventory](call-chain-inventory.md) for the main execution paths.

## Model export validation

Select checks according to the [testing guide](../developer/testing.md). For
changes affecting model export on a real cluster, the external model export
runner checks component versions and first-party conformance in Docker.

```bash
./scripts/run_model_export_it.sh --suite ci
```

Use `--suite full` when the change also needs the S3 and MinIO contract cases.
The runner uses a dedicated Compose project for the run.

```{toctree}
:maxdepth: 1

system-landscape
product-scope
call-chain-inventory
ray-first-torch-recipes
distributed-graph-training
x-learner-causal-training
migration-safety
benchmark-protocol
version-policy
decision-log
../adr/001-data-and-bundle-contracts
../adr/002-broker-plugin-boundary
```
