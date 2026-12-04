# Architecture

These documents describe Tributo's product boundary, execution chains,
compatibility policy, and architectural decisions.

The [System Landscape](system-landscape.md) gives the shortest visual overview
of the framework boundary, Ray execution runtime, and external systems.

## Choose a topic

Start with the system landscape and product scope to understand which
responsibilities belong to Tributo and Ray. Read the call chain inventory
when changing a data, training, or inference path.

The migration and version documents describe compatibility and recovery
boundaries. Architecture decisions and historical validation records provide
context for maintainers reviewing changes to those contracts.

```{toctree}
:maxdepth: 1

system-landscape
product-scope
call-chain-inventory
walking-skeleton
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
