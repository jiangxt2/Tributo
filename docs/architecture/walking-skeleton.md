# Walking skeleton

This page describes a historical model-export validation. Its Trainer-based
job, MLflow Hook, and external-service tests have been removed; consult the
current test manifest for executable suites.

```text
isolated Docker Compose project
  → Ray Jobs API
  → Ray Data Parquet
  → XGBoostTrainerImpl
  → S3 Bundle (ONNX + UBJ)
  → BundleReader
  → Ray Data map_batches
  → Ray Serve HTTP
```

The historical job recorded committed-Bundle provenance through the former
MLflow Hook without creating an MLflow Model Version.

## Historical Runtime Topology

The former Compose setup started one Ray head, one
independent Ray worker, MinIO, and MLflow under the `model-export` profile. The
test submitted `tests/integration/jobs/model_export_architecture_job.py` through
the Ray Jobs HTTP API; it did not start a host-local Ray runtime or execute the
job directly in the head container.

No service published a fixed host port or used a fixed container name. The
Compose project name was unique per run, so the gate could not attach to,
restart, or remove an existing container.

## Historical Contracts Exercised

| Boundary | Evidence |
|----------|----------|
| Version contract | The job checked Python, Ray, MLflow, boto3, botocore, XGBoost, ONNX, ONNX Runtime, onnxmltools, Torch, Transformers, PyArrow, and pandas against the version contract. |
| Training lifecycle | A first-party XGBoost trainer receives an explicit Bundle URI, uses its default ONNX opset 12 and UBJ targets, and returns the stable `TrainingResult` fields. |
| Bundle publication | Both required artifacts commit to MinIO in one immutable Bundle and expose `inference → onnx-model`. |
| Integrity | `BundleReader` verifies the exact committed manifest bytes and artifact digests before materialization. |
| Batch inference | The ONNX artifact is loaded through the Bundle role and used by Ray Data `map_batches`. |
| Online inference | Ray Serve loads the same Bundle and returns predictions through HTTP. |
| Provenance | The explicit required MLflow Hook records one run and zero Model Versions. |
| Distributed execution | Ray reports both the head and the independent worker alive while the Ray Job runs. |

The first-party conformance suite ran in the same pinned Linux image before
the golden path. It covers the XGBoost ONNX/UBJ/JSON exporters, Torch
ONNX/Safetensors/PT2 exporters, Hugging Face ONNX exporter, ONNX quantizer,
Structure and ONNX Runtime validators, and Ray checkpoint source providers.

## Historical Component Versions

The historical gate used a pinned component-version contract. The current
contract is defined by `tests/integrations/component-versions.env`, `uv.lock`,
and `tests/integration/test_it_component_versions.py`.

## Current Model Export Validation

`ci/test-suites.json` reports the external model-export suite when relevant
code changes. From an approved Docker environment, the lifecycle-owned runner
executes the component-version and first-party conformance tests:

```bash
./scripts/run_model_export_it.sh --suite ci
```

The `ci` name describes this bounded external suite; it does not restore the
removed walking-skeleton job or MLflow Hook. Cleanup is scoped to the
run-specific Compose project.

## Full-Flow External Verification

The same lifecycle-owned runner exposes a release-oriented full suite that is
also excluded from every GitHub Actions workflow:

```bash
./scripts/run_model_export_it.sh --suite full
```

Full mode adds the S3/MinIO contract suites. It uses a unique Compose project,
retains test and service logs, and cleans up only resources owned by that project.

## Deliberate Exclusions

| Excluded | Boundary |
|----------|----------|
| GPU training | The external validation is CPU-only. |
| DNN/PU full training | Their Bundle vertical slices and exporter/source conformance are separate integration tests. |
| MLflow Model Version/Alias | No built-in MLflow integration is provided. |
| Cross-process Hook recovery | PostgreSQL, Outbox, and asynchronous workers require a separate scope amendment. |

<!-- END -->
