# Overview

Ray provides distributed execution through Ray Jobs, Ray Data, Ray Train,
Ray Tune, and Ray Serve. Tributo provides the configuration, extension,
validation, and model lifecycle contracts around those services.

Tributo is not a Kubernetes control plane or a multi-tenant ML platform. It
does not provide cluster provisioning, RBAC, quota management, or approval
workflows.

## End-to-end workflow

```text
bounded source -> Ray Data -> algorithm -> Bundle -> inference
                                                -> explainability
```

Use the [support matrix](../reference/support-matrix.md) to distinguish stable
features from alpha contracts and planned extension points.

## Start here

Follow [Getting started](../getting-started/index.md) to choose a local workflow
or submit to a Ray cluster.
