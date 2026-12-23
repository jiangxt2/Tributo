# Submit jobs on a cluster

Follow the [KubeRay classification case](../examples/end-to-end.md#submit-the-case-with-kuberay)
for a native RayJob that tunes, trains, publishes a Bundle, and checks batch
and HTTP predictions. It supplies the RayJob manifest and its required shared
storage and code mounts.

`tributo.kuberay_submission` provides an optional adapter for an existing
Kubernetes cluster with the KubeRay operator installed. Install the optional
`kuberay` extra. Tributo does not install the operator or create a Kubernetes
cluster.

For the simplified fixed-size worker profile, construct `KubeRayJobRequest`
and call `KubeRayJobSubmitter.submit`. For other KubeRay capabilities, call
`submit_manifest` with a native `ray.io/v1` RayJob dictionary. The dictionary
must contain `metadata.name` and `metadata.namespace`. Kubernetes and KubeRay
validate the remaining fields. The adapter leaves the supplied RayJob spec
unchanged and reserves the `tributo.io/native-request-sha256` annotation to
reconcile identical submissions while the RayJob exists. A conflicting request
with the same name is rejected; after deletion, the same name can be reused.
If the native spec omits `jobId`, `submission_id` may initially be `None`;
the RayJob status exposes the operator-assigned job ID once available.
For simplified RayJobs created before the content annotation was added,
reconciliation uses the existing request digest. A caller-provided digest must
identify the same request whenever it is reused.

Use `get_status`, `wait`, and `get_logs` to inspect a submitted RayJob. Logs
returned by `get_logs` are from the Kubernetes submitter Pods used in
`K8sJobMode`. `HTTPMode` and `SidecarMode` have no standalone submitter Pod,
so an empty result does not mean the job produced no logs. Use Kubernetes or
Ray's logging facilities for other logs. `cleanup` deletes the RayJob and uses
its UID when available. `wait_deleted` observes only RayJob deletion; cluster
and Pod deletion must be observed separately.

The native configuration is a KubeRay API object and is separate from the
Tributo CLI's JSON configuration. Choose images, storage and credentials that
are accessible to the Ray pods. Avoid putting credentials in RayJob metadata.
The Ray worker Pod configuration and the algorithm's worker resource requests
are separate. Autoscaling must be configured in the native RayCluster spec;
the simplified profile keeps a fixed number of worker Pods.
