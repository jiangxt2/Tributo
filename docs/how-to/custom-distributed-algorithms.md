# Custom distributed algorithms

Tributo accepts trusted Python packages through a narrow descriptor SPI. A
package can be pre-installed in the selected image Profile, supplied as a
reviewed code-only Wheel through Ray Job `py_modules`, or supplied as a
reviewed offline Bundle containing a complete Wheelhouse. Tributo does not
resolve plugin dependencies online, isolate arbitrary code, hot reload
packages, or maintain multiple plugin versions.

A wheel supplied through `py_modules` must be code-only: its Core Metadata must
not contain `Requires-Dist` entries. Ray installs such wheels with pip into a
job-local target directory, so declared dependencies would invoke dependency
resolution during job startup. Tributo, sklearn, and every other runtime
dependency must already exist in the reviewed Ray image. A package installed
while building that image can use normal locked build-time dependencies.

## Select the runtime distribution mode

The runtime contract is explicit at Job submission time. The platform selects
an immutable `ImageProfile`; the caller supplies an `AlgorithmArtifact` only
when the algorithm is not already in that image:

```python
from tributo.algorithms import AlgorithmArtifact, ImageProfile
from tributo.training import submit_training_job


profile = ImageProfile(
    profile_id="sklearn.cpu.v1",
    image_uri="registry.internal/tributo/sklearn:2026.08",
    image_digest="<64-lower-case-sha256>",
    python_version="3.12",
    sys_platform="linux",
    platform_machine="x86_64",
    wheel_tags=("py3-none-any",),
    algorithm_ids=("example.random_forest",),
    installed_distributions={
        "pip": "24.3.1",
        "scikit-learn": "1.6.1",
        "numpy": "2.2.6",
    },
)
artifact = AlgorithmArtifact(
    source="/trusted-artifacts/my_algorithm-1.0.0-py3-none-any.whl",
    package_name="my-algorithm",
    package_version="1.0.0",
)

job_id = submit_training_job(
    "python train.py",
    working_dir="./application",
    algorithm_artifact=artifact,
    image_profile=profile,
)
```

For a PyPI installation, the submitter uses the Tributo version installed on
the cluster. Set `working_dir` to the application directory if `train.py` needs
to be uploaded. Omit it if the entrypoint is already available on the cluster.
When developing against a Tributo checkout, use `project_root` to select which
Tributo source tree to upload as a code override.

The default `image_py_modules` mode validates the Wheel locally and passes it
to Ray as `runtime_env.py_modules`. Its Core Metadata must contain no
`Requires-Dist` entries. Dependencies must already be present in the selected
image Profile; `declared_dependencies` or a registration's
`EnvironmentSpec.dependencies` are checked against that inventory before the
Ray Job is submitted. A local Wheel may instead be an immutable HTTPS/S3 URI
with its SHA-256, package identity, entry-point names, and Wheel tags declared
explicitly.

An `EnvironmentSpec` can also declare `dependency_alternatives` as groups of
PEP 508 requirements. Each group needs at least two distinct distribution
names; exactly one active alternative must be installed and satisfy its own
version constraint. Markers are evaluated against the target image at
preflight and in the process running the algorithm runtime. For Ray Train
strategies that process is the orchestration process; this check does not
attest each underlying training worker. The execution receipt records the
distribution and version observed by that process. A framework-owned training
worker can call the documented helper `tributo.algorithms.validate_worker_environment`
with its `EnvironmentSpec` before accessing data. The returned mapping can be
included in that worker's `WorkerExecutionEvidence.environment_versions`;
the caller is responsible for gathering it from each worker. Alternative groups
do not install packages: the image or selected offline requirements must supply them.

For an offline Wheelhouse, pip may retain a compatible image distribution even
when a different version is available in the Wheelhouse. Preflight checks the
image version unless the installation input requires it to be replaced, such as
an explicit Wheel path or an active requirement that excludes that version.
When alternatives are declared, offline preflight rejects extras activated by
active lock entries or dependencies of explicitly selected or required Wheels.
Expand those extras into ordinary installation requirements before building the
Bundle. Image Profiles record installed distribution versions, not their
dependency metadata, so preflight cannot inspect the actual dependencies of
retained image distributions.

The Wheel's `tributo.algorithms` entry point is automatically selected through
the existing plugin discovery path. Tributo sets `TRIBUTO_PLUGINS` for the
entry point recorded by the artifact, so the Driver's normal descriptor
discovery and `TrainingAlgorithmRegistry` bootstrap register it for this Job.
One Job has one active algorithm entry point. This is Job-local registration;
it does not mutate a global registry.

## Use an offline Wheelhouse

Use `offline_wheelhouse` when the algorithm has Python dependencies that are
not in the image and the complete, already-built dependency closure is allowed
to travel with the Job. A standard Bundle is:

```text
algorithm-bundle/
├── manifest.json
├── algorithm.whl                         # optional friendly root copy
├── requirements.lock
└── wheelhouse/
    ├── my_algorithm-1.0.0-py3-none-any.whl
    ├── dependency_a-3.2.0-py3-none-any.whl
    └── dependency_b-1.4.0-py3-none-any.whl
```

`requirements.lock` must keep all installation controls inside the file:

```text
--no-index
--find-links ${RAY_RUNTIME_ENV_CREATE_WORKING_DIR}/wheelhouse
${RAY_RUNTIME_ENV_CREATE_WORKING_DIR}/wheelhouse/my_algorithm-1.0.0-py3-none-any.whl
```

Tributo verifies the manifest file digests, Wheel metadata, Wheel tags,
`Requires-Dist` closure, and the absence of HTTP(S), VCS, index, editable,
constraint, and nested-requirements references. The Wheel may retain standard
`Requires-Dist` metadata in this mode. The image must explicitly allow offline
pip, and all relevant dependency Wheels must be present in the Bundle or
already listed in the image Profile.

The selected image must also contain `pip` in its Ray process environment.
Ray 2.59.0 creates the `runtime_env.pip` environment by cloning the active
Python environment; an image built with UV should bootstrap pip during image
construction (for example, with Python's bundled `ensurepip`) and list its
version in `ImageProfile.installed_distributions`. This is an image-build
operation and does not access an index during Job startup.

```python
offline_artifact = AlgorithmArtifact(
    source="/trusted-artifacts/my-algorithm-bundle",
    mode="offline_wheelhouse",
)

job_id = submit_training_job(
    "python train.py",
    algorithm_artifact=offline_artifact,
    image_profile=profile,
)
```

In this mode the Bundle supplies Ray's single `working_dir`. Ray expands
`${RAY_RUNTIME_ENV_CREATE_WORKING_DIR}` relative to that directory. The
training entrypoint therefore must be present in the selected image or in the
Bundle itself. Tributo does not silently merge a second project directory into
the Bundle; if the training code must be uploaded separately, use the
code-only `py_modules` mode or build one reviewed application Bundle containing
both the entrypoint and the offline dependency files.

For an internal HTTPS/S3 Bundle URI, the URI must identify an immutable ZIP
archive; a remote directory URI is not a valid Ray `working_dir` source. The
archive must expand directly to `manifest.json`, `requirements.lock`, and
`wheelhouse/` (without an extra top-level directory). Pass the archive
SHA-256, package identity, entry-point names, and the attested `manifest`
metadata in `AlgorithmArtifact`. Tributo can then perform the same fail-closed
preflight without downloading or resolving anything on the submitting host;
Ray fetches the fixed `working_dir` archive when it creates the Job runtime
environment. This still requires the Ray nodes to be authorized to read the
internal artifact store, but it does not require a pip index or a separate pip
service.

Ray's `pip_install_options` is an argv list, not a shell command. Therefore
the `${RAY_RUNTIME_ENV_CREATE_WORKING_DIR}` expansion belongs in
`requirements.lock`, while Tributo supplies the fixed options
`--disable-pip-version-check` and `--no-cache-dir`. The generated runtime
environment is equivalent to:

```yaml
pip:
  packages:
    - "-r ${RAY_RUNTIME_ENV_CREATE_WORKING_DIR}/requirements.lock"
  pip_check: true
  pip_install_options:
    - --disable-pip-version-check
    - --no-cache-dir
```

`pip_check: true` is a whole-environment health check in Ray 2.59.0's normal
`--system-site-packages` runtime environment; it is not the Wheelhouse
closure check. Image Profiles should be published only after a clean baseline
`python -m pip check`. Ray's pip API has no option to ignore selected baseline
lines: if an explicitly approved historical conflict is recorded in
`pip_check_baseline`, Tributo sets `pip_check` to `false` for that Bundle and
records the waiver in the distribution receipt. Such a Profile must be
treated as an exception and remediated before production promotion; the
waiver must never be attributed to the user algorithm.

## Joblib estimator integration

Use the declared `RAY_JOBLIB_ESTIMATOR` strategy for a compatible estimator
recipe, constructed with `AlgorithmBuilder.from_joblib_estimator_recipe()`.
Its `EnvironmentSpec` supplies dependency constraints to artifact preflight.

## Choose an image Profile

Profiles are immutable compatibility records, not an algorithm resolver. A
deployment may publish separate CPU, GPU, PyTorch, sklearn, or algorithm-family
Profiles. Python, Ray, native-library, CUDA/NCCL, and Wheel-tag compatibility
must be established when the image is built and tested. Tributo validates the
selected Profile and its digest at submission; it does not switch clusters or
build an image during training. `wheel_tags` and the target marker fields
(`python_version`, `sys_platform`, and `platform_machine`) are mandatory for
artifact preflight. A non-empty `algorithm_ids` allowlist is enforced against
an offline Bundle's manifest; an empty allowlist means that the Profile does
not restrict the algorithm family.

## Migrate legacy PyTorch extensions

The unified Torch API replaces the former recipe and framework-native PyTorch
entry points. The migration is intentionally source-breaking; there are no
legacy aliases or compatibility adapters.

| Legacy API or hook | Unified Torch replacement |
| --- | --- |
| `TorchTrainingRecipe.model_factory()` and `loss_factory()` | `TorchRecipe.build_modules(TorchBuildContext)` returning a `TorchModuleSet` |
| `TorchTrainingRecipe.optimizer_factory()` | `TorchRecipe.configure_optimizers()` returning `TorchOptimizationPlan` |
| `TorchTrainingRecipe.metric_factories()` | Typed contributions from `training_step()` / `validation_step()` plus declarations from `metric_plan()` |
| `TorchTrainingRecipe.forward()` and `compute_loss()` | Algorithm-owned `training_step()` / `validation_step()` |
| `TrainingRecipeV2.build_modules(config)` | `TorchRecipe.build_modules(TorchBuildContext)` |
| `TrainingRecipeV2.batch_adapter()` | `TorchRecipe.adapt_batch(batch, TorchBatchContext)` returning `TorchBatch` |
| `TrainingRecipeV2.training_step()` and `validation_step()` | The same named typed hooks returning `TorchStepResult` with explicit numerator/normalizer contributions |
| `TrainingRecipeV2.optimization_plan()` | `TorchRecipe.configure_optimizers()` |
| `TrainingRecipeV2.metric_plan()` callable factories | `TorchRecipe.metric_plan()` reducer declarations; step hooks return metric contributions |
| `TrainingRecipeV2.checkpoint_codec()` | Core-owned checkpoint reporting and `TorchCheckpointDescriptor`; no Recipe-owned serialization hook |
| PyTorch `FrameworkNativeAlgorithm.validate_environment()` and `bind_datasets()` | `RayTorchAdapter.validate_environment(context)` and `bind_datasets(datasets, context)` |
| PyTorch `FrameworkNativeAlgorithm.build_trainer()` | Removed; Core owns the sole `TorchTrainer`, while the Adapter supplies `worker_config()` and `train_loop_per_worker()` |
| PyTorch `FrameworkNativeAlgorithm.collect_evidence()` | Core-owned evidence collection from bounded worker reports |
| PyTorch `FrameworkNativeAlgorithm.checkpoint_source()` | `RayTorchAdapter.checkpoint_source(result, context)` |
| `RayTorchRecipeSourceProvider` / `TorchRecipeSourceOptions` | `RayTorchSourceProvider` / `TorchSourceOptions`; Recipes use Core reconstruction, while Adapters provide `artifact_plan()` and `open_export_source()` |

Registration and runtime identities migrate as follows:

| Legacy registration | Unified registration |
| --- | --- |
| `AlgorithmBuilder.from_torch_recipe()` | `AlgorithmBuilder.from_torch()` |
| `AlgorithmBuilder.from_training_recipe_v2()` | `AlgorithmBuilder.from_torch()` |
| PyTorch `FrameworkNativeAlgorithm` registrations | `AlgorithmBuilder.from_torch_adapter()` with `RAY_TRAIN_TORCH` |
| Legacy PyTorch Runtime IDs | `tributo.ray_train_torch` |
| `ray-torch-recipe-v1` Source Provider | `ray-torch-v1` |

## Use a low-code PyTorch recipe

For Core-owned training, subclass `TorchRecipe` and implement the typed
`build_modules`, `adapt_batch`, `training_step`, `configure_optimizers`,
`metric_plan`, and `artifact_plan` hooks. The default `validation_step` uses
`training_step` in the Core evaluation loop. Override it when evaluation
needs different computation or when the training hook has training-only side
effects. Core owns the Ray Trainer, data routing, checkpoint transport, and
Bundle publication. For a framework-owned training loop, subclass
`RayTorchAdapter` to validate the environment, bind role datasets, and receive
a Core-selected checkpoint context. Core controls Trainer creation and the
execution plan for both integration paths.

```python
from tributo.algorithms import (
    TorchArtifactPlan,
    TorchMetricPlan,
    TorchModuleSet,
    TorchOptimizationPlan,
    TorchRecipe,
    TorchStepResult,
)
from tributo.algorithms.torch_components import (
    binary_accuracy,
    binary_cross_entropy_loss,
    dense_column_batch,
)


class BinaryLinearRecipe(TorchRecipe):
    def build_modules(self, context):
        import torch

        return TorchModuleSet(
            {"model": torch.nn.Linear(2, 1), "loss": torch.nn.BCEWithLogitsLoss()}
        )

    def adapt_batch(self, batch, context):
        import torch

        return dense_column_batch(
            batch, context, feature_dtype=torch.float32, target_dtype=torch.float32
        )

    def training_step(self, modules, batch, context):
        predictions = modules["model"](batch.positional[0])
        return TorchStepResult(
            outputs={"prediction": predictions},
            loss=binary_cross_entropy_loss(predictions, batch.targets),
            metrics={"accuracy": binary_accuracy(predictions, batch.targets)},
        )

    def configure_optimizers(self, modules, context):
        import torch

        return TorchOptimizationPlan(torch.optim.Adam(modules["model"].parameters(), lr=1e-3))

    def metric_plan(self, context):
        return TorchMetricPlan({"accuracy": "sum_count", "train_loss": "sum_count"})

    def artifact_plan(self, context):
        return TorchArtifactPlan(
            source_kind="torch_module",
            input_signature=(
                {"name": "features", "dtype": "float32", "shape": ("batch", 2)},
            ),
            output_signature=(
                {"name": "prediction", "dtype": "float32", "shape": ("batch", 1)},
            ),
            targets=(
                {
                    "name": "onnx-model",
                    "format": "onnx",
                    "exporter_id": "torch-onnx-v1",
                },
            ),
            roles={"inference": "onnx-model"},
        )
```

This example binds two scalar feature columns and a binary label. The batch
helper stacks the features in binding order. The loss and accuracy helpers
return sums and row counts for Core to reduce. Each helper can be used
independently. Use a custom adapter for weighted batches or different input
layouts.

Use `AlgorithmBuilder.from_torch()` to register a Recipe. For the example
above, declare `accuracy` with the `sum_count` reducer. The builder supplies
the `train_loss` reducer by default. When passing
an explicit `TorchPolicy`, you can omit the builder's `metric_reducers` and
use the policy's values. The recipe's `metric_plan()` must agree with the
policy. Existing plugins can keep passing explicit reducers. Tune objective
direction, required dataset roles, and intermediate reporting are separate
from distributed reduction. For each ordinary loss, the Recipe supplies a
numerator and a normalizer. The algorithm package defines any composite
reducer, and Core owns the collectives and scaling for Recipes.

Use `AlgorithmBuilder.from_torch_adapter()` with a `TorchPolicy` whose
`loop_owner` is `"adapter"`. Omit the builder's `metric_reducers` to inherit
the policy's values. Explicit reducers must still agree with the policy after
normalization, and the Adapter's `metric_plan()` must agree at runtime.

By default, `bind_datasets()` selects the available datasets for roles declared
by the current stage, and `worker_config()` returns an empty mapping. Override
these hooks for custom data binding or Worker settings such as sampling
parameters. Core validates the returned datasets and Worker settings. The
Adapter supplies environment validation, the Worker training loop, and the
metric plan.

Use `report_torch_checkpoint()` or, for partitioned graph input,
`report_torch_graph_checkpoint()` to report checkpoints from the Worker loop.
For model delivery, use `checkpoint_source()` to select the checkpoint and
`artifact_plan()` and `open_export_source()` to describe and open the model
source. A training-only run does not publish a Bundle.

The complete independent package used by conformance lives under
the installed algorithm Wheel. It contains no Tributo private Runtime import,
Ray worker loop, checkpoint upload, Bundle publisher, or deployment code.
Default Recipes receive role-routed datasets; the Core Runtime owns sharding,
checkpoint handling, evidence and Bundle publication.

### Compute classification and regression contributions

Use these Python helpers inside a Recipe's `training_step`. They operate on
in-memory tensors and require no job configuration or CLI options. Core
normalizes the differentiable loss sum across the accumulation window.
Declare each metric with `sum_count` in both the Recipe and its policy. Core
sums each numerator and denominator across batches and Workers before
dividing. Return the same metric keys for an empty batch. Its loss still
supports backward and its contributions have zero counts.

For binary classification, `binary_precision`, `binary_recall`, and
`binary_f1` use the same decision rule as `binary_accuracy`. A logit of zero
or greater predicts class 1. Supply finite floating-point logits and labels of
0 or 1 with matching shapes. Precision counts true positives over predicted
positives. Recall counts true positives over actual positives. F1 divides
twice the true positives by the sum of predicted and actual positives.

A batch with a zero denominator contributes `(0, 0)` for that metric.
If the global denominator is zero, Core omits the metric from periodic
reports and raises an error during final reduction. For example, only
declare precision if you expect at least one positive prediction in each
evaluated split.

For multiclass classification, pass raw logits with at least two classes
and zero-based integer labels of shape `(rows,)` or `(rows, 1)`. When you
use `dense_column_batch` with an integer label column, omit the binary
example's `target_dtype=torch.float32` to preserve the indices. The helpers
reject out-of-range indices, including `-100`.

```python
from tributo.algorithms import TorchStepResult
from tributo.algorithms.torch_components import (
    multiclass_accuracy,
    multiclass_cross_entropy_loss,
)


def classification_step(logits, labels):
    return TorchStepResult(
        outputs={"logits": logits},
        loss=multiclass_cross_entropy_loss(logits, labels),
        metrics={"accuracy": multiclass_accuracy(logits, labels)},
    )
```

For single-target regression, predictions and targets can each have shape
`(rows,)` or `(rows, 1)`. The helpers match them row by row. This example
optimizes mean squared error (MSE) and reports mean absolute error (MAE).
To optimize MAE instead, use `mean_absolute_error_loss`. For a quadratic
loss that becomes linear beyond a positive error threshold, use
`huber_loss(predictions, targets, delta=1.0)`. With either loss, you can
report MSE as a separate metric using `mean_squared_error`.

```python
from tributo.algorithms import TorchStepResult
from tributo.algorithms.torch_components import (
    mean_absolute_error,
    mean_squared_error_loss,
)


def regression_step(predictions, targets):
    return TorchStepResult(
        outputs={"prediction": predictions},
        loss=mean_squared_error_loss(predictions, targets),
        metrics={"mae": mean_absolute_error(predictions, targets)},
    )
```

### Report metrics that need global statistics

Averaging batch scores can give the wrong answer. For example, two equally
sized batches with mean squared errors of 0 and 8 have a global root mean
squared error (RMSE) of 2. Compute the square root after merging the errors.

Use the same `stateful_metrics` declarations in the Recipe's `TorchMetricPlan`
and the `TorchPolicy` passed to `AlgorithmBuilder.from_torch()`. The following
example extends an existing regression policy and keeps its scalar reducers.
The step returns a separate mapping of detached, bounded statistics.

```python
from dataclasses import replace

from tributo.algorithms import TorchMetricPlan, TorchMetricSpec, TorchStepResult
from tributo.algorithms.torch_components import mean_squared_error_loss, metric_states

scores = {"rmse": TorchMetricSpec("rmse"), "r2": TorchMetricSpec("r2")}


def regression_policy(base_policy):
    return replace(base_policy, stateful_metrics=scores)


def metric_plan(self, context):
    return TorchMetricPlan({"train_loss": "sum_count"}, stateful_metrics=scores)


def regression_step(predictions, targets):
    return TorchStepResult(
        outputs={"prediction": predictions},
        loss=mean_squared_error_loss(predictions, targets),
        metric_states=metric_states(predictions, targets, scores),
    )
```

This example assumes the base policy declares only `train_loss`. If the policy
also declares scalar metrics, keep them in the plan and return their ordinary
contributions in `metrics`. Use the same keys and specifications in training
and validation, even for a batch with zero rows. Core reports each score
under its declared name for training and adds `val_` or `test_` for a present
evaluation role. Choose unique names that do not overlap those prefixes,
the loss, progress attributes or Core evidence.

For classification, pass raw logits and labels using the same shapes as
the corresponding accuracy helpers. For example:

```python
from tributo.algorithms import TorchMetricSpec

multiclass_scores = {
    "precision_0": TorchMetricSpec("precision", num_classes=3, average=0),
    "macro_f1": TorchMetricSpec("f1", num_classes=3, average="macro"),
    "weighted_recall": TorchMetricSpec("recall", num_classes=3, average="weighted"),
}
binary_scores = {
    "approx_auc": TorchMetricSpec("roc_auc", thresholds=(0.1, 0.5, 0.9)),
}
```

- For precision, recall and F1, use 2 to 256 classes. An integer selects a
  single zero-based class. A macro average weights each class equally.
  A weighted average uses the number of actual examples in each class.
- Binary ROC-AUC uses the trapezoidal approximation from the built-in
  evaluator. Choose 1 to 256 strictly increasing probability thresholds in
  [0, 1]. A sigmoid probability equal to the threshold counts as positive.
  The result depends on the threshold grid.
- R² requires at least two labels with nonzero variation. ROC-AUC requires
  both binary classes. Undefined class scores make a macro average undefined.
  Weighted averages ignore classes with no actual examples. Other undefined
  scores with positive support make the weighted score undefined.

Core omits undefined scores in periodic reports and raises an error for
undefined final scores. Periodic training scores cover one epoch. The final
training score includes all training batches across epochs. Tune objectives,
optimization direction and reporting frequency remain separate declarations.

These Python hooks work with in-memory tensors under a Core-owned
`TorchRecipe`. SDK and CLI jobs use the same registered algorithm.
`RayTorchAdapter` implementations retain their own metric reduction loop.

## Choose the state coordination strategy

Implement exactly one interface:

- `CollectiveAlgorithm` for iterative models that synchronize gradients or
  parameters through Ray Train collectives;
- `MapReduceAlgorithm` for models with bounded, associative partial state;
- `FrameworkNativeAlgorithm` when an installed framework owns sharding,
  communication, and consolidated checkpoints.

For a `FrameworkNativeAlgorithm` using Ray Train, `build_trainer()` must create
a V2 trainer with V2 configuration types. Tributo enables V2 before loading
the execution factory. Use explicit V2 imports in a factory that can run in a
Python process where the public Ray Train imports have already been bound.

Inheriting an interface is necessary but not sufficient. The package must also
publish an immutable `DistributedAlgorithmDescriptor` containing one atomic
`AlgorithmRegistration`: algorithm identity, implementation references,
environment requirements, result policy, and a matching `DistributionSpec`.
Use `AlgorithmBuilder.from_distributed_algorithm()` to assemble these existing
contracts. It fills only the fields mechanically implied by the strategy:
`ExecutionMode`, Runtime ID, Runtime topology, input distribution, state
coordination, and the standard Ray Data Worker input adapter. Worker ranges,
resources, strategy policy, package identity, environment, configuration keys,
and support evidence remain explicit.

This Builder removes declaration boilerplate. It does not inspect or rewrite an
arbitrary single-machine `fit()` implementation. The algorithm must still
implement the synchronization, associative reduction, or framework-native
semantics of its selected interface.

The formal Builder currently accepts only algorithms whose declared operations
are exactly `("fit",)`. An algorithm that also exposes `evaluate` or `predict`
must construct an `AlgorithmRegistration` directly until those operations have
formal distributed runtime contracts.

## MapReduce example shape

```python
from tributo.algorithms.spi import MapReduceAlgorithm


class DistributedCounter(MapReduceAlgorithm):
    def map_partition(
        self, batches, context
    ): ...  # Return bounded NumPy state matching state_schema().

    def merge_states(
        self, left, right
    ): ...  # Must be associative; retries require side-effect freedom.

    def finalize_model(self, state): ...  # Build one consolidated model.

    def state_schema(self): ...

    def empty_partition(self): ...

    @property
    def retry_safe(self):
        return True
```

The independent package under `tests/fixtures/distributed_algorithm_plugin`
implements this public interface. Every Ray map
task reads one exclusive shard, returns only bounded sufficient statistics,
and the runtime constructs a balanced reduction tree. The finalizer always
runs, including for fit-only execution. A sequential `partial_fit` loop or a
Driver-side list of all partial models does not satisfy this contract.

The input runtime adapter must also supply one immutable expected total row
count on every map payload. The built-in ingestion adapter obtains it from the
bounded Ray Dataset before `streaming_split`. The finalizer sums the rows
actually consumed by all map workers and refuses publication unless that sum
equals the Driver count. Thus `input_complete=true` means that every planned
shard was exhausted and the observed total matches the bounded input; it is
runtime coverage evidence, not a sandbox against deliberately malicious
trusted package code.

The v1 Ray batch adapter is single-pass, so `MapReducePolicy.max_retries` must
be `0`. A future retryable adapter must first add a replayable shard identity
and prove that a retried map consumes exactly the same rows; declaring
`retry_safe=True` on the algorithm alone is not sufficient.

## Build the descriptor

The following abbreviated call shows the public Builder path. The strategy
policy remains explicit because its mathematical guarantees cannot be inferred
from the algorithm class.

```python
from tributo.algorithms import AlgorithmBuilder
from tributo.algorithms.api import (
    DistributionStrategy,
    EnvironmentSpec,
    ExecutionProfile,
    MapReducePolicy,
    ResultPolicy,
    StateField,
    WorkerRange,
    WorkerResources,
)


DESCRIPTOR = AlgorithmBuilder.from_distributed_algorithm(
    spec=ALGORITHM_SPEC,
    implementation_id="example.counter.map_reduce",
    implementation_version="1.0.0",
    implementation="example_algorithms.counter:DistributedCounter",
    executable_factory="example_algorithms.counter:create_algorithm",
    distribution="example-algorithms",
    framework=None,
    environment=EnvironmentSpec(
        environment_id="example.counter.v1",
        dependencies=("example-algorithms==1.0.0",),
    ),
    allowed_config_keys=(),
    strategy=DistributionStrategy.RAY_MAP_REDUCE,
    supported_worker_range=WorkerRange(1, 32),
    supported_execution_profiles=(ExecutionProfile.LOCAL,),
    resources_per_worker=WorkerResources(num_cpus=1),
    policy=MapReducePolicy(
        state_schema=(StateField("count", "int64", ()),),
        max_partial_state_bytes=4096,
        reducer_ref="example_algorithms.counter:DistributedCounter.merge_states",
        finalizer_ref="example_algorithms.counter:DistributedCounter.finalize_model",
    ),
    package_name="example-algorithms",
    package_version="1.0.0",
    tributo_version_spec=">=2,<3",
    result_policy=ResultPolicy.FIT_ONLY,
    tested=True,
)
```

For offline algorithm Bundles targeting Tributo 2.x, explicitly declare a tested
`tributo_version_spec`, such as `>=2,<3`, in the Bundle manifest. Historical
manifests that omit it retain their `>=1,<2` default and are rejected by 2.x.

An explicitly supplied `BackendInputCompatibility` may broaden compatible input
views, but it must retain the strategy topology and standard Worker adapter.
Conflicts fail while the descriptor is being built, before a Ray Job is
submitted.

Choose `FIT_ONLY` when the completed in-memory model is intentionally not a
published product. The Runtime skips exporter, flavor, artifact, and Bundle
publication, while retaining input, Worker, shard, state-coordination, and
finalization evidence. Algorithm finalization/merge semantics still run in
`FIT_ONLY`; only the publication chain is skipped. Collective and
framework-native Runtime implementations expose portable user metrics after
removing runtime evidence fields, and fail closed if a user metric is not
portable. The current
MapReduce SPI has no metrics channel, so its `FIT_ONLY` result contains no
metrics even though `finalize_model` still runs. Such a result cannot be loaded
by Serving or registered as a model. Choose `BUNDLE_REQUIRED` for any model
that must be persisted or consumed after training; both `exporter` and
`flavor_id` are then mandatory and Bundle publication remains fail-closed.

## Descriptor entry point

Expose the descriptor from the installed package:

```toml
[project.entry-points."tributo.algorithms"]
distributed_counter = "example_algorithms.descriptors:DISTRIBUTED_COUNTER"
```

Discovery validates the entry-point identity, descriptor API version,
publishing package metadata, Tributo compatibility, DistributionSpec/
implementation-mode agreement, Runtime and input topology, result policy, and
inheritance from the declared strategy interface. Invalid descriptors are
diagnosed and excluded; the Registry is updated atomically. A package test can
run the exact same conformance rules before job submission:

```python
from tributo.plugin import validate_distributed_algorithm_descriptor


validate_distributed_algorithm_descriptor(
    DESCRIPTOR,
    entry_point_name="distributed_counter",
)
```

These checks are fail-closed: the strategy, execution mode, Runtime ID,
topology, and Worker input adapter must remain aligned, so a previously
accepted descriptor with conflicting fields can be rejected after an upgrade.

The package must be installed when this check runs because conformance compares
the descriptor with installed package metadata. See
`tests/fixtures/distributed_algorithm_plugin` for a complete independent
package fixture.

For `BUNDLE_REQUIRED`, formal fit exporters receive the Dispatcher-generated
`run_id` as a keyword argument. A Bundle-producing exporter must bind that value
as both the Bundle request and run identity; it must not substitute the
enclosing Ray Job ID.

## Execution evidence

A successful multi-worker run is classified as distributed only when its
receipt proves all of the following:

- at least two unique Ray workers and ranks;
- unique shard identities and complete input coverage;
- one synchronized, framework-native, or associatively reduced model state;
- no Driver materialization of training rows;
- requested resource satisfaction;
- a formal Bundle artifact only when `result_policy=bundle_required`.

The Receipt records `result_policy`. A `fit_only` Receipt may prove true
distributed training with no artifact IDs; it does not claim that a reusable
model was published.

The same algorithm can run with one worker under the local profile. That is a
supported single-machine run, not a distributed-training claim. Tributo's
distributed Gate submits the independently packaged fixture through Ray Jobs
to an isolated Docker cluster and requires two different Ray node IDs. This
validates the algorithm semantics reused by Kubernetes; deployment-profile
compatibility and direct environment evidence remain separate Catalog facts.

## sklearn boundary

Tributo does not transform arbitrary sklearn `fit()` implementations. An
sklearn-backed algorithm is eligible only when an adapter proves bounded
mergeable state, or when a separate distributed backend implements and tests
the model's state semantics. `n_jobs`, Joblib, OpenMP, BLAS threads, and Tune
trial parallelism are not by themselves distributed single-model training.
