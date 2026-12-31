"""Map a serialized training configuration to the shared SDK execution inputs."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tributo.algorithms.api import ExecutionRequest
    from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
    from tributo.config import AlgorithmExecutionConfig


def algorithm_execution_inputs(
    execution_config: AlgorithmExecutionConfig,
) -> tuple[ExecutionRequest, InputExecutionContext, InputResolutionContext]:
    """Build the portable request and input contexts for a configured execution."""
    from tributo.algorithms.api import (
        AlgorithmRequest,
        ExecutionRequest,
        InputBinding,
        InputBindingSet,
        WorkerResources,
    )
    from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
    from tributo.integrations.algorithm_inputs import (
        INGESTION_RESOLVER_ID,
        IngestionInputInvocation,
    )

    configured = execution_config.inputs
    if execution_config.input is not None:
        configured = {"train": execution_config.input}
    assert configured is not None
    values = {}
    bindings = []
    for role, source in configured.items():
        reference = (
            "tributo.cli-input" if role == "train" else f"tributo.cli-input.{role}"
        )
        values[reference] = IngestionInputInvocation(request=source.ingestion)
        bindings.append(
            InputBinding(
                name=role,
                resolver_id=INGESTION_RESOLVER_ID,
                reference=reference,
                feature_names=tuple(source.features),
                label_name=source.label,
                sample_weight_name=source.sample_weight,
            )
        )
    resources = execution_config.resources_per_worker
    request = ExecutionRequest(
        algorithm_request=AlgorithmRequest(
            algorithm=execution_config.algorithm,
            operation=execution_config.operation,
            input_binding=bindings[0]
            if len(bindings) == 1
            else InputBindingSet(tuple(bindings)),
            algorithm_config=execution_config.algorithm_config,
            implementation_id=execution_config.implementation_id,
            preprocessing=execution_config.preprocessing,
        ),
        profile=execution_config.profile,
        worker_count=execution_config.worker_count,
        resources_per_worker=(
            WorkerResources(
                num_cpus=resources.num_cpus,
                num_gpus=resources.num_gpus,
                memory_bytes=resources.memory_bytes,
                custom=resources.custom,
            )
            if resources is not None
            else None
        ),
        resume_from=execution_config.resume_from,
        cpu_io=execution_config.cpu_io,
        tuning=execution_config.tuning,
        ray_options=execution_config.ray_options,
    )
    return (
        request,
        InputExecutionContext(values=values),
        InputResolutionContext(values=values),
    )
