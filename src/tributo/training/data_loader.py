"""Load canonical training sources as Ray Datasets through the Ingestion Gateway."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter

from tributo.data._source_paths import (
    require_local_file_source_exists,
    resolve_file_source_path,
)
from tributo.data.ingestion import IngestionRequest, RayDataHandle, open_ingestion
from tributo.data.source_config import CanonicalSourceInput
from tributo.exceptions import JobConfigurationError

if TYPE_CHECKING:
    import ray.data


def load_ray_dataset_from_source(
    source: dict[str, Any],
    *,
    project_root_path: Path | None = None,
) -> "ray.data.Dataset":
    """Load a Ray Dataset from a canonical source dictionary.

    ``source`` accepts the typed ``type/path/dialect`` and ``provider/uri``
    shapes. Unknown fields fail Pydantic validation. This adapter always
    returns Ray Data for existing training consumers; new code that needs an
    explicit engine selection should use ``IngestionGateway``.
    """
    adapter: TypeAdapter[CanonicalSourceInput] = TypeAdapter(CanonicalSourceInput)
    config = adapter.validate_python(source)
    config = resolve_file_source_path(config, project_root_path)
    if project_root_path is not None and not project_root_path.is_absolute():
        # Anchor relative project roots to the default project root before checking.
        config = resolve_file_source_path(config, None)
    require_local_file_source_exists(config)
    result = open_ingestion(IngestionRequest(source=config, engine="ray"))
    try:
        if not isinstance(result.handle, RayDataHandle):
            raise JobConfigurationError(
                "Training data loading requires a RayDataHandle"
            )
        return result.handle.dataset
    finally:
        result.close()
