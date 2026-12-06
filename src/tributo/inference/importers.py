"""Compatibility imports for the Integrations-owned importer registry.

New code imports from :mod:`tributo.integrations.model_importers`. This module
remains available for callers of the original import path.
"""

from tributo.integrations.model_importers.registry import (
    ModelImporter,
    ModelImporterRegistry,
    build_default_model_importer_registry,
)

__all__ = [
    "ModelImporter",
    "ModelImporterRegistry",
    "build_default_model_importer_registry",
]
