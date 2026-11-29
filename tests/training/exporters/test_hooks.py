"""Tests for committed bundle artifact access."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from tributo.exporting.events import OperationEvent
from tributo.exporting.hooks import BundleArtifactAccessor
from tributo.exporting.manifest import ExportManifest
from tributo.exporting.models import LogicalArtifact


def _event(
    canonical_uri: str = "file:///committed/bundle-1",
    *,
    bundle_id: str = "bundle-1",
    manifest_sha256: str = "a" * 64,
) -> OperationEvent:
    return OperationEvent.bundle_published(
        occurred_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
        bundle_id=bundle_id,
        canonical_uri=canonical_uri,
        manifest_sha256=manifest_sha256,
        source_kind="pytorch_result",
        correlation_ids={"run_id": "run-1"},
    )


@pytest.mark.parametrize(
    "unsafe_name",
    [".", "..", "../escape", "/abs/path"],
)
def test_bundle_accessor_rejects_escape_before_reader_access(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    unsafe_name: str,
) -> None:
    raw_manifest = b'{"bundle_id":"bundle-1"}'
    event = _event(
        canonical_uri=str(tmp_path / "committed"),
        manifest_sha256=hashlib.sha256(raw_manifest).hexdigest(),
    )
    artifact = LogicalArtifact.model_construct(name=unsafe_name, files=())
    manifest = ExportManifest.model_construct(
        bundle_id=event.bundle_id,
        artifacts=(artifact,),
    )
    accessor = BundleArtifactAccessor(
        event,
        manifest=manifest,
        manifest_bytes=raw_manifest,
    )

    def unexpected_open(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("BundleReader must not access an escaping artifact path")

    monkeypatch.setattr(accessor._reader, "open_artifact", unexpected_open)

    with pytest.raises(ValueError, match="escapes materialization root"):
        with accessor.materialize_bundle():
            pass
