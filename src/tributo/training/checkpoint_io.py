"""Route checkpoint I/O through the selected CPU node pool."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, TypeVar
from uuid import uuid4

from tributo._common.cpu_io import CpuIOConfig, cpu_io_call, current_cpu_io
from tributo.training.checkpoint import (
    _is_s3_uri,
    materialize_checkpoint_directory,
    publish_checkpoint_directory,
)

if TYPE_CHECKING:
    from ray.train import Checkpoint

_T = TypeVar("_T")


def fit_on_cpu(fit: Callable[[], _T], policy: CpuIOConfig | None) -> _T:
    """Start Ray Train on a node that can initialize its experiment storage."""
    return cpu_io_call(policy, fit)


def _directory_files(root: Path) -> dict[str, bytes]:
    root = root.resolve()
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("CPU I/O checkpoint files must not be symbolic links")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = path.read_bytes()
    return files


@contextmanager
def _local_checkpoint(files: Mapping[str, bytes]) -> Iterator[str]:
    with TemporaryDirectory(prefix="tributo-checkpoint-") as directory:
        root = Path(directory).resolve()
        for relative, data in files.items():
            target = (root / relative).resolve()
            if target == root or not target.is_relative_to(root):
                raise ValueError("Transferred checkpoint path escapes its directory")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        yield directory


def _publish_directory(target: str, files: Mapping[str, bytes]) -> str:
    with _local_checkpoint(files) as directory:
        return publish_checkpoint_directory(directory, target)


def publish_runtime_checkpoint(
    source: Path, target: str, policy: CpuIOConfig | None
) -> str:
    """Publish an S3 checkpoint from the CPU pool using the existing format."""
    if policy is None or not _is_s3_uri(target):
        return publish_checkpoint_directory(source, target)
    return cpu_io_call(policy, _publish_directory, target, _directory_files(source))


def _read_directory(target: str | Path) -> dict[str, bytes]:
    with materialize_checkpoint_directory(target) as directory:
        return _directory_files(directory)


@contextmanager
def open_runtime_checkpoint(
    target: str | Path, policy: CpuIOConfig | None
) -> Iterator[Path]:
    """Stage S3 checkpoint contents locally for the runtime that restores them."""
    if policy is None or not _is_s3_uri(target):
        with materialize_checkpoint_directory(target) as directory:
            yield directory
        return
    files = cpu_io_call(policy, _read_directory, target)
    with _local_checkpoint(files) as directory:
        yield Path(directory)


def _persist_checkpoint(
    storage: Any, name: str, files: Mapping[str, bytes]
) -> Checkpoint:
    from pyarrow import fs
    from ray.train import Checkpoint

    destination = storage.build_checkpoint_path_from_name(name)
    filesystem = storage.storage_filesystem
    with _local_checkpoint(files) as directory:
        filesystem.create_dir(destination)
        fs.copy_files(directory, destination, destination_filesystem=filesystem)
    return Checkpoint(destination, filesystem=filesystem)


def report_checkpoint(metrics: dict[str, Any], root: Path | None) -> None:
    """Report an existing local checkpoint using Ray Train's public API."""
    from ray import train

    policy = current_cpu_io()
    if policy is None:
        if root is None:
            train.report(metrics)
        else:
            train.report(metrics, checkpoint=train.Checkpoint.from_directory(root))
        return

    name = f"checkpoint_{uuid4().hex}" if root is not None else None
    checkpoint = (
        cpu_io_call(
            policy,
            _persist_checkpoint,
            train.get_context().get_storage(),
            name,
            _directory_files(root),
        )
        if root is not None
        else None
    )
    train.report(
        metrics,
        checkpoint=checkpoint,
        checkpoint_dir_name=name,
        checkpoint_upload_mode=train.CheckpointUploadMode.NO_UPLOAD,
    )


def _read_checkpoint(checkpoint: Checkpoint) -> dict[str, bytes]:
    with checkpoint.as_directory() as directory:
        return _directory_files(Path(directory))


@contextmanager
def open_checkpoint(checkpoint: Checkpoint) -> Iterator[str]:
    """Expose a persisted checkpoint locally to the requesting worker."""
    policy = current_cpu_io()
    if policy is None:
        with checkpoint.as_directory() as directory:
            yield directory
        return
    files = cpu_io_call(policy, _read_checkpoint, checkpoint)
    with _local_checkpoint(files) as directory:
        yield directory
