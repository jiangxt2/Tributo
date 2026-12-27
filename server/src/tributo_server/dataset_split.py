"""Create immutable local training, validation and holdout inputs."""

import hashlib
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import Field, model_validator

from tributo.data import (
    IngestionGateway,
    RayDataHandle,
    WriteRequest,
    default_write_gateway,
)
from tributo.data.base import WriteMode

from .connections import Selection
from .dataset_pipeline import FEATURES, Definition, schema
from .platform_store import PlatformStore, entities, revisions
from .tributo_platform_worker.contracts import PlatformError, PlatformModel


class SplitSpec(PlatformModel):
    train: int = Field(default=70, ge=1, le=99, strict=True)
    validation: int = Field(default=10, ge=0, le=98, strict=True)
    test: int = Field(default=20, ge=1, le=99, strict=True)
    seed: int = Field(default=42, ge=0, le=2147483647, strict=True)

    @model_validator(mode="after")
    def check_sum(self):
        if self.train + self.validation + self.test != 100:
            raise ValueError("Split percentages must add up to 100.")
        return self


def allocate(batches: Iterator[pa.Table], identity: str | None, spec: SplitSpec):
    """Partition by immutable keys, independent of Ray block order for explicit IDs."""
    seen = set()
    offset = 0
    for table in batches:
        if identity is None:
            if "studio_row_id" in table.column_names:
                raise PlatformError("Select studio_row_id as the row ID.", 422)
            table = table.append_column(
                "studio_row_id",
                pa.array(range(offset, offset + len(table)), type=pa.int64()),
            )
        indexes: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
        for index, key in enumerate(table[identity or "studio_row_id"].to_pylist()):
            if (
                isinstance(key, bool)
                or not isinstance(key, (int, str))
                or not str(key).strip()
            ):
                raise PlatformError("Choose nonempty string or integer row IDs.", 422)
            if identity:
                if key in seen:
                    raise PlatformError(
                        "Duplicate row ID. Choose a unique column.", 422
                    )
                seen.add(key)
            digest = hashlib.sha256(f"{spec.seed}:{key}".encode()).digest()
            bucket = int.from_bytes(digest[:8], "big") % 100
            role = (
                "train"
                if bucket < spec.train
                else ("validation" if bucket < spec.train + spec.validation else "test")
            )
            indexes[role].append(index)
        offset += len(table)
        for role, positions in indexes.items():
            if positions:
                yield role, table.take(pa.array(positions, type=pa.int64()))


def fingerprint(directory: Path) -> dict:
    if directory.is_symlink() or not directory.is_dir():
        raise PlatformError("Split storage is unavailable.", 409)
    rows = 0
    members = {}
    for path in sorted(directory.iterdir()):
        if path.is_symlink() or not path.is_file() or path.suffix != ".parquet":
            raise PlatformError("Unexpected split contents.", 409)
        with path.open("rb") as stream:
            members[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        rows += pq.read_metadata(path).num_rows
    return {"rows": rows, "files": members}


# Local Studio keeps an exact set of user IDs. Bound both key count and payload.
_MAX_ROWS = 1_000_000
_MAX_BYTES = 256 << 20


def _bounded(batches, identity):
    rows = size = 0
    for batch in batches:
        rows += len(batch)
        size += batch.nbytes
        if rows > _MAX_ROWS or size > _MAX_BYTES:
            raise PlatformError(
                "Local splitting supports up to 1,000,000 rows and 256 MiB. Filter or project the input first.",
                422,
            )
        if (
            len(batch.column_names) == 128
            and "studio_row_id" not in batch.column_names
            and not identity
        ):
            raise PlatformError(
                "Choose a row ID or project at most 127 columns before splitting.", 422
            )
        yield batch


def _materialize(request, identity, spec, folder):
    import ray

    groups = {
        role: [] for role in ("train", "validation", "test") if getattr(spec, role)
    }
    counts = dict.fromkeys(groups, 0)
    opened = IngestionGateway().open(request)
    try:
        batches = opened.handle.dataset.iter_batches(
            batch_format="pyarrow", batch_size=8192, prefetch_batches=0
        )
        for role, table in allocate(_bounded(batches, identity), identity, spec):
            groups[role].append(ray.put(table))
            counts[role] += len(table)
        if not all(counts.values()):
            raise PlatformError(
                "An input split is empty. Adjust the proportions or seed.", 422
            )
        manifests = {}
        for role, blocks in groups.items():
            path = folder / role
            default_write_gateway().execute(
                WriteRequest(
                    engine="ray",
                    target_kind="parquet",
                    target=str(path),
                    mode=WriteMode.APPEND,
                    options={"compression": "snappy"},
                ),
                RayDataHandle(ray.data.from_arrow_refs(blocks)),
            )
            manifests[role] = fingerprint(path)
            if manifests[role]["rows"] != counts[role]:
                raise PlatformError("Split row count mismatch.", 409)
    except BaseException:
        opened.cancel()
        raise
    opened.close()
    return manifests


def create_split(store: PlatformStore, root: Path, source, request, spec: SplitSpec):
    """Publish all role revisions together, only after verifying every file."""
    plan = Definition.model_validate(source["definition"])
    root = root.resolve()
    disk = next(
        (
            row
            for row in store.list("connection")
            if not row.get("removed")
            and row["settings"]["kind"] == "local"
            and Path(row["settings"]["root"]).resolve() == root
        ),
        None,
    )
    if disk is None:
        raise PlatformError(
            "Restore the Studio workspace connection before splitting.", 409
        )
    split_id = uuid4()
    final = root / f"split-{split_id.hex}"
    with tempfile.TemporaryDirectory(dir=root, prefix=".split-") as tmp:
        folder = Path(tmp)
        manifests = _materialize(request, plan.identity, spec, folder)
        ids = {role: str(uuid4()) for role in manifests}
        rows = []
        for role, manifest in manifests.items():
            sample = pq.read_schema(
                folder / role / next(iter(manifest["files"]))
            ).empty_table()
            name = f"{plan.name[:98]} · {role} {split_id.hex[:6]}"
            choice = Selection(
                revision=disk["revision"], resource=f"{final.name}/{role}"
            )
            derived = Definition.model_validate(
                {
                    **plan.model_dump(),
                    "connection": choice,
                    "columns": sample.column_names,
                    "identity": plan.identity or "studio_row_id",
                    "name": name,
                    "steps": [
                        op for op in plan.steps if op.enabled and op.op in FEATURES
                    ],
                }
            )
            rows.append(
                (
                    uuid4(),
                    UUID(ids[role]),
                    {
                        "name": name,
                        "source_name": disk["name"],
                        "kind": "local",
                        "version": 1,
                        "updated_at": datetime.now(UTC).isoformat(),
                        "definition": derived.model_dump(
                            mode="json", exclude_none=True
                        ),
                        "preprocessing": source.get("preprocessing"),
                        "schema": schema(sample),
                        "input_schema": schema(sample),
                        "snapshot": None,
                        "split": {
                            "id": str(split_id),
                            "source": str(source["revision"]),
                            "method": "sha256-100-v1",
                            "spec": spec.model_dump(),
                            "role": role,
                            "revisions": ids,
                            **manifest,
                        },
                    },
                )
            )
        try:
            with store.engine.begin() as db:
                for entity, revision, payload in rows:
                    values = {"project": store.project, "kind": "dataset_plan"}
                    db.execute(
                        entities.insert().values(**values, id=entity, head=revision)
                    )
                    db.execute(
                        revisions.insert().values(
                            **values, revision=revision, entity=entity, payload=payload
                        )
                    )
                folder.rename(final)
        except Exception:
            if not folder.exists() and final.is_dir():
                final.rename(folder)
            raise
    return {"revisions": ids, "rows": {r: m["rows"] for r, m in manifests.items()}}
